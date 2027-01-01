/*
 * ptvencoder — 2.1 T-409: the program timeline, source stage (M_in).
 *
 * ONE classifier per input decides every source timing event and applies ONE remedy to every stream of the input
 * (design: analysis/t409-timeline-map-design.md). Since 2.1.0 it is the only path: it replaces the demux absorber, the
 * wall-evidence split, the LAYERA buffer and the door's downstream re-discovery of its own cut (their code stays, not
 * run, until the 2.1 canary soak — design §7 P5 — then it is deleted).
 *
 * The remedy is the program offset k: every packet of the input leaves the demux labelled L = S + k, S = its source
 * time after the 33-bit unwrap. k is realized through the existing offset state — wrap_off[] of every dense stream and
 * prog_off of the sparse ones (so SCTE-35 pts_adjustment and the copies follow unchanged) — and only this file writes it
 * (one writer). An event changes k by whole pictures, for all streams at once: after the demux, the labels of every
 * stream are continuous except at holes deliberately kept.
 *
 * An event: the first dense packet more than PTV_TL_OPEN_MS off its stream's path opens a window; every packet of the
 * input is held until each flowing dense stream has resolved (crossed to a new path, come back to the old one, or
 * passed the crossing point without crossing) or the window times out. Then, once:
 *   - packets off every path that do not continue (one corrupt PES, the first piece of a split step) are dropped;
 *   - the video and at least one audio crossed by the same amount: a PROGRAM event. J = the video's step on its picture
 *     grid; W = the input's wall silence before it (no evidence under an armed bank / deep prime), or under damage the
 *     damage phase's duration if longer. keep = min(J, W) in whole pictures (a step back after a wall gap = a new domain: keep W),
 *     erase = J − keep, k −= erase. The sound after the last
 *     old picture and before the first new one is dropped; the audio's sub-frame rest is the audio's own continuity;
 *   - only one stream crossed: a single-stream step, labels as sent (the content path pads / trims, RELABEL may repair).
 */

#include "ptvencoder.h"
#include "libavutil/bprint.h"
#include "libavutil/mathematics.h"
#include "libavutil/time.h"

#define TL_HELD_MAX   4096
#define TL_WIN_US     1000000       /* an event window closes 1 s after its last partner's first packet at the latest */
#define TL_WIN_SIL_US 3000000       /* ... or 3 s while a flowing partner has delivered nothing since it opened (T-431) */
#define TL_PASS_US    300000        /* a partner whose own timeline passed the crossing point by this did not cross */
#define TL_STRAG_US   2000000       /* after an event, packets on a stream's old path are stragglers for this long */
#define TL_BIG_US     2000000       /* 2.2 T-451: a step beyond this is no relabel (the repair bound): a program-wide step */
#define TL_SAME_US    1000000       /* 2.2 T-451: the audio of a program event crossed by the video's J within this */
#define TL_AWAIT_US   5000000       /* 2.2.1 T-463: an audio the video's big step left behind is awaited on its new path */
#define TL_CLK_US     1000000       /* 2.2.1 T-480: an audio is on the program clock within this of its own A/V label offset */
#define TL_MUTE_US    10000000      /* 2.2.1 T-480: an audio off the program clock is silent this long at most, then adopted */
#define TL_LATE_US    30000000      /* 2.3 T-673: a pause its labels ran on through says this long that the sound comes late */

typedef struct TlPkt {
    AVPacket *pkt;
    int64_t   s_us;    /* source time (DTS, or PTS when no DTS), us; AV_NOPTS_VALUE = none */
    int64_t   k_at;    /* the k its labels were given by demux_unwrap */
    int64_t   wc;      /* arrival wall */
    int       si;
    int       path;    /* 0 old, 1 new, 2 drop, 3 new (T-463: an audio's repair undone with the video's step) */
    int64_t   skew, v; /* 2.4 T-656: its reading (tl_skew) and v_run at its arrival */
} TlPkt;

/* 2.4 T-656 (g_afs): an audio's step back alone goes out as sent; its labels against the pictures tell later what it was */
#define TL_SKEW_N     64            /* its last readings (8 s and more), at ... */
#define TL_SKEW_US    125000        /* ... this distance at least (a source with one frame per PES has ~47 per s) */
#define TL_BLK_US     1250000       /* a block of them, in picture time ... */
#define TL_BLK_MIN    2             /* ... holds this many at least (3: a hole of 0.5 s empties one at a PES of 330 ms) */
#define TL_BLK_REF    6             /* blocks behind a reference */
#define TL_BLK_ANS    4             /* ... behind an answer */
#define TL_CHK_FROM   1500000       /* they count from here after the last event: sound sent twice reads like a relabel until
                                     * the mux has caught up (measured 0.3-1.5 s) */
#define TL_CHK_MAX    20000000      /* not answered by here (picture time: no picture, no answer); a place from before an event is
                                     * a reference, and a step can be taken back, for as long */
/* 2.4.2 T-668: its place minute by minute, for a question that ended unanswered (chk_minute) */
#define TL_MIN_N      480           /* readings a minute holds at TL_SKEW_US */
#define TL_MIN_LEAST  30            /* fewer are no minute (a pause) */
#define TL_MIN_TOL    40000         /* ... each this near, whatever its steps say they left: some are seen by no one */
#define TL_MIN_GAP    5000000       /* no reading for so long: a new minute (the sound was away) */
#define TL_MIN_K      5             /* so many steady minutes before the step, so many in a row back at their place after it */
#define TL_CHK_WAIT   10000000      /* T-686: so long after the first step the sound's lateness waits for the answer (6.5 s at best) */
#define TL_CHK_BACK   150000        /* ... from this size: smaller ones happen by themselves (holes, jitter) */
#define TL_CHK_MIN    40000         /* a smaller step moves nothing worth a new reference */
#define TL_CHK_JOINT  60000         /* T-735: a joint step's difference from here is a question: its two answers are two tolerances
                                     * (30 ms each) apart; a smaller one the readings cannot tell */
enum { TL_CHK_NONE, TL_CHK_OPEN, TL_CHK_UNANSWERED };

typedef struct TlStream {
    int     dense, ok;
    int64_t last_us, step_us, last_wc;
    int64_t strag_last_us, strag_until_wc;   /* the old path after an event (stragglers are dropped) */
    int64_t await_j;                         /* T-463: != 0 = not crossed with the video's big step J yet: until it does
                                              * (strag_until_wc), its old-path packets are stragglers and the path it is
                                              * expected on follows them, J ahead */
    /* classification scratch */
    int     res;        /* 0 unresolved/old, 1 crossed, 2 came back (outlier) */
    int64_t old_end_us, new_first_us, new_last_us;
    int     new_n;
    int     win_passed;                       /* the video went on on its old path during this window (dispatched) */
    int     wit_no;                           /* T-603: its step back went out as sent (the pictures did not run on past it) */
    int     ret_n;                            /* T-603: its packets on its path since its last silence (capped) */
    int     wit_n;                            /* T-603: ... at wit_us */
    int64_t wit_us, wit_wc;                   /* T-603: its last old-path label dispatched in this window before a picture
                                               * that ended a silence, and its arrival (AV_NOPTS_VALUE = none) */
    int64_t pass_wc;                          /* T-433: its last wall time before a stale old-path picture that ended a
                                               * silence in this window (0 = none) — W keeps the silence */
    int64_t rep_us, rep_new;                  /* label repair held on this stream (us) / this window's change of it */
    int64_t rep_big;                          /* T-463: the part of rep_us that is a clock step of its own (> TL_BIG_US;
                                               * undone by its return leg or the video's same step) — the small-relabel
                                               * rules (bound, return leg) see rep_us - rep_big only */
    int     rl_mark;                          /* flag the first repaired packet for the T-087 content check */
    int     await_new;                        /* T-463: close_window set await_j in this window */
    int64_t gap1_wc;                          /* T-463: wall gap before the last packet taken on the path (its arrival
                                               * cadence: a lone PES tail handed over after an outage carries the outage) */
    int64_t sil_us, sil_wc;                   /* T-463: its last arrival gap >= g_gap_min_us and when it ended (a tail of
                                               * several frames arrives back to back after the outage) */
    int64_t aw_dk;                            /* T-463: the awaiting events' offset move (its old offset = k - aw_dk) */
    int64_t aw_vref;                          /* T-464: the video's path end when the awaited audio's paths were last set
                                               * (its old and new path move on with the video's content, not the wall) */
    int     await_more;                       /* T-464: a later program event in this window moved its awaited path */
    int64_t open_us;                          /* T-466: its path end when the window opened (old_end_us grows with the
                                               * old-path packets the window holds) */
    /* 2.2.1 T-480: an audio whose clock left the program clock (the video's) while the pictures run is muted like a frame
     * sync: followed and classified as before, not sent (the silence fill keeps its track continuous) until it is back
     * on the program clock, or TL_MUTE_US passed (then, once, the offset that keeps its labels where they were) */
    int     mute, mute_old;                   /* muted now / before this window's decision (its held old-path packets) */
    int64_t mute_wc, mute_rep;                /* since when; the offset its steps since would need (adopted at the bound) */
    int64_t hk_us, hk_wc;                     /* T-481: the hole this stream kept alone (within its own silence) and when */
    int64_t hk_sil;                           /* T-579: that silence (its wall evidence of the outage) */
    int     clk_ok;                           /* clk_ref is set */
    int64_t clk_ref;                          /* the source's own A/V label offset: its labels (less a big offset) minus the
                                               * video's path at the same arrival time, while it is on the program clock */
    int64_t bk_wc;                            /* 2.3 T-673: its sound last came late (its PID paused over 1 s, labels ran on) */
    int64_t clk_top;                          /* ... where its labels lie when it is on time: the highest offset (as clk_ref)
                                               * they held for 2 s on the program clock. A delay only moves them down from it */
    int64_t top_min, top_wc, top_at;          /* ... the 2 s being read: their lowest offset, since when, the last packet */
    int64_t near_wc;                          /* ... muted / offset: its own labels lie at clk_top since then (0 = not) */
    int64_t clk_cand, clk_cand_wc;            /* a new offset its labels as sent settle on (2 s steady: the new truth) */
    /* 2.4 T-691: an awaited audio that crossed to a place over TL_CLK_US off the pictures' clock may be on their NEXT one: when,
     * and its reference from before (its labels go out as they come; the video following within TL_MUTE_US joins it) */
    int64_t ah_wc, ah_ref;
    int     vmoved;                           /* T-691: the video, taken over on another PID, no picture of it on the path yet:
                                               * its next step is that move */
    int64_t big_pub;                          /* T-480: rep_big as last published to the sync check (g_rsx.eo_us) */
    /* 2.4 T-656 (g_afs) */
    struct { int64_t d, w, v; } skew[TL_SKEW_N]; /* its last readings (tl_skew), the newest first; w = the label against its
                                               * arrival instead of the picture (T-686), v = v_run then */
    int     skew_n;
    int     chk;                              /* TL_CHK_*: its steps against the pictures (the table above skew_blocks) */
    int     chk_new;                          /* a step back in this window opens a question */
    int64_t chk_joint;                        /* T-735: ... by this much against the pictures, in a step back of both */
    int     chk_lost;                         /* T-675: its step in this window is sound lost in a late stream, no move */
    int64_t chk_ret;                          /* T-659: ... a repair taken back in it: that much, 0 = its own step */
    int     chk_isret;                        /* ... opened the question (its line) */
    int64_t ask0, ask, ask_us;                /* T-663: the open question's first and last PTV_ASK, the last one's step */
    void   *ask_mark;                         /* ... still to go out with its packet */
    int64_t chk_s, chk_ref;                   /* the sum of its steps since the reference, which is before the first */
    int64_t chk_keep;                         /* T-639: its place against the pictures before the last event ... */
    int64_t chk_keep_dev;                     /* ... this steady */
    int64_t chk_keep_v, chk_keep_rep;         /* ... read up to this v_run, with this repair on the stream */
    int64_t skew_rep;                         /* the repair on the stream at the latest reading */
    int64_t chk_moved, chk_moved_v;           /* T-667: its steps against the pictures since that place, no question: 0 or >= 150 ms; the last such step */
    int     chk_keep_ok, chk_stay;            /* ... is known; the open question has that reference only: no repair by it */
    int64_t chk_v, chk_from;                  /* v_run at the last event; ... when its 20 s began */
    int64_t chk_open;                         /* T-686: when the question's first step came (wall) */
    int64_t chk_clk;                          /* clk_ref before it */
    int64_t chk_ans;                          /* T-735: v_run when its place answered (0 = it stepped since): it is at chk_ref */
    int     chk_wall;                         /* T-686: the open question is read against the arrival, reference chk_wref ... */
    int     chk_rough;                        /* ... no longer: the pictures' reference, however rough, only for the answer at it */
    int64_t chk_wref, chk_k, chk_dev;         /* ... while the program offset is chk_k; chk_ref is this steady */
    int64_t chk_gone;                         /* its sound dropped here past its path's end: no step of its next packet, which
                                               * uses it up (path_take, release) */
    int64_t mnt[TL_MIN_N], mnt_v, mnt_l;      /* T-668: the readings of the current minute, its first and last at these v_run ... */
    int     mnt_n;
    int64_t mnt_ref[TL_MIN_K], mnt_rep;       /* ... the medians of the last minutes without a question, with this repair on it ... */
    int64_t mnt_rv;                           /* ... when the last of them ended ... */
    int     mnt_refs, mnt_run;                /* ... how many; the minutes in a row at their place since it ended unanswered */
    int     er_past;                          /* T-661: past the span the last program event erased (er_lo/er_hi) — its own:
                                               * the first audio past it ended it for the others */
} TlStream;

struct PtvTimeline {
    int64_t   k_us;
    int64_t   ev_n, strag_n, drop_n, mute_n;
    int64_t   ev_pub;                   /* T-480: ev_n as last published to the sync check (g_rsx.tl_ev) */
    int       active, trig, nst, cap;   /* nst = streams followed; cap = st[] room (2.2: adoption) */
    int       win_big;                  /* T-451: the trigger stepped more than TL_BIG_US */
    int       reacq_pend;               /* T-547: this window waited for the picture of a return */
    int64_t   reacq_wc;                 /* T-547: ... which arrived then: the window's time runs from here */
    int64_t   open_wc, open_s_us;
    int64_t   open_pos, open_vn;                 /* T-332: the opening packet's mux position, video packets unwrapped */
    int64_t   last_any_wc, gap_us, gap_end_wc;   /* the input's last silence >= g_gap_min_us */
    int64_t   dmg_seen_wc, dmg_start_wc;         /* the input's damage phase: corrupt packets <= 3 s apart */
    int64_t   reop_wc;                           /* T-656: the source opening its labels are of (g_reopen_wc) */
    int       chk_vs;                            /* T-656: the video stream the readings are against */
    int64_t   v_us;                              /* T-656: the latest picture's DTS as it came (AV_NOPTS_VALUE = none) */
    int64_t   v_run;                             /* T-656: picture time gone by, without the pictures' steps */
    int64_t   er_lo, er_hi;                      /* source time the last program event erased (audio arriving late) */
    int64_t   ev_va, ev_dk, ev_wc;               /* the last program event: old content ends at ev_va; its offset move */
    _Atomic int64_t prog_wc;                     /* wall time of the last program event (read by the copy path) */
    TlStream *st;
    TlPkt     held[TL_HELD_MAX];
    int       nheld;
};

int64_t g_tl_open_us = 500000;

PtvTimeline *ptv_tl_alloc(int nb_streams, int cap)
{
    PtvTimeline *t = av_mallocz(sizeof(*t));
    if (!t)
        return NULL;
    t->cap = FFMAX(cap, nb_streams);
    t->st = av_calloc(FFMAX(t->cap, 1), sizeof(*t->st));
    if (!t->st) {
        av_free(t);
        return NULL;
    }
    t->nst  = nb_streams;
    t->v_us = AV_NOPTS_VALUE;
    return t;
}

void ptv_tl_grow(PtvTimeline *t, int nb_streams)
{
    if (t && nb_streams > t->nst && nb_streams <= t->cap)
        t->nst = nb_streams;                   /* the new slot is zeroed: a stream that has not started */
}

/* 2.3 T-543 (Codex re-review H1): a reopen accepted with fewer streams (declared tracks missing at the tail): the slots
 * past it are streams that have not started — their held packets dropped, a window they opened moves to the video. The
 * surviving streams keep their state. Without it the timeline walked slots past the new context's stream count */
void ptv_tl_shrink(PtvTimeline *t, int nb_streams, int vs)
{
    int i, n = 0;
    if (!t || nb_streams < 0 || nb_streams >= t->nst)
        return;
    for (i = 0; i < t->nheld; i++) {
        if (t->held[i].si >= nb_streams)
            av_packet_free(&t->held[i].pkt);
        else
            t->held[n++] = t->held[i];
    }
    t->nheld = n;
    for (i = nb_streams; i < t->nst; i++)
        memset(&t->st[i], 0, sizeof(t->st[i]));
    if (t->active && t->trig >= nb_streams)
        t->trig = vs >= 0 && vs < nb_streams ? vs : 0;
    t->nst = nb_streams;
}

/* 2.4.1 T-554: a cell's source was opened again with another stream at si: the packets held of the old one would go to it */
void ptv_tl_drop(PtvTimeline *t, int si)
{
    int i, n = 0;
    for (i = 0; t && i < t->nheld; i++) {
        if (t->held[i].si == si)
            av_packet_free(&t->held[i].pkt);
        else
            t->held[n++] = t->held[i];
    }
    if (t)
        t->nheld = n;
}

/* 2.3 T-620: a reopen found the open layout's streams at other indices (matched by PID): each stream's state moves to its
 * new index (perm[i] = the new index of old stream i, -1 = not found), its held packets follow it (or are dropped with it),
 * a window's trigger follows its stream (gone: the video). Every other slot is a stream that has not started. Returns <0
 * with nothing changed when out of memory */
int ptv_tl_permute(PtvTimeline *t, const int *perm, int nperm, int nst, int vs)
{
    TlStream *ns;
    int i, n = 0;
    if (!t)
        return 0;
    if (nst < 0 || nst > t->cap)
        return AVERROR(EINVAL);
    if (!(ns = av_calloc(FFMAX(t->cap, 1), sizeof(*ns))))
        return AVERROR(ENOMEM);
    for (i = 0; i < t->nst && i < nperm; i++)
        if (perm[i] >= 0 && perm[i] < nst)
            ns[perm[i]] = t->st[i];
    memcpy(t->st, ns, FFMAX(t->cap, 1) * sizeof(*ns));
    av_free(ns);
    for (i = 0; i < t->nheld; i++) {
        int si = t->held[i].si, p = si >= 0 && si < nperm ? perm[si] : -1;
        if (p < 0 || p >= nst) {
            av_packet_free(&t->held[i].pkt);
            continue;
        }
        t->held[i].si = p;
        if (t->held[i].pkt)
            t->held[i].pkt->stream_index = p;
        t->held[n++] = t->held[i];
    }
    t->nheld = n;
    if (t->active) {
        int p = t->trig >= 0 && t->trig < nperm ? perm[t->trig] : -1;
        t->trig = p >= 0 && p < nst ? p : vs >= 0 && vs < nst ? vs : 0;
    }
    t->nst = nst;
    return 0;
}

/* 2.2.3 T-533: the video moved to another PID (taken over in-process): that stream continues the old one's path — the
 * old one's state moves to it, the old slot is a stream that has not started (it may carry the video again later) */
void ptv_tl_follow(PtvTimeline *t, int from, int to)
{
    if (!t || from < 0 || to < 0 || from >= t->nst || to >= t->nst || from == to)
        return;
    t->st[to] = t->st[from];
    t->st[to].vmoved = 1;
    memset(&t->st[from], 0, sizeof(t->st[from]));
    if (t->active && t->trig == from)
        t->trig = to;
}

/* 2.4 T-691: the source was opened again: a crossing or a move from before it says nothing about its next step */
void ptv_tl_reopened(PtvTimeline *t)
{
    int i;
    for (i = 0; t && i < t->nst; i++)
        t->st[i].ah_wc = t->st[i].vmoved = 0;
}

void ptv_tl_free(PtvTimeline **pt)
{
    PtvTimeline *t = *pt;
    int i;
    if (!t)
        return;
    for (i = 0; i < t->nheld; i++)
        av_packet_free(&t->held[i].pkt);
    av_free(t->st);
    av_freep(pt);
}

static int is_dense(const DemuxArgs *d, int si)
{
    int ct = d->ifmt->streams[si]->codecpar->codec_type;
    return ct == AVMEDIA_TYPE_VIDEO || ct == AVMEDIA_TYPE_AUDIO;
}

static int64_t pkt_s_us(const DemuxArgs *d, const AVPacket *p, int64_t k_us)
{
    int64_t ts = p->dts != AV_NOPTS_VALUE ? p->dts : p->pts;
    if (ts == AV_NOPTS_VALUE)
        return AV_NOPTS_VALUE;
    return av_rescale_q(ts, d->ifmt->streams[p->stream_index]->time_base, AV_TIME_BASE_Q) - k_us;
}

static int64_t pkt_dur_us(const DemuxArgs *d, const AVPacket *p)
{
    const AVStream *st = d->ifmt->streams[p->stream_index];
    if (p->duration > 0)
        return av_rescale_q(p->duration, st->time_base, AV_TIME_BASE_Q);
    if (st->codecpar->codec_type == AVMEDIA_TYPE_VIDEO && st->avg_frame_rate.num > 0)
        return av_rescale(AV_TIME_BASE, st->avg_frame_rate.den, st->avg_frame_rate.num);
    if (st->codecpar->sample_rate > 0 && st->codecpar->frame_size > 0)
        return av_rescale(AV_TIME_BASE, st->codecpar->frame_size, st->codecpar->sample_rate);
    return 0;
}

static int64_t tol_us(const TlStream *s)
{
    /* two of the stream's own steps: a backward step of 3 pictures (gate sync_bstep -120 ms at 25p) leaves the path */
    return av_clip64(2 * s->step_us, 40000, g_tl_open_us / 2);
}

/* a window's 1 s runs on live input: an input silence inside it restarts it, so every stream can still cross after the
 * input returns. Decided while the input was silent, an audio-first crossing went out as a single-stream step with the old
 * offset and the video's erase a moment later left it 16.8 s off its pictures (sync_storm 430 s) */
static int64_t win_from(const PtvTimeline *t)
{
    return FFMAX(FFMAX(t->open_wc, t->gap_end_wc), t->reacq_wc);
}

/* a packet off its stream's path by this opens a window: forward the open threshold (smaller forward steps are the
 * stream's loss, padded), backward from g_aglue_ms — the demux absorber's backward band (80 ms) that the timeline replaces;
 * a both-stream step of -120 ms passed unclassified (copied subtitles / SCTE-35 / teletext 2 frames off its picture) */
static int off_path(const TlStream *s, int64_t s_us)
{
    int64_t dev = s_us - (s->last_us + s->step_us);
    return dev > g_tl_open_us || dev < -FFMAX((int64_t)g_aglue_ms * 1000, tol_us(s));
}

/* the normal-path bookkeeping of a packet on its stream's path */
static void path_take(TlStream *s, int64_t s_us, int64_t wc)
{
    if (s->ok) {
        int64_t dl = s_us - s->last_us;
        /* the stream's own cadence: only deltas near it (a gap must not teach it — one 192 ms burst seam on 21 ms AAC
         * made every following frame read 171 ms behind, and the relabel repair ran away: +0.17 s per frame, cap-nmx) */
        if (dl > 0 && dl <= 250000 && (!s->step_us || (dl > s->step_us / 2 && dl < 2 * s->step_us)))
            s->step_us = s->step_us ? s->step_us + (dl - s->step_us) / 8 : dl;
    }
    s->gap1_wc = s->last_wc ? wc - s->last_wc : 0;
    s->ret_n   = s->gap1_wc >= g_gap_min_us ? 1 : FFMIN(s->ret_n + 1, 1000);
    if (s->gap1_wc >= g_gap_min_us) {
        s->sil_us = s->gap1_wc;
        s->sil_wc = wc;
    }
    s->last_us  = s_us;
    s->last_wc  = wc;
    s->ok       = 1;
    s->chk_gone = 0;
    s->vmoved   = 0;
}

/* 2.2.1 T-480: PTV_TL_NO_MUTE=1 = rule B as in rc4 (an audio's clock step under running pictures repaired on the stream) */
static int tl_mute_on(void)
{
    static int on = -1;
    if (on < 0)
        on = !getenv("PTV_TL_NO_MUTE");
    return on;
}

/* T-480: how far the stream is off the program clock — a big offset held on it (an adopted clock of its own) plus, while
 * muted, the steps it took since. The video stepping by minus this joins it; its own step by this is its return */
static int64_t own_off(const TlStream *s)
{
    return s->rep_big + (s->mute ? s->mute_rep : 0);
}

/* T-480: the last packet of the stream's new run in this window */
static void run_end(const PtvTimeline *t, int si, int64_t *us, int64_t *wc)
{
    int i;
    for (i = t->nheld - 1; i >= 0; i--)
        if (t->held[i].si == si && t->held[i].path == 1) {
            *us = t->held[i].s_us;
            *wc = t->held[i].wc;
            return;
        }
}

/* T-480: the audio's A/V label offset at a packet (source time s_us, arrived wc) against its own reference: its labels
 * less a big offset, minus where the video's path is at that arrival time (the video's clock runs on with the wall
 * between its packets and through its holes). in_close: the video's new run of the closing window is its path.
 * Returns 0 when there is no video path to judge by; before the first reading (clk_ok) clk_ref is 0 */
static int clk_off(const DemuxArgs *d, const PtvTimeline *t, int si, int64_t s_us, int64_t wc, int in_close, int64_t *off)
{
    const TlStream *s = &t->st[si], *v;
    int64_t vu, vw;
    if (d->vstream < 0 || d->vstream >= t->nst || d->vstream == si || !t->st[d->vstream].ok)
        return 0;
    v  = &t->st[d->vstream];
    vu = v->last_us;
    vw = v->last_wc;
    if (in_close && v->res == 1)
        run_end(t, d->vstream, &vu, &vw);
    *off = (s_us - s->rep_big) - (vu + (wc - vw)) - s->clk_ref;
    return 1;
}

/* The audio took the video's step jv first and is on the video's new path already, not to be awaited there: a step of its own
 * it is muted or repaired for (T-463/T-480), or 2.4 T-691: it crossed after the video's LAST step to a place that is this new
 * path's. Two steps of the pictures (into an ad clip on other PIDs, and back) are one of a sound that was not in the clip: it
 * was awaited 5 s for a second one, muted, then late — ~12 s silent at every break. By the clock, not by jv: the video's step
 * is measured from its last picture and its own silence is in it. Only when this step IS the video's move to another PID (the
 * first pictures of it: a sound that merely comes late reads the same at any other step), no newer step is awaited, and EVERY
 * packet the window keeps of it is on the new path: they all go out on the new offset (Codex, two rounds). Called with the video's new run classified */
static int took_step(const DemuxArgs *d, const PtvTimeline *t, int si, int64_t jv)
{
    const TlStream *s = &t->st[si];
    int64_t off;
    int i, n = 0;
    if (own_off(s))
        return llabs(own_off(s) + jv) < TL_SAME_US;
    if (!s->ah_wc || !s->ok || s->await_j || t->open_wc - s->ah_wc > TL_MUTE_US ||
        !t->st[d->vstream].vmoved)
        return 0;
    for (i = 0; i < t->nheld; i++) {
        const TlPkt *h = &t->held[i];
        if (h->si != si || h->path == 2 || h->s_us == AV_NOPTS_VALUE)
            continue;
        n++;
        if (!clk_off(d, t, si, h->s_us, h->wc, 1, &off) || llabs(off + s->clk_ref - s->ah_ref) > TL_CLK_US)
            return 0;
    }
    return n || (clk_off(d, t, si, s->last_us, s->last_wc, 1, &off) && llabs(off + s->clk_ref - s->ah_ref) <= TL_CLK_US);
}

/* 2.3 T-673: the stream's own labels (less any offset held on it) lie where its sound lies on time: not ahead of clk_top, at
 * most TL_BIG_US behind it. off = clk_off()'s */
static int clk_near(const TlStream *s, int64_t off)
{
    off += s->clk_ref - s->clk_top;
    return off <= TL_CLK_US && off >= -TL_BIG_US;
}

/* T-480: learn the source's own A/V label offset from an audio packet on its path — only while the stream is on the
 * program clock (not muted, no big offset). Slow, near the reference; labels as sent that settle elsewhere for 2 s are
 * the source's new truth (a restart whose audio lands 0.8 s / 6 s off its pictures: vt-adjp, vt-vfgap); a PES tail after
 * an outage (old labels for a few frames) teaches nothing */
static void clk_learn(const DemuxArgs *d, PtvTimeline *t, int si, int64_t s_us, int64_t nw)
{
    TlStream *s = &t->st[si];
    int64_t off;
    if (s->mute || s->rep_big || d->ifmt->streams[si]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO ||
        !clk_off(d, t, si, s_us, nw, 0, &off))
        return;
    if (!s->top_wc || nw - s->top_at > 500000) {
        s->top_wc  = nw;
        s->top_min = INT64_MAX;
    }
    s->top_at  = nw;
    s->top_min = FFMIN(s->top_min, off + s->clk_ref);
    if (nw - s->top_wc >= 2000000) {
        s->clk_top = FFMAX(s->clk_top, s->top_min);
        s->top_wc  = 0;
    }
    if (!s->clk_ok) {
        s->clk_top     = off;
        s->clk_ref     = off;
        if (off < -TL_CLK_US)
            s->bk_wc = nw;                    /* T-673: its first sound came late: the pause was before it */
        s->clk_ok      = 1;
        s->clk_cand_wc = 0;
    } else if (llabs(off) <= TL_CLK_US / 4) {
        s->clk_ref    += off / 16;
        s->clk_cand_wc = 0;
    } else if (!s->clk_cand_wc || llabs(s->clk_ref + off - s->clk_cand) > TL_CLK_US / 4) {
        s->clk_cand    = s->clk_ref + off;
        s->clk_cand_wc = nw;
    } else if (nw - s->clk_cand_wc >= 2000000) {
        s->clk_ref    += off;
        s->clk_cand_wc = 0;
    }
}

/* T-480: send a packet of the stream's own path — not while it is muted */
static int tl_out(DemuxArgs *d, PtvTimeline *t, int si, AVPacket *pkt)
{
    if (t->st[si].mute) {
        t->mute_n++;
        av_packet_free(&pkt);
        return 0;
    }
    return ptv_demux_dispatch(d, pkt);
}

/* T-463: the stream stepped first, alone, and was repaired as a clock of its own — the video now steps the same: it is on
 * the new path already; undo its big repair after the release (its held packets are new content: path 3).
 * T-480: or it was muted for that step — on the program clock again, its held packets go out */
static void undo_big_repair(PtvTimeline *t, TlStream *s, int si)
{
    int i;
    s->res         = 1;
    s->rep_new     = -s->rep_big;
    s->rep_us     -= s->rep_big;
    s->rep_big     = 0;
    s->mute        = 0;
    s->mute_rep    = 0;
    s->ah_wc       = 0;
    s->new_last_us = s->last_us;
    for (i = 0; i < t->nheld; i++)
        if (t->held[i].si == si && t->held[i].path != 2 && t->held[i].s_us != AV_NOPTS_VALUE) {
            t->held[i].path = 3;
            s->new_last_us  = t->held[i].s_us;
        }
}

/* T-463: the stream's own wall silence around its crossing in this window — the largest arrival gap from its last two
 * path packets up to its first packet on the new run (a forward step this explains is loss, not a clock of its own) */
static int64_t stream_silence(const PtvTimeline *t, const TlStream *s, int si)
{
    int64_t prev = s->last_wc, w = s->gap1_wc;
    int i;
    if (s->sil_wc && t->open_wc - s->sil_wc <= 1000000)
        w = FFMAX(w, s->sil_us);
    for (i = 0; i < t->nheld; i++) {
        const TlPkt *h = &t->held[i];
        if (h->si != si || h->s_us == AV_NOPTS_VALUE || h->path == 2)
            continue;
        if (prev)
            w = FFMAX(w, h->wc - prev);
        if (h->path == 1)
            break;
        prev = h->wc;
    }
    return w;
}

/* shift a packet's labels from the k it was given to k_to */
static void relabel(const DemuxArgs *d, AVPacket *p, int64_t k_from, int64_t k_to)
{
    const AVStream *st = d->ifmt->streams[p->stream_index];
    int64_t dl;
    if (k_to == k_from)
        return;
    dl = av_rescale_q(k_to - k_from, AV_TIME_BASE_Q, st->time_base);
    if (p->pts != AV_NOPTS_VALUE) p->pts += dl;
    if (p->dts != AV_NOPTS_VALUE) p->dts += dl;
}

/* move the program offset: every dense stream's wrap_off and the sparse streams' prog_off, both edit ledgers alike */
static void k_move(DemuxArgs *d, PtvTimeline *t, int64_t dk_us)
{
    unsigned s;
    if (!dk_us)
        return;
    for (s = 0; s < d->ifmt->nb_streams && s < (unsigned)d->nb_streams_open; s++) {
        if (!is_dense(d, s))
            continue;
        d->wrap_off[s] += av_rescale_q(dk_us, AV_TIME_BASE_Q, d->ifmt->streams[s]->time_base);
        ptv_rsync_post_edit(d, s, dk_us);
    }
    d->prog_off += av_rescale_q(dk_us, AV_TIME_BASE_Q, (AVRational){ 1, 90000 });
    t->k_us     += dk_us;
}

/* 2.4 T-656 (g_afs): an audio packet's label minus the latest picture's DTS, in the order the source multiplexed them. Read
 * at the first frame of each PES only (its pos is set, the parser gives the frames after it none): the frames of one PES
 * come at once and would read up to its length ahead. AV_NOPTS_VALUE = no reading */
static int64_t tl_skew(const DemuxArgs *d, const PtvTimeline *t, const AVPacket *p, int64_t s_us)
{
    if (!g_afs || p->pos < 0 || s_us == AV_NOPTS_VALUE || t->v_us == AV_NOPTS_VALUE ||
        d->ifmt->streams[p->stream_index]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO)
        return AV_NOPTS_VALUE;
    return s_us - t->v_us;
}

static int cmp_i64(const void *a, const void *b)
{
    return FFDIFFSIGN(*(const int64_t *)a, *(const int64_t *)b);
}

/* 2.4 T-656 (g_afs): one question per audio stream: did a step of its labels move them against the pictures?
 * d = its label minus the latest picture's (tl_skew), read at most every TL_SKEW_US of picture time. S = the sum of its
 * steps since the question opened. A relabel moves d by S for good; sound sent twice only until the mux has caught up.
 * ONE rule of evidence (skew_blocks, skew_at): so many blocks of 1.25 s of picture time in a row, each with 2 readings or
 * more, the median of each within A/5 of the place; A = |S|, 150 .. 300 ms.
 *   reference     the 6 blocks up to the arrival of the step are at their own median
 *                 (to stay as sent, T-668: within a quarter of S, 150 ms at most, here and in the answer)
 *   answer        the 4 blocks up to the reading just taken, all later than 1.5 s after the last event, are at reference
 *                 + S (a relabel) or at the reference (sound sent twice, or steps that took each other back)
 * T-686: a broadcast mux sends its pictures by their size, up to 0.5 s ahead: against them its sound has no place to A/5 (real
 * captures: 0-30 % of the time), against its arrival it lies within 5 ms; bursty HLS sources read the other way round. The
 * reference is the pictures', and the arrival's when only that is steady to A/5 before the step and the pictures did not step
 * with it: until the program offset or the pictures move, then the pictures' again (only the answer at the reference).
 * State              input                                                     becomes
 * any                the source is opened again                                NONE, all forgotten
 * NONE               such a step back, no reference right before it, but one   OPEN: only the answer at the reference counts
 *                    from before an event, 20 s of pictures old at most, no    (the steps between are not known: never a
 *                    repair or mute since (T-639: a restart after an outage,   repair)
 *                    the pictures first, the sound crossing later)
 * any                the video is on another stream                            readings void; OPEN: UNANSWERED
 * NONE               a step back > 150 ms alone (chk_new)                     OPEN, 20 s from now; no reference: UNANSWERED
 * NONE               a forward step that takes a repair back (T-659)           OPEN as by a step back of that repair: at the
 *                                                                              reference = its labels returned; at reference + S
 *                                                                              = sound was lost, repaired again
 * NONE               such a step back, its reference steady to S/4 only       OPEN: only the answer at the reference counts
 * NONE               a step back of both, not by the same (T-735, from     OPEN as by a step of its own by the difference; read against
 *                    60 ms; also the sound's forward)                          the arrival, both references moved with the pictures
 * NONE               any other step >= 40 ms, its own or the pictures'         NONE, readings cleared; their sum, while >= 150 ms,
 *                                                                              kept with the place from before it, 20 s from the
 *                                                                              last step >= 150 ms; below: no sum (that place
 *                                                                              holds only if it is < 40 ms)
 * NONE               such a step back against that sum, it >= 150 ms (T-667:   OPEN: only the answer at the place from before
 *                    the pictures restarted first, the sound crosses later)    that sum counts; that place not known: UNANSWERED
 * OPEN               a step, its own or the pictures'                          OPEN, S grows, read anew, 20 s from now
 * OPEN               any other event, or its place is not known (ingest)       OPEN, read anew, the 20 s run on
 * OPEN               a reading, the answer at the reference                    NONE, labels stay as sent
 * OPEN               the sound repeats across its step, the only one, the     NONE, labels stay as sent
 *                    reference right before it (T-663)
 * OPEN               ... across the only one of its own, others in S (T-735)   OPEN, S without it
 * OPEN               ... across one of several, or a next step before the      OPEN, only the answer at the reference counts
 *                    last one was judged
 * OPEN               a reading, the answer at reference + S (2 s at most),     NONE, one repair by -S
 *                    the reference right before the step, its sound judged
 * OPEN               20 s of pictures, its own sound there or not (none while   UNANSWERED, one warning; not while a window
 *                    they are away: T-658, an outage's sound comes first)     is open: its step may count (T-662)
 * UNANSWERED         5 minutes of pictures in a row at the place of the 5      NONE, labels stay as sent
 *                    before the question, where that is known (chk_minute)
 * UNANSWERED         a step, its own or the pictures'                          UNANSWERED, the minutes are counted anew
 * UNANSWERED         anything else but a reopen                                UNANSWERED
 * A source that steps every < 20 s keeps the question open: accepted. Its labels go out as sent, lipsync= says --, one line
 * per step; a limit from the first step would end in UNANSWERED what the next quiet 6.5 s can still answer.
 * A step is no step where the stream's own silence or its sound dropped here explains it (a hole), or the program clock's
 * mute decides it.
 * OPEN and UNANSWERED: every packet sent says so (ptv_demux_dispatch), its frames take it to lipsync= and the sync check.
 * Only for a stream all of whose transcoded tracks run the audio frame sync (chk_on); the others are repaired at once.
 * T-663: sound sent twice whose delay stays (a mux with a fixed audio rate) has the place of a relabel. Each step back of
 * its own is also asked of the audio thread (PTV_ASK, the T-087 check, ~1.2 s): only its clear "repeats" counts (sound that
 * repeats by itself after just S and not after S +-250, 500 ms reads the same: accepted). Any other verdict: the place
 * decides alone; none (its packet lost, not decoded, still queued): no repair until there is one.
 * Not covered: a step back below 150 ms alone */

/* a reading, at most one every TL_SKEW_US of picture time; 1 = stored */
static int skew_add(TlStream *s, int64_t d, int64_t w, int64_t v)
{
    if (d == AV_NOPTS_VALUE || (s->skew_n && v - s->skew[0].v < TL_SKEW_US))
        return 0;
    memmove(s->skew + 1, s->skew, (TL_SKEW_N - 1) * sizeof(*s->skew));
    s->skew[0].d = d;
    s->skew[0].w = w;
    s->skew[0].v = v;
    s->skew_rep  = s->rep_us;
    s->skew_n    = FFMIN(s->skew_n + 1, TL_SKEW_N);
    return 1;
}

/* the medians of the K blocks up to the picture time `end`, the newest first (wall: of the readings against the arrival);
 * 0 = one of them has too few readings */
static int skew_blocks(const TlStream *s, int64_t end, int K, int wall, int64_t *m)
{
    int64_t v[TL_SKEW_N];
    int i = 0, j, n;
    for (j = 0; j < K; j++) {
        for (n = 0; i < s->skew_n && end - s->skew[i].v < (j + 1) * TL_BLK_US; i++)
            v[n++] = wall ? s->skew[i].w : s->skew[i].d;
        if (n < TL_BLK_MIN)
            return 0;
        qsort(v, n, sizeof(*v), cmp_i64);
        m[j] = (v[(n - 1) / 2] + v[n / 2]) / 2;
    }
    return 1;
}

/* T-668: the place of its last minutes before the question */
static int mnt_place(const TlStream *s, int64_t *ref)
{
    int64_t m[TL_MIN_K];
    if (s->mnt_refs < TL_MIN_K)
        return 0;
    memcpy(m, s->mnt_ref, sizeof(m));
    qsort(m, TL_MIN_K, sizeof(*m), cmp_i64);
    *ref = m[TL_MIN_K / 2];
    return FFMAX(m[TL_MIN_K - 1] - *ref, *ref - m[0]) <= TL_MIN_TOL;
}

/* ... which events that left no whole minute for two by v have made too old: not its last place */
static int mnt_old(const TlStream *s, int64_t v)
{
    return v - s->mnt_rv > 2 * g_tl_min_us + TL_MIN_GAP;
}

/* T-668: a source whose sound has no steady place over seconds (big PES, a muxer that catches up slowly) often has one over
 * minutes: the medians of 60 s of 125 ms readings. Asking the 5 s question on and on would some day find a relabel "back" by
 * chance. Simulated on 14 real series of 24-80 min, asked every minute to their end: 120 ms off taken for back in 0.1 %
 * (0.7 % at worst), sound that is back found on 13 of them (always on the steady ones, 9-78 % on the others). A source without a
 * steady minute (NATiV: its place moves by up to 1.2 s from one to the next) is never answered: status only, no repair ever.
 * A minute, and the 5 back at its place, lie between two events: what came before says nothing about after (tl_event, below).
 * Not seen: a mux that moves its sound and relabels it back by as much in the same minute, before the 5.
 * Takes one reading; 1 = this ended the wait */
static int chk_minute(TlStream *s, int64_t d, int64_t v)
{
    int64_t m, ref;
    int n;
    if (s->chk == TL_CHK_OPEN || v - s->mnt_l > TL_MIN_GAP)
        s->mnt_n = s->mnt_run = 0;
    if (s->chk == TL_CHK_NONE && (v - s->mnt_l > TL_MIN_GAP || mnt_old(s, v)))
        s->mnt_refs = 0;
    s->mnt_l = v;
    if (s->chk == TL_CHK_OPEN)
        return 0;
    if ((n = s->mnt_n) && v - s->mnt_v >= g_tl_min_us) {
        qsort(s->mnt, n, sizeof(*s->mnt), cmp_i64);
        m = s->mnt[n / 2];
        s->mnt_n = 0;
        if (s->chk == TL_CHK_NONE) {
            if (s->rep_us != s->mnt_rep || n < TL_MIN_LEAST)
                s->mnt_refs = 0;
            s->mnt_rep = s->rep_us;
            if (n >= TL_MIN_LEAST) {
                memmove(s->mnt_ref + 1, s->mnt_ref, (TL_MIN_K - 1) * sizeof(*s->mnt_ref));
                s->mnt_ref[0] = m;
                s->mnt_refs   = FFMIN(s->mnt_refs + 1, TL_MIN_K);
                s->mnt_rv     = v;
            }
        } else {
            if (n >= TL_MIN_LEAST && mnt_place(s, &ref) && llabs(m - ref) <= TL_MIN_TOL)
                s->mnt_run++;
            else
                s->mnt_run = 0;
        }
    }
    if (!s->mnt_n)
        s->mnt_v = v;
    if (s->mnt_n < TL_MIN_N)
        s->mnt[s->mnt_n++] = d;
    if (s->chk != TL_CHK_UNANSWERED || s->mnt_run < TL_MIN_K)
        return 0;
    s->chk     = TL_CHK_NONE;
    s->mnt_rep = s->rep_us;
    s->mnt_run = s->mnt_refs = 0;              /* the next step is measured against the minutes from here on */
    return 1;
}

static int skew_at(const int64_t *m, int K, int64_t at, int64_t tol)
{
    int j;
    for (j = 0; j < K && llabs(m[j] - at) <= tol; j++)
        ;
    return j == K;
}

static int64_t chk_tol(int64_t S)
{
    return av_clip64(llabs(S), 150000, 300000) / 5;
}

/* T-668: to find it back at its place moves nothing: rougher readings do (sound in PES of 170 ms varies by 65 ms); at most a
 * quarter of the step on the reference and on the answer, so never the place a relabel goes to (S from 120 ms; steps that took
 * each other back to less are no relabel to repair) */
static int64_t chk_tol_stay(int64_t S)
{
    return FFMAX(chk_tol(S), FFMIN(llabs(S) / 4, 150000));
}

/* fixed at start: a track on the classic path has no reader to wait for the answer */
static int chk_on(const DemuxArgs *d, int si)
{
    int j, n = 0;
    for (j = 0; j < d->n_audio; j++)
        if (d->astream[j] == si) {
            if (!g_rsx.afs_on[d->aglobal[j]])
                return 0;
            n++;
        }
    return n;
}

int ptv_tl_in_question(const DemuxArgs *d, int si)
{
    const TlStream *s = d->tl && si < d->tl->nst ? &d->tl->st[si] : NULL;
    if (!s || s->chk == TL_CHK_NONE)
        return 0;
    return s->chk == TL_CHK_OPEN && av_gettime_relative() - s->chk_open < TL_CHK_WAIT ? 2 : 1;
}

/* a repair by us that is the stream's own relabel, or the taking back of one: the sync check follows it (as T-476) */
static void rep_neutral(const DemuxArgs *d, int si, int64_t us)
{
    int j;
    for (j = 0; j < d->n_audio; j++)
        if (d->astream[j] == si && d->aglobal[j] >= 0 && d->aglobal[j] < PTV_MAX_AUDIO)
            atomic_fetch_add_explicit(&g_rl_force_us[d->aglobal[j]], us, memory_order_relaxed);
}

/* an open question is read anew */
static void chk_again(const PtvTimeline *t, TlStream *s)
{
    if (s->chk == TL_CHK_OPEN) {
        s->skew_n = 0;
        s->chk_v  = t->v_run;
    }
}

/* its place against the pictures over the blocks up to the picture time `end`; returns how steady it is (the farthest block
 * from it, us), INT64_MAX = no place */
static int64_t chk_place(const TlStream *s, int64_t end, int wall, int64_t *ref)
{
    int64_t m[TL_BLK_REF];
    if (!skew_blocks(s, end, TL_BLK_REF, wall, m))
        return INT64_MAX;
    qsort(m, TL_BLK_REF, sizeof(*m), cmp_i64);
    *ref = (m[TL_BLK_REF / 2 - 1] + m[TL_BLK_REF / 2]) / 2;
    return FFMAX(m[TL_BLK_REF - 1] - *ref, *ref - m[0]);
}

/* moved against the pictures and stayed there: its own place now */
static void chk_settled(const PtvTimeline *t, TlStream *s)
{
    if (s->chk_moved && t->v_run - s->chk_moved_v > TL_CHK_MAX)
        s->chk_moved = s->chk_keep_ok = 0;
}

/* every event of the source on the timeline: no reading from before it answers a question after it */
static void tl_event(PtvTimeline *t)
{
    int i;
    t->ev_n++;
    for (i = 0; i < t->nst; i++) {
        TlStream *s = &t->st[i];
        int64_t ref, dev;
        chk_settled(t, s);
        /* up to its own last reading: an outage can take the sound first, the pictures run on without it. How steady it must
         * be is for the step to say (chk_step), as for every other place: at the least tolerance a source of 170 ms per PES
         * lost its place by the luck of its phase (vt-t636o: 37 ms of 30, the step -3 s) */
        if (s->chk == TL_CHK_NONE && !s->chk_moved && s->skew_n &&
            (dev = chk_place(s, s->skew[0].v, 0, &ref)) <= chk_tol_stay(INT64_MAX)) {
            s->chk_keep     = ref;
            s->chk_keep_dev = dev;
            s->chk_keep_v   = s->skew[0].v;
            s->chk_keep_rep = s->skew_rep;
            s->chk_keep_ok = 1;
        }
        chk_again(t, s);
        s->mnt_n = s->mnt_run = 0;
    }
}

static void chk_unanswered(const DemuxArgs *d, PtvTimeline *t, int si, const char *why)
{
    TlStream *s = &t->st[si];
    s->chk = TL_CHK_UNANSWERED;
    s->mnt_n = s->mnt_run = 0;
    t->ev_n++;
    av_log(NULL, AV_LOG_WARNING, "[PTV-TL] in%d event #%"PRId64" (stream %d): its step %+.3f s is not answered (%s) — labels "
           "stay as sent, the sound may be off; lipsync= reads -- for it until it was at its place from before for 5 min (where known), or the source is opened again\n",
           d->rsync_slot, t->ev_n, si, s->chk_s / 1e6, why);
}

/* on every packet of the input, before anything else */
static void chk_tick(const DemuxArgs *d, PtvTimeline *t)
{
    int64_t ro = d->rsync_slot >= 0 && d->rsync_slot < PTV_MAX_INPUT ?
                 atomic_load_explicit(&g_reopen_wc[d->rsync_slot], memory_order_relaxed) : 0;
    int i, vmove = t->chk_vs != d->vstream;
    for (i = 0; i < t->nst; i++) {
        TlStream *s = &t->st[i];
        if (ro != t->reop_wc) {
            if (s->chk)
                av_log(NULL, AV_LOG_INFO, "[PTV-TL] in%d stream %d: the source was opened again — its step %+.3f s is "
                       "forgotten\n", d->rsync_slot, i, s->chk_s / 1e6);
            s->chk      = TL_CHK_NONE;
            s->chk_gone = 0;
        } else if (s->chk == TL_CHK_OPEN && (vmove || (!t->active && t->v_run - s->chk_from >= TL_CHK_MAX)))
            chk_unanswered(d, t, i, vmove ? "the video moved to another stream" : "no steady place against the pictures "
                           "in time");
        if (ro != t->reop_wc || vmove)
            s->skew_n = s->chk_keep_ok = s->chk_moved = s->chk_ans = s->mnt_n = s->mnt_refs = s->mnt_run = 0;
    }
    if (ro != t->reop_wc || vmove)
        t->v_us = AV_NOPTS_VALUE;              /* no reading against a picture from before */
    t->reop_wc = ro;
    t->chk_vs  = d->vstream;
}

/* T-686: the arrival no longer tells (the program offset or the pictures moved): the pictures' reference again, only for the
 * answer at it, if it is steady enough for the step as it is then; the audio thread's "repeats" still counts */
static void chk_wall_off(TlStream *s)
{
    s->chk_wall  = 0;
    s->chk_rough = 1;
}

/* a stream moved against the pictures by js, of it jv = their own step; end = v_run at its arrival if it may have been a
 * relabel, else AV_NOPTS_VALUE */
static void chk_step(const DemuxArgs *d, PtvTimeline *t, int si, int64_t js, int64_t jv, int64_t end)
{
    TlStream *s = &t->st[si];
    if (s->chk == TL_CHK_OPEN && s->chk_wall && jv && !s->chk_joint) /* (a joint step: chk_window) */
        chk_wall_off(s);                       /* also where the sound stepped with them (js 0) */
    if (!js || (s->chk != TL_CHK_OPEN && llabs(js) < TL_CHK_MIN))
        return;
    /* T-668: the minutes from before are the reference from the first step of a question on; without a question its place is
     * another now. A repair taken back (js) leaves its labels as they were. Old by its last reading: an outage does not count */
    s->mnt_n = s->mnt_run = 0;
    if (s->chk == TL_CHK_NONE && (end == AV_NOPTS_VALUE || s->rep_us - (s->chk_isret ? js : 0) != s->mnt_rep ||
                                   (s->skew_n && mnt_old(s, s->skew[0].v))))
        s->mnt_refs = 0;
    if (s->chk == TL_CHK_UNANSWERED) {
        s->chk_s += js;
        return;
    }
    chk_settled(t, s);
    if (s->chk == TL_CHK_OPEN) {
        s->chk_s += js;
        av_log(NULL, AV_LOG_INFO, "[PTV-TL] in%d stream %d: another step %+.3f s against the pictures before the last was "
               "answered — %+.3f s in question\n", d->rsync_slot, si, js / 1e6, s->chk_s / 1e6);
    } else if (end != AV_NOPTS_VALUE) {
        /* T-667: the pictures stepped back without it (a restart), it steps back seconds later: on its way back to its place
         * from before, no relabel, however steady it was between the two */
        int back = s->chk_moved && (s->chk_moved > 0) != (js > 0);
        int same = back || !s->chk_moved;
        int64_t dev = chk_place(s, end, 0, &s->chk_ref), mref;
        if (dev == INT64_MAX && s->chk_ans && end - s->chk_ans <= 2 * TL_BLK_US && s->skew_rep == s->rep_us)
            dev = s->chk_dev;                  /* T-735: answered with fewer blocks than a reference has: still that place */
        /* T-735: that earlier step left it where it was (sound lost, its labels true): nothing to come back from. Only a step
         * of both: the sound alone may still be crossing after the pictures (T-667) */
        if (back && s->chk_joint && dev <= chk_tol(js) && s->chk_keep_ok && s->chk_keep_rep == s->rep_us && end >= s->chk_keep_v &&
            end - s->chk_keep_v <= TL_CHK_MAX && llabs(s->chk_ref - s->chk_keep) <= chk_tol(js))
            back = 0;
        if (dev != INT64_MAX && mnt_place(s, &mref) && llabs(s->chk_ref - mref) > TL_MIN_TOL + dev)
            s->mnt_refs = 0;                   /* T-668: it had left the place of its minutes already */
        s->chk_dev   = dev;
        s->chk_k     = t->k_us;
        s->chk_wall  = !back && (!jv || s->chk_joint) && dev > chk_tol(js) && dev != INT64_MAX &&
                       chk_place(s, end, 1, &s->chk_wref) <= chk_tol(js);
        s->chk_wref += jv;                     /* T-735: a joint step moves the pictures against the arrival too */
        s->chk_s     = js;
        s->chk_clk   = s->clk_ref;
        s->chk_moved = 0;
        s->chk_rough = 0;
        s->chk_stay  = !s->chk_wall && (back || dev > chk_tol(js));
        back        |= !s->chk_wall && dev > chk_tol_stay(js);     /* none, or not the one to go back to: the kept one */
        if (back && !(same && s->chk_keep_ok && s->chk_keep_dev <= chk_tol_stay(js) && end >= s->chk_keep_v &&
                             end - s->chk_keep_v <= TL_CHK_MAX && s->rep_us == s->chk_keep_rep && !s->mute && !s->mute_old)) {
            chk_unanswered(d, t, si, "no steady place against the pictures before it");
            return;
        }
        if (back)
            s->chk_ref = s->chk_keep;
        s->chk = TL_CHK_OPEN;
        s->chk_open = av_gettime_relative();
        s->ask0 = 0;
    } else {
        int64_t m = s->chk_moved + js;
        if (llabs(js) >= TL_CHK_BACK)
            s->chk_moved_v = t->v_run;
        if (llabs(m) >= TL_CHK_BACK)
            s->chk_moved = m;                  /* away from its place from before */
        else {                                 /* never far, or no longer: only back on it does that place hold */
            s->chk_keep_ok = s->chk_keep_ok && s->chk_moved && llabs(m) < TL_CHK_MIN;
            s->chk_moved   = 0;
        }
    }
    s->skew_n  = 0;
    s->chk_ans = 0;
    s->chk_v = s->chk_from = t->v_run;
}

/* a reading was just taken; returns the repair (us) */
/* T-663: the latest question answered so by the audio thread, on any track of the stream */
static int64_t ask_last(const DemuxArgs *d, int si, _Atomic int64_t *v)
{
    int64_t r = 0;
    int j;
    for (j = 0; j < d->n_audio; j++)
        if (d->astream[j] == si && d->aglobal[j] >= 0 && d->aglobal[j] < PTV_MAX_AUDIO)
            r = FFMAX(r, atomic_load_explicit(&v[d->aglobal[j]], memory_order_acquire));
    return r;
}

static int64_t chk_answer(const DemuxArgs *d, PtvTimeline *t, int si)
{
    TlStream *s = &t->st[si];
    int64_t m[TL_BLK_ANS], p[TL_BLK_ANS], S = s->chk_s, ref;
    int stay, judged = 1;
    if (s->chk_wall && t->k_us != s->chk_k)
        chk_wall_off(s);
    ref = s->chk_wall ? s->chk_wref : s->chk_ref;
    if (s->ask0 && !s->chk_stay) {
        int64_t jd = ask_last(d, si, g_rl_judged), tw = ask_last(d, si, g_rl_twice);
        if (tw == s->ask && s->ask == s->ask0 && s->ask_us == S) {
            s->chk = TL_CHK_NONE;
            t->ev_n++;
            av_log(NULL, AV_LOG_INFO, "[PTV-TL] in%d event #%"PRId64" (stream %d): its step %+.3f s was sound sent twice, labels "
                   "stay as sent — the sound itself repeats (repair now %+.3f s)\n", d->rsync_slot, t->ev_n, si, S / 1e6,
                   s->rep_us / 1e6);
            return 0;
        }
        judged = jd >= s->ask;
        if (tw == s->ask && s->ask == s->ask0) {   /* T-735: that step moved nothing; the others are still to answer */
            S = s->chk_s -= s->ask_us;
            s->ask0 = 0;
        } else if (tw >= s->ask0)
            s->chk_stay = 1;                   /* one of several steps: the sum is no proven relabel */
    }
    if (t->v_run - TL_BLK_ANS * TL_BLK_US < s->chk_v + TL_CHK_FROM || !skew_blocks(s, t->v_run, TL_BLK_ANS, s->chk_wall, m))
        return 0;
    stay = skew_at(m, TL_BLK_ANS, ref, chk_tol_stay(S));
    if (!stay && (s->chk_stay || s->chk_rough || !judged))
        return 0;
    if (stay && s->chk_rough && s->chk_dev > chk_tol_stay(S))
        return 0;
    if (!stay && !(skew_at(m, TL_BLK_ANS, ref + S, chk_tol(S)) && llabs(s->rep_us - s->rep_big - S) <= 2000000))
        return 0;
    /* T-686: a stall or a drained backlog of just S moves the arrival, not the pictures: they are rough here, but must lie
     * nearer to the same place; else no answer */
    if (s->chk_wall && llabs(S) >= TL_CHK_MIN) {
        int64_t a = 0;
        int j;
        if (!skew_blocks(s, t->v_run, TL_BLK_ANS, 0, p))
            return 0;
        for (j = 0; j < TL_BLK_ANS; j++)
            a += (p[j] - s->chk_ref) / TL_BLK_ANS;
        if (stay ? llabs(a) >= llabs(a - S) : llabs(a - S) >= llabs(a))
            return 0;
    }
    s->chk     = TL_CHK_NONE;
    s->chk_ans = t->v_run;
    t->ev_n++;
    av_log(NULL, AV_LOG_INFO, "[PTV-TL] in%d event #%"PRId64" (stream %d): its step %+.3f s was %s — labels %+.0f ms off "
           "their place against %s %.1f s after the last event (repair now %+.3f s)\n", d->rsync_slot, t->ev_n, si,
           S / 1e6, !stay ? "a relabel, repaired on the stream" : s->chk_stay ?
           "back to its place from before the last event, labels stay as sent" : llabs(S) < TL_CHK_MIN ?
           "taken back, labels stay as sent" : s->chk_isret ?
           "a repair taken back, its labels had returned" : S > 0 ? "no relabel (sound lost or late), labels stay as sent" :
           "sound sent twice, labels stay as sent", (m[0] - ref) / 1e3, s->chk_wall ? "their arrival" : "the pictures",
           (t->v_run - s->chk_v) / 1e6, (s->rep_us - (stay ? 0 : S)) / 1e6);
    return stay ? 0 : -S;
}

/* a packet dev past its stream's expected label, below the window threshold: a hole its silence explains, or a step */
static void chk_small_step(const DemuxArgs *d, PtvTimeline *t, int si, int64_t dev, int64_t silence)
{
    int i;
    for (i = 0; i < t->nst; i++) {
        chk_again(t, &t->st[i]);
        if (i != d->vstream && (i == si || si == d->vstream) && dev > silence + tol_us(&t->st[si]))
            chk_step(d, t, i, i == si ? dev : -dev, i == si ? 0 : dev, AV_NOPTS_VALUE);
    }
}

static int64_t tl_js(const TlStream *s);

/* a stream's step in this window as it goes out; 0 = none, or a hole its silence explains */
static int64_t chk_own(const PtvTimeline *t, int si)
{
    const TlStream *s = &t->st[si];
    int64_t js = s->res == 1 ? tl_js(s) + s->rep_new : 0;
    return s->chk_lost || (js > 0 && js <= stream_silence(t, s, si) + s->chk_gone + tol_us(s)) ? 0 : js;
}

/* a window decided, before its packets go out (a program event moves the pictures and the sound together, the pictures by J) */
static void chk_window(const DemuxArgs *d, PtvTimeline *t, int prog_event, int64_t J)
{
    int i, j, vs = d->vstream;
    int64_t jv = vs >= 0 && vs < t->nst ? chk_own(t, vs) : 0;
    for (i = 0; i < t->nst; i++) {
        TlStream *s = &t->st[i];
        int64_t end = AV_NOPTS_VALUE;
        for (j = 0; j < t->nheld && end == AV_NOPTS_VALUE; j++) { /* its old path goes on up to its step */
            if (t->held[j].si != i)
                continue;
            if (t->held[j].path == 1)
                end = t->held[j].v;
            else if (t->held[j].path == 0 && t->held[j].s_us != AV_NOPTS_VALUE) {
                s->chk_gone = 0;               /* used up by this packet, not by the step behind it */
                if (s->chk == TL_CHK_NONE)
                    skew_add(s, t->held[j].skew, t->held[j].s_us - t->held[j].wc, t->held[j].v);
            }
        }
        if (s->dense && i != vs && !prog_event && !(s->chk == TL_CHK_OPEN && (s->mute || s->mute_old))) {
            if (s->chk == TL_CHK_NONE)
                s->chk_isret = s->chk_ret != 0;
            chk_step(d, t, i, (s->chk_ret ? s->chk_ret : chk_own(t, i)) - jv, jv, s->chk_new ? end : AV_NOPTS_VALUE);
        } else if (s->chk == TL_CHK_OPEN && s->chk_wall && prog_event && s->res == 1 && s->chk_k - J == t->k_us) {
            s->chk_wref += J;                  /* T-735: both stepped, all of it erased, whatever their difference: the */
            s->chk_k     = t->k_us;            /* reference against the arrival goes with them */
        }
        if (s->chk_joint) {
            if (s->chk == TL_CHK_NONE)
                s->chk_isret = 0;
            chk_step(d, t, i, s->chk_joint, J, end);
        }
        s->ask_mark = NULL;
        if (s->chk_new && !s->chk_ret && s->chk == TL_CHK_OPEN && g_rlcheck) {
            static _Atomic int64_t ids;        /* never the same twice: a late verdict answers no later question */
            if (!s->chk_joint) {               /* T-735: the sound at a joint step may be dropped with the erased span: its place decides */
                if (s->ask0 && ask_last(d, i, g_rl_judged) < s->ask)
                    s->chk_stay = 1;
                s->ask_us   = chk_own(t, i);   /* its own step, whatever the pictures did */
                s->ask      = atomic_fetch_add_explicit(&ids, 1, memory_order_relaxed) + 1;
                s->ask0     = s->ask0 ? s->ask0 : s->ask;
                s->ask_mark = PTV_ASK(s->ask, av_clip64(-s->ask_us, 0, 0xffffff));
            }
        }
        s->chk_new = s->chk_ret = s->chk_lost = 0;
    }
}

/* 2.3 T-603: the pictures ran on past an audio's step back: a picture of the video's old path, in this window (dispatched
 * or held, on an established path), arrived at or after `from_wc` (the audio's step) and went past the crossing point by
 * TL_PASS_US — on a run of >= 3 pictures since the video's last silence (one or two after it are an outage's stale
 * tail, T-433; an HLS burst's pictures run on) and before a picture of it that ended a silence inside the window. Its
 * last label before the window does not count: a mux that sends the pictures ahead put it past the point with no
 * picture after the step */
static int tl_witness(const PtvTimeline *t, int vs, int64_t cross_us, int64_t from_wc);

/* T-603: when a stream's new run began arriving (its first held packet of it); the trigger's opened the window: 0. A run
 * that began with the trigger's (within TL_PASS_US of the window opening: the tracks of a multi-audio channel relabelled
 * together, their PES interleaved) is the same event: the trigger's witness (Fable review of pre8: the 2nd track's
 * frames closed the window before a picture arrived after them, and it went out as sent, the tracks |js| apart) */
static int64_t tl_js(const TlStream *s)
{
    return s->new_first_us - (s->old_end_us + (s->step_us ? s->step_us : 20000));
}

static int64_t tl_run_wc(const PtvTimeline *t, int si, int vs)
{
    int i;
    if (si == t->trig)
        return 0;
    for (i = 0; i < t->nheld; i++)
        if (t->held[i].si == si && t->held[i].path == 1) {
            int64_t wc = t->held[i].wc;
            /* ... or the same label step as the trigger's crossed run (a low-bitrate track's first PES can arrive
             * later than TL_PASS_US), begun while the pictures still ran: within TL_PASS_US of a dispatched old-path
             * picture of this window, before a picture that ended a silence. Either way only when the trigger's run
             * crossed (Fable review of aeaeb86207; Codex reviews of 3a8cb9f37d and pre9: a rejected trigger run, or a
             * restart of its own during a video pause, is not the event) */
            if (t->st[t->trig].res == 1 &&
                (wc - t->open_wc <= TL_PASS_US ||
                 (vs >= 0 && llabs(tl_js(&t->st[si]) - tl_js(&t->st[t->trig])) <= 150000 &&
                  t->st[vs].wit_us != AV_NOPTS_VALUE && wc - t->st[vs].wit_wc <= TL_PASS_US &&
                  (!t->st[vs].pass_wc || wc <= t->st[vs].pass_wc))))
                return 0;
            return wc;
        }
    return 0;
}

static int tl_witness(const PtvTimeline *t, int vs, int64_t cross_us, int64_t from_wc)
{
    const TlStream *v = &t->st[vs];
    int64_t end = AV_NOPTS_VALUE, prev = v->last_wc;
    int i, n = v->ret_n;
    if (!v->ok)
        return 0;
    if (v->wit_us != AV_NOPTS_VALUE && v->wit_wc >= from_wc && v->wit_n >= 3 && v->wit_us > cross_us + TL_PASS_US)
        return 1;
    for (i = 0; i < t->nheld && !v->pass_wc; i++) {
        const TlPkt *h = &t->held[i];
        if (h->si != vs)
            continue;
        if (prev && h->wc - prev >= g_gap_min_us)
            break;
        prev = h->wc;
        if (h->path == 0 && h->s_us != AV_NOPTS_VALUE) {
            n++;
            if (h->wc >= from_wc && n >= 3 && h->s_us > cross_us + TL_PASS_US)
                end = h->s_us;
        }
    }
    return end != AV_NOPTS_VALUE;
}

/* Walk one stream's held packets (arrival order) against its path: mark old / new (the run it ends on) / drop (runs
 * that do not continue). Fills the scratch fields; returns the stream's resolution. `final` = the window is closing. */
static int classify_stream(PtvTimeline *t, int si, int final, int64_t cross_s_us)
{
    TlStream *s = &t->st[si];
    int64_t old_last = s->last_us, step = s->step_us ? s->step_us : 20000, tol = tol_us(s);
    int64_t run_first = AV_NOPTS_VALUE, run_last = AV_NOPTS_VALUE, run_base = AV_NOPTS_VALUE;
    int run_n = 0, i, back_n = 0, seen = 0, ended_old = 0;

    s->res = 0; s->new_n = 0; s->old_end_us = old_last;
    for (i = 0; i < t->nheld; i++) {
        TlPkt *h = &t->held[i];
        if (h->si != si || h->s_us == AV_NOPTS_VALUE)
            continue;
        seen++;
        /* a run that goes on at its own cadence stays the run where it crosses the old path's expected position: a
         * program-wide step back of a few pictures overlaps the old labels (gate sync_bstep -120 ms read as an outlier, its
         * first pictures dropped). A corrupt run that returns jumps back — it does not continue itself */
        if (run_n && llabs(h->s_us - (run_last + step)) <= tol) {
            h->path = 1;
            run_last = h->s_us;
            run_n++;
            ended_old = 0;
            continue;
        }
        if (!s->ok || llabs(h->s_us - (old_last + step)) <= tol) {
            h->path = 0;
            old_last = h->s_us;
            ended_old = 1;
            if (run_n)
                back_n++;
            continue;
        }
        ended_old = 0;
        /* a new run: an earlier one did not continue */
        if (run_n) {
            int j;
            for (j = 0; j < i; j++)
                if (t->held[j].si == si && t->held[j].path == 1)
                    t->held[j].path = 2;
        }
        h->path   = 1;
        run_first = run_last = h->s_us;
        run_base  = old_last;
        run_n     = 1;
        back_n    = 0;
    }
    /* a lone packet after an input silence whose jump the silence explains (J ~ W: live content resuming between two
     * outages of a storm) is no corrupt outlier — the wall clock corroborates it (sync_storm 430 s: such scraps dropped,
     * and the next event merged two holes into one J against one W) */
    if (final && run_n == 1 && !ended_old && t->gap_us >= g_gap_min_us &&
        llabs((run_first - (run_base + step)) - t->gap_us) <= FFMAX(1000000, t->gap_us / 10)) {
        s->res          = 1;
        s->old_end_us   = run_base;
        s->new_first_us = run_first;
        s->new_last_us  = run_last;
        s->new_n        = 1;
        return 1;
    }
    if (run_n && (ended_old || (final && run_n < 2))) {
        /* came back to the old path (or a lone packet at the end): the run was corrupt */
        for (i = 0; i < t->nheld; i++)
            if (t->held[i].si == si && t->held[i].path == 1)
                t->held[i].path = 2;
        s->res = back_n || final ? 2 : 0;
        s->old_end_us = old_last;
        return s->res;
    }
    if (run_n >= 2 || (final && run_n)) {
        s->res          = 1;
        s->old_end_us   = run_base;
        s->new_first_us = run_first;
        s->new_last_us  = run_last;
        s->new_n        = run_n;
        return 1;
    }
    if (run_n)
        return 0;                              /* one packet off: wait for the next */
    s->old_end_us = old_last;
    /* never left its path: resolved "did not cross" once its own time passed the crossing point. 2.2 T-451: not on a big
     * step — a partner going on on its old path for a while is how a source's streams cross a clock step apart (cor-3
     * Curiosity 2026-11-07: the audio stepped -14768 s, the video 1.03 s later; decided "did not cross" at 300 ms, the
     * step went out as two single-stream steps and the joint return 2 s later was erased: output 4 h off). It waits for
     * the window (TL_WIN_SIL_US) — a big step on one stream alone is no relabel either way. Not past TL_BIG_US beyond the
     * crossing point: that partner flowed through the time the step skipped (gate sync_vnull_20: the video nulled 20 s,
     * its last PES handed over only when it resumed — its own silence read ~0, the step "big" — and the window held all
     * streams 3 s for an audio 20 s past the crossing: content age +2 s, 3 flashes without their beep) */
    if (cross_s_us != AV_NOPTS_VALUE && (seen || s->win_passed) && old_last > cross_s_us + TL_PASS_US &&
        (!t->win_big || old_last > cross_s_us + TL_BIG_US))
        return 3;
    return 0;
}

/* a stream was flowing if it delivered within 2 s of the input's last activity before the event (before the silence
 * the window opened behind, if any) */
/* 2.2.1 T-475: the event comes out of a real OUTAGE — an input-wide silence of the stall class (>= 3 s) that ended <= 3 s
 * before this window, or the input still holds. The T-463 rules (the video decides alone, the await, an audio's clock of
 * its own) assume the pictures were running: after an outage the source restarts / returns and the rules up to rc1
 * decide (rc2/rc3: a 12 s hole's audio return repaired +11.9 s; cow-1 Adrenaline+ restart after a stall: lip sync +65 s).
 * PWHT's restart (a 1.1 s input blip) is not an outage */
static int after_outage(const PtvTimeline *t)
{
    return (t->gap_end_wc && t->gap_us >= 3000000 && t->open_wc - t->gap_end_wc <= 3000000) || ptv_src_holding();
}

static int flowing(const PtvTimeline *t, const TlStream *s)
{
    int64_t ref = t->gap_end_wc && t->open_wc - t->gap_end_wc <= 1000000 ? t->gap_end_wc - t->gap_us : t->open_wc;
    return s->dense && s->ok && ref - s->last_wc <= 2000000;
}

/* 2.2 T-433: the video decides a program event (close_window), so a window an audio stream opens waits for a silent video
 * too (up to TL_WIN_SIL_US, evidence_from), not only for a video that flowed just before the input fell silent — cor-3
 * Azorse_TV 2026-10-31: the source died in a trickle, its video ~3 s before its audio, and both came back -43210 s with the
 * audio 1 s first: the audio closed its window at once alone, two single-stream steps "labels as sent", output audio dead
 * 6 min (sync_check restart) */
static int partner(const DemuxArgs *d, const PtvTimeline *t, int si)
{
    const TlStream *s = &t->st[si];
    if (s->await_j)
        return 0;                             /* T-463: awaited on a step's new path — its old-path packets never reach a window */
    return flowing(t, s) || (si == d->vstream && si != t->trig && s->dense && s->ok);
}

static int has_held(const PtvTimeline *t, int si)
{
    int i;
    for (i = 0; i < t->nheld; i++)
        if (t->held[i].si == si && t->held[i].s_us != AV_NOPTS_VALUE)
            return 1;
    return 0;
}

/* 2.2 T-431: a partner that flowed before the event but has delivered nothing since the window opened is no evidence either
 * way — closing at 1 s took its silence as "did not cross" (live-transcoder Fashion 2026-10-30: the video came back
 * -10312.9 s, the audio was silent 1.26 s at the return; the video went out as a single-stream step, labels as sent,
 * house_skew +4785 s). The window's 1 s runs from the latest flowing partner's first packet in it (its own evidence: one
 * packet at the close reads as a lone outlier), up to TL_WIN_SIL_US in all; INT64_MAX = a partner still silent */
static int64_t evidence_from(const DemuxArgs *d, const PtvTimeline *t)
{
    int64_t from = win_from(t);
    int si, i;
    for (si = 0; si < t->nst; si++) {
        const TlStream *s = &t->st[si];
        if (si == t->trig || !partner(d, t, si))
            continue;
        /* T-433: a video going on on its old path (dispatched) is its own evidence from its latest picture — it resolves
         * the window once its time passes the crossing point (window_resolved). Skipped, one stale picture of the old
         * content arriving in the window (Azorse: the dying source's last trickle) closed it at 1 s before the video's
         * own crossing */
        if (si == d->vstream && s->win_passed && !has_held(t, si)) {
            from = FFMAX(from, s->last_wc);
            continue;
        }
        for (i = 0; i < t->nheld && t->held[i].si != si; i++)
            ;
        if (i == t->nheld)
            return INT64_MAX;
        from = FFMAX(from, t->held[i].wc);
    }
    return from;
}

/* 2.2.5 T-547: a return after a loss is ONE program event, decided by the picture (the professional re-acquire: the
 * first picture back is the anchor, the sound joins it by the source's own A/V labels). While the source is held, a
 * window a sound stream opened waits for the picture however long it stays away; its sound is never classified alone.
 * Classified alone ("single-stream step, labels as sent") it played on its own path through the hold, the picture then
 * rejoined as another single-stream step and only the picture was mapped onto the house (glo-1 TV+M 2026-12-02: the
 * sound came back 12 s before the picture on a +42 700 s timeline, lipsync +27 553 065 ms, sync_check restart). The
 * hold shows the held picture and plays silence meanwhile, so nothing held here is missed. */
static int has_held(const PtvTimeline *t, int si);

static int tl_await_picture(const DemuxArgs *d, const PtvTimeline *t)
{
    const TlStream *v;
    if (!d->single || d->vstream < 0 || d->vstream >= t->nst || t->trig == d->vstream ||
        !ptv_src_holding())
        return 0;
    v = &t->st[d->vstream];
    return v->dense && !v->win_passed && !has_held(t, d->vstream);
}

/* 2.2.1 T-463: the video decides a big step alone (close_window) — shared with window_over (T-636: a window closes early
 * only when this decision will be taken; else the full wait, Codex) */
static int tl_video_alone(const DemuxArgs *d, const PtvTimeline *t)
{
    int si, vs = d->vstream;
    const TlStream *v = &t->st[vs];
    int64_t jv = v->new_first_us - (v->old_end_us + (v->step_us ? v->step_us : 20000));
    int nowall = atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0 || (int64_t)g_preroll_ms >= 4000;
    int64_t vsil = FFMAX(stream_silence(t, v, vs),
                         t->gap_end_wc && t->open_wc - t->gap_end_wc <= 1000000 ? t->gap_us : 0);
    /* the video's own step is big (back, or forward beyond its own silence) — whoever opened the window: an audio's
     * unrelated run arriving first opened it (vt-arun: the video went out "labels as sent") */
    int vdec = jv < -TL_BIG_US || (!nowall && jv - vsil > TL_BIG_US);
    /* an audio repaired for the same step first is evidence by itself (no wall evidence under a bank: no win_big) */
    for (si = 0; si < t->nst && !vdec; si++)
        if (t->st[si].dense && si != vs && llabs(jv) > TL_BIG_US && took_step(d, t, si, jv))
            vdec = 1;
    for (si = 0; si < t->nst && vdec; si++) {
        const TlStream *s = &t->st[si];
        /* T-466: where the audio was when the window OPENED — in the video's hole it had flowed up to the new labels
         * already (sync_vnull); held packets of a window that waited for it advance old_end_us by the wait (a 3 s
         * clock step forward of the video alone, the audio on its own clock, read as a hole after a 1.94 s window:
         * labels as sent, lip sync -3 s for good — vt-ap-own) */
        if (s->dense && si != vs && d->ifmt->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO &&
            jv > 0 && s->ok && s->open_us > v->new_first_us - TL_BIG_US &&
            !took_step(d, t, si, jv))   /* T-480: not an audio that took this very step
                                                                     * first (muted on its raw clock: its path is on
                                                                     * the new labels already — vt-nowall-afwd) */
            vdec = 0;
    }
    return vdec;
}

/* T-636: a partner whose newest held packets are ONE packet off its old path — a crossing that has not shown its second
 * packet yet (closed now, the lone packet would be judged a corrupt outlier and dropped) */
static int partner_lone_run(const DemuxArgs *d, const PtvTimeline *t)
{
    int si, i;
    for (si = 0; si < t->nst; si++) {
        const TlStream *s = &t->st[si];
        int64_t ol = s->last_us, step = s->step_us ? s->step_us : 20000, tol = tol_us(s), rl = AV_NOPTS_VALUE;
        int trail = 0;
        if (si == t->trig || !s->dense || (!partner(d, t, si) && !has_held(t, si)))
            continue;                          /* (a returning stream the final classification includes too, Codex) */
        for (i = 0; i < t->nheld; i++) {
            const TlPkt *h = &t->held[i];
            if (h->si != si || h->s_us == AV_NOPTS_VALUE)
                continue;
            if (trail && llabs(h->s_us - (rl + step)) <= tol) {
                rl = h->s_us;
                trail++;
            } else if (!s->ok || llabs(h->s_us - (ol + step)) <= tol) {
                ol = h->s_us;                  /* (the run is kept across it, as classify_stream keeps it) */
            } else {
                rl = h->s_us;
                trail = 1;
            }
        }
        if (trail == 1)
            return 1;
    }
    return 0;
}

static int window_over(const DemuxArgs *d, const PtvTimeline *t, int64_t nw)
{
    int64_t ev = evidence_from(d, t);
    if (t->win_big)                            /* T-451: a big step waits for its partners up to the full window */
        return nw - win_from(t) >= TL_WIN_SIL_US;
    return nw - win_from(t) >= TL_WIN_SIL_US || (ev != INT64_MAX && nw - ev >= TL_WIN_US);
}

static int window_resolved(DemuxArgs *d, PtvTimeline *t, int final);
static void tl_aud_count(const DemuxArgs *d, const PtvTimeline *t, int sil_out, int *n_cross, int *n_flow, int64_t *hk_w);

/* T-636: a big step the video opened on running pictures closes on the normal evidence rule (TL_WIN_US) when the close
 * will take the T-463 path — the video decides it alone, a flowing audio not crossed is awaited on its new path and joins
 * it later. Waited for (T-451's full window), the held pictures froze the output for the whole window: Reelz, a +3 s
 * video relabel, 2.82 s window, 68 repeats (its audio is sent ~1.8 s behind its pictures). The test is close_window's
 * own: the final classification, its partner count (tl_aud_count) and its video-alone rule (tl_video_alone); never after
 * an outage (no T-463 there), never on a partner's crossing that has shown one packet only (Codex T-636 checks 1-5).
 * A probe that does not close restores the classification state it ran on (below). */
static int tl_early_close(DemuxArgs *d, PtvTimeline *t, int64_t nw)
{
    int n_cross = 0, n_flow = 0, vs = d->vstream;
    int64_t hk_w = 0, ev;
    if (!t->win_big || t->trig != vs || vs < 0 || vs >= t->nst || after_outage(t) || nw - win_from(t) >= TL_WIN_SIL_US)
        return 0;
    ev = evidence_from(d, t);
    if (ev == INT64_MAX || nw - ev < TL_WIN_US || partner_lone_run(d, t))
        return 0;
    {                                          /* a probe that does not close leaves the classification as it was
                                                * (Codex T-636 check 6: its res / path marks leaked into a later close) */
        TlStream *sv = av_malloc_array(t->nst, sizeof(*sv));
        uint8_t  *pv = av_malloc(FFMAX(t->nheld, 1));
        int i, nst = t->nst, wb = t->win_big, ok;
        if (!sv || !pv) {
            av_free(sv);
            av_free(pv);
            return 0;
        }
        memcpy(sv, t->st, nst * sizeof(*sv));
        for (i = 0; i < t->nheld; i++)
            pv[i] = t->held[i].path;
        window_resolved(d, t, 1);
        ok = t->st[vs].res == 1 && t->win_big;
        if (ok) {
            tl_aud_count(d, t, 0, &n_cross, &n_flow, &hk_w);
            ok = !n_cross && n_flow && tl_video_alone(d, t);
        }
        if (!ok) {
            memcpy(t->st, sv, nst * sizeof(*sv));
            for (i = 0; i < t->nheld; i++)
                t->held[i].path = pv[i];
            t->win_big = wb;
        }
        av_free(sv);
        av_free(pv);
        return ok;
    }
}

/* close_window's partner count (shared with tl_early_close, T-636): audio streams that crossed with the video (n_cross)
 * and audio streams that flowed or hold packets (n_flow); hk_w = a kept hole's silence (T-579 wall evidence) */
static void tl_aud_count(const DemuxArgs *d, const PtvTimeline *t, int sil_out, int *n_cross, int *n_flow, int64_t *hk_w)
{
    int si, vs = d->vstream;
    for (si = 0; si < t->nst; si++) {
        const TlStream *s = &t->st[si];
        if (!s->dense || si == vs)
            continue;
        if (d->ifmt->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO && ((flowing(t, s) && !sil_out) || has_held(t, si)))
            (*n_flow)++;
        /* 2.2 T-451: a partner of a program event crossed by the video's amount — an audio crossing the other way in the
         * same window (its return leg while the video's step arrives) is no partner: taken as one, the video's -14768 s
         * departure and the audio's +14768 s return made a "step back erased" (sync_excursion: audio dead after) */
        if (s->res == 1 && vs >= 0 && vs < t->nst && t->st[vs].res == 1) {
            const TlStream *v = &t->st[vs];
            int64_t jv = v->new_first_us - (v->old_end_us + (v->step_us ? v->step_us : 20000));
            int64_t ja = s->new_first_us - (s->old_end_us + (s->step_us ? s->step_us : 20000));
            /* 2.2.1 T-481: an audio that already kept this outage's hole alone (its first packets after it, within its own
             * silence) shows only the rest of the step here — the same outage, one program event: its kept hole counts
             * (vt-t479v: video +6.04 s, the audio +2.84 s kept then +3.02 s — a 4.6 s video PTS hole as two events) */
            int64_t hk = s->hk_wc && t->open_wc - s->hk_wc <= 3000000 ? s->hk_us : 0;
            if (llabs(ja - jv) <= FFMAX(TL_SAME_US, llabs(jv) / 1000) ||
                (hk && llabs(ja + hk - jv) <= FFMAX(TL_SAME_US, llabs(jv) / 1000)))
                (*n_cross)++;
        } else if (s->res == 1)
            (*n_cross)++;
        else if (vs >= 0 && vs < t->nst && t->st[vs].res == 1 && s->hk_wc && t->open_wc - s->hk_wc <= 3000000) {
            /* 2.3 T-579 (one hole, one behaviour: proposed 2026-12-11, owner "ok, continue" 2026-12-13): the audio kept this outage's hole alone before the
             * window opened (its first packets after it, within its own silence) and flows on its new path — it does not
             * cross here, but it is the video's partner all the same: one program event, as when the video crosses first.
             * Taken as no partner, the video went out "single-stream step, labels as sent": no D decision, a deep queue
             * waited the hole out behind the house (sync_gap_3 under a fast-source backlog: [PTV-FQBP] -> [PTV-FRAMEQ]) */
            const TlStream *v = &t->st[vs];
            int64_t jv = v->new_first_us - (v->old_end_us + (v->step_us ? v->step_us : 20000));
            if (llabs(s->hk_us - jv) <= FFMAX(TL_SAME_US, llabs(jv) / 1000)) {
                (*n_cross)++;
                *hk_w = FFMAX(*hk_w, s->hk_sil);   /* its silence is wall evidence of the same outage (below) */
            }
        }
    }
}

static int window_resolved(DemuxArgs *d, PtvTimeline *t, int final)
{
    int si, all = 1, r, retleg = 0;
    int64_t cross = AV_NOPTS_VALUE, jt = 0;
    r = classify_stream(t, t->trig, final, AV_NOPTS_VALUE);
    if (r == 1) {
        const TlStream *ts = &t->st[t->trig];
        cross = ts->old_end_us;
        jt    = ts->new_first_us - (ts->old_end_us + (ts->step_us ? ts->step_us : 20000));
        /* big = a step the input's wall silence does not explain: any step back beyond TL_BIG_US, a forward step beyond
         * the trigger's own silence by more. A hole (J ~ W) is no relabel: its window closes on its evidence as before
         * (rc3 verification: a 10 s gap held 3 s for a partner it never needed — 305 packets, A/V PID dark 3.1 s and
         * flashes without their beep on sync_gap / ac3_gap). No wall evidence (armed bank / deep prime): backward only */
        int     nowall = atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0 || (int64_t)g_preroll_ms >= 4000;
        int64_t wt = FFMAX(ts->last_wc ? t->open_wc - ts->last_wc : 0,
                           t->gap_end_wc && t->open_wc - t->gap_end_wc <= 1000000 ? t->gap_us : 0);
        t->win_big = jt < -TL_BIG_US || (!nowall && jt - wt > TL_BIG_US);
        /* 2.2.1 T-463: an audio coming back from a clock of its own (its big repair, about the same step) is the return
         * leg — no partner to wait for: the window held the audio 3 s, banked as a stall (Fashion 2026-11-13 01:01:38) */
        retleg = d->ifmt->streams[t->trig]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO && own_off(ts) &&
                 llabs(jt - own_off(ts)) < TL_SAME_US;   /* (T-480: or back from the clock it is muted on) */
        /* 2.2.1 T-463: an audio's big step while the video shows pictures on its old path is decided at once (a clock of
         * its own, repaired on the stream): a video following by the same step later undoes the repair with its own
         * program event (close_window). Waiting up to 2 s for it held the audio 1.8 s (a mosaic's other slots then lost
         * 150 ms of sound at the release); a video silent at the step (T-433) is still waited for */
        if (t->win_big && d->ifmt->streams[t->trig]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO &&
            d->vstream >= 0 && d->vstream < t->nst && t->st[d->vstream].win_passed && !t->st[d->vstream].pass_wc &&
            !has_held(t, d->vstream) &&   /* (not on a stale picture after a silence: an outage's return, T-433) */
            ts->new_last_us - ts->new_first_us >= TL_PASS_US)   /* its new run goes on: no short run of its own
                                                                * that comes back (vt-arun: 0.1 s, repaired for good) */
            retleg = 1;
    }
    else if (r != 2)
        return final;
    if (r == 2)
        return 1;                              /* the trigger was one corrupt run: nothing else to wait for */
    for (si = 0; si < t->nst; si++) {
        TlStream *s = &t->st[si];
        if (si == t->trig || !s->dense)
            continue;
        if (!partner(d, t, si) && !(final && has_held(t, si)))
            continue;                          /* not flowing before the event: no partner to wait for */
        r = classify_stream(t, si, final, cross);
        /* T-463: an audio already repaired for this very step (it stepped first, alone) has crossed — nothing to wait for */
        if (r == 0 && own_off(s) && jt && llabs(own_off(s) + jt) < TL_SAME_US)
            continue;
        if (r == 0 && partner(d, t, si) && !retleg)
            all = 0;
    }
    return all || final;
}

static int64_t input_wall_gap(PtvTimeline *t, int64_t first_new_wc)
{
    int64_t w = 0, prev = AV_NOPTS_VALUE;
    int i;
    if (t->gap_end_wc && t->open_wc - t->gap_end_wc <= 1000000)
        w = t->gap_us;                         /* the silence the window opened behind (the PES tail came first) */
    for (i = 0; i < t->nheld && t->held[i].wc <= first_new_wc; i++) {
        if (prev != AV_NOPTS_VALUE && t->held[i].wc - prev > w)
            w = t->held[i].wc - prev;
        prev = t->held[i].wc;
    }
    return w >= g_gap_min_us ? w : 0;
}

static int release(DemuxArgs *d, PtvTimeline *t, int64_t k_old, int64_t k_new, int prog_event,
                   int64_t va_us, int64_t vb_us)
{
    int i, ret = 0;
    for (i = 0; i < t->nheld; i++) {
        TlPkt *h = &t->held[i];
        AVPacket *p = h->pkt;
        int64_t k = k_old;
        h->pkt = NULL;
        if (h->path == 2) {
            t->drop_n++;
            av_packet_free(&p);
            continue;
        }
        if (h->si < t->nst && h->s_us != AV_NOPTS_VALUE)
            t->st[h->si].chk_gone = 0;
        /* T-480: a muted stream's packets were held and classified like any other; they are not sent — its new run by
         * the state this window decided, the packets before it by the state it opened in */
        if (h->si < t->nst && t->st[h->si].dense &&
            (((h->path == 1 && t->st[h->si].res == 1) || h->path == 3) ? t->st[h->si].mute : t->st[h->si].mute_old)) {
            t->mute_n++;
            av_packet_free(&p);
            continue;
        }
        if (h->s_us != AV_NOPTS_VALUE && h->si < t->nst && t->st[h->si].dense) {
            if ((h->path == 1 && t->st[h->si].res == 1) || h->path == 3) {
                k = k_new + t->st[h->si].rep_new;   /* labels + repair (relabel adds k_to - k_from) */
                if (t->st[h->si].rl_mark) {
                    p->flags |= PTV_PKT_FLAG_RELABEL;
                    t->st[h->si].rl_mark = 0;
                }
                if (t->st[h->si].ask_mark) {
                    p->flags |= PTV_PKT_FLAG_ASK;
                    p->opaque = t->st[h->si].ask_mark;
                    t->st[h->si].ask_mark = NULL;
                }
            }
            if (prog_event && h->path != 3 && !t->st[h->si].await_new &&
                d->ifmt->streams[h->si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
                int64_t end = h->s_us + pkt_dur_us(d, p), lim = vb_us;
                const TlStream *s = &t->st[h->si];
                if (s->chk_joint)             /* T-735: ... not after a hole of its own: only what its old sound covers */
                    lim = FFMIN(lim, s->old_end_us + s->step_us + k_old - k_new);
                /* the sound after the last old picture / before the first new one belongs to the erased span */
                if ((k == k_old && h->s_us >= va_us) || (k == k_new && end <= lim)) {
                    t->drop_n++;
                    av_packet_free(&p);
                    continue;
                }
            }
        } else if (prog_event && h->s_us != AV_NOPTS_VALUE) {
            /* sparse: the nearer side; held in a step-back window they were read after the step began: the new one */
            k = vb_us < va_us || llabs(h->s_us - vb_us) < llabs(h->s_us - va_us) ? k_new : k_old;
        }
        relabel(d, p, h->k_at, k);
        if (ret >= 0)
            ret = ptv_demux_dispatch(d, p);
        else
            av_packet_free(&p);
    }
    t->nheld = 0;
    return ret;
}

/* 2.3 v2: a program event decides the program delay D for its new content, from the house position (the output tick on
 * air now F, the base cushion P). The first new picture S keeps the delay it has if its slot S - h0 + D lies on the
 * house's future within the cushion it may legitimately run ahead (0 .. max(P, bank) + 2 ticks). Late content (a pause,
 * a late return) moves D by its lateness only (the picture on the next tick, its pause kept as delay); content further
 * ahead (a lead the source banked) gives the lead back down to P after the next tick. Every stream reads the same D by its own label (ptv_pmap_us) */
static void tl_pmap_decide(DemuxArgs *d, PtvTimeline *t, int64_t s_new, int64_t held_us, const char *cls)
{
    int64_t tk = atomic_load_explicit(&g_house_tick_us, memory_order_relaxed);
    /* the house where it stood when the first new picture ARRIVED: the window held it since (a lone picture held through
     * the next silence read that silence as its lateness — sync_storm: D +23.5 s, then back at the next event) */
    int64_t F  = atomic_load_explicit(&g_house_out_us, memory_order_relaxed) - FFMAX(held_us, 0);
    int64_t P  = atomic_load_explicit(&g_rj_prime_us, memory_order_relaxed);
    int64_t bk = atomic_load_explicit(&g_bank_us, memory_order_relaxed);
    int64_t c, dold, L, x, dn, h0 = AV_NOPTS_VALUE;
    char why[160];

    if (d->h0) {
        pthread_mutex_lock(d->h0_lock); h0 = *d->h0; pthread_mutex_unlock(d->h0_lock);
    }
    if (tk <= 0 || h0 == AV_NOPTS_VALUE || s_new == AV_NOPTS_VALUE)
        return;                                 /* the clock has not started: D = 0 from the first picture */
    c    = s_new - h0;
    dold = ptv_pmap_ticks(AV_NOPTS_VALUE);      /* the delay on air now (a label stepped back finds an older segment) */
    L    = c + ptv_pmap_t2us(dold) - (F + tk);
    /* "far ahead" is the clock's own bound (its resync: picture far ahead of the house), ONE rule: the cushion it keeps
     * (base, bank, the current tier) + 2 s. At + 2 ticks the normal arrival lead (cushion + 50-200 ms of pipeline:
     * 123 of the 185 "ahead" writes of the 2.3.0-pre1 gate at 1.02-1.3 s) moved D by -0.1..-0.25 s at most first events,
     * the sound stepped back at the door and the slips walked D up again (vt-ap-ownp/sync_vfirst_8: 3.5 s of sound
     * trimmed, the audio PID dark 2.8 s) */
    if (L >= 0 && L <= FFMAX(FFMAX(P, bk), (int64_t)g_curt.cur_sp * tk) + 2000000)
        return;
    if (L < 0)                                  /* late: the delay grows by its lateness, the picture on the next tick */
        dn = dold + ptv_pmap_us2t(-L + tk - 1);
    else {                                      /* far ahead: the lead given back down to the base cushion */
        x  = F + tk + P - c;
        dn = x >= 0 ? ptv_pmap_us2t(x + tk / 2) : -ptv_pmap_us2t(-x + tk / 2);
    }
    snprintf(why, sizeof(why), "in%d event #%"PRId64" %s: new content %s the house by %.3f s", d->rsync_slot,
             t->ev_n, cls, L < 0 ? "behind" : "ahead of", (L < 0 ? -L : L) / 1e6);
    ptv_pmap_set(s_new, dn, why);
}

static int close_window(DemuxArgs *d, PtvTimeline *t)
{
    int si, vs = d->vstream, n_aud_cross = 0, n_aud_flow = 0, prog_event = 0, dmg = 0;
    int64_t k_old = t->k_us, k_new = t->k_us, J = 0, W = 0, keep = 0, erase = 0, fd = 0, dspan = 0, hk_w = 0;
    int64_t va = AV_NOPTS_VALUE, vb = AV_NOPTS_VALUE, first_new_wc = INT64_MAX, nw = av_gettime_relative(), vref = 0;
    const char *cls = "outlier";
    /* T-431: a partner silent through the whole TL_WIN_SIL_US window no longer flows — no partner to wait for (a video
     * that crossed alone is then a program event, as with no audio flowing); its next packet re-seeds its path */
    int sil_out = nw - win_from(t) >= TL_WIN_SIL_US;
    int ret;

    window_resolved(d, t, 1);
    t->reacq_pend = 0;
    for (si = 0; si < t->nst; si++)
        t->st[si].mute_old = t->st[si].mute;
    tl_aud_count(d, t, sil_out, &n_aud_cross, &n_aud_flow, &hk_w);
    for (si = 0; si < t->nheld; si++)
        if (t->held[si].path == 1 && t->held[si].wc < first_new_wc)
            first_new_wc = t->held[si].wc;
    /* 2.2.1 T-463: the video opened this window with a big step (win_big: back, or forward beyond its own silence) — the
     * video decides the program event alone. A flowing audio that has not crossed with it (yet) is old content after the
     * cut: its held packets go out on the old offset and it is awaited
     * on its new path (below). Waited for, a partner's own small run decided the window: PATRIOT-World_Harvest_Television
     * cow-2 2026-11-12 23:00 CST — the video -41789 s, the audio a +0.12 s hiccup, its crossing 0.5 s later: the video went
     * out "labels as sent", hs +8.6 h, ~12 dups/s. Not when an audio flowed into the span a forward step skipped: that is
     * the video's own hole (sync_vnull: its PES tail reads its silence ~0, the step "big"). The awaited audio's old-path
     * sound goes on on the old offset (release, ingest): the source's audio clock lags its restart, the sound does not */
    if (vs >= 0 && vs < t->nst && t->st[vs].res == 1 && !n_aud_cross && n_aud_flow && !after_outage(t)) {
        const TlStream *v = &t->st[vs];
        int64_t jv = v->new_first_us - (v->old_end_us + (v->step_us ? v->step_us : 20000));
        int vdec = tl_video_alone(d, t);
        for (si = 0; si < t->nst && vdec; si++) {
            TlStream *s = &t->st[si];
            if (!s->dense || si == vs || d->ifmt->streams[si]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO)
                continue;
            /* it stepped first, alone, and was repaired as a clock of its own: the video now follows by the same step —
             * the audio is on the new path already, undo its repair (its held packets are new content: path 3) */
            if (took_step(d, t, si, jv)) {
                undo_big_repair(t, s, si);
                continue;
            }
            /* a run of its own (a hiccup at the switch, or an unrelated step): not the video's step — a small one is old
             * content, a big one is dropped; either way the audio is awaited on the video's new path */
            if (s->res == 1) {
                if (llabs(s->new_first_us - (s->old_end_us + (s->step_us ? s->step_us : 20000))) >= TL_BIG_US) {
                    int i;
                    for (i = 0; i < t->nheld; i++)
                        if (t->held[i].si == si && t->held[i].path == 1)
                            t->held[i].path = 2;
                }
                s->res = 0;
            }
        }
        if (vdec)
            n_aud_flow = 0;
    }
    if (vs >= 0 && vs < t->nst && t->st[vs].res == 1 && (n_aud_cross || !n_aud_flow)) {
        const AVStream *vst = d->ifmt->streams[vs];
        TlStream *v = &t->st[vs];
        int64_t vlw;
        fd = vst->avg_frame_rate.num > 0 ? av_rescale(AV_TIME_BASE, vst->avg_frame_rate.den, vst->avg_frame_rate.num)
                                         : FFMAX(v->step_us, 1);
        va = v->old_end_us + fd;               /* the end of the last old picture */
        vb = v->new_first_us;                  /* the first new picture */
        J  = vb - va;          /* exact: an erase makes the labels continuous (the first new picture one picture after the
                                * last old one = on the grid); only the KEPT part is whole pictures. Rounding J to pictures
                                * over-erased a sub-picture relabel (29.97: -120 ms read -133 ms) — a skipped tick, a 0.07 s
                                * video PTS hole per event (sync_bstep rich2997b) */
        /* W over the same span as J: J runs from the video's last old-path picture, so W counts from when that picture
         * arrived too — not only the latest silence. A content scrap between two outages, dropped as an outlier, cut W to
         * the second outage and erased 14 s of real loss as "flowing" (gate sync_storm 430 s: 15 s of pictures without
         * sound once the audio joined) */
        vlw = v->pass_wc ? v->pass_wc : v->last_wc;
        W  = (atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0 || (int64_t)g_preroll_ms >= 4000) ? 0 :
             FFMAX(input_wall_gap(t, first_new_wc),
                   vlw && first_new_wc != INT64_MAX && first_new_wc - vlw >= g_gap_min_us ? first_new_wc - vlw : 0);
        /* T-579: an audio partner that kept this hole alone carries its labels as sent: its silence counts as the outage's
         * wall too, so the video keeps the same hole (W short of J by a picture erased one: the sound 40 ms off after) */
        if (!(atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0 || (int64_t)g_preroll_ms >= 4000))
            W = FFMAX(W, hk_w);
        /* T-467: damage near the EVENT (the window's open), not its close — a big step's window waits up to 3 s for its
         * partner; counted from the close, the corrupt datagram at the step aged out and its lost picture was erased with
         * the step (an own-clock audio 40 ms late for good: vt-ap-ownp, the audio silent inside the window) */
        for (si = 0; si < t->nst; si++)
            if (t->st[si].res == 1 && d->ts_outl && si < d->nb_streams_open &&
                d->ts_outl[si].dmg_wc && t->open_wc - d->ts_outl[si].dmg_wc < W + 3000000)
                dmg = 1;
        if (J > 0) {
            /* damage hides lost content from the wall evidence (packets keep coming, pictures do not), but no more than
             * the damage phase lasted: one corrupt PES at a splice proved a 38 s "hole" on a relabel (gate sync_burstjump:
             * a 13 s video PTS hole) and 9094 s across a wrap (mvwrap jump_return_50). 2.2 T-451: the phase ends at its last
             * corrupt packet or where the event began — not at the window's close (a big step's window waits up to 3 s for
             * its partner; counted, 1.06 s of that wait was kept as a hole: sync_excursion mirror) */
            dspan = dmg && t->dmg_start_wc ? FFMAX(t->open_wc, t->dmg_seen_wc) - t->dmg_start_wc : 0;
            /* 2.2.1 T-486/T-467: the damage span (first corrupt packet .. the event's window) is an UPPER bound of the
             * pictures lost — it includes how late the step's packet came. Above one picture: the whole pictures inside
             * it, not rounded up (vt-ap-ownp: one lost picture, a 61 ms span read as 2 — 80 ms kept, the muted audio's
             * adopted offset 40 ms early; a few ms of regulator timing flipped it run to run). The wall evidence W keeps
             * its rounding: real silence */
            {
                int64_t kd = dspan < fd ? (dspan + fd / 2) / fd * fd : dspan / fd * fd;
                keep = FFMIN(J, FFMAX((W + fd / 2) / fd * fd, kd));
            }
            /* 2.2.1 T-463: an audio that did not step and was not damaged flowed through the event — the damage span is
             * only an upper bound of the pictures lost: whole pictures, not rounded up (vt-vonly: one lost picture kept
             * as an 80 ms hole, the audio on its own clock 40 ms early after) */
            if (dspan > W) {
                for (si = 0; si < t->nst; si++) {
                    const TlStream *s = &t->st[si];
                    if (s->dense && si != vs && s->res != 1 &&
                        d->ifmt->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO && flowing(t, s) && !sil_out &&
                        !(d->ts_outl && si < d->nb_streams_open && d->ts_outl[si].dmg_wc &&
                          t->open_wc - d->ts_outl[si].dmg_wc < 3000000)) {
                        keep = FFMIN(J, FFMAX((W + fd / 2) / fd * fd, dspan / fd * fd));
                        break;
                    }
                }
            }
            erase = J - keep;
        } else {
            /* a step back while the input flowed: the new content follows on directly. After a wall gap it is a new
             * domain (an origin restart): the output already filled the gap (bars / silence), so the gap is kept and the
             * new content follows it — kept 0 put it 20 s behind the hold fill, which dropped the returning audio and
             * the copied AC-3 until the labels caught up (gate sync_ac3_kill_return_20, mosaic kill_return_20) */
            keep  = W ? (W + fd / 2) / fd * fd : 0;
            erase = J - keep;
        }
        k_new = k_old - erase;
        prog_event = 1;
        cls = J > 0 && keep == J ? "hole kept" : keep && J > 0 ? "hole, flowing part erased" : J > 0 ? "relabel erased" :
              keep ? "new domain, gap kept" : "step back erased";
        /* 2.2.1 T-476 (owner 2026-11-15: follow the content, as an encoder re-stamping each stream across a timestamp break):
         * a pure erase of a step BACK (the input flowed: no wall gap with arrivals as evidence, no damage, nothing kept) makes the VIDEO continuous; an audio that
         * stepped with it by a different amount keeps the difference as a lip-sync error unless its own step is erased on
         * it too. Its own exact step = first new label - (last old label + one PES). vt-info-a85 sync_bstep: video -120 /
         * audio -85 ms at 3 points, content continuous -> +35 ms each, +105 ms for good. Once per event, bounded (5-500 ms;
         * below 5 ms is the PES grid), through the stream's relabel repair (rep_us, bound 2 s); an audio stepping back
         * further than the video could repeat content -> the T-087 content check reads the seam (as a single-stream relabel) */
        /* backward only, and only while arrivals are evidence: under a bank / deep prime W is forced to 0, so "no wall gap"
         * proves nothing (rich2997long-t389 sync_storm_2, dev2: +3.5 s stall steps under the bank, the audio's PES grid
         * read as its own step -81 / +49 ms — lip sync -30 ms) */
        /* rc8 (rc7 review + TruBlue measurement): only a SUB-SECOND joint step is a stitched source's relabel (content
         * continuous: a85, labels backed up 120 / 85 ms). A step of seconds is a cut or a loop splice where each stream
         * was cut at its own point (TruBlue: -120 .. -1688 s, audio 65-165 ms off the video's step every few minutes,
         * in sync by the program erase) — erasing each stream by its own step there put the audio 65-165 ms off */
        if (!keep && !W && !dmg && J < 0 && J > -1000000 &&
            !(atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0 || (int64_t)g_preroll_ms >= 4000)) {
            for (si = 0; si < t->nst; si++) {
                TlStream *s = &t->st[si];
                int64_t ja, rn;
                if (!s->dense || si == vs || s->res != 1 || s->mute || s->rep_big ||
                    d->ifmt->streams[si]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO || !s->step_us)
                    continue;
                ja = s->new_first_us - (s->old_end_us + s->step_us);
                rn = J - ja;
                if (llabs(rn) < 5000 || llabs(rn) > 500000 || llabs(s->rep_us + rn) > 2000000)
                    continue;
                /* 2.4.3 T-735: sound LOST in front of us at such a step leaves its labels true: erased, it was 352 ms early for good
                 * (glo-8 AlrightTV 2026-12-31: video -0.12, sound +0.23 s). The labels do not tell which of the two it was:
                 * as sent, the place against the pictures answers (chk_step). Too small a difference for that: as before */
                if (llabs(rn) >= TL_CHK_JOINT && chk_on(d, si)) {
                    s->chk_joint = -rn;
                    s->chk_new   = 1;
                    continue;
                }
                s->rep_new = rn;
                s->rep_us += rn;
                {   /* rc8 (rc7 review, high): the erase is the stream's own relabel — sensor-neutral, like a judged
                     * relabel (rl_neutral_us). Posted to the ledger alone, the sync check read -rn and STEPPED it 3 s later
                     * (rc7 gate vt-info-a85: "STEPPED +35 ms" after each of the 3 erases) */
                    int j;
                    for (j = 0; j < d->n_audio; j++)
                        if (d->astream[j] == si && d->aglobal[j] >= 0 && d->aglobal[j] < PTV_MAX_AUDIO)
                            atomic_fetch_add_explicit(&g_rl_force_us[d->aglobal[j]], rn, memory_order_relaxed);
                }
                av_log(NULL, AV_LOG_WARNING, "[PTV-TL] in%d stream %d: its own step %+.3f s vs the program's %+.3f s, the "
                       "input flowing — the difference erased on the stream (%+.3f s)\n", d->rsync_slot, si, ja / 1e6,
                       J / 1e6, rn / 1e6);
            }
        }
        /* the new content resumes at a keyframe only where content was lost (a hole, damage): a relabel while the input
         * flowed keeps the bitstream's references — dropping to the next keyframe left ~1 s video PTS holes (sync_bstep) */
        /* 2.2.1 T-474: a KEPT hole lost content too (erase 0): the first new picture was a P-frame decoded against the
         * last pre-outage reference — the frozen picture flashed back on air after the bars (vt-vsw-bars: one picture of
         * content 26.92 s, then the I-frame 1 picture later). Like a receiver after a discontinuity: wait for a keyframe */
        if ((erase || keep) && (W > 0 || dmg) && !d->drop_until_kf && g_drop_until_kf) {
            int i;
            for (i = 0; i < t->nheld; i++)
                if (t->held[i].si == vs && t->held[i].path == 1) {
                    if (!(t->held[i].pkt->flags & AV_PKT_FLAG_KEY)) {
                        d->drop_until_kf = 1;  /* the new content resumes at a keyframe */
                        d->kf_arm_us     = nw;
                        d->kf_arm_vdrop  = d->vdrop;
                    }
                    break;
                }
        }
    } else {
        /* T-463: the pictures ran on through this window — the video did not step, or stepped less than TL_BIG_US */
        const TlStream *v = vs >= 0 && vs < t->nst ? &t->st[vs] : NULL;
        int vrun = v && v->dense && v->ok &&
                   (v->res == 1 ? llabs(v->new_first_us - (v->old_end_us + (v->step_us ? v->step_us : 20000))) < TL_BIG_US
                                : v->win_passed || flowing(t, v));
        for (si = 0; si < t->nst; si++) {
            TlStream *s = &t->st[si];
            int64_t js, step = s->step_us ? s->step_us : 20000;
            int big;
            if (s->res != 1)
                continue;
            cls = "single-stream step, labels as sent";
            if (d->ifmt->streams[si]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO)
                continue;
            js  = s->new_first_us - (s->old_end_us + step);
            /* 2.2.1 T-463: an audio stream alone moving its labels by more than TL_BIG_US while the pictures run on is a
             * clock of its own (a source switching the audio to another encoder's clock and back), not loss: repaired on
             * the stream like a relabel, unbounded, damaged or not (the switch itself corrupts a PES); its return leg
             * (about its repair back) undoes it exactly. A step back always; forward only beyond the stream's own wall
             * silence (+ the bank / deep prime, under which arrivals are no evidence) — a dead audio PID is loss, padded.
             * Labels as sent, live-transcoder Fashion 2026-11-13: the audio +10313 s for 3 s was padded as loss → hs
             * +10313 s for good, RSS +2 GB */
            {
                int     ret_leg = s->rep_big && llabs(js - s->rep_big) < TL_SAME_US;
                int64_t slack   = 0;
                if (atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0 || (int64_t)g_preroll_ms >= 4000)
                    slack = FFMAX(atomic_load_explicit(&g_bank_us, memory_order_relaxed), (int64_t)g_preroll_ms * 1000);
                /* 2.2.1 T-475: no clock of its own right after the INPUT was silent (an input-wide gap ended <= 3 s before
                 * this window) or while the input holds — the pictures were not running: a restart / return after an
                 * outage is the other rules' business (as up to rc1). After an outage the audio's pre-gap PES tail is
                 * taken as a crossing at the return, its last path packet looks recent and its own silence reads ~0: rc2/
                 * rc3 repaired a 12 s hole's audio return as a clock of its own (+11.9 s, lip sync -11925 ms for good:
                 * std sync_gap_12; 2.2.0/rc1: loss), and cow-1 Adrenaline+ (rc2, 2026-11-13 14:45) a source restart
                 * after a stall (-18.0 / +51.4 / -5.5 s audio-only steps): lip sync +65 s until the next restart */
                int quiet_in = after_outage(t);
                big = !quiet_in && vrun && (ret_leg || js < -TL_BIG_US ||
                               (js > TL_BIG_US && js - stream_silence(t, s, si) - slack > TL_BIG_US));
            }
            /* 2.2.1 T-480 (owner 2026-11-14: mute like a frame sync; no stream carries a big offset of its own): the
             * question is not "did the audio step alone" but "is it on the program clock after the step" — its labels
             * within TL_CLK_US of its own A/V label offset to the video's path. On it: labels as sent, nothing muted, a
             * big offset it held undone exactly (RAV mosaic 2026-11-14 05:59:59, rc3: after a 2.97 s hole slot in3's audio
             * sent its pre-hole PES tail, then stepped +2.923 s TO the live position its pictures were on already — rule
             * B "repaired" it: lip sync +2.9 s, sync_check restart). Off it (Fashion: +10313 s for 3 s): muted — its new
             * run is not sent, the absence watch fills the track with silence at once (ptv_tl_muted), and it is followed
             * on its own clock until a step brings it back (here), the video steps to it (undo_big_repair), its packets
             * read on the program clock again or TL_MUTE_US passed (ptv_tl_ingest) */
            if ((big || s->mute) && tl_mute_on()) {
                int64_t eu = s->new_last_us, ew = nw, off = 0;
                run_end(t, si, &eu, &ew);
                int judged = clk_off(d, t, si, eu, ew, 1, &off) && s->clk_ok;
                /* 2.3 T-673: the offset is read at the arrival: sound that comes late reads behind its reference, and a
                 * reference learned from late sound makes sound on time read ahead of it. A delay never puts sound ahead of
                 * where it lies on time (clk_top): a forward step that lands there or behind is lost sound in a late stream,
                 * no clock of its own. Within TL_LATE_US of a pause its labels ran on through clk_top may not be known yet
                 * (never on time so far): then not ahead of the pictures. (glo-1 / glo-8 Fe_TV 2026-12-23: nothing on the
                 * audio PID for 9-15 s, then the backlog, 5.4 s of it missing. The step over the missing part was muted, its
                 * offset adopted, again at every hole: -902 s, silent for hours with half the sound on time) */
                int64_t top = s->bk_wc && nw - s->bk_wc < TL_LATE_US ? FFMAX(s->clk_top, 0) : s->clk_top;
                int late = judged && js > 0 && (s->mute || s->rep_big ? clk_near(s, off) :
                                                off + s->clk_ref <= top + TL_CLK_US);
                if (late || (judged && llabs(off) <= TL_CLK_US)) {
                    cls = s->mute || s->rep_big ? "audio back on the program clock, labels as sent" :
                          llabs(off) <= TL_CLK_US ? "single-stream step onto the program clock, labels as sent" :
                                                    "single-stream step not ahead of the pictures (late sound, a part of it "
                                                    "lost), labels as sent";
                    /* T-675: ... no step against the pictures: it would be added to a question still open, and no place
                     * answers the sum. The step in question returning is one, by the tolerance of its answer (as much sound lost
                     * reads the same: then no place answers it, said so) */
                    s->chk_lost = js > 0 && !s->mute && !s->rep_big &&
                                  !(s->chk == TL_CHK_OPEN && llabs(s->chk_s + js) <= chk_tol(s->chk_s));
                    s->rep_new  = -s->rep_big;
                    s->rep_us  -= s->rep_big;
                    s->rep_big  = 0;
                    s->mute     = 0;
                    s->mute_rep = 0;
                } else {
                    cls = "audio off the program clock under running pictures, muted";
                    if (!s->mute) {
                        s->mute     = 1;
                        s->mute_wc  = nw;
                        s->mute_rep = 0;
                        s->near_wc  = 0;
                    }
                    if (js < 0)
                        s->clk_top += js;     /* T-673: labels that step back lose no sound: it lies on time that much lower */
                    s->mute_rep -= js;
                }
                av_log(NULL, AV_LOG_WARNING, "[PTV-TL] in%d stream %d: %s — step %+.3f s, %+.3f s from the program clock "
                       "(band %.1f s)\n", d->rsync_slot, si, s->mute ? "MUTED" :
                       late && llabs(off) > TL_CLK_US ? "late sound" : "on the program clock", js / 1e6,
                       off / 1e6, TL_CLK_US / 1e6);
                continue;
            }
            if (!big && d->ts_outl && si < d->nb_streams_open && d->ts_outl[si].dmg_wc && nw - d->ts_outl[si].dmg_wc < 3000000)
                continue;
            /* design invariant 6, the 0.9.16.4 rule: one audio stream stepping BACK on clean audio is a relabel (its sound
             * runs on) — repaired on that stream, never a map event; the same stream stepping forward again by about the
             * repair is its return leg and undoes it (T-080 B2: -X/+X nets to zero). Any other forward step is that
             * stream's own loss: labels as sent, the audio door pads it. Gate std/sync_arelabel: -300 ms without it */
            /* from 150 ms: a few frames back is the PES interpolation's own jitter (the next PES's label lands under the
             * interpolated cursor), no relabel — repaired, GYF's audio moved +95 ms (43-75 ms steps, labels as sent: the
             * overlap is absorbed). The relabel keys step 300 / 600 ms */
            if (big) {
                s->rep_new = -js;
                if (llabs(s->rep_big + s->rep_new) < 500000)
                    s->rep_new = -s->rep_big; /* the return leg: back to no repair, not a residue of the two PES grids */
            } else if (js < -150000) {
                /* 2.3 T-603: "its sound runs on" needs the pictures running on past it (tl_witness) when an audio opened
                 * the window; else the step is no proven relabel: labels as sent (t583s: the sound back 12 s before its
                 * pictures after an outage, its new run 221 ms under its old end — repaired, lip sync +243 ms for good).
                 * No video, a video-opened window, or a step past the repair bound (2 s, labels as sent below): as before */
                if (js <= -2000000 || vs < 0 || vs >= t->nst || t->trig == vs ||
                    d->ifmt->streams[t->trig]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO || chk_on(d, si) ||
                    tl_witness(t, vs, t->st[t->trig].old_end_us, tl_run_wc(t, si, vs))) {
                    /* 2.4 T-656 (g_afs): a stereo -> mono switch sends 170 ms of sound again: repaired as a relabel, the
                     * sound was +192 ms late for good. Labels as sent, checked against the pictures (chk_step).
                     * T-658: with or without the witness: sound sent seconds ahead of its pictures never has one in the
                     * window (4 s ahead, a -300 ms relabel: off for good, lipsync= +0); its place answers both */
                    if (chk_on(d, si))
                        s->chk_new = 1;
                    else
                        s->rep_new = -js;
                } else {
                    int j, rep = 0;
                    s->wit_no = 1;
                    for (j = 0; j < t->nst; j++)
                        rep |= t->st[j].dense && t->st[j].res == 1 && t->st[j].rep_new > 0;
                    if (!rep)                 /* (another audio repaired: the headline stays its; the brackets tell) */
                        cls = "single-stream step back without the pictures running on past it, labels as sent";
                }
            }
            else if (js > step && s->rep_us - s->rep_big > 0)
                s->rep_new = -FFMIN(js, s->rep_us - s->rep_big);
            if (!big && llabs(s->rep_us - s->rep_big + s->rep_new) > 2000000)
                s->rep_new = 0;               /* bounded: a repair that keeps growing is no relabel (labels as sent) */
            if (!big && s->rep_new > 0 && g_rlcheck) {
                /* T-087: the audio thread checks the content across the seam (relabel or repeat) and the sensor reads it
                 * accordingly, as after the demux absorber's backward erase this replaces */
                int j;
                for (j = 0; j < d->n_audio; j++)
                    if (d->astream[j] == si && d->aglobal[j] >= 0 && d->aglobal[j] < PTV_MAX_AUDIO) {
                        int g = d->aglobal[j];
                        atomic_store_explicit(&g_rl_step_us[g], s->rep_new, memory_order_relaxed);
                        atomic_store_explicit(&g_rl_wc[g], nw, memory_order_relaxed);
                        atomic_fetch_add_explicit(&g_rl_seq[g], 1, memory_order_relaxed);
                        s->rl_mark = 1;
                    }
            }
            if (s->rep_new) {
                s->rep_us += s->rep_new;
                if (big)
                    s->rep_big += s->rep_new;
                if (!big && s->rep_new < 0 && chk_on(d, si)) {
                    /* T-659: the repair was sensor-neutral (a relabel, below at its answer), so is taking it back: left in,
                     * lipsync= read +600 ms for good with the sound in sync. And it is a question like any step back: the
                     * labels returned (its place stays), or sound was lost under them (its place moves by it: repaired again) */
                    s->chk_ret = s->rep_new;
                    s->chk_new = 1;
                    rep_neutral(d, si, s->rep_new);
                }
                cls = big ? (s->rep_big ? "single-stream clock step under running pictures, repaired on the stream" :
                                         "single-stream clock step back, repair undone") :
                      s->rep_new > 0 ? "single-stream relabel, repaired on the stream" :
                                       "single-stream return leg, repair undone";
            }
        }
    }
    /* 2.2.1 T-463: a program event that moved the offset by a clock step: a flowing audio that did not cross with the video
     * (yet) is awaited on its new path, the video's step ahead of its old one (ingest) — taken on its old path with the new
     * offset, its later crossing went out a second time as a single-stream step */
    /* T-464: an audio still awaited from an earlier step takes this program event too. It is not classified here (its
     * packets go out before the window branch, the window's old_end_us is its AWAITED path): its old path stays where
     * it is, its awaited path moves by the video's step, its old offset by this event's move (close below). Re-awaited
     * from scratch it kept only this step and an old path = the awaited one (second restart inside the 5 s await) */
    if (prog_event && vs >= 0 && vs < t->nst && t->st[vs].res == 1) {
        const TlStream *v = &t->st[vs];
        int64_t jv = v->new_first_us - (v->old_end_us + (v->step_us ? v->step_us : 20000));
        for (si = 0; si < t->nst; si++)
            if (si != vs && t->st[si].await_j && t->st[si].res != 1) {
                t->st[si].await_j   += jv - keep;     /* the kept part is content both paths lost, not a clock step */
                if (t->st[si].aw_vref)            /* the video's reference stays continuous: progress so far kept */
                    t->st[si].aw_vref += jv - keep;
                t->st[si].await_more = 1;
            }
    }
    if (prog_event && llabs(erase) > TL_BIG_US && vs >= 0 && vs < t->nst && t->st[vs].res == 1 && !after_outage(t)) {
        const TlStream *v = &t->st[vs];
        int64_t jv = v->new_first_us - (v->old_end_us + (v->step_us ? v->step_us : 20000));
        for (si = 0; si < t->nst; si++) {
            TlStream *s = &t->st[si];
            /* 2.3 T-591: a run of its own here (a hiccup on its old path at the switch: a few frames lost to the corrupt
             * datagram) is not this step — with another audio crossing with the video, the T-463 rule above (no audio
             * crossed) did not take it, so it stayed "crossed" by its hiccup: its old-path packets went out on the NEW
             * offset, a +12844 s jump into the resampler, the sound dead 9 min until a sync_check restart (cow-2
             * PATRIOT-Racer_TV 2026-12-12 04:50, pre4: the video and the MP2 crossed together, the transcoded AC-3 lost
             * 0.128 s and crossed 0.28 s later). Old content like any audio that did not cross: awaited on the new path.
             * T-599: only with another audio crossing (n_aud_cross), as above; with none the T-463 sweep decides — it undoes
             * the clock of its own of an audio that stepped first, alone (muted), when the video steps onto it. Taken here,
             * that audio was awaited and its packets went out on the step it had already taken: -14768 s into the
             * resampler, the slot's sound dark 5.3 s (gate sync_excursion) */
            /* T-691: one that took it first, with a small hole of its own here: all of it on the new path, not the part after
             * the hole alone */
            if (n_aud_cross && s->dense && si != vs && !own_off(s) && !s->await_more && s->ah_wc &&
                d->ifmt->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO && took_step(d, t, si, jv)) {
                undo_big_repair(t, s, si);
                continue;
            }
            if (n_aud_cross && s->dense && si != vs && s->res == 1 && !s->await_more &&
                d->ifmt->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
                int64_t ja  = s->new_first_us - (s->old_end_us + (s->step_us ? s->step_us : 20000));
                int64_t hk  = s->hk_wc && t->open_wc - s->hk_wc <= 3000000 ? s->hk_us : 0;
                int64_t tol = FFMAX(TL_SAME_US, llabs(jv) / 1000);
                /* T-481: the rest of a hole it kept alone (the partner count above took ja + hk) is its crossing */
                if (llabs(ja) < TL_BIG_US && llabs(ja - jv) > tol && !(hk && llabs(ja + hk - jv) <= tol) &&
                    !took_step(d, t, si, jv)) {
                    s->res        = 0;
                    s->old_end_us = s->new_last_us;   /* its old path ends after the hiccup's packets */
                }
            }
            if (!s->dense || si == vs || s->res == 1 || s->await_more || d->ifmt->streams[si]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO ||
                !((flowing(t, s) && !sil_out) || has_held(t, si)))
                continue;
            if (took_step(d, t, si, jv)) {
                undo_big_repair(t, s, si);    /* it stepped first, alone: on the new path already (another audio crossed) */
                continue;
            }
            s->await_j   = jv ? jv : 1;
            s->await_new = 1;
        }
    }
    tl_event(t);
    {   /* 2.2.1 T-486: ONE av_log — the log mutex is per call, a status line could land inside a multi-call line */
        AVBPrint bp;
        av_bprint_init(&bp, 0, AV_BPRINT_SIZE_AUTOMATIC);
        av_bprintf(&bp, "[PTV-TL] in%d event #%"PRId64" (stream %d opened): %s", d->rsync_slot, t->ev_n, t->trig, cls);
        if (prog_event)
            av_bprintf(&bp, " — J %+.3f s, wall %.3f s%s, kept %.3f s, erased %.3f s (%"PRId64" pictures), k %+.3f s",
                       J / 1e6, W / 1e6, dmg ? " (damaged)" : "", keep / 1e6, erase / 1e6, fd ? erase / fd : 0,
                       k_new / 1e6);
        for (si = 0; si < t->nst; si++)
            if (t->st[si].dense && t->st[si].res == 1) {
                av_bprintf(&bp, " [s%d %+.3f s", si, (t->st[si].new_first_us - t->st[si].old_end_us) / 1e6);
                if (t->st[si].rep_new)        /* T-603: each stream's own remedy (two audios can differ) */
                    av_bprintf(&bp, ", repaired %+.3f s", t->st[si].rep_new / 1e6);
                else if (t->st[si].wit_no)
                    av_bprintf(&bp, ", the pictures did not run on past it");
                else if (t->st[si].chk_new)
                    av_bprintf(&bp, t->st[si].chk == TL_CHK_UNANSWERED ? ", not answered: lipsync= reads --" :
                               ", to be checked against the pictures");
                av_bprintf(&bp, "]");
            }
        av_bprintf(&bp, " window %.2f s, %d held", (av_gettime_relative() - t->open_wc) / 1e6, t->nheld);
        av_log(NULL, prog_event ? AV_LOG_WARNING : AV_LOG_INFO, "%s\n", bp.str);
        av_bprint_finalize(&bp, NULL);
    }

    if (prog_event && d->single && vs >= 0 && vs < t->nst && t->st[vs].res == 1 && vb != AV_NOPTS_VALUE) {
        int64_t wa = nw;                        /* when the first new picture arrived */
        for (si = 0; si < t->nheld; si++)
            if (t->held[si].si == vs && t->held[si].path == 1 && t->held[si].wc < wa)
                wa = t->held[si].wc;
        /* the label the new content goes out with: vb is a source label (s_us = pts - k), so + k_new — not
         * + (k_new - k_old), which is right only while k_old = 0: a second event (an excursion's return, a loop splice,
         * a step back and back) wrote D at a label k_old too low, behind every segment (sync_excursion: D +14767 s
         * for every label, the sound 4 h in the future, its PID dark for good) */
        tl_pmap_decide(d, t, vb + k_new, nw - wa, cls);
    }
    if (prog_event) {
        atomic_store_explicit(&t->prog_wc, nw, memory_order_relaxed);
        k_move(d, t, k_new - k_old);
        if (k_new != k_old) {
            ptv_vwait_rebase(d, vb, va, t->open_wc, t->open_pos, t->open_vn, av_rescale_q(k_new - k_old, AV_TIME_BASE_Q, (AVRational){ 1, 90000 }));
            t->ev_va = va;
            t->ev_dk = k_new - k_old;
            t->ev_wc = nw;
        }
    }
    for (si = 0; si < t->nheld; si++)         /* T-464: an awaited audio's own last arrival (the bound on e) */
        if (t->st[t->held[si].si].await_new && t->held[si].wc > t->st[t->held[si].si].last_wc)
            t->st[t->held[si].si].last_wc = t->held[si].wc;
    if (g_afs)
        chk_window(d, t, prog_event, J);
    ret = release(d, t, k_old, k_new, prog_event, va, vb);
    if (vs >= 0 && vs < t->nst)               /* T-464: the video's path end now (an awaited audio's paths follow it) */
        vref = t->st[vs].new_last_us;
    /* the paths go on where each stream ended */
    for (si = 0; si < t->nst; si++) {
        TlStream *s = &t->st[si];
        s->chk_joint = 0;
        if (!s->dense)
            continue;
        if (s->res == 1 && s->rep_new) {
            d->wrap_off[si] += av_rescale_q(s->rep_new, AV_TIME_BASE_Q, d->ifmt->streams[si]->time_base);
            ptv_rsync_post_edit(d, si, s->rep_new);
            s->new_last_us += s->rep_new;
            s->rep_new = 0;
        }
        if (s->await_more) {                  /* T-464: still awaited, now J + this step ahead; its old offset moved too */
            s->await_more = 0;
            s->aw_dk     += k_new - k_old;
            if (llabs(s->await_j) < 150000 && llabs(s->aw_dk) < 150000) {
                s->await_j = s->strag_until_wc = 0;   /* this step brought the program back to its path (near exact) */
                s->last_us = s->strag_last_us;
                s->aw_dk   = 0;
            } else {
                s->last_us        = s->strag_last_us + s->await_j;
                s->strag_until_wc = nw + TL_AWAIT_US;
            }
            s->ok = 1;                        /* last_wc stays its own last arrival (the bound on e, flowing()) */
        } else if (s->await_new) {            /* T-463: awaited on the video's new path, J ahead of its old one */
            s->await_new      = 0;
            s->aw_dk          = k_new - k_old;
            s->ok             = 1;
            s->strag_last_us  = s->old_end_us;
            s->strag_until_wc = nw + TL_AWAIT_US;
            s->last_us        = s->old_end_us + s->await_j;
            s->aw_vref        = vref;         /* last_wc: its own last arrival (above), not the close */
        } else if (s->res == 1) {
            s->await_j = 0;
            s->vmoved  = 0;
            if (prog_event) {
                s->strag_last_us  = s->old_end_us;
                s->strag_until_wc = nw + TL_STRAG_US;
            }
            s->last_us = s->new_last_us;
            s->last_wc = nw;
        } else if (prog_event && !has_held(t, si) && (!flowing(t, s) || sil_out)) {
            s->ok = 0;                        /* not part of it: its next packet re-seeds the path, no window */
        } else if (s->ok)
            s->last_us = s->old_end_us;
        s->res = 0;
    }
    if (prog_event) {
        for (si = 0; si < t->nst; si++)       /* T-691: a place from before this step says nothing about the next one */
            t->st[si].ah_wc = 0;
    }
    if (prog_event) {                         /* a stream joining late must not bring back what the event erased */
        t->er_lo = erase > 0 ? va : 0;
        t->er_hi = erase > 0 ? vb : 0;
        for (si = 0; si < t->nst; si++)       /* (a stream adopted later starts not past it) */
            t->st[si].er_past = 0;
        /* 2.2 T-451: the event took the damage phase it saw into account — the next corrupt packet starts a new one. Kept, a
         * return 2 s after a damaged departure measured its "damage" from the departure: 2.12 s kept as a hole of content
         * that was all there (sync_excursion; live cor-3 Curiosity 1.88 s) */
        t->dmg_start_wc = 0;
    }
    t->active = 0;
    return ret;
}

int ptv_tl_ingest(DemuxArgs *d, AVPacket *pkt)
{
    PtvTimeline *t = d->tl;
    int si = pkt->stream_index;
    int64_t nw = av_gettime_relative(), s_us;
    int ret;
    TlStream *s;

    if (g_afs)
        chk_tick(d, t);                        /* T-656 */
    if (t->last_any_wc && nw - t->last_any_wc >= g_gap_min_us) {
        /* the input went silent inside a window the video opened: decide it on the evidence before this silence (a lone
         * picture = an outlier, dropped), then this packet starts afresh with J and W from the same old-path picture.
         * Waiting through the silence gave each storm event the silence AFTER its jump as W and merged a content scrap
         * with the next outage — 14 s of real loss erased (sync_storm 430 s). An audio-first crossing (the video not yet
         * crossed) keeps waiting (win_from) */
        if (t->active && t->trig == d->vstream) {
            int r = close_window(d, t);
            if (r < 0) {
                av_packet_free(&pkt);
                return r;
            }
        }
        t->gap_us     = nw - t->last_any_wc;
        t->gap_end_wc = nw;
    }
    t->last_any_wc = nw;
    if (d->ts_outl)
        for (int i = 0; i < t->nst && i < d->nb_streams_open; i++)
            if (d->ts_outl[i].dmg_wc > t->dmg_seen_wc) {
                if (!t->dmg_seen_wc || !t->dmg_start_wc || d->ts_outl[i].dmg_wc - t->dmg_seen_wc > 3000000)
                    t->dmg_start_wc = d->ts_outl[i].dmg_wc;
                t->dmg_seen_wc = d->ts_outl[i].dmg_wc;
            }
    s_us = pkt_s_us(d, pkt, t->k_us);
    if (si >= t->nst)
        return ptv_demux_dispatch(d, pkt);
    s = &t->st[si];
    s->dense = is_dense(d, si);
    if (si == d->vstream && s_us != AV_NOPTS_VALUE) {
        if (t->v_us != AV_NOPTS_VALUE && s_us > t->v_us && s_us - t->v_us <= g_tl_open_us)
            t->v_run += s_us - t->v_us;
        t->v_us = s_us;
    }
    if (s->mute || s->await_j || !s->ok || ptv_src_holding())
        chk_again(t, s);                       /* T-656: its place or the pictures' is not known */
    /* T-480 (the sync check, observe only): the event number and this stream's own-clock offset, as they stood after
     * its previous packet — the ledgers they belong to were posted then, and both are events to the check */
    if (t->ev_n != t->ev_pub && d->rsync_slot >= 0 && d->rsync_slot < PTV_MAX_INPUT) {
        t->ev_pub = t->ev_n;
        atomic_store_explicit(&g_rsx.tl_ev[d->rsync_slot], t->ev_n, memory_order_relaxed);
    }
    if (s->rep_big != s->big_pub) {
        int j;
        s->big_pub = s->rep_big;
        for (j = 0; j < d->n_audio; j++)
            if (d->astream[j] == si && d->aglobal[j] >= 0 && d->aglobal[j] < PTV_MAX_AUDIO)
                atomic_store_explicit(&g_rsx.eo_us[d->aglobal[j]], s->rep_big, memory_order_relaxed);
    }

    /* 2.2.1 T-463: an audio a clock-step program event left behind (await_j = the video's step). A packet nearer its old
     * path than the path it is awaited on is old content: it goes out on the old offset (the source's audio clock lags
     * its restart, the sound does not); the awaited path follows it, J ahead. The first
     * packet nearer the new path has crossed: taken as it comes on the new offset (its own A/V offset kept, not judged
     * against the video's step). Before the window branch: a window opened meanwhile must not hold old content as new */
    if (s->await_j && s->dense && s_us != AV_NOPTS_VALUE) {
        /* T-464: both paths have moved on with the content since they were set — by the video's progress on its path
         * (not the wall: a delivery stall or burst moves the wall, not the labels). Frozen path ends read an audio
         * silent for more than half the step as being on the wrong path (3 s back + 2 s silence: its new-path return
         * went out on the old offset and was "repaired" for good; mirror forward: an own-clock return read as crossed) */
        const TlStream *v = d->vstream >= 0 && d->vstream < t->nst ? &t->st[d->vstream] : NULL;
        /* a packet going on at its own cadence on the old path is old whatever the video did (a video stall, a coarse
         * interleave or a burst moves the video's path between two of its packets — its own arrival gaps stay short);
         * after its own silence (half the step or more: a new-path return may land on the old cadence by chance, 3 s
         * silent on a 3 s step back) the paths have moved on by the video's progress, never more than the wall time it
         * was silent (+0.5 s) */
        int on_old = s->step_us && s->last_wc && nw - s->last_wc < llabs(s->await_j) / 2 &&
                     llabs(s_us - (s->strag_last_us + s->step_us)) <= tol_us(s);
        int64_t e = !on_old && v && v->ok && s->aw_vref && s->last_wc ?
                    av_clip64(v->last_us - s->aw_vref, 0, nw - s->last_wc + 500000) : 0;
        int near_old = on_old || llabs(s_us - (s->strag_last_us + e)) < llabs(s_us - (s->last_us + e));
        if (near_old && nw < s->strag_until_wc) {
            s->strag_last_us = s_us;
            s->last_us       = s_us + s->await_j;
            s->last_wc       = nw;
            s->aw_vref       = v && v->ok ? v->last_us : 0;
            relabel(d, pkt, 0, -s->aw_dk);    /* the old offset: its sound runs on where it was */
            return tl_out(d, t, si, pkt);
        }
        if (near_old && tl_mute_on()) {
            /* T-480: not crossed in TL_AWAIT_US — the audio is off the program clock (only the video restarted): muted, no
             * repair. Its off-clock time counts from the await's start: still there TL_MUTE_US after it, the offset
             * that keeps its labels where they were is adopted (below, on its path) */
            if (!s->mute) {
                s->mute     = 1;
                /* the await already watched it steady on its own clock for TL_AWAIT_US with its sound in sync on the old
                 * offset: adopted on its next packet, no silence (owner rule: never silence for nothing; bound <= 10 s) */
                s->mute_wc  = nw - TL_MUTE_US;
                s->mute_rep = 0;
            }
            s->mute_rep -= s->aw_dk;
            s->er_past = 1;                   /* the span the video erased is no sound of its to drop */
            av_log(NULL, AV_LOG_WARNING, "[PTV-TL] in%d stream %d: did not cross the video's step %+.3f s in %.0f s — off the "
                   "program clock, MUTED (%+.3f s)\n", d->rsync_slot, si, s->await_j / 1e6, TL_AWAIT_US / 1e6,
                   s->mute_rep / 1e6);
            s->await_j = s->strag_until_wc = 0;
            s->ok = 0;
            path_take(s, s_us, nw);
            return tl_out(d, t, si, pkt);
        }
        if (near_old) {
            /* not crossed in TL_AWAIT_US: the audio keeps a clock of its own (only the video restarted) — repaired on the
             * stream so its labels stay where they were, its later return (if any) undoes it (single-stream return leg) */
            int64_t rp = -s->aw_dk;
            s->rep_us  += rp;
            s->rep_big += rp;
            d->wrap_off[si] += av_rescale_q(rp, AV_TIME_BASE_Q, d->ifmt->streams[si]->time_base);
            ptv_rsync_post_edit(d, si, rp);
            relabel(d, pkt, 0, rp);
            s->er_past = 1;                   /* the span the video erased is no sound of its to drop */
            av_log(NULL, AV_LOG_WARNING, "[PTV-TL] in%d stream %d: did not cross the video's step %+.3f s in %.0f s — a clock of "
                   "its own, repaired on the stream %+.3f s (repair now %+.3f s)\n", d->rsync_slot, si, s->await_j / 1e6,
                   TL_AWAIT_US / 1e6, rp / 1e6, s->rep_us / 1e6);
            s->await_j = s->strag_until_wc = 0;
            s->ok = 0;
            path_take(s, s_us + rp, nw);
            return tl_out(d, t, si, pkt);
        }
        av_log(NULL, AV_LOG_INFO, "[PTV-TL] in%d stream %d: crossed after the video's step %+.3f s (%+.3f s off it)\n",
               d->rsync_slot, si, s->await_j / 1e6, (s_us - (s->last_us + e + s->step_us)) / 1e6);
        {
            int64_t off = 0;
            s->ah_wc  = s->clk_ok && clk_off(d, t, si, s_us, nw, 0, &off) && llabs(off) > TL_CLK_US ? nw : 0;   /* T-691 */
            s->ah_ref = s->clk_ref;
        }
        s->ok = 0;                            /* crossed: re-seeded on its new path by this packet, labels as they come */
        path_take(s, s_us, nw);
        s->await_j = s->strag_until_wc = 0;
        if (s_us >= t->er_hi)
            s->er_past = 1;
        if (t->active)
            s->last_us = s_us - s->step_us;   /* (held by a window opened meanwhile: on its path, not judged as a step) */
        else if (!s->er_past && s_us >= t->er_lo && s_us < t->er_hi) {
            t->strag_n++;                     /* new-path sound before the first new picture: the erased span */
            av_packet_free(&pkt);
            return 0;
        } else
            return tl_out(d, t, si, pkt);
    }

    if (t->active) {
        /* a window another stream opened: the video going on on its own old path is not part of any decision until it
         * crosses itself — dispatch it instead of holding it. Held, it stopped the picture and with it the audio's
         * silence fill ("while video flows"): heavy loss on an audio track darkened its PID for the gap plus the window
         * (gate loss_100 on the Cinestar media: 1.6-2.4 s) */
        if (si == d->vstream && t->trig != si && s->ok && s_us != AV_NOPTS_VALUE && !has_held(t, si) &&
            llabs(s_us - (s->last_us + s->step_us)) <= tol_us(s)) {
            if (!s->pass_wc && s->last_wc && nw - s->last_wc >= g_gap_min_us)
                s->pass_wc = s->last_wc;      /* T-433: a stale picture after a silence is no flow — the wall keeps it */
            path_take(s, s_us, nw);
            s->win_passed = 1;
            if (!s->pass_wc) {                /* T-603: a witness, until a picture ended a silence */
                s->wit_us = s_us;
                s->wit_wc = nw;
                s->wit_n  = s->ret_n;
            }
            if (window_over(d, t, nw) || window_resolved(d, t, 0) || tl_early_close(d, t, nw)) {
                ret = ptv_demux_dispatch(d, pkt);
                return ret < 0 ? ret : close_window(d, t);
            }
            return ptv_demux_dispatch(d, pkt);
        }
        if (t->nheld >= TL_HELD_MAX && tl_await_picture(d, t)) {
            /* T-547: waiting for the picture of a return — the oldest held packet goes (sound from before the picture is
             * back, which the re-acquire never plays: the hold covers it with silence) */
            av_packet_free(&t->held[0].pkt);
            memmove(&t->held[0], &t->held[1], (t->nheld - 1) * sizeof(*t->held));
            t->nheld--;
            t->drop_n++;
        }
        if (t->nheld < TL_HELD_MAX) {
            TlPkt *h = &t->held[t->nheld++];
            h->pkt = pkt; h->s_us = s_us; h->k_at = t->k_us; h->wc = nw; h->si = si; h->path = 0;
            h->skew = tl_skew(d, t, pkt, s_us); h->v = t->v_run;
        } else {
            av_packet_free(&pkt);              /* cannot happen in a 1 s window; never block the demux */
            t->drop_n++;
        }
        if (tl_await_picture(d, t)) {         /* T-547: nothing decides a return before its picture */
            t->reacq_pend = 1;
            return 0;
        }
        if (t->reacq_pend) {                  /* its picture is here: the window runs from now, as if it had opened it */
            t->reacq_pend = 0;
            t->reacq_wc   = nw;
        }
        if (window_over(d, t, nw) || t->nheld >= TL_HELD_MAX || window_resolved(d, t, 0) || tl_early_close(d, t, nw))
            return close_window(d, t);
        return 0;
    }
    /* a sparse copy of the OLD content arriving after a program event (source time before its last old picture) takes the
     * old offset back: it was unwrapped with the new one */
    if (!s->dense && s_us != AV_NOPTS_VALUE && t->ev_dk < 0 && nw - t->ev_wc < 10000000 && s_us < t->ev_va)
        relabel(d, pkt, 0, -t->ev_dk);        /* forward events only: after a step back / restart the NEW content's source
                                               * time lies below the old end too (rich sync_kill_return_20: 6 subs + 2
                                               * clears pushed -40 s and lost) */
    if (!s->dense || s_us == AV_NOPTS_VALUE)
        return ptv_demux_dispatch(d, pkt);
    /* sound of a span the last program event erased, arriving after it (the audio was not flowing at the event: a storm,
     * sync_storm 430 s — 14 s of erased content played under the next pictures, 16 flashes without their beep) */
    if (t->er_hi > t->er_lo && !s->er_past && si != d->vstream) {
        if (s_us >= t->er_lo && s_us < t->er_hi) {
            t->strag_n++;
            s->chk_gone += s->step_us;
            av_packet_free(&pkt);
            return 0;
        }
        if (s_us >= t->er_hi)
            s->er_past = 1;                   /* past it (a later restart may reuse these source times) */
    }
    if (!s->ok) {
        s->ah_wc = 0;
        path_take(s, s_us, nw);
        return tl_out(d, t, si, pkt);
    }
    /* a straggler of the old path after an event: content of the erased span, never shown */
    if (s->strag_until_wc && nw < s->strag_until_wc &&
        llabs(s_us - (s->strag_last_us + s->step_us)) <= tol_us(s) &&
        llabs(s_us - (s->last_us + s->step_us)) > tol_us(s)) {
        s->strag_last_us = s_us;
        t->strag_n++;
        av_packet_free(&pkt);
        return 0;
    }
    /* below the window threshold, an audio stream stepping forward on its own by about an open repair: the repair's return
     * leg (T-080 B2). Backward steps open a window (off_path), whose close repairs a single audio stream's relabel and
     * erases a both-stream step; any other forward step is that stream's loss, labels as sent (the audio door pads) */
    if (g_aglue_ms > 0 && d->ifmt->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO &&
        !(d->ts_outl && si < d->nb_streams_open && d->ts_outl[si].dmg_wc && nw - d->ts_outl[si].dmg_wc < 3000000)) {
        int64_t js = s_us - (s->last_us + s->step_us), rp = 0;
        if (js > (int64_t)g_aglue_ms * 1000 && js <= g_tl_open_us && s->rep_us - s->rep_big > 0)
            rp = -FFMIN(js, s->rep_us - s->rep_big);   /* T-463: never a clock step's repair (B2) */
        if (rp) {
            s->rep_us += rp;
            d->wrap_off[si] += av_rescale_q(rp, AV_TIME_BASE_Q, d->ifmt->streams[si]->time_base);
            ptv_rsync_post_edit(d, si, rp);
            relabel(d, pkt, 0, rp);
            s_us += rp;
            tl_event(t);
            av_log(NULL, AV_LOG_INFO, "[PTV-TL] in%d event #%"PRId64" (stream %d): single-stream %s %+.3f s on the stream "
                   "(repair now %+.3f s)\n", d->rsync_slot, t->ev_n, si, rp > 0 ? "relabel, repaired" :
                   "return leg, repair undone", rp / 1e6, s->rep_us / 1e6);
            if (rp < 0 && chk_on(d, si)) {    /* T-659, as in close_window */
                rep_neutral(d, si, rp);
                if (s->chk == TL_CHK_NONE)
                    s->chk_isret = 1;
                chk_step(d, t, si, rp, 0, t->v_run);
            }
        }
    }
    if (s->last_wc && nw - s->last_wc - FFMAX(s_us - (s->last_us + s->step_us), 0) > 1000000)
        s->bk_wc = nw;                        /* T-673: more silence than missing labels: what follows comes late */
    if (g_afs && !off_path(s, s_us)) {
        int64_t dev = s_us - (s->last_us + s->step_us);
        if (dev > FFMAX((int64_t)g_aglue_ms * 1000, tol_us(s)))
            chk_small_step(d, t, si, dev, (s->last_wc ? nw - s->last_wc : 0) + s->chk_gone);
    }
    /* a forward jump the stream's own wall silence explains (J <= W) is a kept hole whatever its partners do: no offset
     * moves, nothing is relabelled or erased — a window would only hold the input (heavy loss: every lost audio run held
     * all streams up to 1 s, vt-cap-awe loss_100 audio dark 2.1 s, pre8 0.84 s). Windows stay for what can move the
     * offset: a jump beyond its silence (relabel / flowing part), a step back; and under an armed bank (W no evidence) */
    if (off_path(s, s_us) && s_us > s->last_us && s->last_wc &&
        !(atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0 || (int64_t)g_preroll_ms >= 4000) &&
        s_us - (s->last_us + s->step_us) <= nw - s->last_wc + tol_us(s)) {
        tl_event(t);
        s->hk_us = s_us - (s->last_us + s->step_us);   /* T-481: part of the outage a later program event may complete */
        s->hk_wc = nw;
        s->hk_sil = nw - s->last_wc;
        av_log(NULL, AV_LOG_INFO, "[PTV-TL] in%d event #%"PRId64" (stream %d): hole kept — J %+.3f s within its own silence of "
               "%.3f s, labels as sent, no window\n", d->rsync_slot, t->ev_n, si,
               (s_us - (s->last_us + s->step_us)) / 1e6, (nw - s->last_wc) / 1e6);
        path_take(s, s_us, nw);
        return tl_out(d, t, si, pkt);
    }
    if (off_path(s, s_us)) {
        TlPkt *h = &t->held[0];
        t->active    = 1;
        t->trig      = si;
        t->open_wc   = nw;
        t->open_s_us = s_us;
        t->open_pos  = pkt->pos;
        t->open_vn   = d->vunwrap_n;
        t->nheld     = 1;
        t->win_big   = 0;
        h->pkt = pkt; h->s_us = s_us; h->k_at = t->k_us; h->wc = nw; h->si = si; h->path = 0;
        h->skew = tl_skew(d, t, pkt, s_us); h->v = t->v_run;
        for (int i = 0; i < t->nst; i++) {     /* a stream the window never classifies keeps its path */
            t->st[i].old_end_us = t->st[i].open_us = t->st[i].last_us;
            t->st[i].win_passed = 0;
            t->st[i].wit_no     = 0;
            t->st[i].wit_us     = AV_NOPTS_VALUE;
            t->st[i].wit_wc     = 0;
            t->st[i].wit_n      = 0;
            t->st[i].pass_wc    = 0;
        }
        if (d->disturb_epoch)
            atomic_fetch_add_explicit(d->disturb_epoch, 1, memory_order_relaxed);
        return 0;
    }
    if (s->mute || s->rep_big < 0) {
        /* T-480: a muted audio going on on its own path. Its labels read on the program clock again (the program moved
         * to it, or it came back below the window threshold): unmuted, labels as sent. Still off it TL_MUTE_US after it
         * left: it stays there — placed by its arrival next to the pictures: the offset that keeps its labels where they
         * were (its content ran on with the wall) is adopted, once; its step back to the program clock undoes it.
         * 2.3 T-673: an offset that places it later (a forward step taken back), while its own labels lie where its sound
         * lies on time (clk_top) for 2 s, was late sound: not adopted, or undone. Kept, it grew at every hole of such a source */
        int64_t off = 0, rp = s->mute_rep;
        int ref = clk_off(d, t, si, s_us, nw, 0, &off) && s->clk_ok;
        int on  = s->mute && !s->rep_big && ref && llabs(off) <= TL_CLK_US, own;
        if (!ref || !clk_near(s, off))
            s->near_wc = 0;
        else if (!s->near_wc)
            s->near_wc = nw;
        own = !on && s->rep_big + rp < 0 && s->near_wc && nw - s->near_wc >= 2000000;
        if (on || own || (s->mute && nw - s->mute_wc >= TL_MUTE_US)) {
            int muted = s->mute;
            s->mute = 0;
            s->mute_rep = 0;
            s->near_wc = 0;
            if (on)
                rp = 0;
            else if (own)
                rp = -s->rep_big;
            if (rp) {
                s->rep_us  += rp;
                s->rep_big += rp;
                d->wrap_off[si] += av_rescale_q(rp, AV_TIME_BASE_Q, d->ifmt->streams[si]->time_base);
                ptv_rsync_post_edit(d, si, rp);
                relabel(d, pkt, 0, rp);
                s_us += rp;
            }
            tl_event(t);
            av_log(NULL, AV_LOG_WARNING, "[PTV-TL] in%d event #%"PRId64" (stream %d): %s — %+.3f s off the program clock, "
                   "silent %.1f s, offset on the stream %+.3f s\n", d->rsync_slot, t->ev_n, si,
                   on ? "audio back on the program clock, unmuted, labels as sent" :
                   own ? "audio on time by its own labels, labels as sent" :
                        "audio steadily off the program clock, placed by its arrival (offset adopted)",
                   off / 1e6, muted ? (nw - s->mute_wc) / 1e6 : 0.0, s->rep_big / 1e6);
        }
    } else {
        s->near_wc = 0;
        clk_learn(d, t, si, s_us, nw);
    }
    if (skew_add(s, tl_skew(d, t, pkt, s_us), s_us - nw, t->v_run)) {
        int64_t rp = s->chk == TL_CHK_OPEN ? chk_answer(d, t, si) : 0;
        if (!rp && chk_minute(s, s->skew[0].d, t->v_run)) {     /* status only: no event for the audio thread */
            av_log(NULL, AV_LOG_INFO, "[PTV-TL] in%d stream %d: its step %+.3f s: back at its place from before it for "
                   "5 min, labels stay as sent; lipsync= reads it again\n", d->rsync_slot, si, s->chk_s / 1e6);
        }
        if (rp) {
            int j;
            s->rep_us += rp;
            d->wrap_off[si] += av_rescale_q(rp, AV_TIME_BASE_Q, d->ifmt->streams[si]->time_base);
            ptv_rsync_post_edit(d, si, rp);
            rep_neutral(d, si, rp);                /* judged a relabel */
            relabel(d, pkt, 0, rp);
            s_us          += rp;
            s->clk_ref     = s->chk_clk;           /* on its place against the program clock from before the step */
            s->clk_cand_wc = 0;
            for (j = 0; j < s->skew_n; j++) {      /* the readings are of labels now moved */
                s->skew[j].d += rp;
                s->skew[j].w += rp;
            }
            s->skew_rep = s->mnt_rep = s->rep_us;   /* the minutes from before it: its place again, with this repair */
        }
    }
    path_take(s, s_us, nw);
    return tl_out(d, t, si, pkt);
}

/* T-480: the stream is muted (off the program clock) — the absence watch fills its tracks with silence at once */
int ptv_tl_muted(DemuxArgs *d, int si)
{
    return d->tl && si >= 0 && si < d->tl->nst && d->tl->st[si].mute;
}

/* our own cut (the depth door): the span [Va, Vb) was dropped on every stream on the pictures' boundaries — erase it
 * from the program offset; every path re-seeds on its next packet (the door made them continuous) */
void ptv_tl_cut(DemuxArgs *d, int64_t cut_us)
{
    PtvTimeline *t = d->tl;
    int si;
    if (!t || cut_us <= 0)
        return;
    k_move(d, t, -cut_us);
    for (si = 0; si < t->nst; si++)
        t->st[si].ok = t->st[si].ah_wc = 0;
}

/* the copy path: dense copies take the video's placement while the map settles — within 30 s of a program event, or
 * while the source holds — and the old stamping otherwise (house_skew is where the video puts them in steady flow; their
 * wait for the shown picture read as a gap to the copy watch: AC-3 dark 1.8 s under heavy loss, gate vt-cin loss_100) */
int ptv_tl_settling(DemuxArgs *d)
{
    int64_t pw;
    if (!d->tl)
        return 0;
    pw = atomic_load_explicit(&d->tl->prog_wc, memory_order_relaxed);
    return ptv_src_holding() || (pw && av_gettime_relative() - pw < 30000000);
}
