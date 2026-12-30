/*
 * ptvencoder 2.4 T-643 slice 1 (PTV_AFS=1): audio frame sync.
 *
 * The audio thread (the writer) decodes, converts to the graph's input format and appends each frame to a ring. A
 * reader thread per track runs on the house clock: once per audio frame it places what the ring holds for that
 * output span, fills the rest with silence and feeds exactly one frame into the -af graph, then on to the encoders.
 * A run of continuous sound starts at label - h0 + D(label) (+ the shown picture's phase) on single input, label - h0
 * + L on a mosaic slot, and then plays on contiguously: the phase loop (slice 2, contract 8) keeps it on its place by a
 * resampling ratio within +-1 % (time constant 30 s) and one faded step when it is off by more than the labels' jitter
 * for 1 s (single input) or by half a frame (a mosaic slot, at once). A hole or a label step starts a new run at its place. Sound that arrives after its
 * place is dropped, missing sound is silence: the track never stops. A source that keeps sending its sound late is read
 * that much later (T-670, at most AFS_WAIT_MAX); its place does not change.
 *
 * Ownership: label edits (glue_off) and decoder events are the writer's and ride on each ring item; placement, the
 * graph, the encoders, the sensor and the post-event sync check (observe only) are the reader's.
 *
 * No corrector.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>

#include "libavutil/avutil.h"
#include "libavutil/log.h"
#include "libavutil/time.h"
#include "libavutil/mathematics.h"
#include "libavutil/samplefmt.h"
#include "libavutil/channel_layout.h"
#include "libavutil/threadmessage.h"
#include "libavformat/avformat.h"
#include "libavcodec/avcodec.h"
#include "libavfilter/avfilter.h"
#include "libavfilter/buffersrc.h"
#include "libavfilter/buffersink.h"
#include "libavutil/opt.h"
#include "libswresample/swresample.h"

#include "ptvencoder.h"

int g_afs;

#define AFS_CAP_ITEMS 8192          /* frames in the ring or the reader's queue */
#define AFS_CAP_SEC   60            /* sound held at most (a 60 s lead, T-583) */
#define AFS_REC_SEC   12            /* output kept as records for the sync sensor (what the -af graph can hold) */
#define AFS_FILL_MIN  100000        /* afill= shows a silence run from this long (us) */
#define AFS_TAIL_US   500000        /* at the end: sound placed up to this far past the last picture */
#define AFS_WIN       64            /* phase loop: per-tick errors in the median (~1.4 s at 1024 / 48 kHz) */
#define AFS_WIN_MIN   16            /* ... at least this many before the ratio follows them */
#define AFS_AIR_SEC   60            /* T-685: the time a track's sound on air is counted over */
#define AFS_TAU_US    30000000.0    /* phase loop time constant (critically damped PI: Kp = 2/tau, Ki = 1/tau^2) */
#define AFS_RATIO_MAX 0.01          /* +-1 % */
#define AFS_META      64            /* fed frames whose start the output has not passed yet */
#define AFS_WAIT_MAX  3000000       /* T-670: the reader reads at most this much later for sound that comes late (us) */
#define AFS_WAIT_STEP 1400000       /* ... at most this much more at once: the output pauses as long */
#define AFS_WAIT_FALL 50000         /* ... for sound still as late as that when it is decided, within this (us) */
#define AFS_WAIT_MARG 150000        /* ... beyond the latest it came (us): fewer steps, each costs the sound it is seen on */
#define AFS_WAIT_EV0  100000        /* ... on as much late sound, over as much wall time, as it is late: at least this (us) */
#define AFS_WAIT_EV   300000        /* ... at most this (us) ... */
#define AFS_WAIT_WIN  5000000       /* ... within this (us) */
#define AFS_WAIT_SLOT 150000        /* ... a mosaic slot's pictures come this late (us) and its lag stays (2 ticks for 1 s) */
#define AFS_CHUNK     64            /* samples fed to the resampler at a time (keeps its input buffer small) */

typedef struct AfsItem {
    AVFrame *f;
    int64_t  lab_us;                /* the frame's label, the writer's edit in it (us): where the sound is placed, and the
                                     * axis of the slot's lag map */
    int64_t  off_us;                /* the edit (glue_off when it was decoded) */
    int      gen;                   /* the writer's label-edit generation (the sensor re-seeds on a change) */
    int      afmt, reop;            /* the writer's format-switch / decoder-reopen counts (the phase term) */
    AfsMon   mon;                   /* the sync check's inputs */
    int      off;                   /* samples already used or dropped */
    int      fixed;                 /* part of it is fed or dropped: it belongs to a run */
    int      back;                  /* the labels went back by more than 1 s with it: another timeline's first */
    int64_t  wc;                    /* T-670: when it came; its lateness is read */
    int64_t  pic;                   /* ... the source label of the picture on air then */
    int      seen;
} AfsItem;

typedef struct AfsFifo {
    AfsItem *it;
    int      head, n;
    int64_t  samp;
} AfsFifo;

typedef struct AfsState {
    pthread_mutex_t lock;
    AfsFifo  ring;                  /* writer -> reader */
    int      eof;
    int64_t  ovf_samp;              /* dropped at the writer: the reader did not take them */
    int64_t  bad_n;                 /* frames not in the graph's format (never expected) */
    /* the reader's own */
    AfsFifo  q;
    /* the run (phase loop): continuous sound through one resampler */
    SwrContext *swr;
    AVFrame  *scr;                  /* scratch for dropped output */
    AVFrame  *tail;                 /* a run's last samples that did not fit its tick */
    int      tail_n, tail_off;
    int      run;                   /* a run is on air */
    int64_t  in_lab;                /* label of the last frame queued (us) */
    int64_t  src_lab;               /* label of the next source sample to feed (us) */
    int64_t  fed;                   /* source samples fed into this run's resampler */
    struct AfsMeta { int64_t in, lab, off; int gen, afmt, reop; AfsMon mon; } meta[AFS_META];   /* where each fed frame starts */
    int      meta_h, meta_n;
    int64_t  door_prev;             /* last control's door + phase (us): its movement is fed forward */
    int      door_set;
    double   integ, ratio, acc;     /* the PI's integral, the PI's ratio - 1, the fractional sample delta carried */
    int64_t  e_win[AFS_WIN];        /* per-tick errors of accepted ticks (us) */
    int      e_n, e_i;
    int64_t  dwell_p;               /* where the error first got too large (samples), -1 = not */
    int64_t  pend_sil, pend_drop;   /* a faded step still to apply (samples) */
    int      fade_len;              /* a fade (5 ms, samples) */
    int      fade_in, fade_out;     /* samples of the run still to fade in / out */
    int64_t  step_e;                /* the step the fade-out leads to (us) */
    int      step_door;             /* ... caused by a door / phase jump */
    int      ctl;                   /* a control point is due (a tick start, a slot's lag boundary) */
    int64_t  steps, resets, max_ppm, step_log_wc, tail_drop;
    int      seam;                  /* the output crossed a change of generation / edit / format / decoder */
    int64_t  meta_lost;             /* frame starts the list had to discard (never expected) */
    /* a mosaic slot's lag (PtvLagMap) */
    struct PtvLagTab tab;           /* the slot's map now (single input: D in lag0) */
    struct PtvLagTab map;           /* ... as the run reads it: its own last copy for a while once the pictures went back */
    int64_t  taken;                 /* the steps the run has behind it (as PtvLagTab.gone counts) */
    int64_t  back, keep;            /* the pictures last went back: PtvLagTab.back, the run's copy holds up to here (samples) */
    int      turn;                  /* 1 = only the pictures went back so far, -1 = only the sound */
    int64_t  lag;                   /* the lag of the sound on air (us) */
    PtvLagSeg cr;                   /* the step ahead */
    int      cr_valid;
    int      ev_on, ev_n;           /* fading into its point: samples of fade left */
    double   ev_g;                  /* ... the fade's gain now */
    int64_t  skip_samp, bsteps;     /* skipped with the picture (samples); lag steps taken */
    AfsTag   tag;                   /* the tick's record (a silent tick keeps the last sound's) */
    struct AfsRec { int64_t p, c; int ok; AfsTag tag; } *rec;   /* ... the last AFS_REC_SEC of them: position (-1 = none), */
    int      n_rec;                 /* content label, has a reading */
    int64_t  late_samp, late_logged, pre_samp, qovf_samp, late_log_wc, end_samp;
    int64_t  ovf_logged, ovf_log_wc;
    int64_t  sil_samp;
    int64_t  air_n, air_cov, air_late;   /* T-685: this minute's ticks, the sound in them, late_samp at its start (samples) */
    int      air_off;               /* ... the last one said so: the source's sound comes, none of it is on air */
    /* T-670: a source may send its sound later than its pictures (muxed 0.9 s behind them: legal, common): their cushion does
     * not cover it. The reader reads wait later than the pictures are shown, the delivery gate holds the pictures for it */
    int64_t  wait;                  /* us */
    int64_t  base;                  /* the last tick's phase - h0 (us) */
    int      base_ok;
    int64_t  lw_wc, lw_us, lw_max;  /* late sound: the window's start, how much, how late (its second latest arrival) */
    int64_t  lw_at, lw_cur, lw_top; /* ... this arrival's start, how late it is, those before */
    int64_t  lw_marg, lw_up;        /* ... the last step's margin, and when it was */
    int      lw_gen, lw_reop;       /* ... of one label edit and one decoder */
    int64_t  lw_end;                /* ... the latest label end that came (T-683) */
    int         joined;          /* 2.4.1 T-506: the first sound after a standby start has been placed */
} AfsState;

/* the house anchor: the last tick's wall time and output position (seqlock, one writer), and its end */
static _Atomic uint64_t anc_seq;    /* 0 = no tick yet: it never wraps back to it */
static _Atomic int64_t  anc_wall, anc_house, anc_pt, anc_td;
static _Atomic int      anc_end;

void afs_anchor_publish(int64_t wall, int64_t house_us, int64_t per_tick, int64_t tick_dur)
{
    uint64_t s = atomic_load_explicit(&anc_seq, memory_order_relaxed);
    atomic_store_explicit(&anc_seq, s + 1, memory_order_relaxed);
    atomic_thread_fence(memory_order_release);
    atomic_store_explicit(&anc_wall,  wall,     memory_order_relaxed);
    atomic_store_explicit(&anc_house, house_us, memory_order_relaxed);
    atomic_store_explicit(&anc_pt,    per_tick, memory_order_relaxed);
    atomic_store_explicit(&anc_td,    tick_dur, memory_order_relaxed);
    atomic_store_explicit(&anc_seq, s + 2, memory_order_release);
}

void afs_anchor_end(void)
{
    atomic_store_explicit(&anc_end, 1, memory_order_release);
}

static int anchor_read(int64_t *wall, int64_t *house, int64_t *pt, int64_t *td)
{
    for (;;) {
        uint64_t s1 = atomic_load_explicit(&anc_seq, memory_order_acquire), s2;
        int64_t  w, h, p, t;
        if (!s1)
            return 0;
        if (s1 & 1)
            continue;
        w = atomic_load_explicit(&anc_wall,  memory_order_relaxed);
        h = atomic_load_explicit(&anc_house, memory_order_relaxed);
        p = atomic_load_explicit(&anc_pt,    memory_order_relaxed);
        t = atomic_load_explicit(&anc_td,    memory_order_relaxed);
        atomic_thread_fence(memory_order_acquire);
        s2 = atomic_load_explicit(&anc_seq, memory_order_relaxed);
        if (s1 != s2)
            continue;
        *wall = w; *house = h; *pt = p; *td = t;
        return t > 0 && p > 0;
    }
}

static AfsItem *fifo_front(AfsFifo *q)
{
    return q->n ? &q->it[q->head] : NULL;
}

static void fifo_pop(AfsFifo *q, int free_frame)
{
    AfsItem *it = &q->it[q->head];
    q->samp -= it->f->nb_samples - it->off;
    if (free_frame)
        av_frame_free(&it->f);
    q->head = (q->head + 1) % AFS_CAP_ITEMS;
    q->n--;
}

static void fifo_push(AfsFifo *q, const AfsItem *it)
{
    q->it[(q->head + q->n) % AFS_CAP_ITEMS] = *it;
    q->n++;
    q->samp += it->f->nb_samples - it->off;
}

/* make room for one item of add samples: drop the oldest while the result would be over a cap; returns what dropped */
static int64_t fifo_room(AfsFifo *q, int64_t add, int64_t cap)
{
    int64_t dropped = 0;
    while (q->n && (q->n >= AFS_CAP_ITEMS || q->samp + add > cap)) {
        AfsItem *o = fifo_front(q);
        dropped += o->f->nb_samples - o->off;
        fifo_pop(q, 1);
    }
    return dropped;
}

static void fifo_clear(AfsFifo *q)
{
    while (q->n)
        fifo_pop(q, 1);
    av_freep(&q->it);
}

/* all the reader needs to start: a failure here ends the start-up, not one track of a running channel */
int afs_init(AudioState *a)
{
    int       fs = a->frame_size > 0 ? a->frame_size : 1024, rate = a->fg_in_rate, ret, i;
    AfsState *st = av_mallocz(sizeof(*st));
    if (!st)
        return AVERROR(ENOMEM);
    if ((ret = pthread_mutex_init(&st->lock, NULL))) {
        av_free(st);
        return AVERROR(ret);
    }
    a->afs_st    = st;
    st->dwell_p  = -1;
    st->fade_len = FFMIN(rate / 200, fs);
    st->ring.it  = av_calloc(AFS_CAP_ITEMS, sizeof(AfsItem));
    st->q.it     = av_calloc(AFS_CAP_ITEMS, sizeof(AfsItem));
    st->scr      = av_frame_alloc();
    st->n_rec    = (int)((int64_t)AFS_REC_SEC * rate / fs) + 1;
    st->rec      = av_calloc(st->n_rec, sizeof(*st->rec));
    if (!st->ring.it || !st->q.it || !st->scr || !st->rec) {
        ret = AVERROR(ENOMEM);
        goto fail;
    }
    for (i = 0; i < st->n_rec; i++)
        st->rec[i].p = -1;
    if ((ret = swr_alloc_set_opts2(&st->swr, &a->fg_in_chl, a->fg_in_fmt, rate, &a->fg_in_chl, a->fg_in_fmt, rate, 0,
                                   NULL)) < 0 ||
        (ret = av_opt_set_int(st->swr, "swr_flags", SWR_FLAG_RESAMPLE, 0)) < 0 || (ret = swr_init(st->swr)) < 0)
        goto fail;
    st->scr->format      = a->fg_in_fmt;
    st->scr->sample_rate = rate;
    st->scr->nb_samples  = fs;
    if ((ret = av_channel_layout_copy(&st->scr->ch_layout, &a->fg_in_chl)) < 0 ||
        (ret = av_frame_get_buffer(st->scr, 0)) < 0)
        goto fail;
    if (!(st->tail = av_frame_clone(st->scr))) {
        ret = AVERROR(ENOMEM);
        goto fail;
    }
    if ((ret = av_frame_make_writable(st->tail)) < 0)
        goto fail;
    return 0;
fail:
    av_log(NULL, AV_LOG_ERROR, "[PTV-AFS] a%d(in%d) the audio frame sync cannot start: %s\n", a->dbg_k, a->dbg_in,
           av_err2str(ret));
    afs_free(a);
    return ret;
}

void afs_free(AudioState *a)
{
    AfsState *st = a->afs_st;
    if (!st)
        return;
    fifo_clear(&st->ring);
    fifo_clear(&st->q);
    swr_free(&st->swr);
    av_frame_free(&st->scr);
    av_frame_free(&st->tail);
    pthread_mutex_destroy(&st->lock);
    av_freep(&st->rec);
    av_freep(&a->afs_st);
}

int afs_put(AudioState *a, const AVFrame *f)
{
    AfsState *st = a->afs_st;
    int64_t   ts = f->pts != AV_NOPTS_VALUE ? f->pts : f->best_effort_timestamp;
    AfsItem   it = { 0 };
    int       k = a->dbg_k, in = a->dbg_in;
    if (ts == AV_NOPTS_VALUE || f->nb_samples <= 0)
        return 0;
    if (f->format != a->fg_in_fmt || f->sample_rate != a->fg_in_rate ||
        av_channel_layout_compare(&f->ch_layout, &a->fg_in_chl)) {
        if (!st->bad_n++)
            av_log(NULL, AV_LOG_WARNING, "[PTV-AFS] a%d(in%d) a frame not in the graph's input format — dropped\n",
                   a->dbg_k, a->dbg_in);
        return 0;
    }
    if (!(it.f = av_frame_clone(f)))
        return AVERROR(ENOMEM);
    it.off_us = g_aglue_ms > 0 ? a->glue_off_us : 0;
    it.lab_us = av_rescale_q(ts, a->ist_tb, AV_TIME_BASE_Q) + it.off_us;
    it.gen    = atomic_load_explicit(&a->afs_gen, memory_order_relaxed);
    it.afmt   = a->afmt_rebuilds;
    it.reop   = a->dec_reopens;
    it.mon.rlp   = (a->rl_pend && !a->rl_ask) || a->rl_undo_us;   /* (a question changes nothing) */
    it.mon.nov   = a->afs_nov;
    it.mon.dmg   = a->dmg_wc;
    it.mon.epoch = a->corr_epoch ? atomic_load_explicit(a->corr_epoch, memory_order_relaxed) : 0;
    if (k >= 0 && k < PTV_MAX_AUDIO && in >= 0 && in < PTV_MAX_INPUT) {
        /* the demux ledgers are read one by one, not as one snapshot: a frame decoded while the demuxer edits them may
         * carry half of the edit. The next frame carries it whole (observe only) */
        int64_t rf = atomic_exchange_explicit(&g_rl_force_us[k], 0, memory_order_relaxed);
        a->afs_rln += rf;                                /* (and on to the reader's averaged sensor) */
        atomic_fetch_add_explicit(&a->afs_rl_pend, rf, memory_order_relaxed);
        it.mon.dmg  = FFMAX(it.mon.dmg, atomic_load_explicit(&g_adamage_wc[k], memory_order_relaxed));
        it.mon.own  = atomic_load_explicit(&g_rsx.eo_us[k], memory_order_relaxed);
        it.mon.led  = atomic_load_explicit(&g_rsx.ev_us[in], memory_order_relaxed) -
                      atomic_load_explicit(&g_rsx.ea_us[k], memory_order_relaxed) + it.mon.own;
        it.mon.tlev = atomic_load_explicit(&g_rsx.tl_ev[in], memory_order_relaxed);
    }
    it.mon.rln = a->afs_rln;
    it.mon.chk = (intptr_t)f->opaque;                    /* T-656: its packet's, set in audio_push */
    it.wc  = av_gettime_relative();
    it.pic = in >= 0 && in < PTV_MAX_INPUT ? atomic_load_explicit(&g_pic_lab[in], memory_order_relaxed) : INT64_MIN;
    pthread_mutex_lock(&st->lock);
    st->ovf_samp += fifo_room(&st->ring, f->nb_samples, (int64_t)AFS_CAP_SEC * a->fg_in_rate);
    fifo_push(&st->ring, &it);
    pthread_mutex_unlock(&st->lock);
    return 0;
}

/* T-657: no memory or a failed converter in the audio thread: the restart the reader's failures take. Returns only when
 * the channel is ending: then the track ends */
void afs_put_failed(AudioState *a, int err)
{
    if (atomic_load_explicit(&anc_end, memory_order_acquire))
        return;
    av_log(NULL, AV_LOG_ERROR, "[PTV-AFS] a%d(in%d) the audio frame sync failed before its ring (%s) — exiting 4 for a "
           "re-probe\n", a->dbg_k, a->dbg_in, av_err2str(err));
    fflush(NULL);
    _exit(4);
}

void afs_eof(AudioState *a)
{
    AfsState *st = a->afs_st;
    pthread_mutex_lock(&st->lock);
    st->eof = 1;
    pthread_mutex_unlock(&st->lock);
}

int afs_content_at(AudioState *a, int64_t out_samp, int64_t *content_us, AfsTag *tag)
{
    AfsState *st = a->afs_st;
    int64_t   fs = a->frame_size > 0 ? a->frame_size : 1024, p;
    const struct AfsRec *r;
    if (out_samp < 0)
        return -1;
    p = out_samp / fs * fs;
    r = &st->rec[out_samp / fs % st->n_rec];
    if (r->p != p)
        return -1;
    *tag = r->tag;
    if (!r->ok)
        return 0;
    *content_us = r->c + av_rescale(out_samp - p, 1000000, a->fg_in_rate);
    return 1;
}

/* to the reader's queue; a label more than 1 s back starts another timeline */
static void queue_put(AfsState *st, AfsItem *it)
{
    it->back   = it->lab_us < st->in_lab - 1000000;
    st->in_lab = it->lab_us;
    fifo_push(&st->q, it);
}

/* take what the writer has appended; returns the eof flag (after the take) */
static int take_ring(AudioState *a, AfsState *st)
{
    int64_t cap = (int64_t)AFS_CAP_SEC * a->fg_in_rate, ovf, now;
    int eof;
    pthread_mutex_lock(&st->lock);
    while (st->ring.n) {
        AfsItem it = *fifo_front(&st->ring);
        fifo_pop(&st->ring, 0);
        st->qovf_samp += fifo_room(&st->q, it.f->nb_samples - it.off, cap);
        queue_put(st, &it);
    }
    eof = st->eof;
    ovf = st->ovf_samp + st->qovf_samp;
    pthread_mutex_unlock(&st->lock);
    if (ovf != st->ovf_logged && (now = av_gettime_relative()) - st->ovf_log_wc >= 10000000) {
        av_log(NULL, AV_LOG_WARNING, "[PTV-AFS] a%d(in%d) too much sound waited for its place (%d s or %d frames at most) — the "
               "oldest %.0f ms dropped (total %.0f ms)\n", a->dbg_k, a->dbg_in, AFS_CAP_SEC, AFS_CAP_ITEMS, (ovf - st->ovf_logged) * 1000.0 / a->fg_in_rate,
               ovf * 1000.0 / a->fg_in_rate);
        st->ovf_logged = ovf;
        st->ovf_log_wc = now;
    }
    return eof;
}

/* n samples came late (0 = none now, once per tick: what came since the last line is told at most 10 s later, 10 min while
 * the track is silent on air for it) */
static void note_late(AudioState *a, AfsState *st, int64_t n, int pre)
{
    int64_t now;
    if (pre) {
        st->pre_samp += n;
        return;
    }
    st->late_samp += n;
    if (st->late_samp - st->late_logged < FFMAX(a->fg_in_rate / 1000, 1))   /* under 1 ms: rounding, in the total only */
        return;
    now = av_gettime_relative();
    if (now - st->late_log_wc >= (st->air_off ? 600000000 : 10000000)) {   /* (T-685 has said it) */
        st->late_log_wc = now;
        av_log(NULL, AV_LOG_WARNING, "[PTV-AFS] a%d(in%d) %.1f ms of sound came after its place on air — dropped "
               "(total %.1f ms)\n", a->dbg_k, a->dbg_in,
               (st->late_samp - st->late_logged) * 1000.0 / a->fg_in_rate, st->late_samp * 1000.0 / a->fg_in_rate);
        st->late_logged = st->late_samp;
    }
}

/* T-685: a track whose sound all comes too late is silence on air, lipsync= only reads --: say it, once, and when it ends */
static void note_air(AudioState *a, AfsState *st, int fs, int64_t covered)
{
    int64_t late;
    int off;
    st->air_n   += fs;
    st->air_cov += covered;
    if (st->air_n < (int64_t)AFS_AIR_SEC * a->fg_in_rate)
        return;
    late = st->late_samp - st->air_late;
    off  = st->air_cov * 10 < st->air_n && (st->air_off || late * 10 > st->air_n * 8);   /* it ends when sound is played */
    if (off && !st->air_off)
        av_log(NULL, AV_LOG_WARNING, "[PTV-AFS] a%d(in%d) SILENT ON AIR: %.0f of the last %d s of the source's sound came after "
               "its place and were dropped, %.0f s were played\n", a->dbg_k, a->dbg_in, (double)late / a->fg_in_rate, AFS_AIR_SEC,
               (double)st->air_cov / a->fg_in_rate);
    else if (!off && st->air_off)
        av_log(NULL, AV_LOG_INFO, "[PTV-AFS] a%d(in%d) no longer silent on air for late sound: %.0f of the last %d s were played\n",
               a->dbg_k, a->dbg_in, (double)st->air_cov / a->fg_in_rate, AFS_AIR_SEC);
    st->air_off  = off;
    st->air_late = st->late_samp;
    st->air_n    = st->air_cov = 0;
}

/* the sample pointers of f at sample offset off */
static void frame_ptrs(const AVFrame *f, int off, uint8_t **p)
{
    int bps = av_get_bytes_per_sample(f->format), ch = f->ch_layout.nb_channels, c;
    if (av_sample_fmt_is_planar(f->format)) {
        for (c = 0; c < ch && c < 64; c++)
            p[c] = f->extended_data[c] + (size_t)off * bps;
    } else
        p[0] = f->extended_data[0] + (size_t)off * bps * ch;
}

/* a linear fade over [from, from + n) of f: gain g0 at from, moving by dg per sample */
static void fade(AVFrame *f, int from, int n, double g0, double dg)
{
    int planar = av_sample_fmt_is_planar(f->format), ch = f->ch_layout.nb_channels, c, i, k;
    int np = planar ? ch : 1, step = planar ? 1 : ch;
    enum AVSampleFormat pf = av_get_packed_sample_fmt(f->format);
    for (c = 0; c < np; c++) {
        for (i = 0; i < n; i++) {
            double g = g0 + dg * i;
            for (k = 0; k < step; k++) {
                size_t j = (size_t)(from + i) * step + k;
                switch (pf) {
                case AV_SAMPLE_FMT_FLT: ((float   *)f->extended_data[c])[j] *= (float)g;                    break;
                case AV_SAMPLE_FMT_DBL: ((double  *)f->extended_data[c])[j] *= g;                           break;
                case AV_SAMPLE_FMT_S16: ((int16_t *)f->extended_data[c])[j] = lrint(((int16_t *)f->extended_data[c])[j] * g); break;
                case AV_SAMPLE_FMT_S32: ((int32_t *)f->extended_data[c])[j] = lrint(((int32_t *)f->extended_data[c])[j] * g); break;
                default: break;                                 /* u8/s64: never the graph's input format */
                }
            }
        }
    }
}

static void win_reset(AfsState *st)
{
    st->e_n = st->e_i = 0;
    st->dwell_p = -1;
}

static int64_t win_median(AfsState *st)
{
    int64_t v[AFS_WIN], t;
    int     i, j, n = st->e_n;
    memcpy(v, st->e_win, n * sizeof(*v));
    for (i = 1; i < n; i++)                              /* insertion sort, n <= 64 */
        for (j = i; j > 0 && v[j - 1] > v[j]; j--) {
            t = v[j]; v[j] = v[j - 1]; v[j - 1] = t;
        }
    return v[n / 2];
}

/* the source sample index of the next sample out of the run, to a 1/1024 sample (the resampler's phase included) */
static double out_idx(AudioState *a, AfsState *st)
{
    return st->fed - swr_get_delay(st->swr, (int64_t)a->fg_in_rate * 1024) / 1024.0;
}

static int meta_differ(const struct AfsMeta *x, const struct AfsMeta *y)
{
    return x->gen != y->gen || x->off != y->off || x->afmt != y->afmt || x->reop != y->reop;
}

/* retires the fed frames the output has passed; each change of generation, edit, format or decoder crossed is a seam */
static void meta_retire(AudioState *a, AfsState *st)
{
    double idx = out_idx(a, st);
    while (st->meta_n > 1 && st->meta[(st->meta_h + 1) % AFS_META].in <= idx) {
        int nx = (st->meta_h + 1) % AFS_META;
        if (meta_differ(&st->meta[st->meta_h], &st->meta[nx]))
            st->seam = 1;
        st->meta_h = nx;
        st->meta_n--;
    }
}

/* the metadata of the next sample out of the run: its label (us, to the resampler's phase), edit, generation. The
 * resampler may still hold samples of an earlier frame than the one fed last: the frame starts are kept until the output
 * passes them */
static struct AfsMeta out_meta(AudioState *a, AfsState *st, double *lab)
{
    double         idx;
    struct AfsMeta m;
    meta_retire(a, st);
    idx    = out_idx(a, st);
    m      = st->meta[st->meta_h];
    if (lab)
        *lab = m.lab + (idx - m.in) * 1000000.0 / a->fg_in_rate;
    m.lab += llrint((idx - m.in) * 1000000.0 / a->fg_in_rate);
    return m;
}

static void meta_push(AudioState *a, AfsState *st, const AfsItem *it)
{
    struct AfsMeta *m;
    if (st->meta_n == AFS_META)
        meta_retire(a, st);
    if (st->meta_n == AFS_META) {                        /* never expected: a live start is lost — no history across it */
        st->meta_h = (st->meta_h + 1) % AFS_META;
        st->meta_n--;
        st->meta_lost++;
        st->seam = 1;
    }
    m = &st->meta[(st->meta_h + st->meta_n++) % AFS_META];
    m->in = st->fed; m->lab = it->lab_us + av_rescale(it->off, 1000000, a->fg_in_rate); m->off = it->off_us; m->gen = it->gen; m->afmt = it->afmt; m->reop = it->reop;
    m->mon = it->mon;
}

/* how far (us) labels may be off the running sound before it is a hole, a step or an error to step out: three quarters
 * of a frame, at most 20 ms. Lost sound is at least a whole frame, so less is the labels' jitter (T-511: +15 / -8 ms
 * every 6 s on unbroken sound): the run plays on, the phase loop settles in the middle of it */
static int64_t jitter_us(int fs, int rate)
{
    return FFMIN(av_rescale(fs, 750000, rate), 20000);
}

/* does frame it continue the run (within the labels' jitter)? Else a hole or a step */
static int run_goes_on(const AudioState *a, const AfsState *st, const AfsItem *it)
{
    return llabs(it->lab_us - st->src_lab) <= jitter_us(a->frame_size > 0 ? a->frame_size : 1024, a->fg_in_rate);
}

/* the run's sound into dst [off, off + n): feeds the queue's next frames while they continue the run (within half a
 * frame of its label, else a hole or a step ends it). Returns what came out (short = the run has ended), < 0 = error */
static int pull_run(AudioState *a, AfsState *st, AVFrame *dst, int off, int n)
{
    int      rate = a->fg_in_rate;
    int      got = 0, r;
    uint8_t *op[64], *ip[64];
    const uint8_t *none[64] = { 0 };
    AfsItem *it;
    for (;;) {
        frame_ptrs(dst, off + got, op);
        r = swr_convert(st->swr, op, n - got, none, 0);  /* what the resampler holds (a non-NULL empty input: no flush) */
        if (r < 0)
            return r;
        got += r;
        meta_retire(a, st);
        if (got >= n)
            return got;
        if (r)
            continue;                                    /* (one call does not give all it holds) */
        if (!(it = fifo_front(&st->q)))
            return got;                                  /* nothing came: an outage, the run ends */
        if (!it->fixed) {                                /* a new frame: does it continue the run? */
            if (!run_goes_on(a, st, it))
                return got;                              /* a hole or a label step */
            it->fixed = 1;
            meta_push(a, st, it);
        }
        {
            int k = FFMIN(AFS_CHUNK, it->f->nb_samples - it->off);
            frame_ptrs(it->f, it->off, ip);
            frame_ptrs(dst, off + got, op);
            r = swr_convert(st->swr, op, n - got, (const uint8_t **)ip, k);
            if (r < 0)
                return r;
            got        += r;
            st->fed    += k;
            meta_retire(a, st);
            it->off    += k;
            st->q.samp -= k;
            st->src_lab = it->lab_us + av_rescale(it->off, 1000000, rate);
            if (it->off >= it->f->nb_samples)
                fifo_pop(&st->q, 1);
        }
    }
}

static void step_log(AudioState *a, AfsState *st, const char *what, int64_t e)
{
    int64_t now = av_gettime_relative();
    if (st->steps > 1 && now - st->step_log_wc < 10000000)
        return;
    st->step_log_wc = now;
    av_log(NULL, AV_LOG_WARNING, "[PTV-AFS] a%d(in%d) %s %+.1f ms — the sound moved to its place in one faded step "
           "(%"PRId64" so far)\n", a->dbg_k, a->dbg_in, what, e / 1000.0, st->steps);
}

/* the step ahead's point: where its skip starts, else its boundary */
static int64_t ev_point(const AfsState *st)
{
    return FFMIN(st->cr.skip, st->cr.at);
}

/* a run ends: what the resampler still holds is the run's last sound — kept for the next samples on air (tail, its fades
 * go on in it), unless nothing of it is due (keep 0). What does not fit one tick is dropped and counted */
static int end_run(AudioState *a, AfsState *st, int keep)
{
    if (keep) {
        uint8_t *op[64];
        double   lab;
        int      k, r = 0;
        out_meta(a, st, &lab);
        do {                                             /* (one call does not give all it holds) */
            frame_ptrs(st->tail, r, op);
            k = swr_convert(st->swr, op, st->tail->nb_samples - r, NULL, 0);
            if (k < 0)
                return k;
            r += k;
        } while (k && r < st->tail->nb_samples);
        if (st->cr_valid)                                /* not past the lag step's point */
            r = (int)av_clip64(ceil((ev_point(st) - lab) * a->fg_in_rate / 1e6), 0, r);
        if (r && (st->ev_on || st->fade_out)) {          /* its fades go on in it: out, to zero at its end ... */
            double g = st->ev_on ? st->ev_g : (double)st->fade_out / st->fade_len;
            fade(st->tail, 0, r, g, -g / r);
        } else                                           /* ... or in */
            fade(st->tail, 0, FFMIN(r, st->fade_in), (double)(st->fade_len - st->fade_in) / st->fade_len, 1.0 / st->fade_len);
        st->tail_n = r; st->tail_off = 0;
    }
    if (!keep || st->tail_n == st->tail->nb_samples)    /* (a flush that fit holds only the filter's own delay) */
        st->tail_drop += FFMAX(swr_get_delay(st->swr, a->fg_in_rate), 0);
    st->run = 0;
    st->pend_sil = st->pend_drop = 0;
    st->fade_in = st->fade_out = 0;
    st->ev_on = 0;
    st->meta_n = 0;
    win_reset(st);
    return 0;
}

#define AFS_LOOK 128                /* source samples the resampler needs past the next output sample (and margin) */

/* a mosaic slot's lag and its steps (2.2.3 T-523 semantics, the classic delay line's): the content before a step's skip
 * keeps the old lag, [skip, at) is skipped as the picture skips it, from at on the new lag. The run's next step (cr) and
 * the lag of its sound now (lag) */
static void map_next(AfsState *st)
{
    int i = (int)(st->taken - st->map.gone);
    if ((st->cr_valid = i < st->map.n))
        st->cr = st->map.seg[i];
    st->lag = i ? st->map.seg[i - 1].lag : st->map.lag0;
}

/* once per tick (at output position P): the slot's map, one snapshot. The compositor keeps every change past what this
 * tick plays (mv_map_step). The pictures went back before the sound: a run on air is the old timeline's and keeps its own
 * copy, 2 s at most (its last sound; the new timeline's takes over as soon as it is due). After the sound, or with steps
 * gone because the map was full (this reader stood still), the run goes on by the slot's map at once */
static void map_read(AudioState *a, AfsState *st, int64_t P)
{
    PtvLagSeg cr = st->cr;
    double lab;
    if (!a->tl_map)
        return;
    pthread_mutex_lock(&a->tl_map->lock);
    a->tl_map->span = FFMAX(a->tl_map->span, av_rescale(a->frame_size > 0 ? a->frame_size : 1024, 1000000, a->fg_in_rate));
    st->tab = a->tl_map->t;
    pthread_mutex_unlock(&a->tl_map->lock);
    if (st->back != st->tab.back) {
        int64_t keep = st->turn < 0 ? P : P + 2 * a->fg_in_rate;
        st->keep = st->run && st->taken < st->back ? FFMIN(st->keep, keep) : keep;   /* on an old copy: not renewed */
        st->back = st->tab.back;
        st->turn = st->turn < 0 ? 0 : 1;
    }
    if (!st->run)
        return;
    if (st->taken < st->tab.gone) {
        int i;
        if (st->taken < st->back && P < st->keep)
            return;
        out_meta(a, st, &lab);
        for (i = 0; i < st->tab.n && st->tab.seg[i].at <= lab; i++)
            ;
        st->taken = st->tab.gone + i;
    }
    st->map = st->tab;
    map_next(st);
    if (st->ev_on && (!st->cr_valid || st->cr.at != cr.at || st->cr.skip != cr.skip)) {
        st->fade_in = lrint(st->fade_len * (1 - st->ev_g));   /* not the step it fades into: back up from there */
        st->ev_on   = 0;
    }
}

/* feeds the run's next frame (the rest of the one being fed first) without output: its label is known before any of its
 * samples plays. 1 = fed, 0 = nothing to feed (an outage, or the next frame does not continue the run: a hole) */
static int feed_next(AudioState *a, AfsState *st)
{
    int      rate = a->fg_in_rate;
    int      fed = 0, newf = 0, r, k;
    uint8_t *ip[64], *op[64];
    AfsItem *it;
    frame_ptrs(st->scr, 0, op);
    while ((it = fifo_front(&st->q))) {
        if (!it->fixed) {
            if (newf || !run_goes_on(a, st, it))
                break;
            it->fixed = 1;
            newf      = 1;
            meta_push(a, st, it);
        }
        k = it->f->nb_samples - it->off;
        frame_ptrs(it->f, it->off, ip);
        if ((r = swr_convert(st->swr, op, 0, (const uint8_t **)ip, k)) < 0)   /* (no output asked: buffered) */
            return r;
        st->fed    += k;
        st->q.samp -= k;
        it->off    += k;
        st->src_lab = it->lab_us + av_rescale(it->off, 1000000, rate);
        fifo_pop(&st->q, 1);
        fed = 1;
    }
    return fed;
}

/* how many samples the run may play before its label reaches Y (us), exactly: what is surely before Y at 1 % off, never
 * past the start of a fed frame (a frame's label may jump: jitter within the run, an edit), sample by sample near either.
 * 0 = the run ends (no next frame continues it), < 0 = error */
static int ev_cap(AudioState *a, AfsState *st, int64_t Y, int cap)
{
    const double slow = 1 - 1.05 * AFS_RATIO_MAX;
    int          rate = a->fg_in_rate, r;
    for (;;) {
        double  lab, idx, k;
        AfsItem *it;
        out_meta(a, st, &lab);
        if (lab >= Y)
            return cap;
        idx = out_idx(a, st);
        k   = (Y - lab) * rate / 1e6 * slow;
        if (st->meta_n > 1)
            k = FFMIN(k, (st->meta[(st->meta_h + 1) % AFS_META].in - idx) * slow);
        else {
            double avail;
            it    = fifo_front(&st->q);
            avail = st->fed - idx + (it && it->fixed ? it->f->nb_samples - it->off : 0) - AFS_LOOK;
            if (avail < 1) {
                if ((r = feed_next(a, st)) <= 0)
                    return r;
                continue;
            }
            k = FFMIN(k, avail * slow);
        }
        return (int)av_clip64((int64_t)k, 1, cap);
    }
}

/* the control point at output position W: the phase loop's error, the faded step's decision; at a tick start (full)
 * also the slew. Inside a tick (a slot's lag boundary) only a step is decided */
static int control(AudioState *a, AfsState *st, int64_t W, int64_t h0, int64_t vph, int fs, int full, int *measured,
                   int64_t *e_out, struct AfsMeta *m0)
{
    int     rate = a->fg_in_rate;
    int64_t half_us = av_rescale(fs, 500000, rate);
    struct AfsMeta m = out_meta(a, st, NULL);
    int64_t door = a->tl_map ? st->lag : afs_door_us(a, m.lab - m.off), tgt = door + vph, mv = st->door_set ? tgt - st->door_prev : 0;
    int64_t e = m.lab - h0 + tgt - av_rescale(W, 1000000, rate);
    double  ff = 0, cmd;
    int     step = 0, dstep = 0, d, ret, cap = fs / 100;   /* at most 1 % per command: floor(fs * 0.01) samples */
    *m0 = m; *e_out = e;
    if (llabs(mv) > half_us)
        step = dstep = 1;                                /* a program / lag step, a phase reset: not slewed */
    else {
        ff = (double)mv / 1000000;                       /* the target's ramp (T-499's p, a small D move): fed forward */
        if (llabs(e) >= (a->multiview ? half_us : jitter_us(fs, rate))) {
            if (a->multiview)
                step = 1;                                /* a mosaic slot: at once (its residual stays within half a frame) */
            else if (st->dwell_p < 0)
                st->dwell_p = W;
            else if (W - st->dwell_p >= rate)
                step = 1;                                /* single input: off by more than the labels' jitter for 1 s */
        } else
            st->dwell_p = -1;
    }
    st->door_prev = tgt;
    st->door_set  = 1;
    *measured     = 0;
    if (step) {                                          /* fade out, then the step, then fade in */
        st->fade_out  = FFMIN(rate / 200, fs);
        st->step_e    = e;
        st->step_door = dstep;
        win_reset(st);
        return 0;
    }
    if (!full)
        return 0;
    if (st->e_n >= AFS_WIN_MIN) {                        /* the slew: a critically damped PI on the median error */
        double me = (double)win_median(st), dt = (double)fs / rate;
        double ni = st->integ + me * dt / (AFS_TAU_US * AFS_TAU_US / 1e6);
        double pi = 2 * me / AFS_TAU_US + ni;
        double tot = pi + ff * 1000000 / ((double)fs * 1000000 / rate);
        if (fabs(tot) <= AFS_RATIO_MAX || (tot > 0) != (me > 0))
            st->integ = ni;                              /* no wind-up: not integrated while saturated in its direction */
        st->ratio = 2 * me / AFS_TAU_US + st->integ;
    }                                                    /* (else: the ratio is held — a new run, a seam, a step) */
    cmd = av_clipd(st->ratio + ff * rate / fs, -AFS_RATIO_MAX, AFS_RATIO_MAX);   /* the combined command */
    st->acc += fs * cmd;
    d = av_clip((int)st->acc, -cap, cap);                /* the rest is carried (bounded: a saturated loop does not bank) */
    st->acc = av_clipd(st->acc - d, -1, 1);
    if ((ret = swr_set_compensation(st->swr, d, fs)) < 0)
        return ret;
    st->max_ppm = FFMAX(st->max_ppm, av_rescale(FFABS(d), 1000000, fs));   /* what is applied */
    *measured = 1;
    return 0;
}

/* at a lag step's point (the next sample's label is at or past it): nothing more of the old
 * content is on air, a correction still under way is superseded. A skip drops the content up to the boundary — whole
 * queued frames without the resampler, the edges to the sample — then the content at the boundary is placed exactly
 * on the new lag (the residual phase error included): silence for a step up, a drop for a step down, in full, faded
 * in. A run that ends inside the skip leaves it to the next run's start (the step stays ahead). < 0 = error */
static int take_event(AudioState *a, AfsState *st, int64_t W, int64_t h0, int64_t vph)
{
    int      rate = a->fg_in_rate, k, got;
    int64_t  at = st->cr.at, e;
    double   lab;
    struct AfsMeta m;
    AfsItem *it;
    st->ev_on    = 0;
    st->pend_sil = st->pend_drop = 0;
    st->fade_out = 0;
    out_meta(a, st, &lab);
    if (st->cr.skip < at && lab < at) {
        while ((it = fifo_front(&st->q))) {              /* the run's queued content inside the skip, up to a hole / step */
            int     nb = it->f->nb_samples;
            int64_t l0 = it->lab_us + av_rescale(it->off, 1000000, rate);
            if (l0 >= at || (!it->fixed && !run_goes_on(a, st, it)))
                break;
            k = (int)FFMIN(av_rescale_rnd(at - l0, rate, 1000000, AV_ROUND_UP), nb - it->off);
            st->skip_samp += k;
            it->off       += k;
            st->q.samp    -= k;
            it->fixed      = 1;
            st->src_lab    = it->lab_us + av_rescale(it->off, 1000000, rate);
            if (it->off < nb) {
                meta_push(a, st, it);       /* the cut frame's rest starts a new stretch */
                break;
            }
            fifo_pop(&st->q, 1);
        }
        while (lab < at) {                               /* what the resampler still holds before the boundary */
            if ((k = ev_cap(a, st, at, st->scr->nb_samples)) < 0)
                return k;
            got = k ? pull_run(a, st, st->scr, 0, k) : 0;
            if (got < 0)
                return got;
            st->skip_samp += got;
            if (got < k || !k)
                return end_run(a, st, 0);                /* the run ended inside the skip */
            out_meta(a, st, &lab);
        }
    }
    m = out_meta(a, st, &lab);
    e = m.lab - h0 + st->cr.lag + vph - av_rescale(W, 1000000, rate);
    if (e > 0)
        st->pend_sil  = av_rescale(e, rate, 1000000);
    else if (e < 0)
        st->pend_drop = av_rescale(-e, rate, 1000000);
    st->fade_in   = st->fade_len;
    st->door_prev = st->cr.lag + vph;                    /* (the door's own step is taken: the control sees none) */
    win_reset(st);
    st->bsteps++;
    st->taken++;
    map_next(st);
    return 0;
}

/* where the queued frame it plays on the slot's map as it is now (base = - h0 + the picture phase, us): its first sample
 * that no step skips and whose place is not before output position W. Returns that sample (nb_samples = none), *pos = its
 * place (none: where the sound after it goes on), *step = the steps before it, *skip = how many samples steps skipped */
static int place_of(const AfsState *st, const AfsItem *it, int64_t W, int64_t base, int rate,
                    int64_t *pos, int *step, int *skip)
{
    const struct PtvLagTab *t = &st->tab;
    int i, k = it->off, nb = it->f->nb_samples, to;
    *skip = 0;
    for (i = 0;; i++) {
        const PtvLagSeg *g = i < t->n ? &t->seg[i] : NULL;   /* (the step after this stretch) */
        int64_t p = av_rescale(it->lab_us + base + (i ? t->seg[i - 1].lag : t->lag0), rate, 1000000);
        to = g ? (int)av_clip64(av_rescale_rnd(FFMIN(g->skip, g->at) - it->lab_us, rate, 1000000, AV_ROUND_UP), k, nb) : nb;
        k     = (int)av_clip64(W - p, k, to);
        *pos  = p + k;
        *step = i;
        if (k < to || k == nb)
            return k;
        to = (int)av_clip64(av_rescale_rnd(g->at - it->lab_us, rate, 1000000, AV_ROUND_UP), k, nb);
        *skip += to - k;
        k      = to;
        if (k == nb) {
            *pos = av_rescale(g->at + base + g->lag, rate, 1000000);
            return nb;
        }
    }
}

/* frame it is the queue's first or goes: all before it is gone. The sound went back with it, before the pictures or after
 * (map_read) */
static void went_back(AfsState *st, AfsItem *it)
{
    if (it->back)
        st->turn = st->turn > 0 ? 0 : -1;
    it->back = 0;
}

/* a mosaic slot, the queue's labels went back by more than 1 s: the sound after it belongs to the pictures' new timeline
 * once they followed (their lag map collapsed), to nothing before that. One rule: once it has sound for this tick (from the
 * tick's start, when a run is on air), all before it is late and goes; as long as it has none — it is late itself — what
 * can play plays. What waits more than a second for its place then is no part of the timeline either: it does not hold
 * the queue.
 * Single input, the same rule with each frame at D of its own label. T-639: a restart, the pictures first; the sound still
 * on its old clock finds the pictures' new D by its label (3 s late, over the new clock's own sound). T-664: a frame
 * labelled just before the first picture of a clock hours ahead finds the old D and waits hours at the queue's head; there
 * the labels do not go back, so sound that is due behind a head that waits is enough */
static int follow_back(AudioState *a, AfsState *st, int64_t P, int fs, int64_t base)
{
    int      rate = a->fg_in_rate, i, k, back = 0, hit = -1, step, skip, ret;
    int      waits = st->run && st->pend_sil >= rate, head = !st->run;
    int64_t  pos;
    AfsItem *it;
    for (i = 0; i < st->q.n; i++) {
        it   = &st->q.it[(st->q.head + i) % AFS_CAP_ITEMS];
        back |= it->back;
        if (!back && (a->tl_map ? i || st->run : !head && !waits))
            continue;
        if (!a->tl_map)
            st->tab.lag0 = afs_door_us(a, it->lab_us - it->off_us + av_rescale(it->off, 1000000, rate));
        k = place_of(st, it, P, base, rate, &pos, &step, &skip);
        if (!back && head) {
            waits = pos >= P + rate;
            head  = !a->tl_map && k == it->f->nb_samples;   /* (it is late itself: the next one is the head) */
        } else if (pos < P + (st->run ? 1 : fs) && (k < it->f->nb_samples || waits)) {
            hit  = i;                                    /* (the last such stretch counts, from its first frame) */
            back = 0;
            waits = a->tl_map ? waits : 0;               /* the head goes, what is behind it waits for nothing ... */
            head  = !a->tl_map && k == it->f->nb_samples;   /* ... but this one is late too: the next one is the head */
        }
    }
    if (hit < 0)
        return 0;
    if (st->run && (ret = end_run(a, st, !st->pend_sil && !st->pend_drop)) < 0)
        return ret;
    while (hit--) {
        it = fifo_front(&st->q);
        went_back(st, it);
        note_late(a, st, it->f->nb_samples - it->off, 0);
        fifo_pop(&st->q, 1);
    }
    st->fade_in = st->fade_len;
    return 0;
}

/* the sound on air from here (a silent tick keeps it) */
static void tag_set(AfsState *st, const struct AfsMeta *m)
{
    st->tag.off  = m->off;
    st->tag.gen  = m->gen;
    st->tag.afmt = m->afmt;
    st->tag.reop = m->reop;
    st->tag.mon  = m->mon;
}

/* fill out (silence, fs samples) for [P, P + fs): the run plays on, or a new run starts at its place. < 0 = error */
static int place_tick(AudioState *a, AfsState *st, AVFrame *out, int64_t P, int64_t h0)
{
    int     fs = out->nb_samples, rate = a->fg_in_rate, F = st->fade_len;
    int64_t mv0 = a->vph_mv_wc, wpos = P, covered = 0, vph = 0, sil, e = 0, F_us = av_rescale(F, 1000000, rate);
    int     junction = 0, measured = 0, ret;
    struct AfsMeta m0 = { 0 };
    struct AfsRec *rec = &st->rec[P / fs % st->n_rec];
    AfsItem *it;

    if (st->run) {
        struct AfsMeta m = out_meta(a, st, NULL);
        a->afs_afmt = m.afmt;
        a->afs_reop = m.reop;
        tag_set(st, &m);
    } else if ((it = fifo_front(&st->q))) {
        a->afs_afmt = it->afmt;
        a->afs_reop = it->reop;
    }
    vph = afs_vph_us(a, out);                            /* the picture phase, once per tick (T-499 ramps it) */
    st->ctl  = 1;
    st->seam = 0;
    map_read(a, st, P);
    st->base    = vph - h0;
    st->base_ok = 1;
    if ((ret = follow_back(a, st, P, fs, vph - h0)) < 0)
        return ret;

    while (wpos < P + fs) {
        int     got, k, n, fading;
        int64_t X = INT64_MAX;
        double  lab = 0;
        if (st->tail_n) {                                /* the last run's end, before anything new */
            k = (int)FFMIN(st->tail_n, P + fs - wpos);
            av_samples_copy(out->extended_data, st->tail->extended_data, (int)(wpos - P), st->tail_off, k,
                            out->ch_layout.nb_channels, out->format);
            st->tail_n -= k; st->tail_off += k;
            wpos += k; covered += k;
            junction = 1;
            continue;
        }
        if (st->run) {
            if (st->cr_valid) {                          /* a lag step ahead */
                X = ev_point(st);
                out_meta(a, st, &lab);
                if (lab >= X) {                          /* there: nothing past the point plays on the old lag */
                    if ((ret = take_event(a, st, wpos, h0, vph)) < 0)
                        return ret;
                    junction = 1;
                    continue;
                }
                if (!st->ev_on && !st->pend_sil && !st->pend_drop && lab >= X - F_us) {
                    st->ev_on   = 1;                     /* the fade into it, from the gain now (a control step's fade in
                                                          * progress is taken over: the step places exactly) */
                    st->ev_n    = FFMAX((int)ceil((X - lab) * rate / 1e6), 1);
                    st->ev_g    = FFMIN(st->fade_out ? (double)st->fade_out / F : 1, (double)(F - st->fade_in) / F);
                    st->fade_in = st->fade_out = 0;
                    junction    = 1;
                }
            }
            if (st->pend_sil) {                          /* a faded step: its silence (out is silent already) */
                k = (int)FFMIN(st->pend_sil, P + fs - wpos);
                st->pend_sil -= k;
                wpos += k;
                junction = 1;
                continue;
            }
            if (st->pend_drop) {                         /* a faded step: the sound it was behind (up to a lag step's point) */
                k = (int)FFMIN(st->pend_drop, fs);
                if (st->cr_valid && (k = ev_cap(a, st, X, k)) <= 0) {
                    if (k < 0)
                        return k;
                    if ((ret = end_run(a, st, 0)) < 0)
                        return ret;
                    junction = 1;
                    continue;
                }
                got = pull_run(a, st, st->scr, 0, k);
                if (got < 0)
                    return got;
                st->pend_drop -= got;
                note_late(a, st, got, 0);
                junction = 1;
                if (got < k && (ret = end_run(a, st, 1)) < 0)
                    return ret;
                continue;
            }
            if (st->ctl && !st->fade_out && !st->ev_on) {   /* a control point */
                int ms = 0;
                if ((ret = control(a, st, wpos, h0, vph, fs, wpos == P, &ms, &e, &m0)) < 0)
                    return ret;
                measured = ms;
                st->ctl = 0;
            }
            n = (int)(P + fs - wpos);
            if (st->fade_out)
                n = FFMIN(n, st->fade_out);
            if (st->cr_valid) {                          /* never past the lag step's point (nor the fade's start) */
                if ((k = ev_cap(a, st, st->ev_on ? X : X - F_us, n)) < 0)
                    return k;
                if (!k) {                                /* the run ends here (an outage, a hole) */
                    if ((ret = end_run(a, st, 1)) < 0)
                        return ret;
                    junction = 1;
                    continue;
                }
                n = k;
            }
            got = pull_run(a, st, out, (int)(wpos - P), n);
            if (got < 0)
                return got;
            if (st->fade_in && got > 0) {
                k = FFMIN(st->fade_in, got);
                fade(out, (int)(wpos - P), k, (double)(F - st->fade_in) / F, 1.0 / F);
                st->fade_in -= k;
            }
            fading = st->fade_out || st->ev_on;
            if (st->ev_on && got > 0) {                  /* into the lag step's point: to zero there */
                k = FFMIN(st->ev_n, got);
                if (k) {
                    double dg = st->ev_g / st->ev_n;
                    fade(out, (int)(wpos - P), k, st->ev_g, -dg);
                    st->ev_g -= dg * k;
                    st->ev_n -= k;
                }
                if (got > k)
                    fade(out, (int)(wpos - P) + k, got - k, 0, 0);
            } else if (st->fade_out && got > 0) {        /* (a run that ends inside: faded to zero over what came) */
                double g0 = (double)st->fade_out / F;
                fade(out, (int)(wpos - P), got, g0, -(got < n ? g0 / got : 1.0 / F));
            }
            if (st->fade_out && !st->ev_on && got == n) {
                st->fade_out -= got;
                if (!st->fade_out) {                     /* faded out: the step */
                    if (st->step_e > 0)
                        st->pend_sil  = av_rescale(st->step_e, rate, 1000000);
                    else
                        st->pend_drop = av_rescale(-st->step_e, rate, 1000000);
                    st->fade_in = F;
                    st->steps++;
                    step_log(a, st, st->step_door ? (a->multiview ? "the slot's lag stepped: off by"
                                                                  : "the program delay stepped: off by")
                                                  : "the sound was off its place by", st->step_e);
                    st->ctl = 1;
                }
            }
            if (fading)
                junction = 1;
            wpos    += got;
            covered += got;
            if (got < n) {                               /* the run ended (a hole, a step, an outage): no step taken */
                if ((ret = end_run(a, st, !st->fade_out)) < 0)   /* (faded out over what came) */
                    return ret;
                junction = 1;
            }
            continue;
        }
        if (!(it = fifo_front(&st->q)))
            break;
        {   /* a new run starts at its place */
            int     step, skip;
            int64_t s0, js = atomic_load_explicit(&g_join_src_us, memory_order_acquire);
            if (js != AV_NOPTS_VALUE && !st->joined) {   /* 2.4.1 T-506: sound from before the first source picture is
                                                          * not played over the bars */
                if (it->lab_us < js) {
                    fifo_pop(&st->q, 1);
                    continue;
                }
                st->joined = 1;
            }
            went_back(st, it);
            if (!a->tl_map)
                st->tab.lag0 = afs_door_us(a, it->lab_us - it->off_us + av_rescale(it->off, 1000000, rate));
            k = place_of(st, it, wpos, vph - h0, rate, &s0, &step, &skip);
            if (s0 >= P + fs)                            /* not due yet (what a step skips neither: it may still change) */
                break;
            note_late(a, st, k - it->off - skip, s0 <= 0);   /* before the first tick: pre-anchor, not late */
            st->skip_samp += skip;
            st->q.samp    -= k - it->off;
            it->off        = k;
            if (skip || st->taken != st->tab.gone + step)
                st->fade_in = F;                         /* (a step's content: faded in) */
            if (k == it->f->nb_samples) {
                fifo_pop(&st->q, 1);
                continue;
            }
            st->bsteps += st->taken != st->tab.gone + step;
            if ((ret = swr_init(st->swr)) < 0)
                return ret;
            wpos          = s0;
            st->run       = 1;
            st->fed       = 0;
            st->meta_n    = 0;
            st->src_lab   = it->lab_us + av_rescale(it->off, 1000000, rate);
            st->map       = st->tab;
            st->taken     = st->tab.gone + step;
            map_next(st);
            meta_push(a, st, it);
            tag_set(st, &st->meta[st->meta_h]);          /* (its first tick has no reading, but its events) */
            st->tag.door  = st->lag;
            st->door_prev = st->lag + vph;
            st->door_set  = 1;
            it->fixed     = 1;
            st->acc       = 0;
            st->ctl       = 0;                           /* first control at the next tick */
            st->seam      = 0;
            if ((ret = swr_set_compensation(st->swr, (int)(fs * av_clipd(st->ratio, -AFS_RATIO_MAX, AFS_RATIO_MAX)), fs)) < 0)
                return ret;                              /* the held ratio */
            win_reset(st);
            st->resets++;
            junction = 1;
        }
    }
    /* a seam crossed anywhere in the tick (every transition, A->B->A too): the error median never spans it */
    if (st->seam)
        win_reset(st);
    /* a tick is accepted (timing history, the sensor) only if one run covered it whole, with no junction and no seam */
    if (!measured || !st->run || junction || covered != fs || st->seam)
        measured = 0;
    st->seam = 0;
    if (measured) {
        st->e_win[st->e_i] = e;
        st->e_i = (st->e_i + 1) % AFS_WIN;
        st->e_n = FFMIN(st->e_n + 1, AFS_WIN);
    }
    rec->p  = P;
    rec->c  = m0.lab;
    rec->ok = measured;
    note_air(a, st, fs, covered);
    st->sil_samp = covered ? 0 : st->sil_samp + fs;
    sil = av_rescale(st->sil_samp, 1000000, rate);
    if (a->dbg_k >= 0 && a->dbg_k < PTV_MAX_AUDIO)
        atomic_store_explicit(&g_afill_us[a->dbg_k], sil >= AFS_FILL_MIN ? sil : 0, memory_order_relaxed);
    if (st->run)
        st->tag.door = st->door_prev - vph;
    st->tag.filled = sil >= AFS_FILL_MIN;
    st->tag.vmv    = a->vph_mv_wc != mv0;
    rec->tag       = st->tag;
    return 0;
}

/* T-670: sound that keeps coming after its place was read, by no more than AFS_WAIT_MAX: read that much later from here. Its
 * labels and its place do not change. Only sound whose own picture was shown before it came counts (g_pic_lab): its place is
 * final then (the program delay is the picture's), so it is late against its picture, whatever the pictures do — on a source
 * slower than real time they are late all the time and the program delay takes that, never the sound's own distance behind
 * them (T-672: 1.25 s muxed, silent for minutes). Sound late together with its picture (a stall) says nothing. A tail that
 * comes at once (after an outage) is no evidence either: it spans no wall time, and how late it was does not count, only
 * what a second arrival confirms. Sound less late with every frame is a backlog. What a lag step skips has no place.
 * A mosaic slot's lag does not move for pictures up to 2 ticks late (T-532): sound that late has its final place too, its
 * picture shown or not (a starved slot lost 4 s of sound in 13, mv-t540) */
static void wait_check(AudioState *a, AfsState *st, int fs, int64_t w, int64_t hu, int64_t pt, int64_t td)
{
    int i;
    for (i = st->q.n; i > 0 && !st->q.it[(st->q.head + i - 1) % AFS_CAP_ITEMS].seen; i--)
        ;
    for (; i < st->q.n; i++) {
        AfsItem *it  = &st->q.it[(st->q.head + i) % AFS_CAP_ITEMS];
        int64_t  dur = av_rescale(it->f->nb_samples, 1000000, a->fg_in_rate), need, ev;
        int      step, skip, early = it->lab_us - it->off_us + dur > it->pic;
        it->seen = 1;
        /* T-683: labels that went back over what came already (the sound's alone: the timeline sends them on until the
         * pictures answer) are no lateness. Until they pass the old end; further back than any wait = another timeline */
        ev = it->lab_us + dur;
        if (ev <= st->lw_end && ev > st->lw_end - AFS_WAIT_MAX)
            continue;
        st->lw_end = ev;
        /* T-686: a step of its labels is being judged: late or labelled wrong, the answer tells (a relabel of -1.8 s had the
         * output wait 2 s for good) */
        if (it->mon.chk == 2)
            continue;
        if (!st->base_ok || (early && !a->tl_map))
            continue;
        if (!a->tl_map)
            need = av_rescale(it->lab_us + afs_door_us(a, it->lab_us - it->off_us) + st->base, a->fg_in_rate, 1000000);
        else if (place_of(st, it, INT64_MIN / 4, st->base, a->fg_in_rate, &need, &step, &skip) >= it->f->nb_samples)
            continue;
        /* the house position when it came against the start of the reader's tick that its place is in */
        need = av_rescale(need / fs * fs, 1000000, a->fg_in_rate);
        need = hu + av_rescale(it->wc - w, td, pt) - need;
        /* T-683: the pictures themselves come later than the slot's lag allows: it re-locks within 1 s, and until then neither
         * the sound's place nor its distance behind them (their cushion is gone) is the one it will have */
        if (a->tl_map && !early && need - (it->pic - (it->lab_us - it->off_us)) > AFS_WAIT_SLOT)
            continue;
        if (need <= st->wait || need > (early ? AFS_WAIT_SLOT : AFS_WAIT_MAX))
            continue;
        if (!st->lw_us || it->wc - st->lw_wc > AFS_WAIT_WIN || it->gen != st->lw_gen || it->reop != st->lw_reop) {
            st->lw_wc  = st->lw_at = it->wc;
            st->lw_us  = st->lw_max = st->lw_cur = st->lw_top = 0;
            st->lw_gen = it->gen;
            st->lw_reop = it->reop;
        }
        if (it->wc - st->lw_at >= AFS_WAIT_EV0) {        /* another arrival: a backlog is decoded in less, pauses and all */
            st->lw_at  = it->wc;
            st->lw_top = FFMAX(st->lw_top, st->lw_cur);
            st->lw_cur = 0;
        }
        st->lw_us  += dur;
        st->lw_cur  = FFMAX(st->lw_cur, need);
        st->lw_max  = FFMAX(st->lw_max, FFMIN(st->lw_top, st->lw_cur));   /* the second latest arrival's */
        ev = av_clip64(st->lw_max, AFS_WAIT_EV0, AFS_WAIT_EV);
        if (st->lw_max > st->wait && need >= st->lw_max - AFS_WAIT_FALL && st->lw_us >= ev && it->wc - st->lw_wc >= ev) {
            int64_t old = st->wait;
            /* later and later (a source that falls behind, not jitter): each step twice the margin of the last */
            st->lw_marg = st->lw_marg && it->wc - st->lw_up < AFS_WAIT_WIN ? 2 * st->lw_marg : AFS_WAIT_MARG;
            st->lw_up   = it->wc;
            st->wait  = FFMIN3(st->lw_max + st->lw_marg, AFS_WAIT_MAX, old + AFS_WAIT_STEP);
            st->lw_us = 0;
            av_log(NULL, AV_LOG_INFO, "[PTV-AFS] a%d(in%d) the source sends this sound late against its pictures: read %.0f ms "
                   "later from here (was %.0f ms; labels and lip sync stay, the output waits for it)\n", a->dbg_k, a->dbg_in,
                   st->wait / 1000.0, old / 1000.0);
        }
    }
}

static void drop_queue(AfsState *st)
{
    while (st->q.n) {
        st->end_samp += fifo_front(&st->q)->f->nb_samples - fifo_front(&st->q)->off;
        fifo_pop(&st->q, 1);
    }
}

void *afs_reader_thread(void *arg)
{
    AudioState *a  = arg;
    AfsState   *st = a->afs_st;
    AVRational  stb = a->afsrc->outputs[0]->time_base;
    int         fs = a->frame_size > 0 ? a->frame_size : 1024, rate = a->fg_in_rate, eof = 0, i;
    int64_t     P = 0, h0 = AV_NOPTS_VALUE, w = 0, hu = 0, pt = 0, td = 0, horizon = INT64_MAX;

    av_log(NULL, AV_LOG_INFO, "[PTV-AFS] a%d(in%d) audio frame sync: one %d-sample frame per house tick, sound placed "
           "at its label, holes silent (the door, the fills and the corrector are off, the post-event sync check only observes)\n",
           a->dbg_k, a->dbg_in, fs);
    a->afs_base_samp = 0;
    while (!anchor_read(&w, &hu, &pt, &td)) {        /* the house clock has not ticked yet */
        eof = take_ring(a, st);
        if (atomic_load_explicit(&anc_end, memory_order_acquire)) {
            if (anchor_read(&w, &hu, &pt, &td))      /* it ticked just before it ended */
                break;
            goto finish;                             /* it never will: nothing can be placed */
        }
        av_usleep(2000);
    }
    for (;;) {
        int64_t T = av_rescale(P, 1000000, rate), now;
        AVFrame *out;
        if (horizon == INT64_MAX) {
            for (;;) {                               /* due when the picture passed T, at the latest a tick after it */
                int64_t dl;
                if (atomic_load_explicit(&anc_end, memory_order_acquire) ||
                    !anchor_read(&w, &hu, &pt, &td) || hu >= T + st->wait)
                    break;
                dl  = w + av_rescale(T + st->wait - hu, pt, td) + td;
                now = av_gettime_relative();
                if (now >= dl)
                    break;
                av_usleep((unsigned)FFMIN(dl - now, 2000));
            }
            if (atomic_load_explicit(&anc_end, memory_order_acquire)) {
                /* the house clock ended: sound is placed up to its last picture + a short tail, never further */
                anchor_read(&w, &hu, &pt, &td);
                horizon = av_rescale(hu + td + AFS_TAIL_US, rate, 1000000);
            }
        }
        eof = take_ring(a, st);
        wait_check(a, st, fs, w, hu, pt, td);
        note_late(a, st, 0, 0);
        if (eof && !st->q.n && !st->run && !st->tail_n)
            break;                                   /* all the writer's sound is out (a run on air played out): no padding */
        if (h0 == AV_NOPTS_VALUE) {
            pthread_mutex_lock(a->h0_lock); h0 = *a->h0; pthread_mutex_unlock(a->h0_lock);
        }
        if (horizon != INT64_MAX && (P >= horizon || h0 == AV_NOPTS_VALUE))
            break;                                   /* (a slot that never bound: nothing to place) */
        out = av_frame_alloc();
        if (!out)
            goto fail;
        out->format      = a->fg_in_fmt;
        out->sample_rate = rate;
        out->nb_samples  = fs;
        av_channel_layout_copy(&out->ch_layout, &a->fg_in_chl);
        if (av_frame_get_buffer(out, 0) < 0) {
            av_frame_free(&out);
            goto fail;
        }
        av_samples_set_silence(out->extended_data, 0, fs, out->ch_layout.nb_channels, out->format);
        if (h0 != AV_NOPTS_VALUE) {                  /* a slot that has not bound yet: silence */
            pthread_mutex_lock(a->h0_lock); h0 = *a->h0; pthread_mutex_unlock(a->h0_lock);
            if (place_tick(a, st, out, P, h0) < 0) {
                av_frame_free(&out);
                goto fail;
            }
        }
        out->pts = av_rescale_q(a->afs_base_samp + P, (AVRational){ 1, rate }, stb);
        if (av_buffersrc_add_frame(a->afsrc, out) < 0 || audio_drain_fg_afs(a) < 0) {
            av_frame_free(&out);
            goto fail;
        }
        av_frame_free(&out);
        P += fs;
    }
    goto finish;
fail:
    /* T-657: no memory or a failed filter — like a dead video graph the channel restarts, it never runs on without its sound */
    if (!atomic_load_explicit(&anc_end, memory_order_acquire)) {
        av_log(NULL, AV_LOG_ERROR, "[PTV-AFS] a%d(in%d) the audio frame sync failed at %.1f s — exiting 4 for a re-probe\n",
               a->dbg_k, a->dbg_in, P / (double)rate);
        fflush(NULL);
        _exit(4);
    }
    /* the channel is ending: only the track ends, the writer too (demux is unblocked) */
    av_log(NULL, AV_LOG_ERROR, "[PTV-AFS] a%d(in%d) the audio frame sync failed at %.1f s — this audio track ends\n",
           a->dbg_k, a->dbg_in, P / (double)rate);
    atomic_store_explicit(&a->afs_failed, 1, memory_order_relaxed);
finish:
    for (;;) {                                       /* what is left is never placed; free the writer's frames to its end */
        drop_queue(st);
        if (eof)
            break;
        av_usleep(5000);
        eof = take_ring(a, st);
    }
    drop_queue(st);
    if (av_buffersrc_add_frame(a->afsrc, NULL) >= 0)
        audio_drain_fg_afs(a);
    audio_encode_push_afs(a, NULL);
    av_log(NULL, AV_LOG_INFO, "[PTV-AFS] a%d(in%d) end: %.1f ms of late sound dropped, %.1f ms over the %d s ring "
           "dropped, %.1f ms past the last picture not placed; phase loop: %"PRId64" runs, %"PRId64" faded steps, "
           "ratio at most %+"PRId64" ppm off, %.1f ms of run ends dropped; %"PRId64" lag steps, %.1f ms skipped with the "
           "picture; %"PRId64" frame starts lost\n", a->dbg_k, a->dbg_in,
           st->late_samp * 1000.0 / rate, (st->ovf_samp + st->qovf_samp) * 1000.0 / rate, AFS_CAP_SEC,
           st->end_samp * 1000.0 / rate, st->resets, st->steps, st->max_ppm, st->tail_drop * 1000.0 / rate,
           st->bsteps, st->skip_samp * 1000.0 / rate, st->meta_lost);
    for (i = 0; i < a->n_out; i++) {                 /* EOF marker to each muxer */
        AVPacket *e = NULL;
        av_thread_message_queue_send(a->mux_q[i], &e, 0);
    }
    return NULL;
}
