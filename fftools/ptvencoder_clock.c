#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>   /* _exit() — 1.0.1-pre26 wedge-free fatal path */
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#include <math.h>

#include "libavutil/avutil.h"
#include "libavutil/avstring.h"
#include "libavutil/log.h"
#include "libavutil/opt.h"
#include "libavutil/time.h"
#include "libavutil/parseutils.h"
#include "libavutil/mathematics.h"
#include "libavutil/crc.h"
#include "libavutil/bswap.h"
#include "libavutil/samplefmt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/channel_layout.h"
#include "libavutil/audio_fifo.h"
#include "libavutil/threadmessage.h"
#include "libavutil/hwcontext.h"
#include "libavutil/imgutils.h"
#include "libavformat/avformat.h"
#include "libavcodec/avcodec.h"
#include "libavfilter/avfilter.h"
#include "libavfilter/buffersrc.h"
#include "libavfilter/buffersink.h"
#include "libswresample/swresample.h"

#include "ptvencoder.h"

/* PTV-EMPTY: edge-triggered per-queue starvation logger. Logs a refill line with the empty duration
 * for episodes >=200ms, plus (only when hb != NULL) a 5s chronic heartbeat while empty. Returns the
 * episode duration (us) when a >=200ms episode just ended, else 0 — the adaptive cushion feeds on
 * frame_q episodes. v0.9.10: no heartbeat for video_q/mux_q (empty is their NORMAL state — the
 * consumer drains them instantly; a healthy channel reads "empty" at every sample. Only frame_q
 * empty means real starvation → it keeps the heartbeat). */
static int64_t ptv_empty_watch(const char *name, int depth, int64_t now,
                               int64_t *since, int64_t *hb, int64_t log_thresh_us)
{
    if (depth == 0) {
        if (*since == 0) { *since = now; if (hb) *hb = now; }  /* enter empty silently (normal 0-crossings are noise) */
        else if (hb && g_diag && now - *hb >= 5000000) {       /* chronic: heartbeat every 5s so "empty now" is visible
                                                                * (2.0.0: DIAG — [PTV-SRC] still STALLED covers outages) */
            *hb = now;
            av_log(NULL, AV_LOG_INFO, "[PTV-EMPTY] %s still empty %lldms\n",
                   name, (long long)((now - *since) / 1000));
        }
    } else if (*since) {
        int64_t dur = now - *since;
        *since = 0;
        if (dur >= 200000) {                                   /* episodes >=200ms are real starvation, not tick jitter */
            if (dur >= log_thresh_us)                          /* 0.9.10.1: per-episode line only above the caller's threshold
                                                                * (frame_q passes 2s — sub-2s episodes go to the 60s SUMMARY;
                                                                * a 23.976-film segment produced one line every few seconds) */
                av_log(NULL, AV_LOG_INFO, "[PTV-EMPTY] %s refilled after %lldms empty\n",
                       name, (long long)(dur / 1000));
            return dur;
        }
    }
    return 0;
}
/* PTV_NVENC_SERIALIZE (2026-07-06 scale incident, opt-in): serialize all rung threads' video
 * encoder calls behind ONE process-wide mutex. Rationale: each avcodec_send/receive on NVENC
 * enters the NVIDIA Resource-Manager rwlock via ioctl; 6 rung threads x N processes contending
 * it collapses the driver lock into osq_lock spinning (measured 32% of box CPU at 56 channels;
 * ffmpeg drives the same encoders from ONE thread per process at sys=5%). Serializing cuts this
 * process's concurrent RM callers 6 -> 1. Costs sub-tick wall jitter only: pacing sleeps, PTS
 * math and the delivery gate are untouched (the gate drain runs OUTSIDE the lock so a full
 * mux_q can never stall sibling rungs behind the mutex). Default OFF until soaked. */
int             g_nvenc_serialize = 0;
int             g_gop_align = 0;          /* 2.2 T-426: the output GOP in ticks (0 = each encoder its own) */
static pthread_mutex_t g_enc_serial_lock = PTHREAD_MUTEX_INITIALIZER;

/* Drain an encoder, pushing packets to the mux queue. frame=NULL flushes. When `gate` is set, the
 * video front (the newest emitted DTS) is published and the held audio/copy is released in lockstep
 * (§7.5a). Video packets ALWAYS go straight to mux_q — they are the gating front, never held. */
static int encode_push_inner(AVThreadMessageQueue *mux_q, AVCodecContext *enc,
                             AVStream *ost, AVFrame *frame, DlvGate *gate, int *need_drain)
{
    int ret;
    /* Let the ENCODER choose the GOP: clear the decoder's leftover I/P/B
     * classification. Otherwise mpeg2video (and any pict_type-honoring encoder)
     * tries to replicate the source's frame types — h264's long B-runs trip
     * "too many B-frames in a row" and stall; NVENC's forced-IDR GOP can misalign. */
    if (frame)
        frame->pict_type = AV_PICTURE_TYPE_NONE;
    /* 2.2 T-426 (spec D40): the GOP is the output timeline's, not each encoder's — an IDR on every frame whose tick is a
     * multiple of the GOP, on every rung alike, so ABR segments line up. Each encoder counted from its own first frame:
     * cor-3 NTD's 720p and 480p rungs put their IDRs 2 frames apart for the life of the process */
    if (frame) {   /* TEST-ONLY (PTV_TEST_RUNG_SKIP=K:N): the K-th video encoder (0-based, in first-use order) gets its first N
                    * frames withheld — a rung whose encoder starts late, as cor-3's rungs did (T-426); K:N@T = N frames from tick T on instead */
        static const char *ts = (const char *)-1;
        static AVCodecContext *seen[8];
        static int nseen, skipped;
        int k = -1, i;
        if (ts == (const char *)-1) ts = getenv("PTV_TEST_RUNG_SKIP");
        if (ts) {
            for (i = 0; i < nseen; i++) if (seen[i] == enc) k = i;
            if (k < 0 && nseen < 8) { seen[nseen] = enc; k = nseen++; }
            if (k == atoi(ts) && strchr(ts, ':') && skipped < atoi(strchr(ts, ':') + 1) &&
                (!strrchr(ts, '@') || frame->pts >= atoi(strrchr(ts, '@') + 1))) {
                skipped++;
                return 0;
            }
        }
    }
    if (frame && g_gop_align > 0 && frame->pts != AV_NOPTS_VALUE) {
        /* T-714: the first frame of a new GOP, also when the one on the tick itself was dropped before this encoder: it knows
         * the GOP length and would place an IDR of its own later. enc->opaque = the last frame's GOP number + 1 */
        int64_t n = frame->pts / g_gop_align + 1;
        if (frame->pts % g_gop_align == 0 || (enc->opaque && n > (intptr_t)enc->opaque))
            frame->pict_type = AV_PICTURE_TYPE_I;
        enc->opaque = (void *)(intptr_t)n;
    }
    ret = avcodec_send_frame(enc, frame);
    if (ret < 0)
        return ret;
    for (;;) {
        AVPacket *pkt = av_packet_alloc();
        if (!pkt)
            return AVERROR(ENOMEM);
        ret = avcodec_receive_packet(enc, pkt);
        if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) {
            av_packet_free(&pkt);
            if (gate) *need_drain = 1;    /* video front advanced this call → release caught-up audio/copy (outside the serialize lock) */
            return 0;
        }
        if (ret < 0) {
            av_packet_free(&pkt);
            return ret;
        }
        av_packet_rescale_ts(pkt, enc->time_base, ost->time_base);
        pkt->stream_index = ost->index;
        {
            int64_t dts_us = gate && pkt->dts != AV_NOPTS_VALUE
                           ? av_rescale_q(pkt->dts, ost->time_base, AV_TIME_BASE_Q) : AV_NOPTS_VALUE;
            /* §7.5b invariant: publish the encoder front BEFORE the packet can be held — the
             * audio gate's release key (v_enc_dts_hi) must never depend on video DELIVERY
             * (see the symmetric-gate header in ptvencoder_gate.c). Timing-invisible when the
             * video hold is off: the only v_enc_dts_hi reader is dlv_drain, which runs after
             * this whole call. */
            if (gate && dts_us != AV_NOPTS_VALUE) dlv_publish_video(gate, dts_us);
            if (gate && gate->v_on && dts_us != AV_NOPTS_VALUE) {
                ret = dlv_video_deliver(gate, pkt, dts_us);       /* §7.5b: send now, or hold EARLY video */
                if (ret < 0)
                    return ret;                                   /* mux gone */
            } else {
                ret = av_thread_message_queue_send(mux_q, &pkt, 0);   /* blocking; video bypasses the gate */
                if (ret < 0) {
                    av_packet_free(&pkt);
                    return ret;                                   /* mux gone */
                }
            }
        }
    }
}

static int encode_push(AVThreadMessageQueue *mux_q, AVCodecContext *enc,
                       AVStream *ost, AVFrame *frame, DlvGate *gate)
{
    int need_drain = 0, ret;
    if (g_nvenc_serialize) pthread_mutex_lock(&g_enc_serial_lock);
    ret = encode_push_inner(mux_q, enc, ost, frame, gate, &need_drain);
    if (g_nvenc_serialize) pthread_mutex_unlock(&g_enc_serial_lock);
    if (need_drain && gate) {
        dlv_drain(gate);
        dlv_video_drain(gate);   /* §7.5b: the drain above advanced a_dlv_dts_hi — release caught-up video */
    }
    return ret;
}

/* Content index of a source pts on the house grid — THE single copy of the stamping arithmetic
 * (EXACTTICK exact-rational, integer-tick fallback). The v0.9.11 pulldown lookahead uses the SAME
 * function for its hold decision so lookahead and stamp can never disagree (a diverging second
 * copy would reintroduce the monotonic-guard ratchet). Returns -1 when not computable. */
/* 2.3 v2: a picture late by at most this many ticks moves D (a slip) instead of being dropped */
#define PTV_SLIP_T 2
/* 2.3.0-pre4 T-582: a faster source's surplus lies at most this far behind the content already shown; further = the
 * source's time went back (a re-lock) */
#define PTV_SURPLUS_US 1000000
/* 2.3.0-pre4 T-584: content_index() when no index can be computed (no time stamp, no anchor yet). A label before the
 * house origin has a NEGATIVE index (a source whose time went back further than the channel has run); this lies far
 * below any of those, and far enough from INT64_MIN that the clock's sums with it cannot overflow */
#define PTV_NO_CI (INT64_MIN / 4)
#define PTV_SB_GATHER_US 300000     /* 2.4.1 T-506: the probe's backlog is decoded before the join is placed */

static int64_t content_index(VideoCtx *v, int64_t src_pts)
{
    int64_t house_us;
    if (src_pts == AV_NOPTS_VALUE || *v->h0 == AV_NOPTS_VALUE) return PTV_NO_CI;
    house_us = av_rescale_q(src_pts, v->out_tb, AV_TIME_BASE_Q) - *v->h0;
    /* 2.3.0-pre4 T-584: no clamp at the origin. h0 is the first decoded picture, so only a source whose time went back
     * further than the channel has run labels before it; clamped, every such picture had index 0 and after the first
     * one the slot rule took the rest for surplus: a frozen picture (t582b on restartlate_7157, 99 s). The program map
     * places a negative index like any other (slot = index + D) */
    /* 2.1 T-413: a source faster than the house — the decision line half a SOURCE picture past the tick, between two
     * pictures, never on one. On the nearest-tick line a 2:1 pair puts every second picture ON the half tick, and the first
     * picture popped for a tick (decimation keeps the first that advances) was the one half a tick early: 59.94 -> 29.97
     * showed every picture 16.7 ms late, the sound -16.5 ms by content. Now the shown picture is within half a source
     * period of its tick either way. Not learned / not faster: the nearest tick, as before */
    if (v->src_per_us > 0 && v->src_per_us < v->tick_dur_us) {
        if (g_exacttick && v->out_fps.num > 0)
            return av_rescale_rnd(house_us + v->src_per_us / 2, v->out_fps.num, 1000000LL * v->out_fps.den, AV_ROUND_DOWN);
        return (house_us + v->src_per_us / 2) / v->tick_dur_us;
    }
    if (g_exacttick && v->out_fps.num > 0)
        return av_rescale_rnd(house_us, v->out_fps.num, 1000000LL * v->out_fps.den, AV_ROUND_NEAR_INF);
    return (house_us + v->tick_dur_us / 2) / v->tick_dur_us;
}

#define PTV_PP_STEPS 256    /* 2.2.2 T-512: picture steps kept per 2 s learner window (T-413; 120 fps = 240) */

/* 2.2.2 T-499: the picture-phase estimator (master rung, output thread; ptvencoder.h g_vphase). Feed-forward: the samples
 * are label arithmetic only (the tick a fresh picture's label rounded to, minus the label), so the sound's own move is not
 * in them — no loop. Half-second windows on the circle of one rounding period P; a window is coherent when its pictures
 * agree (resultant length >= 0.9: a constant phase, a splice step, a slow walk; not a pulldown or a rate conversion by
 * repeat / skip, whose pictures land all over the period; a window of under 8 pictures is not coherent either, unless damaged input left them out). The target
 * is F(phase) of the latest coherent window after two in a row; 5 s without a coherent window, or a source that slips
 * whole pictures against the grid faster than the sound can follow inside P/2 (vphase_window()), puts the target at 0 =
 * the label placement of 2.2.1. */
typedef struct VPhase {
    int64_t P;                  /* the rounding period the open window is collected on (us) */
    int     mode;               /* slow_arm | film_arm << 1 of the open window */
    double  s, c;               /* sums of sin / cos of 2 pi r / P */
    int     n, dmg;             /* samples; pictures left out for damaged input in this window */
    int64_t t0;                 /* the output tick the window opened on; -1 = none */
    int     coh, inc;           /* coherent / incoherent windows in a row */
    int     have_phi;
    int64_t phi;                /* the previous coherent window's phase (us, +-P/2) */
    int64_t phi_g;              /* the phase the target was last taken from; INT64_MIN = none (not followed) */
    int     wsign, fast;        /* the last whole-picture slip's direction; slips come faster than the sound can follow */
    int64_t wrap_wc, fast_wc;
    int64_t r_prev;             /* the previous fresh picture's r (us); INT64_MIN = none */
    int64_t g;                  /* the target without the test bias (us) */
    int64_t ev_wc, dg_wc;       /* the last default-log / DIAG line */
} VPhase;

/* The target for a phase: the phase itself, falling linearly to 0 in a band next to +-P/2. The phase is a point on a
 * circle and +P/2 and -P/2 are the same point (the picture moves one tick there): F is continuous across it, so the
 * sound never has a step to make, and |F - phase| <= P/2 everywhere. */
static int64_t vph_F(int64_t phi, int64_t P)
{
    int64_t h = P / 2, w = FFMIN(PTV_VPH_BAND_US, P / 4), a = llabs(phi);
    if (a <= h - w)
        return phi;
    if (a >= h || w <= 0)
        return 0;
    return (phi < 0 ? -1 : 1) * ((h - w) * (h - a) / w);
}

static void vphase_reset(VPhase *p, int64_t P, int mode)
{
    p->P = P; p->mode = mode;
    p->s = p->c = 0; p->n = 0; p->dmg = 0; p->t0 = -1;
    p->coh = 0; p->have_phi = 0; p->wsign = 0; p->fast = 0;
    p->phi_g = INT64_MIN;
    p->r_prev = INT64_MIN;
}

/* How long the sound takes to move d us: 2 ms/s, 4 ms/s for the part beyond 20 ms (vph_door()). */
static double vph_move_s(int64_t d)
{
    d = llabs(d);
    return (d > PTV_VPH_FAR_US ? (d - PTV_VPH_FAR_US) / 1e3 / PTV_VPH_SLEW_FAR + PTV_VPH_FAR_US / 1e3 / PTV_VPH_SLEW
                               : d / 1e3 / PTV_VPH_SLEW);
}

static void vphase_window(VPhase *p, int64_t now)
{
    int64_t g = p->g, h = p->P / 2, w = FFMIN(PTV_VPH_BAND_US, p->P / 4);
    /* The fastest slip the sound can follow inside P/2: in the band the target moves (h - w) / w times as fast as the
     * phase, and the door moves the sound at most PTV_VPH_SLEW_FAR us per ms there (g_vph_seam). Two slips the same way
     * closer than P / that phase rate are a frame-rate conversion (30 fps: 61 s = 545 ppm; 25 fps: 90 s = 444 ppm) */
    int64_t slip_us = w > 0 ? p->P * (h - w) / w * 1000 / PTV_VPH_SLEW_FAR : 0;
    double  R = 0;
    int     coherent = 0, seam = 0, step = 0;
    const char *why = NULL;             /* why the target left the phase; NULL = it is the phase */
    if (p->n >= 8) {
        R = hypot(p->s, p->c) / p->n;
        coherent = R >= 0.9;
    }
    if (coherent) {
        int64_t phi = llrint(atan2(p->s, p->c) / (2 * M_PI) * p->P);
        /* a whole picture slipped = the SHORT way from the previous phase to this one goes through +-P/2 (the picture
         * moved a tick); a splice from +9 to -9 ms goes the long way round the circle's seam and is no slip */
        int sl = !p->have_phi || p->P - llabs(phi - p->phi) >= p->P / 4 ? 0 : phi < p->phi ? 1 : -1;
        if (sl) {                       /* back and forth at the line (label wobble) cancels */
            int recent = p->wsign && now - p->wrap_wc < slip_us;
            if (recent && sl == p->wsign) {
                p->fast = 1; p->fast_wc = now; p->wrap_wc = now;
            } else if (recent)
                p->wsign = 0;
            else {
                p->wsign = sl; p->wrap_wc = now;
            }
        }
        if (p->fast && now - p->fast_wc >= 300000000)
            p->fast = 0;
        p->phi = phi; p->have_phi = 1; p->inc = 0;
        if (++p->coh >= 2) {
            g    = p->fast ? 0 : vph_F(phi, p->P);
            seam = !p->fast && llabs(phi) > h - w;
            /* an event for the default log = the PHASE stepped 5 ms or more the long way (a splice), or following
             * starts away from 0; not the target's own run in the band, not a slip */
            step = !p->fast && (p->phi_g == INT64_MIN ||
                                (llabs(phi - p->phi_g) >= 5000 && p->P - llabs(phi - p->phi_g) >= p->P / 4));
            p->phi_g = p->fast ? INT64_MIN : phi;
            if (p->fast)
                why = "the source slips whole pictures too often to follow (a frame-rate conversion by repeat / skip)";
        }
    } else if (p->n < 8 && p->dmg) {
        ;                               /* pictures were there but damaged input left them out: nothing changes (the
                                         * phase does not move with a corrupt packet; a source bad for long is held) */
    } else {
        p->coh = 0;
        if (++p->inc >= 10) {           /* 5 s without a coherent window, picture-less windows included: a stale target
                                         * never stays (a hold, film cadence, a rate conversion) */
            g = 0;
            p->have_phi = 0;
            p->phi_g    = INT64_MIN;
            why = "no steady picture phase for 5 s (film cadence, a rate conversion or no pictures)";
        }
    }
    p->s = p->c = 0; p->n = 0; p->dmg = 0;
    atomic_store_explicit(&g_vph_seam, seam, memory_order_relaxed);
    if (g != p->g) {
        int64_t d = g - p->g;
        if (llabs(d) >= 5000 && (why || step) && now - p->ev_wc >= 60000000) {
            p->ev_wc = p->dg_wc = now;
            if (why)
                av_log(NULL, AV_LOG_INFO, "[PTV-VPHASE] the picture phase is not followed: %s — the sound returns to its "
                       "label time (%+.1f ms) over %.1f s\n", why, d / 1e3, vph_move_s(d));
            else
                av_log(NULL, AV_LOG_INFO, "[PTV-VPHASE] the pictures' place on the house grid moved %+.1f ms (now %+.1f "
                       "ms %s their labels): the sound follows over %.1f s\n", d / 1e3, g / 1e3,
                       g < 0 ? "before" : "after", vph_move_s(d));
        } else if (g_diag && (llabs(d) >= 5000 || now - p->dg_wc >= 10000000)) {
            p->dg_wc = now;
            av_log(NULL, AV_LOG_INFO, "[PTV-VPHASE] target %+.2f -> %+.2f ms (phase %+.2f ms of %.2f, R %.2f, %s)\n",
                   p->g / 1e3, g / 1e3, p->phi / 1e3, p->P / 1e3, R,
                   p->fast ? "not followed: frame rate" : p->coh >= 2 ? "followed" : "no steady phase");
        }
        p->g = g;
        atomic_store_explicit(&g_vph_tgt_us, g + g_vph_bias_us, memory_order_relaxed);
    }
}

/* 2.2.1 T-461: n queued SOURCE pictures as OUTPUT ticks of content. A source faster than the house (-r max:30 on 59.94:
 * two pictures a tick) was counted one tick a picture: the occupancy servo read twice the cushion and ran the house fast
 * until the queue held half of it (cow-1, 0.5 s of content for the 1 s target), the start-up prime stopped at half its
 * depth and the stats line showed twice the ms. Scaled by the learned source period (content_index()'s, 2 s windows); a
 * source within 25 % of the house rate counts a picture a tick, as before */
static int occ_ticks(const VideoCtx *v, int n)
{
    if (v->src_per_us > 0 && v->src_per_us * 5 / 4 < v->tick_dur_us)
        return (int)(((int64_t)n * v->src_per_us + v->tick_dur_us / 2) / v->tick_dur_us);
    return n;
}

/* 2.2.1 T-461: the most a setpoint (ticks) may ask of the frame queue. The base / raised tiers and the prime are clamped to
 * frameq_cap - 8 at start-up as if a picture were a tick; a 2:1 source fills the 160-picture queue at 80 ticks, so the 4 s
 * raised tier (119 ticks — Daystar_esp, PATRIOT-Family_Entertainment on cow after two starvations) would pin the queue full
 * and drop the oldest picture for as long as it stood (local, 5 min: 1202 pictures). The queue swings +-16-20 pictures
 * around its target at 59.94 (+-0.3 s), so capacity - 8 still dropped (219); a decimating source gets 3/4 of the queue
 * (the mosaic slot rule): 120 pictures = 2.0 s at 59.94 -> 29.97, where 2.2.0's miscount left it — 0 drops measured.
 * A source at the house rate keeps capacity - 8 */
static int sp_cap(const VideoCtx *v, int sp)
{
    int cap = occ_ticks(v, g_cp.frameq_cap) != g_cp.frameq_cap ? occ_ticks(v, g_cp.frameq_cap * 3 / 4)
                                                               : g_cp.frameq_cap - 8;
    return sp < cap ? sp : cap;
}

/* ---- -cc_extract: EIA-608 -> DVB-teletext emitter (see the CcTap header in ptvencoder.h) ----
 * This lives in this file for ONE reason: content_index() above is the single copy of the
 * house-clock stamping arithmetic, and the captions must ride exactly it. The decode thread
 * shipped us the caption plus the SOURCE pts of the frame that carried it; we map that pts
 * through content_index() — the same call, the same h0, the same EXACTTICK rational — so the
 * teletext page lands on the video frame it belongs to no matter how much house-vs-content
 * skew has accumulated. Stamping once is rung-coherent by construction (every rung shares
 * h0/out_tb/out_fps), and the resulting packet is cloned per rung.
 *
 * Emits one packet per event, including the zero-rect keepalive (the dvb_teletext encoder
 * turns that into stuffing units, or a page-erase once its 10s content timeout expires). */
/* "" for single-input, " in2" for multiview — every [PTV-CC] runtime line carries it so a
 * per-slot QUIET/reset is attributable on a mosaic. */
static const char *cc_tag(CcCtx *c, char *buf, size_t n)
{
    if (!c->multi) { buf[0] = 0; return buf; }
    snprintf(buf, n, " in%d", c->slot);
    return buf;
}

/* A cc_dec-shaped ASS dialog line with an EMPTY text field — what a source erase looks like
 * coming out of cc_dec, and the only thing the teletext encoder reads as "clear the page".
 * Used ONLY by the rebase reconciliation, which has to erase a page no source asked about.
 * Not const: AVSubtitleRect.ass is char *, and nothing on this path writes through it. */
static char cc_reconcile_erase_ass[] = "0,0,Default,,0,0,0,,";

static void cc_emit(CcCtx *c, CcEvent *ev)
{
    VideoCtx *v = c->vc;
    char tag[16];
    AVSubtitle sub = { 0 };
    AVSubtitleRect rect = { 0 };
    AVSubtitleRect *rects[1] = { &rect };
    AVPacket *pkt;
    int64_t idx, house_us;
    int n, r;
    /* What actually goes into the rect. Normally ev->ass; on a rebase it can be swapped for
     * the page currently on screen (see the rebase branch). BORROWED either way — the queue
     * owns ev->ass and c owns last_cap_ass, so this is never freed here. */
    char *use_ass;

    use_ass = ev->ass;
    if (c->g0_join) {                             /* 2.2 T-072: a deferred slot joined — its source's character set */
        int g0 = atomic_exchange_explicit(c->g0_join, -1, memory_order_relaxed);
        if (g0 >= 0)
            av_opt_set_int(c->enc->priv_data, "g0_subset", g0, 0);
    }
    if (ev->src_us == AV_NOPTS_VALUE) {
        /* SYNTHETIC keepalive (see cc_thread): this input stopped delivering frames, so there
         * is no source pts to map. Stamp it as a pure MONOTONE EXTRAPOLATION of our own last
         * stamp — one keepalive interval on from wherever we last were.
         *
         * It must NOT come from any other clock. Deriving it from the master rung's emitted
         * count (the OUTPUT position) or from the wall clock puts keepalives on a different
         * axis than captions, which content_index() maps from SOURCE content: the two differ
         * by whatever the pipeline is buffering, so every caption/keepalive alternation looks
         * like a timeline jump. Measured on air with the emitted-count version: subtitle DTS
         * thrashing backward 6.5s typically and up to 79s, 2721 resets on TruBLU and 6799 on
         * Newsmax2, every backward packet silently dropped by the muxer's monotonic guard —
         * so the counters reported captions while the wire carried no teletext PID at all.
         * Extrapolating our own stamp is monotone by construction, so nothing is dropped, and
         * since keepalives fire at ~1 Hz it tracks real time closely enough for the encoder's
         * 10s stale-content timer. */
        if (c->last_dts == AV_NOPTS_VALUE)
            return;                      /* nothing has ever been on screen: nothing to keep alive */
        house_us = c->last_dts + PTV_CC_KEEPALIVE_US;
        /* 2.0.0 T-098: ... but never past the video. During an input stall the output does not
         * advance one second per wall second (sync_gap_20 at 29.97: the video PID went dark 1.7 s
         * before the hold took over, and the output gained 18.0 s in a 20.1 s outage), so a
         * wall-paced chain ended 2 s ahead of the returning content: the first caption after the
         * return was bumped behind the last keepalive and went on air 1.15 s late. The output
         * position plus the lead the last real event had over it is the same axis the captions
         * are stamped on. Never backward: at least 1 ms past the last stamp. */
        if (c->ka_lead_ok) {
            int64_t pos = atomic_load_explicit(&g_house_out_us, memory_order_relaxed);
            /* 2.0.0 T-312: with captions on their own frame (T-100 video record) the lead is ~-1 frame, and a caption
             * released a moment later carries an EARLIER frame time: stamped behind this keepalive it was bumped one
             * frame late (sync_kill_return_20, the 4th caption after the restart, +41 ms). A keepalive is no picture —
             * keep it behind everything still on its way: the assembly window behind the output. */
            /* 2.0.1 T-366: ... and the window is the one cc_vq_release() accepts, a caption up to 1 s behind the output
             * position, not the 500 ms assembly wait. Measured (rich2997long sync_startstall_12, marker 12): after the 12 s
             * start-up backlog the pop-on caption's event reached the emitter when the output was already 0.90 s past
             * its frame (vm_out 12.012 s, pos 12.913 s); the keepalive sent 0.33 s earlier sat at pos - 0.5 s = 12.179 s
             * and the caption was bumped behind it: +168.3 ms on air, exactly the 1 of 147 off */
            int64_t lead = g_vmap && !c->multi ? FFMIN(c->ka_lead_us, -1000000) : c->ka_lead_us;
            if (pos > 0 && pos + lead < house_us)
                house_us = FFMAX(pos + lead, c->last_dts + 1000);
        } else if (c->multi && g_vmap && c->ka_real_wc) {
            /* 2.0.0 T-338: a mosaic publishes no output position, so the chain ran 1 s past the last stamp on the wall
             * clock — and a caption stamped on its own frame (up to the assembly wait earlier than the moment it is
             * known) landed behind a keepalive sent meanwhile and was bumped late (MV-01: 40 bumps, captions up to
             * +300 ms). Follow the last real event on the wall clock, the assembly window behind: never ahead of a
             * caption still on its way, and no drift on a long silence. */
            int64_t h = c->ka_real_us + (av_gettime_relative() - c->ka_real_wc) - PTV_CC_DEBOUNCE_US;
            if (h < house_us)
                house_us = FFMAX(h, c->last_dts + 1000);
        }
    } else if (ev->vmapped) {
        house_us = ev->vm_out_us;        /* 2.0.0 T-100: where the video put this caption's frame */
    } else {
        /* content_index() wants the source pts in the rung's own out_tb. h0_lock is held
         * because on multiview the compositor's REANCHOR2 mutates this slot's h0 at runtime
         * (every other reader of it takes the lock too). */
        /* 2.0.0 T-338: a mosaic slot has no video record (T-100 is single input), so a caption took the content time its
         * page became KNOWN — its frame + the assembly wait: +300 ms on air while its erase was on its own frame (every
         * caption 300 ms less on screen, the single-input T-312 defect). It goes on its own frame here too. */
        int64_t src = ev->src_us - (c->multi && g_vmap ? ev->vm_delay_us : 0);
        pthread_mutex_lock(v->h0_lock);
        idx = content_index(v, av_rescale_q(src, AV_TIME_BASE_Q, v->out_tb));
        pthread_mutex_unlock(v->h0_lock);
        if (idx == PTV_NO_CI) {          /* h0 not anchored yet (pre-first-video caption) */
            atomic_fetch_add_explicit(&g_cc_dropped, 1, memory_order_relaxed);
            return;
        }
        if (idx < 0)                     /* T-584: before the origin, on the house start as before */
            idx = 0;
        /* the exact-rational house time of that content index — the same axis the video pts
         * ride (the integer-tick divisor would re-import the ~10ppm EXACTTICK error) */
        house_us = v->out_fps.num > 0
                 ? av_rescale(idx, 1000000LL * v->out_fps.den, v->out_fps.num)
                 : idx * v->tick_dur_us;
        /* 2.0.0 T-095: on the video's display axis, not the bare content index (single input; the mosaic
         * compositor does not publish it and keeps the content-index stamp) */
        if (!v->passthrough)
            house_us += atomic_load_explicit(&g_vdisp_skew_us, memory_order_relaxed);
    }
    /* TEST ONLY (PTV_CCTEST_REBASE_AT_S — see the declaration). Emit a 5s window of stamps
     * shifted 30s FORWARD, then stop shifting. Because those packets really are muxed at the
     * high value, the muxer's high-water ratchets up with them, and the first unshifted event
     * afterwards is a genuine 30s backward step — an h0 move's exact shape, including the
     * [PTV-MUXGUARD] collision that the survival fix exists to prevent. Shifting only our own
     * internal high-water (the first version of this gate) does NOT reproduce it: no packet
     * ever carries the inflated value, so nothing collides and the gate passes vacuously. */
    if (g_cctest_rebase_at_us > 0 && !c->rebase_test_fired) {
        if (house_us >= g_cctest_rebase_at_us &&
            house_us <  g_cctest_rebase_at_us + 5000000) {
            house_us += 10 * PTV_CC_REBASE_US;
        } else if (house_us >= g_cctest_rebase_at_us + 5000000) {
            c->rebase_test_fired = 1;
            av_log(NULL, AV_LOG_WARNING,
                   "[PTV-CCTEST]%s test window over — the next stamp steps back 30s "
                   "(PTV_CCTEST_REBASE_AT_S)\n", cc_tag(c, tag, sizeof tag));
        }
    }
    if (c->last_dts != AV_NOPTS_VALUE) {
        if (house_us < c->last_dts - PTV_CC_REBASE_US) {
            /* A step THIS large is a genuine rebase of the timeline under us: adopt the new
             * baseline rather than ratcheting every future caption off a now-stale
             * high-water. Anything smaller (see PTV_CC_REBASE_US — the REANCHOR2 h0-shift
             * band) falls through to the monotone bump below instead, because the muxer's
             * high-water does NOT rebase with us and every backward packet would be dropped
             * by [PTV-MUXGUARD] while the counters here claimed a delivery. */
            atomic_fetch_add_explicit(&g_cc_reset, 1, memory_order_relaxed);
            av_log(NULL, AV_LOG_INFO,
                   "[PTV-CC]%s house stamp stepped back %"PRId64"ms — subtitle dts baseline reset\n",
                   cc_tag(c, tag, sizeof tag), (c->last_dts - house_us) / 1000);
            /* BEFORE last_dts is cleared: this is the stamp the MUXER still holds (see the
             * REBASE SURVIVAL note below). Reading it afterwards yields AV_NOPTS_VALUE and
             * silently disables the re-transmission. */
            c->rebase_hw = c->last_dts;
            c->last_dts = AV_NOPTS_VALUE;
            /* the QUIET watchdog measures on this same axis: leaving last_caption_us on the
             * OLD (higher) house time makes house_us - last_caption_us negative for as long
             * as the step was, silently disarming it. Re-baseline on the next event. */
            c->last_caption_us = AV_NOPTS_VALUE;
            c->last_cap_dts    = AV_NOPTS_VALUE;  /* the erase floor below is on that dead axis */
            /* 1.2.0-pre5 REBASE SURVIVAL. Everything we now emit is BELOW the muxer's
             * high-water, so [PTV-MUXGUARD] refuses it until content climbs back past the
             * pre-rebase stamp — that is what ccmux= has been counting on air (Azorse
             * 894/week, NTD 72, Daystar_esp 35). The high-water is exactly the last stamp we
             * emitted, so remember it and RECONCILE THE WIRE the moment we are above it
             * again (below). Without that the viewer's page stays frozen not just for the
             * length of the step but until the SOURCE happens to produce its next caption,
             * which on a sparse feed is minutes — or, when what was dropped was an erase,
             * for good.
             *
             * NOT ALSO CLEARING THE GUARD'S mg_last, and that is a measured decision rather
             * than an omission. That companion fix was built and live-fired here on
             * 2026-08-26 and it KILLS THE CHANNEL: mg_last is only ptvencoder's MIRROR of
             * the authority, which is lavf's own per-stream sti->cur_dts (mux.c). Clearing
             * the mirror does not move lavf's high-water — it merely removes the guard's
             * protection, so the backward packet reaches the muxer and EINVALs it. Measured
             * on a forced 29.3s rebase: with the reset in place, "non monotonically
             * increasing dts to muxer in stream 2" and "[PTV-MUX] rung 0 write failed ...
             * exiting for supervised respawn"; without it, ccmux=40 and the channel carries
             * on. A refused sparse packet is a stale caption; a dead mux is a dead channel.
             * Driving ccmux to zero across a rebase needs the STAMPS kept above lavf's
             * high-water — a clock-design change, not a silenced guard. */
        } else if (house_us <= c->last_dts) {
            house_us = c->last_dts + 1000;        /* strictly increasing (1ms == 90 @90kHz) */
            atomic_fetch_add_explicit(&g_cc_bump, 1, memory_order_relaxed);
            /* MINIMUM-DISPLAY FLOOR for an erase, inside the bump band only.
             *
             * The bump makes the stamp merely monotone, not spaced: a caption and the erase
             * that follows it can both land in the same collapsed instant and go out 1ms
             * apart, which is a caption with ZERO display time. That is the same zero-display
             * bug the tap's deferred-erase rule fixed, arriving through a different door —
             * the tap decides WHEN to hand us the erase on the SOURCE axis, and it is this
             * function that then collapses the two stamps together on the house axis.
             *
             * Only ERASE, and only while bumping. When house_us is genuinely monotone this
             * branch is not reached at all, so normal operation is untouched: the tap has
             * already held early erases for their 1.2s and their house stamps are naturally
             * that far apart. Bounded by construction — the floor is one PTV_CC_MIN_DISPLAY_US
             * past the caption, never a running ratchet. */
            if (ev->kind == PTV_CC_ERASE && c->last_cap_dts != AV_NOPTS_VALUE &&
                house_us < c->last_cap_dts + PTV_CC_MIN_DISPLAY_US)
                house_us = c->last_cap_dts + PTV_CC_MIN_DISPLAY_US;
        }
    }
    /* The SECOND EVENT of a !page_up reconciliation (see the block below, which arms it): the
     * encoder is holding a page the viewer is not owed, so clear it on the first event that
     * has nothing else to say. Placed BEFORE the crossing block deliberately — the crossing
     * rewrites ev->kind to CAPTION as it re-asserts the page, so running this afterwards
     * would see that rewritten kind and disarm the erase in the very call that armed it
     * (measured: 3 of 22 TruBLU trials armed the clear and none ever sent it). The two can
     * never fire in the same call anyway: arming happens only where rebase_hw is cleared. */
    if (c->rebase_erase_pending) {
        if (ev->kind == PTV_CC_KEEPALIVE) {
            use_ass    = cc_reconcile_erase_ass;
            ev->kind   = PTV_CC_ERASE;
            ev->end_ms = 0;
            av_log(NULL, AV_LOG_INFO,
                   "[PTV-CC]%s reconciliation complete — erasing the page the rebase stranded\n",
                   cc_tag(c, tag, sizeof tag));
        }
        c->rebase_erase_pending = 0;       /* either we sent it, or the source settled it */
    }
    /* REBASE SURVIVAL, second half: RECONCILE THE WIRE TO THE ENCODER.
     *
     * Inside the window every packet we emit is at or below the stamp the muxer still holds,
     * so [PTV-MUXGUARD] refuses it — while the ENCODER, which sits upstream of the drop,
     * processes it and advances its display state anyway. The two therefore diverge for the
     * whole window, and the divergence outlives it: whatever the encoder believes is on
     * screen is what it will incrementally update from, and what the RECEIVER is showing is
     * the pre-rebase page nobody has been able to replace.
     *
     * So at the first ACCEPTED stamp, if anything was dropped, we re-assert the encoder's
     * own state rather than waiting for the source:
     *   page_up  => the page (last_cap_ass). This is NOT contingent on the crossing event
     *               being a keepalive any more — riding the keepalive is why the pre-fix
     *               re-transmission fired in only 10 of 16 forced-rebase trials (measured;
     *               all 16 reconcile now).
     *   !page_up => an ERASE. This is the case that could freeze a viewer's page for good:
     *               a source EDM accepted-but-dropped inside the window leaves the receiver
     *               on the old caption AND disarms the encoder's 10 s stale backstop, which
     *               only fires while it believes content is up.
     *
     * A CAPTION at the crossing needs nothing — it carries fresh text and reconciles by
     * itself, and so does an ERASE while the encoder still believes a page is up. An ERASE
     * against an ALREADY-BLANK encoder does not: it encodes to nothing (dvbteletextenc:
     * `if (ctx->content_active) return write_erase_page(); return 0`) and the retry below
     * turns it into a keepalive, so it needs the same help a keepalive does.
     *
     * THE ERASE IS TWO EVENTS, and that is forced by the same encoder rule: it will not
     * write an erase page for a page it thinks is already down. So we re-assert the page
     * first — invisible to the viewer, who is looking at exactly that page — and the erase
     * rides the next keepalive (<= 1 s), with the encoder's now-re-armed 10 s stale timer
     * underneath it as the backstop. Any real CAPTION or ERASE arriving in between settles
     * the screen itself and disarms it. */
    if (c->rebase_hw != AV_NOPTS_VALUE) {
        if (house_us > c->rebase_hw) {
            /* the two kinds that would otherwise leave the receiver on the stranded page */
            int mute = ev->kind == PTV_CC_KEEPALIVE ||
                       (ev->kind == PTV_CC_ERASE && !c->page_up);
            if (c->rebase_dropped && c->last_cap_ass && mute) {
                use_ass    = c->last_cap_ass;
                ev->kind   = PTV_CC_CAPTION;
                ev->end_ms = PTV_CC_MAX_DISPLAY_MS;
                c->rebase_erase_pending = !c->page_up;
                av_log(NULL, AV_LOG_INFO,
                       "[PTV-CC]%s past the pre-rebase mux high-water — reconciling the wire: "
                       "re-transmitting the page%s\n", cc_tag(c, tag, sizeof tag),
                       c->rebase_erase_pending ? " to clear it (erase follows)" : "");
            }
            c->rebase_hw      = AV_NOPTS_VALUE;
            c->rebase_dropped = 0;
        } else
            c->rebase_dropped = 1;   /* at or below the muxer's high-water: this one is lost */
    }

    pkt = av_packet_alloc();
    if (!pkt) {                                   /* counted: a silent CC path with every
                                                   * counter flat is the one thing the
                                                   * observability design rules out */
        atomic_fetch_add_explicit(&g_cc_dropped, 1, memory_order_relaxed);
        return;
    }
    if (av_new_packet(pkt, PTV_CC_ENC_BUF) < 0) {
        atomic_fetch_add_explicit(&g_cc_dropped, 1, memory_order_relaxed);
        av_packet_free(&pkt);
        return;
    }
    sub.pts              = house_us;              /* the encoder's erase timer reads this */
    sub.end_display_time = ev->end_ms;
    if (use_ass) {
        rect.type    = SUBTITLE_ASS;
        rect.ass     = use_ass;
        sub.rects    = rects;
        sub.num_rects = 1;
    }
    n = avcodec_encode_subtitle(c->enc, pkt->data, pkt->size, &sub);
    if (n <= 0 && sub.num_rects) {
        /* The encoder had nothing to say about this caption (n == 0: no printable text and
         * no page up to erase) or could not encode it at all (n < 0). Send the keepalive in
         * its place: the tap phases its 1 Hz floor on events SENT, so swallowing this one
         * would let the CC PID go silent for as long as such captions keep arriving — the
         * very failure this retry exists to prevent. One event in => one packet out. */
        if (n < 0) {
            int64_t nw = av_gettime_relative();
            atomic_fetch_add_explicit(&g_cc_err, 1, memory_order_relaxed);
            if (nw - c->err_log_us > 10000000) {
                c->err_log_us = nw;
                av_log(NULL, AV_LOG_WARNING, "[PTV-CC]%s teletext encode failed: %s\n",
                       cc_tag(c, tag, sizeof tag), av_err2str(n));
            }
        }
        sub.num_rects = 0;
        sub.rects     = NULL;
        ev->kind      = PTV_CC_KEEPALIVE;
        ev->end_ms    = 0;                        /* stuffing has no on-screen life */
        sub.end_display_time = 0;
        n = avcodec_encode_subtitle(c->enc, pkt->data, pkt->size, &sub);
    }
    if (n <= 0) {
        /* the encoder declined even the keepalive (n == 0 => buffer too small, see
         * PTV_CC_ENC_BUF) or failed it outright */
        if (n < 0)
            atomic_fetch_add_explicit(&g_cc_err, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_cc_dropped, 1, memory_order_relaxed);
        av_packet_free(&pkt);
        return;
    }
    av_shrink_packet(pkt, n);
    pkt->pts      = house_us;                     /* AV_TIME_BASE_Q; rescaled per rung below */
    pkt->dts      = house_us;
    pkt->duration = (int64_t)ev->end_ms * 1000;
    pkt->pos      = -1;
    c->last_dts     = house_us;
    if (ev->kind != PTV_CC_KEEPALIVE) {           /* T-338: a mosaic's keepalives follow the last real event */
        c->ka_real_us = house_us;
        c->ka_real_wc = av_gettime_relative();
    }
    if (ev->src_us != AV_NOPTS_VALUE) {           /* 2.0.0 T-098: the lead a synthetic keepalive rides */
        int64_t pos = atomic_load_explicit(&g_house_out_us, memory_order_relaxed);
        if (pos > 0) {
            c->ka_lead_us = house_us - pos;
            c->ka_lead_ok = 1;
        }
    }
    /* AFTER the encode: ev->kind may have been rewritten to KEEPALIVE by the retry above, and
     * only a page that really went out is a floor for the next erase. */
    if (ev->kind == PTV_CC_CAPTION) {
        c->last_cap_dts = house_us;
        /* 1.2.0-pre5 REBASE SURVIVAL: remember the page that is now on screen, so a rebase
         * can put it back. Kept only for CAPTIONs that the encoder actually accepted — the
         * retry above rewrites a rejected one to KEEPALIVE, and re-transmitting text the
         * encoder already declined would just fail again. */
        if (use_ass && (!c->last_cap_ass || strcmp(c->last_cap_ass, use_ass))) {
            av_freep(&c->last_cap_ass);
            c->last_cap_ass = av_strdup(use_ass);
        }
        c->page_up = 1;
    } else if (ev->kind == PTV_CC_ERASE)
        c->page_up = 0;                           /* the page is blank: nothing to restore */
    c->last_emit_wc = av_gettime_relative();
    for (r = 0; r < c->n_out; r++) {              /* fan out to every rung's muxer */
        AVPacket *o = av_packet_clone(pkt);
        if (!o) {
            atomic_fetch_add_explicit(&g_cc_dropped, 1, memory_order_relaxed);
            continue;
        }
        av_packet_rescale_ts(o, AV_TIME_BASE_Q, c->ost[r]->time_base);
        o->stream_index = c->ost[r]->index;
        /* NO delivery gate: the gate holds DENSE audio for the video front; a sparse
         * subtitle's wire-arrival lead is a feature (same rule as copied DVB-subs). */
        if (av_thread_message_queue_send(c->mux_q[r], &o, 0) < 0) {
            /* COUNTED. This is the last loss path on the way to a muxer (the queue is closed
             * because that rung's mux thread has gone), and it was the one place a caption
             * could vanish with every counter flat — the exact failure mode the observability
             * design rules out. Per rung, like ccmux=. */
            atomic_fetch_add_explicit(&g_cc_dropped, 1, memory_order_relaxed);
            av_packet_free(&o);
        }
    }
    av_packet_free(&pkt);
    /* counted APART: caps= must mean "pages of text went out". Folding erases in would make
     * a source that only ever clears its captions look like a working extraction, and would
     * keep last_caption_us fresh so the QUIET watchdog below could never fire. */
    if (ev->kind == PTV_CC_CAPTION) {
        atomic_fetch_add_explicit(&g_cc_caps, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_cc_caps_in[c->slot], 1, memory_order_relaxed);
    } else if (ev->kind == PTV_CC_ERASE) {
        atomic_fetch_add_explicit(&g_cc_erase, 1, memory_order_relaxed);
        /* cclate= is WIRE TRUTH, like every counter around it: a deferred clear only counts
         * once the encoder has actually produced a clear page for it. Counting it where it
         * was queued would credit events the queue dropped and events the encoder answered
         * with a keepalive instead (an already-blank page => n == 0 => kind rewritten above). */
        if (ev->deferred)
            atomic_fetch_add_explicit(&g_cc_elate, 1, memory_order_relaxed);
    } else
        atomic_fetch_add_explicit(&g_cc_keep, 1, memory_order_relaxed);

    /* --- state log: the two transitions an operator actually needs --- */
    if (ev->kind == PTV_CC_CAPTION) {
        /* clear the quiet latch UNCONDITIONALLY: a run that starts inside an ad break goes
         * QUIET before its first caption, and leaving the latch set there would make every
         * LATER outage — the interesting one — unreportable. */
        if (c->quiet) {
            c->quiet = 0;
            if (c->seen_caption)
                av_log(NULL, AV_LOG_INFO, "[PTV-CC]%s captions RESUMED at output time %.3fs\n",
                       cc_tag(c, tag, sizeof tag), house_us / 1000000.0);
        }
        if (!c->seen_caption) {
            c->seen_caption = 1;
            av_log(NULL, AV_LOG_INFO,
                   "[PTV-CC]%s first caption emitted at output time %.3fs\n",
                   cc_tag(c, tag, sizeof tag), house_us / 1000000.0);
        }
        c->last_caption_us = house_us;
    } else if (c->last_caption_us == AV_NOPTS_VALUE) {
        /* Baseline on the FIRST event of any kind, not on the first caption: a run that
         * never produces one is precisely the "extraction is broken" case this watchdog
         * exists for, and anchoring on captions alone would make it unreportable. */
        c->last_caption_us = house_us;
    } else if (!c->quiet && house_us - c->last_caption_us > PTV_CC_QUIET_US) {
        /* CC bytes are still arriving (a53= keeps climbing) but nothing decodes to text —
         * either the source genuinely stopped captioning, or the extraction is broken.
         * One line either way; the counters say which. */
        c->quiet = 1;
        /* THIS SLOT's a53/caps, not the fleet totals: on a mosaic "in3 QUIET ... caps=264"
         * read as if in3 had produced 264 captions when its own count was 0 — the line was
         * reporting the very thing it exists to contradict. ccerr stays a total (errors are
         * not attributed per slot). */
        av_log(NULL, AV_LOG_WARNING,
               "[PTV-CC]%s QUIET — no caption for %"PRId64"s (a53=%"PRId64" frames seen, "
               "caps=%"PRId64" on this input; ccerr=%"PRId64" total)\n",
               cc_tag(c, tag, sizeof tag), (house_us - c->last_caption_us) / 1000000,
               atomic_load_explicit(&g_cc_a53_in[c->slot],  memory_order_relaxed),
               atomic_load_explicit(&g_cc_caps_in[c->slot], memory_order_relaxed),
               atomic_load_explicit(&g_cc_err,              memory_order_relaxed));
    }
}

/* 2.0.0 T-100: emit the waiting captions whose frame the video has shown, stamped with that frame's output time, in
 * order. A caption or keepalive whose frame was never shown (skipped, erased, lost in an outage) or went on air more
 * than 1 s ago is dropped: shown now it would sit off its picture. An erase is always sent (at the latest now: it must
 * clear the page). force = the queue is full: what the video has not reached yet takes the old stamp. Returns how many
 * left the queue. */
static int cc_vq_release(CcCtx *c, int force)
{
    char tag[16];
    int k = 0;
    int64_t now = av_gettime_relative(), pos = atomic_load_explicit(&g_house_out_us, memory_order_relaxed);
    while (k < c->nvq) {
        CcEvent *ev = &c->vq[k];
        int64_t o = AV_NOPTS_VALUE, gap = 0;
        int r = c->vring ? vring_shown(c->vring, ev->src_us - ev->vm_delay_us, &o, &gap, NULL)   /* T-396: the slot's cell */
                         : ptv_vmap_lookup(ev->src_us - ev->vm_delay_us, &o, &gap);   /* T-318/T-312: on the caption's own frame */
        if (r == 0 && !force)
            break;
        if (ev->kind != PTV_CC_ERASE && (r < 0 || (r == 1 && (gap > 1000000 || o < pos - 1000000)))) {
            c->vq_late++;
        } else {
            if (r == 1) {
                ev->vmapped   = 1;
                ev->vm_out_us = FFMAX(o, pos - 1000000);
                c->vq_ok++;
            } else
                c->vq_fb++;
            cc_emit(c, ev);
        }
        av_freep(&ev->ass);
        k++;
    }
    if (k) {
        memmove(c->vq, c->vq + k, (c->nvq - k) * sizeof(*c->vq));
        memmove(c->vq_wc, c->vq_wc + k, (c->nvq - k) * sizeof(*c->vq_wc));
        c->nvq -= k;
    }
    if ((c->vq_late || c->vq_fb) && now - c->vq_log_wc >= 60000000) {
        av_log(NULL, AV_LOG_WARNING, "[PTV-VMAP]%s captions: %"PRId64" stamped where the video showed their frame, %"PRId64
               " dropped (frame never shown, or its moment had passed), %"PRId64" stamped the old way (queue full) — "
               "PTV_NO_VMAP=1 disables\n", cc_tag(c, tag, sizeof tag), c->vq_ok, c->vq_late, c->vq_fb);
        c->vq_ok = c->vq_late = c->vq_fb = 0;
        c->vq_log_wc = now;
    }
    return k;
}

void *cc_thread(void *arg)
{
    CcCtx *c = arg;
    char tag[16], per[80] = "";   /* the "(this input)" half — multiview only, where the
                                   * fleet totals cannot say which slot went dark */
    int r;

    /* NON-BLOCKING poll rather than a blocking recv: every real event is produced from a
     * decoded frame of this input, so an input that stops delivering frames (a dead slot on
     * a mosaic — the channel survives, the cell goes black) would otherwise stop producing
     * events entirely. No events means no encoder call, which means the encoder's stale-
     * content erase never runs and the QUIET watchdog never fires: the slot's last caption
     * freezes on air, silently. Synthesising the keepalive here on the WALL clock restores
     * both, and keeps the sparse PID advancing for lavf's interleaver. */
    for (;;) {
        CcEvent ev;
        int ret = av_thread_message_queue_recv(c->q, &ev, AV_THREAD_MESSAGE_NONBLOCK);
        if (ret >= 0 && g_vmap && (!c->multi || c->vring)) {   /* 2.0.0 T-100: wait for the video to show this frame
                                                                * (2.0.2 T-396: on a mosaic, the slot's own cell) */
            if (c->nvq == PTV_CC_VQ)
                cc_vq_release(c, 1);
            c->vq[c->nvq] = ev;
            c->vq_wc[c->nvq++] = av_gettime_relative();
            continue;
        }
        if (ret == AVERROR(EAGAIN)) {
            int64_t now_wc = av_gettime_relative();
            if (c->nvq && cc_vq_release(c, 0))
                continue;
            /* no synthetic keepalive while captions wait for their frames: the input is delivering */
            if (!c->nvq && c->last_emit_wc && now_wc - c->last_emit_wc >= PTV_CC_KEEPALIVE_US) {
                CcEvent ka = { NULL, AV_NOPTS_VALUE, 0, PTV_CC_KEEPALIVE };
                cc_emit(c, &ka);
            } else
                av_usleep(20000);                 /* 20ms: 1 Hz floor without a busy loop */
            continue;
        }
        if (ret < 0) {
            cc_vq_release(c, 1);
            break;                                /* decode thread EOF'd the queue */
        }
        cc_emit(c, &ev);
        av_freep(&ev.ass);
    }
    for (r = 0; r < c->n_out; r++) {              /* our own producer EOF marker per muxer */
        AVPacket *eof = NULL;
        av_thread_message_queue_send(c->mux_q[r], &eof, 0);
    }
    av_freep(&c->last_cap_ass);                   /* the page kept for rebase re-transmission */
    if (c->multi)
        snprintf(per, sizeof per, "a53=%lld caps=%lld on this input | all inputs: ",
                 (long long)atomic_load_explicit(&g_cc_a53_in[c->slot],  memory_order_relaxed),
                 (long long)atomic_load_explicit(&g_cc_caps_in[c->slot], memory_order_relaxed));
    av_log(NULL, AV_LOG_INFO,
           "[PTV-CC]%s done — %sa53=%"PRId64" caps=%"PRId64" erase=%"PRId64" keep=%"PRId64
           " err=%"PRId64" drop=%"PRId64" bump=%"PRId64" reset=%"PRId64" eheld=%"PRId64
           " elate=%"PRId64" mrect=%"PRId64" ccmux=%"PRId64"\n",
           cc_tag(c, tag, sizeof tag), per,
           atomic_load_explicit(&g_cc_a53,     memory_order_relaxed),
           atomic_load_explicit(&g_cc_caps,    memory_order_relaxed),
           atomic_load_explicit(&g_cc_erase,   memory_order_relaxed),
           atomic_load_explicit(&g_cc_keep,    memory_order_relaxed),
           atomic_load_explicit(&g_cc_err,     memory_order_relaxed),
           atomic_load_explicit(&g_cc_dropped, memory_order_relaxed),
           atomic_load_explicit(&g_cc_bump,    memory_order_relaxed),
           atomic_load_explicit(&g_cc_reset,   memory_order_relaxed),
           atomic_load_explicit(&g_cc_eskip,   memory_order_relaxed),
           atomic_load_explicit(&g_cc_elate,   memory_order_relaxed),
           atomic_load_explicit(&g_cc_mrect,   memory_order_relaxed),
           atomic_load_explicit(&g_cc_mux,     memory_order_relaxed));
    return NULL;
}

/* 0.9.18 R2 (map §2.4): the house-rate correction LADDER, extracted verbatim from
 * output_thread's master block. Returns the correction (ppm; positive = slow the house)
 * the master publishes and every rung applies. Priority order, unchanged:
 *   P-servo → reprime override → +2% sustained cap → hard ±6% clamp →
 *   gentle zone ±0.6% → bank top-up floor → clock-follow subtraction.
 * Inputs are the parameters plus the published bank atomics; the servo EMA, reprime
 * state machine and clock-follow latch live in *hr, the published estimator rates in
 * *est (0.9.18 R3/R4). Master thread only — non-reentrant. */
static int64_t house_rate_corr_ppm(HouseRateState *hr, const RateEstimator *est,
                                   int occ, int sp, int base_sp, int64_t tick_dur_us, int damaged, int quiet)
{
    /* PROPORTIONAL occupancy servo (v0.9.6). The earlier INTEGRAL servo (corr += K·err)
     * oscillated: the buffer is itself an integrator (ρ → consume-rate → ∫ → occupancy),
     * so an integrating CONTROLLER on top makes a type-2 loop that limit-cycles (the
     * ±7-13k ppm ρ wobble), and a series EMA only added phase lag = worse. A PROPORTIONAL
     * controller of an integrator plant is unconditionally stable — no windup, no limit
     * cycle. ρ = Kp·(setpoint − occ): buffer filling → ρ<0 → house faster → drains it.
     * Steady state parks at err = −mismatch/Kp (sub-frame for any real crystal) and
     * ρ ≈ −(source rate offset) — i.e. ρ now READS the true per-source rate, smooth and
     * non-hunting. Wide ±6% clamp keeps drain authority (the old ±150ppm proportional try
     * SATURATED → couldn't drain → crept to 42f → dlvforced; ±6% never saturates on a real
     * source). A light EMA gives fractional occ so ρ doesn't step on integer-frame
     * quantization; with P-control its lag is harmless. */
    int repriming = 0;
    if (!hr->occ_ema_seeded) { hr->occ_ema_milli = (int64_t)occ * 1000; hr->occ_ema_seeded = 1; }
    hr->occ_ema_milli += ((int64_t)occ * 1000 - hr->occ_ema_milli) / 16;   /* EMA N=16 → smooth fractional occ */
    int64_t err_milli = (int64_t)sp * 1000 - hr->occ_ema_milli;          /* setpoint − occ (milli-frames) */
    int64_t corr = (err_milli * 500) / 1000;                           /* ρ = Kp·err, Kp=500 ppm/frame (PROPORTIONAL, no accumulation) */
    /* 2.4.2 T-713 (cow-1 Greater_Love_TV: time stamps 0.7-2.2 % slower than its PCR, 1.3 % on average): under the base
     * floor up to 2 %, reached with half of the base buffer left, at any frame rate (a steady 1.75 % and more still gets
     * to the RE-PRIME below, which counts whole pictures; 1.5 % did before). 500 ppm a
     * picture reached its 1.5 % only with frame_q empty: such a source sat at the edge and repeated a picture at every
     * small swing. From where the gentle zone above the floor ends, so a raised cushion has no jump there */
    int64_t under = (int64_t)base_sp * 1000 - hr->occ_ema_milli;
    if (under > 0)
        corr = under * 40 / base_sp + (sp > base_sp ? FFMIN((int64_t)(sp - base_sp) * 500, 6000) : 0);
    int64_t hi = 60000;                                            /* +6% normal positive clamp */
    /* 2.0.1 T-381 (measured, 50 % loss): no RE-PRIME while the source is damaged — an empty queue there is lost
     * content (the decoder waits for an IDR), not a buffer to refill: the house ran 0.77x for 10 s and the output
     * caught up with a 3.32 s video PTS hole when the pictures came back. A damaged phase ends an engagement. */
    /* 2.2.1 T-472: nor while no video arrives (quiet): the queue empties because the source stopped, not because
     * the buffer runs low — slowing the house then only plays the last cushion out at 0.77x and leaves the content
     * that ahead of the house when it returns (sync_holes: hs -1.2 s for good, mapped by the rejoin). The state
     * machine is left as it is: arrivals resuming inside an engagement continue it. PTV_REPRIME_QUIET=1 reverts */
    if (quiet) {
        ;
    } else if (g_reprime && !damaged && occ <= (base_sp + 1) / 2) {       /* RE-PRIME: drained below half the BASE floor (true starvation —
                                                                    * NOT the adaptive raised target). Slow the house HARD to refill fast.
                                                                    * 0.9.10.1 state machine: an engagement lasts AT MOST 10s, then a 300s
                                                                    * cooldown applies unconditionally — occupancy oscillating around the
                                                                    * trigger must NOT re-arm (the 0.9.10 flaw: AWE 23.976-film segments
                                                                    * kept occ at the threshold → reprime pinned the house at 0.77x for
                                                                    * the whole segment → downstream underrun). */
        int64_t nw2 = av_gettime_relative();
        if (hr->reprime_start == 0 &&
            (hr->reprime_last_end == 0 || nw2 - hr->reprime_last_end > 300LL * 1000000))
            hr->reprime_start = nw2;                               /* begin a new engagement (cooldown clear) */
        if (hr->reprime_start && nw2 - hr->reprime_start <= 10LL * 1000000) {
            corr = 300000; hi = 300000;                            /* = house 0.70x, bounded to 10s */
            repriming = 1;
        } else if (hr->reprime_start) {
            hr->reprime_last_end = nw2; hr->reprime_start = 0;     /* cap hit → end + cooldown */
        }
    } else if (hr->reprime_start) {
        hr->reprime_last_end = av_gettime_relative(); hr->reprime_start = 0;   /* occ recovered → end + cooldown */
    }
    if (!repriming && corr > 20000) corr = 20000;                  /* 2 % slow at most, as CLOCK-FOLLOW (0.9.10.1 .. 2.4.2-pre1: 1.5 %; its
                                                                    * reason, 23.976 film in a 29.97 container read as a deficit, is
                                                                    * gone: film holds frame_q at the setpoint with rho ~0) */
    if (corr >  hi)     corr =  hi;
    if (corr < -60000)  corr = -60000;
    /* v0.9.10 gentle zone: above the BASE safety floor the servo only nudges (±0.6%) —
     * an adaptive GROW fills lazily from the source's natural catch-up bursts and a
     * SHRINK drains at ppm scale, so tier transitions never jerk downstream delivery.
     * Full authority below the floor (real starvation) and under re-prime. */
    if (g_adapt_cushion && !repriming && hr->occ_ema_milli >= (int64_t)base_sp * 1000) {
        if (corr >  6000) corr =  6000;
        if (corr < -6000) corr = -6000;
    }
    /* v0.9.14 AUTO-BANK top-up: deficit retention alone converges to BREAK-EVEN only
     * (each cycle starves by gap−coverage and retains exactly that; the 1.5x margin
     * never builds — measured: dup trickle persists at the boundary). Fill the margin
     * actively: above the safety floor, bias the gentle zone to slow-fill (+0.6%,
     * imperceptible) until video_q holds the bank target; normal servo resumes there. */
    {
        int64_t bt = atomic_load_explicit(&g_bank_us, memory_order_relaxed);
        int64_t maxd = g_max_delay_us >= 0 ? g_max_delay_us : g_cushion_max_ms * 1000;
        /* margin = TOTAL buffered content: compressed video_q + decoded frame_q
         * (counting video_q alone would overshoot by frame_q's depth, ~5s) */
        int64_t have = ((int64_t)atomic_load_explicit(&g_vq_elems, memory_order_relaxed) + occ)
                       * tick_dur_us;
        /* 2.0.1 T-361: the margin a stall finds = what was buffered at the last video arrival (sampled by the master,
         * hr->bk_have). The old reading mixed video_q's depth at the last arrival (the demux writes g_vq_elems only
         * then) with frame_q's depth NOW: through each pause of a steady 10 s burst source (rich2997b sync_bursty_10)
         * it read the bank full for the first 6-7 s of the cycle, the servo ran the house 0.6 % fast there, frame_q
         * ran dry before every burst — 1-3 repeated frames a cycle for good (81 in 900 s, hs +2.7 s), each moving
         * the content -> output map under a copied SCTE-35 cue's 2.6 s lead (cues 1-3 frames early) and a roll-up
         * caption. A fully live reading (tried) topped up all cycle long until the held content reached the T-316
         * door: 12.0 s, two door cuts in 900 s (a 1.03 s video PTS hole, a cue +1.4 s). So the fill stops 1 s under
         * the door's max delay, where the door resumes */
        if (hr->bk_arr_wc)
            have = (int64_t)hr->bk_have * tick_dur_us;
        if (maxd > 1000000 && bt > maxd - 1000000)
            bt = maxd - 1000000;
        if (bt > 0 && !atomic_load_explicit(&g_bank_lone, memory_order_relaxed) &&   /* pre20: a lone stall's bank
                                                                                     * holds what came, adds nothing */
            !repriming && hr->occ_ema_milli >= (int64_t)base_sp * 1000 &&
            have < bt && corr < 6000)
            corr = 6000;
    }
    /* v0.9.15 CLOCK-FOLLOW: a locked coarse-FLL offset beyond the arm threshold is a
     * real source-clock fault — follow it beyond the gentle zone, else the servo pegs
     * at +-0.6%, buffers pin and aresample churns forever. Hysteresis latch (arm
     * >5000, release <2000); capped +-2%. The tick pacing (and thus output PCR) runs
     * at the source's true rate — receivers slave to PCR, so the chain simply runs at
     * source pace, as with any PCR-locked feed. v0.9.15.5: arm 3000->5000 — NewsNation's
     * clock WANDERS -700..-3400ppm and chattered arm/release across 3000 (~15/day);
     * sub-5000 offsets are handled fine unfollowed (WUCR + decimation, proven live),
     * so follow engages only for the genuinely-broken-clock class it was built for. */
    if (g_clockfollow) {   /* T-090: track how long the servo has been pinned, before the follow term moves it */
        int sat = corr >= 6000 ? 1 : corr <= -6000 ? -1 : 0;
        if (sat != hr->cf_sat_dir) {
            hr->cf_sat_dir   = sat;
            hr->cf_sat_since = av_gettime_relative();
        }
    }
    /* 2.2.1 T-471 (owner 2026-11-15, faster lock): a regulated input's clock is measured on its PCR in front (the
     * regulator's earliest-arrival fit, de-jittered) — followed at once, no 2 min pinned first: T-090's false follows
     * were the coarse estimator reading delivery jitter, which the regulator's measure does not see. Unregulated inputs
     * keep the coarse estimator and T-090's rule.
     * 2.2.6 T-562 (glo-8 Unique_TV 2026-12-06): a regulated input follows ONLY the regulator's PCR measure, never the
     * video estimate. A realtime source delivered in bursts (stalls up to 4.8 s, longer than the measure's 2 s bins) has
     * its PCR measure refused (fit RMS), and the video-arrival estimate read the bursts as +16 000..+19 500 ppm: followed
     * after 2 min pinned -> output ~1.6 % fast -> the hold and frame queue drained -> a false [PTV-SELFHEAL] and repeated
     * pictures. 0.9.15.3 had barred the estimator on bursty channels (bank armed); on a regulated input the bank no
     * longer arms (2.2.0), so that guard had lapsed. No PCR measure on a regulated input = no follow (the servo's
     * +-0.6 % and WUCR carry it, as for any sub-5000 ppm offset). Unregulated inputs and mosaics are unchanged */
    int64_t reg_ppm = 0, reg_se = 0;
    int     regd = est->reg_k >= 0 && ptv_regulated(est->reg_k);
    int     reg  = regd && ptv_regulate_rate(est->reg_k, &reg_ppm, &reg_se);
    int     vest = !regd && atomic_load_explicit(&est->cf_locked, memory_order_relaxed);
    if (g_clockfollow && hr->cf_following && !reg && !vest) {
        hr->cf_following = 0;              /* the measure it followed is gone (PCR untrusted / estimator unlatched) */
        av_log(NULL, AV_LOG_WARNING, "[PTV-CLOCK] source clock measure lost — released\n");
    }
    if (g_clockfollow && (reg || vest)) {
        int64_t cf_ppm = reg ? reg_ppm : ((atomic_load_explicit(&est->cf_rate_q20, memory_order_relaxed)
                           - (1 << 20)) * 1000000) >> 20;
        /* v0.9.15.3: a BURSTY-classified channel (auto-bank armed) violates the coarse
         * estimator's smooth-delivery assumption — its clump windows alias into a bogus
         * offset (Unique TV latched cf=+28450ppm -> followed +2% fast -> drained the very
         * bank that absorbs the clumps). Never follow while the bank is armed. */
        if (ptv_src_bursty()) {   /* 2.3.0-pre6 T-589: bank armed, or bursty with the bank off (as before: no follow) */
            if (hr->cf_following) {
                hr->cf_following = 0;
                av_log(NULL, AV_LOG_WARNING,
                       "[PTV-CLOCK] BURSTY channel (%s) — follow released, estimator untrusted\n",
                       atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0 ? "bank armed" : "stalls");
            }
        } else
        /* 2.0.1 T-090 (measured on the fleet 2026-10-08): delivery jitter of ±80–100 ms makes the coarse estimator
         * random-walk (Pure_flix: a real +165 ppm source read +5531, Salem +415 read −5332) — 8–20 false follows a
         * day per such channel, each swinging latency ±0.3–1.4 s and the PCR ±0.5 % off realtime for minutes. A real
         * offset beyond the gentle zone pins the occupancy servo at its limit (source fast: frame_q grows, the servo
         * runs the house fast); the noise never does. Arm only after the servo has been pinned in the offset's
         * direction for 2 min. */
        if (!hr->cf_following && llabs(cf_ppm) > 5000 &&
            ((reg && llabs(cf_ppm) - 2 * reg_se > 5000) || (!reg && hr->cf_sat_dir == (cf_ppm > 0 ? -1 : 1) &&
                     av_gettime_relative() - hr->cf_sat_since >= 120000000))) {
            hr->cf_following = 1;
            av_log(NULL, AV_LOG_WARNING,
                   "[PTV-CLOCK] source clock runs %+lldppm off realtime (%s) — FOLLOWING it "
                   "(output+PCR pace at the source's true rate; PTV_NO_CLOCKFOLLOW reverts)\n",
                   (long long)cf_ppm, reg ? "measured on its PCR" : "estimated from its video");
        } else if (hr->cf_following && llabs(cf_ppm) < 2000) {
            hr->cf_following = 0;
            av_log(NULL, AV_LOG_WARNING,
                   "[PTV-CLOCK] source clock back within normal range (%+lldppm) — released\n",
                   (long long)cf_ppm);
        }
        if (hr->cf_following)
            corr -= av_clip64(cf_ppm, -20000, 20000);
    }
    return corr;
}

/* 2.0.0-pre6: a black frame shaped like ref (size, format, hw frames context), with ref's props. Rebuilt only
 * when the shape changes. A hw frame is filled black in its sw_format and uploaded, as hwupload does. */
static int black_like(AVFrame **pb, const AVFrame *ref)
{
    AVFrame *b = *pb, *sw = NULL;
    ptrdiff_t ls[4];
    int ret, i;

    if (b && b->width == ref->width && b->height == ref->height && b->format == ref->format)
        return av_frame_copy_props(b, ref);
    av_frame_free(pb);
    if (!(b = av_frame_alloc()))
        return AVERROR(ENOMEM);
    if (ref->hw_frames_ctx) {
        const AVHWFramesContext *fc = (const AVHWFramesContext *)ref->hw_frames_ctx->data;
        ret = (sw = av_frame_alloc()) ? 0 : AVERROR(ENOMEM);
        if (ret >= 0) {
            sw->format = fc->sw_format; sw->width = ref->width; sw->height = ref->height;
            ret = av_frame_get_buffer(sw, 0);
        }
        if (ret >= 0) {
            for (i = 0; i < 4; i++) ls[i] = sw->linesize[i];
            ret = av_image_fill_black(sw->data, ls, sw->format, ref->color_range, sw->width, sw->height);
        }
        if (ret >= 0) ret = av_hwframe_get_buffer(ref->hw_frames_ctx, b, 0);
        if (ret >= 0) ret = av_hwframe_transfer_data(b, sw, 0);
        av_frame_free(&sw);
    } else {
        b->format = ref->format; b->width = ref->width; b->height = ref->height;
        ret = av_frame_get_buffer(b, 0);
        if (ret >= 0) {
            for (i = 0; i < 4; i++) ls[i] = b->linesize[i];
            ret = av_image_fill_black(b->data, ls, b->format, ref->color_range, b->width, b->height);
        }
    }
    if (ret >= 0) ret = av_frame_copy_props(b, ref);
    if (ret < 0) { av_frame_free(&b); return ret; }
    *pb = b;
    return 0;
}

/* 2.2.2 T-498 (ptvencoder.h, RungFollow): the picture identity both sides of the record use — the decode thread's serial
 * and the source time in us. */
static int64_t rf_frame_seq(const AVFrame *f)
{
    const AVDictionaryEntry *e = av_dict_get(f->metadata, "ptv_seq", NULL, 0);
    return e ? strtoll(e->value, NULL, 10) : -1;
}

/* the master's side: one record per emitted tick, never blocking on a follower */
static void rf_publish(RungFollow *rf, const RungRec *r, int eof)
{
    pthread_mutex_lock(&rf->lock);
    if (r)
        rf->rec[rf->head++ % PTV_RF_N] = *r;
    if (eof)
        rf->eof = 1;
    pthread_cond_broadcast(&rf->cond);
    pthread_mutex_unlock(&rf->lock);
}

/* a queued picture against the record's: < 0 older (the master is past it), 0 the one, > 0 newer (not shown yet).
 * By serial; two pictures of one serial (a field-rate deinterlacer makes two from one) by source time, as do pictures
 * without a serial. 1 ms of tolerance: the rungs' sinks may count time in different units */
static int rf_cmp(int64_t seq, int64_t us, const RungRec *r)
{
    if (seq >= 0 && r->seq >= 0 && seq != r->seq)
        return seq < r->seq ? -1 : 1;
    if (us == AV_NOPTS_VALUE || r->src_us == AV_NOPTS_VALUE)
        return seq >= 0 && r->seq >= 0 ? 0 : r->fresh ? 0 : 1;   /* no time on one side: the serial alone decides;
                                                                  * neither: the next picture goes with a fresh tick */
    if (llabs(us - r->src_us) <= 1000)
        return 0;
    return us < r->src_us ? -1 : 1;
}

/* A follower rung's output loop: emit what the master's record says, tick by tick. Runs behind the master by its own
 * encode time only; behind by more than its frame queue holds (a starved encoder) it skips the ticks whose pictures
 * are gone, as the per-rung clock did by content time. */
static void rung_follow_loop(VideoCtx *v)
{
    RungFollow *rf = v->rf;
    AVFrame *held = av_frame_alloc(), *nextf = NULL, *blk = NULL, *hpic = NULL, *f;
    int64_t tail = -1, cur_seq = -1, cur_us = AV_NOPTS_VALUE, next_seq = -1, next_us = AV_NOPTS_VALUE;
    int64_t miss = 0, miss_run = 0, skip_n = 0, log_wc = 0, diag_wc = av_gettime_relative(), diag_miss = 0;
    int have = 0, ret = 0, boot = 0;                /* boot: held is a standby picture, no source picture yet (T-506) */
    int lag_max = FFMIN(g_cp.frameq_cap, PTV_RF_N - 16);

    if (!held)
        goto end;
    for (;;) {
        RungRec r;
        int got = 0, eof = 0;
        AVFrame *emit;

        pthread_mutex_lock(&rf->lock);
        if (tail < 0)                               /* start with the master's next tick */
            tail = rf->head;
        while (tail >= rf->head && !rf->eof)
            pthread_cond_wait(&rf->cond, &rf->lock);
        if (tail >= rf->head)
            eof = 1;
        else {
            /* further behind than the frame queue holds: those pictures were dropped at the queue — skip the ticks */
            if (rf->head - tail > lag_max) {
                skip_n += rf->head - tail - lag_max / 2;
                tail    = rf->head - lag_max / 2;
            }
            r = rf->rec[tail++ % PTV_RF_N];
        }
        pthread_mutex_unlock(&rf->lock);
        if (eof)
            break;
        if (skip_n && av_gettime_relative() - log_wc >= 10000000) {
            av_log(NULL, AV_LOG_WARNING, "[PTV-RUNG] rung %d fell behind rung 0 by more than its frame queue — %"PRId64
                   " tick(s) skipped (its encoder is too slow; PTV_NO_RUNG_FOLLOW=1 reverts to a clock per rung)\n",
                   v->rung, skip_n);
            skip_n = 0;
            log_wc = av_gettime_relative();
        }

        /* 2.3 T-558: the master holds a picture out of its queue (parked until due): take ours out of the queue too,
         * dropping the older ones the master already passed, so a full queue cannot drop it before its tick */
        if (r.park >= 0 && (!have || r.park > cur_seq) && (!nextf || (next_seq >= 0 && next_seq < r.park))) {
            for (;;) {
                if (nextf) {
                    if (next_seq < 0 || next_seq >= r.park)
                        break;                      /* the parked one (or newer, or no serial): keep it */
                    av_frame_free(&nextf);
                }
                if (av_thread_message_queue_recv(v->frame_q, &f, AV_THREAD_MESSAGE_NONBLOCK) < 0)
                    break;
                nextf    = f;
                next_seq = rf_frame_seq(f);
                next_us  = f->pts != AV_NOPTS_VALUE ? av_rescale_q(f->pts, v->out_tb, AV_TIME_BASE_Q) : AV_NOPTS_VALUE;
            }
        }

        /* 2.4.1 T-506: a start without the source — the master's first picture was the bars; this rung's come out of the
         * same render, a moment later */
        if (!have && r.kind == 1 && v->hold_pic) {
            int64_t w0 = av_gettime_relative();
            AVFrame *np;
            while (!(np = atomic_exchange_explicit(v->hold_pic, NULL, memory_order_acq_rel)) &&
                   !nextf && av_gettime_relative() - w0 < 1000000)
                av_usleep(1000);
            if (np) {
                av_frame_unref(held); av_frame_move_ref(held, np); av_frame_free(&np);
                held->opaque = NULL;
                have = boot = 1;
            } else if (nextf && black_like(&blk, nextf) >= 0) {   /* no bars, the source's picture is here: black, as rung 0 */
                av_frame_side_data_free(&blk->side_data, &blk->nb_side_data);
                av_dict_free(&blk->metadata);        /* (no picture of the source: not its serial either) */
                av_frame_unref(held); av_frame_move_ref(held, blk); av_frame_free(&blk);
                have = boot = 1;
            }
        }

        /* the picture of this tick: already held, or taken from the queue. Older pictures are ones the master passed
         * over (surplus of a faster source, or shown on ticks this rung skipped); a newer one waits for its tick */
        if (!have || boot || rf_cmp(cur_seq, cur_us, &r)) {
            int64_t w0 = 0;
            for (;;) {
                int c;
                if (!nextf) {
                    int done = atomic_load_explicit(&g_rf_fo_done, memory_order_acquire);   /* before the queue read */
                    ret = av_thread_message_queue_recv(v->frame_q, &f, AV_THREAD_MESSAGE_NONBLOCK);
                    if (ret < 0) {
                        /* queue empty. The fan-out that gave the master this picture is still under way: this rung's
                         * copy is about to arrive — wait for it (bounded: the decode thread never blocks on a
                         * follower's queue). Done: the copy was dropped, or never made — repeat */
                        int64_t nw = av_gettime_relative();
                        if (ret == AVERROR_EOF || done - r.fo >= 0)
                            break;
                        if (!w0)
                            w0 = nw;
                        else if (nw - w0 > 100000)
                            break;
                        av_usleep(500);
                        continue;
                    }
                    nextf    = f;
                    next_seq = rf_frame_seq(f);
                    next_us  = f->pts != AV_NOPTS_VALUE ? av_rescale_q(f->pts, v->out_tb, AV_TIME_BASE_Q) : AV_NOPTS_VALUE;
                }
                c = rf_cmp(next_seq, next_us, &r);
                if (c > 0)
                    break;
                if (c < 0) {
                    av_frame_free(&nextf);
                    continue;
                }
                av_frame_unref(held); av_frame_move_ref(held, nextf); av_frame_free(&nextf);
                cur_seq = next_seq; cur_us = next_us;
                have = 1; got = 1; boot = 0;
                break;
            }
            if (!got && have && !boot) {
                miss++;
                /* a rung that holds a newer picture yet matches none of the master's for 2 s of fresh ticks cannot
                 * identify pictures (its filters changed the labels): start over from the queue's newest */
                if (nextf && r.fresh && ++miss_run * v->tick_dur_us > 2000000) {
                    int n = 1;
                    av_frame_free(&nextf);
                    while (av_thread_message_queue_recv(v->frame_q, &f, AV_THREAD_MESSAGE_NONBLOCK) >= 0) {
                        av_frame_free(&f);
                        n++;
                    }
                    if (av_gettime_relative() - log_wc >= 10000000) {
                        av_log(NULL, AV_LOG_WARNING, "[PTV-RUNG] rung %d found none of rung 0's pictures in its queue "
                               "for 2 s — %d queued picture(s) dropped, following again from the next one\n", v->rung, n);
                        log_wc = av_gettime_relative();
                    }
                    miss_run = 0;
                }
            } else if (got)
                miss_run = 0;
        }
        if (!have)
            continue;                               /* no picture yet (as at start-up: no dups before the first one) */

        /* the form the master chose: the picture, this rung's rendered hold picture, or black */
        emit = held;
        if (r.kind == 1) {
            AVFrame *np = v->hold_pic ? atomic_exchange_explicit(v->hold_pic, NULL, memory_order_acq_rel) : NULL;
            if (np) { av_frame_free(&hpic); hpic = np; }
            if (hpic) {
                hpic->opaque = NULL;
                emit = hpic;
            }
        } else if (r.kind == 2) {
            if (black_like(&blk, held) >= 0)
                emit = blk;
        } else if (r.fresh && (blk || hpic || (v->hold_pic && atomic_load_explicit(v->hold_pic, memory_order_relaxed)))) {
            AVFrame *np = v->hold_pic ? atomic_exchange_explicit(v->hold_pic, NULL, memory_order_acq_rel) : NULL;
            av_frame_free(&np);
            av_frame_free(&blk);
            av_frame_free(&hpic);
        }
        emit->pts = r.vpts; emit->pkt_dts = AV_NOPTS_VALUE; emit->duration = 0;
        ret = encode_push(v->mux_q, v->venc, v->ost, emit, v->gate);
        v->last_emit_us = av_gettime_relative();
        v->emitted++;
        if (!got) { if (r.pd) v->pd++; else v->dup++; }
        if (g_diag && v->last_emit_us - diag_wc >= 60000000) {   /* DIAG: pictures of rung 0 this rung did not have */
            if (miss != diag_miss)
                av_log(NULL, AV_LOG_INFO, "[PTV-RUNG] rung %d: %"PRId64" tick(s) in 60 s without rung 0's picture "
                       "(its own last one repeated)\n", v->rung, miss - diag_miss);
            diag_miss = miss;
            diag_wc   = v->last_emit_us;
        }
        if (ret < 0)
            break;
    }
end:
    encode_push(v->mux_q, v->venc, v->ost, NULL, v->gate);
    av_frame_free(&held);
    av_frame_free(&nextf);
    av_frame_free(&blk);
    av_frame_free(&hpic);
}

void *output_thread(void *arg)
{
    VideoCtx *v = arg;
    AVFrame *held = av_frame_alloc();
    AVFrame *blk  = NULL;                   /* 2.0.0-pre6: black twin of held (-hold black / -freeze_max) */
    AVFrame *hpic = NULL;                   /* 2.0.0-pre9: the newest hold picture rendered through the graph */
    int64_t hpic_wc = 0;                    /* ... and when it arrived */
    int64_t fb_live_since = 0;              /* 2.0.0-pre7: -fallback_rebind continuous-LIVE start (master) */
    int64_t src_prev_fresh_us = AV_NOPTS_VALUE;   /* 2.0.0-pre8.1: previous fresh frame's source time (jump test) */
    int64_t rjt_wall = 0;                   /* 2.0.0-pre8.2: [PTV-RJTRACE] rejoin being traced (PTV_DIAG) */
    int     rjt_n = 0;
    int blk_logged = 0;
    AVFrame *f;
    int have = 0, ret = 0;
    int64_t tick = 0, wall0 = 0, last_vpts = -1, gl_phase = 0;   /* gl_phase: v0.9.0 genlock-scaled cumulative wall span */
    int64_t afs_wall = 0, afs_pt = 0;                             /* 2.4 T-643: this tick's wall target and span */
    int64_t last_content_vpts = PTV_NO_CI;  /* v0.9.15.3: content index of the last REAL frame emitted. Decimation must
                                      * compare against PLAYED CONTENT, not last_vpts: each dup bumps last_vpts one
                                      * tick past content (monotonic guard), so after a delivery stall last_vpts sits
                                      * N ticks ahead and the refill clump all reads as "surplus" -> decimation eats
                                      * the very latency AUTO-BANK retains -> dup/decim oscillation (Unique TV,
                                      * dup=615K = decim=613K over 10h45m, 6s pause/fast-forward cycle). */
    int64_t held_src_pts = AV_NOPTS_VALUE;   /* ORIGINAL source pts of held frame (held->pts gets
                                                overwritten to vpts on emit; dups must not re-read it) */
    int64_t diag_t0 = av_gettime_relative(), diag_last = diag_t0;
    int64_t stat_last = diag_t0, stat_prev = 0;
    int64_t src_fresh_wall = 0, src_note = 0;   /* 2.0.0-pre3 source-state watch (master only) */
    int64_t rf_seq = -1;                    /* 2.2.2 T-498: the held picture's serial (master) */
    int     rf_seq_have = 0;
    int     src_lost_logged = 0;

    if (!held)
        goto done;

    if (!v->live) {
        /* offline: media clock — encode every decoded frame 1:1, no pacing/dup */
        for (;;) {
            ret = av_thread_message_queue_recv(v->frame_q, &f, 0);
            if (ret < 0) break;
            f->pts = tick++; f->pkt_dts = AV_NOPTS_VALUE; f->duration = 0;
            ret = encode_push(v->mux_q, v->venc, v->ost, f, NULL);   /* offline: no delivery gate */
            v->emitted++; v->last_emit_us = av_gettime_relative();
            if (g_t_us > 0 && v->is_master && v->emitted * v->tick_dur_us >= g_t_us)
                atomic_store_explicit(&g_t_stop, 1, memory_order_relaxed);   /* rider (b): -t */
            av_frame_free(&f);
            if (ret < 0) break;
        }
        encode_push(v->mux_q, v->venc, v->ost, NULL, NULL);
        goto done;
    }

    if (v->passthrough) {
        /* multiview: the compositor IS the house clock — it paced this frame and
         * already stamped pts (in venc tb). Encode 1:1, no re-pace / dup / skew
         * (the compositor owns all of that, and the stats/diag line). */
        for (;;) {
            ret = av_thread_message_queue_recv(v->frame_q, &f, 0);
            if (ret < 0) break;
            f->pkt_dts = AV_NOPTS_VALUE; f->duration = 0;
            ret = encode_push(v->mux_q, v->venc, v->ost, f, v->gate);   /* gate slot audio/copy to this composite video */
            v->emitted++; v->last_emit_us = av_gettime_relative();
            av_frame_free(&f);
            if (ret < 0) break;
        }
        encode_push(v->mux_q, v->venc, v->ost, NULL, v->gate);
        goto done;
    }

    if (v->rf && !v->is_master) {                   /* 2.2.2 T-498: this rung emits from the master's record */
        rung_follow_loop(v);
        goto done;
    }

    /* live: free-running master clock at the house rate. Pop ONE frame per tick;
     * the frame_q is a jitter buffer that absorbs decoder delivery bursts, so at
     * matched rates this is a smooth 1:1 (CFR). A genuine source gap -> dup; a
     * genuine overflow (source faster / output stalled) -> drop-oldest at decode.
     *
     * Pre-roll: decode delivery is bursty (OS scheduling, network read batching)
     * even when the source cadence is perfectly steady, while the master clock
     * consumes at a matched average rate. With no cushion the buffer sits near
     * empty, so any momentary decode gap starves a tick -> a repeated frame (dup)
     * -> visible micro-stutter. Priming frame_q to ~PTV_PREROLL_MS worth before
     * starting the clock gives the gaps something to draw down instead. The video
     * PTS stays content-anchored to h0, so the cushion only shifts WHEN frames
     * emit, never their timestamps -> A/V sync is unchanged. */
    {
        int preroll_ms = g_cp.preroll_ms;   /* v0.9.1: single-input frame_q cushion tracks the resolved prime (genlock default ~1s); was a separate getenv→350 read */
        int n_prime = (preroll_ms > 0 && v->tick_dur_us > 0)
                          ? (int)((int64_t)preroll_ms * 1000 / v->tick_dur_us) : 0;
        int primed;
        int64_t eq_vq_s = 0, eq_fq_s = 0, eq_fq_h = 0, eq_mq_s = 0;  /* PTV-EMPTY per-queue empty-since (+ frame_q heartbeat) state */
        int64_t corr_wd_last = 0;   /* pre14: stale-track corrector watchdog rate limit (1s) */
        int64_t ep_agg_cnt = 0, ep_agg_min = 0, ep_agg_max = 0, ep_agg_t0 = 0;  /* 0.9.10.1: frame_q sub-2s episode aggregator (60s summary) */
        if (n_prime > g_cp.frameq_cap - 8) n_prime = g_cp.frameq_cap - 8;
        if (n_prime < 0) n_prime = 0;
        primed = (n_prime == 0);
        /* v0.9.10 adaptive cushion (master only): two discrete frame_q targets, lazy transitions. */
        int base_sp   = n_prime > 2 ? n_prime : 4;                    /* safety floor = the resolved preroll */
        int raised_sp = (v->tick_dur_us > 0) ? (int)(g_cp.cushion_raised_us / v->tick_dur_us) : base_sp;
        int64_t ep_last_us = 0, ep_prev_us = 0;                       /* starvation-episode wall times (grow gate) */
        int64_t pd_s[17] = { 0 }, pd_e[17] = { 0 };                   /* T-589: episodes awaiting their hole check
                                                                       * ([16] = one evicted for judging now; episodes
                                                                       * are >= 200 ms: 16 cover the 3 s grace) */
        int64_t rr_starve_since = 0, rr_last_rel = 0;                 /* 1.0.1-pre8 (b): ratchet-release detector state */
        int64_t sh_starve_since = 0, sh_last = 0;                     /* 1.0.1-pre8 (c): self-heal detector state */
        int64_t cs_last = 0; int cs_keep = 0;                         /* 2.4.0 T-682: last SHRINK (wall); it proved wrong: no more */
        int64_t cr_starve_since = 0, cr_ok_since = 0, cr_last_rel = 0;/* 1.0.1-pre10 (e): cushion-release detector state */
        int64_t heal_refire_us = av_rescale(300000000, g_jit_milli, 1000); /* 1.0.1-pre10 (g): jittered SELFHEAL re-fire (4-6min per PID) */
        if (raised_sp > g_cp.frameq_cap - 8) raised_sp = g_cp.frameq_cap - 8;
        if (raised_sp < base_sp) raised_sp = base_sp;                 /* explicit deep preroll >= cushion -> adaptive no-op */
        if (v->is_master) {                                           /* 0.9.18 M3: register the adaptive tier with the
                                                                       * escalation runtime — cushion_escalate() owns
                                                                       * cur_sp from here (mutated only by the master's
                                                                       * own GROW/SHRINK calls, so the unlocked reads
                                                                       * below are same-thread-ordered) */
            g_curt.base_sp = base_sp; g_curt.raised_sp = raised_sp;
            g_curt.cur_sp  = base_sp;
        }
        /* 1.0.1-pre9 residual sensor: video-side EMA state (master rung; τ ≈ 30s of ticks) */
        int64_t rs_mv_ema = 0, rs_mv_res = 0, rs_mv_div = v->tick_dur_us > 0 ? 30000000 / v->tick_dur_us : 750;
        int     rs_mv_seed = 0;
        int64_t rs_mv_src = AV_NOPTS_VALUE, rs_mv_adv = 0, rs_mv_rel = 0;   /* 2.2 T-428: the mosaic's T-362 rule */
        if (rs_mv_div < 8) rs_mv_div = 8;
        /* v0.9.11 pulldown state: 1-frame lookahead + film-mode detector (see g_pulldown comment) */
        AVFrame *nextf = NULL;
        int next_have = 0, film_arm = 0;
        int slow_arm = 0;                           /* 2.1 T-011: a source slower than the house (>= 1.5 ticks a picture) */
        int64_t pp_prev = AV_NOPTS_VALUE, pp_t0 = AV_NOPTS_VALUE, pp_min = 0;   /* 2.1 T-413: the period over every */
        int     pp_n = 0;                           /* picture popped (the learner above sees only the pictures shown) */
        int64_t pp_step[PTV_PP_STEPS];              /* 2.2.2 T-512: the window's steps, for their median */
        int64_t rate_ref_us = 0, rate_new_wc = 0;   /* T-011: the source cadence on record, and since when it differs */
        int64_t slow_per = 0, slow_min = 0, slow_min_prev = 0, slow_win_wc = 0;   /* T-011: the source period = the
                                                     * shortest picture step in the last 2-4 s (loss only lengthens a step) */
        int64_t slow_cr = -1, slow_dmg_wc = 0;      /* T-011: corrupt-data count, and when it last moved */
        int vgap_park = 0;                          /* 2.0.0-pre9.4 (T-083): nextf is a frame parked behind a content gap */
        VPhase vp = { .t0 = -1, .r_prev = INT64_MIN, .phi_g = INT64_MIN };   /* 2.2.2 T-499 */
        int64_t vg_fd_last = -1;                    /* 2.2.2 T-501: this rung's queue-drop count at the previous pop */
        int64_t cut_n = 0, cut_wc = 0, cut_w0 = 0, cut_d0 = 0;   /* 2.3.0-pre4 T-578: catch-up cuts of this run of them,
                                                                 * the last and first one's wall time, D before the first */
        int     vgap_src = 0;                       /* T-501: the parked gap is source timing (not damage) */
        int64_t vgap_src_n = 0, vgap_src_wc = 0;    /* T-501: its repeats since the last DIAG line */
        int64_t vg_lag = 0;                         /* 2.3 v2: D of the picture on air, ticks (2.2.2 T-508: where the
                                                     * pictures are on air past their content index) */
        int64_t vgap_filled = 0, vgap_log_wc = 0;   /* ticks filled since the last [PTV-VFILL] line */
        int64_t svo_cr = 0, svo_dmg_wc = 0;        /* T-083: corrupt count seen by the servo + when it last moved */
        unsigned rff_bits = 0;
        int64_t cad_ema_us   = v->tick_dur_us;      /* M7: fresh-frame source-spacing EMA (tau ~8f); seeded real-time */
        int64_t cad_prev_src = AV_NOPTS_VALUE;      /* previous fresh frame's SOURCE pts (held_src_pts domain) */
        int     cad_dropouts = 0, cad_in_drop = 0;  /* flag-dropout EVENTS ridden this engagement + in-a-dropout flag */
        int64_t nv_wait0 = av_gettime_relative();   /* 1.0.1-pre23 startup sanity: thread-start wall (time-to-first-frame) */
        int64_t nv_chk_last = 0;                    /* rate-limits the post-deadline flow check (~1/s) */
        /* 2.3 v2: the frame synchronizer (one program map). Every picture's slot = content index + D(label) ticks: on
         * its slot it is shown, a picture whose slot has passed is dropped (late), one whose slot is ahead waits and the
         * held picture repeats. The clock never changes D by itself except a slip (a picture late by <= PTV_SLIP_T
         * ticks: starvation, the source a hair slower) and the resync guard (the map left every picture unshowable). */
        int64_t pm_late_wc = 0;                     /* first late drop of the current run (no picture shown since) */
        int64_t pm_late_hc = 0;                     /* T-600: content index of its first late picture */
        int     relock_held = 0;                    /* T-582: re-locked, the old picture still on air until the new one */
        int     sb_wait = 0;                        /* 2.4.1 T-506: nextf is the first source picture of a standby start, */
        int64_t sb_per = 0;                         /* ... its declared period, taken once */
        int64_t sb_wc = 0;                          /* ... since when; its slot is not decided yet */
        int64_t back_run = 0;                       /* T-582: pictures in a row more than PTV_SURPLUS_US behind the cursor */
        if (v->is_master)
            ptv_pmap_rate(v->out_fps);

    for (;;) {
        int fresh = 0, cadence_hold = 0;
        if (v->is_master)
            PTV_HB_OUT(PTV_HB_OUT_LOOP);   /* 1.0.1-pre21 heartbeat: stats-thread loop top */
        if (g_standby_start && !sb_per && (sb_per = atomic_load_explicit(&g_join_src_per, memory_order_acquire)) &&
            !v->src_per_us && sb_per < v->tick_dur_us)
            v->src_per_us = sb_per;                 /* T-506: a faster source, as the live start's probed period (T-413) */
        if (sb_wait && av_gettime_relative() - sb_wc >= PTV_SB_GATHER_US) {
            /* 2.4.1 T-506: the join. The clock runs since the bars began; the first source picture is due once the base
             * cushion stands behind it (what the probe and the decoder's burst have queued already counts), and that
             * makes the program's zero point: h0 = its label - its place. D stays 0, so sound, captions and copies are
             * placed by the same h0. 8 ticks at least: the sound needs its own way through the filters */
            int     occ  = occ_ticks(v, 1 + av_thread_message_queue_nb_elems(v->frame_q) +
                                        (v->dbg_video_q ? av_thread_message_queue_nb_elems(v->dbg_video_q) : 0));
            int64_t J    = last_vpts + 1 + FFMAX(8, sp_cap(v, base_sp) - occ);
            int64_t su   = av_rescale_q(nextf->pts, v->out_tb, AV_TIME_BASE_Q);
            int64_t ju   = v->out_fps.num > 0 ? av_rescale(J, 1000000LL * v->out_fps.den, v->out_fps.num) : J * v->tick_dur_us;
            atomic_store_explicit(&g_join_src_us, su, memory_order_release);
            pthread_mutex_lock(v->h0_lock);
            *v->h0 = su - ju;
            pthread_mutex_unlock(v->h0_lock);
            atomic_store_explicit(&g_t_dec_us, sb_wc, memory_order_relaxed);
            sb_wait = 0;
            av_log(NULL, AV_LOG_INFO, "[PTV-ANCHOR] h0 anchored at %"PRId64"ms (standby: the first source picture %.3f s "
                   "is due at house %.3f s, %d pictures queued)\n", (su - ju) / 1000, su / 1e6, ju / 1e6, occ);
        }
        if (sb_wait)
            cadence_hold = 1;
        else if (next_have && vgap_park &&
            content_index(v, nextf->pts) +
            ptv_pmap_ticks(av_rescale_q(nextf->pts, v->out_tb, AV_TIME_BASE_Q)) > last_vpts + 1) {
            cadence_hold = 1;                       /* 2.0.0-pre9.4 (T-083): still inside the content gap — repeat */
            if (vgap_src) vgap_src_n++; else vgap_filled++;   /* T-501: source timing is not "frames lost" */
        } else if (next_have) {
            /* v0.9.16.2 (defensive): drain a PARKED pulldown lookahead first. If cadence ever
             * disarms with a frame still in nextf, that frame would sit orphaned until the next
             * arm promoted it STALE (out-of-order emission + a one-tick house-skew spike the
             * audio path samples via AVLOCK). In the normal flow disarm lands on promote ticks
             * (nextf just consumed), so this is a rare-path guard, NOT a lip-sync fix: a 46-flap
             * flash+beep A/B (synthetic soft-telecine flapping, the AWE profile) measured
             * byte-identical A/V alignment with and without it — flap transitions are A/V-neutral.
             * The promoted frame is the NEXT content frame, so no decim check needed (mirrors the
             * film path's own promotion). */
            av_frame_unref(held); av_frame_move_ref(held, nextf); av_frame_free(&nextf);
            next_have = 0; have = 1; fresh = 1; held_src_pts = held->pts; vgap_park = 0;
            pm_late_wc = 0;                     /* T-600: a picture shown ends a late run */
        } else {
            /* v0.9.15.2 CADENCE DECIMATION (single-input mirror of the 0.9.13 mosaic multi-pop):
             * a frame whose content index does NOT advance past the last emitted tick is SURPLUS —
             * a stream delivering more real frames than its declared rate (NewsNation: ~25.3-25.5
             * real fps stamped truly, declared 25/1; cadence WANDERS so no fixed house rate fits).
             * Take the next frame instead and display only the newest due one: the output samples
             * the source's own timeline at the house rate, so lip-sync stays exact and frame_q
             * stays level (before: +0.45f/s surplus pinned it at 160 -> bursty drop-oldest +
             * async churn). Never fires for <=house-rate content (indices always advance) — film
             * pulldown, exact-rate and slow sources are untouched. Bounded 3 pops/tick (+8%). */
            int pops = 0, got_eof = 0;
            for (;;) {
                ret = av_thread_message_queue_recv(v->frame_q, &f, AV_THREAD_MESSAGE_NONBLOCK);
                if (ret >= 0 && ptv_standby() && *v->h0 == AV_NOPTS_VALUE) {   /* 2.4.1 T-506: the first source picture */
                    if (f->pts == AV_NOPTS_VALUE || f->opaque == &ptv_hold_tag) {
                        av_frame_free(&f);
                        continue;
                    }
                    nextf = f; next_have = 1; vgap_park = 1; vgap_src = 1;
                    sb_wait = 1; sb_wc = av_gettime_relative();
                    cadence_hold = 1;
                    break;
                }
                if (ret >= 0 && f->pts != AV_NOPTS_VALUE && f->opaque != &ptv_hold_tag) {
                    /* 2.1 T-413: the source period for content_index()'s decision line, learned over each 2 s of
                     * CONTENT (every rung pops the same pictures: the same period at the same picture, the rungs
                     * stamp alike), from 8 steps; steps under 1 ms (a doubled stamp) or over 200 ms (a gap) do not count.
                     * 2.2.2 T-512: the MEDIAN step of the window, not the shortest. One short step is a label step, not
                     * the picture rate: an HLS-origin source re-stamps sound and pictures together at every segment
                     * join (WildTV: -8 / -8 / +15.3 ms every 6 s), the shortest step of a window holding a -8 ms join
                     * read 25.4 ms for a 33.37 ms source, and for those 2 s content_index() put the decision line
                     * 4 ms nearer the tick (pictures 12.7 .. 16.7 ms before a tick moved one tick: a repeat and a skip
                     * with no label gap) and T-499 measured the picture phase on a 25.4 ms circle — the sound then
                     * stood a whole wrong period (25.4 ms) from the picture, which the post-event sync check stepped
                     * out and back ("STEPPED -25 / +25 ms", each on air for minutes). The median ignores lost
                     * pictures (longer steps) as the minimum did, as long as most steps are whole.
                     * PTV_SRCPER_MIN=1 = the shortest step, as before */
                    int64_t ps = av_rescale_q(f->pts, v->out_tb, AV_TIME_BASE_Q);
                    if (pp_prev != AV_NOPTS_VALUE && ps - pp_prev >= 1000 && ps - pp_prev < 200000) {
                        if (!pp_min || ps - pp_prev < pp_min)
                            pp_min = ps - pp_prev;
                        if (pp_n < PTV_PP_STEPS)
                            pp_step[pp_n] = ps - pp_prev;
                        pp_n++;
                    }
                    pp_prev = ps;
                    if (pp_t0 == AV_NOPTS_VALUE || ps < pp_t0)
                        pp_t0 = ps;
                    else if (ps - pp_t0 >= 2000000) {
                        if (pp_n >= 8) {
                            int     pn  = FFMIN(pp_n, PTV_PP_STEPS), pi, pj;
                            int64_t med, was = v->src_per_us;
                            for (pi = 1; pi < pn; pi++) {        /* at most 256 steps every 2 s: an insertion sort */
                                int64_t x = pp_step[pi];
                                for (pj = pi; pj > 0 && pp_step[pj - 1] > x; pj--)
                                    pp_step[pj] = pp_step[pj - 1];
                                pp_step[pj] = x;
                            }
                            med = pp_step[pn / 2];
                            v->src_per_us = g_srcper_min ? pp_min : med;
                            if (v->is_master && g_diag && (llabs(v->src_per_us - was) * 100 > v->tick_dur_us ||
                                                           llabs(med - pp_min) * 100 > v->tick_dur_us))
                                av_log(NULL, AV_LOG_INFO, "[PTV-SRCPER] source picture period %.2f -> %.2f ms (%d steps "
                                       "in 2 s: median %.2f, shortest %.2f ms; tick %.2f ms)\n", was / 1e3,
                                       v->src_per_us / 1e3, pp_n, med / 1e3, pp_min / 1e3, v->tick_dur_us / 1e3);
                        }
                        pp_min = 0;
                        pp_n   = 0;
                        pp_t0  = ps;
                    }
                }
                if (ret >= 0 && have && f->pts != AV_NOPTS_VALUE && f->opaque != &ptv_hold_tag) {
                    int64_t hc = content_index(v, f->pts);
                    int64_t su = av_rescale_q(f->pts, v->out_tb, AV_TIME_BASE_Q);
                    int64_t dt = ptv_pmap_ticks(su), slot = hc + dt;
                    int64_t nwp = av_gettime_relative();
                    int64_t fd_prev = vg_fd_last;
                    if (cut_n && (nwp - cut_wc > 5000000 || nwp - cut_w0 > 60000000)) {   /* a run ends: quiet 5 s, or 60 s */
                        if (cut_n > 1)
                            av_log(NULL, AV_LOG_WARNING, "[PTV-TL] D %+.3f -> %+.3f s in %"PRId64" catch-up cuts over %.0f s "
                                   "(the frame queue dropped its oldest pictures; %s)\n", ptv_pmap_t2us(cut_d0) / 1e6,
                                   ptv_pmap_t2us(dt) / 1e6, cut_n, (cut_wc - cut_w0) / 1e6,
                                   nwp - cut_wc > 5000000 ? "none for 5 s now" : "still dropping, next count in 60 s");
                        cut_n = 0;
                    }
                    vg_fd_last = v->framedrop_src ? *v->framedrop_src : v->framedrop;
                    if (hc != PTV_NO_CI && hc <= last_content_vpts &&
                        (last_content_vpts - hc) * v->tick_dur_us <= PTV_SURPLUS_US) {
                        back_run = 0;
                        v->decim++;                             /* content already shown: surplus of a faster source */
                        av_frame_free(&f);
                        continue;
                    }
                    if (hc == PTV_NO_CI || hc > last_content_vpts)
                        back_run = 0;
                    else if (++back_run * v->tick_dur_us < PTV_SURPLUS_US) {
                        /* T-587 (pre4 gate, vt-cap-awe/gap_20): a source whose time went back sends a RUN of such
                         * pictures; one late straggler (a pre-gap picture decoded after the post-gap one already on
                         * air, 21 s behind it) is dropped as before — re-locked on it, the sound of the next 21 s was
                         * placed 21 s late and the output was silent until it came due */
                        v->decim++;
                        av_frame_free(&f);
                        continue;
                    }
                    if (hc != PTV_NO_CI && hc <= last_content_vpts) {
                        back_run = 0;
                        /* 2.3.0-pre4 T-582: further behind the content already shown than any surplus can be = the
                         * source's time went back and the timeline kept the step as sent (a video step apart from the
                         * audio's: glo-8 TV+M 2026-12-10, video -7192.8 s / audio -7157.6 s after a 85 min loss). The
                         * surplus rule above dropped every picture until the content passed the last one shown again:
                         * 7148 s of held picture and black while 25 pictures a second decoded. A frame synchronizer
                         * re-locks at its fixed delay once PTV_SURPLUS_US of pictures in a row lie this far back, as for
                         * a picture far ahead (below): the map puts this picture one cushion ahead of the house, and the
                         * decimation cursor starts over from it */
                        if (v->is_master)
                            ptv_pmap_set(su, last_vpts + 1 + (int64_t)sp_cap(v, base_sp) - hc,
                                         "re-lock: the source's time went back");
                        last_content_vpts = hc - 1;
                        relock_held = 1;
                        dt = ptv_pmap_ticks(su);
                        slot = hc + dt;
                    }
                    if (hc != PTV_NO_CI && slot < last_vpts + 1) {     /* its slot has passed */
                        int64_t late = last_vpts + 1 - slot;
                        int64_t rwin = FFMAX(500000, 4 * v->tick_dur_us);
                        if (!pm_late_wc) {
                            pm_late_wc = nwp;
                            pm_late_hc = hc;
                        } else if (hc < pm_late_hc)
                            pm_late_hc = hc;            /* the source's time stepped back inside the run: span from here */
                        /* 2.3 T-600: every picture late = late pictures for rwin AND their content running on through
                         * half of it (a late stream advances its content with the wall, at any picture rate, in bursts
                         * too). The window alone timed the first late picture to the latest: the two or three
                         * consecutive pre-hole pictures a source stall delivers late, one each side of the hole, passed
                         * it — a resync by the hole's length on a straggler, then back down on the first post-hole
                         * picture ("far ahead of the house"); an audio frame at the door took the passing D (+5 s) and
                         * the resampler padding it left came out only when the sound returned (gate sync_storm_2
                         * without the bank: 0x5ac dark 4.2 s; probe: 2-3 late pictures, 33-67 ms of content, over
                         * 0.7-6.5 s at every hole of the storm) */
                        if (v->is_master && late <= PTV_SLIP_T) {
                            ptv_pmap_set(su, dt + late, "slip: the picture came late, no cushion");
                        } else if (v->is_master && nwp - pm_late_wc >= rwin &&
                                   (hc - pm_late_hc) * v->tick_dur_us >= rwin / 2) {
                            ptv_pmap_set(su, last_vpts + 1 - hc, "resync: every picture late");
                        } else {
                            v->late_drop++;
                            av_frame_free(&f);
                            continue;
                        }
                    } else if (hc != PTV_NO_CI && slot > last_vpts + 1 && v->is_master && fd_prev >= 0 &&
                               vg_fd_last != fd_prev) {
                        /* 2.3.0-pre4 T-578: the gap in front of this picture is our own — the frame queue dropped its
                         * oldest pictures since the previous pop (a bank retiring onto a full queue: the video_q bank
                         * decodes in one burst). 2.2 leapt such a gap (T-501: a drop-oldest gap keeps the leap); the
                         * slot rule waited for the picture instead, repeating the held one while the full queue went on
                         * dropping everything behind it: glo-8 ACE_TV 20 180 pictures dropped over 832 s, about 0.2 new
                         * pictures a second on air. The drop is the catch-up the bank retirement asks for: cut D so this
                         * picture is the next one shown (the other rungs read the same map). The first cut of a run is
                         * logged; the rest (one per dropped picture of a source faster than the house) are counted into
                         * one line when the drops stop, at least once a minute */
                        if (!cut_n) {
                            cut_d0 = dt;
                            cut_w0 = nwp;
                        }
                        ptv_pmap_set(su, last_vpts + 1 - hc, cut_n ? NULL :
                                     "catch-up cut: the frame queue dropped its oldest pictures");
                        cut_n++;
                        cut_wc = nwp;
                    } else if (hc != PTV_NO_CI && slot > last_vpts + 1) {   /* ahead: wait for it, repeat the held picture */
                        int64_t cmax = FFMAX(FFMAX(atomic_load_explicit(&g_rj_prime_us, memory_order_relaxed),
                                                   atomic_load_explicit(&g_bank_us, memory_order_relaxed)),
                                             (int64_t)g_curt.cur_sp * v->tick_dur_us) + 2000000;
                        if (v->is_master && (slot - last_vpts - 1) * v->tick_dur_us > cmax) {
                            int64_t pt = (int64_t)sp_cap(v, base_sp);
                            ptv_pmap_set(su, last_vpts + 1 + pt - hc, "resync: picture far ahead of the house");
                        }
                        nextf = f; next_have = 1; vgap_park = 1; vgap_src = 1;
                        if (!fresh)
                            cadence_hold = 1;
                        break;
                    }
                    pm_late_wc = 0;
                    av_frame_unref(held); av_frame_move_ref(held, f); av_frame_free(&f);
                    have = 1; fresh = 1; held_src_pts = held->pts;
                    pops++;
                    break;
                }
                /* 2.3 v2: a stamped picture never gets here once one is on air (the slot rule above took it); what
                 * follows sees the first picture, hold pictures and pictures without a time stamp */
                if (ret >= 0 && have && f->opaque != &ptv_hold_tag) {
                    /* 2.0.0-pre9.4 (T-083): a content gap INSIDE frame_q (frames lost or corrupt-discarded at the
                     * source — the demux already re-maps relabels: DISCONT < 1 s, LAYERA > 1 s) used to be leapt:
                     * this frame stamped past the gap on the very next tick = a hole in the output video PTS (and a
                     * PCR jump of the same size, 0.88 s under 10 % loss) while frame_q drained early. Park it and
                     * repeat the held frame up to its slot — the source's own timing, so latency is unchanged; the
                     * repeats are residence, not skew, so house_skew and audio do not move. Gaps over
                     * 2 s are outage-class (hold / rejoin map) and keep the old path. Checked on EVERY pop: under
                     * damage a surplus (already-played) frame often comes first, and the frame decimation pops next
                     * sat behind the gap (3 holes of 0.12-0.16 s on Cinestar 10 % loss); that tick shows the surplus
                     * frame as decimation always did, and the repeats start on the next tick. */
                    /* 2.0.0 T-377: up to the stall threshold (3 s), not 2 s — a gap between the two was handled by
                     * neither path: at 50 fps a 2 s flap is 101 lost frames = 2020 ms, leapt = a 2.04 s video PTS hole
                     * (rich50b flapping; 25 fps: 50 frames = 2000 ms, filled). Below the threshold no hold ever starts */
                    /* 2.2.2 T-501: a SMALL gap (< PTV_VGAP_SRC_US = 200 ms) in front of a clean frame is the source's own
                     * timing — a sub-frame label re-phase at a splice (Biohackingville +118.67 ms = a 3-tick hole) or a
                     * label walk crossing the rounding line (LVTV: 8 one-tick holes in 2 min) — and is filled like the
                     * damage-era gap: whole-picture repeats up to the frame's slot, residence, the output PTS stays one
                     * tick per picture (GOALS #1 / #6: never a timestamp hole). A gap our own queue made (a drop-oldest
                     * since the previous pop: a backlog, counted before the drop takes effect) or one of 200 ms or more
                     * keeps the leap — T-084's reason for marking damage only. The start-up's first pop never reaches
                     * this test (have = 0); after it only the drop check guards (a <= 200 ms fill is harmless residence) */
                    /* 2.2.2 T-508: the small gap is measured where the pictures are on air, not at the content index. While
                     * the output keeps a delay (the bank after a BURST hold: house_skew +4.4 s; one dup: +1 tick) every
                     * content index lies behind the output cursor, so no gap was ever seen: a single lost picture was
                     * leapt — the pictures one tick earlier for good, house_skew stepped by a tick and the sound was cut
                     * by it ("[PTV-ATRIM] input stepped back 33 ms", m1key hand-over: one corrupt packet 28 s after a 6 s
                     * pause; the same loss before the pause was a repeat). The slot of a picture that follows its
                     * predecessor on air is its content index plus the predecessor's delay (vg_lag); after a tick with no
                     * picture to show (a dup, a hold) it is the content index again, and the larger damage-era gap keeps
                     * the content index too — the kept delay takes those up, as before (an outage, a cut at the door) */
                    int64_t hc = content_index(v, f->pts);
                    int64_t fd_now = v->framedrop_src ? *v->framedrop_src : v->framedrop;
                    int dmg = av_dict_get(f->metadata, "ptv_dmg", NULL, 0) != NULL;   /* damage-era frame (emit_video) */
                    int64_t gs = hc - last_vpts - 1 + vg_lag;                         /* T-508 */
                    int src_gap = vg_fd_last >= 0 && fd_now == vg_fd_last && gs > 0 &&
                                  gs * v->tick_dur_us < PTV_VGAP_SRC_US;
                    if (src_gap || (dmg && hc > last_vpts + 1 &&
                                    (hc - last_vpts - 1) * v->tick_dur_us <= FFMAX(2000000, g_stall_min_us))) {
                        nextf = f; next_have = 1; vgap_park = 1; vgap_src = !dmg;
                        vg_fd_last = fd_now;
                        /* T-501: on a 2:1 source this tick's fresh picture is the SURPLUS one the decimation was skipping
                         * (content already shown): on air it is a repeat, so residence too — else house_skew (and the
                         * audio) would step one tick for one tick on a clean channel */
                        if (!fresh || (!dmg && have && content_index(v, held_src_pts) <= last_content_vpts)) {
                            cadence_hold = 1;
                            if (vgap_src) vgap_src_n++; else vgap_filled++;
                        }
                        break;
                    }
                }
                if (ret >= 0)                       /* 2.2.2 T-501: drops after this pop are what the next gap is judged by */
                    vg_fd_last = v->framedrop_src ? *v->framedrop_src : v->framedrop;
                if (ret >= 0) {
                    av_frame_unref(held); av_frame_move_ref(held, f); av_frame_free(&f);
                    have = 1; fresh = 1; held_src_pts = held->pts;   /* capture before emit overwrites it */
                    pops++;
                    pm_late_wc = 0;                     /* T-600: a picture shown ends a late run */
                    if (pops < 3) {
                        int64_t hc = content_index(v, held->pts);
                        /* v0.9.15.3: surplus = maps to already-PLAYED content (last_content_vpts), NOT to the
                         * dup-advanced output cursor (last_vpts) — post-stall refill frames are new content and
                         * must play at 1x with the latency retained (the AUTO-BANK posture); only a genuinely
                         * >house-rate cadence decimates. Catch-up fast-forward is gone by construction. */
                        if (hc != PTV_NO_CI && hc <= last_content_vpts) { v->decim++; continue; }   /* surplus: take a fresher one */
                    }
                    break;
                } else if (ret == AVERROR_EOF) {
                    if (!fresh) got_eof = 1;        /* terminal only if nothing taken this tick */
                    break;
                } else
                    break;                          /* queue empty */
            }
            if (got_eof)
                break;                              /* decode finished, queue drained */
        }
        if (!have && ptv_standby() && v->hold_pic) {   /* 2.4.1 T-506: the first picture is the bars; no preroll for them */
            AVFrame *np = atomic_exchange_explicit(v->hold_pic, NULL, memory_order_acq_rel);
            if (np) {
                av_frame_unref(held); av_frame_move_ref(held, np); av_frame_free(&np);
                held->opaque = NULL;
                hpic    = av_frame_clone(held);        /* shown as the hold's picture, which the other rungs start on */
                hpic_wc = av_gettime_relative();
                have = primed = 1;
            } else if (sb_wait && black_like(&blk, nextf) >= 0) {   /* no bars came out (a filter swallowed them): the
                                                                     * clock that brings the source on air runs on black */
                av_frame_side_data_free(&blk->side_data, &blk->nb_side_data);
                av_dict_free(&blk->metadata);        /* (no picture of the source: not its serial either) */
                av_frame_unref(held); av_frame_move_ref(held, blk); av_frame_free(&blk);
                held->pts = av_rescale_q(PTV_SB_BAR_S, (AVRational){ 1, 1 }, v->out_tb);
                hpic    = av_frame_clone(held);
                hpic_wc = av_gettime_relative();
                have = primed = 1;
            }
        }
        if (!have) {                                /* await first frame (no startup dups) */
            /* 1.0.1-pre23 STARTUP SANITY (PTV_NOVIDEO_EXIT_S, default 300s; 0 disables): a
             * video stream that probes OK but never decodes (#60 arm D — SPS/PPS intact,
             * every slice corrupt) parks this thread HERE forever: zero stats lines (the
             * stats block is below), demux pumping, process alive — the log-silent wedged
             * startup shape from the glo-1 incident. If input packets are demonstrably
             * FLOWING (any input's demux heartbeat fresh — a dead source is rw_timeout /
             * [PTV-REOPEN]'s job, not ours) and no video frame has arrived in the whole
             * window since thread start, die loud for a supervised respawn. Master rung
             * only (one judge); the mv compositor path never parks here. */
            if (v->is_master && g_novideo_exit_us > 0) {
                int64_t nvnow = av_gettime_relative();
                if (nvnow - nv_wait0 > g_novideo_exit_us && nvnow - nv_chk_last > 1000000) {
                    int sl, flowing = 0;
                    nv_chk_last = nvnow;
                    for (sl = 0; sl < PTV_MAX_INPUT; sl++) {
                        int64_t hb = atomic_load_explicit(&g_hb_demux_wall[sl], memory_order_relaxed);
                        if (hb && nvnow - hb < 10000000) { flowing = 1; break; }
                    }
                    if (flowing) {
                        av_log(NULL, AV_LOG_FATAL,
                               "[PTV-NOVIDEO] input packets flowing but no video frame decoded in the "
                               "%ds since start — undecodable video; exiting for supervised respawn "
                               "(PTV_NOVIDEO_EXIT_S)\n", (int)(g_novideo_exit_us / 1000000));
                        fflush(NULL);
                        /* 1.0.1-pre26: _exit, not exit — same wedge class as the [PTV-MUX]
                         * fatal path (exit() from a non-main thread runs atexit/cleanup
                         * handlers while demux/CUDA threads hold locks; live-captured
                         * futex_do_wait zombie). fflush(NULL) above lands the line. */
                        _exit(1);
                    }
                }
            }
            av_usleep(2000); continue;
        }

        if (v->is_master && !v->passthrough && fresh && held->opaque != &ptv_hold_tag && held_src_pts != AV_NOPTS_VALUE)
            atomic_store_explicit(&g_pic_lab[0], av_rescale_q(held_src_pts, v->out_tb, AV_TIME_BASE_Q), memory_order_relaxed);   /* 2.4 T-670 */

        if (fresh && g_pulldown) {                  /* film-mode detector: progressive frames with rff==1 only
                                                     * (==1 excludes doubling/tripling 2/4 — the bogus pic_struct=7
                                                     * class; interlaced-flagged rff never arms) */
            if (cad_prev_src != AV_NOPTS_VALUE && held_src_pts != AV_NOPTS_VALUE) {
                int64_t dt = av_rescale_q(held_src_pts - cad_prev_src, v->out_tb, AV_TIME_BASE_Q);
                if (dt > 0 && dt < 200000)          /* skip splices/jumps/wraps; keep the EMA honest */
                    cad_ema_us += (dt - cad_ema_us) / 8;
                if (dt > 0 && (!slow_min || dt < slow_min))
                    slow_min = dt;
            }
            cad_prev_src = held_src_pts;
            /* 2.1 T-011: a source slower than the house is shown by content time — each picture on its due ticks.
             * Shown as it arrived, a 29.97 source in a 59.94 house went 1-3-1-3 (decode delivers pictures bunched):
             * judder until a restart (Greater Love TV, 59.94 -> 29.97 mid-run). A frame synchronizer converts the
             * rate and keeps the output rate (the ladder's cadence); the change is logged */
            /* The period is the shortest step, not the average: lost pictures lengthen the average (50 % loss on a 25p
             * source read 60 ms, 1.5 ticks) and armed this path, which pops a picture across a content gap at its
             * cap — holes in the output timeline (gate sync_loss_100). While the input is damaged (corrupt data within
             * 5 s) the default path's gap fill keeps the output linear */
            {
                int64_t nw = av_gettime_relative();
                int64_t cr = (v->dbg_pcorrupt ? *v->dbg_pcorrupt : 0) + (v->dbg_vcorrupt ? *v->dbg_vcorrupt : 0);
                int damaged;
                if (cr != slow_cr) {
                    if (slow_cr >= 0)
                        slow_dmg_wc = nw;
                    slow_cr = cr;
                }
                if (nw - slow_win_wc >= 2000000) {
                    slow_min_prev = slow_min;
                    slow_min      = 0;
                    slow_win_wc   = nw;
                }
                slow_per = slow_min && slow_min_prev ? FFMIN(slow_min, slow_min_prev) : FFMAX(slow_min, slow_min_prev);
                damaged  = slow_dmg_wc && nw - slow_dmg_wc < 5000000;
                if (!slow_arm && !damaged && slow_per >= v->tick_dur_us * 3 / 2) {
                    slow_arm = 1;
                    v->src_per_us = 0;              /* T-413: a slower source — the nearest tick again */
                }
                else if (slow_arm && (damaged || slow_per <= v->tick_dur_us * 5 / 4))
                    slow_arm = 0;
                if (damaged)
                    rate_new_wc = 0;                /* no rate verdict on damaged input */
            }
            if (v->is_master && slow_per) {
                int64_t nw = av_gettime_relative();
                if (!rate_ref_us) {
                    if (!rate_new_wc) rate_new_wc = nw;
                    else if (nw - rate_new_wc >= 10000000) { rate_ref_us = slow_per; rate_new_wc = 0; }
                } else if (llabs(slow_per - rate_ref_us) * 10 < rate_ref_us)
                    rate_new_wc = 0;
                else if (!rate_new_wc)
                    rate_new_wc = nw;
                else if (nw - rate_new_wc >= 30000000) {
                    av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 source frame rate changed %.2f \xe2\x86\x92 %.2f fps "
                           "(house %.2f fps: %s)\n", 1e6 / rate_ref_us, 1e6 / slow_per, 1e6 / v->tick_dur_us,
                           slow_arm ? "each picture shown on its due ticks" : "converted by repeat / skip");
                    rate_ref_us = slow_per;
                    rate_new_wc = 0;
                }
            }
            rff_bits = (rff_bits << 1) |
                       (held->repeat_pict == 1 && !(held->flags & AV_FRAME_FLAG_INTERLACED));
            int rn = av_popcount(rff_bits & 0xffu);
            if (!film_arm && rn >= 3) {
                film_arm = 1; cad_dropouts = 0; cad_in_drop = 0;
                if (v->is_master && g_diag)   /* 2.0.0: DIAG — flaps on mixed content (AWE 25/h); stats pd= */
                    av_log(NULL, AV_LOG_INFO, "[PTV-PULLDOWN] armed (telecine cadence detected: %d/8 rff frames)\n", rn);
            } else if (film_arm && rn == 0) {
                /* v0.9.18.1 M7: disarm needs CONTENT-RATE evidence, not just absent flags (see
                 * g_cad_disarm). Ride flag dropouts while spacing stays film-paced; a real
                 * film->video transition brings spacing to ~tick within ~10-15 frames (EMA
                 * tau 8) and disarms then — the few extra pd holds at the boundary are benign. */
                if (!g_cad_disarm || cad_ema_us <= v->tick_dur_us + v->tick_dur_us / 8) {
                    film_arm = 0;
                    if (v->is_master && g_diag)
                        av_log(NULL, AV_LOG_INFO, "[PTV-PULLDOWN] disarmed (cadence ended; %"PRId64" holds, %d flag dropouts ridden)\n",
                               v->pd, cad_dropouts);
                } else if (!cad_in_drop) {
                    cad_in_drop = 1;
                    if (!cad_dropouts++ && v->is_master)
                        av_log(NULL, AV_LOG_INFO, "[PTV-PULLDOWN] rff flags dropped out at film pacing (%.1fms/frame) — staying armed\n",
                               cad_ema_us / 1000.0);
                }
            } else if (film_arm && rn > 0)
                cad_in_drop = 0;                    /* flags returned — dropout event closed */
        }

        if (!primed) {                              /* one-time jitter-buffer pre-roll */
            int64_t pt0 = av_gettime_relative();
            while (occ_ticks(v, av_thread_message_queue_nb_elems(v->frame_q)) < sp_cap(v, n_prime) &&
                   av_gettime_relative() - pt0 < (int64_t)preroll_ms * 3000)
                av_usleep(2000);
            primed = 1;
            if (g_diag)
                av_log(NULL, AV_LOG_INFO,
                       "[PTV-DIAG] preroll: primed frame_q to %d frames (~%dms target)\n",
                       av_thread_message_queue_nb_elems(v->frame_q), preroll_ms);
        }

        if (v->emitted == 0) wall0 = av_gettime_relative();
        {
            /* v0.9.0 genlock: pace off a phase accumulator (not tick*tick_dur) so a rate change never
             * teleports the target. per_tick scales by the recovered source rate (ALL single-input rungs,
             * once locked); otherwise == tick_dur_us → gl_phase == tick*tick_dur → byte-identical free-run. */
            if (v->is_master) {  /* DIAG: publish frame_q depth so the demux-thread discontinuity logs can show the drain */
                int64_t nw = av_gettime_relative();
                int64_t ep;
                atomic_store_explicit(&g_frameq_depth, av_thread_message_queue_nb_elems(v->frame_q), memory_order_relaxed);
                if (g_fq_bp && primed) {   /* 2.2.1 T-482: the decoder's limit = setpoint + 8 ticks, in pictures */
                    int lim = sp_cap(v, g_curt.cur_sp + 8);
                    if (v->src_per_us > 0 && v->src_per_us * 5 / 4 < v->tick_dur_us)
                        lim = (int)((int64_t)lim * v->tick_dur_us / v->src_per_us);
                    atomic_store_explicit(&g_fq_bp_lim, lim, memory_order_relaxed);
                }
                if (g_diag) {   /* video_q/mux_q: log only >=2s episodes — empty is their NORMAL state (consumer
                                 * drains instantly; sub-2s "refills" are sampling noise — the Cinestar lesson).
                                 * A >=2s video_q episode = a real input stall, still event-worthy. */
                    if (v->dbg_video_q) ptv_empty_watch("video_q", av_thread_message_queue_nb_elems(v->dbg_video_q), nw, &eq_vq_s, NULL, 2000000);
                    if (v->mux_q) ptv_empty_watch("mux_q", av_thread_message_queue_nb_elems(v->mux_q), nw, &eq_mq_s, NULL, 2000000);
                }
                /* frame_q starvation watch runs UNGATED — it feeds the adaptive cushion. Per-episode
                 * lines only >=2s; sub-2s episodes aggregate into one summary line per minute. */
                ep = ptv_empty_watch("frame_q", av_thread_message_queue_nb_elems(v->frame_q), nw, &eq_fq_s, &eq_fq_h, 2000000);
                if (ep > 0 && ep < 2000000) {
                    if (!ep_agg_cnt) { ep_agg_min = ep_agg_max = ep; ep_agg_t0 = ep_agg_t0 ? ep_agg_t0 : nw; }
                    else { if (ep < ep_agg_min) ep_agg_min = ep; if (ep > ep_agg_max) ep_agg_max = ep; }
                    ep_agg_cnt++;
                    if (!ep_agg_t0) ep_agg_t0 = nw;
                }
                if (ep_agg_cnt && nw - ep_agg_t0 >= 60LL * 1000000) {   /* 2.0.0: the sub-2 s summary is DIAG (film
                                                                         * content: ~1/min on a healthy channel) */
                    if (g_diag) av_log(NULL, AV_LOG_INFO, "[PTV-EMPTY] frame_q: %lld episodes in %llds (%lld-%lldms)\n",
                           (long long)ep_agg_cnt, (long long)((nw - ep_agg_t0) / 1000000),
                           (long long)(ep_agg_min / 1000), (long long)(ep_agg_max / 1000));
                    ep_agg_cnt = 0; ep_agg_t0 = nw;
                }
                /* pre14 corrector stale-track watchdog — body shared with the mv compositor
                 * since 1.0.1-pre17 (rscorr_stale_watchdog, ptvencoder_audio.c): a
                 * DWELL/ENGAGED track whose audio thread stopped emitting cannot log its
                 * own disarm; the cadence owner does it. ~1s rate limit here. */
                if (g_rsync_corr && nw - corr_wd_last >= 1000000) {
                    corr_wd_last = nw;
                    rscorr_stale_watchdog(nw);
                }
                if (g_adapt_cushion && !v->passthrough) {
                    /* 0.9.18 M3: trigger conditions stay here; the write bodies (tier store,
                     * cap delta, maxq, log) moved verbatim to cushion_escalate(). */
                    int64_t rj = atomic_load_explicit(&g_src_rejoin_wall, memory_order_relaxed);
                    if (ep > 0 && g_src_hold_act &&                   /* 2.0.0-pre4: a source hold is no decode deficit */
                        (atomic_load_explicit(&g_src_state, memory_order_relaxed) || (rj && nw - rj < 2000000)))
                        ep = 0;
                    /* 2.1 T-417: frame_q empty while the source DELIVERS but the decoder discards damaged pictures is no
                     * delivery starvation — the gap fill keeps the output linear, and a deeper buffer cannot bring lost
                     * content back. Counted, two of them (Cinestar 10 % loss 30 s: the decoder made ~5 frames/s, frame_q
                     * 24 -> 0 for 441 ms) raised the target 1 s -> 4 s for 6 h, and the servo ran the house 0.6 % slow to
                     * fill it: +3 s of latency. Corrupt data within 5 s before the episode began, or during it: not counted */
                    if (ep > 0) {
                        int64_t dw = atomic_load_explicit(&g_vcorrupt_wc, memory_order_relaxed);
                        if (dw && dw >= nw - ep - 5000000)
                            ep = 0;
                    }
                    /* 2.3.0-pre6 T-589: frame_q empty across a hole the regulator measured (the source stopped as long as
                     * its PCR jumped) is lost content played at its moment, not late delivery — a deeper cushion cannot
                     * bring it back and only adds delay (the frame synchronizer keeps ONE fixed delay). Counted, two such
                     * holes (TOLLY_TV glo-8: 2.5 s + 3.1 s, 4.6 min apart) raised the target 25 -> 100 frames and the servo
                     * ran the house 0.6 % slow to fill it: +3 s of latency for good. Each episode is parked and judged 3 s
                     * after it ended (the regulator may see the hole's PCR just after the first resumed pictures), against
                     * the windows the holes play in on the release timeline (ptv_reg_hole_overlaps) */
                    {
                        int pi, pend = 0, force = -1;
                        if (ep > 0) {                                 /* park it in a free slot, else judge the oldest now */
                            int slot = 0;
                            for (pi = 1; pi < 16; pi++)
                                if (pd_e[pi] < pd_e[slot])
                                    slot = pi;
                            if (pd_e[slot])
                                force = slot;
                            pd_s[16] = pd_s[slot]; pd_e[16] = pd_e[slot];
                            pd_s[slot] = nw - ep; pd_e[slot] = nw;
                        }
                        ep = 0;
                        for (;;) {                                    /* judge the due ones, oldest first */
                            int64_t ev_s, ev_e;
                            int k = -1;
                            if (force >= 0) {
                                k = 16; force = -1;
                            } else {
                                for (pi = 0; pi < 16; pi++)
                                    if (pd_e[pi] && nw - pd_e[pi] >= 3000000 && (k < 0 || pd_e[pi] < pd_e[k]))
                                        k = pi;
                            }
                            if (k < 0)
                                break;
                            ev_s = pd_s[k]; ev_e = pd_e[k]; pd_e[k] = 0;
                            if (ptv_reg_hole_overlaps(ev_s, ev_e))
                                continue;
                            ep = ev_e - ev_s;                         /* a >=200ms starvation episode, no hole */
                            ep_prev_us = ep_last_us; ep_last_us = ev_e;
                            /* 1.0.1-pre10 (e): 10min GROW suppression after a CUSHION_RELEASE —
                             * under a persistent decode deficit the very next episode pair would
                             * re-GROW seconds after the release and the pair would flap once a
                             * minute; while the contradiction persists the tier belongs at base.
                             * cr_last_rel stays 0 when PTV_NO_CUSHREL (condition unchanged). */
                            if (g_curt.cur_sp < raised_sp && ep_prev_us && ev_e - ep_prev_us < 3600LL * 1000000 &&
                                (!cr_last_rel || ev_e - cr_last_rel >= 600LL * 1000000)) {
                                cushion_escalate(CUSHION_GROW, ev_e - ep_prev_us, ep);
                                /* 2.4.0 T-682: starved again within 1 h of the SHRINK: this source needs the reserve.
                                 * It shrank and grew every 6 h (Pursuit_UP, Mysteria: 20-60 repeats a round); from
                                 * here the raised tier stays until a restart (a CUSHION_RELEASE still lowers it) */
                                if (cs_last && ev_e - cs_last < 3600LL * 1000000 && !cs_keep) {
                                    cs_keep = 1;
                                    av_log(NULL, AV_LOG_INFO, "[PTV-CUSHION] starved again %lldmin after the last shrink: the "
                                           "raised target stays from here\n", (long long)((ev_e - cs_last) / 60000000));
                                }
                            }
                        }
                        for (pi = 0; pi < 16; pi++)
                            if (pd_e[pi])
                                pend = 1;
                        if (pend)
                            ep = 1;                                   /* an unjudged episode is no quiet time */
                    }
                    if (!ep && g_curt.cur_sp > base_sp && ep_last_us && !cs_keep && nw - ep_last_us > g_cushion_quiet_us) {
                        cushion_escalate(CUSHION_SHRINK, 0, 0);
                        cs_last = nw;
                    }
                }
                /* 1.0.1-pre8 (b)+(c) — the #32 wedge starvation-contradiction detectors.
                 * "Starved while input flows" is the contradiction state: frame_q pinned ≤2
                 * frames while the demux keeps receiving video (clean wire). Normal deep-bank
                 * operation never looks like this (a delivery gap means input is NOT flowing;
                 * a catch-up refill means frame_q is NOT starved), so banks working as
                 * designed are untouched.
                 *   (b) ≥5s of it with an ARMED bank → release the ratchet (BANK_RELEASE)
                 *       instead of the 6h decay; 60s re-fire limit.
                 *   (c) ≥30s of it regardless of bank → the decode path is wedged on stale/
                 *       undecodable backlog: request the in-process re-prime (the decode
                 *       thread flushes video_q + decoder and resumes at the next IDR — what a
                 *       supervisor restart achieves without the restart); one attempt per 5min. */
                if ((g_ratchrel || g_selfheal || g_cushrel) && v->live && !v->passthrough) {
                    int fqd = av_thread_message_queue_nb_elems(v->frame_q);
                    int64_t arr = atomic_load_explicit(&g_v_arrive_wc, memory_order_relaxed);
                    int flowing = arr && (nw - arr) < 2000000;
                    /* 1.0.1-pre10 (e) CUSHION RELEASE — the (b)/(c) contradiction applied to the
                     * adaptive TIER: it armed at birth (2 episodes/60min — birth under contention
                     * trips it in ~6s) and its only release is 6h of ZERO starvation episodes,
                     * which the churn itself makes unreachable (Phase A: cushion=2535ms + fqhw=160
                     * + grown caps still held 12min post-recovery; in production that pins the
                     * frame pool + NVENC registration set at maximum forever). >=60s of the
                     * contradiction with the tier raised -> step it back to base (CUSHION_RELEASE,
                     * same stores as SHRINK). Unlike (b)/(c) this timer FORGIVES <=5s refill
                     * blips: the ~6s shed cycle refills frame_q for ~1-2s every cycle (starved
                     * fraction 0.88-0.97 measured), so a hard reset would make 60s continuous
                     * unreachable under exactly the symptom this targets. A genuine outage
                     * (input NOT flowing) hard-resets — a real stall keeps its cushion. */
                    if (g_cushrel) {
                        if (fqd <= 2 && flowing) {
                            if (!cr_starve_since) cr_starve_since = nw;
                            cr_ok_since = 0;
                            if (nw - cr_starve_since >= 60LL * 1000000 &&
                                g_curt.cur_sp > base_sp &&
                                (!cr_last_rel || nw - cr_last_rel >= 60LL * 1000000)) {
                                cr_last_rel = nw;
                                cushion_escalate(CUSHION_RELEASE, nw - cr_starve_since, 0);
                                cr_starve_since = 0;        /* a further step needs a fresh 60s */
                            }
                        } else if (!flowing) {
                            cr_starve_since = 0; cr_ok_since = 0;   /* outage: keep the cushion */
                        } else if (cr_starve_since) {       /* flowing + refilled: 5s blip forgiveness */
                            if (!cr_ok_since) cr_ok_since = nw;
                            else if (nw - cr_ok_since > 5000000) { cr_starve_since = 0; cr_ok_since = 0; }
                        }
                    }
                    if (fqd <= 2 && flowing) {
                        if (g_ratchrel) {
                            if (!rr_starve_since) rr_starve_since = nw;
                            else if (nw - rr_starve_since >= 5000000 &&
                                     (rr_last_rel == 0 || nw - rr_last_rel >= 60000000) &&
                                     atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0) {
                                rr_last_rel = nw;
                                cushion_escalate(BANK_RELEASE, nw - rr_starve_since, 0);
                            }
                        }
                        if (g_selfheal) {
                            if (!sh_starve_since) sh_starve_since = nw;
                            else if (nw - sh_starve_since >= 30000000 &&
                                     (sh_last == 0 || nw - sh_last >= heal_refire_us)) {   /* 1.0.1-pre10 (g): per-PID
                                                                                            * jittered 5min re-fire —
                                                                                            * co-located heal/refill
                                                                                            * bursts de-phase */
                                int64_t starved_s = (nw - sh_starve_since) / 1000000;
                                sh_last = nw;
                                sh_starve_since = nw;   /* a re-fire needs a fresh 30s of starvation */
                                av_log(NULL, AV_LOG_WARNING,
                                       "[PTV-SELFHEAL] frame_q starved %llds with input flowing — requesting "
                                       "internal re-prime (flush video_q + decoder, resume at next IDR; "
                                       "PTV_NO_SELFHEAL disables)\n", (long long)starved_s);
                                atomic_store_explicit(&g_selfheal_req, 1, memory_order_relaxed);
                            }
                        }
                    } else {
                        rr_starve_since = 0;
                        sh_starve_since = 0;
                    }
                }
            }
            int64_t per_tick = v->tick_dur_us;
            if (g_wucr) {
                /* WUCR ρ (W0): PROPORTIONAL occupancy controller. corr = Kp·(setpoint − occ_ema).
                 * occ above setpoint = buffer filling = source faster than house consumes → corr<0 →
                 * house faster (rate-match). NO integrator → no windup, no pegging: ρ self-settles at the
                 * source rate with the buffer floating a frame or two off setpoint (steady-state offset =
                 * rate/Kp, e.g. +15ppm → ~+1.9 frames). A slow EMA smooths jitter AND delivery bursts (a
                 * burst moves occ_ema gradually, never spikes ρ). ±150ppm hard clamp = physical crystal
                 * bound → runaway impossible. Zero-steady-offset (PI + anti-windup) is the W1 refinement.
                 * Master computes; all rungs apply hr->rho_corr_ppm identically. */
                if (v->is_master) {
                    /* 0.9.18 R2: the ladder body moved verbatim to house_rate_corr_ppm() above;
                     * g_curt.cur_sp = adaptive tier target (base preroll unless grown; M3 moved it
                     * into the escalation runtime). Master computes; all rungs apply the published
                     * hr->rho_corr_ppm identically. */
                    int occ = occ_ticks(v, av_thread_message_queue_nb_elems(v->frame_q));   /* T-461 */
                    /* 2.0.0-pre9.4 (T-083): while the source is damaged, frames lost inside frame_q make the
                     * frame COUNT read low although the content it spans is unchanged — the servo took that
                     * for starvation and re-primed (house 0.77x), adding +0.55 s latency at the onset of 10 %
                     * loss that then drained at ~5 ms/s. Under damage (corrupt packets/frames within 5 s)
                     * the occupancy is the content span (newest queued frame − output cursor), up to the 2 s
                     * the gap fill repeats into. Clean sources (and film cadence) keep the frame count. */
                    int damaged = 0;
                    {
                        int64_t cr = (v->dbg_pcorrupt ? *v->dbg_pcorrupt : 0) + (v->dbg_vcorrupt ? *v->dbg_vcorrupt : 0);
                        int64_t tp = atomic_load_explicit(&g_fq0_tail_pts, memory_order_relaxed);
                        int64_t nw = av_gettime_relative();
                        if (cr != svo_cr) { svo_cr = cr; svo_dmg_wc = nw; }
                        damaged = svo_dmg_wc && nw - svo_dmg_wc < 5000000;
                        if (damaged && tp != AV_NOPTS_VALUE) {
                            int64_t span = content_index(v, tp) - last_vpts;
                            if (span > occ && (span - occ) * v->tick_dur_us <= FFMAX(2000000, g_stall_min_us))   /* T-377 */
                                occ = (int)span;
                        }
                    }
                    /* 2.0.0-pre4: a hold is not a rate signal — nominal pacing, no REPRIME (it would run
                     * the house at 0.70x, then 2 % slow, for as long as the source is gone) */
                    int quiet = 0;
                    if (v->dbg_video_q) {   /* 2.0.1 T-361: the bank margin at the last video arrival */
                        int64_t arr = atomic_load_explicit(&g_src_vread_wc, memory_order_relaxed);
                        quiet = g_reprime_quiet_off && arr &&   /* 2.2.1 T-472: no video read for 0.5 s (4 ticks at least) */
                                av_gettime_relative() - arr > FFMAX(500000, 4 * v->tick_dur_us);
                        if (arr && arr != v->hr->bk_arr_wc) {
                            v->hr->bk_arr_wc = arr;
                            v->hr->bk_have   = occ_ticks(v, av_thread_message_queue_nb_elems(v->dbg_video_q)) + occ;
                        }
                    }
                    /* 2.2.1 T-482: while the decoder waits on the frame queue, video_q holds the backlog a free-running
                     * decoder would have put into frame_q (2.2.1-rc4: the servo drained a burst from there and pinned on
                     * a fast source — without it rich2997long-settle burst_once_6 kept +1.4 s, t471f 13.2 s vs 4.2 s).
                     * The servo counts it; the bank margin above already reads video_q + frame_q. */
                    if (v->dbg_video_q && atomic_load_explicit(&g_fq_bp_wait, memory_order_relaxed))
                        occ += occ_ticks(v, av_thread_message_queue_nb_elems(v->dbg_video_q));
                    atomic_store_explicit(&v->hr->rho_corr_ppm,
                        ptv_src_holding() ? 0 :
                        house_rate_corr_ppm(v->hr, v->est, occ, sp_cap(v, g_curt.cur_sp), sp_cap(v, base_sp), v->tick_dur_us, damaged, quiet),
                        memory_order_relaxed);
                }
                int64_t corr = atomic_load_explicit(&v->hr->rho_corr_ppm, memory_order_relaxed);
                per_tick = av_rescale(per_tick, 1000000, 1000000 - corr);
            } else if (g_genlock &&
                atomic_load_explicit(&v->est->src_rate_locked, memory_order_relaxed)) {
                int64_t rate = atomic_load_explicit(&v->est->src_rate_q20, memory_order_relaxed);
                if (rate > 0) per_tick = av_rescale(v->tick_dur_us, 1 << 20, rate);  /* source faster (rate>nominal) → shorter span → consume faster */
            }
            int64_t target = wall0 + gl_phase;
            int64_t now = av_gettime_relative();
            if (now < target) av_usleep((unsigned)(target - now));
            gl_phase += per_tick;
            afs_wall = target;
            afs_pt   = per_tick;
        }
        /* Stamp output PTS from the frame's SOURCE time on the shared house
         * anchor (h0) — the SAME mapping audio uses — so dropped/duped frames
         * never skew the timeline and A/V stays locked. (A pure tick counter
         * drifts by the number of startup/stall-dropped frames -> A/V skew.)
         * Pacing still rides the wall clock via `tick`; PTS rides content. */
        {
            int64_t vpts;
            int64_t src_ts = held_src_pts;   /* ORIGINAL source pts (out_tb); survives dups */
            /* EXACTTICK (v0.9.9) content index, via the shared helper (v0.9.11): exact-rational
             * round-nearest — the integer-us divisor (33367 vs 33366.667 at 30000/1001) compressed
             * the mapping ~10ppm -> the chronic audio-behind drift. */
            int64_t content_vpts = content_index(v, src_ts);
            /* T-582: after a re-lock the picture on air is the old one until the first new picture is due — a plain
             * repeat, not content: it must not write the old content back into the decimation cursor below */
            if (relock_held) {
                if (fresh)
                    relock_held = 0;
                else
                    content_vpts = PTV_NO_CI;
            }
            int64_t pm_dt = src_ts != AV_NOPTS_VALUE
                            ? ptv_pmap_ticks(av_rescale_q(src_ts, v->out_tb, AV_TIME_BASE_Q)) : 0;
            /* under the map the output is one tick per tick: the slot rule above chose the picture for this tick (a
             * repeat when none is due); a D written meanwhile moves later pictures' slots, never this tick's stamp */
            vpts = last_vpts + 1;
            if (g_diag && v->is_master && src_ts != AV_NOPTS_VALUE) {   /* 2.0.0-pre8.2: [PTV-RJTRACE] */
                int64_t rjw = atomic_load_explicit(&g_src_rejoin_wall, memory_order_relaxed);
                if (rjw != rjt_wall) { rjt_wall = rjw; rjt_n = 0; }
                if (rjw && rjt_n < 16 && (fresh || rjt_n == 0)) {
                    int64_t su = av_rescale_q(src_ts, v->out_tb, AV_TIME_BASE_Q);
                    rjt_n++;
                    av_log(NULL, AV_LOG_INFO, "[PTV-RJTRACE] out src=%.3f fresh=%d content=%"PRId64" last=%"PRId64
                           " vpts=%"PRId64" h0=%.3f\n", su / 1e6, fresh, content_vpts,
                           last_vpts, vpts, *v->h0 / 1e6);
                }
            }
            held->pts = vpts; held->pkt_dts = AV_NOPTS_VALUE; held->duration = 0;
            last_vpts = vpts;
            /* 2.0.0-pre9.4 (T-083): the hold fills' clock — output time on ticks whose content did not advance (dups,
             * hold pictures; not cadence residence or the gap fill's repeats, whose content is still to come). It is
             * never stepped back. */
            if (v->is_master && !cadence_hold && (content_vpts == PTV_NO_CI || content_vpts <= last_content_vpts))
                atomic_fetch_add_explicit(&g_dup_out_us, v->tick_dur_us, memory_order_relaxed);
            int dup_tick = content_vpts == PTV_NO_CI || content_vpts <= last_content_vpts;   /* T-076 */
            vg_lag = pm_dt;
            if (content_vpts != PTV_NO_CI)
                last_content_vpts = content_vpts;   /* v0.9.15.3 decimation cursor: real content played
                                                     * (held_src_pts survives dups -> idempotent on dup/hold) */
            /* 2.3 v2: house_skew publishes D of the picture on air (the program map); the audio door, the copies and
             * the fills read D at their own labels, this is the meter (hs=) and the sensors' term */
            if (v->is_master && v->house_skew && content_vpts != PTV_NO_CI) {
                int64_t hsn = ptv_pmap_t2us(pm_dt);
                /* 2.2.2 T-499: this fresh picture's r = its tick's time - its label's house time (what content_index()
                 * rounded away), a sample of the phase estimator; hold / gap-fill repeats and
                 * damaged input are not sampled. P = the rounding period (T-413: the source's, when it is the faster) */
                if (g_vphase && !v->passthrough && *v->h0 != AV_NOPTS_VALUE) {
                    int64_t nwp = av_gettime_relative();
                    int64_t P   = v->src_per_us > 0 && v->src_per_us < v->tick_dur_us ? v->src_per_us : v->tick_dur_us;
                    int     md  = slow_arm | film_arm << 1;
                    int     ok  = fresh && src_ts != AV_NOPTS_VALUE && !cadence_hold && !ptv_src_holding();
                    if (llabs(P - vp.P) * 8 > vp.P || md != vp.mode)   /* not the learner's own noise (LVTV: 39.45 / 40.00 ms) */
                        vphase_reset(&vp, P, md);   /* the period changed: the circle is another one */
                    if (ok) {
                        int64_t su = av_rescale_q(src_ts, v->out_tb, AV_TIME_BASE_Q);
                        int64_t hu = su - *v->h0;
                        /* the tick's time on content_index()'s own axis (PTV_NO_EXACTTICK: the integer tick) */
                        int64_t r  = (g_exacttick && v->out_fps.num > 0
                                      ? av_rescale(content_vpts, 1000000LL * v->out_fps.den, v->out_fps.num)
                                      : content_vpts * v->tick_dur_us) - hu;
                        if (hu >= 0 && llabs(r) <= v->tick_dur_us) {
                            vp.r_prev = r;
                            if (slow_dmg_wc && nwp - slow_dmg_wc < 5000000)
                                vp.dmg = 1;
                            else if (!dup_tick) {
                                double an = 2 * M_PI * (double)r / (double)P;
                                vp.s += sin(an); vp.c += cos(an); vp.n++;
                            }
                        }
                    }
                    if (vp.t0 < 0)
                        vp.t0 = vpts;
                    else if (vpts - vp.t0 >= 12 && (vpts - vp.t0) * v->tick_dur_us >= 500000) {
                        vphase_window(&vp, nwp);
                        vp.t0 = vpts;
                    }
                }
                *v->house_skew = hsn;
            }
            /* 2.0.0 T-095: how far the master shows content past its content index (dups / a BURST rejoin keep this;
             * 0 in steady state). Captions are stamped from the content index, so they need the same offset or they
             * fall behind the video (Racer_Select 2026-10-09: +53 s after two BURST rejoins, every caption dropped by
             * [PTV-MUXGUARD] as a backward subtitle dts — subtitles gone on air). */
            if (v->is_master && fresh && content_vpts != PTV_NO_CI) {
                atomic_store_explicit(&g_vdisp_skew_us, ptv_pmap_t2us(pm_dt), memory_order_relaxed);
                if (src_ts != AV_NOPTS_VALUE)   /* 2.0.0 [PTV-START] start-up timing + backlog drained */
                    ptv_startup_on_air(av_rescale_q(src_ts, v->out_tb, AV_TIME_BASE_Q), v->tick_dur_us);
                /* 2.0.0 T-100: record where this content went on air (copies + captions are stamped through it) */
                if (g_vmap && !v->passthrough && src_ts != AV_NOPTS_VALUE) {
                    /* 2.2.3 T-517: with its sub-tick rounding = where it went on air - its label's house time - the
                     * D it was shown with (T-499's r, exact to the us) */
                    int64_t su = av_rescale_q(src_ts, v->out_tb, AV_TIME_BASE_Q), res = 0;
                    int64_t ou = v->out_fps.num > 0 ? av_rescale(vpts, 1000000LL * v->out_fps.den, v->out_fps.num)
                                                    : vpts * v->tick_dur_us;
                    if (*v->h0 != AV_NOPTS_VALUE && v->house_skew) {
                        res = ou - (su - *v->h0) - ptv_pmap_t2us(pm_dt);
                        if (llabs(res) > v->tick_dur_us)
                            res = 0;            /* not a rounding: placed on the frame itself, as before */
                    }
                    ptv_vmap_push(su, ou, res);
                    if (v->hold_da)              /* 2.3 v2: release the sparse copies this frame has caught up to (T-100) */
                        ptv_copy_vwait(v->hold_da);
                }
            }
            if (v->is_master) {        /* the house position (the timeline's D decision, the fills) */
                atomic_store_explicit(&g_house_out_us, v->out_fps.num > 0
                                      ? av_rescale(vpts, 1000000LL * v->out_fps.den, v->out_fps.num)
                                      : vpts * v->tick_dur_us, memory_order_relaxed);
                atomic_store_explicit(&g_house_tick_us, v->tick_dur_us, memory_order_relaxed);
                if (g_afs && !v->passthrough && afs_wall)   /* 2.4 T-643: the audio readers' clock */
                    afs_anchor_publish(afs_wall, atomic_load_explicit(&g_house_out_us, memory_order_relaxed),
                                       afs_pt, v->tick_dur_us);
                /* 2.2.1 T-472: the base cushion in house time */
                atomic_store_explicit(&g_rj_prime_us, (int64_t)sp_cap(v, base_sp) * v->tick_dur_us, memory_order_relaxed);
            }
            if (src_ts != AV_NOPTS_VALUE)   /* [PTV-CHAIN] video source-content being emitted (us); any rung (same content) */
                atomic_store_explicit(&g_ch_vout_src, av_rescale_q(src_ts, v->out_tb, AV_TIME_BASE_Q), memory_order_relaxed);
            /* A/V probe (read-only): record this distinct content's first-display output time so the
             * audio drain can pair against it (single-input master rung only; multiview → compositor). */
            /* 2.2.1 T-491: on the exact-rational axis (the mux pts axis, as ptv_vmap_push and the mosaic's mv_tick_us).
             * The integer tick (33367 us for 29.97) put the picture +10 ppm late in this ring only: the sync check's
             * vring crept +1 ms / 100 s while air stayed put, and its post-event step put that on air (TruBLU +107 ms) */
            if (v->vring && fresh && content_vpts != PTV_NO_CI)
                vring_put(v->vring, av_rescale_q(src_ts, v->out_tb, AV_TIME_BASE_Q),
                          v->out_fps.num > 0 ? av_rescale(vpts, 1000000LL * v->out_fps.den, v->out_fps.num)
                                             : vpts * v->tick_dur_us);
            /* 1.0.1-pre9 residual sensor (PASSIVE), video side: m_v = out − src per EMITTED
             * frame — dups included (a dup presents old content later: that lateness is REAL
             * and must be measured, not read back from house_skew, a control variable). out on
             * the exact-rational axis (the mux pts axis; the integer tick would re-import the
             * ~10ppm EXACTTICK drift into the sensor). EMA ≈ 30s of ticks. Single-input master
             * rung only; multiview (passthrough) never reaches this block. */
            if (g_rsync_sense && v->is_master && ptv_src_holding()) {
                rs_mv_seed = 0;                 /* 2.0.0-pre4: re-seed at the first post-hold frame */
                atomic_store_explicit(&g_rsx.mv_wait, 1, memory_order_release);
            } else if (g_rsync_sense && v->is_master && src_ts != AV_NOPTS_VALUE) {
                int64_t out_us = v->out_fps.num > 0
                    ? av_rescale(vpts, 1000000LL * v->out_fps.den, v->out_fps.num)
                    : vpts * v->tick_dur_us;
                int64_t src_us = av_rescale_q(src_ts, v->out_tb, AV_TIME_BASE_Q);
                int64_t m = out_us - src_us;
                /* 2.2 T-428: the mosaic's T-362 rule on single input. A video-only gap (the audio flows, so no
                 * source hold re-seeds) repeats the last picture: m grows 1 s per second, and a 3 s gap
                 * (sync_vpidmove_30: 77 repeats, up to +2.78 s) left lipsync= +119…+139 ms decaying over
                 * ~2 min with the ruler at 0.0 ms. A picture held 0.5 s or more is no content to measure:
                 * the sensor stops publishing and re-seeds 1 s after the pictures move again (the first
                 * picture after a gap can be the pre-gap tail). Short cadence holds still count. */
                if (src_us != rs_mv_src || rs_mv_src == AV_NOPTS_VALUE) {
                    rs_mv_src = src_us;
                    rs_mv_adv = out_us;
                }
                if (out_us - rs_mv_adv >= 500000) {
                    rs_mv_seed = 0;
                    rs_mv_rel  = -1;
                } else if (rs_mv_rel == -1)
                    rs_mv_rel = out_us > 0 ? out_us : 1;
                else if (rs_mv_rel > 0 && out_us - rs_mv_rel < 1000000)
                    ;
                else if (!rs_mv_seed && rs_mv_adv != out_us)
                    ;       /* 2.4.0-pre3 T-681: seed on a picture where it is first shown, never on a repeat: a damaged
                             * source gives a picture now and then after a gap, one held 370 ms seeded the average that
                             * much off (NATiV: lipsync= +338 ms decaying over 80 s, in sync on air) */
                else {
                    rs_mv_rel = 0;
                    {   /* 2.0.0-pre9.6 (T-075): smooth m_v − house_skew only — the same split as the audio
                         * side (house_skew steps at a hold or a rejoin map; the cadence-hold residence and
                         * everything else measured stays inside the EMA) */
                        int64_t hs_us = v->house_skew ? *v->house_skew : 0;
                        if (!rs_mv_seed) { rs_mv_res = m - hs_us; rs_mv_seed = 1; }
                        else rs_mv_res += (m - hs_us - rs_mv_res) / rs_mv_div;
                        rs_mv_ema = rs_mv_res + hs_us;
                        atomic_store_explicit(&g_rsx.mv_lag[0], hs_us, memory_order_relaxed);   /* 2.4.0 T-674, as T-689 */
                        atomic_store_explicit(&g_rsx.mv_res[0], rs_mv_res, memory_order_relaxed);
                        atomic_store_explicit(&g_rsx.mv_lag_set[0], 1, memory_order_release);
                    }
                    /* pre16: slot 0 of the per-slot arrays — single input IS slot 0 (multiview
                     * never reaches this block: passthrough rungs return above; the compositor
                     * owns per-slot publication there). */
                    atomic_store_explicit(&g_rsx.mv_ema[0], rs_mv_ema, memory_order_relaxed);
                    atomic_store_explicit(&g_rsx.mv_wall[0], av_gettime_relative(), memory_order_relaxed);
                }
                atomic_store_explicit(&g_rsx.mv_wait, !rs_mv_seed, memory_order_release);
            }
        }
        if (v->is_master)
            PTV_HB_OUT(PTV_HB_OUT_ENC);    /* pre21 heartbeat: entering encoder+gate (the NVENC-block position) */
        {   /* 2.0.0-pre6 (T-056 §5.2): -hold black, or a hold older than -freeze_max → black instead of the
             * frozen frame. A black DUP: same props and content pts as the held frame, so house_skew, the
             * sensors and the audio fill see an ordinary repeat. Dropped as soon as fresh content returns. */
            AVFrame *emit = held;
            if (!fresh && ptv_src_holding()) {
                int64_t hs0 = atomic_load_explicit(&g_src_hold_start, memory_order_relaxed);
                int64_t nw  = av_gettime_relative();
                /* 2.0.0-pre9 (T-078/T-079): the decode thread renders the hold picture through the graph once per
                 * tick (frozen frame, then black / bars / slate, with every per-frame filter — the drawtext clock —
                 * live). Shown with the held frame's timing, so this is still an ordinary repeat to every sensor.
                 * None fresh for 1 s (graph stalled, PTV_NO_HOLD_RENDER, hw decode, mosaic) → the pre9 path below. */
                if (v->hold_pic) {
                    AVFrame *np = atomic_exchange_explicit(v->hold_pic, NULL, memory_order_acq_rel);
                    if (np) { av_frame_free(&hpic); hpic = np; hpic_wc = nw; }
                }
                if (hpic && (nw - hpic_wc < 1000000 || ptv_standby())) {   /* (T-506: the last bars until the source's own) */
                    hpic->pts = held->pts; hpic->pkt_dts = AV_NOPTS_VALUE; hpic->duration = 0; hpic->opaque = NULL;
                    emit = hpic;
                } else if (g_hold_black || (g_freeze_max_us > 0 && hs0 && nw - hs0 >= g_freeze_max_us)) {
                    if (black_like(&blk, held) >= 0) {
                        emit = blk;
                        if (!blk_logged && v->is_master)
                            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 held picture \xe2\x86\x92 black (%s)\n",
                                   g_hold_black ? "-hold black" : "-freeze_max reached");
                        blk_logged = 1;
                    }
                }
            } else if (fresh && (blk || hpic || (v->hold_pic && atomic_load_explicit(v->hold_pic, memory_order_relaxed)))) {
                AVFrame *np = v->hold_pic ? atomic_exchange_explicit(v->hold_pic, NULL, memory_order_acq_rel) : NULL;
                av_frame_free(&np);         /* a picture rendered just before the rejoin must not open the next hold */
                av_frame_free(&blk);
                av_frame_free(&hpic);
                blk_logged = 0;
            }
            if (v->rf && v->is_master) {            /* 2.2.2 T-498: this tick's decision, for every other rung */
                RungRec rr;
                if (fresh || !rf_seq_have) {
                    rf_seq      = rf_frame_seq(held);
                    rf_seq_have = 1;
                }
                rr.vpts   = held->pts;
                rr.seq    = rf_seq;
                rr.src_us = held_src_pts != AV_NOPTS_VALUE ? av_rescale_q(held_src_pts, v->out_tb, AV_TIME_BASE_Q)
                                                           : AV_NOPTS_VALUE;
                rr.fo     = atomic_load_explicit(&g_rf_fo_begun, memory_order_acquire);
                rr.kind   = emit == held ? 0 : emit == hpic ? 1 : 2;
                rr.fresh  = fresh;
                rr.pd     = cadence_hold;
                rr.park   = nextf ? rf_frame_seq(nextf) : -1;   /* 2.3 T-558 */
                rf_publish(v->rf, &rr, 0);
            }
            ret = encode_push(v->mux_q, v->venc, v->ost, emit, v->gate);   /* §7.5a: publish video front + release caught-up audio/copy */
        }
        v->last_emit_us = av_gettime_relative();
        tick++; v->emitted++;
        if (g_t_us > 0 && v->is_master && v->emitted * v->tick_dur_us >= g_t_us &&
            !atomic_load_explicit(&g_t_stop, memory_order_relaxed))
            atomic_store_explicit(&g_t_stop, 1, memory_order_relaxed);   /* rider (b): -t of output
                                                                          * media time reached — every
                                                                          * demux stops pulling */
        if (!fresh) { if (cadence_hold) v->pd++; else v->dup++; }   /* pd = intentional cadence residence; dup stays the health alarm */
        if (g_diag && vgap_src_n && v->is_master && av_gettime_relative() - vgap_src_wc >= 60000000) {   /* T-501 */
            av_log(NULL, AV_LOG_INFO, "[PTV-VFILL] %"PRId64" picture repeat(s) into source timing gaps in 60 s (a forward "
                   "label step < 200 ms, no frame lost) — output PTS stays continuous\n",
                   vgap_src_n);
            vgap_src_n  = 0;
            vgap_src_wc = av_gettime_relative();
        }
        if (vgap_filled && v->is_master && av_gettime_relative() - vgap_log_wc >= 10000000) {
            av_log(NULL, AV_LOG_WARNING, "[PTV-VFILL] %"PRId64" frame(s) repeated into content gaps (source frames "
                   "lost/corrupt) — output PTS stays continuous\n", vgap_filled);
            vgap_filled = 0;
            vgap_log_wc = av_gettime_relative();
        }
        /* 2.0.0-pre3 (T-056 §3): source-state watch, OBSERVE-ONLY. A hold needs the content gone AND the
         * input silent: no fresh frame, video_q empty and no video arrival, all for max(-stall_min, bank
         * target) — shorter underruns are today's dup path (fleet 2026-10-02: 63 % of >=2 s frame-queue-
         * empty episodes have input flowing; bursty channels pause 5.6 s p50). Logs + stats only. */
        if (g_src_watch && v->is_master) {
            int64_t nw  = av_gettime_relative();
            int64_t arr = atomic_load_explicit(&g_src_vread_wc, memory_order_relaxed);   /* read time, not dispatch */
            if (fresh) src_fresh_wall = nw;
            if (!atomic_load_explicit(&g_src_state, memory_order_relaxed)) {
                int64_t thr = FFMAX(g_stall_min_us, atomic_load_explicit(&g_bank_us, memory_order_relaxed));
                if (!fresh && src_fresh_wall && nw - src_fresh_wall >= thr && arr && nw - arr >= thr &&
                    v->dbg_video_q && !av_thread_message_queue_nb_elems(v->dbg_video_q)) {
                    atomic_store_explicit(&g_hold_vcorrupt_n0, atomic_load_explicit(&g_vcorrupt_n, memory_order_relaxed),
                                          memory_order_relaxed);   /* 2.0.0 T-324 */
                    atomic_store_explicit(&g_src_hold_start, nw, memory_order_relaxed);
                    atomic_store_explicit(&g_src_state, 1, memory_order_relaxed);
                    src_note = nw + 60000000; src_lost_logged = 0;
                    av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 LIVE \xe2\x86\x92 STALLED%s: frame queue and "
                           "video_q empty, no video for %.1f s (threshold %.1f s)\n", g_src_hold_act ? "" : " (observe-only)",
                           (nw - arr) / 1e6, thr / 1e6);
                }
            } else if (fresh && ptv_standby()) {      /* 2.4.1 T-506: a birth, not a rejoin — nothing to resume */
                int64_t hs0 = atomic_load_explicit(&g_src_hold_start, memory_order_relaxed);
                atomic_store_explicit(&g_src_state, 0, memory_order_relaxed);
                atomic_store_explicit(&g_src_hold_start, 0, memory_order_relaxed);
                atomic_store_explicit(&g_standby, 0, memory_order_release);
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 STANDBY \xe2\x86\x92 LIVE: the source is on air after %.1f s of "
                       "bars\n", (nw - hs0) / 1e6);
            } else if (fresh) {
                int64_t hs0 = atomic_load_explicit(&g_src_hold_start, memory_order_relaxed);
                atomic_store_explicit(&g_src_state, 0, memory_order_relaxed);
                atomic_store_explicit(&g_src_hold_start, 0, memory_order_relaxed);
                atomic_store_explicit(&g_src_rejoin_wall, nw, memory_order_relaxed);
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 STALLED \xe2\x86\x92 LIVE after %.1f s held%s\n",
                       (nw - hs0) / 1e6, g_src_hold_act ? "" : " (observe-only)");   /* T-486: the hold's length */
            } else {
                int64_t hs0 = atomic_load_explicit(&g_src_hold_start, memory_order_relaxed);
                if (!src_lost_logged && arr && nw - arr >= g_lost_after_us) {
                    src_lost_logged = 1;
                    av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 STALLED \xe2\x86\x92 LOST%s: no video "
                           "packets for %.0f s%s\n", g_src_hold_act ? "" : " (observe-only)", (nw - arr) / 1e6,
                           ptv_src_audio_flowing() ? " — its sound keeps arriving: no reopen while it does (T-529)" : "");
                }
                if (nw >= src_note) {   /* reminders: 1/min for 10 min, then every 10 min */
                    if (!ptv_standby())     /* (the acquire reports a source that has not come yet) */
                        av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 still STALLED after %.0f s\n",
                               (nw - hs0) / 1e6);
                    src_note = nw + (nw - hs0 < 600000000 ? 60000000 : 600000000);
                }
            }
            if (fresh) {   /* after this tick's house_skew write and state change (audio waits on it, pre6) */
                /* 2.0.0-pre8.1: a content jump (> 0.5 s either way) on this fresh frame = the post-gap content of a
                 * LIVE LOSS / NEW DOMAIN rejoin is on screen and house_skew has its post-rejoin value */
                int64_t fs = held_src_pts != AV_NOPTS_VALUE ? av_rescale_q(held_src_pts, v->out_tb, AV_TIME_BASE_Q)
                                                            : AV_NOPTS_VALUE;
                if (fs != AV_NOPTS_VALUE && src_prev_fresh_us != AV_NOPTS_VALUE && llabs(fs - src_prev_fresh_us) > 500000)
                    atomic_store_explicit(&g_src_jump_wc, nw, memory_order_relaxed);
                if (fs != AV_NOPTS_VALUE)   /* 2.0.0-pre8.5: a pts-less frame (decoded across a mid-GOP cut) is no
                                             * reference — it erased the pre-gap time and no jump was ever seen */
                    src_prev_fresh_us = fs;
                atomic_store_explicit(&g_src_fresh_wc, nw, memory_order_release);
            }
        }
        /* 2.0.0-pre7 (T-056 §4): -fallback_rebind — the wrapper started us with the minimal fallback plan because
         * its probe failed (dead at start, video 0x0). Once the input has been continuously LIVE (no hold) this
         * long, exit 5 once: the wrapper re-probes the now-live source and starts the full plan (CC, -max_res
         * trim, every audio track, overrides). Exit like the reshaped-source path (live UDP has no trailer). */
        if (g_fallback_rebind_us > 0 && v->is_master) {
            int64_t nw = av_gettime_relative();
            if (ptv_src_holding())
                fb_live_since = 0;
            else if (!fb_live_since)
                fb_live_since = nw;
            else if (nw - fb_live_since >= g_fallback_rebind_us) {
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 live for %.0f s under the fallback start \xe2\x86\x92 "
                       "exiting 5 for a re-probe and the full plan (-fallback_rebind)\n", (nw - fb_live_since) / 1e6);
                fflush(NULL);
                _exit(5);
            }
        }
        /* 2.0.0-pre6 (T-056 §5.1/§5.2): while video only repeats (no fresh frame for 120 ms, or input 0 holds),
         * every transcoded track gets a fill sentinel per 100 ms — its thread is otherwise blocked on an empty
         * audio_q (the demux is blocked in its read) and audio would stop while house_skew grows: the wire
         * went dark (the early-video delivery hold waits for audio; it started 1.4 s into an outage, before
         * STALLED at 4.3 s) and, at the rejoin, the whole hole was still open on audio (a hold over 120 s then
         * lost audio — the pad hardcap folded it). A track that still receives audio does not fill (its own
         * silence test), so input flowing through a frame-queue underrun fills nothing; a sentinel to such a
         * track is free. 1 s left a 0.9 s dark wire at an outage start (sync_gap_20), 200 ms + a 300 ms track
         * floor still 333 ms. */
        if (g_hold_fill && (v->n_hold_aq || v->hold_da) && g_src_watch && g_src_hold_act &&
            (ptv_src_holding() ||
             av_gettime_relative() - atomic_load_explicit(&g_src_fresh_wc, memory_order_relaxed) >= 120000)) {
            int64_t nw = av_gettime_relative();
            if (nw - v->hold_fill_wc >= 100000) {
                int t;
                v->hold_fill_wc = nw;
                for (t = 0; t < v->n_hold_aq; t++) {
                    AVPacket *fs = av_packet_alloc();
                    if (!fs) break;
                    fs->flags |= PTV_PKT_FLAG_HOLD_FILL;
                    if (av_thread_message_queue_send(v->hold_aq[t], &fs, AV_THREAD_MESSAGE_NONBLOCK) < 0)
                        av_packet_free(&fs);
                }
                if (v->hold_da)              /* copied AC-3 / E-AC-3: silent frames of their own codec (D17) */
                    ptv_copy_fill(v->hold_da, nw);
            }
        }
        if (g_slow) av_usleep(g_slow);
        if (ret < 0) break;

        if (g_diag && v->is_master) {
            int64_t nowd = av_gettime_relative();
            if (nowd - diag_last >= 1000000) {
                /* 1.0.1-pre13: gpps=measured/declared + gov= engagement on the headline DIAG —
                 * the Newsmax2 wedge (dec ≪ fps with vq pinned) was blind without them; a
                 * `gov=1` with dec far below gpps*1.25 is the governor-misbehaving signature.
                 * govslip= (printed when >0) counts oversleep strikes (actuator overshoot). */
                int64_t gslip = atomic_load_explicit(&g_gov_slip, memory_order_relaxed);
                char gv[40] = "";
                if (gslip > 0)
                    snprintf(gv, sizeof gv, " govslip=%"PRId64, gslip);
                av_log(NULL, AV_LOG_INFO,
                    "[PTV-DIAG] t=%.1fs dec=%"PRId64" vcorrupt=%"PRId64" emitted=%"PRId64
                    " muxed=%"PRId64" dup=%"PRId64" pd=%"PRId64" framedrop=%"PRId64" vq=%d frameq=%d muxq=%d gpps=%d/%d gov=%d%s genlock=%d rate=%+.0fppm wucr_rho=%+.0fppm cf=%+.0fppm/%d\n",
                    (nowd - diag_t0) / 1000000.0, *v->dbg_dec_frames, *v->dbg_vcorrupt, v->emitted,
                    g_muxed, v->dup, v->pd, v->framedrop_src ? *v->framedrop_src : v->framedrop,
                    av_thread_message_queue_nb_elems(v->dbg_video_q),
                    av_thread_message_queue_nb_elems(v->frame_q),
                    av_thread_message_queue_nb_elems(v->mux_q),
                    atomic_load_explicit(&g_gov_gpps, memory_order_relaxed),
                    atomic_load_explicit(&g_gov_decl, memory_order_relaxed),
                    atomic_load_explicit(&g_gov_on, memory_order_relaxed), gv,
                    atomic_load_explicit(&v->est->src_rate_locked, memory_order_relaxed),
                    (atomic_load_explicit(&v->est->src_rate_q20, memory_order_relaxed) - (1 << 20)) * 1e6 / (1 << 20),
                    (double)(-atomic_load_explicit(&v->hr->rho_corr_ppm, memory_order_relaxed)),
                    (atomic_load_explicit(&v->est->cf_rate_q20, memory_order_relaxed) - (1 << 20)) * 1e6 / (1 << 20),
                    atomic_load_explicit(&v->est->cf_locked, memory_order_relaxed));
                diag_last = nowd;
            }
        }

        if (g_stats && v->is_master) {          /* ffmpeg-style progress line */
            int64_t nows = av_gettime_relative();
            PTV_HB_OUT(PTV_HB_OUT_STATS);       /* pre21 heartbeat: stats print section */
            if (nows - stat_last >= g_stats_period_us) {
                double dt    = (nows - stat_last) / 1000000.0;
                double fps   = (v->emitted - stat_prev) / (dt > 0 ? dt : 1);   /* INSTANTANEOUS emit rate — the
                                                                                * "alive right now" signal (cumulative
                                                                                * speed= froze at 1.00x after hours and
                                                                                * hid current wedges; removed v0.9.10) */
                double secs  = v->emitted * v->tick_dur_us / 1000000.0;   /* CFR output time */
                int hh = (int)(secs / 3600), mm = ((int)secs % 3600) / 60;
                double ss = secs - hh * 3600 - mm * 60;
                int64_t cr = (v->dbg_pcorrupt ? *v->dbg_pcorrupt : 0) + (v->dbg_vcorrupt ? *v->dbg_vcorrupt : 0);  /* corrupt: demux + decode */
                char dlv[160] = "";                                  /* §7.5a delivery gate: max hold + cap-forced releases */
                if (v->gate) {
                    int dn = snprintf(dlv, sizeof dlv, " dlvhold=%"PRId64"ms dlvforced=%"PRId64,
                             atomic_load_explicit(&v->gate->st_hold_us, memory_order_relaxed) / 1000,
                             atomic_load_explicit(&v->gate->st_forced, memory_order_relaxed));
                    if (v->gate->v_on && dn > 0 && dn < (int)sizeof dlv) {
                        /* §7.5b symmetric gate: EARLY-VIDEO hold (≈ the audio path's wall
                         * latency, e.g. loudnorm ~3s fill); vdlvforced only when the backstop
                         * released (audio flowing but behind, or FIFO overflow) */
                        int64_t vf = atomic_load_explicit(&v->gate->st_vforced, memory_order_relaxed);
                        dn += snprintf(dlv + dn, sizeof dlv - dn, " vdlvhold=%"PRId64"ms",
                                 atomic_load_explicit(&v->gate->st_vhold_us, memory_order_relaxed) / 1000);
                        if (vf > 0 && dn > 0 && dn < (int)sizeof dlv)
                            dn += snprintf(dlv + dn, sizeof dlv - dn, " vdlvforced=%"PRId64, vf);
                    }
                    {   /* 2.0.0 T-101: copied packets the full gate dropped (shown when >0) */
                        int64_t dd = atomic_load_explicit(&v->gate->st_dropped, memory_order_relaxed);
                        if (dd > 0 && dn > 0 && dn < (int)sizeof dlv)
                            snprintf(dlv + dn, sizeof dlv - dn, " dlvdrop=%"PRId64, dd);
                    }
                }
                int64_t aw = atomic_load_explicit(&g_async_ppm, memory_order_relaxed);  /* aresample work (ppm) */
                /* v0.9.10 cleanup: genlock=/srcppm= dropped — WUCR (default) never paces via the FLL and
                 * wucr_rho IS the source-ppm readout. size=/bitrate= dropped (CBR is configured; cumulative
                 * averages carry no signal). speed= (cumulative) replaced by instantaneous fps=. qdrop=
                 * dropped (PTV_DIAG demux line still carries it). */
                char wu[176] = "";                                   /* WUCR readout: buffer depth + recovered ρ (go/no-go vs srcppm) */
                if (g_wucr) {
                    int occ = av_thread_message_queue_nb_elems(v->frame_q);
                    int64_t corr = atomic_load_explicit(&v->hr->rho_corr_ppm, memory_order_relaxed);
                    int64_t hs   = v->house_skew ? *v->house_skew : 0;   /* W1 check: must stay ≈0 (ρ genlock → dups→0 → AVLOCK has nothing to inject) */
                    int64_t hsr  = v->dbg_disc_resid ? *v->dbg_disc_resid : 0;   /* 0.9.18.7: LAYERA erase-residue ledger (reporting only) */
                    snprintf(wu, sizeof wu, " wucr_buf=%df/%lldms wucr_rho=%+lldppm hs=%+lldms hsres=%+lldms cushion=%dms fqhw=%d",
                             occ, (long long)(occ_ticks(v, occ) * v->tick_dur_us / 1000), (long long)(-corr), (long long)(hs / 1000),
                             (long long)(hsr / 1000),
                             (int)((int64_t)sp_cap(v, g_curt.cur_sp) * v->tick_dur_us / 1000),  /* -corr = recovered source dev (+=faster); cushion = adaptive tier target */
                             atomic_load_explicit(&g_fq_hw, memory_order_relaxed));
                    if (g_vphase && !v->passthrough)   /* 2.2.2 T-499: the picture-phase target the sound follows */
                        av_strlcatf(wu, sizeof wu, " vph=%+.1fms",
                                    atomic_load_explicit(&g_vph_tgt_us, memory_order_relaxed) / 1e3);
                }
                char bk[48] = "";                                    /* v0.9.14 AUTO-BANK: actual/target — actual = TOTAL
                                                                      * buffered margin (compressed video_q + decoded frame_q) */
                {
                    int64_t bt = atomic_load_explicit(&g_bank_us, memory_order_relaxed);
                    if (bt > 0)
                        snprintf(bk, sizeof bk, " bank=%lld/%lldms",
                                 (long long)((int64_t)occ_ticks(v, atomic_load_explicit(&g_vq_elems, memory_order_relaxed)
                                              + av_thread_message_queue_nb_elems(v->frame_q)) * v->tick_dur_us / 1000),
                                 (long long)(bt / 1000));
                }
                char cfs[56] = "";                                   /* v0.9.15.1 CLOCK-FOLLOW readout (shown when notable) */
                {
                    int64_t cq = atomic_load_explicit(&v->est->cf_rate_q20, memory_order_relaxed);
                    int64_t cp = ((cq - (1 << 20)) * 1000000) >> 20;
                    int     lk = atomic_load_explicit(&v->est->cf_locked, memory_order_relaxed);
                    int64_t rp;
                    if (v->est->reg_k >= 0 && ptv_regulate_rate(v->est->reg_k, &rp, NULL)) {   /* T-471: what is followed */
                        cp = rp;
                        lk = 1;
                    }
                    int     n = 0;
                    if (lk || llabs(cp) > 500)
                        n = snprintf(cfs, sizeof cfs, " cf=%+lldppm%s", (long long)cp, lk ? "" : "?");
                    if (v->decim > 0)                                /* v0.9.15.2: surplus-cadence decimation count */
                        snprintf(cfs + n, sizeof cfs - n, " decim=%"PRId64, v->decim);
                }
                char rsl[24 + PTV_MAX_AUDIO * 16];                   /* pre9 residual sensor: lipsync= (+ = audio early);
                                                                      * pre16: shared per-slot builder (ptvencoder_legend.c) */
                ptv_stats_lipsync(rsl, sizeof rsl, nows, 0);
                char aco[24] = "";                                   /* pre15 #33: corrupt-discarded AUDIO pkts (NBS phase
                                                                      * visibility; absent while zero — clean line unchanged) */
                {
                    int64_t ac = atomic_load_explicit(&g_acorrupt, memory_order_relaxed);
                    if (ac > 0)
                        snprintf(aco, sizeof aco, " acor=%lld", (long long)ac);
                }
                char crs[10 + PTV_MAX_AUDIO * 20];                   /* pre14 corrector: corr= (cumulative trim; * = integrating);
                                                                      * shared builder (pre16) — the mv printer calls it too
                                                                      * since pre17 (mv corrector armed; force_idx there) */
                ptv_stats_corr(crs, sizeof crs, 0);
                char cvs[10 + PTV_MAX_AUDIO * 16];                   /* pre23 rr23: conv= (net folded label
                                                                      * motion; P = seam-parked); absent
                                                                      * while zero — clean line unchanged */
                ptv_stats_conv(cvs, sizeof cvs, nows, 0);
                char afs[16 + (PTV_MAX_AUDIO + PTV_MAX_PASS) * 16] = "";   /* 2.0.0-pre8: afill= — current silence-fill
                                                                      * run per track (aN transcoded, cN copied AC-3,
                                                                      * N = input stream index); absent while none fills */
                {
                    int t, n = 0;
                    for (t = 0; t < PTV_MAX_AUDIO; t++) {
                        int64_t f = atomic_load_explicit(&g_afill_us[t], memory_order_relaxed);
                        if (f > 0)
                            n += snprintf(afs + n, sizeof afs - n, "%sa%d:%.1f", n ? "," : " afill=", t, f / 1e6);
                    }
                    for (t = 0; t < PTV_MAX_PASS && n < (int)sizeof afs - 24; t++) {
                        int64_t f = atomic_load_explicit(&g_cfill_us[t], memory_order_relaxed);
                        if (f > 0)
                            n += snprintf(afs + n, sizeof afs - n, "%sc%d:%.1f", n ? "," : " afill=",
                                          atomic_load_explicit(&g_cfill_idx[t], memory_order_relaxed), f / 1e6);
                    }
                }
                char srcs[48] = "";                                 /* 2.0.0-pre3: src=/hold= (single input) */
                if (g_src_watch) {
                    int64_t hs0 = atomic_load_explicit(&g_src_hold_start, memory_order_relaxed);
                    if (atomic_load_explicit(&g_src_state, memory_order_relaxed) && hs0)
                        snprintf(srcs, sizeof srcs, " src=%s hold=%.1f", ptv_standby() ? "waiting" : "stalled", (av_gettime_relative() - hs0) / 1e6);
                    else
                        snprintf(srcs, sizeof srcs, " src=live");
                }
                char ccs[128] = "";                                  /* -cc_extract: caps/erase/keep/a53 —
                                                                      * printed WHENEVER the feature is on
                                                                      * (SUBTITLE streams are exempt from the
                                                                      * MUXGUARD fatal escalation, so a dead
                                                                      * CC path would otherwise be silent);
                                                                      * absent when off — line unchanged.
                                                                      * ccerr/ccdrop appear only when nonzero. */
                if (g_cc_on) {
                    int64_t ce = atomic_load_explicit(&g_cc_err,     memory_order_relaxed);
                    int64_t cd = atomic_load_explicit(&g_cc_dropped, memory_order_relaxed);
                    int cn = snprintf(ccs, sizeof ccs, " cc=%lld/%lld/%lld/%lld",
                             (long long)atomic_load_explicit(&g_cc_caps,  memory_order_relaxed),
                             (long long)atomic_load_explicit(&g_cc_erase, memory_order_relaxed),
                             (long long)atomic_load_explicit(&g_cc_keep,  memory_order_relaxed),
                             (long long)atomic_load_explicit(&g_cc_a53,  memory_order_relaxed));
                    if (ce > 0 && cn > 0 && cn < (int)sizeof ccs)
                        cn += snprintf(ccs + cn, sizeof ccs - cn, " ccerr=%lld", (long long)ce);
                    if (cd > 0 && cn > 0 && cn < (int)sizeof ccs)
                        cn += snprintf(ccs + cn, sizeof ccs - cn, " ccdrop=%lld", (long long)cd);
                    {   /* erases deferred by the minimum-display rule, and how many of them
                         * then went out — holding a caption LONGER than the source asked is a
                         * deliberate choice, so it must be visible rather than silent, and
                         * ccheld climbing while cclate stays flat means clears are being lost
                         * rather than delayed */
                        int64_t ck = atomic_load_explicit(&g_cc_eskip, memory_order_relaxed);
                        int64_t cl = atomic_load_explicit(&g_cc_elate, memory_order_relaxed);
                        if (ck > 0 && cn > 0 && cn < (int)sizeof ccs)
                            cn += snprintf(ccs + cn, sizeof ccs - cn, " ccheld=%lld",
                                           (long long)ck);
                        if (cl > 0 && cn > 0 && cn < (int)sizeof ccs)
                            cn += snprintf(ccs + cn, sizeof ccs - cn, " cclate=%lld",
                                           (long long)cl);
                    }
                    {   /* WIRE TRUTH PAST THE ENCODER: teletext packets the muxer's
                         * backward-dts guard refused. Everything else here is counted where
                         * the page was produced, so a nonzero ccmux= is the only signal that
                         * captions counted as delivered never reached the wire. */
                        int64_t cx = atomic_load_explicit(&g_cc_mux, memory_order_relaxed);
                        if (cx > 0 && cn > 0 && cn < (int)sizeof ccs)
                            snprintf(ccs + cn, sizeof ccs - cn, " ccmux=%lld", (long long)cx);
                    }
                }
                char urs[80] = "";                                   /* 2.2 T-444: inputs passing unregulated (their
                                                                      * PCR is no clock now) — shown when >0 */
                if (ptv_regulate_unregulated() > 0)
                    snprintf(urs, sizeof urs, " unreg=%d", ptv_regulate_unregulated());
                {   /* 2.3 T-543: the declared audio layout's state (-audio_langs only) */
                    static const char *const dn[] = { "", " decl=ok", " decl=degraded", " decl=mismatch" };
                    int ds = atomic_load_explicit(&g_decl_state, memory_order_relaxed);
                    if (ds > 0 && ds < 4 && strlen(urs) + strlen(dn[ds]) < sizeof urs)
                        av_strlcat(urs, dn[ds], sizeof urs);
                }
                {   /* 2.4.1 T-554: a start without the source: do its outputs fit what came? (-layout_dir only) */
                    av_strlcat(urs, ptv_layout_token(), sizeof urs);
                }
                av_log(NULL, AV_LOG_INFO,
                    "frame=%6"PRId64" fps=%4.1f time=%02d:%02d:%05.2f "
                    "dup=%"PRId64" pd=%"PRId64" drop=%"PRId64" corrupt=%"PRId64" "
                    "async=%+"PRId64"ppm%s%s%s%s%s%s%s%s%s%s%s%s\n",
                    v->emitted, fps, hh, mm, ss,
                    v->dup, v->pd, v->framedrop_src ? *v->framedrop_src : v->framedrop, cr, aw, dlv, wu, bk, cfs, aco, rsl, crs, cvs, ccs, srcs, afs, urs);
                stat_last = nows; stat_prev = v->emitted;
            }
        }
    }
    encode_push(v->mux_q, v->venc, v->ost, NULL, v->gate);
    av_frame_free(&nextf);   /* v0.9.11: pending pulldown lookahead (normally promoted before EOF) */
    }
done:
    if (v->rf && v->is_master)
        rf_publish(v->rf, NULL, 1);         /* 2.2.2 T-498: the followers flush and end */
    av_frame_free(&held);
    av_frame_free(&blk);
    av_frame_free(&hpic);
    /* release everything still held + close the gate (no held audio/copy lost at shutdown, and
     * any blocked enqueuer wakes to send direct) — BEFORE the video EOF marker so the muxer sees
     * the tail audio/copy first. No-op when there is no gate (offline). */
    if (v->gate) dlv_flush_all(v->gate);
    v->output_done = 1;
    { AVPacket *eof = NULL; av_thread_message_queue_send(v->mux_q, &eof, 0); }
    return NULL;
}

