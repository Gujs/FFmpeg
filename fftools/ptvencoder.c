/*
 * ptvencoder — purpose-built live MPEG-TS re-encoder on a house-clock timing engine.
 * Architecture & design: analysis/ptvencoder-functional-spec.md
 * Version history / release notes: fftools/ptvencoder-changelog.md
 *
 * This file is licensed under the same terms as FFmpeg (GPL, --enable-gpl).
 */

#include <assert.h>   /* static_assert — the G0-subset table anti-drift tie */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#include <unistd.h>   /* getpid() — 1.0.1-pre10 (g) per-PID phase jitter */

#include "libavutil/avutil.h"
#include "libavutil/avstring.h"
#include "libavutil/bprint.h"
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
#include "libavformat/avformat.h"
#include "libavcodec/avcodec.h"
#include "libavfilter/avfilter.h"
#include "libavfilter/buffersrc.h"
#include "libavfilter/buffersink.h"
#include "libswresample/swresample.h"
#include "libswscale/swscale.h"
#include "libavutil/imgutils.h"

#include "cmdutils.h"
#include "ptvencoder.h"
#include "ptvencoder_lang.h"

const char program_name[] = "ptvencoder";
const int  program_birth_year = 2026;

#define PTVENCODER_VERSION "2.4.3-pre1"   /* bump per release; notes go in ptvencoder-changelog.md */
#define PTV_FRAME_QDEPTH 48    /* decode->output jitter buffer (frames); holds the pre-roll cushion */
int     g_diag;
/* multiview coarse re-anchor: clear a slot's accumulated dup skew when it returns from a
 * black-slate outage, so its audio re-syncs (not delayed by the stale dup total). On by
 * default; PTV_NO_REANCHOR=1 keeps the stale skew across outages (for A/B comparison). */
int     g_reanchor = 1;
/* Multiview: at the start, a slot's queue is trimmed to the primed depth before the mosaic composes (a join can dump
 * seconds of banked frames at once; the slot acquires at its target depth). PTV_NO_RESIDENCE=1 keeps the backlog.
 * 2.1: the slot is a frame synchronizer (mv_tl_pick); the v0.9.13 count-paced residence is gone. */
int     g_mv_residence = 1;
int     g_aglue_ceil = 1;     /* 1.0.1-pre17 fix round (R3c): erase a tripwire-REFUSED label pursuit at the
                               * graph door (butt-joint) instead of letting aresample grind at max rate
                               * forever against an implausible step. PTV_NO_AGLUE_CEIL=1 reverts. */   /* 1.0.1-pre17 (finding 1): mv birth-trim WINDOW — post-preroll backlog is
                               * dropped-oldest silently for the first ~20s instead of being displayed as
                               * a servo-paced catch-up slide the audio follow cannot track (the restart-
                               * with-dead-slot 150-240ms audio-late transient). PTV_NO_MV_BIRTHTRIM=1 reverts. */
/* Sparse copied streams (subtitles, teletext, data, SCTE-35) ride the program offset across a source discontinuity
 * (g_prog_off). 2.1: the timeline's classifier owns every dense-stream label step; the per-stream absorber this switch
 * once gated is gone. PTV_NO_DISCONT=1 = sparse streams get the 33-bit wrap only. */
int     g_discont = 1;
int64_t g_wrap_guard_us = 0;       /* v0.9.16.1: sparse-PID wrap-guard threshold override (us); 0 = half the wrap period (13.26h @90kHz). PTV_WRAP_GUARD_S, TEST ONLY */
int     g_aglue_ms = 60;           /* v0.9.16.3 [PTV-AGLUE]: audio label-step glue threshold (ms); a decoded-audio in-pts step
                                           * beyond this (either direction) gets an explicit RELABEL-vs-GAP verdict at audio_feed —
                                           * the sub-1s band where the demux absorber (LAYERA-disabled) and LAYERA (>1s) are both
                                           * blind and aresample=async silently followed audio labels while video labels are
                                           * structurally erased by the house clock (the AWE-class lip-sync accumulator).
                                           * PTV_AGLUE_MS overrides; 0 disables (reverts to silent label-following). */
int     g_convcap = 1;             /* 1.0.1-pre23 #60/#61 BOUNDED CONVERGENCE (the Avivando 183GB OOM class): A single-order
                                           * admission cap + B doubling-ladder escape + C seam-park recurrence guard, one switch.
                                           * PTV_NO_CONVCAP=1 reverts all three to the pre22 hand-everything-to-aresample posture.
                                           * See the PTV_CONV_ESC block in ptvencoder.h for the full pathology + design. */
int64_t g_conv_cap_us = 60LL * 1000000;      /* A: single accepted-convergence order cap (PTV_CONV_CAP_S; default 60s —
                                           * PATRIOT's 30.8s, the largest REAL convergence ever observed, passes with 2× margin;
                                           * a 60s order is ≤ ~23MB of injected silence = allocation-bounded). */
int64_t g_seam_park_us = 3600LL * 1000000;   /* C: rolling recurrence window and park duration (1h).
                                           * PTV_SEAM_PARK_S TEST-ONLY override (G4 gate); never set in production. */
int64_t g_novideo_exit_us = 300LL * 1000000; /* 1.0.1-pre23 startup sanity rider: input packets flowing but no video frame
                                           * decoded for this long since start → FATAL exit (a supervised restart beats a
                                           * wedged forever-startup — the probe-OK-never-decodes silent state, #60 arm D).
                                           * PTV_NOVIDEO_EXIT_S overrides; 0 disables. */
int     g_dmgstat = 1;             /* 2.0.2 T-402: see ptvencoder_demux.c (demux_unwrap statistics) */
int     g_rlcheck = 1;             /* 2.0.1 T-087: content check of a backward audio erase (PTV_NO_RLCHECK=1 off) */
int     g_rlundo = 1;              /* 2.0.2 T-395: a silent no-verdict audio erase is undone (PTV_NO_RLUNDO=1 off) */
int     g_synchk = 1;              /* 2.2.1 T-480: the post-event sync check, observe only (PTV_NO_SYNCCHK=1 off) */
int     g_synchk_step = 1;         /* 2.2.1 T-480 step 5: ... and its one bounded step (PTV_NO_B2STEP=1 = observe only) */
int     g_rs_cal = 0;              /* 2.2.1 T-488: the averaged sensor calibrated at every sync check verdict. OFF since
                                    * 2.2.3-pre5 (T-534: it stored a post-event transient as a bias and the corrector moved
                                    * the sound by it; the rc10 door actuator carries T-488 alone). PTV_RSCAL=1 on (A/B only) */
double  g_rl_relabel_max = 0.3;    /* 2.0.2 T-391: a RELABEL verdict needs the repeat correlation below this (PTV_RL_RELABEL_MAX; 2.0.1: 0.5) */
int     g_voutlier = 1;            /* 2.0.1 T-383: one-picture timestamp outlier restamped (PTV_NO_VOUTLIER=1 off) */
_Atomic int64_t g_house_out_us, g_house_tick_us;
_Atomic int     g_lang_gen;                            /* 2.2.1 T-493 */
pthread_mutex_t g_lang_lock = PTHREAD_MUTEX_INITIALIZER;

/* 2.0.0 T-100: where the video actually put its content. The master records every fresh frame it puts on the
 * output (source content time -> output time, both us); sparse copies (DVB subs, SCTE-35) and CC captions are
 * stamped through it once the video has shown their content, instead of with the skew of the moment they were
 * read — that skew moves between the read and the display (holds, rejoins, bursts) and they landed seconds off
 * their frame. Single input. PTV_NO_VMAP=1 reverts. */
int g_vmap = 1;
/* 2.0.2 T-396: a mosaic slot's captions wait for the slot's own cell to show their frame too (T-342 did it for its sparse
 * copies) — on the content index alone they went on air the slot's real picture lag early: one frame at the old ±1
 * residence band, 4-5 frames under the T-343 ±6 band (MV-01 slot 0 teletext median -133 ms, the jitter buffer 7 frames
 * above its target). PTV_NO_MV_CCVMAP=1 reverts. */
int g_mv_ccvmap = 1;
/* 2.0.0 T-103 (owner 2026-10-10): bursty input is absorbed up to the bank ceiling, never more — a pause that would keep
 * more delay than this skips the catch-up to live instead. 0 = keep every pause as delay (the pre-T-103 rule). -1 = the
 * bank ceiling (g_cushion_max_ms); PTV_MAX_DELAY_MS overrides. */
int64_t g_max_delay_us = -1;
static pthread_mutex_t vmap_lock = PTHREAD_MUTEX_INITIALIZER;
static int64_t vmap_src[PTV_VMAP_N], vmap_out[PTV_VMAP_N], vmap_wc[PTV_VMAP_N];
static int64_t vmap_res[PTV_VMAP_N];            /* 2.2.3 T-517: the frame's sub-tick rounding (T-499 r), us */
static int     vmap_w, vmap_n;                  /* next write slot, entries held */

void ptv_vmap_push(int64_t src_us, int64_t out_us, int64_t res_us)
{
    pthread_mutex_lock(&vmap_lock);
    if (vmap_n && src_us < vmap_src[(vmap_w + PTV_VMAP_N - 1) % PTV_VMAP_N] - 1000000)
        vmap_n = 0;                             /* the content timeline stepped back: a new epoch */
    vmap_src[vmap_w] = src_us;
    vmap_out[vmap_w] = out_us;
    vmap_res[vmap_w] = res_us;
    vmap_wc[vmap_w]  = av_gettime_relative();
    vmap_w = (vmap_w + 1) % PTV_VMAP_N;
    if (vmap_n < PTV_VMAP_N)
        vmap_n++;
    pthread_mutex_unlock(&vmap_lock);
}

/* 2.0.0 T-335: the newest frame the video put on air, once its last two frames were both shown after since_wc, it has
 * run 1 s on since the first of them, and they run on together (no leap: not the pre-gap PES tail lavf releases after an outage, T-074). 1 = *src_us / *out_us set */
int ptv_vmap_newest(int64_t since_wc, int64_t *src_us, int64_t *out_us)
{
    int a, b, ret = 0;
    pthread_mutex_lock(&vmap_lock);
    if (vmap_n >= 2) {
        a = (vmap_w + PTV_VMAP_N - 1) % PTV_VMAP_N;
        b = (vmap_w + PTV_VMAP_N - 2) % PTV_VMAP_N;
        int k, first = b;
        for (k = 2; k < vmap_n; k++) {              /* the first frame shown after since_wc */
            int i = (vmap_w + PTV_VMAP_N - 1 - k) % PTV_VMAP_N;
            if (vmap_wc[i] <= since_wc)
                break;
            first = i;
        }
        /* ... and the video has run 1 s on since then: after a source restart the rejoin mapping still moved the
         * first frames (the cue after a 50 fps kill_return went out 5 frames off on one run of three) */
        if (vmap_wc[b] > since_wc && vmap_wc[a] - vmap_wc[first] >= 1000000 &&
            FFABS((vmap_src[a] - vmap_src[b]) - (vmap_out[a] - vmap_out[b])) < 1000000) {
            *src_us = vmap_src[a];
            *out_us = vmap_out[a];
            ret = 1;
        }
    }
    pthread_mutex_unlock(&vmap_lock);
    return ret;
}

/* 1 = the video has shown content at or after c_us: *out_us = c_us on the timeline of the first such frame and
 * *gap_us = how far past c_us that frame lies, in content or (across a hold) in output time — > ~1 frame: c_us itself
 * was never shown (skipped, erased, lost in an outage); 0 = not yet (or nothing recorded); -1 = c_us is older than everything held by > 1 s. */
int ptv_vmap_lookup(int64_t c_us, int64_t *out_us, int64_t *gap_us)
{
    return ptv_vmap_lookup_res(c_us, out_us, gap_us, NULL);
}

/* 2.2.3 T-517: ... and *res_us = the sub-tick rounding of the frame that placed c_us (the time between its tick and its
 * label's house time: what content_index() rounded away, T-499's r; 0 = not known). out_us - res_us = the placement
 * with the house_skew that frame was shown with, without its own rounding */
int ptv_vmap_lookup_res(int64_t c_us, int64_t *out_us, int64_t *gap_us, int64_t *res_us)
{
    int k, i, hit = -1, ret, newest, held = 0;
    pthread_mutex_lock(&vmap_lock);
    for (k = 0; k < vmap_n; k++) {             /* newest -> oldest: the oldest entry still >= c_us */
        i = (vmap_w + PTV_VMAP_N - 1 - k) % PTV_VMAP_N;
        if (vmap_src[i] < c_us)
            break;
        hit = i;
    }
    newest = hit == (vmap_w + PTV_VMAP_N - 1) % PTV_VMAP_N;
    if (newest && vmap_n > 1) {
        /* 2.0.1 T-360: the last picture before a hold has no next frame to vouch for it — a subtitle on it waited out
         * the hold and was then dropped as late (rich sync_bursty_20 29.97 / 59.94, DVB sub marker 12: the depth door's
         * cut made 13.433 s the last picture on air; 25 s later the resume read o 26.8 s behind the output and a 28 s
         * content leap to the next frame). Once the output has run on 3 ticks past it on held pictures, it was shown,
         * if it came in continuous flow; one that came after a hold may be the pre-gap tail (below) and still waits */
        int64_t pos = atomic_load_explicit(&g_house_out_us, memory_order_relaxed);
        int64_t tick = atomic_load_explicit(&g_house_tick_us, memory_order_relaxed);
        i = (hit + PTV_VMAP_N - 1) % PTV_VMAP_N;
        held = tick > 0 && pos - vmap_out[hit] >= 3 * tick &&
               (vmap_out[hit] - vmap_out[i]) - (vmap_src[hit] - vmap_src[i]) <= 1000000;
    }
    if (hit < 0 || (newest && !held))
        ret = 0;                                /* wait for one frame more: it tells whether this one was a stale tail */
    else if (k == vmap_n && vmap_src[hit] - c_us > 1000000)
        ret = -1;                               /* older than the record by more than a second */
    else {
        *out_us = vmap_out[hit] - (vmap_src[hit] - c_us);
        *gap_us = vmap_src[hit] - c_us;
        if (res_us)
            *res_us = vmap_res[hit];
        if (k < vmap_n && c_us < vmap_src[hit]) {
            /* c_us lies between two shown frames: if the output ran on further than the content between them (a hold
             * or an outage the timeline erased — the labels continue across it), c_us itself was never shown */
            i = (hit + PTV_VMAP_N - 1) % PTV_VMAP_N;
            *gap_us = FFMAX(*gap_us, (vmap_out[hit] - vmap_out[i]) - (vmap_src[hit] - vmap_src[i]));
        }
        i = (hit + 1) % PTV_VMAP_N;             /* the frame after it: content leaps further than the output — this one
                                                 * was the pre-gap PES tail lavf releases only after an outage (T-074),
                                                 * shown alone after the hold (then the video waits for a keyframe): nothing
                                                 * belongs on it */
        if (!newest && (vmap_src[i] - vmap_src[hit]) - (vmap_out[i] - vmap_out[hit]) > 1000000)
            *gap_us = FFMAX(*gap_us, (vmap_src[i] - vmap_src[hit]) - (vmap_out[i] - vmap_out[hit]));
        ret = 1;
    }
    pthread_mutex_unlock(&vmap_lock);
    return ret;
}
/* 2.3 v2 (re-acquire redesign v2, one program map): the program delay D as a step function of the content label.
 * Out time of any stream's content S = (S - h0) + D(S), D a whole number of house ticks. Written only by program
 * decisions: the start (D = 0), the timeline at a program event (from the house position), a catch-up cut, and the
 * clock's slip / resync (logged). Read by the clock (a picture's slot), the audio door, the fills and the copies.
 * Single input; the mosaic keeps its own per-slot delay line (L). */
static pthread_mutex_t pmap_lock = PTHREAD_MUTEX_INITIALIZER;
static int64_t pmap_from[PTV_PMAP_N], pmap_dt[PTV_PMAP_N];
static int     pmap_w, pmap_n;
static int     pmap_fnum, pmap_fden;            /* the house rate: D's tick */
_Atomic int64_t g_pmap_d_us;                    /* D of the newest segment, us (the meter: hs=) */
_Atomic int64_t g_pmap_seq;                     /* bumped at every write */

void ptv_pmap_rate(AVRational fps)
{
    pthread_mutex_lock(&pmap_lock);
    pmap_fnum = fps.num;
    pmap_fden = fps.den;
    pthread_mutex_unlock(&pmap_lock);
}

int64_t ptv_pmap_t2us(int64_t ticks)
{
    int n = pmap_fnum, dn = pmap_fden;
    return n > 0 && dn > 0 ? av_rescale(ticks, 1000000LL * dn, n) : 0;
}

int64_t ptv_pmap_us2t(int64_t us)
{
    int n = pmap_fnum, dn = pmap_fden;
    if (n <= 0 || dn <= 0)
        return 0;
    return us >= 0 ? av_rescale(us, n, 1000000LL * dn) : -av_rescale(-us, n, 1000000LL * dn);
}

static int pmap_find(int64_t label_us)
{
    int k, i;
    for (k = 0; k < pmap_n; k++) {              /* newest -> oldest: the newest segment starting at or before the label */
        i = (pmap_w + PTV_PMAP_N - 1 - k) % PTV_PMAP_N;
        if (pmap_from[i] <= label_us)
            return i;
    }
    return pmap_n ? (pmap_w + PTV_PMAP_N - pmap_n) % PTV_PMAP_N : -1;   /* older than all: the oldest held */
}

int64_t ptv_pmap_ticks(int64_t label_us)
{
    int64_t d = 0;
    int i;
    pthread_mutex_lock(&pmap_lock);
    i = label_us == AV_NOPTS_VALUE ? (pmap_n ? (pmap_w + PTV_PMAP_N - 1) % PTV_PMAP_N : -1) : pmap_find(label_us);
    if (i >= 0)
        d = pmap_dt[i];
    pthread_mutex_unlock(&pmap_lock);
    return d;
}

int64_t ptv_pmap_us(int64_t label_us)
{
    return ptv_pmap_t2us(ptv_pmap_ticks(label_us));
}

void ptv_pmap_set(int64_t from_us, int64_t d_ticks, const char *why)
{
    int64_t old;
    int i;
    pthread_mutex_lock(&pmap_lock);
    i   = pmap_find(from_us);
    old = i >= 0 ? pmap_dt[i] : 0;
    /* a segment never starts before the newest one: content labels run forward on the program timeline; a write
     * behind it (a new epoch, a step back the timeline kept) starts a new history */
    if (pmap_n && from_us < pmap_from[(pmap_w + PTV_PMAP_N - 1) % PTV_PMAP_N])
        pmap_n = 0;
    pmap_from[pmap_w] = from_us;
    pmap_dt[pmap_w]   = d_ticks;
    pmap_w = (pmap_w + 1) % PTV_PMAP_N;
    if (pmap_n < PTV_PMAP_N)
        pmap_n++;
    pthread_mutex_unlock(&pmap_lock);
    atomic_store_explicit(&g_pmap_d_us, ptv_pmap_t2us(d_ticks), memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pmap_seq, 1, memory_order_relaxed);
    if (why && d_ticks != old)
        av_log(NULL, AV_LOG_WARNING, "[PTV-TL] D %+.3f -> %+.3f s from content %.3f s (%s)\n",
               ptv_pmap_t2us(old) / 1e6, ptv_pmap_t2us(d_ticks) / 1e6, from_us / 1e6, why);
}

_Atomic int64_t g_vdisp_skew_us;   /* 2.0.0 T-095: master: (vpts - content index) of the last fresh frame, us */
_Atomic int64_t g_dup_out_us;   /* 2.0.0-pre9.4 (T-083): output time on ticks whose content did not advance */
int             g_rung_follow = 1;       /* 2.2.2 T-498 (ptvencoder.h): the rungs emit from the master's record */
RungFollow      g_rf = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER };
_Atomic int     g_rf_fo_begun, g_rf_fo_done;
int             g_reprime_quiet_off = 1; /* 2.2.1 T-472: no RE-PRIME while no video arrives; PTV_REPRIME_QUIET=1 reverts */
_Atomic int64_t g_rj_prime_us;
int64_t         g_hold_clean_us = 1000000;
int64_t g_rscorr_slew_fast      = 5000;            /* pre29 adaptive corrector slew above 150ms |R|
                                                    * (PTV_RSCORR_SLEW_FAST µs/s; 0 = always the base
                                                    * clamp). 0.5% rate is below the pitch JND,
                                                    * inaudible. */
int     g_muxguard = 1;            /* 1.0.1-pre26 [PTV-MUXGUARD] survive-first mux backstop: drop (never
                                           * re-stamp) any packet whose DTS would EINVAL lavf's per-stream
                                           * monotonic feed check, instead of letting one leaked backward label
                                           * kill all rungs at once (NBS/CORELINK live crash class 2026-07-25).
                                           * PTV_NO_MUXGUARD=1 disables (pre24 EINVAL-exit behavior). */
int64_t g_muxtest_back_at_us = 0;  /* TEST ONLY (pre26 W1/W2 gates): PTV_MUXTEST_BACK_AT_S — inject ONE
                                        * artificial backward audio dts at the mux feed t s after mux start.
                                        * 0 = off (default, byte-identical). */
int64_t g_muxtest_back_ms = 2795;  /* TEST ONLY: PTV_MUXTEST_BACK_MS (default ≈ the live −2794.7ms). */
int64_t g_muxtest_back_hold_us = 0; /* TEST ONLY (pre27 #62 GF gate): PTV_MUXTEST_BACK_HOLD_S — with >0,
                                        * the backward-dts injection above applies to EVERY pkt of the
                                        * target type in [back_at, back_at+hold) instead of once, so
                                        * [PTV-MUXGUARD] drops continuously (exercises the 60s drop-span
                                        * ceiling). 0 = off. */
int     g_muxtest_back_type = AVMEDIA_TYPE_AUDIO; /* TEST ONLY (pre27 #62 GH gate):
                                        * PTV_MUXTEST_BACK_TYPE=a|s|d — stream type the injection
                                        * targets (audio default; s/d = sparse guarded streams, to
                                        * verify the ceiling does NOT fire there). */
/* TEST ONLY (1.2.0-pre5 rebase-survival gate): PTV_CCTEST_REBASE_AT_S=<t> forces ONE
 * subtitle-baseline rebase in the CC emitter once its house time passes <t>. The live
 * trigger is an h0 move larger than PTV_CC_REBASE_US, which needs a multiview slot outage
 * to reproduce — and a source PTS jump cannot stand in for it: [PTV-LAYERA] absorbs those
 * upstream and the CC tap never sees them (measured, -8.0s jump -> applied_offset 7.829s,
 * reset=0). 0 = off (default), and the whole path is then byte-inert. */
int64_t g_cctest_rebase_at_us = 0;
int     g_test_vdec_rferr = 0;     /* TEST ONLY (T-390): PTV_TEST_VDEC_RFERR_EVERY=N makes every Nth
                                        * avcodec_receive_frame() of the video decoder report
                                        * AVERROR_INVALIDDATA (the frame is dropped) — the production
                                        * trigger (a damaged return after a long stall) has no repro yet */
int     g_cctest_corrupt = 0;      /* TEST ONLY (F6 gate): PTV_CCTEST_CORRUPT_EVERY=N marks every Nth
                                        * decoded video frame AV_FRAME_FLAG_CORRUPT, which is the one
                                        * thing a file fixture cannot produce on demand (real slice
                                        * damage is dropped by the demuxer's own corrupt-packet path
                                        * long before the decoder flags a frame). 0 = off (default,
                                        * byte-identical). */
int     g_muxdiag = 0;             /* pre26 D3 instrumentation (PTV_MUXDIAG=1): emission-point backward-label
                                        * detector + state dump in the audio thread. Diagnostic only. */
int     g_muxtol = 1;              /* 1.0.1-pre27 #62 [PTV-MUXTOL] egress-pressure errno filter (Praise_TV
                                        * glo-2 death loop 2026-07-24: bitrate=-paced udp egress with a ~6.4s
                                        * fifo_size — every respawn's startup catch-up burst filled the fifo
                                        * ~6-7s after anchor, udp.c returned ENOMEM, the pre26 always-fatal
                                        * path killed the channel again; 7 deaths, channel dark). ENOMEM/
                                        * EAGAIN from the mux write = transient egress pressure: DROP the pkt
                                        * + count + rate-limited warn and keep muxing; 60s after the FIRST
                                        * failure of a failing run with no success in between escalates to
                                        * the fatal path (a dark channel needs the respawn anyway — never a
                                        * forever-throttled zombie). Everything else (EINVAL label corruption = the pre26
                                        * crash class, EPIPE, EIO, ...) stays immediately fatal.
                                        * PTV_NO_MUXTOL=1 reverts (any write error = fatal, pre26 behavior). */
int     g_muxfail_sim_err = 0;     /* TEST ONLY (pre27 #62 gates): PTV_MUXFAIL_SIM="<errno>:<start_s>:<dur_s>"
                                        * (errno = enomem|eagain|einval) — the write path pretends
                                        * av_interleaved_write_frame returned that error (pkt NOT written)
                                        * during the window, measured from mux start. 0 = off (unset =
                                        * byte-identical). */
int64_t g_muxfail_sim_from_us = 0, g_muxfail_sim_to_us = 0;
int     g_anchor_headfill = 1;     /* 1.0.1 anchor head-fill (PTV_NO_ANCHOR_HEADFILL reverts): when the source's
                                           * audio head is missing at birth (first kept audio >200ms after h0, or the
                                           * pre-h0 ring overflowed), synthesize silence covering house 0 → first kept
                                           * audio so the track's first packet sits at ~PTS 0 instead of first_audio−h0
                                           * (RAV mv 2026-07-07: +2058ms first packet = app-visible audio-early on naive
                                           * consumers). Capped at the pre-h0 ring's time span (~5.5s default). */
int     g_adecwd = 1;              /* 1.0.1 audio decode-death watchdog (PTV_NO_ADECWD reverts): if audio packets
                                           * keep arriving but the decoder yields ZERO frames for 45s wall, reopen the
                                           * decoder from the stream's codecpar (Pure Flix 2026-07-08: one corrupt-PCE
                                           * AAC event wedged the decoder and killed the track for 14h while video
                                           * survived identical storms via concealment). Anchor/pts state is PRESERVED —
                                           * mid-run recovery, aresample absorbs the gap like a source gap. The hard-
                                           * decode-error TOLERANCE in audio_thread (drop + [PTV-ADEC] + continue,
                                           * instead of silent thread death) is unconditional — only the reopen is
                                           * gated here. */
int     g_adts_split = 1;          /* 1.0.1-pre19.1 broken-phase audio "ticking" fix (PTV_NO_ADTS_SPLIT=1 reverts to
                                           * pre19): Azorse opened DURING a broken-7.1 phase → lavf's STRICT probe decoder
                                           * rejects every frame → find_stream_info fails (sample_rate 0) → the parser-split
                                           * ADTS frames 2..6 of each 6-frame PES get NO pts (no duration to extrapolate
                                           * with) → the audio_push NOPTS drop rule discarded 5/6 frames = 107ms hole per
                                           * 128ms. Gates BOTH halves of the fix: (1) tolerant probe (ptv_find_stream_info)
                                           * and (2) the [PTV-ASTAMP] decoded-frame extrapolation backstop. */
int     g_tolerant_dec = 1;        /* 1.0.1-pre19.1 kill for the pre19 #38 tolerant AAC channel-element allocation
                                           * (PTV_NO_TOLERANT_DEC=1 = strict lavc everywhere, the pre-#38 behavior:
                                           * broken-7.1 phases flood decode errors and stay silent-but-alive). Per-channel
                                           * control, owner request. Also gates the probe-side tolerance. */
int     g_achop = 1;               /* 1.0.1-pre19 #46 [PTV-ACHOP] stuck-chop escape (PTV_NO_ACHOP_REBUILD=1 kills):
                                           * sustained per-track chop (decode-error/self-shed rate above the floors for
                                           * g_achop_sust_min minutes — the Azorse never-ending-corruption variant, slot
                                           * warbles until restart) triggers a FULL audio-path rebuild (decoder swap +
                                           * graph/swr teardown + AFMT impossible-seed), rate-limited per track. */
int     g_achop_errs_min  = 60;    /* PTV_ACHOP_ERRS_MIN: chop floor, decode errors per minute */
int     g_achop_sheds_min = 120;   /* PTV_ACHOP_SHEDS_MIN: chop floor, self-shed packets per minute */
int     g_achop_sust_min  = 3;     /* PTV_ACHOP_SUST_MIN: minutes the rate must hold before the escape */
int64_t g_achop_relimit_us = 600000000; /* PTV_ACHOP_RELIMIT_S: min wall between escapes per track (default 10min) */
/* P2 §7.1 (hybrid): apply the program-level discontinuity offset (tracked from the dense VIDEO reference)
 * to the SPARSE copied streams (DVB-sub/teletext, data, SCTE-35) that can't self-rebase — so an ad-break
 * PTS jump shifts them WITH the video instead of orphaning/vanishing them. Dense V/A (incl. copied AC-3)
 * keep their own per-stream rebase (g_discont) untouched. Separate from g_discont so the sparse-program-
 * offset can be A/B'd against plain v0.6.23 sparse behaviour without disabling the whole absorber.
 * Default ON; PTV_NO_PROG_OFF=1 reverts (sparse get 33-bit wrap only, = v0.6.23 → orphaned across a jump). */
int     g_prog_off = 1;
/* P2 §7.1 / stage 2b: after a detected source discontinuity, DROP video packets until the next keyframe
 * (IDR) before they reach the decoder — a splice starts a NEW timeline mid-GOP, so the P/B frames that
 * reference the missing IDR decode as a corruption burst (greyed/torn frames) that the house clock would
 * then sample. Dropping them lets the house clock dup-hold the last good frame across the splice = a clean
 * cut instead of a corruption burst. Bounded by a wall-clock ESCAPE (g_dukf_escape_us) so a stream that
 * never sends an IDR can't freeze the cell (the session-109 28h-freeze lesson), and armed FIRST-ARM-ONLY
 * (never re-stamp the escape deadline while already armed — the re-arm slide). Default ON; PTV_NO_DUKF=1
 * reverts (decode the post-splice burst, = v0.6.23). MULTI/SINGLE both (per-input demux state). */
int     g_drop_until_kf = 1;
/* Multiview per-slot AUDIO-FOLLOW (Option A) — the per-slot A/V-sync fix. A mosaic's composite
 * video is forced onto a house-clock POSITION timeline (rung_pts; one shared frame can't be
 * content-stamped per cell), while the audio is CONTENT-anchored (src-h0). At the join they sit
 * on different origins → a stable per-slot offset → "audio behind video". Single-input has no
 * split (its video IS content-stamped) and is untouched. Fix: the compositor measures each
 * slot's stable offset (smoothed past the interlaced ±100ms PTS jitter, latched after a warmup)
 * and the slot's audio applies it as a ONE-TIME deterministic correction — DROP |offset| of
 * audio content if it's behind the video, PAD silence if ahead — landing the audio on the video's
 * displayed-content clock. Deterministic because aresample=async is far too slow (~20ms/s) and
 * can't advance audio for a sub-second offset. MULTIVIEW ONLY (n_input>1); PTV_NO_AUDIO_FOLLOW
 * reverts to the old floored/capped async-skew path for A/B. */
int     g_audio_follow = 1;
/* h0-AT-DISPLAY (multiview): anchor each slot's h0 to the first frame the COMPOSITOR actually DISPLAYS,
 * not the first frame the decoder produces. Under a deep startup prime the first-decoded frame is an
 * earlier/different content than the first-displayed one, so the old decode-thread anchor left the
 * displayed video leaping ahead of h0 at tick 0 → P2 re-anchored h0 forward → the transcoded audio
 * banked (monotonic guard) and a copied audio track's DTS jumped backward (clamp/freeze, historically
 * an EINVAL no-data outage). Anchoring at first display makes sk=0 from the start so P2 never fires —
 * no bank, no clamp, no outage. MULTIVIEW ONLY; single-input keeps the decode-thread anchor (BYTE-
 * IDENTICAL). PTV_NO_H0_AT_DISPLAY=1 reverts to the decode-thread anchor (A/B). */
int     g_h0_at_display = 1;
/* 1.0.1-pre21 heartbeats (see ptvencoder.h for the design note). */
_Atomic int     g_hb_vdec_pos[PTV_MAX_INPUT];
_Atomic int64_t g_hb_vdec_wall[PTV_MAX_INPUT];
_Atomic int64_t g_hb_vdec_dec[PTV_MAX_INPUT];
_Atomic int64_t g_hb_demux_wall[PTV_MAX_INPUT];
_Atomic int     g_hb_vq[PTV_MAX_INPUT];
_Atomic int     g_hb_out_pos;
_Atomic int64_t g_hb_out_wall;
int64_t g_tl_min_us = 60000000;           /* T-668: a minute of chk_minute(); TEST-ONLY: PTV_TEST_TL_MIN_S */
int64_t g_test_vdec_stall_us;   /* TEST-ONLY (PTV_TEST_VDEC_STALL_S, precedent PTV_SLOW_US):
                                 * sleep the vdec loop once after 60s of runtime so the
                                 * [PTV-STALL] path live-fires in a gate — never ship an
                                 * unfired diagnostic (the pre20 silent-zombie lesson). */
int64_t g_test_vdec_stall_at_us = 60LL * 1000000;   /* TEST-ONLY (1.0.1-pre23, PTV_TEST_VDEC_STALL_AT_S):
                                 * the stall trigger time — 0 lands the stall BEFORE the first
                                 * decode (the startup-wedge shape the [PTV-NOVIDEO] gate needs). */
const char *ptv_hb_name(int pos)
{
    switch (pos) {
    case PTV_HB_VDEC_QRECV:     return "q_recv";
    case PTV_HB_VDEC_BANK:      return "bank";
    case PTV_HB_VDEC_SENDPKT:   return "send_pkt";
    case PTV_HB_VDEC_RECVFRAME: return "recv_frame";
    case PTV_HB_VDEC_HWUP:      return "hw_upload";
    case PTV_HB_VDEC_FQSEND:    return "fq_send";
    case PTV_HB_OUT_LOOP:       return "loop";
    case PTV_HB_OUT_ENC:        return "encode_push";
    case PTV_HB_OUT_STATS:      return "stats";
    default:                    return "unknown";
    }
}
/* v0.9.14 AUTO-BANK (the owner-agreed auto-cushion escalation, cap 12s). The 0.9.10 adaptive
 * cushion lives in frame_q (DECODED frames) and maxes at ~4s — structurally too shallow for
 * HLS-burst channels with 6-8s gaps (Unique_TV/ZOE class), whose fix has been a MANUAL deep
 * startup prime (PTV_PREROLL_MS/PTV_VIDEOQ). This closes the loop at runtime: when the demux
 * BURSTY detector qualifies a channel (>=3 stalls >=1.5s per 60s, or a single stall >=3s), the
 * bank target becomes 1.5x the worst observed stall, capped at PTV_CUSHION_MAX_MS (12s). Arming
 * flips the master rung to the deep-prime BLOCKING push (frame_q gates decode -> the excess
 * banks in video_q as COMPRESSED packets — cheap), so each stall's own latency is RETAINED as
 * the bank instead of being drained: the channel self-heals within a stall cycle or two, no
 * restart, no viewer-visible fill. Growth is self-limiting (once bank >= gap, stalls stop
 * starving so latency stops growing). The per-rung delivery-gate cap rides the bank so audio
 * waits out long stalls with video. Decays after 1 h without qualifying stalls (the drained
 * latency then bleeds via the normal catch-up path; 2.0.0-pre20: was 6 h — a burst or two a day held 9-12 s of
 * latency for hours; recurring bursters stall every few seconds to minutes and never see an hour of quiet). A bank
 * armed by ONE stall (g_bank_lone) does not top up and retires after 10 min unless a second comes within 30 min. PTV_NO_AUTOBANK reverts to advisor-only;
 * an explicit PTV_PREROLL_MS deep prime keeps working and pre-fills at startup as before.
 * Single-input live only (mosaic slots ride cadence-residence starvation-slip; mv bank later). */
/* 2.3.0-pre6 (T-589 = T-552 b, owner 2026-12-04: the burst buffer is per-channel OPT-IN): OFF by default. On 2.3.0-pre4/pre5
 * glo-8 SOFAST TOLLY_TV / ACE_TV every 2-5 s source hole counted as a stall, the bank grew to 9 s on a regulated input
 * (D 0.5 s): 225 pictures against a 160-picture frame queue, the rest queued as packets in front of the decoder ([PTV-FQBP]
 * after every hole), and a small burst then overflowed the full queue into a catch-up cut ([PTV-FRAMEQ], D -1.4 s on pre5,
 * -19.4 s in 48 h on pre4) = a delay grown and cut back, against the fixed-delay frame sync. A channel that needs depth
 * opts in with -regulate D (fixed); PTV_AUTOBANK=1 brings the old escalation back (A/B; PTV_NO_AUTOBANK still wins). With the bank off the input is still
 * classified bursty where the bank would have armed (g_bursty_until): the clock estimator stays barred there. */
static int     g_autobank = 0;
int64_t g_cushion_quiet_us = 6LL * 3600 * 1000000;  /* PTV_CUSHION_QUIET_S (test hook): quiet time before the cushion shrinks */
int64_t g_cushion_max_ms = 12000;      /* PTV_CUSHION_MAX_MS: bank ceiling (owner: >12s stalls are
                                               * upstream INCIDENTS to surface, not absorb; also = startup
                                               * darkness after every restart if baked into a preroll) */
int64_t g_bank_decay_us = 3600 * 1000000LL;   /* PTV_BANK_DECAY_S: quiet time before the bank drops (pre20: 6 h -> 1 h) */
_Atomic int     g_bank_pkts;           /* >0 = deep-bank semantics armed (master rung blocking push) */
_Atomic int64_t g_bursty_until;        /* 2.3.0-pre6 T-589: auto-bank off = the input still CLASSIFIED bursty until
                                         * this wall time (us): the clock estimator's guards key on it, not on a bank */
int ptv_src_bursty(void)
{
    return atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0 ||
           av_gettime_relative() < atomic_load_explicit(&g_bursty_until, memory_order_relaxed);
}
_Atomic int64_t g_bank_us;             /* current bank TARGET (us) — stats/log readout */
_Atomic int     g_bank_lone;           /* 2.0.0-pre20: armed by ONE stall — no top-up, retires after 10 min quiet */
_Atomic int     g_vq_elems;            /* video_q depth (pkts), demux-updated — the bank ACTUAL readout */
_Atomic int     g_fq_hw;               /* 0.9.18 #19: worst frame-queue depth ever seen (any rung; mv incl.
                                               * hold.q) — one catch-up burst fills a rung to cap and the CUDA frame
                                               * pool keeps that high-water forever, so this ≈ the per-process VRAM
                                               * footprint driver (stats fqhw=) */
int     g_exacttick = 1;      /* v0.9.9 EXACTTICK (PTV_NO_EXACTTICK reverts): compute the video content
                                      * index with the EXACT rational frame duration instead of dividing by the
                                      * integer-us tick_dur_us. The integer tick (e.g. 33367 vs true 33366.667us
                                      * at 30000/1001) compresses video's content->PTS mapping by ~10ppm while
                                      * audio is stamped sample-exact -> audio drifts BEHIND at ~36ms/h on every
                                      * NTSC-rate channel (TruBLU/AWE), zero at 25/50fps (Fintech/Cinestar) --
                                      * invisible to hs/dup by construction. Root cause of the chronic lip-sync
                                      * drift (4-agent audit 2026-07-02; oracle-measured +42..52ms/h vs +36 predicted). */
int     g_mv_exacttick = 1;   /* v0.9.12 MV-EXACTTICK (PTV_NO_MV_EXACTTICK reverts): compositor MEASUREMENT
                                      * axes (pacing target, per-slot sk/house_skew, h0 anchor, the B3 PLL's vring
                                      * sensor, clamp, vout, stats) in EXACT-rational tick-us instead of
                                      * tick x integer tick_dur_us — the integer axis ran +10ppm fast vs the muxed
                                      * video axis at 30000/1001, so the per-slot audio followers ENFORCED
                                      * ~36ms/h audio-late onto the wire while every internal offset read bounded.
                                      * See analysis/ptvencoder-0911-multiview-tick-audit.md. */
int     g_srcper_min;         /* 2.2.2 T-512: PTV_SRCPER_MIN=1 — T-413's source period = the shortest step of a window (as before), not the median */
int     g_vphase = 1;         /* 2.2.2 T-499: the sound follows the shown picture's sub-frame phase (ptvencoder.h) */
int64_t g_vph_bias_us;
_Atomic int64_t g_vph_tgt_us;
_Atomic int     g_vph_seam;
int     g_pulldown = 1;       /* v0.9.11 telecine-aware emit (PTV_NO_PULLDOWN reverts): during 23.976-film-
                                      * in-29.97 segments (2:3 soft pulldown, repeat_pict flags — AWE movies) a
                                      * flagged frame legitimately OCCUPIES extra emission ticks. repeat_pict only
                                      * ARMS the mode (>=3 progressive-rff frames of the last 8); the hold decision
                                      * is CONTENT-PROJECTED via a 1-frame lookahead using the SAME content-index
                                      * arithmetic as the stamps — a blind rff half-tick accumulator was REJECTED
                                      * (uniform-stamped telecine would ratchet hs +0.5s/min; see
                                      * analysis/ptvencoder-0911-repeat-pict-design.md). Result during film:
                                      * consumption matches supply -> no starvation dups (irregular stutter), no
                                      * hs sawtooth -> no aresample hard-comps (the audio clicks), proper 2:3
                                      * cadence on the wire. Inert unless armed; non-film pop path is verbatim. */
int     g_cad_disarm = 1;     /* v0.9.18.1 M7 (PTV_NO_CADDISARM reverts): pulldown DISARM additionally
                                      * requires CONTENT-RATE evidence (frame spacing back at ~house tick).
                                      * AWE's encoder drops RFF flags for >=8-frame runs mid-film (measured
                                      * 2026-07-06, test-results/pulldown-trap/): flag-only disarm then drains
                                      * frame_q ~6f/s (29.97 house vs ~24 AU/s film — no cushion offsets a
                                      * rate deficit) until the next flag run re-arms -> dup bursts + aresample
                                      * hard-comps = the audible clicking. Frame spacing is evidence flags
                                      * can't fake: film-in-NTSC arrives ~41.7ms/frame, real-time ~= tick. */
int     g_frameq_cap = 160;  /* decode->output jitter-buffer CAPACITY (frames; slots are pointers — memory
                                     * is used only by FILLED depth). v0.9.10 default 160 = headroom for the 4s
                                     * adaptive tier (~120f @30fps) + catch-up bursts, while bounding the worst-case
                                     * transient bank (~1GB VRAM ladder-wide on CUDA channels vs ~2GB at 320).
                                     * PTV_FRAMEQ overrides [48,1024] for explicit deep setups (e.g. 8s + preroll). */
int     g_preroll_ms = 350;   /* §13: house-clock startup cushion (ms). >~1.6s (frame_q cap) → single-input decode delays its start until video_q banks this much (deep bursty-input prime). Default 350 → 0 deep packets → byte-identical. Bounded [0,30000]; PTV_PREROLL_MS sets it. v0.9.0: genlock defaults this to ~1 GOP (2000) unless set explicitly. */
/* Discard video packets the demuxer flags AV_PKT_FLAG_CORRUPT (= -fflags +discardcorrupt), at the demux
 * before they reach the decoder, and COUNT them (DemuxArgs.vcorrupt) so frame loss is visible in stats.
 * A corrupt frame, like a dropped one, becomes a content GAP that the position-anchored composite video
 * leaps across → desync; discarding early + counting makes it observable. Default ON; PTV_KEEP_CORRUPT=1
 * keeps corrupt packets (lets the decoder try to use them — the prior behavior). */
int     g_discardcorrupt = 1;
/* §7.5a DELIVERY ALIGNMENT (P1) — the post-encode A/V wire-alignment gate. The NVENC video
 * encoder holds a frame ~1s (B-frames + CBR bufsize + GPU) while the audio/copied-AC-3 encoder
 * is near-zero-latency, so audio reaches the muxer ~1s AHEAD of the video for the SAME content
 * → audio-ahead-of-video on the wire → the downstream sync_check (video_last − audio_last) trips
 * → restart (measured fleet-wide on the nvenc ladder; A0 = +0.85–0.9s, encoder-caused). This is
 * the fftools "sync queue" the greenfield mux dropped. The gate re-creates the interleave-wait for
 * the DENSE near-zero-latency streams (transcoded audio + copied AC-3/MP2): hold each until the
 * VIDEO encoder's emitted DTS has reached that packet's DTS, then release in lockstep. PTS are
 * NEVER modified — only WHEN a packet reaches the muxer. Sparse SCTE-35/subs BYPASS (their wire-
 * arrival lead is a feature). Default ON for LIVE single-input AND multiview (v0.9.12.1). The
 * wire skew equals the CURRENT video in-process hold: the interleaver orders by DTS but only
 * waits max_interleave_delta (200ms) for the late stream, so when video reaches the muxer
 * held back by frame_q occupancy + the HW encoder (~1s NVENC steady, several s during
 * post-stall catch-up on bursty slots), audio passes through and video lands out-of-order
 * behind it. cor-2's downstream sync_check measured D = video-audio = -0.6..-5.9s on ungated
 * mosaics and restart-looped them (|D|>2s => restart). PTV_NO_DELIVERY=1 kills the gate
 * everywhere (audio sent direct = byte-identical to v0.6.23); PTV_NO_DELIVERY_MV=1 keeps only
 * multiview ungated (pre-0.9.12.1 wire staging). Offline (file out) always bypasses. */
static int     g_delivery = 1;
static int     g_delivery_mv = 1;             /* v0.9.12.1: gate multiview too (PTV_NO_DELIVERY_MV reverts) */
/* §7.5b (1.0.1-pre12) SYMMETRIC delivery gate — the VIDEO side: hold EARLY VIDEO on the audio
 * DELIVERED-DTS high-water, closing the mirror skew the §7.5a gate cannot touch (a buffering -af
 * — the fleet loudnorm, ~3s analysis fill — delays audio in WALL time, so video leaves the mux
 * seconds of content AHEAD; AWE_Plus live: video start 1134.03 vs audio 1131.69). Model, deadlock
 * invariant and audio-death safety: see the §7.5b header in ptvencoder_gate.c. Single-input live
 * with gated audio only; PTV_NO_VDELIVERY=1 reverts to the pre-pre12 wire. */
static int     g_vdelivery = 1;
/* Muxed-packet stats counters. Written by N mux threads (6-rung ABR) -> atomic to avoid a
 * data race / lost updates in the bitrate=/size= stat line. Stats-only; not on any hot path. */
_Atomic int64_t g_muxed;
/* ffmpeg-style progress line (frame=/fps=/bitrate=/speed=); on unless -nostats. */
int     g_stats = 1;
static _Atomic int64_t g_muxed_bytes;
/* [PTV-CHAIN] data-driven A/V trace (diagnostic): latest SOURCE-CONTENT time (us, post-unwrap)
 * at the demux and at output emission, for video + primary audio. THREE-WAY split:
 * rawA-V (PRE-demux_unwrap, source-native) vs srcA-V (POST-unwrap) vs outA-V (output) →
 * separates source-inherent A/V drift (raw grows) from demux_unwrap per-stream rebase
 * divergence (unwrap_inj grows) from ptvencoder restamp (introduced). Coarse 10s, relaxed atomics. */
_Atomic int64_t g_ch_vsrc, g_ch_asrc, g_ch_vout_src, g_ch_aout_src;
_Atomic int64_t g_pic_lab[PTV_MAX_INPUT] = { [0 ... PTV_MAX_INPUT - 1] = INT64_MIN };   /* 2.4 T-670 (see ptvencoder.h) */
int64_t g_t_start_us, g_t_setup_us;           /* 2.0.0 [PTV-START] start-up timing (see ptvencoder.h) */
_Atomic int64_t g_t_live_us, g_t_dec_us;
_Atomic int64_t g_ch_vsrc_raw, g_ch_asrc_raw;   /* [PTV-CHAIN] PRE-unwrap raw source ts (us) */
/* v0.9.0 source-clock genlock: slave the single-input master output cadence to the recovered source
 * frame rate so the house clock stops drifting vs the channel (no growing output-slower lag), house_skew
 * → 0, and aresample is freed for honest A/V trim. The estimator (demux thread, post-unwrap video DTS vs
 * wall clock) publishes RateEstimator.src_rate_q20 = content-µs per wall-µs in Q20 (1<<20 == declared
 * nominal); the master pacer scales its per-tick wall span by it. g_genlock_ok is true only for
 * single-input live (the multiview compositor is unaffected). PTV_NO_GENLOCK reverts to byte-identical
 * free-run. */
int             g_genlock = 1;
int             g_genlock_ok;                  /* runtime: single-input live (set at setup) */
/* v0.9.15 CLOCK-FOLLOW: some real sources run their transport clock PERCENT-scale fast/slow
 * (NewsNation measured +12200ppm: a relay/playout fault the provider won't fix). The tight FLL
 * above correctly rejects that as insane for crystal-drift sensing (±300ppm guard), so a
 * PARALLEL coarse estimator (same unbiased sub-window rate, ±3% envelope, own outlier reject,
 * 60s lock) feeds the WUCR servo, which then FOLLOWS the verified offset beyond its ±0.6%
 * gentle zone (cap ±2%): output pacing (and PCR) run at the source's true rate — receivers
 * slave to PCR, buffers stay level, and aresample drops from churning hard-comps to a steady
 * soft ratio. Film-in-NTSC can never arm this (its DTS advance is realtime; the estimator
 * reads ~0). Single-input live only. PTV_NO_CLOCKFOLLOW reverts. */
int             g_clockfollow = 1;
/* WUCR (W0): PTV_WUCR enables the occupancy-recovered house rate ρ — a type-2 PI loop on frame_q
 * fill, ±150ppm HARD clamp (physical crystal bound → runaway structurally impossible), burst-freeze
 * on super-physical fill slope. W0 drives ONLY the video pacer (per_tick) and surfaces buf/rho in
 * -stats next to srcppm for the go/no-go (ρ flat where the DTS-vs-wall FLL ran away). The FLL still
 * runs (srcppm computed for comparison) but does not pace. Audio coupling to ρ is W1.
 * Genlock remains the fallback pacer. HouseRateState.rho_corr_ppm = the APPLIED correction (I+P),
 * one producer (master), all rungs apply it identically. */
int             g_wucr = 1;                   /* v0.9.10: DEFAULT ON (proven production posture); PTV_NO_WUCR reverts */
int             g_reprime = 1;                /* PTV_REPRIME: when a glue drains frame_q below half the BASE floor, slow the house HARD (≈0.77x)
                                                      * to refill fast → dups stop, house_skew stays bounded (the ±6% refill let it run to 7-15s overnight).
                                                      * Composes with WUCR (occupancy servo) + AVLOCK. v0.9.10: DEFAULT ON, rate-limited to one
                                                      * engagement per 5min (PTV_NO_REPRIME reverts). Engagement state lives in HouseRateState. */
/* v0.9.10 ADAPTIVE CUSHION (PTV_NO_ADAPTIVE reverts to a fixed preroll target). Two discrete frame_q
 * targets, no continuous wander: BASE = the resolved preroll (~1s) and RAISED = g_cushion_ms (~4s).
 * GROW: two starvation episodes (frame_q empty >=200ms) within 60min -> RAISED (one-off glitches never
 * grow it). Fill is LAZY: no house slow-down — the servo's gentle zone (+/-0.6% above the base floor)
 * lets natural source catch-up bursts fill the deeper target, so downstream delivery never jerks.
 * SHRINK: 6h with zero starvations -> back to BASE (drains at ppm scale; GPU frames free as it drains).
 * State is quantized + hysteretic (grow needs recurrence in 1h, shrink needs 6h silence) -> no
 * oscillation, no per-channel tuning; transitions log [PTV-CUSHION] and depth shows in -stats. */
int             g_adapt_cushion = 1;
/* 2.2.1 T-482 (owner 2026-11-14: GPU memory as lean as the ffmpeg CLI): the frame queues hold pictures AFTER the graph
 * (hwupload + scale_cuda = GPU pictures), one copy per rung, and the CUDA pools never give a picture back. Fleet-measured
 * (194 channels, r=0.99): VRAM = 315 MB + 12.2 MB x the deepest the queue has ever been — a stall + catch-up burst parked
 * 160 pictures there for good (std sync_stop_10: 6.4 s; cor-1 after 600 h: median 2.2 GB a channel vs 0.9 GB after 6 h).
 * The master publishes the setpoint + 8 ticks (in pictures) and the decoder waits while the master queue holds that
 * many: a backlog stays COMPRESSED in video_q (what a frame synchronizer does), nothing is dropped, every timing reading
 * that counts video_q + frame_q is unchanged. PTV_FQ_BP=0 reverts. */
_Atomic int     g_fq_bp_lim;
_Atomic int     g_fq_bp_wait;                 /* T-482: the decoder is waiting (video_q = backlog the servo counts) */
int             g_fq_bp = 1;
_Atomic int     g_frameq_depth;               /* DIAG: master video frame_q occupancy (frames), published each tick for the discontinuity logs */
_Atomic int64_t g_vdmg_wc;                       /* 2.0.0-pre9.4 (T-083): wall time of the last corrupt video packet/frame */
_Atomic int64_t g_vcorrupt_wc;                   /* 2.0.0 T-324: ... corrupt DATA only (no timeline step): the hold's clean rule */
_Atomic int64_t g_vcorrupt_n, g_hold_vcorrupt_n0;  /* 2.0.0 T-324: corrupt video events; the count when the hold began */
_Atomic int64_t g_fq0_tail_pts = AV_NOPTS_VALUE; /* 2.0.0-pre9.4 (T-083): pts of the newest frame pushed to the master frame_q */
/* v0.9.4 genlock GUARD (PTV_NO_GENLOCK_GUARD reverts to exact v0.9.x behavior). TruBLU-class jittery/
 * bursty sources alias the 3s FLL window → noisy sub-window rates that the loose ±1% gate folded in,
 * driving a slew-limited ±1000ppm limit cycle + an UNBOUNDED house_skew runaway (cor-1: 8.6→28s over
 * 16h; the audio is then padded to chase a clock that's running away → visible desync after hours).
 * Guard = (A) a hard ABSOLUTE bound on the applied rate (±g_gl_max_q20) so a fooled estimate can never
 * pace the house clock past a physical envelope, and (B) RELATIVE outlier rejection (skip a sub-window
 * whose rate deviates from the running estimate by > g_gl_reject_q20 — the burst-alias spikes). Clean
 * sources (Cinestar ±45ppm, AWE ±300ppm) sit inside both bounds → unaffected. */
int             g_genlock_guard = 1;
/* v0.9.2 logging cleanup — HONEST always-on aresample-work metric, latched by the audio drain and
 * read by the master video thread for the progress line (relaxed atomic, like the g_ch_* chain:
 * no lock, no clock read on the hot path).
 *   g_async_ppm  : aresample compensation RATE = d(out_span − content_span)/d(wall), ppm. + =
 *                  stretching/adding samples, − = compressing. ~0 = idle (genlock removed the
 *                  structural drift); a sustained sign = the resampler is doing net work. A rate,
 *                  so the slowly-varying house_skew DC term washes out (unlike the confounded
 *                  async_pad span).
 * (An egress emitted-PES A/V skew metric `emitA-V` was built here and REJECTED after wire-oracle
 *  validation: a +200ms injected content shift moved the oracle by +200ms but emitA-V by 0 — it is
 *  dominated by encoder B-frame reorder and blind to the content↔PTS mapping that IS lip-sync. So
 *  ptvencoder does NOT self-report lip-sync; it is measured externally by drift-continuous.py.) */
_Atomic int64_t g_async_ppm;
/* -stats_period: interval (us) between progress lines. Default 1s; raise for
 * production (e.g. -stats_period 10 -> every 10s) to keep logs quiet. */
int64_t g_stats_period_us = 1000000;
/* PTV_SLOW_US: inject N us of extra per-emitted-frame consumer cost, to model a
 * slow/blocking encoder on a box that has none. Stress knob, gated. */
int     g_slow;
/* PTV_SLOW_DEC_US (1.0.1-pre8): inject N us of extra per-video-packet DECODE cost — the
 * faithful stand-in for a slow/contended NVDEC (the #32 wedge entry: decode falls behind →
 * video_q fills → overflow policy engages). PTV_SLOW_US slows the OUTPUT thread, which the
 * frame_q drop-oldest decouples from video_q, so it cannot exercise the demux overflow path.
 * Optional PTV_SLOW_DEC_FROM_S / PTV_SLOW_DEC_FOR_S window the slowdown (seconds since
 * process start) so a mid-run consumer-slowdown + release is reproducible without signals.
 * Stress knob, gated; default off. */
static int     g_slow_dec;
static int64_t g_slow_dec_on_us, g_slow_dec_off_us;   /* absolute monotonic window; off=0 → forever */
/* ==== 1.0.1-pre8 — the #32 WEDGE fixes (live-proven mechanism, cor-3 2026-07-15): slow NVDEC
 * (mass-restart GPU contention) → video_q fills to cap → the demux TAIL-DROPPED arriving video
 * PER-PACKET, MID-GOP (~70%) → the decoder received GOP fragments and ran at ~11% of realtime →
 * the queue never drained → the drop policy fragmented its own input FOREVER on a clean wire.
 * Self-sustaining; also entered MID-RUN whenever the consumer fell behind long enough. ==== */
/* (a) GOP-COHERENT VIDEO OVERFLOW (QSHED): when video_q must shed load, never drop random tail
 * packets. The decoder head-sheds WHOLE GOPs (oldest first — drop from the head to the next
 * keyframe, which then decodes) on the demux's overflow request, and the demux tail-drops the
 * arriving stream to the next IDR while full — so the decoder ALWAYS receives contiguous,
 * decodable GOPs and runs at full speed the instant it can consume: the fragmentation feedback
 * loop is structurally impossible. Audio overflow sheds whole frames OLDEST-first (frames are
 * independent; keeping the freshest drains latency instead of pinning it). PTV_NO_QSHED reverts. */
int     g_qshed = 1;
/* (b) RATCHET RELEASE ON STARVATION: a starved frame_q (≤2 frames for ≥5s) with an ARMED BANK
 * while input IS flowing is a contradiction — holding gate latency for a buffer that is empty.
 * Release the bank + delivery caps immediately (BANK_RELEASE) instead of the 6h decay; the
 * retained latency then drains via the normal catch-up path (blocking push disarms). Normal
 * deep-bank operation (bursty delivery, buffers full or input absent) is untouched — banks
 * exist for that. PTV_NO_RATCHREL reverts. */
int     g_ratchrel = 1;
/* (c) SELF-HEAL RE-PRIME BACKSTOP: sustained frame_q starvation (≥30s) while input IS flowing
 * means the decode path is wedged on stale/undecodable backlog — the decoder flushes video_q +
 * its own state and resumes at the next IDR (what a supervisor restart achieves, in-process).
 * Rate-limited to one attempt per 5min; loudly logged [PTV-SELFHEAL]. PTV_NO_SELFHEAL reverts. */
int     g_selfheal = 1;
_Atomic int     g_selfheal_req;
_Atomic int64_t g_v_arrive_wc;
int             g_src_watch;                       /* 2.0.0-pre3: see ptvencoder.h */
atomic_int      g_decl_state;                      /* 2.3 T-543: see ptvencoder.h */
int             g_decl_on;                         /* 2.3 T-543: -audio_langs given */
int64_t         g_stall_min_us  = 3000000;
int             g_hold_black    = 0;          /* 2.0.0-pre6: -hold black (default freeze) */
int64_t         g_freeze_max_us = 5000000;    /* 2.0.0-pre6: -freeze_max (0 = inf); pre9.1: 30 s -> 5 s */
int64_t         g_fallback_rebind_us = 0;     /* 2.0.0-pre7: -fallback_rebind (0 = off) */
int64_t         g_lost_after_us = 30000000;
_Atomic int     g_src_state;
_Atomic int64_t g_src_hold_start;
_Atomic int     g_standby;               /* 2.4.1 T-506: see ptvencoder.h */
_Atomic int64_t g_join_src_us = AV_NOPTS_VALUE;
_Atomic int64_t g_join_src_per;
int             g_standby_start;
_Atomic int64_t g_src_vread_wc;
_Atomic int64_t g_src_aread_wc;   /* 2.0.0-pre9.8 (T-076): last transcoded-audio packet read (single input) */
int             g_src_hold_act;
_Atomic int64_t g_src_rejoin_wall;
_Atomic int64_t g_src_fresh_wc;          /* 2.0.0-pre6: wall us of the master's last FRESH frame */
_Atomic int64_t g_afill_us[PTV_MAX_AUDIO];   /* 2.0.0-pre8: afill= */
_Atomic int g_ahold_on[PTV_MAX_AUDIO];       /* 2.3 T-640: the track's hold fill is open (nothing real since) */
_Atomic int     g_rj_cls_seq, g_rj_cls;      /* 2.0.0-pre8.1 */
_Atomic int64_t g_src_jump_wc;
_Atomic int64_t g_cfill_us[PTV_MAX_PASS];
_Atomic int     g_cfill_idx[PTV_MAX_PASS];
_Atomic int     g_src_icb_armed;
/* 1.0.1-pre17: sibling-slate mask (bit k = input slot k black-slated; compositor writes,
 * rscorr_event_active reads) — no mv corrector engagement while any slot is slated. */
_Atomic int     g_mv_slate_mask;
_Atomic int64_t g_mv_house_us;   /* 2.0.2 T-386 */
/* (d) SELF-MADE-GAP LOG HONESTY: every self-inflicted queue drop (video head/tail shed, audio
 * drop-oldest) stamps these; AGLUE/ASTEP lines within 5s carry " [self: N pkts shed]" so our
 * own drops are never again misread as source burstiness. */
_Atomic int64_t g_shed_wall;
_Atomic int64_t g_shed_cnt;
/* ==== 1.0.1-pre10 (7h) — BIRTH-ARMED CHURN: mode release + consumption rate-shape. Phase-A
 * localization (pre10 verdicts): the live ~6s QSHED full-cycle churn is a capacity-deficit
 * limit cycle whose armed states release either never (g_delivery_maxq) or only on conditions
 * the churn itself makes unreachable (cushion tier: 6h of ZERO starvation — every cycle resets
 * the clock), and whose post-shed catch-up decode runs UNGOVERNED (measured p95 2.2x realtime
 * bursts; N co-located instances burst-feed a shared device in phase). ==== */
/* (e) CUSHION RELEASE ON STARVATION-CONTRADICTION: the tier that armed at birth (2 starvation
 * episodes in 60min — birth under contention trips it in ~6s) raises the frame_q target
 * 59->152 and the gate caps +2.5s, and its only release is 6h with zero starvation episodes —
 * unreachable while churning, so in production it pins the frame pool + NVENC registration
 * set at maximum forever. Symmetric with pre8's BANK_RELEASE: when the starvation
 * contradiction (frame_q <=2 with input FLOWING) has held >=60s and the tier is raised,
 * step it back to base + restore the grown gate caps (CUSHION_RELEASE). Never fires when
 * input is NOT flowing (a genuine stall/outage keeps its cushion). PTV_NO_CUSHREL reverts. */
int     g_cushrel = 1;
/* (f) GOVERNED CATCH-UP: the decode->frame_q submission path has no rate governance — after
 * every shed/heal/starvation dip it runs at device max (frame_q pushes are drop-oldest
 * NONBLOCK in live, so backpressure vanishes exactly when it matters). Cap deficit-recovery
 * decode at 1.25x realtime (per-frame budget = 4/5 of the master tick — the same currency
 * WUCR governs the emit side with). Engaged ONLY while a self-shed/heal happened within the
 * last 10min AND video_q holds >1s of backlog: normal steady-state decode (1.0x by supply)
 * and clean channels (g_shed_wall never stamped) are structurally untouched.
 * PTV_NO_CATCHGOV reverts. */
int     g_catchgov = 1;
/* 1.0.1-pre13 governor observability (Newsmax2 live defect, 2026-07-16 cor-3): the wedge —
 * dec=6.6/s on a clean 59.94pps wire, vq pinned 725-784, dup 45/s, kill-switch A/B instant
 * 60/s — was undiagnosable from logs because the DIAG t= line carried no gpps/engagement.
 * Single-input decode publishes; the master DIAG t= line prints gpps=meas/decl gov=. */
_Atomic int     g_gov_gpps;
_Atomic int     g_gov_decl;
_Atomic int     g_gov_on;
_Atomic int64_t g_gov_slip;
/* (g) PHASE JITTER: deterministic per-PID +/-20% jitter on the shed/heal cycle timings (the
 * head-shed depth-gate margin + the SELFHEAL 5min re-fire) so N co-located instances cannot
 * phase-lock their ~6s burst cycles on one shared device. 1000 = no jitter (PTV_NO_PHASEJIT). */
int     g_jit_milli = 1000;
/* (h) SUSTAINED-DEFICIT DEGRADED MODE (opt-in, PTV_DEGRADED=1 — the cor-3 experiment lever;
 * the local repro cannot prove the production self-sustainment it targets): after >=3min of
 * persistent QSHED full-cycles the demux flushes the stale backlog and goes DEMAND-DRIVEN:
 * an arriving GOP is admitted only when video_q <= ~1s (the queue depth IS the throughput
 * measurement) so consumption <= capacity, video_q stops cap-cycling, and retained latency
 * self-scales with the deficit instead of accumulating (fixture-measured: modulus-K
 * admission held 60s of decode-time depth and audio, A/V-locked to it, died at the demux
 * door; demand admission keeps the delay in the ~15s class the defaults churn already
 * proves audio rides). Releases after 60s of demonstrated decode headroom. Default OFF —
 * a no-op (byte-identical) when the env is unset. */
int     g_degraded = 0;
/* 1.0.1-pre9 (7g) — PASSIVE residual lip-sync sensor (component 1 of the residual-sync
 * supervisor; full model at the RsyncSense declaration in ptvencoder.h). Writers: master
 * output thread (m_v), audio threads (m_a), demux thread (E ledgers). Readers: the stats
 * line (`lipsync=`) + [PTV-RSYNC] DIAG — NOTHING ELSE (no actuation; the corrector is a
 * later round, gated on a live sensor-vs-oracle soak). PTV_RSYNC_SENSE=0 disables. */
int        g_rsync_sense = 1;
RsyncSense g_rsx;
/* 1.0.1-pre14 — residual-sync CORRECTOR (component 2; analysis/ptvencoder-corrector-design.md).
 * The actuation half: a per-track, dwell-gated, slew-clamped (2ms/s) resampler steer on the
 * certified pre9/pre11 sensor, injected at the graph door on the steer bus (§5). DEFAULT ON
 * (owner-directed 2026-07-17: every channel runs it, parked and byte-inert when healthy);
 * PTV_NO_RSYNC_CORR=1 is the permanent kill switch; sensor off implies corrector off. State
 * machine + control law live in ptvencoder_audio.c (rscorr_*); the stats line prints corr= and
 * the master output thread runs the stale-track disarm watchdog (ptvencoder_clock.c). */
int     g_rsync_corr      = 1;
int64_t g_rscorr_engage_us = 40000;      /* §4.2: engage dead band. 2.0.2-pre3: 80 → 40 ms (owner 2026-10-17, T-391):
                                          * 80 left steady 46-75 ms residuals uncorrected (4 of 245 fleet channels)
                                          * vs GOALS #2 ±25 ms; 40 keeps 20 ms between engage and the 20 ms park */
int64_t g_rscorr_dwell_us  = 300000000;  /* §4.3: 5min stable dwell */
int64_t g_rscorr_quiet_us  = 180000000;  /* §4.4: 3min trailing event-free window */
int64_t g_rscorr_slew_us_s = 2000;       /* §4: 2ms/s slew clamp (1/5 of pre3's TRACK clamp) */
_Atomic int64_t g_corr_pub[PTV_MAX_AUDIO];
_Atomic int     g_corr_state_pub[PTV_MAX_AUDIO];
_Atomic int64_t g_conv_pub[PTV_MAX_AUDIO];       /* 1.0.1-pre23 rr23: cumulative folded label motion (us);
                                                  * nonzero => the stats line grows a conv= token — on a
                                                  * fold/park channel the lipsync=/async= stats include the
                                                  * folded label divergence BY DESIGN (read the wire +
                                                  * [PTV-CONV] lines); conv= quantifies it for monitors. */
_Atomic int64_t g_conv_park_pub[PTV_MAX_AUDIO];  /* rr23: seam_park_until (wall us; 0/past = not parked) —
                                                  * the builder derives the P suffix by timestamp so the
                                                  * display can never show a stale park. */
_Atomic int     g_corr_disarm_req[PTV_MAX_AUDIO];
_Atomic int64_t g_mux_sent_wc[PTV_MAX_RUNG];
/* 1.0.1-pre15 — glue classification #33 (analysis/ptvencoder-33-glue-classification.md).
 * One revert switch for the whole classifier: PTV_NO_GLUECLASS=1 restores pre14 WIRE
 * behavior wholesale (§2.2 pad-cancel + tripwire, §2.3 refuse, §2.5 gap-verdict propagation,
 * late pair-expect matching, and the §3 fill owner) — NOT full log parity: the DUKF
 * resume/escape promotion and the (c) acorrupt counter/[PTV-ADISC]/acor= observability stay
 * UNCONDITIONAL (owner-sanctioned, byte-inert; rr15 F7). The §3 silence-fill is additionally
 * OPT-IN (PTV_NBS_FILL=1 — owner call 2026-07-18: observability first fleet-wide, fill
 * second; NBS phases are currently restart-cured, not silent-failing). */
int     g_glueclass = 1;
int     g_nbs_fill  = 0;
int     g_hold_fill = 1;                       /* 2.0.0-pre6: audio fill during a source hold (default-on, D24) */
int     g_copy_gapfill = 1;                    /* 2.0.0-pre9.4 (T-083): copied AC-3 gap fill / overlap drop */
int     g_glue_htol = 5;                       /* §2.3 |H−1| tolerance, % (fixture-tuned, G4) */
int64_t g_nbs_quantum_us = 100000;             /* fill quantum: 100ms of silence per sentinel */
int64_t g_born_silent_us = 3000000;            /* 2.2.1 T-470: a planned track never decoded after this much video flow is
                                                * born silent (PTV_BORN_SILENT_MS, 0 = off) */
_Atomic int64_t g_acorrupt;
_Atomic int64_t g_adamage_wc[PTV_MAX_AUDIO];   /* 2.0.0-pre9.3 (T-080 A2) */
_Atomic int64_t g_rl_step_us[PTV_MAX_AUDIO], g_rl_wc[PTV_MAX_AUDIO], g_rl_seq[PTV_MAX_AUDIO], g_rl_undone[PTV_MAX_AUDIO];   /* 2.0.1 T-087 */
_Atomic int64_t g_rl_twice[PTV_MAX_AUDIO], g_rl_judged[PTV_MAX_AUDIO];   /* 2.4 T-663 */
_Atomic int64_t g_rl_force_us[PTV_MAX_AUDIO];   /* 2.2.1 rc8: per global track, erases known to be relabels (the audio thread folds them into rl_neutral_us) */
_Atomic int64_t g_mv_vdmg_wc[PTV_MAX_INPUT];   /* T-350 */
_Atomic int64_t g_adec_frame_wc[PTV_MAX_AUDIO];
_Atomic int64_t g_pad_pub_step[PTV_MAX_AUDIO];
_Atomic int64_t g_pad_pub_wc[PTV_MAX_AUDIO];
_Atomic int64_t g_reopen_wc[PTV_MAX_INPUT];         /* 1.0.1-pre20 rider (a): per-input demux-reopen stamp (ASTAMP carry inval) */
int64_t g_t_us = 0;                                 /* 1.0.1-pre20 rider (b): -t output-media-time bound (0 = none) */
_Atomic int g_t_stop;                               /* set by the cadence owner at -t; demux threads treat it as EOF */
/* 1.0.1-pre18 #51a — corrector hs-tick event filter (AWE dwell starvation, live 2026-07-19):
 * a ±1-video-tick house_skew step is pulldown/decim cadence noise, not a lineage event —
 * it must neither reset the dwell nor count toward the storm (rscorr_event_edge).
 * PTV_NO_HSTICK_FILTER=1 reverts to counting every cumulative-50ms hs move. */
int     g_hstick_filter = 1;
/* 1.0.1-pre18 #51b — corrector anti-starvation ceiling (legacy-0007 PLL_HARD_CEILING/
 * PLL_STUCK lineage): R large + flat for ≥ the ceiling with the dwell never completing
 * (event resets + storm holdoffs included) → ENGAGE anyway, one WARNING. Flatness is
 * load-bearing (churning R never ceiling-engages); sensor-invalid/delivery-dead still
 * block. PTV_NO_RSCORR_CEIL=1 reverts; PTV_RSCORR_CEIL_MIN (minutes, default 15) tunes. */
int     g_rscorr_ceil = 1;
int64_t g_rscorr_ceil_us = 900000000;
int     g_vresize = 1;       /* T-406: a lasting source size change is scaled to the graph input in-process (no exit 4); PTV_NO_VRESIZE=1 reverts */
int     g_ceil_ledger = 1;   /* 2.0.2: ceiling flatness on the ledger part of R (ev − ea); PTV_NO_CEIL_LEDGER=1 reverts */
/* 1.0.1-pre18 — per-stream delivery watermarks (pre17 (B) KNOWN OPEN, owner-approved; owner
 * mandate: af-independent transport on single input AND mv): the §7.5b video hold keys on
 * the SLOWEST currently-LIVE gated audio stream's delivered watermark, staleness-excluded
 * (>2s silent = out), instead of the least-delayed aggregate high-water. Mixed rungs
 * (loudnorm AAC + copied AC-3) stop depending on latency coincidence.
 * PTV_NO_PERSTREAM_WM=1 reverts to the aggregate key. */
int     g_perstream_wm = 1;
/* 1.0.1-pre20 REBUILD RE-ANCHOR (default ON): at [PTV-AFMT] rebuild completion the track's
 * audio base is re-derived birth-equivalent from the current house mapping instead of
 * carrying pre-rebuild state (see the AudioState.reanch_* comment in ptvencoder.h).
 * PTV_NO_REBUILD_REANCHOR=1 reverts to the pre19.1 carried-base posture. */
int     g_rebuild_reanchor = 1;
/* EIA-608 -> DVB-teletext closed-caption extraction. OPT-IN per output (-cc_extract, with
 * -cc_lang for the G0 national subset + stream language); PTV_NO_CC=1 is the runtime kill
 * switch that keeps the whole path inert even when the CLI asks for it. Without
 * -cc_extract nothing is allocated, no stream is created and no packet is produced — the
 * output is byte-identical to a build without this feature. */
int     g_aenc_share = 1;   /* share one audio encoder between rungs with identical settings */
int     g_cc = 1;
/* atomic because the "emitter thread create failed" path clears it AFTER the output threads
 * (which read it for the stats line) are already running */
_Atomic int g_cc_on;
_Atomic int64_t g_cc_real;
static int g_data_refused;   /* a data copy was refused (whitelist, 1.2.1-pre1): keeps the
                             * "passthrough N stream(s)" narration printed even when the
                             * EIT was the ONLY data stream (n_pass == 0) */
_Atomic int64_t g_cc_a53, g_cc_caps, g_cc_erase, g_cc_keep, g_cc_err, g_cc_dropped,
                g_cc_bump, g_cc_reset;
_Atomic int64_t g_cc_caps_in[PTV_MAX_INPUT], g_cc_a53_in[PTV_MAX_INPUT];
_Atomic int64_t g_cc_eskip;   /* distinct clears deferred by the minimum-display rule */
_Atomic int64_t g_cc_elate;   /* of those, the ones the encoder actually put on the wire */
_Atomic int64_t g_cc_mrect;   /* cc_dec subtitles carrying MORE THAN ONE screen (all processed) */
_Atomic int64_t g_cc_mux;     /* teletext pkts the mux backward-dts guard dropped (wire truth
                               * past the encoder: caps= counts what we handed the muxer, this
                               * counts what the muxer refused) */
/* PTV_LOG_TS=1: prefix every log line with a local wall-clock timestamp
 * [YYYY-MM-DD HH:MM:SS.mmm], so production logs are self-dated natively
 * (replaces piping through `ts`). Wraps libav's line formatter; serialized so
 * lines from the demux/decode/encode/mux threads don't interleave.
 * 2.0.0: identical consecutive lines collapse to "Last message repeated N times", as the stock
 * callback does with AV_LOG_SKIP_REPEATED (this wrapper had bypassed it). */
static pthread_mutex_t g_log_mtx = PTHREAD_MUTEX_INITIALIZER;
static void ptv_log_ts_stamp(void)
{
    int64_t now = av_gettime();
    time_t s = (time_t)(now / 1000000);
    struct tm tm; char d[24];
    localtime_r(&s, &tm);
    strftime(d, sizeof d, "%Y-%m-%d %H:%M:%S", &tm);
    fprintf(stderr, "[%s.%03d] ", d, (int)((now % 1000000) / 1000));
}
static void ptv_log_ts_callback(void *avcl, int level, const char *fmt, va_list vl)
{
    static int print_prefix = 1, at_line_start = 1, repeats;
    static char prev[8192];
    char buf[8192];                 /* 2.2.1 T-486: was 2048 — a longer call (the legend chunks, 4.9 KB) lost its tail and
                                     * its newline, gluing the next line on without its stamp */
    int n, start;

    if (level > av_log_get_level())
        return;
    pthread_mutex_lock(&g_log_mtx);
    av_log_format_line2(avcl, level, fmt, vl, buf, sizeof buf, &print_prefix);
    n = (int)strlen(buf);
    if (at_line_start && print_prefix && n && !strcmp(buf, prev)) {   /* a whole line, same as the last */
        repeats++;
        pthread_mutex_unlock(&g_log_mtx);
        return;
    }
    if (repeats && at_line_start) {
        ptv_log_ts_stamp();
        fprintf(stderr, "    Last message repeated %d times\n", repeats);
    }
    repeats = 0;
    if (at_line_start && print_prefix)
        av_strlcpy(prev, buf, sizeof prev);
    else
        prev[0] = 0;
    for (start = 0; start < n; ) {
        const char *nl = memchr(buf + start, '\n', n - start);
        int end = nl ? (int)(nl - buf) + 1 : n;
        if (at_line_start) {
            ptv_log_ts_stamp();
            at_line_start = 0;
        }
        fwrite(buf + start, 1, (size_t)(end - start), stderr);
        if (nl) at_line_start = 1;
        start = end;
    }
    pthread_mutex_unlock(&g_log_mtx);
}


/* Free function for AVThreadMessageQueue elements (AVPacket* / AVFrame*; a NULL
 * element is an end-of-stream marker on mux_q). */
static void free_pkt_msg(void *msg)   { av_packet_free(msg); }
static void free_frame_msg(void *msg) { av_frame_free(msg); }

/* ---- video: decode (free-run) + output (master clock, sample-and-hold) ---- */


void vring_put(VOutRing *r, int64_t src_us, int64_t out_us)
{
    pthread_mutex_lock(&r->lock);
    int i = (int)(r->n % PTV_VRING);
    r->src[i] = src_us; r->out[i] = out_us; r->n++;
    pthread_mutex_unlock(&r->lock);
}

/* 2.0.0 T-342: ptv_vmap_lookup's contract on a multiview slot's ring (the slot's displayed content -> mosaic output
 * time): 1 = the cell has shown content at or after c_us (*out_us = c_us on the timeline of the first such frame,
 * *gap_us = how far past c_us it lies), 0 = not yet (or only the newest frame: wait for one more), -1 = c_us is older
 * than everything held by > 1 s. pic_us (T-687, or NULL): where what belongs to a picture goes: with its own, or with the first
 * shown after it if the slot skipped that one (a source faster than the mosaic) — *out_us counted back from there puts it on
 * the picture before (25p in 29.97: -40 ms) */
int vring_shown(VOutRing *r, int64_t c_us, int64_t *out_us, int64_t *gap_us, int64_t *pic_us)
{
    int64_t cnt, k;
    int hit = -1, newest, ret;
    pthread_mutex_lock(&r->lock);
    cnt = r->n < PTV_VRING ? r->n : PTV_VRING;
    newest = (int)((r->n + PTV_VRING - 1) % PTV_VRING);
    for (k = 0; k < cnt; k++) {                 /* newest -> oldest: the oldest entry still >= c_us */
        int i = (int)((r->n - 1 - k) % PTV_VRING);
        if (r->src[i] < c_us)
            break;
        hit = i;
    }
    if (hit < 0 || hit == newest)
        ret = 0;
    else if (k == cnt && r->src[hit] - c_us > 1000000)
        ret = -1;
    else {
        *out_us = r->out[hit] - (r->src[hit] - c_us);
        if (pic_us) {
            int p = (int)((r->n - 1 - k) % PTV_VRING);
            *pic_us = k == cnt ? *out_us : c_us - r->src[p] < r->src[hit] - c_us ?
                      FFMIN(r->out[p] + c_us - r->src[p], r->out[hit]) : r->out[hit];
        }
        *gap_us = r->src[hit] - c_us;
        ret = 1;
    }
    pthread_mutex_unlock(&r->lock);
    return ret;
}

/* nearest-by-content lookup: of all kept entries, return the out_v and matched src of the one
 * whose src is closest to want_src. 0 = found (ring non-empty), -1 = empty (or, 2.0.0 T-089, no
 * pairing: see below). */
int vring_lookup(VOutRing *r, int64_t want_src, int64_t out_hint, int64_t *out_v, int64_t *matched_src)
{
    int64_t best = INT64_MAX, bo = 0, bs = 0, lo = INT64_MAX, bt = INT64_MAX;
    int found = 0, cnt, i, near = 0;
    pthread_mutex_lock(&r->lock);
    cnt = r->n < PTV_VRING ? (int)r->n : PTV_VRING;
    for (i = 0; i < cnt; i++) {
        int idx = (int)((r->n - 1 - i) % PTV_VRING);
        int64_t d = r->src[idx] - want_src; if (d < 0) d = -d;
        /* 2.2.1 T-486: after a backward clock step the ring holds the same labels twice (the old timeline's pictures
         * and the new ones). Of the entries whose label matches (within 60 ms), the one shown nearest the audio's own
         * output time is its picture — nearest-by-label alone paired an old-domain picture 11.7 s back (vt-vfgap: the
         * sync check read -11680 ms with lipsync=+1 ms and the content in sync; under 5 s it would have STEPPED) */
        if (out_hint != AV_NOPTS_VALUE && d <= 60000) {
            int64_t t = r->out[idx] - out_hint; if (t < 0) t = -t;
            if (!near || t < bt) { bt = t; bo = r->out[idx]; bs = r->src[idx]; found = near = 1; }
        } else if (!near && d < best) { best = d; bo = r->out[idx]; bs = r->src[idx]; found = 1; }
        if (r->src[idx] < lo) lo = r->src[idx];
    }
    /* 2.0.0 T-089: for 10 s after a multiview slot's ring restarted on a new content segment, audio
     * content more than 1 s older than the whole segment has no video to pair with — it is the silence
     * that bridged the outage, drained in a burst. Extrapolating it read −0.8 s and the PLL dropped
     * 639 ms of real audio right after the return (audio ~150 ms early for a minute). */
    if (found && r->seg_wc && want_src < lo - 1000000 && av_gettime_relative() - r->seg_wc < 10000000)
        found = 0;
    /* 2.2.1 T-486: right after a backward step the audio's label may not have been shown yet on the new timeline — the
     * only match is the old timeline's picture, shown seconds away (vt-vfgap: one -11680 ms reading, then 0 ms). A
     * picture shown more than 5 s (the sync check's cap) from the sound is not its picture: no pairing for this frame */
    if (found && out_hint != AV_NOPTS_VALUE && (bo - out_hint > 5000000 || out_hint - bo > 5000000))
        found = 0;
    pthread_mutex_unlock(&r->lock);
    if (found) { *out_v = bo; *matched_src = bs; }
    return found ? 0 : -1;
}

/* Build the optional video filter graph: buffer -> [deint][,scale] -> buffersink.
 * CPU backend: bwdif + scale + format=yuv420p. CUDA backend: hwupload_cuda +
 * bwdif_cuda + scale_cuda (output stays on GPU, fed straight to NVENC).
 * On success sets v->filtering and returns the output w/h/pixfmt (+ hw_frames_ctx
 * for the CUDA path) so the encoder can be configured to match. */
static int build_video_filter(DecodeCtx *d, AVCodecContext *vdec, AVRational tb,
                              const char *vf, int do_deint, int sw, int sh, int hw_cuda,
                              AVBufferRef *hw_device,
                              int *out_w, int *out_h, int *out_pixfmt,
                              AVBufferRef **out_hwfr)
{
    char args[256], desc[256];
    const char *chain;
    const AVFilter *bsrc  = avfilter_get_by_name("buffer");
    const AVFilter *bsink = avfilter_get_by_name("buffersink");
    AVFilterInOut *ins = avfilter_inout_alloc(), *outs = avfilter_inout_alloc();
    AVRational sar = vdec->sample_aspect_ratio.num ? vdec->sample_aspect_ratio : (AVRational){1, 1};
    int ret;

    if (!bsrc || !bsink || !ins || !outs) { ret = AVERROR(ENOMEM); goto end; }
    d->fg = avfilter_graph_alloc();
    if (!d->fg) { ret = AVERROR(ENOMEM); goto end; }

    snprintf(args, sizeof(args),
             "video_size=%dx%d:pix_fmt=%d:time_base=%d/%d:pixel_aspect=%d/%d",
             vdec->width, vdec->height, vdec->pix_fmt, tb.num, tb.den, sar.num, sar.den);
    if ((ret = avfilter_graph_create_filter(&d->fsrc, bsrc, "in", args, NULL, d->fg)) < 0) goto end;
    if ((ret = avfilter_graph_create_filter(&d->fsink[0], bsink, "out", NULL, NULL, d->fg)) < 0) goto end;

    if (vf) {
        chain = vf;                                  /* raw ffmpeg-dialect chain */
    } else {                                         /* convenience flags -> chain */
        char *p = desc; int rem = sizeof(desc), n = 0;
#define APPEND(...) do { int k = snprintf(p, rem, "%s", n++ ? "," : ""); p += k; rem -= k; \
                         k = snprintf(p, rem, __VA_ARGS__); p += k; rem -= k; } while (0)
        if (hw_cuda) {
            APPEND("hwupload_cuda");
            if (do_deint) APPEND("bwdif_cuda=mode=send_frame");   /* non-doubling, match -r (like CPU --deint) */
            if (sw > 0)   APPEND("scale_cuda=%d:%d", sw, sh);
        } else {
            if (do_deint) APPEND("bwdif=mode=send_frame:deint=all");
            if (sw > 0)   APPEND("scale=%d:%d:flags=bicubic", sw, sh);
            APPEND("format=yuv420p");
        }
#undef APPEND
        chain = desc;
    }

    /* outputs = the buffer src feeding the parsed chain; inputs = the sink it feeds */
    outs->name = av_strdup("in");  outs->filter_ctx = d->fsrc;     outs->pad_idx = 0; outs->next = NULL;
    ins->name  = av_strdup("out"); ins->filter_ctx  = d->fsink[0]; ins->pad_idx  = 0; ins->next  = NULL;
    if ((ret = avfilter_graph_parse_ptr(d->fg, chain, &ins, &outs, NULL)) < 0) goto end;

    if (hw_cuda && hw_device)
        for (unsigned i = 0; i < d->fg->nb_filters; i++)
            d->fg->filters[i]->hw_device_ctx = av_buffer_ref(hw_device);

    if ((ret = avfilter_graph_config(d->fg, NULL)) < 0) goto end;

    *out_w      = av_buffersink_get_w(d->fsink[0]);
    *out_h      = av_buffersink_get_h(d->fsink[0]);
    *out_pixfmt = av_buffersink_get_format(d->fsink[0]);
    if (out_hwfr) {
        AVBufferRef *hf = av_buffersink_get_hw_frames_ctx(d->fsink[0]);
        *out_hwfr = hf ? av_buffer_ref(hf) : NULL;
    }
    av_log(NULL, AV_LOG_INFO, "ptvencoder: filter [%s] -> %dx%d\n", chain, *out_w, *out_h);
    d->filtering = 1;
    ret = 0;
end:
    avfilter_inout_free(&ins);
    avfilter_inout_free(&outs);
    return ret;
}

/* Build a SHARED filter_complex graph: N video buffersrcs (one per input, bound
 * to the graph's `[k:v]` labels) -> the user graph (single-input ABR split, or a
 * multiview xstack/hstack/overlay mosaic + split) -> N buffersinks (one per rung
 * label). Mirrors ffmpeg's -filter_complex. n_inputs==1 is the single-input
 * ladder (unchanged); n_inputs>1 is multiview, fed by the compositor.
 *
 * vdecs[k] supplies input k's width/height/pix_fmt/sar; src_tb is the time_base
 * stamped on every buffersrc (single-input: the source stream tb, frames carry
 * source pts; multiview: 1/out_fps, the compositor stamps pts = house tick).
 * labels[i] is rung i's bare output label; sinks[i] receives that branch. */
static int build_filter_complex(const char *graph_str, AVCodecContext **vdecs,
                                int n_inputs, AVRational src_tb, AVBufferRef *hw_device,
                                const char *const *labels, int n_labels,
                                AVFilterGraph **out_fg, AVFilterContext **srcs,
                                AVFilterContext **sinks)
{
    char args[256], name[16];
    AVFilterGraph        *fg    = avfilter_graph_alloc();
    AVFilterGraphSegment *seg   = NULL;
    const AVFilter       *bsrc  = avfilter_get_by_name("buffer");
    const AVFilter       *bsink = avfilter_get_by_name("buffersink");
    AVFilterInOut        *gin = NULL, *gout = NULL, *io;
    int ret, i, k, linked = 0;

    if (!fg || !bsrc || !bsink) { ret = AVERROR(ENOMEM); goto fail; }

    /* Build via the segment API so the hw device is assigned to every filter
     * BEFORE it is initialised. Plain `hwupload` (unlike `hwupload_cuda`)
     * hard-requires avctx->hw_device_ctx in its init(); a one-shot
     * avfilter_graph_parse2() inits filters during the parse, too early to set
     * it. Sequence: parse -> create_filters -> SET DEVICE -> apply_opts -> init
     * -> link. After link, gin = the unconnected inputs ([k:v]) and gout = the
     * unconnected outputs (each rung label), wired to our buffersrcs / sinks. */
    if ((ret = avfilter_graph_segment_parse(fg, graph_str, 0, &seg)) < 0) {
        av_log(NULL, AV_LOG_ERROR, "filter_complex parse: %s\n", av_err2str(ret)); goto fail;
    }
    if ((ret = avfilter_graph_segment_create_filters(seg, 0)) < 0) {
        av_log(NULL, AV_LOG_ERROR, "filter_complex create: %s\n", av_err2str(ret)); goto fail;
    }
    if (hw_device)                                   /* must precede init() (hwupload) */
        for (unsigned f = 0; f < fg->nb_filters; f++)
            fg->filters[f]->hw_device_ctx = av_buffer_ref(hw_device);
    if ((ret = avfilter_graph_segment_apply_opts(seg, 0)) < 0) {
        av_log(NULL, AV_LOG_ERROR, "filter_complex opts: %s\n", av_err2str(ret)); goto fail;
    }
    if ((ret = avfilter_graph_segment_init(seg, 0)) < 0) {
        av_log(NULL, AV_LOG_ERROR, "filter_complex init: %s\n", av_err2str(ret)); goto fail;
    }
    if ((ret = avfilter_graph_segment_link(seg, 0, &gin, &gout)) < 0) {
        av_log(NULL, AV_LOG_ERROR, "filter_complex link: %s\n", av_err2str(ret)); goto fail;
    }

    /* one buffersrc per input, params from that input's decoder */
    for (k = 0; k < n_inputs; k++) {
        AVRational sar = vdecs[k]->sample_aspect_ratio.num ? vdecs[k]->sample_aspect_ratio : (AVRational){1, 1};
        snprintf(name, sizeof name, "in%d", k);
        snprintf(args, sizeof args,
                 "video_size=%dx%d:pix_fmt=%d:time_base=%d/%d:pixel_aspect=%d/%d",
                 vdecs[k]->width, vdecs[k]->height, vdecs[k]->pix_fmt, src_tb.num, src_tb.den, sar.num, sar.den);
        if ((ret = avfilter_graph_create_filter(&srcs[k], bsrc, name, args, NULL, fg)) < 0) goto fail;
    }
    /* link each unconnected graph input [K:v] to buffersrc K (single input: [0:v]->src0) */
    for (io = gin; io; io = io->next) {
        int idx = 0;
        if (io->name) { const char *c = io->name; if (*c >= '0' && *c <= '9') idx = atoi(c); }
        if (idx < 0 || idx >= n_inputs) {
            av_log(NULL, AV_LOG_ERROR, "filter_complex input [%s] out of range (n_inputs=%d)\n",
                   io->name ? io->name : "?", n_inputs);
            ret = AVERROR(EINVAL); goto fail;
        }
        if ((ret = avfilter_link(srcs[idx], 0, io->filter_ctx, io->pad_idx)) < 0) goto fail;
        linked++;
    }
    if (linked != n_inputs) {
        av_log(NULL, AV_LOG_ERROR, "filter_complex: %d input(s) linked, expected %d ([0:v]..[%d:v])\n",
               linked, n_inputs, n_inputs - 1);
        ret = AVERROR(EINVAL); goto fail;
    }

    for (i = 0; i < n_labels; i++) {                 /* one buffersink per rung label */
        AVFilterContext *sink = NULL;
        for (io = gout; io; io = io->next)
            if (io->name && !strcmp(io->name, labels[i])) break;
        if (!io) {
            av_log(NULL, AV_LOG_ERROR, "filter_complex has no output labelled [%s]\n", labels[i]);
            ret = AVERROR(EINVAL); goto fail;
        }
        if ((ret = avfilter_graph_create_filter(&sink, bsink, labels[i], NULL, NULL, fg)) < 0) goto fail;
        if ((ret = avfilter_link(io->filter_ctx, io->pad_idx, sink, 0)) < 0) goto fail;
        sinks[i] = sink;
    }

    if ((ret = avfilter_graph_config(fg, NULL)) < 0) {
        av_log(NULL, AV_LOG_ERROR, "filter_complex config: %s\n", av_err2str(ret)); goto fail;
    }
    *out_fg = fg;
    avfilter_graph_segment_free(&seg);
    avfilter_inout_free(&gin); avfilter_inout_free(&gout);
    return 0;
fail:
    avfilter_graph_segment_free(&seg);
    avfilter_inout_free(&gin); avfilter_inout_free(&gout);
    avfilter_graph_free(&fg);
    return ret;
}

/* The dvb_teletext encoder's g0_subset values, with the ETS 300 706 national option code each
 * one transmits in C12-C14. The two numberings are bit-reversals of each other, which is why
 * the code is logged next to it: an operator comparing the log against a wire dump (or
 * test-scripts/teletext-oracle) needs the ETS number, not ours. The MASTER COPY of this
 * numbering is g0_national_subsets[] / g0_subset_ets_code[] in libavcodec/dvbteletextenc.c —
 * see the comment there for everything that has to agree with it. */
static const struct { const char *name; int ets; } g0_subset_info[] = {
    { "English",                    0 },
    { "German",                     4 },
    { "Swedish/Finnish/Hungarian",  2 },
    { "Italian",                    6 },
    { "French",                     1 },
    { "Spanish/Portuguese",         5 },
    /* region-dependent: see the Czech/Slovak row in dvbteletextenc.c's g0_national_subsets[] */
    { "Czech/Slovak (region-0) / Turkish (region-16)", 3 },
};

/* ANTI-DRIFT TIE. lang_to_g0_subset() below returns an index into BOTH this table and the
 * encoder's g0_national_subsets[] (the MASTER copy — dvbteletextenc.c, whose own static
 * asserts cover its three tables and the g0_subset option's maximum). The highest index it can
 * return is PTV_G0_SUBSET_MAX, so a subset added to the encoder and mapped here without a row
 * added to this table would index off the end of it. Checked at COMPILE time — deliberately
 * not an av_assert0, which would abort a live channel over a table-maintenance slip. */
#define PTV_G0_SUBSET_MAX 6      /* Czech/Slovak; == G0_NATIONAL_SUBSETS - 1 in the encoder */
static_assert(FF_ARRAY_ELEMS(g0_subset_info) == PTV_G0_SUBSET_MAX + 1,
              "g0_subset_info[] needs one row per subset lang_to_g0_subset() can return");

/* Map an ISO 639-2 language code to the teletext G0 national option subset (ETS 300 706
 * table 33). Returns -1 for a language with no subset of its own — the caller falls back to
 * English and says so, because a SILENT fallback is indistinguishable from a correct mapping. */
int lang_to_g0_subset(const char *lang)
{
    if (!lang || !lang[0])
        return -1;
    if (!strcmp(lang, "eng"))
        return 0;
    if (!strcmp(lang, "deu") || !strcmp(lang, "ger"))
        return 1;
    if (!strcmp(lang, "swe") || !strcmp(lang, "fin") || !strcmp(lang, "hun"))
        return 2;
    if (!strcmp(lang, "ita"))
        return 3;
    if (!strcmp(lang, "fra") || !strcmp(lang, "fre"))
        return 4;
    if (!strcmp(lang, "spa") || !strcmp(lang, "por"))
        return 5;
    if (!strcmp(lang, "cze") || !strcmp(lang, "ces") ||
        !strcmp(lang, "slo") || !strcmp(lang, "slk")) {
        /* Subset 6 = ETS national option code 3. MEASURED with a raw libzvbi: a receiver on
         * ETS region 0 renders "#ůčťžýířéáěúš" — real Czech/Slovak — while one left on
         * libzvbi's DEFAULT region 16 renders Turkish "ğİŞÖÇÜĞışöçü" from the same wire. Code 3
         * is the only one of the seven we transmit whose glyphs depend on the region.
         *
         * WARN, not silence, and not a fallback: region 0 is the right answer for a Czech
         * channel and this is the best the page header alone can do (pinning the region needs
         * packet X/28 or M/29, which this encoder does not transmit). The caller keeps the
         * subset; the operator gets told what a region-16 receiver will show.
         *
         * The 2026-08-12 removal of this mapping was made off a region-16 measurement and was
         * wrong — the pre-existing -cc_lang cze was correct. */
        av_log(NULL, AV_LOG_WARNING,
               "[PTV-CC] language \"%s\": using G0 subset 6 (ETS national option code 3). "
               "Receivers on ETS region 0 render Czech/Slovak; receivers left on libzvbi's "
               "default region 16 render TURKISH from the same bytes — pinning the region "
               "needs packet X/28, which this encoder does not transmit. Note EIA-608 cannot "
               "carry most Czech accents in the first place, so the captions themselves "
               "arrive largely de-accented.\n",
               lang);
        return 6;
    }
    return -1;
}

/* free func for the CC event queue (the queue owns the ASS string) */
static void free_cc_msg(void *msg) { CcEvent *e = msg; av_freep(&e->ass); }

/* Does this cc_dec ASS dialog line carry anything displayable? The line is
 * "<readorder>,<layer>,<style>,<speaker>,0,0,0,,<text>" (ff_ass_get_dialog), so the text
 * begins after the 8th comma; {...} override blocks, the \N/\n/\h escapes and whitespace
 * are markup, not content — the same test the dvb_teletext encoder reaches after its ASS
 * split. An EIA-608 EDM/EOC (the source cleared its caption memory) arrives as a rect whose
 * text is empty by this test: that, NOT a zero-rect subtitle, is what a source erase looks
 * like coming out of cc_dec (it sets got_sub = num_rects > 0, so it never emits one).
 * This only CLASSIFIES the event — for caps= vs ccera= and for the QUIET watchdog. The
 * encoder stays the authority for what goes on the wire, and gets the rect either way. */
static int cc_ass_has_text(const char *ass)
{
    const unsigned char *p = (const unsigned char *)ass;
    int commas = 0;

    for (; *p && commas < 8; p++)
        if (*p == ',')
            commas++;
    if (commas < 8)
        return 1;              /* not a shape we understand — treat as content, never erase */
    for (; *p; p++) {
        /* "{\" — and ONLY "{\" — opens an override block, exactly as
         * ff_ass_split_override_codes tests it. A bare '{' is literal text there, and
         * cc_dec really can emit one (the extended Portuguese/German/Danish charset maps
         * 0x29/0x2a to '{'/'}' and does no ASS escaping), so skipping every '{' would
         * classify a caption reading "{Music}" as an erase. */
        if (p[0] == '{' && p[1] == '\\') {
            while (*p && *p != '}')
                p++;
            if (!*p)
                break;
            continue;
        }
        if (*p == '\\' && (p[1] == 'N' || p[1] == 'n' || p[1] == 'h')) {
            p++;
            continue;
        }
        /* Codepoints the teletext G0 mapping blanks are not content either: NBSP, the full
         * block real EIA-608 encoders use for cleared rows, and the box-drawing corners.
         * The encoder erases the page on a row made only of these, so calling them a
         * caption would leave the QUIET watchdog asleep through a real blanking. UTF-8
         * byte forms; keep in step with utf8_to_teletext_g0() in dvbteletextenc.c. The
         * p[1]-before-p[2] ordering is load-bearing — short-circuit stops the read at the
         * terminating NUL. */
        if (p[0] == 0xC2 && p[1] == 0xA0) {                        /* U+00A0 NBSP */
            p++;
            continue;
        }
        if (p[0] == 0xE2 &&
            ((p[1] == 0x96 && p[2] == 0x88) ||                     /* U+2588 █ */
             (p[1] == 0x94 && (p[2] == 0x8C || p[2] == 0x90 ||     /* U+250C ┌  U+2510 ┐ */
                               p[2] == 0x94 || p[2] == 0x98)))) {  /* U+2514 └  U+2518 ┘ */
            p += 2;
            continue;
        }
        if (*p != ' ' && *p != '\t' && *p != '\r' && *p != '\n')
            return 1;
    }
    return 0;
}

/* DECODE-THREAD CC tap (see the CcTap header in ptvencoder.h). Feeds this frame's A53 CC
 * bytes to cc_dec and hands the resulting caption — or the 1 Hz zero-rect keepalive — to
 * the emitter together with the frame's SOURCE pts (the emitter, not us, does the
 * house-clock stamping). Two invariants:
 *   - the A53 side data is ALWAYS stripped, on every path, so the video encoder cannot
 *     re-inject the captions into its own SEI (they would then be duplicated, and stamped
 *     on the source timeline);
 *   - we NEVER block. The push is NONBLOCK and a full queue drops the newest event: a
 *     wedged/slow emitter must not cost video frames.
 * The keepalive is NOT coalescing (the CDN owns that): it is what makes the encoder's 10s
 * auto-erase reachable and what keeps a sparse SUBTITLE stream from gating lavf's
 * interleaver (mux.c counts SUBTITLE in nb_interleaved_streams; ptvencoder only bounds
 * that with max_interleave_delta). */
/* decode-side twin of cc_tag(): "" single-input, " in2" on a mosaic */
static const char *cc_tap_tag(CcTap *t, char *buf, size_t n)
{
    if (!t->multi) { buf[0] = 0; return buf; }
    snprintf(buf, n, " in%d", t->slot);
    return buf;
}

/* Push one event to the emitter. NEVER blocks: a full queue drops the NEWEST and the
 * counter carries it — a wedged emitter must not cost a video frame. Takes ownership of
 * ev->ass either way. */
static void cc_tap_send(CcTap *t, CcEvent *ev, char *ttag)
{
    if (av_thread_message_queue_send(t->q, ev, AV_THREAD_MESSAGE_NONBLOCK) < 0) {
        av_freep(&ev->ass);
        atomic_fetch_add_explicit(&g_cc_dropped, 1, memory_order_relaxed);
        if (!t->lost_warned) {
            t->lost_warned = 1;
            av_log(NULL, AV_LOG_WARNING,
                   "[PTV-CC]%s event queue full or closed — caption events are being DROPPED "
                   "(video is unaffected; see ccdrop= on the stats line)\n",
                   cc_tap_tag(t, ttag, sizeof(char[16])));
        }
    } else
        t->last_evt_us = ev->src_us;
}

/* Emit the debounced caption NOW and start its minimum-display clock. Every path that puts
 * a page up goes through here, so shown_since_us can never be left behind — a caption
 * emitted without it gets no minimum display at all (measured: caption and clear 1ms apart
 * on the wire, i.e. invisible). */
static void cc_tap_flush_pending(CcTap *t, int64_t cur_us, char *ttag)
{
    CcEvent pe = { t->pend_ass, cur_us, t->pend_end_ms, PTV_CC_CAPTION };
    /* 2.0.0 T-100: the content time the page was DUE (text quiet for the debounce, or the roll-up deadline), not the
     * frame that happened to come next — across an outage that frame is the first one after it, and the caption went on
     * air over that content 9.7 s late (sync_gap2_10); stamped where it was due, the video's record drops it as never
     * shown. In normal flow it is the same frame. */
    if (g_vmap) {
        pe.src_us = FFMIN(cur_us, FFMIN(t->pend_changed_us + PTV_CC_DEBOUNCE_US, t->pend_first_us + PTV_CC_DEADLINE_US));
        /* 2.0.0 T-318: ... measured from the frame the page belongs to. Looked up as "content + delay", a caption
         * whose frame went on air just before an outage followed the pre-gap tail frames shown after the hold: M020
         * +8.3 s (sync_gap2_10, v2 timing media).
         * 2.0.0 T-312 (owner 2026-10-10: "300 ms less is significant and can influence reading"): and it goes on air
         * ON that frame — the frame where the page as emitted was complete (pop-on: its EOC; roll-up: its last
         * character). The assembly wait only decides WHEN the page is known; the video record gives it the frame's
         * output time (the video reaches the air ~3 s after the wait is over). Was +300 ms (T-096), while the erase
         * went out on its own frame: every caption lost 300 ms of screen time. */
        if (t->pend_changed_us != AV_NOPTS_VALUE && t->pend_changed_us <= pe.src_us)
            pe.vm_delay_us = pe.src_us - t->pend_changed_us;
    }
    cur_us = pe.src_us;
    t->pend_ass = NULL;
    cc_tap_send(t, &pe, ttag);
    t->shown_since_us = cur_us;               /* min-display clock starts now */
}

/* Hold an erase back until due_us (see PTV_CC_MIN_DISPLAY_US).
 *   ass != NULL — a clear enters the hold. ccheld counts it ONCE, on entry: a roll-up
 *                 repeats its EDM/EOC, and counting every repeat made ccheld > cclate
 *                 structurally even when nothing was ever lost.
 *   ass == NULL — RE-ARM: the held clear stays, only its deadline moves. Used whenever a
 *                 page goes up underneath it, so the clear applies to the NEW page's
 *                 minimum display and cannot wipe it after a few ms.
 *   src         — 1 when the clear came FROM THE SOURCE (an EDM/EOC rect). eheld= is
 *                 defined as source erases entered into the min-display hold, so block
 *                 mode's own 5 s silence clear (cc_block_timers) passes 0: it is our
 *                 synthesis, and counting it made eheld= report source caption-off activity
 *                 that never happened — on a roll-up source, which almost never sends an
 *                 EDM, ALL of it. Deferral, re-arming and the wire are identical either
 *                 way; only the counter differs. (elate=, counted in the emitter off
 *                 CcEvent.deferred, stays honest by construction: it is the erases that
 *                 really went out late, whoever asked for them.) */
static void cc_tap_hold_erase(CcTap *t, const char *ass, uint32_t end_ms, int64_t due_us,
                              int src)
{
    if (ass) {
        if (src && !t->erase_ass)
            atomic_fetch_add_explicit(&g_cc_eskip, 1, memory_order_relaxed);
        av_freep(&t->erase_ass);
        t->erase_ass    = av_strdup(ass);
        t->erase_end_ms = end_ms;
    } else if (!t->erase_ass)
        return;                               /* nothing held: nothing to re-arm */
    t->erase_due_us = due_us;
}

/* ==================== -cc_style block: transmit FINISHED roll-up lines ====================
 *
 * See the PTV_CC_STYLE_* header in ptvencoder.h for WHY. This is the HOW, and all of it is
 * dead code in `faithful` — cc_block_feed() is the single entry point and the only caller
 * gates on t->style.
 *
 * cc_dec (real_time=1) hands us a SNAPSHOT of the whole 608 screen on every caption-memory
 * change, serialised by screen_to_ass() as one "{\an7}{\pos(x,y)}TEXT" segment per used row,
 * joined by "\N" (ccaption_dec.c:504). In a roll-up window the LAST segment is the row being
 * typed and the ones above it are finished lines; a carriage return shifts them all up. So
 * the whole transformation is: watch the bottom row, publish a line only once the source has
 * finished it, and hold the completed lines the source is still showing — cc_block_hold() of
 * them — as one block that scrolls upwards exactly as the source's window does.
 *
 * THE TEXT ITSELF IS NEVER REWRITTEN. '>>' speaker markers, music-note rows, indentation and
 * the source's own line breaks go out verbatim; the only transformation on this path is WHEN
 * a row is transmitted and which rows are on screen together. (The ♪ -> '*' substitution a
 * viewer sees happens downstream in the teletext encoder's G0 mapping, because the teletext
 * character set has no note — that is a charset necessity, not a style choice, and it applies
 * to `faithful` identically.) */

#define CC_BLK_MAX_ROWS 24     /* 15 rows on a 608 screen + slack for multi-rect captions */
#define CC_BLK_DEPTH_MIN_OBS 2 /* carriage returns needed before a measured window depth is
                                * believed over the RU3 assumption (see cc_block_hold) */
#define CC_BLK_MAX_WINDOW 4    /* EIA-608 roll-up is RU2/RU3/RU4 — no window is deeper, so a
                                * carriage-return snapshot with more rows than this is not a
                                * window at all (text an earlier pop-on caption left elsewhere
                                * on the 608 screen is still in the snapshot) and must not be
                                * read as depth. See cc_block_observe_depth(). */

typedef struct CcRows {
    char *buf;                       /* owned; the row texts are NUL-terminated inside it */
    char *text[CC_BLK_MAX_ROWS];     /* per row, past its position prefix */
    int   x[CC_BLK_MAX_ROWS];
    int   y[CC_BLK_MAX_ROWS];
    int   n;
} CcRows;

/* Start of the text field of a cc_dec ASS dialog line: past the 8th comma of
 * "<readorder>,<layer>,<style>,<speaker>,0,0,0,,<text>" (ff_ass_get_dialog) — the same
 * boundary cc_ass_has_text() uses. NULL when the line is not that shape. */
static const char *cc_ass_text(const char *ass)
{
    const char *p = ass;
    int commas = 0;

    for (; *p && commas < 8; p++)
        if (*p == ',')
            commas++;
    return commas < 8 ? NULL : p;
}

/* Step over the leading "{\an..}" / "{\pos(x,y)}" blocks cc_dec puts at the head of every
 * row, returning the first byte after them and reporting the position it announced. Any
 * OTHER override block ({\i1}, colours) is left in place — it is part of the row's text and
 * we re-emit it verbatim. x/y are set to -1 when the row carried no \pos. */
static char *cc_row_strip_pos(char *row, int *x, int *y)
{
    *x = *y = -1;
    while (row[0] == '{' && row[1] == '\\') {
        char *close = strchr(row, '}');
        int rx, ry;
        if (!close)
            break;
        if (!strncmp(row + 1, "\\pos(", 5) &&
            sscanf(row + 6, "%d,%d", &rx, &ry) == 2) {
            *x = rx;
            *y = ry;
        } else if (strncmp(row + 1, "\\an", 3)) {
            break;                     /* neither \an nor \pos: real markup, keep it */
        }
        row = close + 1;
    }
    return row;
}

/* Split one cc_dec ASS dialog line into its rows. Returns 0 on success (rows->n may be 0). */
static int cc_rows_parse(CcRows *rows, const char *ass)
{
    const char *txt = cc_ass_text(ass);
    char *p;

    memset(rows, 0, sizeof(*rows));
    if (!txt)
        return -1;
    rows->buf = av_strdup(txt);
    if (!rows->buf)
        return AVERROR(ENOMEM);
    for (p = rows->buf; *p && rows->n < CC_BLK_MAX_ROWS; ) {
        char *nl = strstr(p, "\\N");
        if (nl)
            *nl = 0;
        rows->text[rows->n] = cc_row_strip_pos(p, &rows->x[rows->n], &rows->y[rows->n]);
        rows->n++;
        if (!nl)
            break;
        p = nl + 2;
    }
    return 0;
}

static void cc_rows_free(CcRows *rows) { av_freep(&rows->buf); }

/* ---- T-678: one caption screen from what cc_dec returns ----
 *
 * Until December 2026 cc_dec returned a caption screen as ONE event, its rows joined by "\N". Since then every row is an
 * event of its own (the \N at its end says that another row follows), each starts with the default style, an indent is
 * no-break spaces instead of an x position, and there is more markup (transparency, flashing). The tap reads a screen, so
 * the rows are put together again, in the form the rest of this file and the teletext encoder know: one line, the indent
 * common to the rows in \pos, the rest of it as \h, a colour or italics announced when it changes. */
typedef struct CcStyle { int i, u; char c[12], bg[12]; } CcStyle;

/* the bytes of the blank at p (a no-break space or a plain one), 0 when p is no blank */
static int cc_blank(const char *p)
{
    return !strncmp(p, "\xc2\xa0", 2) ? 2 : *p == ' ';
}

/* One override block, p at its '{': the style it sets; anything else in it is dropped. Returns its length. */
static int cc_style_read(CcStyle *st, const char *p)
{
    const char *close = strchr(p, '}');
    if (!close)
        return 0;
    if      (!strncmp(p, "{\\i1", 4) || !strncmp(p, "{\\i0", 4)) st->i = p[3] == '1';
    else if (!strncmp(p, "{\\u1", 4) || !strncmp(p, "{\\u0", 4)) st->u = p[3] == '1';
    else if (!strncmp(p, "{\\c&H", 5))                          av_strlcpy(st->c,  p + 5, 7);
    else if (!strncmp(p, "{\\3c&H", 6))                         av_strlcpy(st->bg, p + 6, 7);
    return close + 1 - p;
}

static void cc_style_write(AVBPrint *bp, CcStyle *was, const CcStyle *st)
{
    if (was->i != st->i || was->u != st->u) {
        if (was->u) av_bprintf(bp, "{\\u0}");
        if (was->i) av_bprintf(bp, "{\\i0}");
        if (st->u)  av_bprintf(bp, "{\\u1}");
        if (st->i)  av_bprintf(bp, "{\\i1}");
    }
    if (strcmp(was->c, st->c))
        av_bprintf(bp, "{\\c&H%s&}", st->c);
    if (strcmp(was->bg, st->bg))
        av_bprintf(bp, "{\\3c&H%s&}", st->bg);
    *was = *st;
}

static int cc_ends_row(const char *ass)
{
    size_t n = strlen(ass);
    return n >= 2 && !strcmp(ass + n - 2, "\\N");
}

/* The next caption screen of `sub`, from rect *ri on (moved past it); the caller frees it. NULL at the end, or without
 * memory. An event of the older form (a whole screen) is returned as it is. */
static char *cc_next_screen(const AVSubtitle *sub, unsigned *ri)
{
    static const CcStyle dflt = { 0, 0, "FFFFFF", "000000" };
    CcStyle was = dflt;
    unsigned first, last, k;
    const char *txt;
    AVBPrint bp;
    char *out = NULL;
    int tab = 0;

    while (*ri < sub->num_rects && !sub->rects[*ri]->ass)
        (*ri)++;
    if (*ri >= sub->num_rects)
        return NULL;
    first = last = *ri;
    while (last + 1 < sub->num_rects && sub->rects[last + 1]->ass && cc_ends_row(sub->rects[last]->ass))
        last++;
    *ri = last + 1;
    for (k = first; k <= last; k++) {
        const char *a = sub->rects[k]->ass, *nl = strstr(a, "\\N");
        if (!cc_ass_text(a) || strstr(a, "\\h") || (nl && nl[2]))
            return av_strdup(sub->rects[first]->ass);
    }
    /* the indent: the rule cc_dec had for it */
    for (k = first; k <= last; k++) {
        int x, y, j = 0, b;
        txt = cc_row_strip_pos((char *)cc_ass_text(sub->rects[k]->ass), &x, &y);
        for (;; txt += b)
            if (*txt == '{' && txt[1] == '\\' && strchr(txt, '}'))
                b = strchr(txt, '}') + 1 - txt;
            else if ((b = cc_blank(txt)))
                j++;
            else
                break;
        if (!tab || j < tab)
            tab = j;
    }
    txt = sub->rects[first]->ass;
    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    av_bprintf(&bp, "%.*s", (int)(cc_ass_text(txt) - txt), txt);
    for (k = first; k <= last; k++) {
        CcStyle st = dflt;
        int x, y, j = 0, seen = 0, b;
        const char *q;
        txt = cc_row_strip_pos((char *)cc_ass_text(sub->rects[k]->ass), &x, &y);
        /* the part of the indent that goes into the position */
        for (q = txt; j < tab; q += b)
            if (*q == '{' && q[1] == '\\' && strchr(q, '}'))
                b = cc_style_read(&st, q);
            else if ((b = cc_blank(q)))
                j++;
            else
                break;
        if (x >= 0)
            av_bprintf(&bp, "{\\an7}{\\pos(%d,%d)}", j ? (int)(384 * (0.1 + 0.0250 * j)) : x, y);
        while (*q && strcmp(q, "\\N")) {
            if (*q == '{' && q[1] == '\\' && strchr(q, '}')) {
                q += cc_style_read(&st, q);
                continue;
            }
            cc_style_write(&bp, &was, &st);
            if ((b = cc_blank(q))) {
                av_bprintf(&bp, seen ? " " : "\\h");
                q += b;
            } else if (*q == '\\' && (q[1] == '{' || q[1] == '}' || !strncmp(q + 1, "\xe2\x81\xa0", 3))) {
                /* a brace or a backslash of the text itself: what the teletext encoder shows for it (no G0 has them),
                 * so that it cannot be read as markup on the way */
                av_bprint_chars(&bp, q[1] == '{' ? '(' : q[1] == '}' ? ')' : '/', 1);
                q += q[1] == '{' || q[1] == '}' ? 2 : 4;
                seen = 1;
            } else {
                av_bprint_chars(&bp, *q++, 1);
                seen = 1;
            }
        }
        if (k < last)
            av_bprintf(&bp, "\\N");
    }
    if (!av_bprint_is_complete(&bp)) {
        av_bprint_finalize(&bp, NULL);
        return NULL;
    }
    av_bprint_finalize(&bp, &out);
    return out;
}

/* ---- 2.0.0 T-023(b): pop-on row re-wrap ----
 *
 * A pop-on caption keeps the source's line breaks, which were made for a 32-column 608 screen; a teletext subtitle row
 * holds 36 (40 minus the two start and two end boxes, dvbteletextenc) and is centred by the encoder. Captioners break
 * long sentences so one word lands alone on a row (TruBLU, 10 min: 37 of 141 captions) — on teletext that word could
 * have stayed on the row above (owner 2026-10-11). The rows of a pop-on caption are re-flowed when, and only when, that
 * saves a row or removes a one-word row: the WORDS and their order never change, a dialogue turn ("-" or ">>") keeps
 * starting its own row, and the caption keeps its lowest row (it does not move on screen). Any markup inside a row
 * (italics or a colour on part of it) or rows that differ in their leading markup: the caption is left exactly as the
 * source sent it. Roll-up and paint-on are never touched (their rows are built while the viewer watches). On by
 * default for pop-on; PTV_CC_NO_REWRAP=1 turns it off. */
#define PTV_HOLD_DMG_MIN 5    /* 2.0.0 T-324: corrupt video events during a hold before the clean-input rule engages */
#define CC_TTX_COLS   36     /* a teletext subtitle row: 40 - 2 start boxes - 2 end boxes (dvbteletextenc.c) */
#define CC_WRAP_WORDS 16     /* a block with more words keeps the source rows (bounded search) */
int g_cc_rewrap = 1;

typedef struct CcWord { const char *s; int len, w; } CcWord;   /* bytes, width in characters */

static int cc_u8_width(const char *s, int n)
{
    int i, w = 0;
    for (i = 0; i < n; i++)
        w += ((unsigned char)s[i] & 0xC0) != 0x80;
    return w;
}

/* Split words wd[0..n) into at most maxr lines of <= CC_TTX_COLS characters: the fewest lines, then no one-word line,
 * then line breaks after punctuation, then the most even lines. Fills cut[0..r] (first word of each line, cut[r] = n)
 * and returns r; 0 when no split fits. */
static int cc_wrap_block(const CcWord *wd, int n, int maxr, int *best_cut)
{
    int r;
    for (r = 1; r <= maxr && r <= n; r++) {
        int cut[CC_BLK_MAX_ROWS + 1], k, l, found = 0;
        int64_t best = INT64_MAX;
        cut[0] = 0;
        cut[r] = n;
        for (k = 1; k < r; k++)
            cut[k] = k;
        for (;;) {
            int ok = 1, orphan = 0, punct = 0, maxw = 0, minw = INT_MAX;
            for (l = 0; l < r && ok; l++) {
                int w = 0, i;
                for (i = cut[l]; i < cut[l + 1]; i++)
                    w += wd[i].w + (i > cut[l]);
                if (w > CC_TTX_COLS)
                    ok = 0;
                if (r > 1 && cut[l + 1] - cut[l] == 1)
                    orphan++;
                if (l < r - 1) {
                    const CcWord *e = &wd[cut[l + 1] - 1];
                    punct += !strchr(".,?!;:", e->s[e->len - 1]);
                }
                maxw = FFMAX(maxw, w);
                minw = FFMIN(minw, w);
            }
            if (ok) {
                int64_t cost = (int64_t)orphan * 1000000 + punct * 6 + (maxw - minw);
                if (cost < best) {
                    best  = cost;
                    found = 1;
                    memcpy(best_cut, cut, (r + 1) * sizeof(*cut));
                }
            }
            for (k = r - 1; k >= 1 && cut[k] == n - r + k; k--)
                ;
            if (k < 1)
                break;
            cut[k]++;
            for (l = k + 1; l < r; l++)
                cut[l] = cut[l - 1] + 1;
        }
        if (found)
            return r;
    }
    return 0;
}

/* The re-wrapped dialog line for a pop-on caption, or NULL when it stays as it is (see the header above). */
static char *cc_rewrap(const char *ass)
{
    CcRows rows;
    const char *txt = cc_ass_text(ass);
    char *body[CC_BLK_MAX_ROWS], *lead0 = NULL, *out = NULL;
    char *line[CC_BLK_MAX_ROWS];
    int nwords[CC_BLK_MAX_ROWS], nout = 0, orph_in = 0, orph_out = 0, i, ok = 1;
    AVBPrint lead, bp;

    if (!txt || cc_rows_parse(&rows, ass) < 0)
        return NULL;
    if (rows.n < 2) {
        cc_rows_free(&rows);
        return NULL;
    }
    av_bprint_init(&lead, 0, AV_BPRINT_SIZE_UNLIMITED);
    for (i = 0; i < rows.n && ok; i++) {
        char *p = rows.text[i], *e;
        av_bprint_clear(&lead);
        for (;;) {                                   /* leading markup: override blocks and \h */
            if (p[0] == '{' && p[1] == '\\' && strchr(p, '}')) {
                char *close = strchr(p, '}');
                av_bprintf(&lead, "%.*s", (int)(close + 1 - p), p);
                p = close + 1;
            } else if (p[0] == '\\' && p[1] == 'h')
                p += 2;
            else if (p[0] == ' ')
                p++;
            else
                break;
        }
        if (!*p || strchr(p, '{') || strchr(p, '\\'))
            ok = 0;                                  /* empty row, or markup inside the text */
        if (!i)
            lead0 = av_strdup(lead.str);
        else if (!lead0 || strcmp(lead0, lead.str))
            ok = 0;                                  /* rows styled differently */
        for (e = p + strlen(p); e > p && e[-1] == ' '; e--)
            ;
        *e = 0;
        body[i] = p;
    }
    av_bprint_finalize(&lead, NULL);
    if (ok) {
        int b0 = 0;
        for (i = 0; i < rows.n; i++) {               /* source orphans: one-word rows of multi-row blocks */
            const char *p;
            int w = 1;
            for (p = body[i]; *p; p++)
                w += p[0] == ' ' && p[1] && p[1] != ' ';
            nwords[i] = w;
        }
        while (b0 < rows.n && ok) {                  /* blocks: a dialogue turn starts a new one */
            int b1 = b0 + 1, nw = 0, r, j, cut[CC_BLK_MAX_ROWS + 1], big = 0;
            CcWord wd[CC_WRAP_WORDS];
            char *copy = NULL, *sv = NULL, *tok;
            while (b1 < rows.n && body[b1][0] != '-' && strncmp(body[b1], ">>", 2))
                b1++;
            for (j = b0; j < b1 && b1 - b0 > 1; j++)
                orph_in += nwords[j] == 1;
            for (j = b0; j < b1; j++)
                nw += nwords[j];
            r = 0;
            if (nw <= CC_WRAP_WORDS) {
                AVBPrint all;
                av_bprint_init(&all, 0, AV_BPRINT_SIZE_UNLIMITED);
                for (j = b0; j < b1; j++)
                    av_bprintf(&all, "%s%s", j > b0 ? " " : "", body[j]);
                av_bprint_finalize(&all, &copy);
                nw = 0;
                for (tok = copy ? av_strtok(copy, " ", &sv) : NULL; tok && nw < CC_WRAP_WORDS;
                     tok = av_strtok(NULL, " ", &sv)) {
                    wd[nw].s   = tok;
                    wd[nw].len = strlen(tok);
                    wd[nw].w   = cc_u8_width(tok, wd[nw].len);
                    big |= wd[nw].w > CC_TTX_COLS;
                    nw++;
                }
                if (!big && nw)
                    r = cc_wrap_block(wd, nw, b1 - b0, cut);
            }
            if (r) {
                for (j = 0; j < r; j++) {
                    AVBPrint l;
                    int k;
                    av_bprint_init(&l, 0, AV_BPRINT_SIZE_UNLIMITED);
                    for (k = cut[j]; k < cut[j + 1]; k++)
                        av_bprintf(&l, "%s%s", k > cut[j] ? " " : "", wd[k].s);
                    av_bprint_finalize(&l, &line[nout]);
                    orph_out += r > 1 && cut[j + 1] - cut[j] == 1;
                    nout++;
                }
            } else {
                for (j = b0; j < b1; j++) {          /* no better split: the source's rows */
                    line[nout++] = av_strdup(body[j]);
                    orph_out += b1 - b0 > 1 && nwords[j] == 1;
                }
            }
            av_free(copy);
            b0 = b1;
        }
        if (ok && (nout < rows.n || orph_out < orph_in)) {
            av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
            av_bprintf(&bp, "%.*s", (int)(txt - ass), ass);
            for (i = 0; i < nout; i++) {
                int src = rows.n - nout + i;         /* bottom-aligned: the caption keeps its lowest row */
                av_bprintf(&bp, "%s{\\an7}{\\pos(%d,%d)}%s%s", i ? "\\N" : "",
                           rows.x[src] >= 0 ? rows.x[src] : 0, rows.y[src] >= 0 ? rows.y[src] : 0,
                           lead0 ? lead0 : "", line[i]);
            }
            if (av_bprint_finalize(&bp, &out) < 0)
                out = NULL;
        }
        for (i = 0; i < nout; i++)
            av_free(line[i]);
    }
    av_free(lead0);
    cc_rows_free(&rows);
    return out;
}

/* First byte of REAL CONTENT in a row: past override blocks, the \h/\N/\n escapes and
 * whitespace. NULL when the row has none. Deliberately the same markup vocabulary
 * cc_ass_has_text() knows — the two must agree on what "empty" means. */
static const char *cc_row_content(const char *s)
{
    for (; *s; s++) {
        if (s[0] == '{' && s[1] == '\\') {
            while (*s && *s != '}')
                s++;
            if (!*s)
                return NULL;
            continue;
        }
        if (s[0] == '\\' && (s[1] == 'N' || s[1] == 'n' || s[1] == 'h')) {
            s++;
            continue;
        }
        if (*s != ' ' && *s != '\t')
            return s;
    }
    return NULL;
}

/* Does `s` continue `pfx` — i.e. is the row still the same line, with more typed onto it?
 * Equality counts (a repeated snapshot is still the same line). */
static int cc_str_extends(const char *s, const char *pfx)
{
    size_t n = strlen(pfx);
    return !strncmp(s, pfx, n);
}

/* Same question, asked of a row cc_dec RE-RENDERED: does `s` continue `pfx` if the LAST
 * CHARACTER of `pfx` is allowed to have changed?
 *
 * cc_dec does re-render. Measured on AWE (300 s, 3 occurrences): a typewriter apostrophe is
 * delivered as U+2019 at the end of one snapshot and re-sent as U+2018 in the next —
 * `in the late ’` then `in the late ‘70s`. cc_str_extends() says no, and the still-growing
 * row falls out of the growth branch into screen-replacement handling, where it must NOT be
 * mistaken for finished text. UTF-8 aware: the last character is stepped over as a whole, so
 * a multi-byte codepoint counts once and a one-character `pfx` is never a match (nothing is
 * left to agree on). */
static int cc_str_continues(const char *s, const char *pfx)
{
    size_t n = strlen(pfx);

    if (strlen(s) < n)
        return 0;                          /* shorter: not a continuation of anything */
    while (n > 0 && ((unsigned char)pfx[--n] & 0xC0) == 0x80)
        ;                                  /* step back over UTF-8 continuation bytes */
    return n > 0 && !strncmp(s, pfx, n);
}

/* Drop everything still waiting for the pacing floor (see PTV_CC_BLOCK_HOLD_MS). Only ever
 * called from cc_block_reset(), i.e. where the assembly itself is being abandoned.
 *
 * THIS IS THE ONE PLACE A QUEUED LINE IS DISCARDED, and it is deliberate: cc_block_reset()'s
 * callers are a TIMELINE BREAK (the pts-backstep/rebase path), block mode's own 5 s clear —
 * which cannot run with a non-empty queue at all — and shutdown. A rebase means the half
 * assembled caption AND its pending lines belong to a dead timeline: their source stamps are
 * on that axis, cc_dec has been flushed, and showing them against the new one would place old
 * dialogue over new pictures. Everywhere else the rule holds without exception — pacing never
 * drops a line to make room or to go faster. */
static void cc_block_q_free(CcTap *t)
{
    int i;
    for (i = 0; i < t->blk_q_n; i++)
        av_freep(&t->blk_q[i].text);
    t->blk_q_n = 0;
}

/* Is the pacing queue holding lines the viewer has not seen yet? Both the 5 s clear and the
 * deferred-erase timer stand down while it is: queued lines ARE pending screen activity, and
 * blanking the page underneath them would lose the text they are waiting to show. Always 0
 * in `faithful` and with the floor disabled, where nothing is ever queued. */
static int cc_block_q_busy(const CcTap *t) { return t->blk_q_n > 0; }

/* Stop tracking the row the source was typing. Split out of cc_block_reset() because a source
 * erase must do THIS half at once — the source has stopped typing, and leaving blk_cur behind
 * lets the 2.5 s stall rule publish that row a SECOND time while the pacing queue is still
 * draining (measured in the unit rig: the closing line went out twice) — while the DISPLAY
 * half waits for the queue. */
static void cc_block_reset_tracking(CcTap *t)
{
    av_freep(&t->blk_cur);
    t->blk_cur_open = 0;
    t->blk_grew     = 0;
}

/* Forget the assembly, keep the latch. Used by a source erase, a timeline rebase, and
 * shutdown. The LATCH survives on purpose: a glued timeline or an ad break does not change
 * how the channel captions, and re-earning the latch costs a whole line of dialogue. */
static void cc_block_reset(CcTap *t)
{
    int i;
    for (i = 0; i < PTV_CC_BLOCK_MAX_LINES; i++)
        av_freep(&t->blk_line[i]);
    t->blk_n = 0;
    av_freep(&t->blk_sent);
    cc_block_reset_tracking(t);
    cc_block_q_free(t);
    t->blk_erase_pending = 0;
    t->blk_disp_us       = 0;
}

/* HOW MANY COMPLETED LINES THE BLOCK HOLDS — the rule, verbatim:
 *
 *   hold = clip(the SOURCE's roll-up window depth - 1, 1, PTV_CC_BLOCK_MAX_LINES)
 *
 * The window depth is the source's own RU2/RU3/RU4 choice, counted off the snapshot at a
 * carriage return (cc_block_feed) rather than assumed. Subtracting one removes the row that
 * is being typed right now — the only row of the window a teletext viewer must not see — so
 * what goes on the wire is exactly what an American viewer of this channel has on screen
 * minus the half-written line. RU3 (the common US news window) => 2 completed lines, RU4 =>
 * 3, RU2 => 1. Until the depth has been MEASURED the RU3 shape is assumed, because it is by
 * far the commonest and because erring towards it errs towards holding a line too long rather
 * than dropping one the viewer can see.
 *
 * ONE carriage return is not a measurement: a window that has just started shows two rows
 * whatever its RU setting is (one completed line plus the row being typed), so trusting the
 * first return would drop the opening line of a channel — measured on AWE, `>> Welcome to
 * Travel in Style,` disappeared from the wire at 54.888s. CC_BLK_DEPTH_MIN_OBS returns are
 * required before the measurement displaces the assumption, which costs one more line of
 * dialogue and converges at the same carriage return for RU2 and RU3 alike.
 *
 * hold is a CEILING, not a quota: the block only ever contains lines the source has actually
 * finished, so a window that has just restarted shows one line even where hold is 2. */
static int cc_block_hold(const CcTap *t)
{
    int depth = t->blk_depth_obs >= CC_BLK_DEPTH_MIN_OBS ? t->blk_depth : 3;

    return av_clip(depth - 1, 1, PTV_CC_BLOCK_MAX_LINES);
}

/* Learn the source's window depth from a carriage-return snapshot: the DEEPEST such snapshot
 * this input has produced.
 *
 * The instantaneous row count is NOT the depth. A roll-up window starts empty and fills, so
 * the first carriage return after a clear shows two rows (one completed line plus the row
 * being typed) whatever the source's RU setting is — reading that as "RU2" would drop a line
 * the viewer can see as soon as the window fills. The deepest snapshot, on the other hand,
 * IS the RU setting: the window cannot show more rows than it has. Measured on AWE (RU3,
 * confirmed against its EIA-608 control codes): 23 carriage returns show 3 rows, 4 show 2,
 * and every one of those 4 is the first return of a caption burst.
 *
 * The alternative — assuming RU3 and never lowering — cannot see a two-row source at all, and
 * RU2 channels exist (Newsmax2, measured). See cc_block_hold() for why the first return does
 * not count. */
static void cc_block_observe_depth(CcTap *t, int rows_n)
{
    if (rows_n < 2 || rows_n > CC_BLK_MAX_WINDOW)
        return;                        /* not a window: nothing to learn from it */
    if (t->blk_depth_obs < CC_BLK_DEPTH_MIN_OBS)
        t->blk_depth_obs++;
    if (rows_n > t->blk_depth)
        t->blk_depth = rows_n;
}

/* Append one FINISHED line to the block, keeping at most `hold` of them. The stack SCROLLS
 * UP: when it is already holding that many the oldest drops off the top and the new line
 * enters at the bottom, which is the source window's own motion. The loop (rather than a
 * single shift) is what makes a REDUCED hold take effect on the next line rather than over
 * several. It is NOT there for "a source that narrowed its window": cc_block_observe_depth()
 * keeps a running MAX and never lowers blk_depth. The two reachable ways the hold drops are
 *   (a) the ONE-TIME assumption-to-measurement transition — hold is 2 until the RU3 default
 *       is displaced (cc_block_hold), so a measured 2-row window takes it to 1 with two
 *       lines already held, and
 *   (b) block mode's own screen-replacement branch, which fills the block to the storage
 *       bound (PTV_CC_BLOCK_MAX_LINES) for a pop-on flip — deeper than the roll-up hold —
 *       and the very next roll-up push trims it back in one step.
 *
 * The text is stored EXACTLY as the source wrote it. */
static void cc_block_push_n(CcTap *t, const char *text, int x, int hold)
{
    int i;
    char *line;

    if (!cc_row_content(text))
        return;
    line = av_strdup(text);
    if (!line)
        return;
    while (t->blk_n >= hold) {
        av_freep(&t->blk_line[0]);
        for (i = 1; i < t->blk_n; i++) {
            t->blk_line[i - 1] = t->blk_line[i];
            t->blk_lx[i - 1]   = t->blk_lx[i];
        }
        t->blk_n--;
        t->blk_line[t->blk_n] = NULL;
    }
    t->blk_line[t->blk_n] = line;
    t->blk_lx[t->blk_n]   = x;
    t->blk_n++;
}

/* Replace the bottom line in place — a stall-flushed line that the speaker then continued. */
static void cc_block_update_bottom(CcTap *t, const char *text, int x)
{
    char *line;

    if (t->blk_n <= 0 || !cc_row_content(text))
        return;
    line = av_strdup(text);
    if (!line)
        return;
    av_freep(&t->blk_line[t->blk_n - 1]);
    t->blk_line[t->blk_n - 1] = line;
    t->blk_lx[t->blk_n - 1]   = x;
}

/* Render the block as one cc_dec-shaped ASS dialog line.
 *
 * Every line is given the SAME y — the newest line's. That is what makes the encoder treat
 * the block as one contiguous band: ttx_row_from_cea_row() maps that y to a base row and the
 * lines are laid consecutively upwards from it (dvbteletextenc.c), so a bottom-band block
 * lands on rows 22+23 (three lines: 21+22+23) exactly like a multi-row caption does today,
 * and a block the source put at the top of the screen still lands at the top. Each line keeps
 * its OWN x, so indentation survives. */
static char *cc_block_build(CcTap *t)
{
    AVBPrint bp;
    char *out = NULL;
    int i;

    if (t->blk_n <= 0)
        return NULL;
    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    av_bprintf(&bp, "%s", t->blk_pfx ? t->blk_pfx : "0,0,Default,,0,0,0,,");
    for (i = 0; i < t->blk_n; i++) {
        if (i)
            av_bprintf(&bp, "\\N");
        av_bprintf(&bp, "{\\an7}{\\pos(%d,%d)}%s",
                   t->blk_lx[i] >= 0 ? t->blk_lx[i] : 0,
                   t->blk_y      >= 0 ? t->blk_y      : 0,
                   t->blk_line[i]);
    }
    if (av_bprint_finalize(&bp, &out) < 0)
        return NULL;
    return out;
}

/* Put the current block on the wire. Goes through the SAME flush the debounce path uses, so
 * the minimum-display clock starts and any clear held from the previous page is re-armed
 * against this one — none of that machinery knows or cares that block mode built the text.
 * Returns 1 when the block ACTUALLY reached the wire (the pacing floor restarts only then). */
static int cc_block_emit(CcTap *t, int64_t cur_us, char *ttag)
{
    char *ass = cc_block_build(t);

    if (!ass)
        return 0;
    if (t->blk_sent && !strcmp(t->blk_sent, ass)) {
        av_freep(&ass);                    /* nothing changed: no wire update */
        return 0;
    }
    av_freep(&t->blk_sent);
    t->blk_sent = av_strdup(ass);
    av_freep(&t->pend_ass);
    t->pend_ass    = ass;                  /* ownership moves to the tap, then to the event */
    t->pend_end_ms = PTV_CC_MAX_DISPLAY_MS;
    /* 2.0.0 T-322: a paced block is due NOW — on the frame its pacing released it. The flush computes the due time
     * from the faithful path's debounce fields, which block mode never updates: every block carried the run's first
     * caption time, the video record put it tens of seconds behind the output and T-100 dropped it as late (NTD on
     * live-transcoder, pre11: ~35 % of blocks; roll-up timing media in block mode: 58 of 144). */
    t->pend_first_us = t->pend_changed_us = cur_us;
    cc_tap_flush_pending(t, cur_us, ttag);
    cc_tap_hold_erase(t, NULL, 0, cur_us + PTV_CC_MIN_DISPLAY_US, 0);
    return 1;
}

/* ==================== the PACING FLOOR ====================
 *
 * See the PTV_CC_BLOCK_HOLD_MS header in ptvencoder.h for WHY. The rule, verbatim:
 *
 *   A completed line does NOT advance the displayed block. It joins a FIFO, and the display
 *   advances ONE STEP at a time, never sooner than the floor since the last DISPLAYED
 *   advance — with three exceptions, each of which is "the screen is not asking the viewer
 *   to re-read anything":
 *     (a) NOTHING IS ON SCREEN (blk_n == 0). A caption must never be delayed onto an empty
 *         screen; the floor exists to protect what is already up, and there is nothing to
 *         protect.
 *     (b) THE STEP IS A COMPLETED POP-ON FLIP (`now`). A flip is the source's own deliberate
 *         presentation of finished text and goes up the moment it reaches the front of the
 *         queue. A roll-up backlog queued ahead of it still drains first, at catch-up pace —
 *         those lines are dialogue and are not thrown away to make the flip arrive sooner.
 *     (c) THE FLOOR IS DISABLED (blk_hold_us == 0). Every enqueue is then applied and emitted
 *         at exactly the point pre6 pushed and emitted, which is what makes
 *         PTV_CC_BLOCK_HOLD_MS=0 byte-identical to pre6.
 *
 * An IN-PLACE update of the bottom line (the stall-flushed line a speaker resumed, a pop-on
 * correction) is NOT an advance: no text moves under the viewer's eye, so it goes out at once
 * and does not restart the floor. See cc_block_update_open().
 *
 * WORST-CASE LAG. A line queued with k lines ahead of it displays after the sum of the k+1
 * step intervals in force as the queue drains:
 *
 *     lag(k) = SUM over i = k..0 of step_us(i + 1)
 *
 * where step_us(d) is cc_block_step_us() at depth d. With the shipped constants (HOLD 1500,
 * >=3 => 800, >=6 => 400) an instantaneous burst of 4 lines onto a non-empty screen shows its
 * last line at 0.8 + 0.8 + 1.5 + 1.5 = 4.6 s. The queue can only GROW while the source's
 * sustained line rate exceeds 1/step_us; NTD's is one line per 1.7-5 s against a 1.5 s floor,
 * so it drains in every quiet period and the depth never reaches the second catch-up rung.
 *
 * AT SATURATION (a source completing lines faster than 1/400 ms for long enough to fill
 * PTV_CC_BLOCK_QUEUE_MAX) the depth pegs at 32 and each further enqueue force-emits the oldest
 * step, so the display advances at the ARRIVAL rate with a fixed 32-line backlog: the tail of
 * that backlog reaches the screen 26*0.4 + 3*0.8 + 2*1.5 = ~16 s after the source finished it.
 * No line is discarded even there. This is a storage bound, not a policy, and it is not
 * reachable on any measured channel (adv2 B4 has to synthesise 5 lines/s for 40 s to hit it). */

/* The display half of cc_block_reset(): drop the lines that are up, keep the row being
 * tracked and the queue. blk_sent goes with the lines so an identical block after a
 * replacement still reaches the wire. */
static void cc_block_clear_display(CcTap *t)
{
    int i;
    for (i = 0; i < PTV_CC_BLOCK_MAX_LINES; i++)
        av_freep(&t->blk_line[i]);
    t->blk_n = 0;
    av_freep(&t->blk_sent);
}

/* The floor in force RIGHT NOW: it drops as the backlog grows so the queue drains inside the
 * source's own quiet periods. Never RAISES the configured hold. */
static int64_t cc_block_step_us(const CcTap *t)
{
    if (t->blk_q_n >= PTV_CC_BLOCK_CATCHUP2_N)
        return FFMIN(t->blk_hold_us, PTV_CC_BLOCK_CATCHUP2_US);
    if (t->blk_q_n >= PTV_CC_BLOCK_CATCHUP1_N)
        return FFMIN(t->blk_hold_us, FFMAX(PTV_CC_BLOCK_CATCHUP1_US, t->blk_hold_us / 2));
    return t->blk_hold_us;
}

/* Put the step at the front of the queue on screen: its head entry plus every entry chained
 * to it (head == 0), so a multi-line pop-on flip appears whole. Always returns having freed
 * and removed those entries. */
static void cc_block_apply_step(CcTap *t, int64_t cur_us, char *ttag)
{
    int i, n = 1;

    while (n < t->blk_q_n && !t->blk_q[n].head)
        n++;
    if (t->blk_q[0].replace)
        cc_block_clear_display(t);
    for (i = 0; i < n; i++) {
        cc_block_push_n(t, t->blk_q[i].text, t->blk_q[i].x, t->blk_q[i].hold);
        if (t->blk_q[i].y >= 0)
            t->blk_y = t->blk_q[i].y;
        av_freep(&t->blk_q[i].text);
    }
    memmove(t->blk_q, t->blk_q + n, (size_t)(t->blk_q_n - n) * sizeof(t->blk_q[0]));
    /* clear the vacated tail: the memmove leaves ALIASES of the pointers it just moved down
     * there, and a stale alias past blk_q_n is a double free waiting for someone to widen a
     * loop bound one day. */
    memset(t->blk_q + t->blk_q_n - n, 0, (size_t)n * sizeof(t->blk_q[0]));
    t->blk_q_n -= n;
    /* An advance is a screen CHANGE, so it refreshes the 5 s clear exactly as a stall
     * publication does (1.2.0-pre6): the clear rule is "5 s after the last screen change". */
    t->blk_act_us = cur_us;
    /* The floor restarts only on a step that actually REACHED THE WIRE. A step that emitted
     * nothing — a display-clear step (see the replacement branch), or a push whose rendered
     * block is identical to the one already up — moved no text under the viewer's eye, so
     * making the next real advance wait a full floor behind it would be latency for nothing. */
    if (t->blk_n > 0 && cc_block_emit(t, cur_us, ttag))
        t->blk_disp_us = cur_us;
}

/* Release whatever the floor now allows. Called from every path that can change the state:
 * a frame that carries a caption rect never reaches cc_tap_frame's timers (cc_tap_rect
 * settles it), so the pump cannot live in the timers alone.
 * Returns the number of display steps it released. */
static int cc_block_pump(CcTap *t, int64_t cur_us, char *ttag)
{
    int steps = 0;

    while (t->blk_q_n > 0) {
        if (t->blk_n > 0 && !t->blk_q[0].now && t->blk_hold_us > 0 && t->blk_disp_us &&
            cur_us - t->blk_disp_us < cc_block_step_us(t))
            break;
        cc_block_apply_step(t, cur_us, ttag);
        steps++;
    }
    /* THE DRAIN A SOURCE EDM IS WAITING BEHIND (see cc_tap_rect). The erase itself sits in
     * the deferred-erase slot with the erase timer standing down while cc_block_q_busy();
     * now that the last queued line is on screen the assembly may be dropped and the erase is
     * free to go out at its minimum-display deadline, which the final emit re-armed.
     *
     * THE DISPLAY, AND ONLY THE DISPLAY. cc_block_reset() here was a shipped-in-review bug: it
     * also freed blk_cur and blk_sent, so a source that started a NEW caption while the drain
     * was still running had that caption's tracked row destroyed and its just-displayed block
     * wiped (adv2 B1/B2: the page was left with neither text nor an erase, stuck until the
     * encoder's 10 s backstop). blk_cur is already NULL here — cc_block_reset_tracking() ran at
     * the EDM — and the guard says so out loud: if anything IS tracked, new text arrived, which
     * supersedes the erase, and cc_tap_rect has already cancelled blk_erase_pending. */
    if (t->blk_erase_pending && !t->blk_q_n) {
        t->blk_erase_pending = 0;
        if (!t->blk_cur)
            cc_block_clear_display(t);
    }
    return steps;
}

/* Queue one completed line. `head` starts a new display step (see cc_block_apply_step).
 * The text is stored EXACTLY as the source wrote it; empty rows are kept rather than
 * filtered, because cc_block_push_n() is the one place that decides what "empty" means and
 * a filtered row would break a step's head/replace chain. */
static void cc_block_queue(CcTap *t, const char *text, int x, int y, int hold,
                           int head, int replace, int now, int64_t cur_us, char *ttag)
{
    CcBlkLine *e;
    char *dup;

    /* Storage bound only, and unreachable at any measured line rate (see the WORST-CASE LAG
     * note above). Forcing the oldest step out is the one direction that keeps the no-drop
     * invariant, and it always frees at least one slot, so no second check is needed.
     * RESIDUAL, stated: a multi-row step queued while the queue is already full can have its
     * head forced out before its remaining rows are queued, splitting one pop-on flip across
     * two display steps. It costs a repaint, never a line, and needs a 32-line backlog. */
    if (t->blk_q_n >= PTV_CC_BLOCK_QUEUE_MAX)
        cc_block_apply_step(t, cur_us, ttag);
    if (!(dup = av_strdup(text)))
        return;
    e = &t->blk_q[t->blk_q_n++];
    e->text    = dup;
    e->x       = x;
    e->y       = y;
    e->hold    = hold;
    e->head    = head;
    e->replace = replace;
    e->now     = now;
}

/* Replace the OPEN bottom line wherever it currently lives: still queued (nothing on screen
 * moves, so nothing is emitted) or already displayed (the pre6 in-place update). Returns 1
 * when the caller must emit. */
static int cc_block_update_open(CcTap *t, const char *text, int x, int y)
{
    CcBlkLine *e;
    char *dup;

    if (t->blk_q_n > 0) {
        e = &t->blk_q[t->blk_q_n - 1];
        if (!(dup = av_strdup(text)))
            return 0;
        av_freep(&e->text);
        e->text = dup;
        e->x    = x;
        if (y >= 0)
            e->y = y;
        return 0;
    }
    cc_block_update_bottom(t, text, x);
    return 1;
}

/* ---- the state machine ----
 *
 * ROLL-UP DETECTION RULE (verbatim, because getting it wrong would add latency to channels
 * that are already correct):
 *
 *   A tap enters block assembly only after it has POSITIVELY OBSERVED A ROLL-UP CARRIAGE
 *   RETURN, which is two things together in consecutive snapshots:
 *     (1) GROWTH  — the bottom row's text was seen to gain characters while keeping its
 *                   existing text as a prefix, and
 *     (2) SCROLL  — that exact text then reappeared verbatim on the row DIRECTLY ABOVE the
 *                   new bottom row.
 *   Only a scrolling window produces both. A POP-ON source cannot produce (1) at all: it
 *   builds its caption in the non-displayed memory and flips the whole screen on EOC, so
 *   cc_dec serialises the ACTIVE screen and successive text events never extend one another.
 *   A PAINT-ON source can produce (1) but never (2) — it writes onto the displayed screen
 *   without ever shifting it. And (2) alone can happen on pop-on by coincidence (a caption
 *   whose first line repeats the previous caption's last line), which is why neither half is
 *   sufficient on its own.
 *
 * The latch is per-tap (so multiview slots decide independently), arms once, and does not
 * disarm — see cc_block_reset(). Until it arms, this function returns 0 for every event and
 * the tap behaves exactly as `faithful` does.
 *
 * Returns 1 when block assembly consumed the event (the caller must not also run the
 * faithful debounce on it), 0 to fall through to the pre4 path. */
static int cc_block_feed(CcTap *t, const char *ass, int64_t cur_us, char *ttag)
{
    CcRows rows;
    const char *bottom;
    int bx, by;

    if (cc_rows_parse(&rows, ass) < 0 || rows.n <= 0) {
        cc_rows_free(&rows);
        return 0;                          /* not a shape we understand: leave it alone */
    }
    /* keep the dialog prefix of the real events so ours look identical to cc_dec's */
    {
        const char *txt = cc_ass_text(ass);
        if (txt && (!t->blk_pfx || strncmp(t->blk_pfx, ass, (size_t)(txt - ass)))) {
            av_freep(&t->blk_pfx);
            t->blk_pfx = av_strndup(ass, (size_t)(txt - ass));
        }
    }
    bottom = rows.text[rows.n - 1];
    bx     = rows.x[rows.n - 1];
    by     = rows.y[rows.n - 1];

    if (!t->blk_rollup) {
        /* --- pre-latch: watch only, emit nothing of our own --- */
        if (t->blk_cur && cc_str_extends(bottom, t->blk_cur) &&
            strlen(bottom) > strlen(t->blk_cur))
            t->blk_grew = 1;                                        /* (1) GROWTH */
        if (t->blk_cur && t->blk_cur[0] && t->blk_grew && rows.n >= 2 &&
            cc_str_extends(rows.text[rows.n - 2], t->blk_cur)) {    /* (2) SCROLL */
            t->blk_rollup = 1;
            if (!t->blk_latch_logged) {
                t->blk_latch_logged = 1;
                av_log(NULL, AV_LOG_INFO,
                       "[PTV-CC]%s roll-up window detected — assembling whole-line blocks "
                       "(-cc_style block)\n", cc_tap_tag(t, ttag, sizeof(char[16])));
            }
            /* This very snapshot IS the carriage return: the line we watched grow is
             * finished and sits above the new bottom row. It is therefore also the first
             * sight of the SOURCE'S WINDOW DEPTH — the rows the window occupies — which is
             * what cc_block_hold() turns into the number of completed lines we hold. Seed
             * the block from the rows already on screen, oldest first, then start watching
             * the new bottom row. */
            {
                int first, i;
                cc_block_observe_depth(t, rows.n);
                first = rows.n - 1 - cc_block_hold(t);
                if (first < 0)
                    first = 0;
                /* ONE display step (head on the first row only): the rows the source already
                 * has on screen are what the viewer is looking at, and nothing of ours is up
                 * yet, so the pacing floor lets it through at once (blk_n == 0).
                 *
                 * by == -1 = "this row carried no \pos" (cc_row_strip_pos). cc_block_apply_step
                 * keeps the last known y rather than storing the sentinel — cc_block_build()
                 * would turn it into an explicit \pos(0,0) and move the whole block to the top
                 * of the screen. Unreachable from today's cc_dec, which positions every row. */
                for (i = first; i < rows.n - 1; i++)
                    cc_block_queue(t, rows.text[i], rows.x[i], by, cc_block_hold(t),
                                   i == first, 0, 0, cur_us, ttag);
            }
            av_freep(&t->blk_cur);
            t->blk_cur      = av_strdup(bottom);
            t->blk_cur_x    = bx;
            t->blk_cur_y    = by;
            t->blk_cur_open = 0;
            t->blk_grow_us  = cur_us;
            t->blk_act_us   = cur_us;
            cc_block_pump(t, cur_us, ttag);
            cc_rows_free(&rows);
            return 1;
        }
        av_freep(&t->blk_cur);
        t->blk_cur   = av_strdup(bottom);
        t->blk_cur_x = bx;
        t->blk_cur_y = by;
        cc_rows_free(&rows);
        return 0;                          /* faithful path handles it until we are sure */
    }

    /* --- latched: assemble --- */
    /* The pacing floor may have elapsed since the last frame, and a frame carrying a caption
     * rect never reaches cc_tap_frame's timers (cc_tap_rect settles it), so release here
     * BEFORE this snapshot changes the state. */
    cc_block_pump(t, cur_us, ttag);
    if (t->blk_cur && cc_str_extends(bottom, t->blk_cur)) {
        /* STILL GROWING (or an identical retransmission). The partial NEVER goes on the
         * wire — this is the whole point of the mode. */
        if (strcmp(bottom, t->blk_cur)) {
            av_freep(&t->blk_cur);
            t->blk_cur     = av_strdup(bottom);
            t->blk_grow_us = cur_us;
            t->blk_act_us  = cur_us;
            if (t->blk_cur_open) {
                /* already published by the stall rule and the speaker resumed: update the
                 * bottom line in place rather than pushing a second line for one sentence.
                 * IN-PLACE GROWTH IS NOT AN ADVANCE — no text moves under the viewer's eye —
                 * so it goes out immediately and does not restart the pacing floor. If that
                 * line is itself still queued, the queued entry is what grows and nothing
                 * reaches the wire yet. */
                if (cc_block_update_open(t, bottom, bx, -1))
                    cc_block_emit(t, cur_us, ttag);
            }
        }
        t->blk_cur_x = bx;
        t->blk_cur_y = by;
    } else if (t->blk_cur && t->blk_cur[0] && rows.n >= 2 &&
               cc_str_extends(rows.text[rows.n - 2], t->blk_cur)) {
        /* SCROLLED: the row we were watching moved up, so it is finished. Advance the
         * block — this is the one place a wire update is due in steady-state roll-up, and
         * it is why the cadence becomes line-completion instead of 0.4s.
         *
         * EXTENDS, not equals, and the text that goes into the block is the ROW ABOVE — not
         * blk_cur. cc_dec routinely delivers the last characters of a line together with the
         * carriage return that ends it, so the finished line is usually LONGER than the
         * partial we last saw. Testing for equality there missed the scroll entirely, fell
         * through to the screen-replacement branch and dropped a line out of the block
         * (caught by blocktest T1: "AND WELCOME" vanished between two updates).
         *
         * A carriage return is also where the SOURCE'S WINDOW DEPTH is visible — the number
         * of rows the window occupies — so every scroll feeds cc_block_observe_depth(). */
        int shown = 0;
        cc_block_observe_depth(t, rows.n);
        if (!t->blk_cur_open) {
            /* A NEW completed line = an ADVANCE, so it goes through the pacing queue rather
             * than onto the screen (see the PACING FLOOR header). This is the burst path:
             * a captioner flushing three finished lines inside a second queues three and the
             * viewer gets them one floor apart. */
            cc_block_queue(t, rows.text[rows.n - 2], rows.x[rows.n - 2], by,
                           cc_block_hold(t), 1, 0, 0, cur_us, ttag);
        } else if (cc_block_update_open(t, rows.text[rows.n - 2], rows.x[rows.n - 2], by)) {
            t->blk_y = by >= 0 ? by : t->blk_y;    /* in place: not an advance */
            shown = 1;
        }
        av_freep(&t->blk_cur);
        t->blk_cur      = av_strdup(bottom);
        t->blk_cur_x    = bx;
        t->blk_cur_y    = by;
        t->blk_cur_open = 0;
        t->blk_grow_us  = cur_us;
        t->blk_act_us   = cur_us;
        if (shown)
            cc_block_emit(t, cur_us, ttag);
        cc_block_pump(t, cur_us, ttag);
    } else {
        /* SCREEN REPLACEMENT — the snapshot has no relation to the row we were watching.
         * Reachable as a pop-on flip inside an otherwise roll-up channel (ad breaks do this),
         * as a scene/programme change, and as the first snapshot after a source erase.
         *
         * COMPLETENESS RULE, verbatim:
         *
         *   A screen replacement is COMPLETE CONTENT — every row of it, the bottom one
         *   included, goes on the wire at once — when and only when BOTH of these hold:
         *
         *     (1) A ROLL-UP ROW WAS BEING TRACKED (blk_cur non-empty). After
         *         cc_block_reset() — a source EDM, block mode's own 5 s clear, a rebase —
         *         we know nothing about the state of the source's window, and its next
         *         snapshot routinely arrives with the rows the 608 screen still holds plus
         *         a bottom row that is mid-word (measured on AWE: 2 rows, bottom `an`,
         *         which grew to `and also, a ry`). Nothing tracked => the bottom row is a
         *         partial. This is also what a roll-up window RESTART looks like.
         *
         *     (2) THE NEW BOTTOM ROW IS NOT A CONTINUATION of the tracked row
         *         (cc_str_continues). cc_dec re-renders characters — measured on AWE, a
         *         typewriter apostrophe arrives as U+2019 and is re-sent as U+2018, three
         *         times in 300 s — which breaks the prefix test in the growth branch and
         *         drops a row that is STILL BEING TYPED into this one:
         *         `in the late ’` -> `in the late ‘70s`. Publishing that is a half-written
         *         line on the wire, the one thing this mode exists to prevent.
         *
         *   Otherwise the bottom row is held as a partial and only the rows above it go up,
         *   which is what this branch did before.
         *
         * A pop-on flip was previously held back a row unconditionally: only rows[..n-2]
         * went up and the caption's LAST line waited for the 2.5 s stall timer, so an ad
         * break's one-line "CLOSED CAPTIONING BY..." reached the viewer 2.5 s late and a
         * two-line caption arrived half now, half 2.6 s later. A flip over live roll-up
         * content is finished text by definition, and now goes out whole, at once.
         *
         * RESIDUAL, stated rather than hidden: a pop-on flip arriving when nothing was being
         * tracked (the first caption after an EDM or after the 5 s clear) fails (1) and is
         * still held for the stall timer. Rule (1) is what keeps the no-partials invariant
         * honest, and holding is the safe direction — the cost is latency on a caption, the
         * alternative is a half-word on the wire.
         *
         * The COMPLETE case fills the block to its STORAGE bound rather than the roll-up
         * hold, so a 2-line pop-on survives on an RU2 channel (hold 1) instead of losing its
         * first line; the next roll-up push trims the block back to the hold.
         *
         * blk_depth is NOT re-read here: a screen replacement is not a carriage return, so
         * its row count says nothing about the roll-up window (a pop-on flip inside a
         * roll-up channel routinely shows a different number of rows). The next real scroll
         * measures it again. */
        int complete = t->blk_cur && t->blk_cur[0] &&
                       !cc_str_continues(bottom, t->blk_cur);
        int last     = complete ? rows.n : rows.n - 1;   /* rows that count as FINISHED */
        int hold     = complete ? PTV_CC_BLOCK_MAX_LINES : cc_block_hold(t);
        int first    = last - hold;
        int i;
        if (first < 0)
            first = 0;
        /* PACING POLICY FOR A FLIP, verbatim: a completed pop-on flip is the SOURCE'S OWN
         * deliberate presentation of finished text, so it ignores the floor (`now`) and goes
         * up the moment it reaches the front of the queue — but it does NOT jump the queue.
         * A roll-up backlog queued ahead of it is dialogue the viewer has not seen yet and
         * drains first, at catch-up pace; nothing is dropped in either direction. The whole
         * replacement is ONE display step (head on the first row only), so a two-line pop-on
         * still appears whole.
         *
         * Only the DISPLAY half of pre6's cc_block_reset() is deferred into that step
         * (`replace`); the rest of it described the row being tracked, not the screen, and
         * happens now. The queue is deliberately NOT flushed here — cc_block_reset() would
         * free it. */
        av_freep(&t->blk_cur);
        t->blk_grew = 0;
        for (i = first; i < last; i++)
            cc_block_queue(t, rows.text[i], rows.x[i], by, hold,
                           i == first, i == first, complete, cur_us, ttag);
        if (first >= last) {
            /* NOTHING IN THIS REPLACEMENT IS FINISHED (a one-row snapshot whose bottom row is
             * still a partial — what a roll-up RESTART, and the first snapshot after an EDM,
             * both look like). pre6 dropped the assembly here and emitted nothing.
             *
             * It must NOT be dropped out from under a drain. Clearing it immediately zeroed
             * blk_n while queued lines were still pending, which made the pump's empty-screen
             * rule fire (0.167 s advance, measured on AWE at 77.8/136.7/148.9 s) and put a
             * paragraph's closing line on screen ALONE instead of paired with the line above
             * it. So the clear is queued like everything else — a step that carries `replace`
             * and no text: it clears the assembly after the backlog has been seen, emits
             * nothing itself, and (emitting nothing) does not restart the floor. */
            cc_block_queue(t, "", -1, by, hold, 1, 1, 0, cur_us, ttag);
        }
        t->blk_cur      = av_strdup(bottom);
        t->blk_cur_x    = bx;
        t->blk_cur_y    = by;
        /* OPEN when the bottom row already went up: a flip the source then extends (it does
         * happen — a pop-on caption corrected in place) updates that line rather than
         * pushing a duplicate, and neither the stall timer nor a source EDM re-publishes it. */
        t->blk_cur_open = complete;
        t->blk_grow_us  = cur_us;
        t->blk_act_us   = cur_us;
        cc_block_pump(t, cur_us, ttag);
    }
    cc_rows_free(&rows);
    return 1;
}

/* The two block-mode timers, run once per frame from cc_tap_frame's timer section.
 * Returns 1 when it emitted something (the caller stops there, like the other timers). */
static int cc_block_timers(CcTap *t, int64_t cur_us, char *ttag)
{
    /* PACING FIRST: a queued line whose floor has elapsed goes up before the stall and clear
     * rules look at the state. Returning 1 on a release costs at most one frame of the other
     * timers and keeps the "one emission settles the frame" shape the callers rely on. */
    if (cc_block_pump(t, cur_us, ttag))
        return 1;
    /* STALL: a line that stopped growing mid-sentence is finished as far as the viewer is
     * concerned — publish it, but keep it open so a resuming speaker extends it in place
     * instead of starting a second line. Like any completed line it is an ADVANCE and joins
     * the pacing queue; the OPEN flag is set now, so a speaker resuming while it is still
     * queued extends the queued entry (cc_block_update_open) rather than adding a line. */
    if (t->blk_cur && !t->blk_cur_open && cc_row_content(t->blk_cur) &&
        t->blk_grow_us && cur_us - t->blk_grow_us >= PTV_CC_BLOCK_STALL_US) {
        cc_block_queue(t, t->blk_cur, t->blk_cur_x, t->blk_cur_y, cc_block_hold(t),
                       1, 0, 0, cur_us, ttag);
        t->blk_cur_open = 1;
        cc_block_pump(t, cur_us, ttag);
        /* This publication IS screen activity: without this, the CLEAR below measures its
         * 5 s from the last source character and fires exactly CLEAR-STALL = 2.5 s after
         * the block just put up — and a speaker resuming around then repaints the same
         * block, a viewer-visible text->blank->same-text blink (measured on NTD, first
         * live block-mode channel: 4 blinks/150 s, every one at +2.502 s). The clear rule
         * is "5 s after the last screen CHANGE", and this is one. */
        t->blk_act_us = cur_us;
        return 1;
    }
    /* CLEAR: no new characters anywhere for PTV_CC_BLOCK_CLEAR_US. A roll-up source almost
     * never sends an EDM (measured on NTD/Weather_nation/Newsmax2: zero), so without this the
     * block would sit on screen until the next speaker — or until the encoder's 10s stale
     * timer, which is a backstop, not a presentation rule. Synthesised as a source-shaped
     * erase and handed to the SAME deferred-erase machinery, so the minimum-display rule
     * still protects the last block — but NOT counted as a source erase (the `src` argument
     * of cc_tap_hold_erase): eheld= means "the source asked for a blank screen early", and
     * this one is ours. */
    /* NOT while lines are still queued: queued lines are pending screen activity, and the
     * clear would blank the page the moment before they reach it. blk_act_us is refreshed by
     * every displayed advance (cc_block_apply_step), so the 5 s is measured from the last
     * screen CHANGE under pacing exactly as it is without it. */
    if (t->blk_n > 0 && t->blk_act_us && !cc_block_q_busy(t) &&
        cur_us - t->blk_act_us >= PTV_CC_BLOCK_CLEAR_US) {
        /* the dialog prefix with an EMPTY text field = what a source erase looks like coming
         * out of cc_dec (see cc_ass_has_text). Roomy: a truncated prefix would lose the 8th
         * comma and then read as CONTENT, not as an erase. */
        char erase[160];
        snprintf(erase, sizeof erase, "%s", t->blk_pfx ? t->blk_pfx : "0,0,Default,,0,0,0,,");
        cc_block_reset(t);
        t->blk_act_us = 0;                 /* armed once per block */
        cc_tap_hold_erase(t, erase, 0,
                          t->shown_since_us != AV_NOPTS_VALUE
                              ? t->shown_since_us + PTV_CC_MIN_DISPLAY_US : cur_us,
                          0);          /* OURS, not the source's: eheld= must not count it */
        return 0;                          /* the erase timer below puts it on the wire */
    }
    return 0;
}

/* Classify and act on ONE cc_dec rect (see the two branches' own comments).
 *
 * Returns 1 when this rect settled the frame — the caller must then skip the debounce/erase
 * timers, exactly as the single-rect code did with its `goto strip`. Returns 0 to carry on.
 *
 * `ass` points into the AVSubtitle, which the caller still owns: every path here COPIES it. */
static int cc_tap_rect(CcTap *t, const char *ass, int end_ms, int64_t cur_us, char *ttag)
{
    CcEvent ev = { NULL, cur_us, (uint32_t)end_ms, PTV_CC_ERASE };
    char *rw = NULL;

    if (cc_ass_has_text(ass)) {
        /* -cc_style block: new text supersedes a deferred clear here exactly as it does
         * below, and it must be dropped BEFORE the block emits — otherwise cc_block_emit's
         * re-arm would park that stale clear on the block that just went up. Once the
         * roll-up latch has armed, cc_block_feed() owns this path entirely; before it arms
         * it only watches and returns 0, so `faithful` and an unlatched source run the
         * identical pre4 code below. */
        if (t->style == PTV_CC_STYLE_BLOCK) {
            av_freep(&t->erase_ass);
            /* ...and with it the DRAIN that erase was waiting for. blk_erase_pending outliving
             * the erase it belongs to was a shipped-in-review bug: the drain then completed
             * against an erase that no longer existed and dropped the assembly under the new
             * caption. The queued lines themselves are untouched — they are dialogue, and they
             * keep advancing into whatever block this new text builds. */
            t->blk_erase_pending = 0;
            if (cc_block_feed(t, ass, cur_us, ttag))
                return 1;
        }
        /* 2.0.0 T-023(b): a pop-on caption is re-flowed to the teletext row when that saves a row or a one-word row */
        if (g_cc_rewrap && t->mode608 == 1 && (rw = cc_rewrap(ass))) {
            if (t->rw_n++ < 3)
                av_log(NULL, AV_LOG_INFO, "[PTV-CC]%s pop-on caption re-wrapped to %d columns: \"%s\" -> \"%s\" "
                       "(PTV_CC_NO_REWRAP=1 disables; first 3 logged)\n", cc_tap_tag(t, ttag, sizeof(char[16])),
                       CC_TTX_COLS, cc_ass_text(ass), cc_ass_text(rw));
            ass = rw;
        }
        /* DEBOUNCE (see PTV_CC_DEBOUNCE_US): buffer it. Only a CHANGE restarts the
         * silence timer — an identical retransmission must not keep the caption
         * pending forever. */
        if (!t->pend_ass || strcmp(t->pend_ass, ass)) {
            if (!t->pend_ass)
                t->pend_first_us = cur_us;        /* new pending cycle */
            av_freep(&t->pend_ass);
            t->pend_ass = av_strdup(ass);
            t->pend_changed_us = cur_us;
            t->pend_end_ms = end_ms;
        }
        /* New text supersedes a deferred clear: the page is about to be replaced, so
         * emitting the erase first would only insert a blank flash. (Also how an
         * [EDM, chars] pair in ONE frame resolves: the erase this frame just held is
         * cancelled by the text that followed it.) */
        av_freep(&t->erase_ass);
        av_free(rw);
        return 0;
    }

    /* Source erase (EDM/EOC). DEFER it if the page has not had its minimum time on
     * screen: a roll-up clears rows constantly, and obeying every clear reduced real
     * captions to 0.3-0.6s of display. Deferring, not dropping — dropping left the
     * page up until the next caption arrived (measured max page life 6.6s vs the
     * source's 3.5s, blank-gap median 0.04s vs 0.34s), i.e. we kept showing text the
     * source had already cleared. The timer in the caller emits it; a real caption
     * cancels it. */
    /* NOTE shown_since_us is AV_NOPTS_VALUE until a page has actually gone up (and
     * again after a timeline rebase): no page on screen => no minimum to enforce. */
    /* -cc_style block: the source asked for a blank screen.
     *
     * The row still being typed when that clear arrived is the LAST LINE THE VIEWER HEARD,
     * and it has not been published yet — a roll-up paragraph's closing line never scrolls,
     * so nothing but the 2.5s stall rule would ever finish it, and the source's EDM
     * routinely beats that. Publish it FIRST, which is the same rule the faithful path
     * applies to its pending caption below. Without this the closing line of every
     * paragraph was silently dropped: measured on AWE, 7 sentence-final lines ('the very
     * best of the best.', 'on the border of Argentina.', ...) present in the faithful wire
     * and absent from the block one.
     *
     * The clear itself then takes the unchanged pre4 path below, so it is still deferred
     * against this block's minimum display — an explicit EDM clears exactly as it does
     * today, block mode or not. */
    if (t->style == PTV_CC_STYLE_BLOCK) {
        if (t->blk_rollup && t->blk_cur && !t->blk_cur_open && cc_row_content(t->blk_cur)) {
            cc_block_queue(t, t->blk_cur, t->blk_cur_x, t->blk_cur_y, cc_block_hold(t),
                           1, 0, 0, cur_us, ttag);
            cc_block_pump(t, cur_us, ttag);
        }
        /* DRAIN, THEN ERASE (pacing floor). Lines still queued are a paragraph's closing
         * lines that the viewer has never seen — they keep advancing at catch-up pace and
         * the erase waits its turn behind them: the deferred-erase slot holds it, the erase
         * timer stands down while cc_block_q_busy(), and cc_block_pump() drops the assembly
         * once the last one is on screen. Without the floor the queue is empty here and this
         * is pre6's unconditional reset. */
        cc_block_reset_tracking(t);        /* at once, drain or no drain: see its comment */
        if (cc_block_q_busy(t))
            t->blk_erase_pending = 1;
        else
            cc_block_reset(t);
    }
    if (t->blk_erase_pending) {
        cc_tap_hold_erase(t, ass, end_ms,
                          t->shown_since_us != AV_NOPTS_VALUE
                              ? t->shown_since_us + PTV_CC_MIN_DISPLAY_US : cur_us, 1);
        return 1;
    }
    if (t->shown_since_us != AV_NOPTS_VALUE &&
        cur_us - t->shown_since_us < PTV_CC_MIN_DISPLAY_US) {
        cc_tap_hold_erase(t, ass, end_ms, t->shown_since_us + PTV_CC_MIN_DISPLAY_US, 1);
        return 1;
    }
    /* Whatever is pending was on screen up to now, so it must go out BEFORE the
     * clear, otherwise a caption that ends the moment it completes is never seen.
     * Sending both back-to-back is not enough: that gave the caption ZERO display
     * time (measured on the wire, caption and clear 90 ticks = 1ms apart, 2/61 cues
     * on TruBLU). Put the page up now and hold the clear for its minimum display,
     * exactly like an early erase. */
    if (t->pend_ass) {
        cc_tap_flush_pending(t, cur_us, ttag);
        cc_tap_hold_erase(t, ass, end_ms, cur_us + PTV_CC_MIN_DISPLAY_US, 1);
        return 1;
    }
    av_freep(&t->erase_ass);              /* this erase supersedes any deferred one */
    ev.ass = av_strdup(ass);
    cc_tap_send(t, &ev, ttag);
    return 1;
}

static void cc_tap_frame(CcTap *t, AVFrame *frame, AVRational ist_tb)
{
    AVFrameSideData *sd;
    char ttag[16];
    AVSubtitle sub = { 0 };
    CcEvent ev = { NULL, AV_NOPTS_VALUE, 0, PTV_CC_KEEPALIVE };
    int64_t cur_us;
    int got = 0;

    if (!t->dec || !t->q)
        goto strip;
    if (frame->best_effort_timestamp != AV_NOPTS_VALUE)
        cur_us = av_rescale_q(frame->best_effort_timestamp, ist_tb, AV_TIME_BASE_Q);
    else if (t->last_src_us != AV_NOPTS_VALUE)
        cur_us = t->last_src_us;   /* An unstamped frame still carries its 608 pair, and
                                    * cc_dec is stateful: DECODE it on the previous frame's
                                    * stamp rather than dropping the pair. The emitter's
                                    * monotone bump handles the repeated stamp; only the
                                    * placement is approximate, and only for that frame. */
    else
        goto strip;                /* nothing stamped yet: no timeline to place it on at all */

    /* A backward source step this large is a rebased/glued timeline (LAYERA, wrap edge,
     * splice): the half-assembled caption inside cc_dec belongs to the old one, and the
     * keepalive phase is meaningless. Drop both. */
    if (t->last_src_us != AV_NOPTS_VALUE && cur_us < t->last_src_us - PTV_CC_BACKSTEP_US) {
        avcodec_flush_buffers(t->dec);
        t->last_evt_us = AV_NOPTS_VALUE;
        /* erase_due_us was computed on the OLD timeline: keeping it would either fire the
         * clear at once or park it unreachably far ahead. Drop it with the rest — and with
         * shown_since_us, which is on that same dead timeline: leaving it there makes
         * cur_us - shown_since_us negative for the whole size of the step (6.5s typical,
         * 79s measured), so EVERY clear would be deferred to a deadline that is never
         * reached and source clears would be silently lost until the encoder's 10s stale
         * timeout — ccheld climbing with cclate flat. */
        av_freep(&t->erase_ass);
        t->shown_since_us = AV_NOPTS_VALUE;
        /* -cc_style block: the half-assembled block belongs to the old timeline too, and its
         * stall/clear deadlines are on that dead axis. The roll-up LATCH deliberately
         * survives — a glued timeline does not change how the channel captions. */
        cc_block_reset(t);
        t->blk_grow_us = t->blk_act_us = 0;
        atomic_fetch_add_explicit(&g_cc_reset, 1, memory_order_relaxed);
        av_log(NULL, AV_LOG_INFO,
               "[PTV-CC]%s source pts stepped back %"PRId64"ms — cc_dec state reset\n",
               cc_tap_tag(t, ttag, sizeof ttag), (t->last_src_us - cur_us) / 1000);
    }
    t->last_src_us = cur_us;

    sd = av_frame_get_side_data(frame, AV_FRAME_DATA_A53_CC);
    if (sd && sd->size >= 3) {
        AVPacket *cc_pkt = av_packet_alloc();
        int k, real = 0;
        /* 2.0.0 T-023(b): follow the caption mode exactly as cc_dec reads it (field 1, valid 608 pair, low byte odd
         * parity, control codes 0x14/0x15 + RCL / RU2-4 / RDC / TR, RTD) — the re-wrap applies to pop-on only */
        for (k = 0; k + 2 < sd->size; k += 3) {
            const uint8_t *c3 = sd->data + k;
            int hi = c3[1] & 0x7f, lo = c3[2] & 0x7f;
            if (!(c3[0] & 4) || (c3[0] & 3) != 0 || !(av_popcount(c3[2]) & 1))
                continue;
            real |= hi | lo;                       /* null padding is no caption */
            if (!(av_popcount(c3[1]) & 1))
                continue;
            if (hi != 0x14 && hi != 0x15)          /* 0x1c = the second channel (CC2): cc_dec shows the first */
                continue;
            if (lo == 0x20)                        t->mode608 = 1;   /* RCL: pop-on */
            else if (lo >= 0x25 && lo <= 0x27)     t->mode608 = 2;   /* RU2-4: roll-up */
            else if (lo == 0x29)                   t->mode608 = 3;   /* RDC: paint-on */
            else if (lo == 0x2a || lo == 0x2b)     t->mode608 = 4;   /* RTD: text */
        }
        atomic_fetch_add_explicit(&g_cc_a53, 1, memory_order_relaxed);
        if (real)
            atomic_fetch_add_explicit(&g_cc_real, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_cc_a53_in[t->slot], 1, memory_order_relaxed);
        /* T-678: only the pairs that carry data. Since December 2026 cc_dec takes a picture without one (cc_valid 0) for a
         * loss of data: 45 blank the screen, and only 15 good ones in a row bring it back, which a source that sends its
         * pairs on every other picture (59.94 fps) never has. A pair with a bad second byte was never read. */
        if (cc_pkt && av_new_packet(cc_pkt, sd->size) >= 0) {
            int n = 0;
            for (k = 0; k + 2 < sd->size; k += 3)
                if ((sd->data[k] & 7) == 4 && (av_popcount(sd->data[k + 2]) & 1)) {
                    memcpy(cc_pkt->data + n, sd->data + k, 3);
                    n += 3;
                }
            av_shrink_packet(cc_pkt, n);
        }
        if (cc_pkt && cc_pkt->size) {
            int ret;
            cc_pkt->pts = cur_us;                 /* cc_dec pkt_timebase is AV_TIME_BASE_Q */
            sub.pts     = cur_us;
            ret = avcodec_decode_subtitle2(t->dec, &sub, &got, cc_pkt);
            if (ret < 0) {
                /* counted and reported, NOT swallowed — a source whose 608 pairs are
                 * consistently rejected is a real defect, and cc= going flat with ccerr=
                 * climbing is what says so. */
                int64_t nw = av_gettime_relative();
                got = 0;
                atomic_fetch_add_explicit(&g_cc_err, 1, memory_order_relaxed);
                if (nw - t->err_log_us > 10000000) {       /* one line per 10s */
                    t->err_log_us = nw;
                    av_log(NULL, AV_LOG_WARNING, "[PTV-CC]%s EIA-608 decode error: %s\n",
                           cc_tap_tag(t, ttag, sizeof ttag), av_err2str(ret));
                }
            }
        }
        av_packet_free(&cc_pkt);
    }
    if (got && sub.num_rects > 0) {
        /* EVERY rect, IN ORDER — not just rect 0. cc_dec usually emits one rect per
         * subtitle, but it can emit several for a single A53 frame (an EDM followed by the
         * next screen's characters is the reachable case), and reading only rect 0 there
         * classified the whole packet by the ERASE and threw the text away. Each rect is one
         * event, so the pair resolves the same way it would across two frames.
         *
         * A rect is forwarded verbatim EITHER WAY — a text-bearing caption and a source
         * erase (an empty text field, see cc_ass_has_text) differ only in how we count them.
         * The encoder reads the same rect and answers with a page update or a page erase;
         * sending a zero-rect subtitle in the erase case instead would be WRONG, because
         * zero rects is the keepalive contract and only erases after the encoder's 10s
         * timeout. */
        int end_ms = (sub.end_display_time == UINT32_MAX ||
                      sub.end_display_time > PTV_CC_MAX_DISPLAY_MS)
                     ? PTV_CC_MAX_DISPLAY_MS : sub.end_display_time;
        int settled = 0, screens = 0;
        unsigned ri = 0;
        char *ass;

        /* ANY rect settling settles the frame — `|=`, not `=`. Plain assignment made the
         * decision belong to whichever rect happened to come LAST, which is an accident, not a
         * rule: on the reachable [erase, text] pair the erase settled and the text then reset
         * the flag to 0. The timers below are per-FRAME, and the point of `settled` is "this
         * frame's rects have already been acted on, do not also run them" — so it must be
         * sticky. Behaviourally this only delays a debounce/erase check by one frame (~33ms)
         * in the mixed case; the pending text still flushes on the next frame's timers. */
        while ((ass = cc_next_screen(&sub, &ri))) {
            settled |= cc_tap_rect(t, ass, end_ms, cur_us, ttag);
            av_free(ass);
            screens++;
        }
        if (screens > 1) {
            atomic_fetch_add_explicit(&g_cc_mrect, 1, memory_order_relaxed);
            if (!t->mrect_warned) {
                t->mrect_warned = 1;
                av_log(NULL, AV_LOG_INFO,
                       "[PTV-CC]%s cc_dec emitted %d screens for one frame — all of them are "
                       "processed in order (see mrect= on the done line)\n",
                       cc_tap_tag(t, ttag, sizeof ttag), screens);
            }
        }
        avsubtitle_free(&sub);
        if (settled)
            goto strip;
    } else {
        /* Belt-and-braces. avcodec_decode_subtitle2 already frees on its own error paths
         * (and avsubtitle_free memsets, so this is a no-op, never a double free); what it
         * genuinely covers is got != 0 with no usable rect 0, which the branch above skips.
         * Cheap insurance on a path that runs for months. */
        avsubtitle_free(&sub);
    }

    /* --- the timers --- */
    /* -cc_style block, FIRST: the stall rule can finish a line and put the block up, and the
     * 5s clear rule arms a synthesised erase that the erase timer immediately below then
     * delivers under the normal minimum-display rule. */
    if (t->style == PTV_CC_STYLE_BLOCK && t->blk_rollup &&
        cc_block_timers(t, cur_us, ttag))
        goto strip;
    /* A deferred source erase whose minimum-display time has now elapsed. A caption CAN be
     * pending at the same time — the clear was deferred against the OUTGOING page's clock,
     * so its deadline can fall before the debounce timer of text that arrived after it. The
     * pending page goes out FIRST (source order: the text preceded the clear) and the clear
     * is re-armed against it, same rule as the immediate-erase path above. */
    /* cc_block_q_busy(): -cc_style block with the pacing floor holding completed lines the
     * viewer has not seen yet. The clear waits for them (see cc_tap_rect's drain rule); it is
     * always 0 in `faithful` and with the floor disabled. */
    if (t->erase_ass && cur_us >= t->erase_due_us && !cc_block_q_busy(t)) {
        if (t->pend_ass) {
            cc_tap_flush_pending(t, cur_us, ttag);
            cc_tap_hold_erase(t, NULL, 0, cur_us + PTV_CC_MIN_DISPLAY_US, 0);
        } else {
            CcEvent ee = { t->erase_ass, g_vmap ? FFMIN(cur_us, t->erase_due_us) : cur_us,   /* T-100: when it was due */
                           t->erase_end_ms, PTV_CC_ERASE, 1 };
            t->erase_ass = NULL;
            cc_tap_send(t, &ee, ttag);        /* cclate= is counted in the emitter */
        }
        goto strip;
    }
    if (t->pend_ass &&
        (cur_us - t->pend_changed_us >= PTV_CC_DEBOUNCE_US ||     /* text went quiet */
         cur_us - t->pend_first_us   >= PTV_CC_DEADLINE_US)) {    /* roll-up deadline */
        cc_tap_flush_pending(t, cur_us, ttag);
        /* A clear still held from the PREVIOUS page applies to this one too (the source
         * asked for a blank screen), but it must not wipe it after a few ms: re-arm it on
         * the new page's own minimum display. Without this, an erase that arrived while
         * this text was already buffered fired at the old page's deadline and the new
         * caption lasted as little as 50ms. */
        cc_tap_hold_erase(t, NULL, 0, cur_us + PTV_CC_MIN_DISPLAY_US, 0);
        goto strip;
    }
    if (t->last_evt_us == AV_NOPTS_VALUE) {
        t->last_evt_us = cur_us;                  /* phase the cadence on the first frame */
        goto strip;
    }
    if (t->pend_ass || cur_us - t->last_evt_us < PTV_CC_KEEPALIVE_US)
        goto strip;                               /* don't keepalive over a pending caption */
    ev.src_us = cur_us;                           /* ass == NULL => zero-rect keepalive */
    cc_tap_send(t, &ev, ttag);

strip:
    /* ALWAYS, on every path: both h264_nvenc (a53_cc, default on) and h264_videotoolbox
     * re-inject this side data as SEI, which would duplicate the captions on the output
     * AND stamp them on the source timeline. */
    av_frame_remove_side_data(frame, AV_FRAME_DATA_A53_CC);
}

/* Hand a decoded frame downstream: straight to the jitter buffer, or through the
 * filter graph first. Source PTS is preserved (frame->pts) so the output thread's
 * content-PTS A/V anchoring still holds across the filter.
 *
 * §13 deep-prime channels (deep_prime_packets>0): rung 0 (the master/house-clock rung) pushes
 * LOSSLESS/BLOCKING for the WHOLE run (not just startup), so the decoder back-pressures on
 * frame_q[0] -> stays paced to the house clock -> the deep cushion stays parked in video_q
 * (a fast decoder can't race it into the 48-frame frame_q and drop it). Consequences, intended:
 *   - the drop-newest backstop moves from frame_q[0] to the (deeper) video_q cap on sustained overload;
 *   - back-pressure chains rung0-output -> decoder -> video_q -> demux -> input, so a rung-0
 *     output/mux/gate stall becomes INPUT packet loss on these channels (right trade for bursty inputs).
 * Non-master rungs keep drop-newest (stall-isolated). Default (deep_prime_packets==0) = d->live everywhere. */
/* 2.0.0 T-324: may this decoded frame end the hold? A hold whose input sent damaged video ends only after the video has
 * played cleanly for g_hold_clean_us: no corrupt packet, frame or decode error, no wall pause over 500 ms, and no frame missing
 * (consecutive frames more than 1.5 source frame spacings apart — after heavy loss the decoder's references stay broken
 * for a while and it drops frames without an error: every 4th one on the Cinestar 50 % seed 2). Until then the frames are
 * discarded and the output stays on its hold picture and silence. Under heavy loss a decodable fragment ended the hold,
 * the video then waited 3.3 s for a keyframe outside it and the output clock leapt over the gap (a 4.1 s video PTS hole;
 * 5.8 s on the canary). A clean outage (stop, kill, burst) returns at its first frame as before. The missed content is
 * skipped: the channel resumes at live, picture and sound together. */
static int hold_clean_pass(DecodeCtx *d, const AVFrame *frame)
{
    int64_t hid, dw, now = av_gettime_relative(), dt = 0;
    int gap;
    dw = atomic_load_explicit(&g_vcorrupt_wc, memory_order_relaxed);   /* corrupt data, not timeline steps: a clean
                                                                     * outage's return steps the labels too */
    if (frame->best_effort_timestamp != AV_NOPTS_VALUE) {
        int64_t pts = av_rescale_q(frame->best_effort_timestamp, d->ist_tb, AV_TIME_BASE_Q);
        if (d->hc_last_pts != AV_NOPTS_VALUE)
            dt = pts - d->hc_last_pts;
        if (dt >= 5000 && (!d->hc_min_dt || dt < d->hc_min_dt) && !ptv_src_holding() && (!dw || now - dw > 5000000))
            d->hc_min_dt = dt;           /* the source's frame spacing: the smallest step of steady, undamaged video
                                          * (a damaged field decodes 20 ms from its neighbour on 1080i25) */
        d->hc_last_pts = pts;
    }
    if (!g_hold_clean_us || !ptv_src_holding())
        return 1;
    hid = atomic_load_explicit(&g_src_hold_start, memory_order_relaxed);
    if (hid != d->hc_hold_id) {
        d->hc_hold_id = hid; d->hc_since = d->hc_flag_since = d->hc_last = 0; d->hc_drop = d->hc_passed = 0;
    }
    if (!hid || dw < hid || d->hc_passed ||
        atomic_load_explicit(&g_vcorrupt_n, memory_order_relaxed) -
        atomic_load_explicit(&g_hold_vcorrupt_n0, memory_order_relaxed) < PTV_HOLD_DMG_MIN)
        return 1;                        /* no damage since the hold began: a clean outage — whose return carries ONE
                                          * corrupt packet (the cut PES at the gap edge, T-074; measured on gap_20,
                                          * burstjump); 50 % loss carries hundreds during the hold */
    gap = d->hc_min_dt && (dt <= 0 || dt > d->hc_min_dt * 3 / 2);   /* a frame missing (or out of order) */
    if (!d->hc_flag_since || dw >= d->hc_flag_since || now - d->hc_last > 500000)
        d->hc_flag_since = d->hc_since = now;   /* damage or a pause: both runs restart at this frame */
    else if (gap)
        d->hc_since = now;               /* the frame run restarts */
    d->hc_last = now;
    if (now - d->hc_since >= g_hold_clean_us || now - d->hc_flag_since >= 5 * g_hold_clean_us) {
        av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 damaged input: %d frames discarded until the video played cleanly "
               "%.1f s%s — the hold ends now (PTV_HOLD_CLEAN_MS=0 reverts)\n", d->hc_drop, g_hold_clean_us / 1e6,
               now - d->hc_since >= g_hold_clean_us ? "" : " (no corrupt data for 5x that, frames still irregular)");
        d->hc_passed = 1;                /* pass the rest of this hold's frames */
        return 1;
    }
    d->hc_drop++;
    return 0;
}

/* 2.2.1 T-482: wait while the master queue holds the published limit (see g_fq_bp_lim). A master that takes no picture
 * for 2 s (an output stall) releases it until the queue is below the limit again: the old drop-oldest backstop. */
static void fq_backpressure(DecodeCtx *d)
{
    int64_t t0 = 0;
    int lim;
    if (!d->live || !d->frame_q[0])
        return;
    while ((lim = atomic_load_explicit(&g_fq_bp_lim, memory_order_relaxed)) > 0 &&
           av_thread_message_queue_nb_elems(d->frame_q[0]) >= lim) {
        int64_t nw = av_gettime_relative();
        if (d->bp_off)
            return;
        atomic_store_explicit(&g_fq_bp_wait, 1, memory_order_relaxed);
        if (!t0)
            t0 = nw;
        else if (nw - t0 > 2000000) {
            d->bp_off = 1;
            atomic_store_explicit(&g_fq_bp_wait, 0, memory_order_relaxed);
            av_log(NULL, AV_LOG_WARNING, "[PTV-FQBP] the output took no picture for 2 s with %d queued — "
                   "back-pressure released until the queue drains\n", lim);
            return;
        }
        av_usleep(2000);
    }
    atomic_store_explicit(&g_fq_bp_wait, 0, memory_order_relaxed);
    d->bp_off = 0;
}

/* a source picture that left the graph, onto rung i's queue */
void ptv_graph_push(DecodeCtx *d, int i, AVFrame *out)
{
    int lossless = i == 0 && (d->deep_prime_packets > 0 || atomic_load_explicit(&g_bank_pkts, memory_order_relaxed) > 0 ||
                              ptv_fq_startup_lossless());
    if (i == 0)
        atomic_store_explicit(&g_fq0_tail_pts, out->pts, memory_order_relaxed);
    push_frame_q(d->frame_q[i], lossless ? 0 : d->live, &d->framedrop[i], out);
}

static void emit_video(DecodeCtx *d, AVFrame *frame, AVFrame *filt)
{
    int i;
    fq_backpressure(d);
    if (!hold_clean_pass(d, frame)) {
        av_frame_unref(frame);
        return;
    }
    /* 2.2.1 T-474: a picture that CONTINUES the last real pre-hold picture (within two picture steps) while the hold already
     * shows bars / black is the pre-gap PES tail lavf hands out with the first post-gap packet (T-074): it ends the hold
     * (the state machine needs it) but its PICTURE was the old frozen one flashed back on air after the bars (1 picture on
     * a plain 12 s hole; 9 when the return came in a new rendition: the tail + its dups + the T-469 repeats of it). It
     * keeps its time and its place; it carries the hold's picture. (Dropping it instead broke the rejoin: rc4-dev4.) */
    /* only while still holding: after a STOP/CONT the returning content CONTINUES the pre-gap timeline (delayed, not
     * lost) — carrying the hold picture on every continuing frame put bars on air for good (rc4-dev9: sync_stop_10 /
     * kill_return_20 live share 0.01). Residual: a return in a new rendition keeps one stale picture (vt-vsw-bars) */
    if (!ptv_src_holding())
        d->hr_tail_said = 0;
    if (g_hold_render && d->hr_real_set && d->hr_dur > 0 && ptv_src_holding() && !ptv_standby() &&
        ptv_hold_bars_pic(d, frame)) {
        int64_t dt = frame->best_effort_timestamp - d->hr_real_pts;
        if (frame->best_effort_timestamp != AV_NOPTS_VALUE && dt > 0 && dt <= 2 * d->hr_dur) {
            AVFrame *bp = ptv_hold_bars_pic(d, frame);
            AVFrame *rp = bp ? av_frame_clone(bp) : NULL;
            if (rp && av_frame_copy_props(rp, frame) >= 0) {
                if (!d->hr_tail_said++)        /* T-486: once per hold (it was one line per picture) */
                    av_log(NULL, AV_LOG_INFO, "[PTV-SRC] in0 pre-gap pictures after the bars (the first +%.0f ms after "
                           "the last one shown) carry the hold picture\n", av_q2d(d->ist_tb) * dt * 1000.0);
                av_frame_side_data_free(&rp->side_data, &rp->nb_side_data);
                rp->opaque = NULL;
                av_frame_unref(frame);
                av_frame_move_ref(frame, rp);
            }
            av_frame_free(&rp);
        }
    }
    {   /* 2.0.0-pre9.4 (T-083): a frame decoded within 5 s of corrupt video is damage-era — the output clock fills a
         * content gap in front of it (frames lost); in front of any other frame a gap is the old leap (a backlog drain,
         * a start-up probe wait: filling there held a full frame queue against the servo — 2 s moving / 10 s frozen).
         * Per FRAME, so every rung decides alike (metadata survives the graph and the split). */
        int64_t dw = atomic_load_explicit(&g_vdmg_wc, memory_order_relaxed);
        if (dw && av_gettime_relative() - dw < 5000000)
            av_dict_set(&frame->metadata, "ptv_dmg", "1", 0);
    }
    /* 2.2.2 T-498: the picture's serial — every rung's copy of this picture carries it (as ptv_dmg above), so a follower
     * rung finds in its own queue the picture the master shows */
    if (g_rung_follow && d->n_rung > 1)
        av_dict_set_int(&frame->metadata, "ptv_seq", ++d->rf_seq, 0);
    if (!d->filtering)                   /* (with a graph: the FITTED picture, below — T-469) */
        ptv_hold_note_frame(d, frame);   /* 2.0.0-pre9: the freeze picture + render timeline (T-078/T-079) */
    if (!d->filtering) {                 /* no graph: clone the decoded frame to each rung */
        if (frame->best_effort_timestamp != AV_NOPTS_VALUE)   /* source time in ist_tb (== out_tb) */
            frame->pts = frame->best_effort_timestamp;
        atomic_fetch_add_explicit(&g_rf_fo_begun, 1, memory_order_release);   /* T-498 */
        for (i = 0; i < d->n_rung; i++) {
            AVFrame *out;
            if (i == d->n_rung - 1) { out = av_frame_alloc(); if (out) av_frame_move_ref(out, frame); }
            else                    { out = av_frame_clone(frame); }
            if (out && i == 0) atomic_store_explicit(&g_fq0_tail_pts, out->pts, memory_order_relaxed);
            if (out) push_frame_q(d->frame_q[i], ((d->deep_prime_packets > 0 || atomic_load_explicit(&g_bank_pkts, memory_order_relaxed) > 0 || ptv_fq_startup_lossless()) && i == 0) ? 0 : d->live, &d->framedrop[i], out);
            else if (i == d->n_rung - 1) av_frame_unref(frame);
        }
        atomic_store_explicit(&g_rf_fo_done, atomic_load_explicit(&g_rf_fo_begun, memory_order_relaxed), memory_order_release);
        return;
    }
    {   /* 2.0.0 T-373: a picture in another size / format than the graph was built for is damage (a bit-flipped SPS
         * decoded one 16x640 picture in a 640x360 stream): bwdif failed on it, lavfi closed the link for good and
         * every later frame vanished — the picture froze for the rest of the run. Dropped like a lost frame (the
         * output repeats through it).
         * T-406: a source that changes its size for real (an adaptive-bitrate origin switching renditions: glo-3
         * Stingray 256x144 / 640x360 / 842x474 / 1280x720 / 1920x1080 every 4-18 s, each switch on a keyframe) sends
         * the new size on every following picture; the damage was one picture. Three consecutive pictures in the same
         * new size are the source's: from the third on they are scaled to the graph's input size here, so the graph
         * and the encoders keep their sizes (1.2.1 passed them into the graph and ran 13 h through 11122 switches a
         * day; 2.0.1-pre1..2.0.2-pre7 dropped them and exited 4 after 2 s, ~1,900 restarts a day per channel). The
         * wrapper's ladder never goes above the start size, so the scale loses nothing the ladder shows. Hardware
         * frames (or PTV_NO_VRESIZE=1): the old 2 s exit for a re-probe. */
        const AVFilterLink *in = d->fsrc->outputs[0];
        int64_t now = av_gettime_relative();
        /* T-506: a graph built for a standby format has square pixels — a source of the same size in another shape is fitted too */
        int sar = g_standby_start && frame->sample_aspect_ratio.num > 0 && in->sample_aspect_ratio.num > 0 &&
                  av_cmp_q(frame->sample_aspect_ratio, in->sample_aspect_ratio);
        if (frame->width != in->w || frame->height != in->h || frame->format != in->format || sar) {
            int fw = frame->width, fh = frame->height, ff = frame->format;
            if (fw != d->vf_new_w || fh != d->vf_new_h || ff != d->vf_new_fmt) {
                d->vf_new_w = fw; d->vf_new_h = fh; d->vf_new_fmt = ff; d->vf_new_n = 0; d->vf_adopted = 0;
            }
            d->vf_new_n++;
            if (g_vresize && !frame->hw_frames_ctx && (d->vf_adopted || d->vf_new_n >= 3)) {
                AVFrame *sc = av_frame_alloc();
                int k, seen = 0, ret = sc ? 0 : AVERROR(ENOMEM);
                if (!d->vf_adopted) {
                    d->vf_adopted = 1; d->vf_switches++;
                    for (k = 0; k < d->vf_seen_n; k++)
                        if (d->vf_seen[k][0] == fw && d->vf_seen[k][1] == fh) seen = 1;
                    if (!seen) {
                        if (d->vf_seen_n < 8) { d->vf_seen[d->vf_seen_n][0] = fw; d->vf_seen[d->vf_seen_n][1] = fh; d->vf_seen_n++; }
                        av_log(NULL, AV_LOG_WARNING, "[PTV-VDEC] in0 the source changed to %dx%d %s (3 pictures in a row) — "
                               "scaled to fit the graph's %dx%d in-process (switch #%d; each new size is logged once; "
                               "PTV_NO_VRESIZE=1 reverts)\n", fw, fh, av_get_pix_fmt_name(ff) ? av_get_pix_fmt_name(ff) : "?",
                               in->w, in->h, d->vf_switches);
                    }
                    d->vf_odd_since = 0; d->vf_odd_n = 0;
                }
                if (sc) {   /* fit and centre (spec D19: a different shape keeps its proportions, black bars) */
                    AVRational sa = frame->sample_aspect_ratio.num > 0 ? frame->sample_aspect_ratio : (AVRational){ 1, 1 };
                    AVRational ga = in->sample_aspect_ratio.num > 0 ? in->sample_aspect_ratio : (AVRational){ 1, 1 };
                    double src_dar = (double)fw * sa.num / sa.den / fh, dst_dar = (double)in->w * ga.num / ga.den / in->h;
                    /* T-694: interlaced pictures are scaled field by field (swscale refuses interlaced -> progressive: every
                     * picture was dropped); 4:2:0 fields need heights and offsets in fours */
                    int il = frame->flags & (AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST);
                    int va = frame->flags & AV_FRAME_FLAG_INTERLACED ? 4 : 2;
                    int rw = in->w, rh = in->h;
                    if (src_dar > dst_dar * 1.01)      rh = FFMIN(FFALIGN((int)lrint(in->h * dst_dar / src_dar), va), in->h & ~(va - 1));
                    else if (src_dar < dst_dar / 1.01) rw = FFALIGN((int)lrint(in->w * src_dar / dst_dar), 2);
                    sc->width = in->w; sc->height = in->h; sc->format = in->format; sc->flags |= il;
                    if (!d->vf_sws && !(d->vf_sws = sws_alloc_context()))
                        ret = AVERROR(ENOMEM);
                    if (ret >= 0 && (rw != in->w || rh != in->h)) {   /* letter- / pillarbox: scale into a black frame */
                        AVFrame *fit = av_frame_alloc();
                        ptrdiff_t ls[4];
                        int ox = (in->w - rw) / 2 & ~1, oy = (in->h - rh) / 2 & ~(va - 1), k2;
                        const AVPixFmtDescriptor *pd = av_pix_fmt_desc_get(in->format);
                        ret = fit ? av_frame_get_buffer(sc, 0) : AVERROR(ENOMEM);
                        if (ret >= 0) {
                            for (k2 = 0; k2 < 4; k2++) ls[k2] = sc->linesize[k2];
                            ret = av_image_fill_black(sc->data, ls, in->format, frame->color_range, in->w, in->h);
                        }
                        if (ret >= 0) {
                            fit->width = rw; fit->height = rh; fit->format = in->format; fit->flags |= il;
                            ret = sws_scale_frame(d->vf_sws, fit, frame);
                        }
                        if (ret >= 0 && pd) {          /* copy the fitted picture into the centre, plane by plane */
                            for (k2 = 0; k2 < 4 && fit->data[k2]; k2++) {
                                int sx = k2 == 1 || k2 == 2 ? pd->log2_chroma_w : 0, sy = k2 == 1 || k2 == 2 ? pd->log2_chroma_h : 0;
                                int bpp = av_get_padded_bits_per_pixel(pd) > 0 && pd->nb_components ? (pd->comp[0].step > 0 ? pd->comp[0].step : 1) : 1;
                                av_image_copy_plane(sc->data[k2] + (oy >> sy) * sc->linesize[k2] + (ox >> sx) * bpp, sc->linesize[k2],
                                                    fit->data[k2], fit->linesize[k2], AV_CEIL_RSHIFT(rw, sx) * bpp,
                                                    AV_CEIL_RSHIFT(rh, sy));
                            }
                        }
                        av_frame_free(&fit);
                    } else if (ret >= 0)
                        ret = sws_scale_frame(d->vf_sws, sc, frame);
                    if (ret >= 0) ret = av_frame_copy_props(sc, frame);
                    if (ret >= 0) sc->sample_aspect_ratio = in->sample_aspect_ratio;
                }
                if (ret < 0) {
                    av_log(NULL, AV_LOG_ERROR, "[PTV-VDEC] in0 scaling a %dx%d picture to %dx%d failed (%s) — dropped\n",
                           fw, fh, in->w, in->h, av_err2str(ret));
                    av_frame_free(&sc);
                    av_frame_unref(frame);
                    return;
                }
                av_frame_unref(frame);
                av_frame_move_ref(frame, sc);
                av_frame_free(&sc);
            } else {
                if (!d->vf_odd_since)
                    d->vf_odd_since = now;
                d->vf_odd_n++;
                av_frame_unref(frame);
                if (now - d->vf_odd_since >= 2000000) {
                    av_log(NULL, AV_LOG_ERROR, "[PTV-SRC] in0 video changed to %dx%d %s for 2 s — exiting 4 for a "
                           "re-probe\n", fw, fh, av_get_pix_fmt_name(ff) ? av_get_pix_fmt_name(ff) : "?");
                    fflush(NULL);
                    _exit(4);
                }
                /* 2.2.1 T-469: the dropped picture keeps its place on the timeline — the last picture the graph took,
                 * stamped with this one's time (a drop left a 0.12 s video PTS hole + a PCR gap at every rendition
                 * switch, vt-vsw: the first two pictures of each new size). A lone damaged picture is still never shown */
                /* not while the source holds (bars / black after -freeze_max: a return in another rendition must not
                 * show the pre-outage picture again); the repeat keeps the dropped picture's damage mark (the output
                 * clock fills a gap in front of damage, leaps in front of anything else) and carries no captions (A/53
                 * side data of the old picture would be sent twice) — Fable 5.2 review of T-469 */
                if (d->hr_last && d->hr_last->width == in->w && d->hr_last->height == in->h &&
                    d->hr_last->format == in->format && !ptv_src_holding()) {
                    AVFrame *rp = av_frame_clone(d->hr_last);
                    if (rp) {
                        int64_t bet = frame->best_effort_timestamp, dur = frame->duration;
                        int dmg = av_dict_get(frame->metadata, "ptv_dmg", NULL, 0) != NULL;
                        av_frame_move_ref(frame, rp);
                        av_frame_free(&rp);
                        frame->best_effort_timestamp = bet;
                        frame->pkt_dts = AV_NOPTS_VALUE;
                        if (dur > 0)
                            frame->duration = dur;
                        frame->flags &= ~AV_FRAME_FLAG_KEY;
                        frame->opaque = NULL;
                        av_frame_remove_side_data(frame, AV_FRAME_DATA_A53_CC);
                        av_dict_set(&frame->metadata, "ptv_dmg", dmg ? "1" : NULL, 0);
                        goto feed;
                    }
                }
                return;
            }
        } else
            d->vf_new_w = d->vf_new_h = d->vf_new_n = d->vf_adopted = 0;
        if (d->vf_odd_since) {
            av_log(NULL, AV_LOG_WARNING, "[PTV-VDEC] in0 %d damaged picture(s) in another size dropped over %.1f s (the "
                   "output repeated through them)\n", d->vf_odd_n, (now - d->vf_odd_since) / 1e6);
            d->vf_odd_since = 0; d->vf_odd_n = 0;
        }
        /* any other way a filter fails closes the graph silently too: frames go in, none come out. 2 s of that
         * (a temporal filter holds a few frames, never seconds) = the graph is dead: exit 4, the wrapper rebuilds */
        if (!d->vg_out_wc) d->vg_out_wc = now;
        if (d->vg_in_since_out > 25 && now - d->vg_out_wc > 2000000) {
            av_log(NULL, AV_LOG_ERROR, "[PTV-VGRAPH] the video filter graph took %"PRId64" frames in %.1f s and "
                   "returned none (a filter failed) — exiting 4 for a re-probe\n", d->vg_in_since_out,
                   (now - d->vg_out_wc) / 1e6);
            fflush(NULL);
            _exit(4);
        }
    }
feed:
    /* 2.2.1 T-469: the freeze picture is the one the graph takes — FITTED to its input size. Noted before the fit, a hold
     * right after a rendition switch pushed a picture of another size into the graph: CUDA's hwupload failed ("Frame size
     * or format changed without filter graph reinitialization"), [PTV-VGRAPH] exit 4 (glo-3 Stingray ~40 restarts/day;
     * a VideoToolbox / software graph re-sized itself instead: vt-vsw-hole GRAPHSIZE FAIL) */
    ptv_hold_note_frame(d, frame);
    frame->pts = frame->best_effort_timestamp;   /* carry source time through the graph */
    if (av_buffersrc_add_frame(d->fsrc, frame) < 0)   /* consumes frame */
        return;
    d->vg_in_since_out++;
    atomic_fetch_add_explicit(&g_rf_fo_begun, 1, memory_order_release);   /* T-498: a fan-out to every rung begins */
    for (i = 0; i < d->n_rung; i++) {                 /* split branch -> each rung's frame_q */
        while (av_buffersink_get_frame(d->fsink[i], filt) >= 0) {
            AVFrame *out;
            if (i == 0) { d->vg_in_since_out = 0; d->vg_out_wc = av_gettime_relative(); }
            if (ptv_hold_is_bar(filt, av_buffersink_get_time_base(d->fsink[i]))) {   /* 2.0.0-pre9: a hold picture a temporal filter released at
                                                    * the rejoin — not content */
                av_frame_unref(filt);
                continue;
            }
            out = av_frame_alloc();
            if (out) { av_frame_move_ref(out, filt); ptv_graph_push(d, i, out); }
            else     { av_frame_unref(filt); }
        }
    }
    atomic_store_explicit(&g_rf_fo_done, atomic_load_explicit(&g_rf_fo_begun, memory_order_relaxed), memory_order_release);
}

/* Multiview: push a decoded frame onto this input's jitter buffer for the
 * compositor (FIFO, one per tick). Carries source pts on frame->pts so the
 * compositor can compute this slot's house skew. Takes ownership of the frame. */
static void stage_hold(VideoHold *h, int live, AVFrame *frame)
{
    AVFrame *nf = av_frame_alloc();
    if (!nf) { av_frame_unref(frame); return; }
    av_frame_move_ref(nf, frame);
    if (nf->best_effort_timestamp != AV_NOPTS_VALUE) nf->pts = nf->best_effort_timestamp;
    /* 2.1 T-414: the slot keeps at most depth_cap pictures from the moment it is live — before the compose too. A queue
     * left at its 160-picture capacity banked up to 5.3 s per slot at a mass restart (the compositor composed ~10 s
     * after its slots went live) and the decoders' buffer pools kept that high-water for the process life (cor-3 RAV
     * 2x2 2416 MB vs 1027 MB on a box that composed in 2 s). Drop-oldest, as at the capacity */
    if (live) {
        int cap = atomic_load_explicit(&h->depth_cap, memory_order_relaxed);
        AVFrame *old;
        while (cap > 0 && av_thread_message_queue_nb_elems(h->q) >= cap &&
               av_thread_message_queue_recv(h->q, &old, AV_THREAD_MESSAGE_NONBLOCK) >= 0) {
            av_frame_free(&old);
            h->framedrop++;
        }
    }
    if (nf->pts != AV_NOPTS_VALUE)
        atomic_store_explicit(&h->newest_pts, nf->pts, memory_order_relaxed);
    push_frame_q(h->q, live, &h->framedrop, nf);    /* drop-oldest in live; consumes nf */
    atomic_store_explicit(&h->ovf, h->framedrop, memory_order_release);   /* the compositor reads the drops (mv_tl_pick) */
    pthread_mutex_lock(&h->lock);
    h->wall_us = av_gettime_relative();
    pthread_mutex_unlock(&h->lock);
}

static void video_out(DecodeCtx *d, AVFrame *frame, AVFrame *filt)
{
    if (d->hold) stage_hold(d->hold, d->live, frame);   /* multiview: compositor samples this */
    else         emit_video(d, frame, filt);
}

/* 2.0.1 T-383 (measured 2026-10-16, rich5994b sync_ptsone_0.347, pre22k and 2.0.1 identical): ONE video PES whose
 * PTS/DTS is corrupt by less than the absorber's 1 s bar flows through the demux (only its return is recognised, one
 * packet later), so its picture reached the output clock 0.35 s ahead of its neighbours. The output stamps pictures from
 * their content index: it jumped 21 ticks (a 0.37 s video PTS hole + a 367 ms PCR step on the wire), the next pictures
 * sat behind it, house_skew read +316 ms and the audio was hard-shifted to follow, the clock off-rate for a minute.
 * A picture more than two picture steps ahead of the last one is held for ONE picture: if the next one is back between
 * the two (within three steps of the one before), the held picture was the corrupt one and is restamped between its
 * neighbours; otherwise the source went on from there and it goes out as it came. A real step costs one picture of
 * delay inside the 1 s frame cushion; steady state is untouched. PTV_NO_VOUTLIER=1 reverts. */
static void video_out_xo(DecodeCtx *d, AVFrame *frame, AVFrame *filt)
{
    int64_t p   = frame->best_effort_timestamp != AV_NOPTS_VALUE ? frame->best_effort_timestamp : frame->pts;
    int64_t lim = av_rescale_q(PTV_DISC_THRESHOLD_US, AV_TIME_BASE_Q, d->ist_tb);
    int64_t dmax = av_rescale_q(250000, AV_TIME_BASE_Q, d->ist_tb);

    if (d->xo) {
        int64_t xp = d->xo->best_effort_timestamp != AV_NOPTS_VALUE ? d->xo->best_effort_timestamp : d->xo->pts;
        if (p != AV_NOPTS_VALUE && p > d->xo_prev && p < xp && p - d->xo_prev <= 3 * d->xo_dur) {
            int64_t np = d->xo_prev + (p - d->xo_prev) / 2;
            av_log(NULL, AV_LOG_WARNING, "[PTV-DISCONT] in0 one picture %+"PRId64"ms ahead of its neighbours (a corrupt "
                   "timestamp) — restamped between them\n", av_rescale_q(xp - np, d->ist_tb, (AVRational){1, 1000}));
            d->xo->pts = d->xo->best_effort_timestamp = xp = np;
        } else if (p != AV_NOPTS_VALUE && p - xp > 2 * d->xo_dur)
            d->xo_dur = 0;                             /* the source's picture step changed (rate change): relearn */
        video_out(d, d->xo, filt);
        av_frame_free(&d->xo);
        d->xo_last = xp; d->xo_have = 1;
    }
    if (p == AV_NOPTS_VALUE || !g_voutlier) {
        video_out(d, frame, filt);
        return;
    }
    if (d->xo_have) {
        int64_t dt = p - d->xo_last;
        if (d->xo_dur > 0 && dt > 2 * d->xo_dur && dt <= lim && (d->xo = av_frame_alloc())) {
            av_frame_move_ref(d->xo, frame);
            d->xo_prev = d->xo_last;
            return;
        }
        if (dt > 0 && dt <= dmax && (!d->xo_dur || dt <= 2 * d->xo_dur))
            d->xo_dur = d->xo_dur ? d->xo_dur + (dt - d->xo_dur) / 8 : dt;
    }
    d->xo_last = p; d->xo_have = 1;
    video_out(d, frame, filt);
}

/* 2.0.2 T-386: the slot's late bind, on its decode thread — the real decoder replaces the geometry-only placeholder
 * context (the compositor's cell geometry stays: a joiner in another size is normalised there) */
static void slot_bind_video(DecodeCtx *d, AVPacket *pkt)
{
    PtvSlotBind *b = pkt->opaque;
    const AVCodec *vd;
    AVCodecContext *nc = NULL;
    int ret;

    pkt->opaque = NULL;
    if (!b)
        return;
    if (!(vd = avcodec_find_decoder(b->par->codec_id)) || !(nc = avcodec_alloc_context3(vd)) ||
        avcodec_parameters_to_context(nc, b->par) < 0) {
        av_log(NULL, AV_LOG_ERROR, "[PTV-BIND] in%d: no video decoder for %s — the cell stays on its placeholder\n",
               d->hb_slot, avcodec_get_name(b->par->codec_id));
        goto done;
    }
    nc->pkt_timebase = b->tb;
    if ((ret = avcodec_open2(nc, vd, NULL)) < 0) {
        av_log(NULL, AV_LOG_ERROR, "[PTV-BIND] in%d: open video decoder %s: %s\n", d->hb_slot, vd->name, av_err2str(ret));
        goto done;
    }
    if (d->in) {
        avcodec_free_context(&d->in->vdec);
        d->in->vdec   = nc;
        d->in->ist_tb = b->tb;
    }
    d->vdec   = nc;
    d->ist_tb = b->tb;
    ptv_layout_decoder(d->hb_slot, b->layout_n);
    if (b->avg.num > 0 && b->avg.den > 0)
        d->in_pps_decl = (int)(av_q2d(b->avg) + 0.5);
    av_log(NULL, AV_LOG_INFO, "[PTV-BIND] in%d video %s %dx%d decoder open (slot %d)\n", d->hb_slot, vd->name,
           b->par->width, b->par->height, d->hb_slot);
    nc = NULL;
done:
    avcodec_free_context(&nc);
    avcodec_parameters_free(&b->par);
    av_free(b);
}

/* 2.1 T-326: a corrupt-discarded video packet's captions (PTV_PKT_FLAG_CC_ONLY) wait here, by display time, for the
 * first decoded picture after them — cc_dec must see every pair once and in display order (the tap's invariant). */
static void cc_pend_tap(DecodeCtx *d, int i)
{
    AVFrame *f = av_frame_alloc();
    AVFrameSideData *sd = f ? av_frame_new_side_data(f, AV_FRAME_DATA_A53_CC, d->cc_pend[i].n) : NULL;
    if (sd) {
        memcpy(sd->data, d->cc_pend[i].d, d->cc_pend[i].n);
        f->best_effort_timestamp = d->cc_pend[i].pts;
        cc_tap_frame(&d->cc, f, d->ist_tb);
        if (!(d->cc_kept++ % 100))
            av_log(NULL, AV_LOG_INFO, "[PTV-CC] in%d captions of a corrupt-discarded picture kept (%"PRId64" so far)\n",
                   d->hb_slot, d->cc_kept);
    }
    av_frame_free(&f);
    d->cc_pend_n--;
    memmove(&d->cc_pend[i], &d->cc_pend[i + 1], (d->cc_pend_n - i) * sizeof(d->cc_pend[0]));
}

static void cc_pend_add(DecodeCtx *d, const AVPacket *pkt)
{
    size_t n;
    const uint8_t *cc = av_packet_get_side_data(pkt, AV_PKT_DATA_A53_CC, &n);
    int i;
    if (!d->cc.on || !cc || !n || n > PTV_CC_PEND_BYTES || d->cc_last_dts == AV_NOPTS_VALUE)
        return;                                     /* off, or no picture yet to place it after */
    if (d->cc_pend_n == PTV_CC_PEND)
        cc_pend_tap(d, 0);                          /* full: the earliest goes now */
    for (i = d->cc_pend_n; i > 0 && d->cc_pend[i - 1].pts > d->cc_last_dts + pkt->dts + pkt->pts; i--)
        d->cc_pend[i] = d->cc_pend[i - 1];
    d->cc_pend[i].pts = d->cc_last_dts + pkt->dts + pkt->pts;   /* the previous packet's dts + its step + reorder */
    d->cc_pend[i].n   = n;
    memcpy(d->cc_pend[i].d, cc, n);
    d->cc_pend_n++;
    d->cc_last_dts += pkt->dts;                     /* the discarded picture holds its place in the dts sequence */
}

/* the tap, preceded by the waiting captions that come before this picture. 2.1 T-400: a source that carries captions
 * this run does not extract is logged once — the wrapper's start-up probe decides -cc_extract and can miss them (cor-3
 * RAV / RAV_Espanol at a mass restart ran without teletext); the log names the channels to pin */
static void cc_tap_ordered(DecodeCtx *d, AVFrame *frame)
{
    const AVFrameSideData *sd = g_layout_dir || (!d->cc.on && d->cc_off_seen < 10) ?
                                av_frame_get_side_data(frame, AV_FRAME_DATA_A53_CC) : NULL;
    int k, real = 0;
    for (k = 0; sd && k + 2 < sd->size; k += 3)   /* a valid 608 pair that is not null padding (many encoders send
                                                   * A/53 with nulls only: that is no caption carrier) */
        real += (sd->data[k] & 4) && (sd->data[k] & 3) < 2 && ((sd->data[k + 1] | sd->data[k + 2]) & 0x7f);
    if (g_layout_dir)
        ptv_layout_frame(d->hb_slot, frame, real > 0);   /* T-554: its size and captions belong to the source's layout */
    if (!d->cc.on) {
        if (d->cc_off_seen < 10 && (d->cc_off_seen += real) >= 10)
            av_log(NULL, AV_LOG_WARNING, "[PTV-CC] in%d the source carries EIA-608 captions (A/53) but -cc_extract "
                   "is not set for it — no teletext is made from them%s\n", d->hb_slot,
                   g_layout_dir ? " (-cc_auto: from the next start on)" : "");
        if (!d->cc.strip)
            return;
    }
    while (d->cc_pend_n && (frame->best_effort_timestamp == AV_NOPTS_VALUE ||
                            d->cc_pend[0].pts < frame->best_effort_timestamp))
        cc_pend_tap(d, 0);
    cc_tap_frame(&d->cc, frame, d->ist_tb);
}

static void *decode_thread(void *arg)
{
    DecodeCtx *d = arg;
    AVPacket *pkt;
    AVFrame  *frame = av_frame_alloc();
    AVFrame  *filt  = av_frame_alloc();
    int ret = 0, i;
    int64_t gov_next_us = 0;   /* 1.0.1-pre10 (f): governed catch-up pacing anchor (0 = disengaged) */
    int64_t gov_strike_win_us = 0, gov_holdoff_until_us = 0;   /* 1.0.1-pre13: oversleep strikes + fail-open holdoff */
    int     gov_strikes = 0;
    int64_t hb_t0 = av_gettime_relative();   /* 1.0.1-pre21: heartbeat + test-stall runtime anchor */
    int     hb_test_done = 0;
    int64_t cctest_seen = 0;   /* TEST ONLY (F6 gate): frames seen, for PTV_CCTEST_CORRUPT_EVERY */
    int64_t rferr_n = 0, rferr_seen = 0;   /* 2.0.2 T-390: decoder output errors (+ the test counter) */

    d->cc_last_dts = AV_NOPTS_VALUE;
    if (!frame || !filt)
        goto done;
    /* §13 deep bursty-input prime: wait for the demux to bank ≥ deep_prime_packets in video_q
     * BEFORE decoding, so the realtime-limited decoder has a multi-segment buffer to ride
     * HLS-segment delivery gaps (~6s segment = 1.3s burst + 4.7s gap). Without this, the decoder
     * keeps video_q drained to ~one burst and the gaps starve the house clock -> monotonic
     * house_skew runaway. Demux fills video_q while we sleep; bounded by 3x the target time. */
    if (d->deep_prime_packets > 0 && !ptv_standby()) {   /* T-506: the bars start now; the cushion is collected behind them */
        int64_t t0 = av_gettime_relative();
        /* ⚠ STARTUP BLACKOUT: while we bank the cushion the decoder emits no frames, so the output
         * thread emits nothing — for up to `budget`. Normal (≈realtime source) fill takes ≈preroll_ms;
         * the 2x budget caps the worst case at ~2x preroll_ms (e.g. ~16s at PTV_PREROLL_MS=8000). This
         * is the deep buffer's latency, paid once at channel start (and on each crash-loop restart). */
        int64_t budget = g_cp.deep_prime_budget_us;   /* 2x preroll_ms, in us (resolve_cushions) */
        while (av_thread_message_queue_nb_elems(d->video_q) < d->deep_prime_packets
               && av_gettime_relative() - t0 < budget) {
            PTV_HB_VDEC(d->hb_slot, PTV_HB_VDEC_BANK);   /* pre21: banking is residence, not a stall */
            av_usleep(5000);
        }
        if (g_diag)
            av_log(NULL, AV_LOG_INFO,
                   "[PTV-DIAG] deep prime: video_q banked %d/%d packets in %.1fs before decode\n",
                   av_thread_message_queue_nb_elems(d->video_q), d->deep_prime_packets,
                   (av_gettime_relative() - t0) / 1000000.0);
    }
    for (;;) {
        pkt = NULL;
        /* 1.0.1-pre8 (a) HEAD-GOP SHED: the demux flagged a video_q overflow. Only the consumer
         * can pop the queue head, so the shed executes here: drop packets from the HEAD up to
         * (not including) the next keyframe — the oldest whole GOP (or the un-decoded remainder
         * of the GOP currently in progress) — and DECODE that keyframe. The decoder's input
         * stays contiguous whole GOPs, so it runs at full speed the moment it can consume;
         * repeated overflows re-arm the request one GOP at a time. Entry is depth-gated so a
         * stale request after the pressure passed can never shed a healthy queue. */
        if (g_qshed && d->live && d->vq_shed_req &&
            atomic_load_explicit(d->vq_shed_req, memory_order_relaxed)) {
            atomic_store_explicit(d->vq_shed_req, 0, memory_order_relaxed);
            /* 1.0.1-pre10 (g): the 128-pkt stale-request margin carries the per-PID +/-20%
             * jitter — co-located instances re-enter the shed at different depths, so their
             * ~6s full-cycle trains cannot phase-lock on a shared device. */
            if (av_thread_message_queue_nb_elems(d->video_q) >=
                FFMAX(g_cp.videoq_pkts / 2, g_cp.videoq_pkts - 128 * g_jit_milli / 1000)) {
                int shed_n = 0;
                int64_t d0 = AV_NOPTS_VALUE, d1 = AV_NOPTS_VALUE;
                for (;;) {
                    AVPacket *sp;
                    if (av_thread_message_queue_recv(d->video_q, &sp,
                                                     AV_THREAD_MESSAGE_NONBLOCK) < 0)
                        break;                                   /* drained — stop */
                    if (((sp->flags & AV_PKT_FLAG_KEY) && shed_n > 0) || (sp->flags & PTV_PKT_FLAG_SLOT_BIND)) {
                        pkt = sp;                                /* GOP boundary: this key DECODES (T-506: a decoder
                                                                  * hand-over is no picture — never shed) */
                        break;
                    }
                    if (sp->dts != AV_NOPTS_VALUE) {
                        if (d0 == AV_NOPTS_VALUE) d0 = sp->dts;
                        d1 = sp->dts;
                    }
                    shed_n++;
                    av_packet_free(&sp);
                }
                if (shed_n > 0) {
                    int64_t nw = av_gettime_relative();
                    int64_t span_ms = (d0 != AV_NOPTS_VALUE && d1 != AV_NOPTS_VALUE)
                        ? av_rescale_q(d1 - d0, d->ist_tb, (AVRational){1, 1000}) : 0;
                    d->shed_pkts += shed_n;
                    atomic_store_explicit(&g_shed_wall, nw, memory_order_relaxed);
                    atomic_fetch_add_explicit(&g_shed_cnt, shed_n, memory_order_relaxed);
                    if (d->shed_wall) atomic_store_explicit(d->shed_wall, nw, memory_order_relaxed);
                    if (d->shed_cnt)  atomic_fetch_add_explicit(d->shed_cnt, shed_n, memory_order_relaxed);
                    if (nw - d->shed_log_us >= 1000000) {        /* rate-limit; totals keep it honest */
                        d->shed_log_us = nw;
                        av_log(NULL, AV_LOG_WARNING,
                               "[PTV-QSHED] video_q overflow: dropped GOP %d pkts (%"PRId64"ms) from the head — "
                               "resuming at the next keyframe (total head-shed %"PRId64" pkts)\n",
                               shed_n, span_ms, d->shed_pkts);
                    }
                }
            }
        }
        if (!pkt) {
            /* Timed recv (rr8 review defect 1, heal reachability): the heal executor lives in
             * THIS thread, so a pending g_selfheal_req must be servable even while video_q is
             * empty — a blocking recv made the heal unreachable exactly when it was needed
             * (demux wedged in tail-drop, queue drained → thread parked forever). Poll the
             * queue and serve the request on the empty path; the resume-at-IDR (with its
             * Session-109 escape) then runs instead of waiting for a packet that never
             * comes. */
            for (;;) {
                PTV_HB_VDEC(d->hb_slot, PTV_HB_VDEC_QRECV);     /* pre21: idle-wait keeps the stamp fresh */
                atomic_store_explicit(&g_hb_vdec_dec[d->hb_slot], d->dec_frames, memory_order_relaxed);
                ret = av_thread_message_queue_recv(d->video_q, &pkt, AV_THREAD_MESSAGE_NONBLOCK);
                if (ret != AVERROR(EAGAIN)) break;              /* got a pkt, or queue closed */
                if (g_selfheal && d->live && !d->hold &&
                    atomic_exchange_explicit(&g_selfheal_req, 0, memory_order_relaxed)) {
                    d->heal_dropkf = 1;
                    d->heal_arm_us = av_gettime_relative();
                    atomic_store_explicit(&g_shed_wall, d->heal_arm_us, memory_order_relaxed);
                    if (d->shed_wall) atomic_store_explicit(d->shed_wall, d->heal_arm_us, memory_order_relaxed);
                    av_log(NULL, AV_LOG_WARNING,
                           "[PTV-SELFHEAL] re-prime (video_q empty): decoder resets at the "
                           "next IDR\n");
                }
                ptv_hold_render(d);                             /* 2.0.0-pre9 (T-078/T-079): input 0 holds */
                av_usleep(5000);
            }
            if (ret < 0) break;
        }
        if (pkt->flags & PTV_PKT_FLAG_SLOT_BIND) {      /* 2.0.2 T-386: a deferred slot bound — open its decoder */
            slot_bind_video(d, pkt);
            av_packet_free(&pkt);
            continue;
        }
        if (pkt->flags & PTV_PKT_FLAG_CC_ONLY) {        /* 2.1 T-326: a discarded picture's captions, not a picture */
            cc_pend_add(d, pkt);
            av_packet_free(&pkt);
            continue;
        }
        /* 1.0.1-pre21 TEST-ONLY stall injection (PTV_TEST_VDEC_STALL_S): once, after 60s of
         * runtime (1.0.1-pre23: PTV_TEST_VDEC_STALL_AT_S overrides the trigger — AT 0 the
         * stall lands BEFORE the first decode, the startup-wedge shape the [PTV-NOVIDEO]
         * gate needs), park this thread for N seconds at the q_recv position — the gate
         * proves the [PTV-STALL] watchdog fires with the right position while the wire
         * stays alive (output dups), then the pipeline recovers. */
        if (g_test_vdec_stall_us > 0 && !hb_test_done &&
            av_gettime_relative() - hb_t0 >= g_test_vdec_stall_at_us) {
            hb_test_done = 1;
            av_log(NULL, AV_LOG_WARNING,
                   "[PTV-TEST] vdec stall injection: sleeping %"PRId64"s at q_recv (in%d)\n",
                   g_test_vdec_stall_us / 1000000, d->hb_slot);
            PTV_HB_VDEC(d->hb_slot, PTV_HB_VDEC_QRECV);
            av_usleep((unsigned int)g_test_vdec_stall_us);
        }
        /* 2.1 T-411 (pre6, the professional pattern: an IRD that falls behind resyncs at the live edge, it never plays its
         * backlog): a mosaic slot whose decoder banked more than 2 s (whatever the cause — a mass restart, where the box
         * decodes every channel at once, is just one) drops the backlog down to 1 s — the slot's primed cushion (kept at half a second it
         * started shallow and the slow-clock rule refilled it in tick steps: picture and sound stepped +67, +33, +33 ms in
         * its first minute) — and resumes at the next keyframe (the self-heal's deferred decoder reset). The drops count as its queue's overflow, so the compositor cuts the slot's lag ONCE to the
         * new content, picture and sound at the same point (mv_tl_pick; the sound's delay line). Decoding the backlog
         * fast-forwarded the slot past its queue instead: the head ahead of its due line, bars every 5.3 s, 2-4 overflow
         * steps a second apart */
        if (d->hold && d->live && !d->heal_dropkf && d->in_pps_decl > 0 &&
            av_thread_message_queue_nb_elems(d->video_q) > 2 * d->in_pps_decl) {
            AVPacket *sp;
            int n = 1, q = av_thread_message_queue_nb_elems(d->video_q);
            av_packet_free(&pkt);                                /* the packet in hand goes too */
            while (av_thread_message_queue_nb_elems(d->video_q) > d->in_pps_decl &&
                   av_thread_message_queue_recv(d->video_q, &sp, AV_THREAD_MESSAGE_NONBLOCK) >= 0) {
                av_packet_free(&sp);
                n++;
            }
            d->heal_dropkf = 1;                                  /* resume at the next keyframe, decoder reset there */
            d->heal_arm_us = av_gettime_relative();
            if (d->shed_wall) atomic_store_explicit(d->shed_wall, d->heal_arm_us, memory_order_relaxed);   /* a self-shed: */
            if (d->shed_cnt)  atomic_fetch_add_explicit(d->shed_cnt, n, memory_order_relaxed);   /* the slot's own stamp */
            d->hold->framedrop += n;
            atomic_store_explicit(&d->hold->ovf, d->hold->framedrop, memory_order_release);
            av_log(NULL, AV_LOG_INFO, "[PTV-MV] in%d catch-up: the decoder had %d packets banked (~%d ms) — dropped %d, "
                   "resuming at the next keyframe (the slot cuts to the live edge)\n", d->hb_slot, q + 1,
                   (q + 1) * 1000 / d->in_pps_decl, n);
            continue;
        }
        /* 1.0.1-pre8 (c) SELF-HEAL RE-PRIME: the master output thread measured sustained
         * frame_q starvation with input flowing — the decode path is wedged on stale or
         * undecodable backlog. Do what a supervisor restart achieves, in-process: drop the
         * whole queued backlog and resume clean at the next IDR (the decoder reset is
         * deferred to that IDR — see the heal_dropkf block). Anchors (h0) and downstream
         * state are preserved; aresample absorbs the content gap. */
        if (g_selfheal && d->live && !d->hold &&
            atomic_exchange_explicit(&g_selfheal_req, 0, memory_order_relaxed)) {
            AVPacket *sp;
            int flushed = 1;                                     /* the packet in hand goes too */
            av_packet_free(&pkt);
            while (av_thread_message_queue_recv(d->video_q, &sp, AV_THREAD_MESSAGE_NONBLOCK) >= 0) {
                av_packet_free(&sp);
                flushed++;
            }
            d->heal_dropkf = 1;
            d->heal_arm_us = av_gettime_relative();
            atomic_store_explicit(&g_shed_wall, d->heal_arm_us, memory_order_relaxed);
            atomic_fetch_add_explicit(&g_shed_cnt, flushed, memory_order_relaxed);
            if (d->shed_wall) atomic_store_explicit(d->shed_wall, d->heal_arm_us, memory_order_relaxed);
            if (d->shed_cnt)  atomic_fetch_add_explicit(d->shed_cnt, flushed, memory_order_relaxed);
            av_log(NULL, AV_LOG_WARNING,
                   "[PTV-SELFHEAL] re-prime: flushed %d queued video pkts; decoder resets at "
                   "the next IDR\n", flushed);
            continue;
        }
        if (d->heal_dropkf) {                                    /* (c): clean resume boundary */
            if (pkt->flags & AV_PKT_FLAG_KEY) {
                /* rr8 review defect 1: the decoder reset is DEFERRED to here — flushing at
                 * heal-request time destroyed h264 sync, and on a source with no IDR /
                 * recovery point the decoder then consumed packets forever without emitting
                 * a frame (permanent freeze the heal itself caused). Resetting right before
                 * the IDR decodes is observably identical on IDR-rich sources (no packet
                 * touches the decoder in between) and keeps sync when the escape fires. */
                avcodec_flush_buffers(d->vdec);
                d->heal_dropkf = 0;
            } else if (av_gettime_relative() - d->heal_arm_us > 5000000) {
                d->heal_dropkf = 0;                              /* Session-109 escape: no IDR within 5s
                                                                  * → decode anyway, never freeze; the
                                                                  * decoder is deliberately NOT flushed
                                                                  * (its established sync is the only
                                                                  * one a no-IDR source will ever have) */
                av_log(NULL, AV_LOG_WARNING,
                       "[PTV-SELFHEAL] no IDR within 5s of the re-prime — resuming mid-GOP "
                       "(decoder kept unflushed)\n");
            } else {
                av_packet_free(&pkt);
                atomic_fetch_add_explicit(&g_shed_cnt, 1, memory_order_relaxed);
                if (d->shed_cnt) atomic_fetch_add_explicit(d->shed_cnt, 1, memory_order_relaxed);
                continue;
            }
        }
        if (g_slow_dec) {   /* 1.0.1-pre8 stress knob: model a slow/contended NVDEC (windowed) */
            int64_t nws = av_gettime_relative();
            if (nws >= g_slow_dec_on_us && (!g_slow_dec_off_us || nws < g_slow_dec_off_us))
                av_usleep(g_slow_dec);
        }
        PTV_HB_VDEC(d->hb_slot, PTV_HB_VDEC_SENDPKT);
        if (pkt->dts != AV_NOPTS_VALUE)
            d->cc_last_dts = pkt->dts;               /* 2.1 T-326: where a discarded picture's captions go */
        ret = avcodec_send_packet(d->vdec, pkt);
        av_packet_free(&pkt);
        if (ret < 0 && ret != AVERROR(EAGAIN) && ret != AVERROR_EOF) { /* 2.0.0-pre9.4: damage evidence (bit errors */
            d->vdecerr++;                                                                      /* 2.0.2 T-393: per input */
            atomic_store_explicit(&g_vdmg_wc, av_gettime_relative(), memory_order_relaxed);   /* inside valid packets) */
            atomic_store_explicit(&g_vcorrupt_wc, av_gettime_relative(), memory_order_relaxed);
            atomic_fetch_add_explicit(&g_vcorrupt_n, 1, memory_order_relaxed);
        }
        while (ret >= 0) {
            PTV_HB_VDEC(d->hb_slot, PTV_HB_VDEC_RECVFRAME);
            ret = avcodec_receive_frame(d->vdec, frame);
            if (g_test_vdec_rferr && ret >= 0 && ++rferr_seen % g_test_vdec_rferr == 0) {
                av_frame_unref(frame);
                ret = AVERROR_INVALIDDATA;                    /* TEST ONLY (T-390) */
            }
            if (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) { ret = 0; break; }
            if (ret < 0) {
                /* 2.0.2 T-390: a decode error reported on the OUTPUT side (frame threading returns a
                 * frame's error here) ended this thread, closed video_q and with it the demux loop:
                 * a clean 'done' + exit 0 with no reason logged, ~0.5 s after a long stall's damaged
                 * return (fleet: glo-1 TV_Mundial, cor-1 Fintech_247 ×5 in 10 days, glo-2 EMBED-Fintech,
                 * cor-1 Western_Bound). The ffmpeg CLI logs it and goes on; so do we: damage evidence
                 * like a send_packet error, the frame is lost, decoding continues. */
                d->vdecerr++;
                atomic_store_explicit(&g_vdmg_wc, av_gettime_relative(), memory_order_relaxed);
                atomic_store_explicit(&g_vcorrupt_wc, av_gettime_relative(), memory_order_relaxed);
                atomic_fetch_add_explicit(&g_vcorrupt_n, 1, memory_order_relaxed);
                if (++rferr_n <= 3 || !(rferr_n % 100))
                    av_log(NULL, AV_LOG_WARNING, "[PTV-VDEC] in%d decoder error on output (%s) — frame lost, "
                           "decoding continues (%"PRId64" so far)\n", d->hb_slot, av_err2str(ret), rferr_n);
                ret = 0;
                break;
            }
            /* 2.1 T-416: a picture is placed by its OWN pts. best_effort_timestamp switches for good to its DTS guess
             * once damage has made the pts look faulty more often than the dts; every picture after that was stamped
             * by its packet's dts — 20 ms late on Cinestar's 1080i25, one 40 ms tick after rounding, the sound
             * unmoved: audio 40 ms early for the rest of the run (live 1 % loss, and 2 of 5 local loss patterns; the
             * same on 2.0.2). The guess stays only for a picture without a pts */
            if (frame->pts != AV_NOPTS_VALUE)
                frame->best_effort_timestamp = frame->pts;
            if (frame->decode_error_flags) { /* 2.0.0-pre9.4: concealed / missing slices = damage evidence */
                d->vdecerr++;
                atomic_store_explicit(&g_vdmg_wc, av_gettime_relative(), memory_order_relaxed);
                atomic_store_explicit(&g_vcorrupt_wc, av_gettime_relative(), memory_order_relaxed);
                atomic_fetch_add_explicit(&g_vcorrupt_n, 1, memory_order_relaxed);
            }
            /* TEST ONLY (F6 gate, PTV_CCTEST_CORRUPT_EVERY): real slice damage never reaches
             * here — the demuxer's own corrupt-packet path discards it first — so the only way
             * to exercise the branch below on demand is to set the flag ourselves. Inert
             * unless the env var is set. */
            if (g_cctest_corrupt && ++cctest_seen % g_cctest_corrupt == 0)
                frame->flags |= AV_FRAME_FLAG_CORRUPT;
            if (frame->flags & AV_FRAME_FLAG_CORRUPT) {
                d->vcorrupt++;
                atomic_store_explicit(&g_vdmg_wc, av_gettime_relative(), memory_order_relaxed);   /* pre9.4 */
                atomic_store_explicit(&g_vcorrupt_wc, av_gettime_relative(), memory_order_relaxed);
                atomic_fetch_add_explicit(&g_vcorrupt_n, 1, memory_order_relaxed);
                /* The FRAME is unusable for video; its A53 side data is fed to the tap anyway,
                 * because cc_dec is STATEFUL and skipping the frame silently violated its
                 * "every frame's 608 pair, exactly once, in order" invariant, losing
                 * mid-caption bytes. MEASURED with PTV_CCTEST_CORRUPT_EVERY=7 on NTD: skipping
                 * gave a53=2305 caps=76 with mangled text ("everyone h access to psonal"),
                 * feeding gives a53=2689 caps=79 and text identical to the clean run.
                 *
                 * What is NOT claimed: that the CC bytes of a GENUINELY damaged frame are
                 * intact. The fixture flags frames the decoder produced cleanly, so it proves
                 * the ordering invariant, not SEI survival. What actually guards the decoder
                 * against garbage is inside cc_dec (ccaption_dec.c validate_cc_data_pair):
                 * a triplet with cc_valid clear is discarded; for EIA-608 types the LOW byte
                 * must pass odd parity or the pair is discarded, and a HIGH byte failing parity
                 * is replaced by 0x7F (a blank) with the pair still processed. That is ONE bit
                 * of protection per byte — it catches single-bit errors only. RESIDUAL RISK: a
                 * two-bit corruption that preserves parity in both bytes is executed as
                 * whatever control code it now spells (a spurious EDM/EOC/RCL, i.e. a wrongly
                 * cleared or re-based caption). Nothing here or in cc_dec can detect that;
                 * ccerr= counts only the pairs cc_dec rejects outright. */
                cc_tap_ordered(d, frame);
                av_frame_unref(frame);
                continue;
            }
            /* -cc_extract: EIA-608 tap. HERE — before the h0 anchor and before emit_video —
             * because cc_dec must see each frame's 608 pair exactly once in order, and this
             * is the last point upstream of the frame_q drop-oldest / dup / QSHED paths.
             * Always strips the A53 side data (so the video encoder cannot re-inject it). */
            cc_tap_ordered(d, frame);
            int64_t ts = frame->best_effort_timestamp;
            if (ts != AV_NOPTS_VALUE) {
                int unset;
                pthread_mutex_lock(d->h0_lock); unset = (*d->h0 == AV_NOPTS_VALUE); pthread_mutex_unlock(d->h0_lock);
                /* Multiview anchors h0 at the compositor's FIRST DISPLAY (g_h0_at_display), not here at
                 * first DECODE — a deep prime makes those different contents → startup leap → P2 → audio
                 * bank. Single-input (no d->hold) keeps the decode-thread anchor (BYTE-IDENTICAL). */
                /* 2.4.1 T-506: a start without the source — the master sets it, on the clock that already runs */
                if (unset && !ptv_standby() && (!d->hold || !g_h0_at_display)) {
                    pthread_mutex_lock(d->h0_lock);
                    if (*d->h0 == AV_NOPTS_VALUE) {
                        *d->h0 = av_rescale_q(ts, d->ist_tb, AV_TIME_BASE_Q);
                        /* [PTV-ANCHOR] (v0.9.16.3, always-on): the video half of the birth pair —
                         * each audio track logs its first_audio-h0 offset against this. */
                        av_log(NULL, AV_LOG_INFO,      /* T-486: normal start-up = INFO */
                               "[PTV-ANCHOR] h0 anchored at %"PRId64"ms (first decoded video frame)\n",
                               *d->h0 / 1000);
                        atomic_store_explicit(&g_t_dec_us, av_gettime_relative(), memory_order_relaxed);
                    }
                    pthread_mutex_unlock(d->h0_lock);
                }
            }
            /* 1.0.1-pre10 (f) GOVERNED CATCH-UP: pace deficit-recovery decode at 1.25x realtime
             * (per-frame floor = 4/5 of THIS INPUT's tick). Engaged ONLY while (i) a
             * self-shed/heal happened within the last 10min (g_shed_wall — never stamped on a
             * clean channel, so this path is structurally inert there) AND (ii) video_q still
             * holds >1s of INPUT backlog: the shed stays (it is correct load-shedding), only
             * its consumption aftermath stops arriving as a device-max burst (Phase-A measured
             * p95 2.2x; N co-located churners burst-feed a shared device in phase). Under
             * contention the floor never binds (decode is slower than it); the max sleep per
             * frame is <=0.8 of the input tick at any fps (13ms at 59.94, 32ms at 25), so the
             * heal executor (it runs at packet boundaries) stays reachable. Disengages when
             * the backlog is drained below 1s — the 10min window cannot expire mid-backlog
             * into an ungoverned tail burst. PTV_NO_CATCHGOV reverts.
             * rr10 review fix (D1): the rate currency is the INPUT's real rate, NOT the master
             * output tick — an input whose pps exceeds 1.25x out-fps (mixed-fps mv slots,
             * decimated single inputs at -r below source) was governed BELOW its own arrival
             * rate, so vq re-capped, QSHED re-stamped g_shed_wall, and the governor itself
             * manufactured a permanent shed cycle (rr10b-da fixture: 65 sheds still firing at
             * t=300 vs pre9's 14 ceased at t=134; WUCR railed -14400ppm). Each decode thread
             * (mv slot or single) paces by ITS OWN input: prefer the demux-measured arrival
             * pps (4s gap-guarded window), clamp to the declared header rate while the
             * measurement warms up. If NEITHER is available (VFR source at startup) fail
             * OPEN — an ungoverned catch-up burst is transient and survivable; a governed
             * wedge is permanent. */
            if (g_catchgov && d->live) {
                int64_t gnw = av_gettime_relative();
                int64_t gsw = atomic_load_explicit(&g_shed_wall, memory_order_relaxed);
                int gpps  = d->vin_pps ? atomic_load_explicit(d->vin_pps, memory_order_relaxed) : 0;
                int64_t gpw = d->vin_pps_wall ? atomic_load_explicit(d->vin_pps_wall, memory_order_relaxed) : 0;
                /* 1.0.1-pre13 TRUST GATE (Newsmax2 live defect): govern ONLY on a measurement that is
                 *   (a) >= the declared header rate — a measured rate BELOW declared is a BROKEN
                 *       measurement, not a slow source (the wire is the ground truth the demux rides;
                 *       a clean 59.94pps channel braked to 6.6 dec/s live because a wrong-but-nonzero
                 *       gpps won over the declared clamp — the rr10 re-review A-1 residual). An FFMAX
                 *       floor is NOT enough: declared itself can under-state the wire (29.97-with-
                 *       fields on a 59.94 stream = a brake at 37.5pps). Below declared => DO NOT
                 *       GOVERN: an ungoverned catch-up burst is transient and recoverable, a brake
                 *       that under-paces the wire pins vq full and self-sustains (shed -> engage ->
                 *       starve -> shed) until a human pulls the kill switch;
                 *   (b) FRESH (<30s) — a droughty dispatch pattern stops publishes and a frozen value
                 *       must not keep pacing;
                 * and (c) not in the oversleep holdoff — if the pacing sleeps themselves overshoot
                 *       (throttled/quantized wakeups), the realized brake is stronger than designed
                 *       by an unbounded factor; 3 strikes in 10s fail OPEN for 60s. Warm-up
                 *       (measured==0) no longer clamps to declared: it fails open too — the birth
                 *       backlog burst is exactly the recoverable kind (live 04:21 flag-run birth). */
                int trusted = gpps > 0 && gpps >= d->in_pps_decl &&
                              gpw && gnw - gpw < 30LL * 1000000 &&
                              gnw >= gov_holdoff_until_us;
                if (!d->hold) {                        /* single-input: DIAG t= line telemetry (input-0 global alias, pre16) */
                    atomic_store_explicit(&g_gov_gpps, gpps, memory_order_relaxed);
                    atomic_store_explicit(&g_gov_decl, d->in_pps_decl, memory_order_relaxed);
                }
                /* pre16: per-input publish, ALL inputs — the governor RAN on mv but said
                 * nothing (rr13 blindness); the mv DIAG per-slot segment reads these. */
                if (d->gov_gpps) atomic_store_explicit(d->gov_gpps, gpps, memory_order_relaxed);
                if (d->gov_decl) atomic_store_explicit(d->gov_decl, d->in_pps_decl, memory_order_relaxed);
                if (trusted && gsw && gnw - gsw < 600LL * 1000000 &&
                    av_thread_message_queue_nb_elems(d->video_q) > gpps) {
                    int64_t step = 800000 / gpps;       /* 4/5 input tick = 1.25x INPUT realtime */
                    if (!d->hold) atomic_store_explicit(&g_gov_on, 1, memory_order_relaxed);
                    if (d->gov_on) atomic_store_explicit(d->gov_on, 1, memory_order_relaxed);   /* pre16: per-input */
                    if (gov_next_us > gnw) {
                        int64_t want = gov_next_us - gnw, real;
                        av_usleep((unsigned)want);
                        real = av_gettime_relative();
                        /* pre13 ACTUATOR SELF-CHECK: pacing is only as gentle as the sleeps are
                         * honest. A strike = a sleep that WAS the pacing floor (want >= step/2 —
                         * a tiny residual sleep while decode runs behind schedule is not a brake,
                         * and its overshoot self-corrects via the FFMAX resync) waking >50ms late;
                         * 3 strikes in a rolling 10s => the environment is stretching the brake
                         * (cgroup throttle / scheduler starvation) — fail open 60s rather than
                         * under-pace the wire. */
                        if (want >= step / 2 && real - gnw > want + 50000) {
                            if (real - gov_strike_win_us > 10LL * 1000000) {
                                gov_strike_win_us = real;
                                gov_strikes = 0;
                            }
                            atomic_fetch_add_explicit(&g_gov_slip, 1, memory_order_relaxed);
                            if (++gov_strikes >= 3) {
                                /* 60s, not longer: strikes only occur when decode is FAST but
                                 * wakeups are slow (under real compute contention the floor never
                                 * binds, so there is no sleep to strike on) — that is precisely
                                 * the pathological throttled-wakeup case. If it persists, 3 fresh
                                 * strikes re-arm within ~10s of re-engagement; if it passed, a
                                 * healthy actuator must not stay ungoverned for long. */
                                gov_holdoff_until_us = real + 60LL * 1000000;
                                gov_strikes = 0;
                                av_log(NULL, AV_LOG_WARNING,
                                       "[PTV-CATCHGOV] pacing sleeps overshooting (wanted %"PRId64"ms, got %"PRId64"ms, "
                                       "3 strikes in 10s) — governor fails OPEN for 60s (catch-up unpaced; "
                                       "a stretched brake under-paces the wire and wedges)\n",
                                       want / 1000, (real - gnw) / 1000);
                            }
                        }
                        gnw = gov_next_us;              /* pace on the INTENDED schedule (rate-exact) */
                    }
                    gov_next_us = FFMAX(gnw, gov_next_us) + step;
                } else {
                    if (!d->hold) atomic_store_explicit(&g_gov_on, 0, memory_order_relaxed);
                    if (d->gov_on) atomic_store_explicit(d->gov_on, 0, memory_order_relaxed);   /* pre16: per-input */
                    gov_next_us = 0;                    /* incl. untrusted rate: fail open, never wedge */
                }
            }
            d->dec_frames++;
            PTV_HB_VDEC(d->hb_slot, d->hold ? PTV_HB_VDEC_FQSEND : PTV_HB_VDEC_HWUP);
            video_out_xo(d, frame, filt);
        }
    }
    /* flush decoder */
    avcodec_send_packet(d->vdec, NULL);
    while (avcodec_receive_frame(d->vdec, frame) >= 0) {
        if (frame->pts != AV_NOPTS_VALUE)            /* T-416: as above */
            frame->best_effort_timestamp = frame->pts;
        if (frame->flags & AV_FRAME_FLAG_CORRUPT) {
            cc_tap_ordered(d, frame);  /* see above */
            av_frame_unref(frame);
            continue;
        }
        cc_tap_ordered(d, frame);
        d->dec_frames++;
        PTV_HB_VDEC(d->hb_slot, d->hold ? PTV_HB_VDEC_FQSEND : PTV_HB_VDEC_HWUP);
        video_out_xo(d, frame, filt);
    }
    while (d->cc_pend_n)                               /* 2.1 T-326: captions after the last picture */
        cc_pend_tap(d, 0);
    if (d->xo) {                                       /* T-383: a picture still held */
        video_out(d, d->xo, filt);
        av_frame_free(&d->xo);
    }
    /* flush filter graph: push EOF into the src, drain every rung's sink */
    if (d->filtering) {
        int fr = av_buffersrc_add_frame(d->fsrc, NULL); (void)fr;
        atomic_fetch_add_explicit(&g_rf_fo_begun, 1, memory_order_release);   /* T-498 */
        for (i = 0; i < d->n_rung; i++)
            while (av_buffersink_get_frame(d->fsink[i], filt) >= 0) {
                AVFrame *out = ptv_hold_is_bar(filt, av_buffersink_get_time_base(d->fsink[i])) ? NULL : av_frame_alloc();   /* pre9: no hold picture */
                if (out) { av_frame_move_ref(out, filt); push_frame_q(d->frame_q[i], ((d->deep_prime_packets > 0 || atomic_load_explicit(&g_bank_pkts, memory_order_relaxed) > 0 || ptv_fq_startup_lossless()) && i == 0) ? 0 : d->live, &d->framedrop[i], out); }
                else     { av_frame_unref(filt); }
            }
        atomic_store_explicit(&g_rf_fo_done, atomic_load_explicit(&g_rf_fo_begun, memory_order_relaxed), memory_order_release);
    }
done:
    av_frame_free(&filt);
    av_frame_free(&frame);
    sws_freeContext(d->vf_sws);             /* T-406 */
    d->vf_sws = NULL;
    ptv_hold_uninit(d);                     /* 2.0.0-pre9 */
    if (d->hold) {                          /* multiview: signal terminal EOF to the compositor */
        pthread_mutex_lock(&d->hold->lock);
        d->hold->eof = 1;
        pthread_mutex_unlock(&d->hold->lock);
        av_thread_message_queue_set_err_recv(d->hold->q, AVERROR_EOF);   /* drain then EOF the jitter buffer */
    }
    av_thread_message_queue_set_err_send(d->video_q, AVERROR_EOF);   /* unblock demux (a SENDER) */
    if (d->cc.q)                                                     /* -cc_extract: drain, then EOF the emitter */
        av_thread_message_queue_set_err_recv(d->cc.q, AVERROR_EOF);
    for (i = 0; i < d->n_rung; i++)
        av_thread_message_queue_set_err_recv(d->frame_q[i], AVERROR_EOF);  /* EOF to each output (RECEIVER) */
    return NULL;
}

typedef struct MuxArgs {
    AVFormatContext      *ofmt;
    AVThreadMessageQueue *mux_q;
    int                   n_producers;
    int                   err;
    int                   is_master;                  /* Φ1′: rung 0 — compute the wire-DTS sensor here only */
    int                   rung;                       /* pre14: index into g_mux_sent_wc (wire-send watermark) */
    PassStream           *pass;                       /* 2.2.1 T-493: the copied tracks (lang_*) ... */
    int                   n_pass;
    int                   lang_gen;                   /* ... and the g_lang_gen this rung has applied */
} MuxArgs;

/* 2.2.1 T-493: put what the source's PMT now says about the copied tracks onto this rung's output streams (the mpegts muxer
 * writes language, page ids / type and the hearing-impaired flag from them on every PMT) and raise the PMT version, so a
 * receiver that keeps the PMT by its version reads it again. Mux thread only: the muxer reads these here, nowhere else */
static void mux_follow_langs(MuxArgs *m)
{
    int i, changed = 0, gen = atomic_load_explicit(&g_lang_gen, memory_order_acquire);
    if (gen == m->lang_gen)
        return;
    m->lang_gen = gen;
    pthread_mutex_lock(&g_lang_lock);
    for (i = 0; i < m->n_pass; i++) {
        PassStream *ps = &m->pass[i];
        AVStream *os = ps->ost[m->rung];
        const AVDictionaryEntry *ol;
        int hi;
        if (!ps->lang_follow || !os || !ps->lang_now[0])
            continue;
        ol = av_dict_get(os->metadata, "language", NULL, 0);
        hi = !!(os->disposition & AV_DISPOSITION_HEARING_IMPAIRED);
        if (ol && !strcmp(ol->value, ps->lang_now) && hi == ps->lang_hi &&
            os->codecpar->extradata_size == ps->lang_xd_n &&
            (!ps->lang_xd_n || !memcmp(os->codecpar->extradata, ps->lang_xd, ps->lang_xd_n)))
            continue;
        av_dict_set(&os->metadata, "language", ps->lang_now, 0);
        os->disposition = (os->disposition & ~AV_DISPOSITION_HEARING_IMPAIRED) |
                          (ps->lang_hi ? AV_DISPOSITION_HEARING_IMPAIRED : 0);
        if (ps->lang_xd_n > 0) {
            uint8_t *xd = av_mallocz(ps->lang_xd_n + AV_INPUT_BUFFER_PADDING_SIZE);
            if (xd) {
                memcpy(xd, ps->lang_xd, ps->lang_xd_n);
                av_freep(&os->codecpar->extradata);
                os->codecpar->extradata      = xd;
                os->codecpar->extradata_size = ps->lang_xd_n;
            }
        }
        changed++;
    }
    pthread_mutex_unlock(&g_lang_lock);
    if (changed && m->ofmt->priv_data) {
        int64_t v = 0;
        if (av_opt_get_int(m->ofmt->priv_data, "tables_version", 0, &v) >= 0 &&
            av_opt_set_int(m->ofmt->priv_data, "tables_version", (v + 1) & 31, 0) >= 0 && m->is_master)
            av_log(NULL, AV_LOG_WARNING, "[PTV-MUX] output PMT version %"PRId64" \xe2\x86\x92 %"PRId64": %d copied track(s) "
                   "take the source's language / page data\n", v, (v + 1) & 31, changed);
    }
}

static void *mux_thread(void *arg)
{
    MuxArgs *m = arg;
    AVPacket *pkt;
    int done = 0, ret;
    /* 1.0.1-pre26 [PTV-MUXGUARD] survive-first backward-DTS backstop (PTV_NO_MUXGUARD=1
     * disables). Live crash class (NBS/CORELINK 2026-07-25, 8+ in 24h): a remedy-leaked
     * BACKWARD audio label reaches the muxer → lavf mux.c EINVALs the feed ("non
     * monotonically increasing dts") → every rung dies at once (single audio encode fans
     * out) → supervised respawn (and, before pre26, a wedged exit). A dropped packet is a
     * ~24ms content blip; a dead mux is a dead channel. So: mirror lavf's per-stream
     * monotonic check HERE (it fires at FEED time, compute_muxer_pkt_fields — so a
     * last-fed-DTS mirror is exactly aligned with what EINVALs) and DROP the offending
     * packet with a loud rate-limited diag + counter instead of feeding it to its death.
     * LABEL-ONLY: never re-stamps. The EINVAL fatal path below REMAINS as final backstop.
     * No interaction with reanch_mono (that guard drops FRAMES pre-encode; whatever it
     * drops never becomes a packet — this one catches only what actually leaks through). */
    int       mg_n = m->ofmt->nb_streams;
    int64_t  *mg_last = av_malloc_array(mg_n > 0 ? mg_n : 1, sizeof(*mg_last));
    int64_t   mg_dropped = 0, mg_warn_last = 0;
    int64_t   neg_dropped = 0;   /* 2.0.0-pre9.4 (T-083): packets stamped before the house anchor */
    int64_t   mt0 = av_gettime_relative();
    int       mg_test_injected = 0;
    /* 1.0.1-pre27 #62 (pre26 review rider): [PTV-MUXGUARD] drop-span ceiling — per-stream
     * wallclock of the first drop of the current drop run (0 = not dropping; reset when a
     * pkt on that stream is accepted by the guard). STRICT (audio/video) streams only: a
     * 60s drop span with no accept there means the label stream is dead, not leaking —
     * escalate to the fatal path instead of silently discarding that stream forever.
     * Sparse guarded streams (SCTE-35/teletext/DVB-sub) keep the pre26 drop-silently-
     * survive posture: two isolated drops minutes apart (e.g. the sparse-PID wrap-aliasing
     * class, where one forward-aliased accept ratchets mg_last hours ahead) must never
     * kill the channel. Governed by g_muxguard (no guard, no ceiling). */
    int64_t  *mg_dropsince = av_calloc(mg_n > 0 ? mg_n : 1, sizeof(*mg_dropsince));
    /* 1.0.1-pre27 #62 [PTV-MUXTOL] per-rung tolerated-write state (thread-local; one
     * mux_thread per rung): running count, 10s warn rate limit, and the wallclock of the
     * FIRST failure of the current failing run (0 = not failing; cleared by any
     * successful write) — the 60s dead-egress ceiling base. First-failure-based, not
     * last-success-based, so a >60s upstream stall followed by one transient catch-up
     * ENOMEM still gets the full 60s of tolerance (pre27 review finding 3). */
    int64_t   tol_count = 0, tol_warn_last = 0, tol_fail_since = 0;
    if (mg_last)
        for (int i = 0; i < mg_n; i++) mg_last[i] = AV_NOPTS_VALUE;

    for (;;) {
        ret = av_thread_message_queue_recv(m->mux_q, &pkt, 0);
        if (ret < 0)
            break;
        if (!pkt) {                                  /* end-of-stream marker */
            if (++done >= m->n_producers)
                break;
            continue;
        }
        mux_follow_langs(m);                         /* 2.2.1 T-493 */
        {
            int64_t wt0 = g_diag ? av_gettime_relative() : 0;
            int stream_index = pkt->stream_index;
            /* TEST ONLY (pre26 W1/W2 gates):
             * PTV_MUXTEST_BACK_AT_S=<t> re-stamps the first AUDIO packet ≥t s after mux
             * start backward by PTV_MUXTEST_BACK_MS (default 2795 ≈ the live −2794.7ms),
             * once per rung — the live shape: one fanned-out backward audio packet hits
             * every rung at the same content position. 0/unset = off, byte-identical.
             * 1.0.1-pre27 #62 GF gate: PTV_MUXTEST_BACK_HOLD_S=<dur> widens the injection
             * to EVERY audio pkt in [back_at, back_at+hold) — with a back_ms larger than
             * the hold, [PTV-MUXGUARD] then drops continuously for the whole window
             * (exercises the 60s drop-span ceiling below). */
            if (g_muxtest_back_at_us > 0 &&
                pkt->dts != AV_NOPTS_VALUE && stream_index < mg_n &&
                m->ofmt->streams[stream_index]->codecpar->codec_type == g_muxtest_back_type &&
                av_gettime_relative() - mt0 >= g_muxtest_back_at_us &&
                (g_muxtest_back_hold_us > 0
                     ? av_gettime_relative() - mt0 < g_muxtest_back_at_us + g_muxtest_back_hold_us
                     : !mg_test_injected)) {
                int64_t back = av_rescale_q(g_muxtest_back_ms * 1000, AV_TIME_BASE_Q,
                                            m->ofmt->streams[stream_index]->time_base);
                pkt->dts -= back;
                if (pkt->pts != AV_NOPTS_VALUE) pkt->pts -= back;
                if (!mg_test_injected)
                    av_log(NULL, AV_LOG_WARNING,
                           "[PTV-MUXTEST] rung %d: injected backward dts (-%"PRId64"ms) on stream %d "
                           "(gate fixture, PTV_MUXTEST_BACK_AT_S)\n",
                           m->rung, g_muxtest_back_ms, stream_index);
                mg_test_injected = 1;
            }
            /* 2.0.0-pre9.4 (T-083): nothing goes on the wire stamped before the house anchor. A negative dts wraps
             * to ~95,443 s in the 33-bit field — the first AAC packet carries the encoder's priming (1024 samples
             * = −21.3 ms), negative whenever audio starts within 21 ms of the anchor (Cinestar: −18.7 ms; the
             * 2026-10-06 sync_check DESYNC −95,274 s readings). A live decoder joins mid-stream anyway. Keyed on
             * the PRESENTATION time: B-frame video (production NVENC -bf 2) opens with its IDR at pts 0 and dts one
             * frame earlier — dropping on dts removed that IDR and the muxer failed on the next packet (exit at 3.8 s
             * in the production-graph fixture). */
            if ((pkt->pts != AV_NOPTS_VALUE ? pkt->pts : pkt->dts) < 0 && pkt->dts != AV_NOPTS_VALUE) {
                if (!neg_dropped++)
                    av_log(NULL, AV_LOG_WARNING, "[PTV-MUX] rung %d stream %d: dropped a packet stamped before the "
                           "start (%.1f ms) — it would wrap to ~95443 s on the wire\n", m->rung, stream_index,
                           (pkt->pts != AV_NOPTS_VALUE ? pkt->pts : pkt->dts) *
                           av_q2d(m->ofmt->streams[stream_index]->time_base) * 1000);
                av_packet_free(&pkt);
                continue;
            }
            if (g_muxguard && mg_last && pkt->dts != AV_NOPTS_VALUE && stream_index < mg_n) {
                enum AVMediaType mgt = m->ofmt->streams[stream_index]->codecpar->codec_type;
                int     strict = mgt != AVMEDIA_TYPE_SUBTITLE && mgt != AVMEDIA_TYPE_DATA;
                int64_t last   = mg_last[stream_index];
                /* `last != 0` mirrors lavf's `sti->cur_dts &&` quirk: fire iff the muxer
                 * would EINVAL, never stricter. */
                if (last != AV_NOPTS_VALUE && last != 0 &&
                    (strict ? pkt->dts <= last : pkt->dts < last)) {
                    int64_t now = av_gettime_relative();
                    int64_t back_ms = av_rescale_q(last - pkt->dts,
                                                   m->ofmt->streams[stream_index]->time_base,
                                                   (AVRational){ 1, 1000 });
                    mg_dropped++;
                    /* 1.0.1-pre27 #62 rider: STRICT (audio/video) streams only — a 60s
                     * drop span with no accepted pkt = a dead label stream, not a
                     * transient leak — exit for a supervised respawn instead of
                     * discarding that stream forever (the motivating class is the
                     * fanned-out backward audio). Sparse streams (SCTE-35/teletext/
                     * DVB-sub) stay on the pre26 drop-silently-survive posture — two
                     * isolated drops >=60s apart there must never kill the channel. */
                    if (strict && mg_dropsince) {
                        if (!mg_dropsince[stream_index]) {
                            mg_dropsince[stream_index] = now;
                        } else if (now - mg_dropsince[stream_index] >= 60000000) {
                            av_log(NULL, AV_LOG_FATAL,
                                   "[PTV-MUX] rung %d stream %d: MUXGUARD drop span 60s with "
                                   "no accepted pkt on this A/V stream (%"PRId64" dropped on "
                                   "this rung) — label stream dead; exiting for supervised "
                                   "respawn\n", m->rung, stream_index, mg_dropped);
                            fflush(NULL);
                            _exit(1);
                        }
                    }
                    /* WIRE TRUTH FOR THE CC PATH. caps=/cclate= are counted where the
                     * encoder produced a page, which is upstream of here: a teletext packet
                     * the guard refuses was counted as delivered and vanished silently
                     * (that is how the REANCHOR2 caption loss stayed invisible). Count it. */
                    if (m->ofmt->streams[stream_index]->codecpar->codec_id ==
                        AV_CODEC_ID_DVB_TELETEXT)
                        atomic_fetch_add_explicit(&g_cc_mux, 1, memory_order_relaxed);
                    if (now - mg_warn_last >= 1000000) {
                        mg_warn_last = now;
                        av_log(NULL, AV_LOG_WARNING,
                               "[PTV-MUXGUARD] rung %d stream %d: dropped pkt with backward dts "
                               "(-%"PRId64"ms vs last) — remedy leak, channel survives "
                               "(%"PRId64" dropped on this rung so far)\n",
                               m->rung, stream_index, back_ms, mg_dropped);
                    }
                    av_packet_free(&pkt);
                    continue;
                }
                mg_last[stream_index] = pkt->dts;
                if (mg_dropsince) mg_dropsince[stream_index] = 0;   /* accepted — reset the drop span */
            }
            g_muxed_bytes += pkt->size;
            if (g_muxfail_sim_err) {
                /* TEST ONLY (pre27 #62 gates): pretend the write failed inside the window —
                 * the pkt is NOT written (a failed write loses it), matching the real shape. */
                int64_t el = av_gettime_relative() - mt0;
                if (el >= g_muxfail_sim_from_us && el < g_muxfail_sim_to_us)
                    ret = g_muxfail_sim_err;
                else
                    ret = av_interleaved_write_frame(m->ofmt, pkt);
            } else
                ret = av_interleaved_write_frame(m->ofmt, pkt);
            if (g_diag) {
                int64_t dlt = av_gettime_relative() - wt0;
                if (dlt > 800000)
                    av_log(NULL, AV_LOG_WARNING, "[PTV-DIAG] write blocked %"PRId64" ms\n", dlt / 1000);
            }
            av_packet_free(&pkt);
            if (ret < 0 && g_muxtol &&
                (ret == AVERROR(ENOMEM) || ret == AVERROR(EAGAIN))) {
                /* 1.0.1-pre27 #62 [PTV-MUXTOL]: ENOMEM/EAGAIN = transient egress pressure
                 * (the paced-udp fifo is full — Praise_TV glo-2 respawn death loop
                 * 2026-07-24: every restart's catch-up burst overran the bitrate=-paced
                 * fifo_size egress ~6s after anchor, udp.c returned ENOMEM, the fatal path
                 * below killed the channel again). A full fifo drains; a dropped pkt is a
                 * blip. Tolerate: drop + count + rate-limited warn. But 60s since the
                 * FIRST failure of the current failing run with no successful write in
                 * between is a dead egress, not pressure — a dark channel needs the
                 * respawn anyway, so escalate rather than idle as a forever-throttled
                 * zombie. Everything else (EINVAL label corruption = the pre26 crash
                 * class, EPIPE, EIO, ...) stays immediately fatal below.
                 * PTV_NO_MUXTOL=1 reverts. */
                int64_t now = av_gettime_relative();
                tol_count++;
                /* 1.2.0-pre10: the ENOMEM came through the muxer's AVIOContext, whose
                 * writeout() is STICKY — once s->error is set it never calls udp_write
                 * again and write_packet() returns that error for every later packet, so
                 * a single real fifo-full blip became a guaranteed 60 s "egress dead" exit
                 * (cor-3 MV_2x2_RAV daily 02:17, MV_2x2_Curiosity; reproduced locally:
                 * 10 s pause → one ENOMEM → 5651 failures with the wire dark). Clear it so
                 * the next write actually reaches udp_write; the chunk that overflowed is
                 * lost either way (that is the tolerated blip). */
                if (m->ofmt->pb && m->ofmt->pb->error == ret)
                    m->ofmt->pb->error = 0;
                if (!tol_fail_since)
                    tol_fail_since = now;
                else if (now - tol_fail_since >= 60000000) {
                    av_log(NULL, AV_LOG_FATAL,
                           "[PTV-MUX] rung %d egress dead 60s (tolerated %"PRId64" writes) — "
                           "exiting for supervised respawn\n", m->rung, tol_count);
                    fflush(NULL);
                    _exit(1);
                }
                if (now - tol_warn_last >= 10000000) {
                    tol_warn_last = now;
                    av_log(NULL, AV_LOG_WARNING,
                           "[PTV-MUXTOL] rung %d stream %d: %s from mux write — pkt dropped, "
                           "channel survives (%"PRId64" tolerated on this rung so far)\n",
                           m->rung, stream_index,
                           ret == AVERROR(ENOMEM) ? "ENOMEM" : "EAGAIN", tol_count);
                }
                continue;
            }
            if (ret < 0) {
                /* 1.0.1-pre23 #54: a mux write error used to break out of this thread with
                 * ZERO log lines — the wire went dead while the process lived on as a silent
                 * zombie (and, #60: the closed delivery gate then freed every audio packet
                 * into a dead mux_q, removing ALL backpressure from the audio thread — the
                 * sustained-allocation enabler). A dead mux IS a dead channel either way:
                 * die loud so supervisord respawns a working one. No env gate — this is
                 * defense-in-depth, not behavior anyone can want to keep.
                 * 1.0.1-pre26: _exit(1), NOT exit(1). exit() runs atexit/cleanup handlers
                 * from THIS (non-main) thread while udp-rx/CUDA/audio threads run and hold
                 * locks — live-captured wedge (NBS cor-3 / CORELINK glo-2 2026-07-25): the
                 * exiting thread parked in futex_do_wait inside exit cleanup, process
                 * zombied with a dead wire until sync_check bounced it minutes later.
                 * _exit() skips all handlers (fflush(NULL) first so the FATAL line lands). */
                m->err = ret;
                av_log(NULL, AV_LOG_FATAL,
                       "[PTV-MUX] rung %d write failed on stream %d: %s — a dead mux is a dead "
                       "channel; exiting for supervised respawn\n",
                       m->rung, stream_index, av_err2str(ret));
                fflush(NULL);
                _exit(1);
            }
        }
        /* pre14 (§3, owner call 3): per-rung wire-send watermark — stamped ONLY after a
         * SUCCESSFUL interleaved write, so a stalled/backed-up muxer (the Newsmax2 dead
         * rung, invisible to every label-domain signal) goes stale within seconds. The
         * corrector's delivery-liveness gate treats this as the primary signal. */
        tol_fail_since = 0;                      /* pre27 #62: success ends the failing run */
        atomic_store_explicit(&g_mux_sent_wc[m->rung], av_gettime_relative(), memory_order_relaxed);
        g_muxed++;
    }
    if (mg_dropped)
        av_log(NULL, AV_LOG_WARNING, "[PTV-MUXGUARD] rung %d: %"PRId64" backward-dts pkts "
               "dropped in total this run\n", m->rung, mg_dropped);
    if (tol_count)
        av_log(NULL, AV_LOG_WARNING, "[PTV-MUXTOL] rung %d: %"PRId64" egress-pressure write "
               "errors tolerated in total this run\n", m->rung, tol_count);
    av_freep(&mg_last);
    av_freep(&mg_dropsince);
    av_thread_message_queue_set_err_send(m->mux_q, AVERROR_EOF);   /* unblock producers (SENDERS) */
    return NULL;
}

/* resolved per-output selection from an ffmpeg-style command (see resolve_plan) */
/* One TRANSCODED audio output track (copy audio rides the copy[] passthrough list,
 * NOT this, so it keeps demux_pass's wrap unwrap + monotonic-DTS clamp + SCTE rebase). */
typedef struct AOutSpec {
    int            input;                 /* source input index (multiview -map K:a:N); 0 single-input */
    int            stream;                /* input audio stream index within that input */
    const AVCodec *adec;
    const char    *aenc;                  /* -c:a:N encoder name (NULL = aac) */
    const char    *abr;                   /* -b:a:N */
    const char    *filter;                /* -filter:a:N (NULL = global -af) */
    int            ac;                    /* -ac:a:N output channels (0 = default stereo) */
    const char    *lang;                  /* source language (override -metadata later) */
    int            map;                   /* 2.4.1 T-554: the -map (1..) of a track that waits by language and role, else 0 */
    int            plan;                  /* 2.4.1 T-554: its stream in the saved layout (plan_fmt), when deferred and planned from it; else -1 */
    int            deferred;              /* 2.0.2 T-386: the slot was not live at the start (stream = -1) */
    char           bind_spec[128];        /* ... the -map stream specifier, resolved when the slot binds */
    int            rule;                  /* 2.2: produced by an audio rule (spec §7); its tags below, not -metadata:s:a:N */
    char           olang[8];              /* ... output language (label=, else the relabelled source language) */
    char           klang[8];              /* ... the relabelled source language (PID placement) */
    int            odisp;                 /* ... output disposition */
    const char    *title;                 /* ... title= */
} AOutSpec;

typedef struct Sel {
    int            have;                  /* 1 if -map present (explicit plan) */
    int            vstream;               /* input video stream to transcode (-1 none) */
    const AVCodec *vdec;
    const char    *venc;                  /* -c:v encoder name (NULL = default) */
    const char    *vf;                    /* -filter:v / -vf */
    const char    *vbr;                   /* -b:v */
    AOutSpec       aout[PTV_MAX_AUDIO];   /* transcoded audio output tracks */
    int            n_aout;
    int            copy[PTV_MAX_PASS];    /* ALL copy: audio (5.1/2ch) + sub + data + scte */
    int            copy_plan[PTV_MAX_PASS];  /* 2.4.1 T-554: its stream in the saved layout (copy[] is -1 then); -1 = none */
    int            copy_input[PTV_MAX_PASS]; /* source input index per copy stream (multiview) */
    char           copy_olang[PTV_MAX_PASS][8];  /* 2.2: a rule's copy — output language ("" = the source's) */
    char           copy_klang[PTV_MAX_PASS][8];  /* ... and the language that places its PID */
    int            copy_sub[PTV_MAX_PASS];       /* 2.4.1 T-554: picked by -map K:s:main, ... */
    char           copy_slang[PTV_MAX_PASS][8];  /* ... which asked for this language */
    int            copy_page[PTV_MAX_PASS];      /* ... and has it as this one of the PID's languages (a track with a label) */
    unsigned       sub_rule, sub_main;    /* 2.4.1 T-554: inputs whose subtitle a -map K:s:main picked; that have such a -map */
    int            copy_any[PTV_MAX_PASS];       /* 2.4.1 T-554: by a classic -map: from any programme */
    int            copy_decl[PTV_MAX_PASS];      /* 2.2 D37: declared by a rule (-map d:scte35): may be absent */
    int            n_copy;
    PtvBindRule    rules[PTV_MAX_AUDIO];  /* 2.2: the audio rules of this output (the track strings point in here) */
    int            n_rules;
    char           cc_olang[PTV_MAX_INPUT][8];   /* 2.4.1 T-554: s:main's label, for the track made from captions instead */
} Sel;
static const char *og_get(OptionGroup *g, const char *key);
static const char *standby_plan_no(const OptionGroupList *outs, const char *fcomplex, int filtered, int lay, char *vspec, int vspec_size);
static void apply_stream_meta(OptionGroup *g, char t, int idx, AVStream *ost);
struct Input;
static int resolve_plan(struct Input *inputs, int n_input, OptionGroup *outg, Sel *s, int verbose);

/* One ABR ladder rung = one output: its own muxer, video encoder, queues and
 * threads. Audio + passthrough are shared (decoded/copied once, fanned out). */
typedef struct Rung {
    AVFormatContext *ofmt;
    AVCodecContext  *venc;
    AVThreadMessageQueue *frame_q, *mux_q;
    DlvGate          gate;                       /* §7.5a delivery-alignment FIFO (per rung) */
    VideoCtx         vc;
    MuxArgs          ma;
    AVBufferRef     *fhwfr;
    int              fw, fh, fpix;
    char             vlabel[64];                 /* filter output label, ladder only */
    pthread_t        th_output, th_mux, th_wd;
    int              started_output, started_mux, started_wd, hdr_written;
} Rung;

/* Build the whole -cc_extract path in one place: cc_dec on the video input's decode thread,
 * ONE dvb_teletext encoder, one synthetic subtitle stream per rung, and the decode->emitter
 * queue. (The legacy fftools implementation had to split this into a "mark the video stream
 * now, resolve it later" two-phase dance across translation units to satisfy the old CLI's
 * scheduler graph; ptvencoder resolves its whole plan in transcode(), so one function does.)
 *
 * CALL ORDERING IS LOAD-BEARING, from both sides:
 *  - AFTER the decoders exist and after the copy-passthrough streams are created: cc_dec's
 *    ASS subtitle_header is the encoder's mandatory init input, and the copied DVB-sub
 *    streams must already have taken their -metadata:s:s:N indices;
 *  - BEFORE avformat_write_header: mpegtsenc builds the PMT teletext descriptor (0x56) out
 *    of codecpar->extradata, and the encoder only produces those 2 bytes at avcodec_open2.
 *
 * `vin` is the AVFormatContext of THE INPUT THIS EXTRACTION BELONGS TO — passed in
 * explicitly rather than assumed, because the legacy code's bug was exactly this: it walked
 * the filtergraph and then unconditionally took the first video stream of the first input
 * file, so on a mosaic it always bound input 0 (which in the reported incident had no
 * captions at all). Multiview now calls this ONCE PER SLOT, each with its own input, its own
 * cc_dec/encoder/queue/thread and its own subtitle track — no slot is ever guessed.
 *
 * `slot` is the input index (0 for single-input), `sidx` the LOGICAL subtitle index this
 * track takes for -metadata:s:s:N, `first` marks the run's first extraction and `multi`
 * marks multiview for the log lines. */
static int cc_setup(CcCtx *cc, CcTap *tap, AVThreadMessageQueue **cc_q,
                    const AVCodec *cdec, const AVCodec *cenc,
                    AVFormatContext *vin, Rung *rung, int n_rung, OptionGroupList *outs,
                    int slot, int sidx, int first, int multi, const char *olang)
{
    /* the cc_* options configure the extraction for the WHOLE ladder, so they are read from
     * the first output group (like -cc_extract itself). On multiview they apply to every
     * slot: -cc_lang pins the language for all of them, and the page walks per slot below. */
    const char *cclang = og_get(&outs->groups[0], "cc_lang");
    const char *ccpage = og_get(&outs->groups[0], "cc_page");
    const char *ccmag  = og_get(&outs->groups[0], "cc_magazine");
    const char *ccsty  = getenv("PTV_CC_STYLE");
    AVCodecContext *ce;
    int subset, page, magazine, r, k, ret;

    /* --- presentation style (-cc_style, env PTV_CC_STYLE wins so a box can be flipped
     * without touching its channel config). ONE value for the whole run, exactly like
     * -cc_lang: on multiview every slot assembles independently (the latch and the block
     * live in each slot's own CcTap) but they all run the same style. --- */
    if (!ccsty || !ccsty[0])
        ccsty = og_get(&outs->groups[0], "cc_style");
    if (!ccsty || !ccsty[0] || !strcmp(ccsty, "faithful"))
        tap->style = PTV_CC_STYLE_FAITHFUL;
    else if (!strcmp(ccsty, "block"))
        tap->style = PTV_CC_STYLE_BLOCK;
    else {
        av_log(NULL, AV_LOG_ERROR,
               "[PTV-CC] -cc_style \"%s\": expected \"faithful\" (default — transmit every "
               "cc_dec snapshot verbatim, the teletext page mirrors the CC) or \"block\" "
               "(opt-in — transmit only lines the source has finished, roll-up sources "
               "only)\n", ccsty);
        return AVERROR(EINVAL);
    }
    /* --- block mode's PACING FLOOR (env only: it is a readability trim, not a channel
     * property, and the owner tunes it per box). 0 disables pacing entirely. --- */
    {
        const char *hs = getenv("PTV_CC_BLOCK_HOLD_MS");
        long ms = PTV_CC_BLOCK_HOLD_MS;

        if (hs && hs[0]) {
            char *end;
            ms = strtol(hs, &end, 10);
            if (*end || ms < 0 || ms > 10000) {
                av_log(NULL, AV_LOG_ERROR,
                       "[PTV-CC] PTV_CC_BLOCK_HOLD_MS=\"%s\": expected 0-10000 ms (0 = no "
                       "pacing)\n", hs);
                return AVERROR(EINVAL);
            }
        }
        tap->blk_hold_us = (int64_t)ms * 1000;
    }
    /* ONCE per run, not once per input: `first` is the first participating input whatever
     * its input index is. Gating on `slot` (the input index) printed nothing at all on a
     * multiview whose -cc_slots excludes input 0; gating on `sidx` would print nothing when
     * the first selected slot was not live at the start (T-432). */
    if (first) {
        av_log(NULL, AV_LOG_INFO, "[PTV-CC] presentation style: %s\n",
               tap->style == PTV_CC_STYLE_BLOCK ? "block" : "faithful");
        if (tap->style == PTV_CC_STYLE_BLOCK)
            av_log(NULL, AV_LOG_INFO, "[PTV-CC] block pacing floor: %"PRId64" ms%s\n",
                   tap->blk_hold_us / 1000, tap->blk_hold_us ? "" : " (pacing OFF)");
    }

    /* --- cc_dec, on the video input's decode thread (see the CcTap header) --- */
    tap->dec = avcodec_alloc_context3(cdec);
    if (!tap->dec)
        return AVERROR(ENOMEM);
    tap->dec->pkt_timebase = AV_TIME_BASE_Q;      /* the tap stamps its packets in us */
    /* real_time: emit on every CC buffer change instead of waiting for a mode switch — a
     * live channel has no end of stream to flush against. */
    av_opt_set_int(tap->dec, "real_time", 1, AV_OPT_SEARCH_CHILDREN);
    /* 2.0.1 T-319 (measured, v2 roll-up timing media): cc_dec reports the screen at most every
     * real_time_latency_msec (default 200), so a roll-up line reached the tap up to 6 frames after the frame that
     * completed it (+167 ms at 29.97, +184 ms at 59.94). The tap's own debounce / deadline pace the pages: report
     * every change. PTV_CC_RT_LATENCY_MS=200 restores the old cadence. */
    {
        const char *rl = getenv("PTV_CC_RT_LATENCY_MS");
        av_opt_set_int(tap->dec, "real_time_latency_msec", rl ? atoi(rl) : 0, AV_OPT_SEARCH_CHILDREN);
    }
    /* FIELD 1 explicitly. cc_dec's data_field defaults to -1 = "pick the first field that
     * appears" and then IGNORES the other one for the rest of the run. Field 2 carries
     * secondary services (CC3/CC4) and XDS, so on a source whose first A53 pair happens to be
     * field 2 the extraction locks onto XDS and emits two-character fragments that accumulate
     * into garbage — measured on Newsmax2: "HDPAHDPAHDHDPAHD..." on air while stock ffmpeg
     * read real captions off the same source. CC1 (field 1) is the primary caption service. */
    av_opt_set_int(tap->dec, "data_field", 0, AV_OPT_SEARCH_CHILDREN);
    if ((ret = avcodec_open2(tap->dec, cdec, NULL)) < 0) {
        av_log(NULL, AV_LOG_ERROR, "[PTV-CC] open cc_dec: %s\n", av_err2str(ret));
        return ret;
    }
    tap->last_src_us = AV_NOPTS_VALUE;
    tap->last_evt_us = AV_NOPTS_VALUE;
    tap->shown_since_us = AV_NOPTS_VALUE;
    tap->slot        = slot;
    tap->multi       = multi;

    /* --- language: -cc_lang, else the first non-"und" audio language on the video's own
     * input, else English. Drives both the stream metadata (which mpegtsenc writes into the
     * 0x56 descriptor) and the G0 national option subset. --- */
    if ((!cclang || !cclang[0]) && vin) {        /* 2.2 T-072: a deferred slot has no input yet (its bind sets the subset) */
        for (k = 0; k < (int)vin->nb_streams; k++) {
            AVStream *ist = vin->streams[k];
            AVDictionaryEntry *le;
            if (ist->codecpar->codec_type != AVMEDIA_TYPE_AUDIO) continue;
            le = av_dict_get(ist->metadata, "language", NULL, 0);
            if (le && le->value[0] && strcmp(le->value, "und")) { cclang = le->value; break; }
        }
    }
    if (!cclang || !cclang[0]) cclang = "eng";
    subset = lang_to_g0_subset(cclang);
    if (subset < 0) {
        av_log(NULL, AV_LOG_WARNING,
               "[PTV-CC] language \"%s\" has no teletext G0 national option subset — falling "
               "back to English. Accented characters will be de-accented on the wire; pass "
               "-cc_lang with one of eng/deu/swe/fin/hun/ita/fra/spa/por/cze/ces/slk/slo if "
               "that is wrong.\n",
               cclang);
        subset = 0;
    }
    /* The wire truth for the character set, in one line: what we derived, what the encoder
     * will transmit, and the raw header nibble a wire dump shows. Silence here is what let a
     * Spanish channel run for months announcing Swedish/Finnish. */
    av_log(NULL, AV_LOG_INFO,
           "[PTV-CC] language \"%s\" -> G0 subset %d (%s), ETS national option code %d "
           "(page header nibble 0x%X)\n",
           cclang, subset, g0_subset_info[subset].name,
           g0_subset_info[subset].ets, g0_subset_info[subset].ets << 1);

    /* --- the dvb_teletext encoder. magazine/page are operator-settable (base-0 parse, so
     * both 0x88 and 136 work); the defaults are the encoder's own 8 / 0x88 = page 888. --- */
    magazine = ccmag  ? (int)strtol(ccmag,  NULL, 0) : 8;
    page     = ccpage ? (int)strtol(ccpage, NULL, 0) : 0x88;
    if (magazine < 1 || magazine > 8) {
        av_log(NULL, AV_LOG_ERROR, "[PTV-CC] -cc_magazine %d out of range (1-8)\n", magazine);
        return AVERROR(EINVAL);
    }
    if (page < 0 || page > 0xFF) {
        av_log(NULL, AV_LOG_ERROR, "[PTV-CC] -cc_page 0x%X out of range (0x00-0xFF)\n", page);
        return AVERROR(EINVAL);
    }
    /* Teletext page numbers are BCD: BOTH hex digits must be 0-9. A non-BCD value is accepted
     * by strtol and then produces a stream with NO CUES AT ALL — mpegtsenc writes the nibbles
     * into the 0x56 descriptor as decimal digits, so 0xFF announces "page 965" while the wire
     * carries 0xFF, and neither TSDuck nor libzvbi finds anything (measured). 0xFF is also the
     * filler/time-filling page the clear PES switches away to, and 0x00 is the magazine's own
     * rolling header page — neither is a subtitle page. */
    if (page < 0x01 || (page & 0x0F) > 9 || (page >> 4) > 9) {
        av_log(NULL, AV_LOG_ERROR,
               "[PTV-CC] -cc_page 0x%02X is not a teletext page: page numbers are BCD, so both "
               "hex digits must be 0-9 and 00 is reserved (valid 0x01-0x99; the default 0x88 "
               "with -cc_magazine 8 is page 888)\n", page);
        return AVERROR(EINVAL);
    }
    /* Multiview: each slot gets its OWN page, walked in BCD from the base (888, 889, 890,
     * 891) so a receiver browsing teletext sees four distinct pages rather than four things
     * all claiming 888. Separate PIDs would make identical pages legal, but distinct ones
     * cost nothing and are unambiguous everywhere. Nibbles above 9 are skipped — 88A is not
     * a page a normal receiver will show. */
    for (k = 0; k < slot; k++) {
        page = (page & 0x0F) < 9 ? page + 1 : (page & 0xF0) + 0x10;
        /* both nibbles must stay decimal: 0x99 -> 0xA0 is "8A0", not a page any receiver
         * keypad can reach, and > 0xFF alone would let it through silently */
        if (page > 0x99 || (page & 0x0F) > 9) {
            av_log(NULL, AV_LOG_ERROR,
                   "[PTV-CC] -cc_page base 0x%X leaves no room for %d slots\n",
                   ccpage ? (int)strtol(ccpage, NULL, 0) : 0x88, slot + 1);
            return AVERROR(EINVAL);
        }
    }
    ce = avcodec_alloc_context3(cenc);
    if (!ce)
        return AVERROR(ENOMEM);
    cc->enc = ce;
    ce->time_base = AV_TIME_BASE_Q;               /* the emitter stamps in us */
    av_opt_set_int(ce->priv_data, "magazine",  magazine, 0);
    av_opt_set_int(ce->priv_data, "page",      page,     0);
    av_opt_set_int(ce->priv_data, "g0_subset", subset,   0);
    /* MANDATORY: the encoder inits its ASS splitter from subtitle_header and
     * ff_ass_split(NULL) fails — so hand it cc_dec's header, NUL-terminated (the splitter
     * parses it as a C string). */
    if (tap->dec->subtitle_header_size > 0) {
        int hs = tap->dec->subtitle_header_size;
        ce->subtitle_header = av_mallocz(hs + 1);
        if (!ce->subtitle_header)
            return AVERROR(ENOMEM);
        memcpy(ce->subtitle_header, tap->dec->subtitle_header, hs);
        ce->subtitle_header_size = hs;
    }
    if ((ret = avcodec_open2(ce, cenc, NULL)) < 0) {
        av_log(NULL, AV_LOG_ERROR, "[PTV-CC] open dvb_teletext: %s\n", av_err2str(ret));
        return ret;
    }

    /* --- one synthetic subtitle stream per rung --- */
    for (r = 0; r < n_rung; r++) {
        AVStream *os = avformat_new_stream(rung[r].ofmt, NULL);
        if (!os)
            return AVERROR(ENOMEM);
        if ((ret = avcodec_parameters_from_context(os->codecpar, ce)) < 0)
            return ret;
        os->time_base = AV_TIME_BASE_Q;
        av_dict_set(&os->metadata, "language", cclang, 0);   /* the 0x56 descriptor reads this */
        /* -metadata:s:s:N lands on THIS track (index assignment is at the copy fan),
         * which is how the multiview convention (language=mva/mvb/…, title="View N") is
         * applied — and it deliberately runs AFTER the source-derived language above, so the
         * operator's virtual code wins on the wire while the G0 subset stays derived from the
         * REAL language (a slot tagged "mva" must still render its Spanish correctly). */
        if (olang[0]) av_dict_set(&os->metadata, "language", olang, 0);   /* s:main's label */
        apply_stream_meta(&outs->groups[r], 's', sidx, os);
        cc->ost[r] = os;
    }
    cc->lang = cclang;

    if ((ret = av_thread_message_queue_alloc(cc_q, PTV_CC_QDEPTH, sizeof(CcEvent))) < 0)
        return ret;
    av_thread_message_queue_set_free_func(*cc_q, free_cc_msg);
    cc->last_dts        = AV_NOPTS_VALUE;
    cc->last_caption_us = AV_NOPTS_VALUE;
    cc->last_cap_dts    = AV_NOPTS_VALUE;   /* no caption yet => no erase floor */
    cc->rebase_hw       = AV_NOPTS_VALUE;   /* not rebasing */
    cc->slot            = slot;
    cc->multi           = multi;

    /* Two DIFFERENT things, and conflating them is the trap: the source language chooses the
     * teletext G0 national character set, while the tag a player lists is whatever ends up in
     * the stream metadata — which -metadata:s:s:N overrides (multiview sets mva/mvb/mvc/mvd).
     * Keeping them separate is what lets a slot be listed as "mvc" and still render its
     * Spanish accents; deriving the subset from the virtual code would silently give it the
     * English repertoire. Say both, so the log cannot be read as "the output is tagged eng". */
    if (multi)
        av_log(NULL, AV_LOG_INFO,
               "ptvencoder: CC extraction ON for input %d — EIA-608 -> dvb_teletext page "
               "%d%02X, subtitle s:%d in every output; source lang \"%s\" -> G0 subset %d "
               "(character set only — the tag on the wire is s:%d's metadata, e.g. "
               "-metadata:s:s:%d language=mva)\n",
               slot, magazine, page, sidx, cclang, subset, sidx, sidx);
    else
        av_log(NULL, AV_LOG_INFO,
               "ptvencoder: CC extraction ON — EIA-608 -> dvb_teletext page %d%02X, "
               "1 subtitle stream per output; source lang \"%s\" -> G0 subset %d, tagged "
               "\"%s\" unless -metadata:s:s:0 language=... overrides it\n",
               magazine, page, cclang, subset, cclang);
    return 0;
}

/* open one input on its own thread (parallel open: a dead/slow slot must not
 * delay the others, and serial open would block on its long rw_timeout). */
typedef struct OpenArg { Input *in; AVDictionary **opts; } OpenArg;
static void *open_input_thread(void *arg)
{
    OpenArg *o = arg; Input *in = o->in;
    in->open_ret = avformat_open_input(&in->ifmt, in->url, NULL, o->opts);
    if (in->open_ret >= 0) in->open_ret = ptv_find_stream_info(in->ifmt);   /* pre19.1: tolerant AUDIO probe */
    /* 1.2.2 T-073: a stream lavf creates AFTER the open (mpegts auto_guess on a corrupt PID after an outage)
     * starts a codec probe that can never finish, and while it is open ff_read_packet holds back EVERY
     * stream until probesize (5 MB) is queued — 35 s of frozen input on a 2 Mb/s channel, then the whole
     * backlog in one burst. Such streams are dropped by T-064 anyway, so they get no probe. Streams that
     * already exist keep their probe budget (probe_packets is copied at stream creation). */
    if (in->open_ret >= 0) in->ifmt->max_probe_packets = 1;
    return NULL;
}

static int is_net_url(const char *u)
{
    return u && (!strncmp(u, "udp://", 6) || !strncmp(u, "rtp://", 6) || !strncmp(u, "srt://", 6));
}

/* 2.0.0-pre2 (T-056 spec §3/§4): a single live input WAITS for its source instead of exiting.
 * -start_on video (the only value in 2.0.0) = outputs start once the input has a video stream with
 * known geometry; until then open + probe is retried with -reopen_backoff, and -wait_input bounds
 * the wait (default: forever). The source is accepted on the first attempt exactly as before, so a
 * healthy start is unchanged; what changes is that "no packets" and "no SPS/PPS yet" (video 0x0) no
 * longer end the run. Kill switch: PTV_NO_WAIT_START=1 (1.2.x: one attempt, exit on failure). */
#define PTV_PROBING_MAX_US 300000000           /* = the NOVIDEO startup bound */
static const char *g_start_on   = "video";
static int         g_start_on_set;               /* 2.0.2 T-386: -start_on given (a mosaic's default is any) */
static int64_t     g_wait_input_us;              /* 0 = wait forever */
static int64_t     g_slot_wait_us = 3000000;     /* 2.0.2 T-386: mosaic -slot_wait (0 = inf); spec §4. 2.2 T-425: 120 s → 3 s —
                                                  * a dead slot kept the whole mosaic dark 2 min (cor-3 Curiosity 2x2, pre7
                                                  * deploy: slot 2's source down). A multiview's tiles are independent: wait
                                                  * only as long as a healthy slot takes (canaries 0.8-1.9 s, kit 1.8-2.5 s) */
static int64_t     g_regulate_us = -1;           /* 2.2 T-423: -regulate (0 = off); 2.2 T-439: unset = PTV_REGULATE_DEFAULT_US */
static int64_t     g_bind_report_us;             /* 2.2 T-071: -bind_report (0 = off): the input wait, then report + exit */
static _Atomic int g_mv_acq_go;                  /* 2.0.2 T-386: the mosaic starts — live slots stop draining */
/* 2.2 T-435: the CUDA device is created on its own thread from before the inputs open (-init_hw_device cuda...). It took
 * 5.2 s on cor-3; created after the mosaic start it left the slots unread ~8.7 s (with the NVENC opens), the ~5 s udp fifos
 * of the Curiosity 2x2 overran and the overrun hole became the slots' depth (re-locked on air at 76 s, RSS +0.9 GB) */
typedef struct CudaDev {
    pthread_t     th;
    int           started, joined, ret;
    _Atomic int   done;
    char          ord[64];                       /* "" = device 0 */
    AVBufferRef  *dev;
    int64_t       us;                            /* how long the creation took */
} CudaDev;
static CudaDev g_cudadev;
int                g_backoff_s[8] = { 1, 2, 5, 10, 30 };   /* also the 2.0.0-pre5 reopen backoff */
int                g_backoff_n    = 5;

static int parse_backoff(const char *spec)
{
    int n = 0;
    while (spec && *spec && n < 8) {
        char *end; long v = strtol(spec, &end, 10);
        if (end == spec || v < 1 || v > 3600 || (*end && *end != ',')) return AVERROR(EINVAL);
        g_backoff_s[n++] = (int)v;
        spec = *end ? end + 1 : end;
    }
    if (!n) return AVERROR(EINVAL);
    g_backoff_n = n;
    return 0;
}

/* 2.0.0-pre6 (T-056 §5.1, D17): one silent frame of a copied AC-3 / E-AC-3 stream's own codec, rate, layout
 * and bitrate, for the hold fill (a copied track can't be resampled, so its silence must be its own codec).
 * NULL for other codecs (AAC 7.1, DTS, … stay empty while absent) or when the encoder refuses the params. */
static AVPacket *silent_copy_frame(const AVCodecParameters *par, AVRational tb, int64_t *dur)
{
    const AVCodec *c;
    AVCodecContext *e = NULL;
    AVFrame *f = NULL;
    AVPacket *p = NULL;
    int ret;

    if ((par->codec_id != AV_CODEC_ID_AC3 && par->codec_id != AV_CODEC_ID_EAC3) || par->sample_rate <= 0 ||
        !(c = avcodec_find_encoder(par->codec_id)) || !(e = avcodec_alloc_context3(c)))
        return NULL;
    e->sample_rate = par->sample_rate;
    e->sample_fmt  = AV_SAMPLE_FMT_FLTP;
    e->bit_rate    = par->bit_rate;
    e->time_base   = (AVRational){ 1, par->sample_rate };
    if (par->ch_layout.order == AV_CHANNEL_ORDER_UNSPEC)
        av_channel_layout_default(&e->ch_layout, par->ch_layout.nb_channels);
    else
        av_channel_layout_copy(&e->ch_layout, &par->ch_layout);
    ret = avcodec_open2(e, c, NULL);
    if (ret >= 0) ret = (f = av_frame_alloc()) && (p = av_packet_alloc()) ? 0 : AVERROR(ENOMEM);
    if (ret >= 0) {
        f->nb_samples  = e->frame_size;
        f->format      = e->sample_fmt;
        f->sample_rate = e->sample_rate;
        ret = av_channel_layout_copy(&f->ch_layout, &e->ch_layout);
    }
    if (ret >= 0) ret = av_frame_get_buffer(f, 0);
    if (ret >= 0) {
        av_samples_set_silence(f->extended_data, 0, f->nb_samples, f->ch_layout.nb_channels, f->format);
        f->pts = 0;
        ret = avcodec_send_frame(e, f);
    }
    if (ret >= 0) {
        ret = avcodec_receive_packet(e, p);
        if (ret == AVERROR(EAGAIN) && (ret = avcodec_send_frame(e, NULL)) >= 0)
            ret = avcodec_receive_packet(e, p);
    }
    if (ret >= 0) {
        p->pts = p->dts = AV_NOPTS_VALUE;
        p->duration = *dur = av_rescale_q(e->frame_size, e->time_base, tb);
    } else {
        av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] no silent %s frame for the hold fill (%s, %d Hz, %d ch, %"PRId64" b/s): %s\n",
               avcodec_get_name(par->codec_id), c->name, par->sample_rate, par->ch_layout.nb_channels,
               par->bit_rate, av_err2str(ret));
        av_packet_free(&p);
    }
    av_frame_free(&f);
    avcodec_free_context(&e);
    return p;
}

/* 2.4.3 T-702: lavf counts a look at a source in the source's time. One that sends its tables but no picture and no sound
 * (REDE_GOSPEL 2026-12-29) has none: the look never ended, nor did -wait_input / -bind_report, and nothing said why. So a
 * look ends by the wall clock too, well after a healthy one */
#define PTV_LOOK_US     20000000                 /* the longest look asked for (a source with a long GOP) */
#define PTV_LOOK_ADD_US 10000000                 /* on top: the open, the wait for the tables */

/* 2.0.2 T-386: a mosaic slot's open / probe stops when the coordinator gives up on it (or at -t / EOF). The URL
 * context keeps a copy of this callback for the whole run, so the opaque is the slot's own Input. */
static int look_over(const Input *in)
{
    return in->look_end && av_gettime_relative() >= in->look_end;
}

/* waited: a single input's time spent (for -wait_input), -1 = not bounded by it */
static int64_t look_limit(int64_t asked, int64_t waited)
{
    int64_t lim = FFMIN(FFMAX(asked, PTV_LOOK_US), INT64_C(3600000000)) + PTV_LOOK_ADD_US;
    if (waited >= 0 && g_wait_input_us > 0)          /* past it only as long as a healthy look takes */
        lim = FFMIN(lim, FFMAX(g_wait_input_us - waited, PTV_LOOK_ADD_US));
    return lim + FFMAX(g_regulate_us, 0);
}

static int slot_interrupt(void *opaque)
{
    Input *in = opaque;
    return look_over(in) || atomic_load_explicit(&in->acq_abort, memory_order_relaxed) ||
           atomic_load_explicit(&g_t_stop, memory_order_relaxed);
}

/* 2.4.1 T-506 (-standby): the format assumed while a single input has no source yet */
static int         g_sb_w, g_sb_h;               /* 0 = -standby not given */
static AVRational  g_sb_fps, g_sb_sar = { 1, 1 };
/* 2.4.1 T-554: the single input's saved layout while its source is absent at the start. Only the planning reads it (rungs,
 * tracks, rate, PIDs), through plan_fmt(): the outputs come from the same code as with the live source. Never opened,
 * never an input's own context */
static AVFormatContext *g_plan_fmt;
static AVStream        *g_plan_vst;              /* its picture */
static struct { int set, fo; AVRational r; } g_plan_live[PTV_MAX_INPUT];   /* (set 2 = not live, but as that run was built) in the process that is asked for the plan: the
                                                  * inputs its parent saw live at the start, with the rate and field order it saw */
static AVFormatContext *plan_fmt(const Input *in)
{
    return in->ifmt ? in->ifmt : in->plan;
}
#define PTV_ACQ_SLOT    1                        /* a mosaic slot (2.0.2 T-386) */
#define PTV_ACQ_FIRST   2                        /* -standby: the bounded look before the outputs are built */
#define PTV_ACQ_STANDBY 3                        /* -standby: behind the running bars, until the source is live */
#define PTV_SB_NODATA_US 1000000                 /* nothing received for this long at the start = no source */
#define PTV_SB_DATA_US   8000000                 /* data but no usable video for this long (+ -regulate) = the same */

static int sb_first_over(Input *in)
{
    int data;
    if (in->ifmt && in->ifmt->pb && in->ifmt->pb->bytes_read > 0)
        in->acq_seen = 1;                        /* kept over the attempts: a closed one forgets what it read */
    data = ptv_regulated(in->idx) ? ptv_regulate_seen(in->idx) : in->acq_seen;
    return av_gettime_relative() - in->acq_t0 >
           (data ? PTV_SB_DATA_US + FFMAX(g_regulate_us, 0) : PTV_SB_NODATA_US);
}

/* the read interrupt of a single input, for its whole life (the URL context keeps a copy): a -standby's first look ends at
 * its deadline, its acquire at -t; once live it is ptv_src_interrupt() alone */
static int single_interrupt(void *opaque)
{
    Input *in = opaque;
    if (look_over(in))
        return 1;
    if (in->acq_mode && atomic_load_explicit(&g_t_stop, memory_order_relaxed))
        return 1;
    if (in->acq_mode == PTV_ACQ_FIRST && sb_first_over(in))
        return 1;
    return ptv_src_interrupt(NULL);
}

/* one filter of a graph: how far its output size follows its input's. 0 = not (given in numbers), 1 = only the shape (a side of
 * -2, force_original_aspect_ratio), 2 = the size (no scaler, an expression, a side not given) */
static int filter_size_follows(const char *name, const char *opts)
{
    int w = -1, h = -1, size = 0, foar = 0, pos = 0;
    if (strncmp(name, "scale", 5) || !opts)
        return 2;
    while (*opts) {
        char *key = NULL, *val = NULL;
        const char *k;
        int v = 0;
        if (av_opt_get_key_value(&opts, "=", ":", AV_OPT_FLAG_IMPLICIT_KEY, &key, &val) < 0)
            return 2;
        k = key ? key : pos == 0 ? "w" : pos == 1 ? "h" : "";
        pos++;
        if (*val == '-' && val[1] && !val[1 + strspn(val + 1, "0123456789")])
            v = 1;
        else if (*val == '0' || !av_isdigit(*val) || val[strspn(val, "0123456789")])
            v = 2;
        if (!strcmp(k, "force_original_aspect_ratio"))
            foar = strcmp(val, "disable") && strcmp(val, "0");
        else if (!strcmp(k, "s") || !strcmp(k, "size") ||
                 (!strcmp(k, "w") && av_isdigit(*val) && strchr(val, 'x') && !val[strspn(val, "0123456789x")]))
            size = 1;                            /* 640x360 */
        else if (!strcmp(k, "w") || !strcmp(k, "width"))
            w = v;
        else if (!strcmp(k, "h") || !strcmp(k, "height"))
            h = v;
        av_free(key);
        av_free(val);
        opts += *opts == ':';
    }
    return size ? foar : w < 0 || h < 0 ? 2 : FFMAX3(w, h, foar);
}

/* 2.4.1 T-554: does the size of the outputs follow the source's? The same three answers, for the output that follows it most.
 * The graph is read as libavfilter reads it: filters with labels before and after, ',' hands on what has no label */
static int graph_size_follows(const char *graph)
{
    struct { char in[256], out[256]; int prev, next, full, cap, v; } c[96];   /* full = every output has a label */
    const char *p = graph ? graph : "";
    int n = 0, i, j, t, ret = 0;
    memset(c, 0, sizeof c);
    for (p += strspn(p, " \n\t\r"); *p; n++) {
        char *name, *opts = NULL, *l;
        int pads = 1;
        if (n == FF_ARRAY_ELEMS(c))
            return 2;
        for (t = 0; t < 2; t++) {                /* labels, the filter, labels */
            char *lab = t ? c[n].out : c[n].in;
            for (p += strspn(p, " \n\t\r"); *p == '['; p += strspn(p, " \n\t\r")) {
                const int l = strcspn(p, "]") + 1;
                if (!p[l - 1] || strlen(lab) + l >= sizeof c[n].in)
                    return 2;
                av_strlcat(lab, p, strlen(lab) + l + 1);
                p += l;
            }
            if (t)
                break;
            if (!(name = av_get_token(&p, "=,;[")))
                return 2;
            if (*p == '=')
                p++, opts = av_get_token(&p, "[],;");
            c[n].cap = filter_size_follows(name, opts);
            pads = strcmp(name, "split") ? 1 : !opts ? 2 : atoi(opts + strcspn(opts, "0123456789"));
            c[n].v   = 2;
            av_free(name);
            av_free(opts);
        }
        c[n].prev = n && c[n - 1].next && !c[n - 1].full;
        for (l = c[n].out; *l; l += strcspn(l, "]") + 1)
            pads--;
        c[n].full = pads <= 0;
        c[n].next = *p == ',';
        if (*p && *p != ',' && *p != ';')
            return 2;
        p += !!*p;
        p += strspn(p, " \n\t\r");
    }
    for (t = 0; t < n; t++)                      /* along the links, whatever the order the chains are written in */
        for (i = 0; i < n; i++) {
            int in = c[i].prev ? c[i - 1].v : -1;
            const char *l;
            for (l = c[i].in; *l; l += strcspn(l, "]") + 1) {
                char one[256];
                int v = 2;                       /* the source's own */
                av_strlcpy(one, l, FFMIN(sizeof one, strcspn(l, "]") + 2));
                for (j = 0; j < n; j++)
                    if (strstr(c[j].out, one))
                        v = c[j].v;
                in = FFMAX(in, v);
            }
            c[i].v = FFMIN(c[i].cap, in < 0 ? 2 : in);
        }
    for (i = 0; i < n; i++) {                    /* what no filter takes is an output */
        const char *l = c[i].out;
        int is_out = !*l && !c[i].next;
        for (; *l && !is_out; l += strcspn(l, "]") + 1) {
            char one[256];
            av_strlcpy(one, l, FFMIN(sizeof one, strcspn(l, "]") + 2));
            for (j = 0; j < n && !strstr(c[j].in, one); j++) ;
            is_out = j == n;
        }
        if (is_out)
            ret = FFMAX(ret, c[i].v);
    }
    return n ? ret : 2;
}

/* T-506: the video a standby start waits for: the one its -map names (as a live start picks it), else the best one */
static int plan_video(AVFormatContext *f, const char *vspec);
int standby_video(const Input *in)
{
    return plan_video(in->ifmt, in->vspec);
}

/* 2.4.1 T-554: a picture of the saved layout the bars can stand in for: decodable, of a known size the encoders take */
static int plan_video_ok(const AVStream *st)
{
    const AVCodecParameters *p = st->codecpar;
    return p->width >= 16 && p->height >= 16 && !((p->width | p->height) & 1) && avcodec_find_decoder(p->codec_id);
}

static int plan_video(AVFormatContext *f, const char *vspec)
{
    int vs;
    if (!vspec[0])
        return av_find_best_stream(f, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
    for (vs = 0; vs < (int)f->nb_streams; vs++)
        if (f->streams[vs]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
            avformat_match_stream_specifier(f, f->streams[vs], vspec) > 0)
            return vs;
    return AVERROR_STREAM_NOT_FOUND;
}

/* mosaic = 1 (2.0.2 T-386): a mosaic slot's acquire, on its own thread — no 300 s PROBING exit and no -wait_input
 * (the coordinator decides with -slot_wait), the slot's own interrupt, AVERROR_EXIT once the coordinator gave up.
 * mode = PTV_ACQ_*, 0 = a single input that waits here. PTV_ACQ_FIRST returns AVERROR(EAGAIN) at its deadline */
static int input_acquire_loop(Input *in, int idx, const AVDictionary *opts, int mode)
{
    int mosaic = mode == PTV_ACQ_SLOT, sb = mode == PTV_ACQ_FIRST || mode == PTV_ACQ_STANDBY;
    int64_t t0 = av_gettime_relative(), next_note = 0, probing_since = 0;
    int attempt = 0, state = -1;                  /* 0 = WAITING (no data), 1 = PROBING (no video geometry) */
    int nogeo = 0;                                /* T-554: the last look saw the video but no keyframe of it */

    for (;;) {
        AVDictionary *o = NULL;
        char what[192];
        int ret, st, vs, wait_s, cut;
        int64_t now, waited, at0 = av_gettime_relative(), psize;

        attempt++;
        av_dict_copy(&o, opts, 0);                /* open consumes recognized entries: fresh copy per try */
        if (!(in->ifmt = avformat_alloc_context())) { av_dict_free(&o); return AVERROR(ENOMEM); }
        psize = in->ifmt->probesize;
        if (nogeo) {                              /* T-554: lavf's own window (5-8 s) misses the keyframe of a long GOP again and
                                                   * again (Winnies_Playhouse, 8.3 s apart). The look ends as soon as every
                                                   * stream is known, so only this source pays for the longer one */
            int64_t look = 20000000;
            if (!mode && g_wait_input_us > 0)     /* never past -wait_input / -bind_report */
                look = av_clip64(g_wait_input_us - (at0 - t0), 1000000, look);
            av_dict_set_int(&o, "analyzeduration", look, AV_DICT_DONT_OVERWRITE);
            av_dict_set(&o, "probesize", "20000000", AV_DICT_DONT_OVERWRITE);
        }
        in->ifmt->interrupt_callback = mosaic ? (AVIOInterruptCB){ slot_interrupt, in }
                                              : (AVIOInterruptCB){ single_interrupt, in };   /* 2.0.0-pre5 */
        in->look_end = at0 + look_limit(PTV_LOOK_US, mode ? -1 : at0 - t0);
        ret = avformat_open_input(&in->ifmt, in->url, NULL, &o);
        av_dict_free(&o);
        if (ret >= 0) {                           /* T-702: never shorter than the look asked for (-analyzeduration) */
            in->look_end = at0 + look_limit(in->ifmt->max_analyze_duration, mode ? -1 : at0 - t0);
            ret = ptv_find_stream_info(in->ifmt);   /* pre19.1: tolerant AUDIO probe */
        }
        cut = look_over(in);
        in->look_end = 0;
        if (ret >= 0 && in->ifmt->pb && in->ifmt->pb->error == AVERROR_EXIT)   /* a look cut by a deadline is no read error */
            in->ifmt->pb->error = in->ifmt->pb->eof_reached = 0;
        if (mosaic && atomic_load_explicit(&in->acq_abort, memory_order_relaxed)) {   /* given up during the look: lavf may
                                                   * still call a cut look a success; the slot joins later like any other */
            if (in->ifmt) avformat_close_input(&in->ifmt);
            return in->open_ret = AVERROR_EXIT;
        }
        if (ret >= 0 && nogeo && !av_dict_get(opts, "probesize", NULL, 0))
            in->ifmt->probesize = psize;          /* the look only: while the channel runs it bounds how much lavf holds back
                                                   * for a stream it cannot identify (T-073; review of T-554) */
        if (ret >= 0) {
            vs = sb ? standby_video(in) : av_find_best_stream(in->ifmt, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
            if (vs >= 0) {
                const AVStream *vst = in->ifmt->streams[vs];
                const AVCodecParameters *par = vst->codecpar;
                if (par->width > 0 && par->height > 0 && par->format != AV_PIX_FMT_NONE) {
                    int na = 0, ns = 0, nd = 0; unsigned i;
                    for (i = 0; i < in->ifmt->nb_streams; i++) {
                        enum AVMediaType t = in->ifmt->streams[i]->codecpar->codec_type;
                        na += t == AVMEDIA_TYPE_AUDIO; ns += t == AVMEDIA_TYPE_SUBTITLE; nd += t == AVMEDIA_TYPE_DATA;
                    }
                    av_log(NULL, AV_LOG_INFO,
                           "[PTV-SRC] in%d LIVE: video %s %dx%d, audio %d, subtitle %d, data %d "
                           "(after %.1f s, attempt #%d)\n", idx, avcodec_get_name(par->codec_id),
                           par->width, par->height, na, ns, nd,
                           (av_gettime_relative() - t0) / 1e6, attempt);
                    if (!mosaic && idx == 0 && !atomic_load_explicit(&g_t_live_us, memory_order_relaxed))
                        atomic_store_explicit(&g_t_live_us, av_gettime_relative(), memory_order_relaxed);
                    in->ifmt->max_probe_packets = 1;   /* 1.2.2 T-073: no probe for later-born streams */
                    in->open_ret = 0;
                    in->acq_mode = 0;
                    return 0;
                }
                snprintf(what, sizeof what, "video %s pid 0x%x has no known geometry yet (no SPS/PPS "
                         "or keyframe in the probe window)", avcodec_get_name(par->codec_id), vst->id);
                nogeo = 1;
            } else if (sb && in->vspec[0])
                snprintf(what, sizeof what, "no video stream matches -map %s yet", in->vspec);
            else
                snprintf(what, sizeof what, "no video stream in the program yet");
            st = 1;
        } else {
            snprintf(what, sizeof what, "no data (%s)", cut ? "the look at it did not end" : av_err2str(ret));
            st = 0;
        }
        if (mode == PTV_ACQ_FIRST)
            sb_first_over(in);                   /* latch the data evidence before the close */
        if (in->ifmt) avformat_close_input(&in->ifmt);
        if ((sb || mosaic) && atomic_load_explicit(&g_t_stop, memory_order_relaxed))   /* mosaic: a slot without a source
                                                   * kept the process alive after -t (review of T-554) */
            return in->open_ret = AVERROR_EXIT;
        if (mode == PTV_ACQ_FIRST && sb_first_over(in)) {
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d no source at the start: %s after %.1f s on %s\n", idx, what,
                   (av_gettime_relative() - t0) / 1e6, in->url);
            return in->open_ret = AVERROR(EAGAIN);
        }

        now    = av_gettime_relative();
        waited = now - t0;
        /* packets flowing but never a decodable video for 300 s = the NOVIDEO class (today's startup
         * check): exit for a supervised respawn rather than wait silently forever (silent-zombie guard) */
        if (st == 1 && !probing_since) probing_since = now;
        if (st == 0 || cut) probing_since = 0;   /* 2.4.3 T-746: a look ended by the clock = tables only, the source's time stood
                                                  * still: an absent source, waited for as long as it takes */
        if (!mode && probing_since && now - probing_since >= PTV_PROBING_MAX_US) {
            av_log(NULL, AV_LOG_ERROR, "[PTV-SRC] in%d PROBING for %.0f s with packets flowing but no usable "
                   "video: %s on %s — exiting\n", idx, (now - probing_since) / 1e6, what, in->url);
            in->open_ret = AVERROR_INVALIDDATA;
            return in->open_ret;
        }
        if (!mode && g_wait_input_us > 0 && waited >= g_wait_input_us) {
            av_log(NULL, AV_LOG_ERROR, "[PTV-SRC] in%d gave up after %.0f s (-wait_input): %s on %s\n",
                   idx, waited / 1e6, what, in->url);
            in->open_ret = AVERROR(ETIMEDOUT);
            return in->open_ret;
        }
        wait_s = g_backoff_s[FFMIN(attempt, g_backoff_n) - 1];
        if (st == 0 && ptv_url_passive(in->url))   /* no data on udp/rtp: the open listened the whole read
                                                    * timeout already — keep only 1 s between attempt starts */
            wait_s = 0;
        if (sb)                                    /* T-506: the bars run meanwhile — join as soon as it is there */
            wait_s = mode == PTV_ACQ_FIRST ? 0 : FFMIN(wait_s, 2);
        if (mode != PTV_ACQ_FIRST && (st != state || now >= next_note)) {     /* every transition, then 1/min for 10 min, then 1/10 min */
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d %s: %s, %.0f s on %s (attempt #%d, next in %d s)\n",
                   idx, st ? "PROBING" : "WAITING", what, waited / 1e6, in->url, attempt, wait_s);
            state     = st;
            next_note = now + (waited < 600000000 ? 60000000 : 600000000);
        }
        if (!wait_s && now - at0 < 1000000 && mode != PTV_ACQ_FIRST)
            av_usleep((unsigned)(1000000 - (now - at0)));
        for (; wait_s > 0 && !(mosaic && (atomic_load_explicit(&in->acq_abort, memory_order_relaxed) ||
                                          atomic_load_explicit(&g_t_stop, memory_order_relaxed))); wait_s--) {
            ptv_acq_heartbeat();                     /* backoff in 1 s steps: the heartbeat keeps going */
            av_usleep(1000000);
        }
        ptv_acq_heartbeat();
    }
}

/* 2.0.0-pre7: the acquire loop with the `src=waiting` heartbeat armed for its whole duration */
static int input_acquire(Input *in, int idx, const AVDictionary *opts)
{
    int ret;
    atomic_store_explicit(&g_acq_since, av_gettime_relative(), memory_order_relaxed);
    ret = input_acquire_loop(in, idx, opts, 0);
    atomic_store_explicit(&g_acq_since, 0, memory_order_relaxed);
    return ret;
}

/* 2.2 T-435: -init_hw_device cuda=cuda:N / cuda:N[,opts] -> "N" ("" = default device 0) */
static void cuda_ordinal(const char *hwdev, char *buf, size_t sz)
{
    const char *c = hwdev ? strrchr(hwdev, ':') : NULL;
    char *comma;
    *buf = 0;
    if (c && c[1]) {
        snprintf(buf, sz, "%s", c + 1);
        if ((comma = strchr(buf, ','))) *comma = 0;   /* drop trailing ,opts */
    }
}

static void *cuda_dev_thread(void *arg)
{
    CudaDev *cd = arg;
    int64_t t0 = av_gettime_relative();
    const char *ts = getenv("PTV_TEST_HWDEV_S");   /* TEST-ONLY (T-435): the creation takes N s more (cor-3: 5.2 s) */
    if (ts && atoi(ts) > 0)
        av_usleep(atoi(ts) * 1000000U);
    cd->ret = av_hwdevice_ctx_create(&cd->dev, AV_HWDEVICE_TYPE_CUDA, *cd->ord ? cd->ord : NULL, NULL, 0);
    cd->us  = av_gettime_relative() - t0;
    atomic_store_explicit(&cd->done, 1, memory_order_release);
    return NULL;
}

/* joins the device thread once; returns its result (the device stays in g_cudadev.dev for the taker) */
static int cuda_dev_join(void)
{
    if (g_cudadev.started && !g_cudadev.joined) {
        pthread_join(g_cudadev.th, NULL);
        g_cudadev.joined = 1;
    }
    return g_cudadev.ret;
}

/* 2.0.2 T-386: a deferred slot's acquire, on its demux thread (blocks until the source is live; -t / EOF stop it) */
int ptv_slot_acquire(struct Input *in, int idx)
{
    in->acq_mode = g_standby_start ? PTV_ACQ_STANDBY : PTV_ACQ_SLOT;
    return input_acquire_loop(in, idx, in->da.reopen_opts, in->acq_mode);
}

/* 2.0.2 T-386 (spec §4, E13): one mosaic slot's acquire thread. Once LIVE it waits for the start; a slot that has been
 * live for 3 s while the coordinator still waits for a sibling reads and drops its packets, so the mosaic does not open
 * on seconds of stale content (a healthy start, every slot live within 3 s, reads nothing here = as before). */
typedef struct SlotAcq { Input *in; int idx; } SlotAcq;
static void *slot_acquire_thread(void *arg)
{
    SlotAcq *sa = arg;
    Input *in = sa->in;
    AVPacket *pkt;

    if (input_acquire_loop(in, sa->idx, in->da.reopen_opts, 1) >= 0) {
        in->acq_live_wc = av_gettime_relative();
        atomic_store_explicit(&in->acq_live, 1, memory_order_release);
        if ((pkt = av_packet_alloc())) {
            while (!atomic_load_explicit(&g_mv_acq_go, memory_order_acquire) &&
                   !atomic_load_explicit(&in->acq_abort, memory_order_relaxed)) {
                if (av_gettime_relative() - in->acq_live_wc < 3000000 || av_read_frame(in->ifmt, pkt) < 0)
                    av_usleep(20000);
                av_packet_unref(pkt);
            }
            av_packet_free(&pkt);
        }
    }
    atomic_store_explicit(&in->acq_done, 1, memory_order_release);
    return NULL;
}

/* 2.0.2 T-386: the mosaic start (spec §4). -start_on any (mosaic default): every slot LIVE, or -slot_wait expired with
 * at least one LIVE; -start_on all: every slot LIVE. 2.2 T-434: with -regulate the wait is -slot_wait + the regulate
 * delay — a regulated slot delivers its first packet only after the delay, so a bare 3 s always expired before the
 * slots were live and started the mosaic on whichever went live first (a just-live slot then starved 4-8 ticks, ran
 * 160-320 ms deep and the T-422 rule shed it on air: measured kit28 mv04-reg8, -slot_wait 12 = 4 / 4 clean).
 * 2.4.1 T-554: skip = the slots that are not asked now (they join later); dead = it may start with no slot live, on what
 * the saved layouts say. Returns the number of live slots; the others are aborted and closed (in->ifmt NULL). Draining slots get 2 s to leave their read once the start is set; one that does not (its
 * source died during the wait: the read blocks until rw_timeout) is aborted and counts as not live. */
static int mosaic_acquire(Input *inputs, int n_input, unsigned skip, int dead)
{
    SlotAcq sa[PTV_MAX_INPUT];
    int64_t t0 = av_gettime_relative(), now;
    int64_t wait = g_slot_wait_us > 0 ? g_slot_wait_us + g_regulate_us : 0;   /* 2.2 T-434 */
    int all = !strcmp(g_start_on, "all"), k, live = 0, skipped = 0;

    atomic_store_explicit(&g_acq_since, t0, memory_order_relaxed);
    for (k = 0; k < n_input; k++) {
        if (skip >> k & 1) {
            skipped++;
            atomic_store_explicit(&inputs[k].acq_done, 1, memory_order_relaxed);
            continue;
        }
        sa[k] = (SlotAcq){ &inputs[k], k };
        inputs[k].acq_started = !pthread_create(&inputs[k].acq_th, NULL, slot_acquire_thread, &sa[k]);
        if (!inputs[k].acq_started)
            atomic_store_explicit(&inputs[k].acq_done, 1, memory_order_relaxed);
    }
    for (;;) {
        int done = 0, dev = !g_cudadev.started || atomic_load_explicit(&g_cudadev.done, memory_order_acquire);
        now  = av_gettime_relative();
        live = 0;
        for (k = 0; k < n_input; k++) {
            live += atomic_load_explicit(&inputs[k].acq_live, memory_order_acquire);
            done += atomic_load_explicit(&inputs[k].acq_done, memory_order_acquire) &&
                    !atomic_load_explicit(&inputs[k].acq_live, memory_order_acquire);
        }
        if (done == n_input)
            break;
        /* 2.2 T-435: a live slot reads and drops while the CUDA device is still being created (as for a late sibling),
         * so the outputs' setup after the start is all it waits unread */
        if (dev && (live + skipped == n_input || (!all && wait > 0 && (live > 0 || dead) && now - t0 >= wait)))
            break;
        ptv_acq_heartbeat();
        av_usleep(100000);
    }
    atomic_store_explicit(&g_mv_acq_go, 1, memory_order_release);
    for (k = 0; k < n_input; k++) {
        if (!atomic_load_explicit(&inputs[k].acq_live, memory_order_acquire))
            atomic_store_explicit(&inputs[k].acq_abort, 1, memory_order_relaxed);
    }
    for (k = 0; k < n_input; k++) {
        int64_t w0 = av_gettime_relative();
        while (inputs[k].acq_started && !atomic_load_explicit(&inputs[k].acq_done, memory_order_acquire) &&
               av_gettime_relative() - w0 < 2000000)
            av_usleep(10000);
        if (!atomic_load_explicit(&inputs[k].acq_done, memory_order_acquire)) {
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d went quiet while the mosaic waited for its siblings — "
                   "treated as not live\n", k);
            atomic_store_explicit(&inputs[k].acq_abort, 1, memory_order_relaxed);
            atomic_store_explicit(&inputs[k].acq_live, 0, memory_order_relaxed);
        }
        if (inputs[k].acq_started)
            pthread_join(inputs[k].acq_th, NULL);
        if (atomic_load_explicit(&inputs[k].acq_abort, memory_order_relaxed))   /* given up = not live, also when its look
                                                   * ended in the same moment (review of T-554): it joins later */
            atomic_store_explicit(&inputs[k].acq_live, 0, memory_order_relaxed);
        if (!atomic_load_explicit(&inputs[k].acq_live, memory_order_acquire) && inputs[k].ifmt)
            avformat_close_input(&inputs[k].ifmt);
        atomic_store_explicit(&inputs[k].acq_abort, 0, memory_order_relaxed);   /* the URL context keeps the
                                                                                 * callback: never abort the run */
    }
    atomic_store_explicit(&g_acq_since, 0, memory_order_relaxed);
    live = 0;
    for (k = 0; k < n_input; k++)
        live += atomic_load_explicit(&inputs[k].acq_live, memory_order_acquire);
    {
        char not_live[64] = "";
        for (k = 0; k < n_input; k++)
            if (!atomic_load_explicit(&inputs[k].acq_live, memory_order_acquire))
                av_strlcatf(not_live, sizeof not_live, "%s%d", *not_live ? "," : "", k);
        if (live == n_input)
            av_log(NULL, AV_LOG_INFO, "[PTV-OUT] mosaic start: all %d slots live after %.1f s\n", n_input,
                   (av_gettime_relative() - t0) / 1e6);
        else
            av_log(NULL, AV_LOG_WARNING, "[PTV-OUT] slot_wait %.0f s expired: starting with %d of %d slots live — "
                   "slot(s) %s not live\n", wait / 1e6, live, n_input, not_live);
    }
    return live;
}

/* ==================== deterministic output PID plan (-pid_plan) ====================
 *
 * v2 — CONTENT-KEYED STATIC MAP (1.2.1-pre1, DEFAULT). Owner requirement 2026-09-17: when a
 * source gains (or loses) an audio or subtitle track, no OTHER track's output PID may change,
 * across restarts, with no state on the box and no per-channel setup. That is only possible
 * when a track's PID is a pure function of the track's OWN identity — never of which other
 * tracks are present. v1 (below) packed each class densely from a base, so adding `ara` to a
 * channel carrying `deu`,`eng` shifted both. v2 maps identity -> PID statically:
 *
 *   identity = (class, variant, language);   PID = block(class, variant) + rank(language)
 *
 *   200          video (PCR rides it)
 *   500..599     data, by codec: scte_35 500, timed_id3 501, smpte_2038 502, smpte_klv 503
 *   1000..1999   audio, <= 2 channels (the transcoded track, or a copied stereo/mono track)
 *   2000..2999   audio, > 2 channels (multichannel passthrough, e.g. AC-3 5.1)
 *   3000..3999   DVB subtitle, plain
 *   4000..4999   audio description (source disposition visual_impaired or descriptions;
 *                single input only — a mosaic slot is keyed by slot)   [2.0.0]
 *   5000..5999   DVB subtitle, hearing-impaired
 *   6000..6999   teletext copied from the source
 *   7000..7999   teletext synthesised from CC (-cc_extract), keyed on the resolved -cc_lang
 *
 * Inside a 1000-block: offset 0..483 = the 484 ISO 639-2/B languages in the FROZEN
 * alphabetical order of ptvencoder_lang.h (generated once from lavf's avlanguage.c, never
 * regenerated — a change would move PIDs fleet-wide); 484..499 = RESERVED for future ISO
 * 639-2 additions, each APPENDED by hand to ptvencoder_lang.h at the next free rank (lavf's
 * own table is not consulted at run time, so an upstream change moves nothing here);
 * 500..915 = the private-use codes qaa..qpz (16*26 = 416); 916..979 = OVERFLOW for
 * malformed tags and same-identity duplicates, packed in the v1 comparator order (the ONE
 * place a PID can still move, and it says so on its log row); 980..999 unused. The language key is the SOURCE tag normalised:
 * two-letter and 639-2/T spellings fold onto the /B code (deu=ger, fra=fre, mkd=mac, en=eng),
 * the deprecated scc/scr onto srp/hrv, an absent tag is `und`, a comma list (multi-language
 * teletext descriptor) keys on its first entry. A `-metadata` relabel never moves a PID.
 * Variant defines identity, codec does not: a stereo `eng` track keeps 1122 whether it is our
 * AAC or a copied AC-3 stereo, so two stereo `eng` tracks on one channel are duplicates and
 * the second goes to overflow.
 *
 * MULTIVIEW: the SLOT is the identity, not the language. The driver emits one stereo audio and
 * at most one subtitle per slot and relabels them mva/mvb/mvc/mvd (SV_MULTIVIEW_CODES); slots
 * often share a source language (four `eng` news feeds, four `slv` Cinestar feeds). So in a
 * mosaic: audio 1000+slot, DVB sub 3000+slot, source teletext 6000+slot, CC teletext
 * 7000+slot, slot = input index. Changing the virtual codes moves only the wire tag.
 *
 * v1 — PACKED PLAN (1.2.0-pre8, `-pid_plan v1`, kept for rollback and for channels whose
 * consumer still keys on the 1.2.0 layout). mpegtsenc numbers an output stream
 * `start_pid + i` unless the application sets AVStream.id (>= 16), so with no plan the output
 * PID of a track is a function of the SOURCE's stream ORDER. Cinestar's provider alternates
 * between two mux variants that carry the same four subtitle languages in a different order
 * (and on different source PIDs), so hrv/slv/mkd/srp landed on different output PIDs from one
 * restart to the next. v1 gives each class a decimal window of 100 (video 200, audio 300+,
 * subtitle 400+, data 500+), sorts each class by CONTENT and packs from the base.
 *
 * ORDER WITHIN A CLASS (v1 placement; v2 uses it only to decide who wins a duplicate and how
 * the overflow area is packed) — a total order, so two runs over the same CONTENT agree:
 *   1. tracks this run MAPPED or SYNTHESISED first, in their own order (the rung's video;
 *      then transcoded audio in -map order; then CC->teletext tracks in -cc_slots slot order);
 *   2. then COPIED tracks, by these keys in order:
 *        a. SCTE-35 first (data class only);
 *        b. SOURCE language tag (absent sorts last);
 *        c. the class CONTENT sub-key `ckey` — subtitles: plain before hearing-impaired
 *           (lavf derives AV_DISPOSITION_HEARING_IMPAIRED from the DVB subtitling_type,
 *           mpegts.c:2223-2231); audio: MORE channels first (5.1 before stereo);
 *        d. codec name;
 *        e. INPUT INDEX — before any source-side key, so renumbering ONE multiview slot's
 *           source cannot move another slot's PIDs (review F1);
 *        f. source PID, then source stream index — the RESIDUAL TIE ONLY.
 *
 * Both versions REORDER the muxer's stream array into PID order before avformat_write_header,
 * so the PMT ES loop reads in PID order. PCR needs no configuration: mpegtsenc picks the first
 * video stream (select_pcr_streams) = PID 200. v2 moves the PMT to PID 100 (2.0.0; the muxer
 * default 4096 sat in the middle of the 4000 block); v1 and off keep 4096. An explicit
 * -mpegts_pmt_start_pid on the output wins.
 *
 * WHAT DOES *NOT* CHANGE: the per-type option indices. -metadata:s:s:N / -disposition:a:N /
 * -c:a:N still count in RESOLVE order (CC tracks s:0..s:(n_cc-1), then copied subs), because
 * they are applied at stream creation, before this runs. Only the wire layout is planned.
 * The PHYSICAL output stream order DOES change (both plans reorder the muxer's array), so a
 * downstream consumer that selects by output stream position rather than by PID or language
 * sees a different track. */
#define PTV_PID_CLASSES  4
#define PTV_PID_SPAN     100          /* v1: PIDs reserved per class */

/* v2 layout */
#define PTV_V2_VIDEO     200
#define PTV_V2_DATA      500
#define PTV_V2_AUDIO     1000         /* <= 2 channels */
#define PTV_V2_AUDIO_MC  2000         /* >  2 channels */
#define PTV_V2_SUB       3000         /* DVB subtitle, plain */
#define PTV_V2_AUDIO_AD  4000         /* audio description (single input) */
#define PTV_V2_SUB_HI    5000         /* DVB subtitle, hearing-impaired */
#define PTV_V2_PMT       "100"        /* PMT PID under v2 (mpegts_pmt_start_pid) */
#define PTV_V2_TTX       6000         /* teletext copied from the source */
#define PTV_V2_CCTTX     7000         /* teletext synthesised from CC */
#define PTV_V2_PRIV      500          /* offset of the private-use codes qaa..qpz (416) */
#define PTV_V2_OVER      916          /* offset of the overflow area in a 1000-block */
#define PTV_V2_OVER_N    64
#define PTV_V2_DATA_OVER 90           /* data block: overflow 590..599 */
#define PTV_V2_DATA_OVER_N 10

typedef struct PidPlan {
    int  ver;                         /* 0 = off (legacy start_pid + i), 1 = packed plan, 2 = static map */
    int  on;                          /* ver > 0 */
    int  base[PTV_PID_CLASSES];       /* v1 only: video, audio, subtitle, data */
    const char *src;                  /* "default" / "-pid_plan" / "env PTV_PID_PLAN" */
} PidPlan;

/* one LOGICAL track = one output stream in EVERY rung (they are created in lock-step, so
 * the creation index is the same in each muxer) — hence one entry plans all rungs at once. */
typedef struct PidEnt {
    AVStream   *ost[PTV_MAX_RUNG];
    int         cls;                  /* 0 video, 1 audio, 2 subtitle, 3 data */
    int         mapped;               /* 1 = mapped/synthesised (keeps `ord`), 0 = copied */
    int         ord;                  /* mapped order: video 0, audio track k, CC slot ci */
    int         scte;                 /* data class: SCTE-35 leads it */
    const char *lang;                 /* SOURCE language tag (NULL = none, sorts last) — SORT KEY */
    /* class content sub-key, PRE-NORMALISED so plain ASCENDING is the wire order: subtitles =
     * the hearing-impaired flag (plain first); audio = -nb_channels (5.1 before stereo);
     * 0 for every other class. Keeps the comparator one line and the direction in one place. */
    int         ckey;
    int         ad;                   /* audio: audio description (SOURCE disposition) */
    const char *codec;
    enum AVCodecID cid;
    int         src_pid, in_idx, src_idx;
    char        srcs[32];             /* "in#0:3" / "mosaic" / "cc in#0" — for the log */
    int         pid;
    /* v2 identity */
    int         ch;                   /* OUTPUT channel count (audio) */
    int         rank;                 /* language rank, -1 = malformed */
    char        norm[4];              /* normalised /B code (or private-use code) */
    char        why[80];              /* row annotation: "rank 122 (eng)" / "slot 2" / "OVERFLOW: ..." */
} PidEnt;

static const char *const pid_cls_name[PTV_PID_CLASSES] = { "video", "audio", "subtitle", "data" };
static const int         pid_cls_default[PTV_PID_CLASSES] = { 200, 300, 400, 500 };

static int pid_cls_of(enum AVMediaType t)
{
    return t == AVMEDIA_TYPE_VIDEO ? 0 : t == AVMEDIA_TYPE_AUDIO ? 1 :
           t == AVMEDIA_TYPE_SUBTITLE ? 2 : 3;
}

/* NULL / empty sorts AFTER every real language */
static int pid_lang_cmp(const char *a, const char *b)
{
    int na = !a || !a[0], nb = !b || !b[0];
    if (na || nb) return na - nb;
    return strcmp(a, b);
}

static int pid_ent_cmp(const void *pa, const void *pb)
{
    const PidEnt *a = pa, *b = pb;
    int d;
    if ((d = a->cls    - b->cls))    return d;
    if ((d = b->mapped - a->mapped)) return d;        /* mapped/synthesised tracks lead */
    if (a->mapped)     return a->ord - b->ord;
    if ((d = b->scte   - a->scte))   return d;        /* data: SCTE-35 owns the class base */
    if ((d = pid_lang_cmp(a->lang, b->lang))) return d;
    if ((d = a->ckey   - b->ckey))   return d;        /* content: HI flag / channel count */
    if ((d = strcmp(a->codec, b->codec)))     return d;
    /* input index BEFORE any source-side key: renumbering one multiview slot's source must
     * not renumber another slot's output PIDs (review F1). */
    if ((d = a->in_idx  - b->in_idx))  return d;
    /* residual tie only — content-identical duplicates keep the source's relative order */
    if ((d = a->src_pid - b->src_pid)) return d;
    return a->src_idx - b->src_idx;
}

static int pid_ent_cmp_pid(const void *pa, const void *pb)
{
    return ((const PidEnt *)pa)->pid - ((const PidEnt *)pb)->pid;
}

/* v2 language key: normalise the SOURCE tag and return its rank in the frozen table
 * (0..PTV_LANG_N-1), a private-use offset (500..915), or -1 for a malformed tag. `norm` receives the
 * normalised code (the /B spelling for any alias) — NUL-terminated, for the log. */
static int pid_lang_rank(const char *tag, char norm[4])
{
    char c[4] = { 0 };
    int i, len = 0, lo, hi;

    if (tag)
        for (i = 0; tag[i] && tag[i] != ','; i++) {   /* multi-language teletext: first entry */
            if (len < 3) c[len] = av_tolower((unsigned char)tag[i]);
            len++;
        }
    if (len == 0) { memcpy(c, "und", 4); len = 3; }
    memcpy(norm, c, 4);
    if (len > 3 || len < 2) return -1;
    for (i = 0; i < len; i++)
        if (c[i] < 'a' || c[i] > 'z') return -1;
    if (len == 3) {
        lo = 0; hi = PTV_LANG_NSORTED - 1;            /* the /B list is alphabetical ... */
        while (lo <= hi) {
            int mid = (lo + hi) / 2, d = strcmp(c, ptv_lang_bibl[mid]);
            if (!d) return mid;
            if (d < 0) hi = mid - 1; else lo = mid + 1;
        }
        for (i = PTV_LANG_NSORTED; i < PTV_LANG_N; i++)  /* ... appended additions are not */
            if (!strcmp(c, ptv_lang_bibl[i])) return i;
        if (c[0] == 'q' && c[1] >= 'a' && c[1] <= 'p')  /* private use qaa..qpz */
            return PTV_V2_PRIV + (c[1] - 'a') * 26 + (c[2] - 'a');
    }
    for (i = 0; i < PTV_LANG_NALIAS; i++)
        if (!strcmp(c, ptv_lang_alias[i].from)) {
            memcpy(norm, ptv_lang_bibl[ptv_lang_alias[i].rank], 4);
            return ptv_lang_alias[i].rank;
        }
    return -1;
}

int ptv_lang_norm(const char *tag, char norm[4])
{
    return pid_lang_rank(tag, norm);
}

/* 2.3 T-543 (owner 2026-12-04 / decisions 4 and 6): -audio_langs por,eng — the DECLARED audio layout. Each language becomes
 * one audio rule -map 0:a:lang=xxx,decl=1,label=xxx (the first default=1): the track exists from the first tick on the
 * language's v2 PID whatever the source carries (silent until the language appears, adopted in-process then), so the
 * first PMT is the last. Single input, transcoded tracks only; no other audio map beside it. Rewrites argv before the
 * ladder expands it (the maps then go to every rung like any other output option). */
static int ptv_decl_expand(int *pargc, char ***pargv)
{
    int argc = *pargc, i, n = 0, nl = 0, nocc = 0;
    char **argv = *pargv, **out;
    const char *list = NULL;
    char seen[PTV_MAX_AUDIO][4], *maps[PTV_MAX_AUDIO];

    /* once per output block (the wrapper writes one block per rung; -ladder copies one): the same list everywhere */
    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "-audio_langs") && i + 1 < argc) {
            if (list && strcmp(list, argv[i + 1])) {
                av_log(NULL, AV_LOG_ERROR, "-audio_langs: '%s' and '%s' — one declared layout per channel\n",
                       list, argv[i + 1]);
                return AVERROR(EINVAL);
            }
            list = argv[i + 1];
            nocc++;
        }
    for (i = 1; i < argc; i++)   /* Codex merged review M3: decl= is -audio_langs's own, never written by hand */
        if (!strcmp(argv[i], "-map") && i + 1 < argc && strstr(argv[i + 1], ",decl=")) {
            PtvBindRule r;
            const char *m = argv[i + 1] + strspn(argv[i + 1], "0123456789");
            if (*m == ':') m++;
            /* T-621 (1): only an audio RULE carries decl= (a metadata selector a:m:title:… is the user's text); a rule
             * the parser refuses for its decl= (a:main,decl=1) gets this message too */
            if (ptv_bind_parse(m, &r) != 0) {
                av_log(NULL, AV_LOG_ERROR, "-map %s: decl= is internal — declare the audio with -audio_langs\n", argv[i + 1]);
                return AVERROR(EINVAL);
            }
        }
    if (!list)
        return 0;
    for (i = 1; i < argc; i++)
        if (!strcmp(argv[i], "-map") && i + 1 < argc) {
            const char *m = argv[i + 1];
            while (*m >= '0' && *m <= '9') m++;
            if (m != argv[i + 1] && *m == ':' && m[1] == 'a') {
                av_log(NULL, AV_LOG_ERROR, "-audio_langs declares the audio: -map %s beside it is not allowed\n",
                       argv[i + 1]);
                return AVERROR(EINVAL);
            }
        }
    {
        char buf[256], *w, *sp = NULL;
        av_strlcpy(buf, list, sizeof buf);
        for (w = av_strtok(buf, ",", &sp); w; w = av_strtok(NULL, ",", &sp)) {
            char norm[4];
            int j;
            if (ptv_lang_norm(w, norm) < 0 || !strcmp(norm, "und") || strlen(w) != 3) {
                av_log(NULL, AV_LOG_ERROR, "-audio_langs %s: '%s' is not an ISO 639-2 language (und is not declarable)\n",
                       list, w);
                return AVERROR(EINVAL);
            }
            for (j = 0; j < nl && strcmp(seen[j], norm); j++) ;
            if (j < nl) {
                av_log(NULL, AV_LOG_ERROR, "-audio_langs %s: %s given twice\n", list, norm);
                return AVERROR(EINVAL);
            }
            if (nl >= PTV_MAX_AUDIO) {
                av_log(NULL, AV_LOG_ERROR, "-audio_langs %s: at most %d languages\n", list, PTV_MAX_AUDIO);
                return AVERROR(EINVAL);
            }
            memcpy(seen[nl], norm, 4);
            if (!(maps[nl] = av_asprintf("0:a:lang=%s,decl=1,label=%s%s", norm, norm, !nl ? ",default=1" : "")))
                return AVERROR(ENOMEM);
            nl++;
        }
    }
    if (!nl) {
        av_log(NULL, AV_LOG_ERROR, "-audio_langs: empty\n");
        return AVERROR(EINVAL);
    }
    g_decl_on = 1;
    if (!(out = av_calloc(argc + nocc * 2 * nl + 1, sizeof(*out))))
        return AVERROR(ENOMEM);
    for (i = 0; i < argc; i++) {
        int j;
        if (!strcmp(argv[i], "-audio_langs") && i + 1 < argc) {
            for (j = 0; j < nl; j++) {
                out[n++] = (char *)"-map";
                out[n++] = maps[j];
            }
            i++;
            continue;
        }
        out[n++] = argv[i];
    }
    *pargc = n;
    *pargv = out;
    return 0;
}

/* -pid_plan "v2" (default) | "v1[,<class>=<base>,...]" | "<class>=<base>,..." (= v1) | "off".
 * PTV_PID_PLAN wins over the flag, so a box or one channel can be flipped without touching
 * the driver — same precedence as PTV_CC_STYLE. */
static int pid_plan_parse(OptionGroupList *outs, PidPlan *p)
{
    const char *spec = getenv("PTV_PID_PLAN");
    char buf[256], *tok, *save = NULL;
    int seen[PTV_PID_CLASSES] = {0};
    int c, gi;

    p->ver = 2;
    p->on  = 1;
    p->src = "default";
    for (c = 0; c < PTV_PID_CLASSES; c++) p->base[c] = pid_cls_default[c];

    if (spec && spec[0]) p->src = "env PTV_PID_PLAN";
    else {
        spec = og_get(&outs->groups[0], "pid_plan");
        if (spec && spec[0]) p->src = "-pid_plan";
    }
    /* one plan per RUN: every rung is the same SPTS layout, so it is read from output 0 */
    for (gi = 1; gi < outs->nb_groups; gi++) {
        const char *o = og_get(&outs->groups[gi], "pid_plan");
        if (o && (!spec || strcmp(o, spec)))
            av_log(NULL, AV_LOG_WARNING,
                   "[PTV-PID] -pid_plan on output %d is IGNORED — one plan applies to the "
                   "whole ladder and is read from the first output\n", gi);
    }
    if (!spec || !spec[0]) return 0;
    if (!strcmp(spec, "off")) { p->ver = 0; p->on = 0; return 0; }
    if (!strcmp(spec, "v2")) return 0;
    if (!strncmp(spec, "v2,", 3)) {
        av_log(NULL, AV_LOG_ERROR,
               "[PTV-PID] -pid_plan v2 takes no parameters — the layout is fixed by design "
               "(PID = block + language rank); use v1,<class>=<base>,... for a custom base\n");
        return AVERROR(EINVAL);
    }
    p->ver = 1;
    if (!strcmp(spec, "v1")) return 0;
    if (!strncmp(spec, "v1,", 3)) spec += 3;

    /* refuse rather than truncate: a spec cut mid-number would silently become another plan
     * (review F4 — "data=5001" losing its last digit is a valid-looking 500) */
    if (strlen(spec) >= sizeof buf) {
        av_log(NULL, AV_LOG_ERROR,
               "[PTV-PID] -pid_plan is %zu characters, the limit is %zu — a plan this long is "
               "a mistake, and truncating it would silently produce a DIFFERENT plan\n",
               strlen(spec), sizeof buf - 1);
        return AVERROR(EINVAL);
    }
    snprintf(buf, sizeof buf, "%s", spec);
    for (tok = av_strtok(buf, ",", &save); tok; tok = av_strtok(NULL, ",", &save)) {
        char *eq = strchr(tok, '=');
        long v;
        char *end;
        if (!eq) goto bad;
        *eq = 0;
        for (c = 0; c < PTV_PID_CLASSES; c++) if (!strcmp(tok, pid_cls_name[c])) break;
        if (c == PTV_PID_CLASSES) goto bad;
        if (seen[c]++) {                          /* review F7: last-wins was a silent trap */
            av_log(NULL, AV_LOG_ERROR,
                   "[PTV-PID] -pid_plan names class \"%s\" more than once — say it once\n",
                   pid_cls_name[c]);
            return AVERROR(EINVAL);
        }
        v = strtol(eq + 1, &end, 10);
        if (*end || v < 32 || v > 8000) {
            av_log(NULL, AV_LOG_ERROR,
                   "[PTV-PID] -pid_plan %s=%s: base PID must be 32-8000 (PIDs below 32 are "
                   "reserved, and a class needs its %d-PID window below 8191)\n",
                   tok, eq + 1, PTV_PID_SPAN);
            return AVERROR(EINVAL);
        }
        p->base[c] = (int)v;
    }
    for (c = 0; c < PTV_PID_CLASSES; c++) {
        int c2;
        for (c2 = c + 1; c2 < PTV_PID_CLASSES; c2++)
            if (FFABS(p->base[c] - p->base[c2]) < PTV_PID_SPAN) {
                av_log(NULL, AV_LOG_ERROR,
                       "[PTV-PID] -pid_plan: %s=%d and %s=%d overlap — each class owns a "
                       "%d-PID window\n", pid_cls_name[c], p->base[c],
                       pid_cls_name[c2], p->base[c2], PTV_PID_SPAN);
                return AVERROR(EINVAL);
            }
    }
    return 0;
bad:
    av_log(NULL, AV_LOG_ERROR,
           "[PTV-PID] -pid_plan \"%s\": expected \"v2\", \"off\", or \"v1\" optionally followed "
           "by a comma-separated list of <class>=<base> (video/audio/subtitle/data), e.g. "
           "v1,video=200,audio=300,subtitle=400,data=500\n", spec);
    return AVERROR(EINVAL);
}

/* Language column shared by both plans: the SORT/KEY used the SOURCE tag, the WIRE carries
 * whatever a -metadata:s:<t>:N override put there. Print the source tag, and when the two
 * differ show both — "hrv(wire:mva)" — so the line can never be read as "this PID was placed
 * by mva". */
static void pid_lang_col(const PidEnt *e, char *out, size_t n)
{
    const AVDictionaryEntry *w = av_dict_get(e->ost[0]->metadata, "language", NULL, 0);
    const char *src  = e->lang && e->lang[0] ? e->lang : NULL;
    const char *wire = w && w->value[0] ? w->value : NULL;
    if (src && wire && strcmp(src, wire)) snprintf(out, n, "%s(wire:%s)", src, wire);
    else if (!src && wire)                snprintf(out, n, "--(wire:%s)", wire);
    else                                  snprintf(out, n, "%s", src ? src : "--");
}

/* REWRITE each rung's stream array in `ent` order so the PMT ES loop matches. Safe here and
 * only here: every runtime packet takes its pkt->stream_index from ost->index live
 * (clock/demux), nothing has cached an index yet, and write_header has not run. */
static int pid_plan_commit(const PidEnt *ent, int n, Rung *rung, int n_rung)
{
    int i, r;
    for (r = 0; r < n_rung; r++) {
        if ((int)rung[r].ofmt->nb_streams != n) {
            av_log(NULL, AV_LOG_ERROR, "[PTV-PID] output %d has %d streams, planned %d\n",
                   r, rung[r].ofmt->nb_streams, n);
            return AVERROR_BUG;
        }
        for (i = 0; i < n; i++) {
            rung[r].ofmt->streams[i]        = ent[i].ost[r];
            rung[r].ofmt->streams[i]->index = i;
            rung[r].ofmt->streams[i]->id    = ent[i].pid;
        }
    }
    return 0;
}

/* v1: sort into plan order, pack each class from its base. */
static int pid_plan_apply_v1(const PidPlan *p, PidEnt *ent, int n, Rung *rung, int n_rung)
{
    int i, ret, cnt[PTV_PID_CLASSES] = {0};

    qsort(ent, n, sizeof *ent, pid_ent_cmp);
    for (i = 0; i < n; i++) {
        if (cnt[ent[i].cls] >= PTV_PID_SPAN) {
            av_log(NULL, AV_LOG_ERROR,
                   "[PTV-PID] more than %d %s streams — the class window %d..%d is full; "
                   "widen it with -pid_plan or drop streams (never silently wrapping into "
                   "the next class)\n", PTV_PID_SPAN, pid_cls_name[ent[i].cls],
                   p->base[ent[i].cls], p->base[ent[i].cls] + PTV_PID_SPAN - 1);
            return AVERROR(EINVAL);
        }
        ent[i].pid = p->base[ent[i].cls] + cnt[ent[i].cls]++;
    }
    if ((ret = pid_plan_commit(ent, n, rung, n_rung)) < 0) return ret;
    av_log(NULL, AV_LOG_INFO,
           "[PTV-PID] deterministic PID plan v1 (%s): video %d, audio %d+, subtitle %d+, data "
           "%d+ — identical on all %d output(s), PMT ES loop in this order, PCR on the video "
           "PID\n", p->src, p->base[0], p->base[1], p->base[2], p->base[3], n_rung);
    for (i = 0; i < n; i++) {
        char lang[48];
        pid_lang_col(&ent[i], lang, sizeof lang);
        av_log(NULL, AV_LOG_INFO, "[PTV-PID] pid=%d %s/%s/%s <- %s\n",
               ent[i].pid, pid_cls_name[ent[i].cls], ent[i].codec, lang, ent[i].srcs);
    }
    return 0;
}

/* v2: PID = block(class, variant) + identity offset; duplicates and malformed tags overflow. */
static int pid_plan_apply_v2(const PidPlan *p, PidEnt *ent, int n, Rung *rung, int n_rung,
                             int multiview)
{
    uint8_t used[8192 / 8] = {0};
    int over[8] = {0};                /* overflow fill per 1000-block (index = block/1000) */
    int i, ret;

    /* comparator order decides who wins a same-identity duplicate and how overflow packs */
    qsort(ent, n, sizeof *ent, pid_ent_cmp);
    for (i = 0; i < n; i++) {
        PidEnt *e = &ent[i];
        int block, off = -1, pid, over_off = PTV_V2_OVER, over_n = PTV_V2_OVER_N;

        e->why[0] = 0;
        switch (e->cls) {
        case 0:
            block = PTV_V2_VIDEO; off = 0;
            snprintf(e->why, sizeof e->why, "video, PCR");
            break;
        case 3:
            block = PTV_V2_DATA; over_off = PTV_V2_DATA_OVER; over_n = PTV_V2_DATA_OVER_N;
            switch (e->cid) {
            case AV_CODEC_ID_SCTE_35:    off = 0; snprintf(e->why, sizeof e->why, "(0x86 CUEI)"); break;
            case AV_CODEC_ID_TIMED_ID3:  off = 1; snprintf(e->why, sizeof e->why, "(0x15 ID3)");  break;
            case AV_CODEC_ID_SMPTE_2038: off = 2; snprintf(e->why, sizeof e->why, "(0x06 VANC)"); break;
            case AV_CODEC_ID_SMPTE_KLV:  off = 3; snprintf(e->why, sizeof e->why, "(KLVA)");      break;
            default:
                snprintf(e->why, sizeof e->why, "OVERFLOW: data codec %s has no fixed PID", e->codec);
            }
            break;
        case 1:
            block = e->ad && !multiview ? PTV_V2_AUDIO_AD :
                    e->ch > 2           ? PTV_V2_AUDIO_MC : PTV_V2_AUDIO;
            break;
        default:
            block = e->mapped                        ? PTV_V2_CCTTX :
                    e->cid == AV_CODEC_ID_DVB_TELETEXT ? PTV_V2_TTX :
                    e->ckey                          ? PTV_V2_SUB_HI : PTV_V2_SUB;
        }
        if (e->cls == 1 || e->cls == 2) {
            if (multiview) {
                off = e->in_idx;
                snprintf(e->why, sizeof e->why, "slot %d", off);
            } else if (e->rank >= 0) {
                off = e->rank;
                snprintf(e->why, sizeof e->why, "rank %d (%s)%s", off, e->norm,
                         e->cls != 1 ? "" : e->ad && !multiview ? ", audio description" :
                         e->ch > 2 ? ", multichannel" : "");
            } else
                snprintf(e->why, sizeof e->why, "OVERFLOW: language \"%s\" is not ISO 639-2",
                         e->lang ? e->lang : "");
        }
        pid = block + off;
        if (off >= 0 && (used[pid >> 3] & (1 << (pid & 7)))) {
            snprintf(e->why, sizeof e->why, "OVERFLOW: same identity as pid=%d", pid);
            off = -1;
        }
        if (off < 0) {
            int k = over[block / 1000]++;
            if (k >= over_n) {
                av_log(NULL, AV_LOG_ERROR,
                       "[PTV-PID] more than %d overflow streams in the %d block — a source "
                       "with that many unidentifiable or duplicate tracks is not a channel we "
                       "can lay out; drop streams with -map\n", over_n, block);
                return AVERROR(EINVAL);
            }
            pid = block + over_off + k;
        }
        used[pid >> 3] |= 1 << (pid & 7);
        e->pid = pid;
    }
    qsort(ent, n, sizeof *ent, pid_ent_cmp_pid);      /* PMT ES loop in ascending PID order */
    if ((ret = pid_plan_commit(ent, n, rung, n_rung)) < 0) return ret;
    av_log(NULL, AV_LOG_INFO,
           "[PTV-PID] deterministic PID plan v2 (%s, content-keyed): PMT %s, video %d, data %d+, "
           "audio %d+ (>2ch %d+, AD %d+), subtitle DVB %d+ / HI %d+ / teletext %d+ / CC %d+ — PID = block + "
           "%s; identical on all %d output(s), PMT ES loop in PID order, PCR on the video PID\n",
           p->src, PTV_V2_PMT, PTV_V2_VIDEO, PTV_V2_DATA, PTV_V2_AUDIO, PTV_V2_AUDIO_MC,
           PTV_V2_AUDIO_AD, PTV_V2_SUB,
           PTV_V2_SUB_HI, PTV_V2_TTX, PTV_V2_CCTTX,
           multiview ? "slot (mosaic)" : "ISO 639-2 rank", n_rung);
    for (i = 0; i < n; i++) {
        char lang[48];
        pid_lang_col(&ent[i], lang, sizeof lang);
        av_log(NULL, AV_LOG_INFO, "[PTV-PID] pid=%d %s/%s/%s <- %s  %s\n",
               ent[i].pid, pid_cls_name[ent[i].cls], ent[i].codec, lang, ent[i].srcs, ent[i].why);
    }
    return 0;
}

static int pid_plan_apply(const PidPlan *p, PidEnt *ent, int n, Rung *rung, int n_rung, int multiview)
{
    return p->ver == 2 ? pid_plan_apply_v2(p, ent, n, rung, n_rung, multiview)
                       : pid_plan_apply_v1(p, ent, n, rung, n_rung);
}

/* 2.1 T-418: the output (house) rate from -r. src = the source's FRAME rate (an interlaced source: its frame rate, 25 for
 * 1080i25), interlaced = the source codes fields.
 *   (unset) / source  the source rate (2.0 behaviour)
 *   auto              the source rate snapped to the nearest standard rate within 2 % (a 25.02 stream -> 25); else the source
 *   <rate>            exact (the frame synchronizer converts)
 *   max:<rate>        the source rate divided by the smallest integer that brings it to <rate> or below (0.2 % slack:
 *                     max:29.97 keeps a 30 source): max:30 = 59.94 -> 29.97, 60 -> 30, 50 -> 25, 25 / 29.97 untouched
 *   field             with a field-rate deinterlacer in the video chain (field_deint: bwdif mode=send_field), twice the
 *                     frame rate (25i -> 50, 29.97i -> 59.94) unless the source is known progressive — an UNKNOWN field
 *                     order counts as interlaced: a probe that joins mid-GOP decodes no picture and leaves it unknown
 *                     (Cinestar 1080i25: 50 deinterlaced pictures a second into a 25 house, every second one dropped,
 *                     lip sync -44 ms). Without one, the source rate (doubling it would only show each picture twice)
 * The rate is chosen once at start; a source that changes its rate mid-run is converted to it. */
static const AVRational std_rates[] = { { 24000, 1001 }, { 24, 1 }, { 25, 1 }, { 30000, 1001 }, { 30, 1 },
                                        { 50, 1 }, { 60000, 1001 }, { 60, 1 } };

/* T-624: 1 when r is within tol (relative) of a standard broadcast rate; the warning also knows the other real rates
 * (Fable candidate review L6: 12.5 / 15 / 48 / 100 / 120 fps sources are no reason to warn; not snapped to) */
static const AVRational warn_ok_rates[] = { { 25, 2 }, { 15, 1 }, { 48, 1 }, { 100, 1 }, { 120000, 1001 }, { 120, 1 } };
static int is_std_rate(AVRational r, double tol)
{
    for (int i = 0; i < FF_ARRAY_ELEMS(std_rates); i++)
        if (fabs(av_q2d(r) / av_q2d(std_rates[i]) - 1.0) <= tol + 1e-9)   /* within: inclusive (Codex L2) */
            return 1;
    for (int i = 0; i < FF_ARRAY_ELEMS(warn_ok_rates); i++)
        if (fabs(av_q2d(r) / av_q2d(warn_ok_rates[i]) - 1.0) <= tol + 1e-9)
            return 1;
    return 0;
}

static AVRational slot_rate(const AVStream *st)
{
    return st->avg_frame_rate.num ? st->avg_frame_rate : st->r_frame_rate;
}

/* its field order: the first live slot's, with none live the first saved layout's */
static enum AVFieldOrder mosaic_fo(const Input *in, int n)
{
    int k;
    for (k = 0; k < n; k++)
        if (in[k].vist || g_plan_live[k].set == 1)
            return in[k].vist ? in[k].vist->codecpar->field_order : g_plan_live[k].fo;
    for (k = 0; k < n; k++)
        if (in[k].plan)
            return g_plan_live[k].set ? g_plan_live[k].fo : in[k].plan->streams[in[k].plan_v]->codecpar->field_order;
    return AV_FIELD_PROGRESSIVE;
}

/* T-554: a mosaic's own rate — every tile shares one clock, so it runs at the family most live slots belong to (25 / 50 ->
 * 25, 29.97 / 59.94 / 30 / 60 -> 29.97; a tie = 29.97; no slot of either = 25; an absent slot by its saved layout), as the launcher chose it from its probe */
static AVRational mosaic_rate(const Input *in, int n)
{
    int k, i, pal = 0, ntsc = 0, any = 0;
    for (k = 0; k < n; k++) {
        const AVStream *st = in[k].vist ? in[k].vist : in[k].plan ? in[k].plan->streams[in[k].plan_v] : NULL;
        AVRational r;
        double v;
        if (!st && !g_plan_live[k].set) continue;
        any++;
        r = g_plan_live[k].set ? g_plan_live[k].r : slot_rate(st);
        v = r.num > 0 && r.den > 0 ? av_q2d(r) : 0;
        for (i = 1; i <= 2; i++) {
            pal  += fabs(v - i * 25) <= 0.6;
            ntsc += fabs(v - i * 29.97) <= 0.6;
        }
    }
    if (pal && ntsc)
        av_log(NULL, AV_LOG_WARNING, "[PTV-RATE] mosaic of %d slot(s) at 25 / 50 and %d at 29.97 / 59.94: no rate is smooth "
               "for both\n", pal, ntsc);
    if (!any && g_sb_w)                              /* nothing known yet: -standby's */
        return g_sb_fps;
    return ntsc && ntsc >= pal ? (AVRational){ 30000, 1001 } : (AVRational){ 25, 1 };
}

static int resolve_out_rate(const char *opt, AVRational src, enum AVFieldOrder fo, int field_deint, AVRational *out)
{
    double s = av_q2d(src);
    if (!opt || !strcmp(opt, "source")) {
        *out = src;
    } else if (!strcmp(opt, "auto")) {
        double best = 0.02;
        *out = src;
        for (int i = 0; i < FF_ARRAY_ELEMS(std_rates); i++) {
            double d = fabs(s / av_q2d(std_rates[i]) - 1.0);
            if (d < best) { best = d; *out = std_rates[i]; }
        }
    } else if (!strncmp(opt, "max:", 4)) {
        AVRational cap;
        int n = 1;
        if (av_parse_video_rate(&cap, opt + 4) < 0 || cap.num <= 0)
            return AVERROR(EINVAL);
        while (s / n > av_q2d(cap) * 1.002)
            n++;
        *out = av_div_q(src, (AVRational){ n, 1 });
    } else if (!strcmp(opt, "field")) {
        *out = field_deint && fo != AV_FIELD_PROGRESSIVE ? av_mul_q(src, (AVRational){ 2, 1 }) : src;
    } else if (av_parse_video_rate(out, opt) < 0 || out->num <= 0) {
        return AVERROR(EINVAL);
    }
    return 0;
}

/* T-554: does another track come from the same -map of the same input? */
static int plan_sibling(int k, int n, const int *in, const int *map)
{
    int i;
    for (i = 0; i < n; i++)
        if (i != k && in[i] == in[k] && map[i] == map[k])
            return 1;
    return 0;
}

/* transcode: ins = parsed input group list (1/2/4 inputs; >1 = multiview);
 * outs = the list of output groups (one per ABR rung); fcomplex = the shared
 * -filter_complex. The ffmpeg model — decode each input once, one filter graph
 * (single-input split, or N-input mosaic+split) feeds each rung's independent
 * muxer/encoder; audio + subs/data decoded/copied once and fanned out.
 * Selection (transcode vs copy) per group comes from its -map/-c. */
static int transcode(OptionGroupList *ins, OptionGroupList *outs, const char *fcomplex,
                     const char *hwdev, int mode)
{
    int n_input = ins->nb_groups;
    int n_rung = outs->nb_groups;
    int multiview;
    {   /* pre20 fix round (F5): -t placed BEFORE -i lands in the INPUT group and is not
         * consumed (ptvencoder's -t is an OUTPUT option) — was a truly silent ignore, and
         * ffmpeg users expect input-side -t to work. One loud line per offending input. */
        int gi5;
        for (gi5 = 0; gi5 < ins->nb_groups; gi5++)
            if (og_get(&ins->groups[gi5], "t"))
                av_log(NULL, AV_LOG_WARNING,
                       "ptvencoder: -t before -i is ignored (-t is an OUTPUT option — place it "
                       "after -i with the output options)\n");
    }
    int delivery_on = 0;                          /* §7.5a delivery gate active for this run */
    Input            inputs[PTV_MAX_INPUT];
    AVCodecContext  *vdecs[PTV_MAX_INPUT];
    AVFilterContext *fsrc[PTV_MAX_INPUT] = {0};
    AVThreadMessageQueue *audio_q[PTV_MAX_AUDIO] = {0};
    AVFilterGraph   *fg = NULL;                 /* the shared graph (single or multiview) */
    AVFilterContext **vsink = NULL;            /* per-rung buffersinks (single dc / multi comp) */
    int              filtering = 0;
    AVBufferRef     *hw_device = NULL;
    AudioState       as[PTV_MAX_AUDIO];        /* one per transcoded audio track */
    int              asrc[PTV_MAX_AUDIO];      /* input-local stream feeding each as[] */
    int              aplan[PTV_MAX_AUDIO], aplan_map[PTV_MAX_AUDIO], pass_plan[PTV_MAX_PASS];   /* 2.4.1 T-554: ... in the saved layout (-1 = none) */
    int              asrc_in[PTV_MAX_AUDIO];   /* source input index feeding each as[] */
    const char      *alang[PTV_MAX_AUDIO];     /* 2.2: a rule's relabelled language (PID placement); NULL = the source's */
    char             pass_olang[PTV_MAX_PASS][8], pass_klang[PTV_MAX_PASS][8];   /* 2.2: the same for a rule's copy */
    int              n_audio = 0;
    Rung             rung[PTV_MAX_RUNG];
    Sel              sel[PTV_MAX_RUNG];
    CompositorCtx    comp;
    HouseRateState   house_rate;               /* 0.9.18 R4: one per house clock, shared by the rung set (via VideoCtx.hr) */
    pthread_t        th_compositor, th_audio[PTV_MAX_AUDIO], th_afs[PTV_MAX_AUDIO];
    int              started_compositor = 0;
    int              started_audio[PTV_MAX_AUDIO] = {0};
    int              started_afs[PTV_MAX_AUDIO] = {0};   /* 2.4 T-643: the audio frame sync readers */
    int eowner[PTV_MAX_RUNG];                  /* audio encoder sharing: owning rung per rung */
    int ret = 0, live, net_input, have_audio = 0, hw_cuda = 0;
    int aborted = 0, r, si, k, kk, n_copy_inputs = 0;
    AVRational out_fps;
    PassStream pass[PTV_MAX_PASS]; int n_pass = 0;
    PidPlan          pidp;                        /* deterministic output PID plan (-pid_plan) */
    /* -cc_extract: EIA-608 -> DVB-teletext (all inert unless the option is given). One
     * INDEPENDENT extraction per participating input — single-input is simply n_cc == 1. */
    CcCtx            cc[PTV_MAX_INPUT];
    AVThreadMessageQueue *cc_q[PTV_MAX_INPUT] = {0};
    const AVCodec   *cc_dec_codec = NULL, *cc_enc_codec = NULL;
    pthread_t        th_cc[PTV_MAX_INPUT];
    int              cc_slot[PTV_MAX_INPUT];      /* input index of each extraction */
    int              started_cc[PTV_MAX_INPUT] = {0};
    int              cc_want[PTV_MAX_INPUT] = {0};/* per-input: extract from this slot? */
    int              cc_sidx[PTV_MAX_INPUT];      /* its -metadata:s:s:N index, fixed before late slots drop out */
    int              cc_on = 0, n_cc = 0, n_cc_req = 0;
    /* aliases to input 0 (the shared single-input setup code works on it) */
    AVCodecContext *vdec; AVStream *vist; int vstream; const AVCodec *vdecoder;

    if (n_input < 1) { av_log(NULL, AV_LOG_ERROR, "no input\n"); return AVERROR(EINVAL); }
    if (n_input > PTV_MAX_INPUT || n_input == 3) {
        av_log(NULL, AV_LOG_ERROR, "multiview supports 1, 2 or 4 inputs (got %d)\n", n_input);
        return AVERROR(EINVAL);
    }
    multiview = n_input > 1;
    if (multiview && !fcomplex && !ptv_ladder_on()) {   /* -ladder builds the mosaic graph after the inputs open */
        av_log(NULL, AV_LOG_ERROR, "multiview (%d inputs) requires -filter_complex (mosaic graph)\n", n_input);
        return AVERROR(EINVAL);
    }
    /* -cc_extract resolution, up front: it can REFUSE the whole run (multiview), and nothing
     * is allocated yet. Codec availability is settled here too so that the copy fan below
     * can seed its subtitle index knowing whether a CC stream will exist. */
    {
        const char *ccv = og_get(&outs->groups[0], "cc_extract");
        int gi;
        cc_on = g_cc && ccv && atoi(ccv);
        /* The whole ladder shares ONE extraction (one cc_dec, one encoder, fanned out to
         * every rung), so the cc_* options are read from output group 0 only. Say so when a
         * later output asks for something else; the same values (what the launcher and
         * -ladder give every rung) are harmless, so say nothing for those (T-720). */
        for (gi = 1; gi < outs->nb_groups; gi++) {
            static const char *const o[] = { "cc_extract", "nocc_extract", "cc_auto", "nocc_auto", "cc_slots", "cc_lang", "cc_page", "cc_style", "cc_magazine" };
            for (int k = 0; k < FF_ARRAY_ELEMS(o); k++) {
                const char *vn = og_get(&outs->groups[gi], o[k]), *v0 = og_get(&outs->groups[0], o[k]);
                if (!vn || (v0 && !strcmp(vn, v0)) ||
                    (!v0 && !strncmp(o[k], "no", 2) && !og_get(&outs->groups[0], o[k] + 2)))   /* -nocc_* = the default */
                    continue;
                av_log(NULL, AV_LOG_WARNING,
                       "[PTV-CC] -%s on output %d differs from the first output and is "
                       "IGNORED — the extraction is shared by the whole ladder and is "
                       "configured on the first output only%s\n", o[k], gi,
                       cc_on ? "" : " (and the first output does not enable it, so no CC "
                                    "stream will exist at all)");
            }
        }
        /* WHICH inputs to extract from. Single-input: the one input. Multiview: every slot
         * by default, or the explicit list in -cc_slots. The list exists because the caller
         * usually knows more than we can: a slot that carries real DVB subtitles wants those
         * copied, not a second, redundant caption track synthesised beside them (that is
         * exactly the per-slot dvb/cc/none choice the production wrapper already makes).
         * There is no guessing left — a slot is either named or it is not extracted. */
        if (!cc_on && og_get(&outs->groups[0], "cc_slots"))
            av_log(NULL, AV_LOG_WARNING,
                   "[PTV-CC] -cc_slots is ignored without -cc_extract\n");
    {   /* -af / -filter:a are resolved PER AUDIO TRACK from output group 0 only (one filter
         * graph per AudioState — see the af lookup at the audio setup), so a DIFFERENT chain
         * on a later output is silently ignored: that rung gets group 0's audio. Identical
         * copies are what the production wrapper emits and are harmless, so say nothing for
         * those; warn only on a real divergence, which is otherwise invisible in the output. */
        const char *af0 = og_get(&outs->groups[0], "af");
        int gi;
        if (!af0) af0 = og_get(&outs->groups[0], "filter:a");
        for (gi = 1; gi < outs->nb_groups; gi++) {
            const char *afn = og_get(&outs->groups[gi], "af");
            if (!afn) afn = og_get(&outs->groups[gi], "filter:a");
            if (afn && (!af0 || strcmp(afn, af0)))
                av_log(NULL, AV_LOG_WARNING,
                       "[PTV-AF] -af/-filter:a on output %d DIFFERS from output 0 and is IGNORED "
                       "— the audio filter graph is built once per TRACK from output 0, so this "
                       "output receives output 0's audio. Use -filter:a:N for a per-track chain; "
                       "per-RUNG audio filtering is not supported.\n", gi);
        }
    }
        if (cc_on) {
            const char *ccsl = og_get(&outs->groups[0], "cc_slots");
            if (ccsl && ccsl[0]) {
                const char *s = ccsl;
                while (*s) {
                    char *end;
                    long v = strtol(s, &end, 10);
                    if (end == s) {
                        av_log(NULL, AV_LOG_ERROR,
                               "[PTV-CC] -cc_slots '%s': expected a comma-separated list of "
                               "input indices (e.g. 0,2)\n", ccsl);
                        return AVERROR(EINVAL);
                    }
                    if (v < 0 || v >= n_input) {
                        av_log(NULL, AV_LOG_ERROR,
                               "[PTV-CC] -cc_slots names input %ld but this run has %d input(s)\n",
                               v, n_input);
                        return AVERROR(EINVAL);
                    }
                    cc_want[v] = 1;
                    s = end;
                    while (*s == ',' || *s == ' ') s++;
                }
            } else
                for (k = 0; k < n_input; k++) cc_want[k] = 1;
            for (k = 0; k < n_input; k++) if (cc_want[k]) cc_sidx[k] = n_cc++;
            n_cc_req = n_cc;
            if (!n_cc) {
                av_log(NULL, AV_LOG_ERROR, "[PTV-CC] -cc_slots selected no input\n");
                return AVERROR(EINVAL);
            }
        }
        if (cc_on) {
            cc_dec_codec = avcodec_find_decoder(AV_CODEC_ID_EIA_608);
            cc_enc_codec = avcodec_find_encoder(AV_CODEC_ID_DVB_TELETEXT);
            if (!cc_dec_codec || !cc_enc_codec) {
                av_log(NULL, AV_LOG_ERROR,
                       "[PTV-CC] -cc_extract requested but %s is missing from this build\n",
                       !cc_dec_codec ? "the EIA-608 decoder (cc_dec)"
                                     : "the dvb_teletext encoder");
                return AVERROR_ENCODER_NOT_FOUND;
            }
        }
    }
    /* the PID plan is resolved up front too: an invalid one must fail before anything is
     * opened, and it can only be applied once every output stream exists (below). */
    if ((ret = pid_plan_parse(outs, &pidp)) < 0) return ret;
    if (g_degraded && multiview) {
        /* rr10 review fix (D2): PTV_DEGRADED is SINGLE-INPUT ONLY. On multiview the entry's
         * backlog flush (g_selfheal_req) has NO consumer — mv slot decode threads run with
         * d->hold and never service the re-prime (decode_thread guards it with !d->hold), so
         * the flag would sit armed forever and degraded admission would ride the stale
         * backlog it was designed to shed. And the release headroom reads g_frameq_depth =
         * the COMPOSITE frame_q, which the compositor keeps fed from held frames regardless
         * of this slot's decode health — the wrong signal for slot decode headroom. Hard
         * disable with a loud log; making mv-degraded work is a separate feature. */
        g_degraded = 0;
        av_log(NULL, AV_LOG_WARNING,
               "[PTV-DEGRADED] PTV_DEGRADED is single-input only — disabled on multiview "
               "(%d inputs): the entry flush has no decode-side consumer on mv slots and the "
               "release signal is the composite frame_q\n", n_input);
    }
    if (n_rung > PTV_MAX_RUNG) {
        av_log(NULL, AV_LOG_WARNING, "%d outputs > max %d; using the first %d\n", n_rung, PTV_MAX_RUNG, PTV_MAX_RUNG);
        n_rung = PTV_MAX_RUNG;
    }
    memset(inputs, 0, sizeof inputs); memset(as, 0, sizeof as); memset(rung, 0, sizeof rung);
    memset(&comp, 0, sizeof comp); memset(&house_rate, 0, sizeof house_rate);
    memset(cc, 0, sizeof cc);
    for (k = 0; k < PTV_MAX_INPUT; k++) {
        cc[k].last_dts     = AV_NOPTS_VALUE;
        cc[k].last_cap_dts = AV_NOPTS_VALUE;
        cc[k].rebase_hw    = AV_NOPTS_VALUE;
        cc_slot[k] = 0;
    }
    for (k = 0; k < n_input; k++) {
        inputs[k].url = ins->groups[k].arg;
        inputs[k].h0  = AV_NOPTS_VALUE;
        atomic_init(&inputs[k].cc_g0_join, -1);
        /* rate estimator: the former singleton's initializers, verbatim (rest is zero) */
        inputs[k].est.c0 = AV_NOPTS_VALUE;
        inputs[k].est.ema_q20 = 1 << 20;
        inputs[k].est.ep_prev = -1;
        inputs[k].est.cf_ema_q20 = 1 << 20;
        inputs[k].est.src_rate_q20 = 1 << 20;
        inputs[k].est.cf_rate_q20 = 1 << 20;
        inputs[k].est.reg_k = multiview ? -1 : k;   /* 2.2.1 T-471: single input follows its regulator's PCR measure */
        pthread_mutex_init(&inputs[k].h0_lock, NULL);
        pthread_mutex_init(&inputs[k].da.pass_lock, NULL);   /* 2.0.0-pre6 */
        pthread_mutex_init(&inputs[k].hold.lock, NULL);
        pthread_mutex_init(&inputs[k].vring.lock, NULL);
        if (multiview) {                         /* per-input jitter buffer for the compositor */
            if ((ret = av_thread_message_queue_alloc(&inputs[k].hold.q, g_frameq_cap, sizeof(AVFrame *))) < 0) goto end;
            av_thread_message_queue_set_free_func(inputs[k].hold.q, free_frame_msg);
            atomic_store(&inputs[k].hold.newest_pts, AV_NOPTS_VALUE);
            atomic_store(&inputs[k].hold.depth_cap, 64);   /* T-414: capped from go-live until the compose sets its own */
            atomic_store(&inputs[k].tl_alim_us, INT64_MAX);
            atomic_store(&inputs[k].tl_skip_us, INT64_MAX);
        }
        /* Take raw 33-bit timestamps; demux_unwrap extends them (libav's
         * correct_ts_overflow extends inconsistently across the B-frame reorder). */
        av_dict_set(&ins->groups[k].format_opts, "correct_ts_overflow", "0", AV_DICT_DONT_OVERWRITE);
        /* 2.0.1 T-358: keep the subtitles' own PES timestamps. lavf's fix_teletext_pts (default on) re-stamps a DVB
         * subtitle more than 10 s ahead of the last PCR to that PCR + 0.14 s — and the PCR rides the video PID: while
         * only the video is gone it stays at the last one, so every subtitle 10 s into a video-only outage read the
         * frozen PCR (rich sync_vnull_20: 30.841 s for content 41.5-51.5 s), and the one on the first picture back
         * (marker 50, read just before the first PCR after the outage) was dropped as long past its moment. The copies
         * are stamped through the video's record by their content time (T-100); a corrupt far-off PTS is dropped
         * there (T-378) */
        av_dict_set(&ins->groups[k].format_opts, "fix_teletext_pts", "0", AV_DICT_DONT_OVERWRITE);
    }

    if (hwdev && strstr(hwdev, "cuda") && !g_plan_only) {             /* 2.2 T-435: the device is created while the inputs open */
        cuda_ordinal(hwdev, g_cudadev.ord, sizeof g_cudadev.ord);
        g_cudadev.started = !pthread_create(&g_cudadev.th, NULL, cuda_dev_thread, &g_cudadev);
    }
    /* 2.0.0-pre2: a single live input waits for its source (input_acquire) */
    if (!multiview && strcmp(g_start_on, "video")) {                 /* 2.0.2 T-386: any / all are mosaic rules */
        av_log(NULL, AV_LOG_ERROR, "-start_on %s: a mosaic rule; a single input starts on video\n", g_start_on);
        ret = AVERROR(EINVAL); goto end;
    }
    if (n_input == 1 && !multiview && is_net_url(inputs[0].url) && !getenv("PTV_NO_WAIT_START")) {
        av_dict_copy(&inputs[0].da.reopen_opts, ins->groups[0].format_opts, 0);
        int lbest = -1, restart = 0;
        const char *no;
        g_plan_fmt = ptv_layout_load(0, &lbest, &restart);         /* 2.4.1 T-554: over the -standby format, where there is one */
        no = g_sb_w || g_plan_fmt ? standby_plan_no(outs, fcomplex, fcomplex || ptv_ladder_on(), !!g_plan_fmt, inputs[0].vspec,
                                                    sizeof inputs[0].vspec) : NULL;   /* 2.4.1 T-506 */
        if (no)
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 %s not used (%s): the outputs start when the source is there\n",
                   g_plan_fmt ? "the saved source layout" : "-standby", no);
        if (no)
            ptv_layout_unused(0);
        if (g_plan_fmt && !no && inputs[0].vspec[0])
            lbest = plan_video(g_plan_fmt, inputs[0].vspec);
        if (g_plan_fmt && !no && (lbest < 0 || !plan_video_ok(g_plan_fmt->streams[lbest]))) {
            av_log(NULL, AV_LOG_WARNING, "[PTV-LAYOUT] in0 the saved source layout is not used (no usable video %s)\n", inputs[0].vspec);
            avformat_free_context(g_plan_fmt);
            g_plan_fmt = NULL;
            ptv_layout_unused(0);
            inputs[0].vspec[0] = 0;
            no = g_sb_w ? standby_plan_no(outs, fcomplex, fcomplex || ptv_ladder_on(), 0, inputs[0].vspec,
                                          sizeof inputs[0].vspec) : NULL;
        }
        if ((g_sb_w || g_plan_fmt) && !no) {
            inputs[0].idx      = 0;
            inputs[0].acq_mode = PTV_ACQ_FIRST;
            inputs[0].acq_t0   = av_gettime_relative();
            if (g_plan_only || (restart && g_plan_fmt))  /* the corrective restart: the outputs come from the file just saved */
                ret = AVERROR(EAGAIN);
            else
                ret = input_acquire_loop(&inputs[0], 0, ins->groups[0].format_opts, PTV_ACQ_FIRST);
            if (ret == AVERROR(EAGAIN)) {
                g_standby_start     = 1;
                inputs[0].deferred  = 1;
                inputs[0].plan = g_plan_fmt;
                if (g_plan_fmt) {
                    const AVRational a = (g_plan_vst = g_plan_fmt->streams[lbest])->avg_frame_rate, b = g_plan_vst->r_frame_rate;
                    g_sb_w   = g_plan_vst->codecpar->width;
                    g_sb_h   = g_plan_vst->codecpar->height;
                    g_sb_fps = a.num ? a : b.num ? b : g_sb_fps.num ? g_sb_fps : (AVRational){ 25, 1 };
                    if (g_plan_vst->sample_aspect_ratio.num > 0)
                        g_sb_sar = g_plan_vst->sample_aspect_ratio;
                }
                inputs[0].geom_w    = g_sb_w; inputs[0].geom_h = g_sb_h;
                inputs[0].geom_fmt  = AV_PIX_FMT_YUV420P;
                inputs[0].geom_sar  = g_sb_sar;
                inputs[0].vstream   = -1;
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 STANDBY: the outputs start now with bars and silence at "
                       "%dx%d %.3f fps (%s); the source joins when it arrives\n", g_sb_w, g_sb_h, av_q2d(g_sb_fps),
                       g_plan_fmt ? "its saved layout" : "-standby");
            } else if (ret < 0)
                goto end;
        } else if (g_plan_only) {
            ret = AVERROR(EINVAL); goto end;
        } else if ((ret = input_acquire(&inputs[0], 0, ins->groups[0].format_opts)) < 0) goto end;
        if (inputs[0].ifmt && g_plan_fmt) {              /* the source is there: it says what it carries */
            avformat_free_context(g_plan_fmt);
            g_plan_fmt = NULL;
        }
        if (inputs[0].ifmt)
            av_dump_format(inputs[0].ifmt, 0, inputs[0].url, 0);
    } else if (multiview && !getenv("PTV_NO_SLOT_WAIT")) {
        /* 2.0.2 T-386 (spec §4 -start_on any / -slot_wait, E13): each slot acquires on its own; the mosaic starts when
         * every slot is live or -slot_wait expired with at least one live. Measured before (2.0.1-pre1, 2x2, slot 2's
         * source 60 s late): the whole mosaic had no output for 61.5 s; with slot 2 dead, none at all (the joined
         * parallel open blocked until the 30-min rw_timeout). PTV_NO_SLOT_WAIT=1 = the joined parallel open. */
        int live, first = -1;
        unsigned skip = 0;
        if (!g_start_on_set || !strcmp(g_start_on, "video"))
            g_start_on = "any";
        for (k = 0; k < n_input; k++)
            av_dict_copy(&inputs[k].da.reopen_opts, ins->groups[k].format_opts, 0);
        /* 2.4.1 T-554: what the slots carried last; a slot whose layout was saved for this very start is built from it */
        for (k = 0; k < n_input; k++) {
            int restart = 0;
            inputs[k].plan = ptv_layout_load(k, &inputs[k].plan_v, &restart);
            if (inputs[k].plan && !plan_video_ok(inputs[k].plan->streams[inputs[k].plan_v])) {
                avformat_free_context(inputs[k].plan);
                inputs[k].plan = NULL;
                ptv_layout_unused(k);
            }
            if (inputs[k].plan && first < 0)
                first = k;
            if (g_plan_only || (inputs[k].plan && restart))
                skip |= 1U << k;
        }
        live = g_plan_only ? 0 : mosaic_acquire(inputs, n_input, skip, first >= 0 || g_sb_w);
        for (k = 0; k < n_input; k++)
            if (inputs[k].ifmt && inputs[k].plan) {      /* it is there: it says what it carries */
                avformat_free_context(inputs[k].plan);
                inputs[k].plan = NULL;
            }
        {
            const char *su = getenv("PTV_TEST_MV_SETUP_S");   /* TEST-ONLY (T-435): the output setup takes N s after the
                                                              * start while nobody reads the slots (cor-3 mass restart:
                                                              * CUDA + encoders ~9 s, the UDP fifos overran) */
            if (su && atoi(su) > 0)
                av_usleep(atoi(su) * 1000000U);
        }
        if (!live && first < 0 && !g_sb_w) {
            av_log(NULL, AV_LOG_ERROR, "[PTV-OUT] no slot live\n");
            ret = AVERROR(ETIMEDOUT); goto end;
        }
        {   /* a slot not live at the start is deferred: its cell takes its saved layout's geometry, else the first live
             * slot's, else another slot's saved one, else -standby's */
            const AVCodecParameters *gp = NULL;
            AVCodecParameters sbp = { .width = g_sb_w, .height = g_sb_h, .format = AV_PIX_FMT_YUV420P };
            AVRational gsar = { 0, 1 };
            for (k = 0; k < n_input && !gp; k++)
                if (inputs[k].ifmt) {
                    int vs = av_find_best_stream(inputs[k].ifmt, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
                    if (vs >= 0) { gp = inputs[k].ifmt->streams[vs]->codecpar; gsar = gp->sample_aspect_ratio; }
                }
            for (k = 0; k < n_input && !gp; k++)
                if (inputs[k].plan) { gp = inputs[k].plan->streams[inputs[k].plan_v]->codecpar; gsar = gp->sample_aspect_ratio; }
            if (!gp) { gp = &sbp; gsar = g_sb_sar; }
            for (k = 0; k < n_input; k++) {
                const AVCodecParameters *cp = inputs[k].plan ? inputs[k].plan->streams[inputs[k].plan_v]->codecpar : gp;
                if (inputs[k].ifmt) { av_dump_format(inputs[k].ifmt, k, inputs[k].url, 0); continue; }
                inputs[k].deferred = 1;
                inputs[k].geom_w = cp->width; inputs[k].geom_h = cp->height; inputs[k].geom_fmt = cp->format;
                inputs[k].geom_sar = inputs[k].plan ? cp->sample_aspect_ratio : gsar;
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d WAITING (slot %d): placeholder %dx%d cell, silent audio "
                       "track until its source arrives%s\n", k, k, cp->width, cp->height,
                       inputs[k].plan ? " (its saved layout)" : "");
                if (cc_want[k] && !inputs[k].plan && !og_get(&outs->groups[0], "cc_auto"))   /* 2.2 T-072 (D37): its CC track is declared now, empty until the slot joins */
                    av_log(NULL, AV_LOG_INFO, "[PTV-CC] slot %d not live at the start: its CC track is declared, "
                           "empty until the slot joins\n", k);
            }
        }
    } else if (g_plan_only) {
        ret = AVERROR(EINVAL); goto end;
    } else
    /* open ALL inputs in parallel: a dead/slow slot must not delay the others,
     * and a serial open would block on its (long, multiview) rw_timeout. */
    {
        OpenArg oa[PTV_MAX_INPUT];
        pthread_t th[PTV_MAX_INPUT];
        int started[PTV_MAX_INPUT] = {0};
        for (k = 0; k < n_input; k++) {
            oa[k].in = &inputs[k]; oa[k].opts = &ins->groups[k].format_opts;
            /* pre17 R1: keep a pristine copy of the open options — avformat_open_input
             * consumes recognized entries, and the mv demux reopen-retry must reopen with
             * the ORIGINAL set (rw_timeout, fifo, overrun_nonfatal, ...). */
            av_dict_copy(&inputs[k].da.reopen_opts, ins->groups[k].format_opts, 0);
            if (pthread_create(&th[k], NULL, open_input_thread, &oa[k]) == 0) started[k] = 1;
            else { inputs[k].open_ret = AVERROR(errno); }
        }
        for (k = 0; k < n_input; k++) if (started[k]) pthread_join(th[k], NULL);
        for (k = 0; k < n_input; k++) {
            if (inputs[k].open_ret < 0) {
                av_log(NULL, AV_LOG_ERROR, "cannot open input %d '%s': %s\n",
                       k, inputs[k].url, av_err2str(inputs[k].open_ret));
                ret = inputs[k].open_ret; goto end;
            }
            av_dump_format(inputs[k].ifmt, k, inputs[k].url, 0);
        }
    }

    if (ptv_ladder_on()) {   /* 2.2 (spec §16): -max_res trims the ladder at output start; ptvencoder builds the graph */
        /* 2.2.0-pre4: a mosaic takes -ladder too (Metropolitan's SV_LADDER); a single input's explicit WxH rungs are
         * fitted by the source's display aspect at the start (a later size change is scaled into the start size, T-406) */
        const int sbs = g_standby_start;             /* T-506: the standby's shape stands for the source's */
        const int vs  = !multiview && !sbs ? standby_video(&inputs[0]) : -1;   /* (inputs[].vstream is set below: the first
                                                      * stream stood here, a source whose video comes later was not trimmed) */
        const AVStream *vst = vs >= 0 ? inputs[0].ifmt->streams[vs] : NULL;
        if ((ret = ptv_ladder_finish(outs, multiview ? n_input : 1, sbs ? g_sb_w : vst ? vst->codecpar->width : 0,
                                     sbs ? g_sb_h : vst ? vst->codecpar->height : 0,
                                     sbs ? g_sb_sar : vst ? av_guess_sample_aspect_ratio(inputs[0].ifmt, (AVStream *)vst, NULL)
                                         : (AVRational){ 0, 1 },
                                     hwdev && strstr(hwdev, "cuda") != NULL, &fcomplex)) < 0)
            goto end;
        n_rung = FFMIN(outs->nb_groups, PTV_MAX_RUNG);
    }
    /* resolve each output group's -map/-c into its transcode/copy selection.
     * Every rung resolves the same input streams, so only the first one narrates. */
    for (r = 0; r < n_rung; r++)
        if ((ret = resolve_plan(inputs, n_input, &outs->groups[r], &sel[r], r == 0)) < 0) goto end;
    if (cc_on) {                             /* 2.4.1 T-554: the inputs whose captions become a track, now that they are known */
        const char *ca = og_get(&outs->groups[0], "cc_auto");
        n_cc = 0;
        for (k = 0; k < n_input; k++) {
            int sub = sel[0].sub_rule >> k & 1, i;
            if (!cc_want[k])
                continue;
            if (ca && atoi(ca)) {            /* where they were seen before, and no subtitle is there */
                const AVFormatContext *f = plan_fmt(&inputs[k]);
                for (i = 0; f && i < (int)f->nb_streams && !(sel[0].sub_main >> k & 1); i++)   /* (that rule has looked) */
                    sub |= f->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_SUBTITLE;
                sub |= !ptv_layout_captions(k);
                av_log(NULL, AV_LOG_INFO, "[PTV-CC] in%d -cc_auto: %s\n", k, !sub ? "captions seen before: a teletext track" :
                       ptv_layout_captions(k) ? "it has subtitles: none made from captions" : "no captions seen so far: no track");
            }
            cc_want[k] = !sub;
            if (cc_want[k])
                cc_sidx[k] = n_cc++;
        }
        n_cc_req = n_cc;
        cc_on = n_cc > 0;
    }
    if (g_standby_start && !fcomplex && n_rung == 1 && !sel[0].vf)
        sel[0].vf = "null";      /* T-506: the graph input is where a source of another size is fitted (T-406) */

    /* per-input video decoder. Ladder/mosaic rungs map filter labels [vN]; each
     * input's source video is the best video stream (single-input may also map an
     * input video directly via -map). */
    for (k = 0; k < n_input; k++) {
        int vs; const AVCodec *vd = NULL;
        if (inputs[k].deferred) {
            /* 2.0.2 T-386: a geometry-only (never opened) context: the cell's buffersrc and placeholder are built from
             * it; the decode thread replaces it when the slot binds (an unopened context refuses packets) */
            if (!(inputs[k].vdec = avcodec_alloc_context3(NULL))) { ret = AVERROR(ENOMEM); goto end; }
            inputs[k].vdec->codec_type = AVMEDIA_TYPE_VIDEO;
            inputs[k].vdec->width   = inputs[k].geom_w;  inputs[k].vdec->height = inputs[k].geom_h;
            inputs[k].vdec->pix_fmt = inputs[k].geom_fmt; inputs[k].vdec->sample_aspect_ratio = inputs[k].geom_sar;
            inputs[k].ist_tb = inputs[k].vdec->pkt_timebase = (AVRational){ 1, 90000 };   /* mpegts */
            inputs[k].vstream = -1;
            vdecs[k] = inputs[k].vdec;
            continue;
        }
        if (k == 0 && sel[0].vstream >= 0) { vs = sel[0].vstream; vd = sel[0].vdec; }
        else vs = av_find_best_stream(inputs[k].ifmt, AVMEDIA_TYPE_VIDEO, -1, -1, &vd, 0);
        if (vs < 0 || !vd) { av_log(NULL, AV_LOG_ERROR, "no video stream in input %d\n", k); ret = AVERROR(EINVAL); goto end; }
        inputs[k].vstream  = vs;
        inputs[k].vdecoder = vd;
        inputs[k].vist     = inputs[k].ifmt->streams[vs];
        inputs[k].ist_tb   = inputs[k].vist->time_base;
        inputs[k].vdec = avcodec_alloc_context3(vd);
        if (!inputs[k].vdec) { ret = AVERROR(ENOMEM); goto end; }
        avcodec_parameters_to_context(inputs[k].vdec, inputs[k].vist->codecpar);
        inputs[k].vdec->pkt_timebase = inputs[k].ist_tb;
        /* Decode threading is left to libavcodec, which resolves to ONE thread for our
         * streams (measured: "threads=1 type=none"). That is what we want on a box running
         * 40+ channels — each needs 1x realtime, not minimum latency — and it matches the
         * long-standing intent here, which was never actually enforced in code. The log below
         * makes it visible, so a libavcodec default change that starts spawning a pool per
         * channel cannot slip in unnoticed. */
        if ((ret = avcodec_open2(inputs[k].vdec, vd, NULL)) < 0) {
            av_log(NULL, AV_LOG_ERROR, "open video decoder (input %d): %s\n", k, av_err2str(ret)); goto end;
        }
        /* what libavcodec ACTUALLY resolved — auto-detect is invisible otherwise, and the
         * thread count per channel is the whole point of the knob */
        av_log(NULL, AV_LOG_INFO,
               "ptvencoder: input %d video decoder %s — threads=%d type=%s%s\n", k, vd->name,
               inputs[k].vdec->thread_count,
               inputs[k].vdec->active_thread_type & FF_THREAD_FRAME ? "frame" :
               inputs[k].vdec->active_thread_type & FF_THREAD_SLICE ? "slice" : "none", "");
        vdecs[k] = inputs[k].vdec;
        /* 2.2: room for a stream born later; 2.3 T-543 (review): a declared channel the whole 64-index selection window too
         * (its languages may move to new PIDs more often than 8 times — no T-484 take-over there); T-554: a mosaic cell too, its
         * copies are found again wherever they stand after an outage */
        const int ncap = g_decl_on || multiview ? FFMAX((int)inputs[k].ifmt->nb_streams + PTV_STREAM_SLACK_DECL, 64)
                                   : (int)inputs[k].ifmt->nb_streams + PTV_STREAM_SLACK;
        inputs[k].wrap_off  = av_calloc(ncap, sizeof(*inputs[k].wrap_off));
        inputs[k].wrap_last = av_malloc_array(ncap, sizeof(*inputs[k].wrap_last));
        inputs[k].wrap_wall_last = av_calloc(ncap, sizeof(*inputs[k].wrap_wall_last)); /* 0 = no prev packet yet */
        inputs[k].edit_us   = av_calloc(ncap, sizeof(*inputs[k].edit_us));   /* pre9 sensor label-edit ledger */
        inputs[k].ts_outl         = av_calloc(ncap, sizeof(*inputs[k].ts_outl));         /* 2.0.0-pre9.2 (T-080 B) */
        if (!inputs[k].wrap_off || !inputs[k].wrap_last || !inputs[k].wrap_wall_last || !inputs[k].edit_us ||
            !inputs[k].ts_outl) { ret = AVERROR(ENOMEM); goto end; }
        for (si = 0; si < ncap; si++) {
            inputs[k].wrap_last[si] = AV_NOPTS_VALUE;
            inputs[k].ts_outl[si].last2 = AV_NOPTS_VALUE;
        }
        inputs[k].da.nb_streams_open = inputs[k].ifmt->nb_streams;   /* 1.2.2 T-064: the streams at open */
        inputs[k].da.nb_streams_cap  = ncap;                         /* 2.2: the arrays' room (adoption) */
        inputs[k].da.late_stream_max = -1;
        inputs[k].da.cc_raw_dts = AV_NOPTS_VALUE;   /* 2.1 T-326 */
    }
    {   /* 2.0.2 T-386: the reference input = the first live slot (slot 0 may be waiting) */
        int ref = 0;
        while (ref < n_input - 1 && inputs[ref].deferred) ref++;
        vdec = inputs[ref].vdec; vist = inputs[ref].vist;
        vstream = inputs[ref].vstream; vdecoder = inputs[ref].vdecoder; (void)vstream;
    }

    /* house rate: -r on the first output, else preserve the source's actual FRAME
     * rate. Prefer avg_frame_rate over r_frame_rate: for an interlaced source
     * r_frame_rate is the FIELD rate (e.g. 1080i25 -> 50), but the decoder/
     * deinterlacer emits one frame per coded frame (25), so a 50-fps house clock
     * would tick twice per delivered frame -> ~50% duplicates (judder). Force a
     * specific rate (incl. field-doubling deint) with -r. 2.1 T-418: -r also takes
     * source / auto / max:<rate> / field (resolve_out_rate). */
    {
        const char *rate_str = og_get(&outs->groups[0], "r");
        AVRational src_fps = !vist ? g_sb_fps : vist->avg_frame_rate.num ? vist->avg_frame_rate
                           : vist->r_frame_rate.num ? vist->r_frame_rate : (AVRational){25, 1};
        enum AVFieldOrder fo = multiview ? mosaic_fo(inputs, n_input) : vist ? vist->codecpar->field_order : g_plan_vst ? g_plan_vst->codecpar->field_order : AV_FIELD_PROGRESSIVE;
        const char *vchain = fcomplex ? fcomplex : sel[0].vf;
        int fdeint = vchain && (strstr(vchain, "send_field") ||   /* bwdif / yadif (+ _cuda) in field mode */
                                (strstr(vchain, "dif") && strstr(vchain, "mode=1")));
        int isfield = rate_str && !strcmp(rate_str, "field");
        const char *tsf = getenv("PTV_TEST_SRC_FPS");   /* TEST-ONLY: the probed source rate (a probe's odd reading) */
        if (multiview)
            src_fps = mosaic_rate(inputs, n_input);
        if (tsf && av_parse_video_rate(&src_fps, tsf) < 0)
            src_fps = (AVRational){ 25, 1 };
        if (resolve_out_rate(rate_str, src_fps, fo, fdeint, &out_fps) < 0) {
            av_log(NULL, AV_LOG_ERROR, "bad -r '%s' (source|auto|<rate>|max:<rate>|field)\n", rate_str);
            ret = AVERROR(EINVAL); goto end;
        }
        av_log(NULL, AV_LOG_INFO, "[PTV-RATE] output %d/%d (%.3f fps): -r %s, %s %d/%d (%.3f fps, %s)%s\n",
               out_fps.num, out_fps.den, av_q2d(out_fps), rate_str ? rate_str : "(source)",
               multiview ? "mosaic" : vist ? "source" : "standby", src_fps.num, src_fps.den, av_q2d(src_fps),
               fo == AV_FIELD_PROGRESSIVE ? "progressive" : fo == AV_FIELD_UNKNOWN ? "field order unknown" : "interlaced",
               isfield && !fdeint ? " — no field-rate deinterlacer in the video chain (bwdif mode=send_field): the source rate"
                                  : "");
        /* T-624: lavf's average is frames / summed estimated packet durations; a source that slips in an extra
         * picture 20 ms after a regular one (AlrightTV, 25p) reads r_frame_rate 50 and an average of 29 — a house
         * clock at 29 repeats ~4 pictures a second. A rate taken from the source that is no standard rate is
         * suspect: say so once, the channel's rate belongs in its configuration (-r / SV_FPS). */
        if (vist && !multiview && (!rate_str || !strcmp(rate_str, "source")) && src_fps.num > 0 && !is_std_rate(src_fps, 0.01))
            av_log(NULL, AV_LOG_WARNING, "[PTV-RATE] the source rate %.3f fps is no standard rate (r_frame_rate %d/%d): "
                   "the start-up estimate may be off on an irregular source — set the channel's rate (-r <rate>, SV_FPS)\n",
                   av_q2d(src_fps), vist->r_frame_rate.num, vist->r_frame_rate.den);
    }

    /* CUDA backend when the filter graph targets it (filter_complex or single -vf).
     * ONE device is created and set on every hw filter (hwupload/bwdif/scale_cuda);
     * NVENC inherits it via the filtered frames' hw_frames_ctx — so a single GPU
     * ordinal drives the whole chain. Selected ffmpeg-style with
     * `-init_hw_device cuda=cuda:N` (the device part after the last ':'); default 0. */
    hw_cuda = (fcomplex && (strstr(fcomplex, "_cuda") || strstr(fcomplex, "hwupload_cuda"))) ||
              (sel[0].vf && (strstr(sel[0].vf, "_cuda") || strstr(sel[0].vf, "hwupload_cuda")));
    if (g_plan_only)                 /* what is asked does not need the pictures' path: no device, no graph, no encoder */
        hw_cuda = 0;
    if (hw_cuda) {
        char ordbuf[64];
        int64_t dus = 0;
        if (g_cudadev.started) {                         /* 2.2 T-435: created since before the inputs opened */
            ret = cuda_dev_join();
            hw_device = g_cudadev.dev; g_cudadev.dev = NULL;
            snprintf(ordbuf, sizeof ordbuf, "%s", g_cudadev.ord);
            dus = g_cudadev.us;
        } else {
            int64_t t0 = av_gettime_relative();
            cuda_ordinal(hwdev, ordbuf, sizeof ordbuf);
            ret = av_hwdevice_ctx_create(&hw_device, AV_HWDEVICE_TYPE_CUDA, *ordbuf ? ordbuf : NULL, NULL, 0);
            dus = av_gettime_relative() - t0;
        }
        if (ret < 0) {
            av_log(NULL, AV_LOG_ERROR, "cannot create CUDA device '%s': %s\n",
                   *ordbuf ? ordbuf : "0", av_err2str(ret)); goto end;
        }
        av_log(NULL, AV_LOG_INFO,
               "ptvencoder: CUDA device %s (hwupload + deint + scale + nvenc all share it; created in %.1f s%s)\n",
               *ordbuf ? ordbuf : "0", dus / 1e6, g_cudadev.started ? " while the inputs opened" : "");
    } else if (!g_plan_only && fcomplex && strstr(fcomplex, "hwupload") && hwdev && strstr(hwdev, "videotoolbox")) {
        /* 2.2.1 T-469: -init_hw_device videotoolbox + a graph that uploads (hwupload, scale_vt) — the macOS stand-in of
         * production's GPU path (hwupload + scale_cuda), so a test sees hwupload's real behaviour on a new picture size
         * (a software scale re-configures by itself). Without a device hwupload cannot init at all */
        if ((ret = av_hwdevice_ctx_create(&hw_device, AV_HWDEVICE_TYPE_VIDEOTOOLBOX, NULL, NULL, 0)) < 0) {
            av_log(NULL, AV_LOG_ERROR, "cannot create the VideoToolbox device: %s\n", av_err2str(ret));
            goto end;
        }
        av_log(NULL, AV_LOG_INFO, "ptvencoder: VideoToolbox device for the filter graph (hwupload)\n");
    }

    /* shared filter graph: -filter_complex (N video inputs -> split/mosaic ->
     * N sinks), a single -filter:v chain (single-input N==1), or none (clone the
     * decoded frame to each rung). For multiview the compositor owns the graph
     * and feeds N buffersrcs at pts = house tick (src_tb = 1/out_fps); for
     * single-input the decode thread feeds the one buffersrc with source pts. */
    inputs[0].dc.n_rung = n_rung;
    if (g_plan_only) {
        ;
    } else if (fcomplex) {
        const char *labels[PTV_MAX_RUNG];
        AVRational src_tb = multiview ? av_inv_q(out_fps) : inputs[0].ist_tb;
        AVFilterGraph **pfg = multiview ? &fg : &inputs[0].dc.fg;
        AVFilterContext **psinks = multiview ? comp.fsink : inputs[0].dc.fsink;
        for (r = 0; r < n_rung; r++) {
            OptionGroup *g = &outs->groups[r];
            const char *lab = NULL; int o; size_t L;
            for (o = 0; o < g->nb_opts; o++)
                if (!strcmp(g->opts[o].key, "map") && g->opts[o].val[0] == '[') { lab = g->opts[o].val; break; }
            if (!lab) { av_log(NULL, AV_LOG_ERROR, "output %d has no -map [label] for filter_complex\n", r);
                        ret = AVERROR(EINVAL); goto end; }
            snprintf(rung[r].vlabel, sizeof rung[r].vlabel, "%s", lab + 1);   /* drop '[' */
            L = strlen(rung[r].vlabel);
            if (L && rung[r].vlabel[L-1] == ']') rung[r].vlabel[L-1] = 0;      /* drop ']' */
            labels[r] = rung[r].vlabel;
        }
        if ((ret = build_filter_complex(fcomplex, vdecs, n_input, src_tb, hw_device,
                                        labels, n_rung, pfg, fsrc, psinks)) < 0) goto end;
        filtering = 1;
        if (multiview) { vsink = comp.fsink; }
        else { inputs[0].dc.fsrc = fsrc[0]; inputs[0].dc.filtering = 1; vsink = inputs[0].dc.fsink; }
    } else if (n_rung == 1 && sel[0].vf) {
        int fw = 0, fh = 0, fpix = AV_PIX_FMT_NONE; AVBufferRef *hf = NULL;
        if ((ret = build_video_filter(&inputs[0].dc, vdec, inputs[0].ist_tb, sel[0].vf, 0, 0, 0,
                                      hw_cuda, hw_device, &fw, &fh, &fpix, &hf)) < 0) {
            av_log(NULL, AV_LOG_ERROR, "build video filter: %s\n", av_err2str(ret)); goto end;
        }
        av_buffer_unref(&hf);
        filtering = inputs[0].dc.filtering; vsink = inputs[0].dc.fsink;
    }   /* else: filtering stays 0 -> clone the decoded frame to each rung */

    /* per-rung video encoder, sized from this rung's sink (or the decoder) */
    for (r = 0; r < n_rung; r++) {
        OptionGroup *g = &outs->groups[r];
        const char *out_url = g->arg, *out_fmt = og_get(g, "f");
        const char *venc_name = sel[r].venc ? sel[r].venc : "h264_videotoolbox";
        const char *t_str = og_get(g, "t");   /* 1.0.1-pre20 rider (b): -t now CONSUMED (house-clock
                                               * output media time; was parsed-and-ignored). Any rung's
                                               * -t arms the shared bound; the largest wins. */
        if (t_str) {
            int64_t tus = 0;
            if (av_parse_time(&tus, t_str, 1) >= 0 && tus > 0) {
                if (tus > g_t_us) g_t_us = tus;
                av_log(NULL, AV_LOG_INFO, "ptvencoder: -t %s -> stop pulling input at %.1fs of output media time (flush + clean exit)\n",
                       t_str, g_t_us / 1e6);
            } else
                av_log(NULL, AV_LOG_ERROR, "ptvencoder: invalid -t '%s' (ignored)\n", t_str);
        }
        const AVCodec *vencoder;

        if (filtering) {
            rung[r].fw   = av_buffersink_get_w(vsink[r]);
            rung[r].fh   = av_buffersink_get_h(vsink[r]);
            rung[r].fpix = av_buffersink_get_format(vsink[r]);
            { AVBufferRef *hf = av_buffersink_get_hw_frames_ctx(vsink[r]);
              rung[r].fhwfr = hf ? av_buffer_ref(hf) : NULL; }
        } else {
            rung[r].fw = vdec->width; rung[r].fh = vdec->height;
            rung[r].fpix = vdec->pix_fmt != AV_PIX_FMT_NONE ? vdec->pix_fmt : AV_PIX_FMT_YUV420P;
        }

        ret = avformat_alloc_output_context2(&rung[r].ofmt, NULL, out_fmt, out_url);
        if (ret < 0 && !out_fmt)   /* udp://, srt://: no extension to guess from */
            ret = avformat_alloc_output_context2(&rung[r].ofmt, NULL, "mpegts", out_url);
        if (ret < 0) { av_log(NULL, AV_LOG_ERROR, "output ctx '%s': %s (try -f mpegts)\n", out_url, av_err2str(ret)); goto end; }

        vencoder = avcodec_find_encoder_by_name(venc_name);
        if (!vencoder) { av_log(NULL, AV_LOG_WARNING, "encoder '%s' not found, using mpeg2video\n", venc_name);
                         vencoder = avcodec_find_encoder_by_name("mpeg2video"); }
        if (!vencoder) { ret = AVERROR_ENCODER_NOT_FOUND; goto end; }

        rung[r].venc = avcodec_alloc_context3(vencoder);
        if (!rung[r].venc) { ret = AVERROR(ENOMEM); goto end; }
        rung[r].venc->width = rung[r].fw; rung[r].venc->height = rung[r].fh; rung[r].venc->pix_fmt = rung[r].fpix;
        if (rung[r].fhwfr) rung[r].venc->hw_frames_ctx = av_buffer_ref(rung[r].fhwfr);   /* CUDA frames -> NVENC */
        rung[r].venc->time_base = av_inv_q(out_fps); rung[r].venc->framerate = out_fps;
        rung[r].venc->bit_rate = 3000000;
        /* 2.0.1: rounded — 2 * (num / den) truncated first (58 at 29.97, 118 at 59.94); -g still overrides */
        rung[r].venc->gop_size = (int)((2LL * out_fps.num + FFMAX(out_fps.den, 1) / 2) / FFMAX(out_fps.den, 1));
        if (rung[r].ofmt->oformat->flags & AVFMT_GLOBALHEADER) rung[r].venc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        {   /* -b:v + forwarded encoder opts (-preset/-rc/-maxrate/-g/-s12m_tc/...) */
            AVDictionary *vopts = NULL;
            const AVDictionaryEntry *ge;
            av_dict_copy(&vopts, g->codec_opts, 0);
            if (sel[r].vbr) av_dict_set(&vopts, "b", sel[r].vbr, 0);
            /* 2.2 T-426: the GOP (2 s, or -g) is forced on the output ticks for every rung (encode_push_inner). The encoder is
             * told one frame more: its count starts again at every forced IDR, so it never places one of its own, and
             * its rate control plans for the GOP it really gets (T-714: told "endless", NVENC lost 0.7-0.8 dB). PTV_NO_GOP_ALIGN=1 = as before */
            if (!getenv("PTV_NO_GOP_ALIGN")) {
                /* one GOP for all rungs: the last output's -g, known before the first encoder opens */
                if (!r) {
                    ge = av_dict_get(outs->groups[n_rung - 1].codec_opts, "g", NULL, 0);
                    g_gop_align = ge && atoi(ge->value) > 0 ? FFMIN(atoi(ge->value), INT_MAX - 1) : rung[r].venc->gop_size;
                }
                av_dict_set(&vopts, "g", NULL, 0);
                rung[r].venc->gop_size = g_gop_align + 1;
                av_dict_set(&vopts, "forced-idr", "1", 0);   /* NVENC / x264: a forced keyframe is an IDR */
                if (!r)
                    av_log(NULL, AV_LOG_INFO, "[PTV-OUT] GOP %d ticks on the output timeline: every rung's IDR on the "
                           "same pictures (PTV_NO_GOP_ALIGN=1 reverts)\n", g_gop_align);
            }
            ret = g_plan_only ? 0 : avcodec_open2(rung[r].venc, vencoder, &vopts);
            av_dict_free(&vopts);
            if (ret < 0) { av_log(NULL, AV_LOG_ERROR, "open video encoder '%s' (output %d): %s\n", vencoder->name, r, av_err2str(ret)); goto end; }
        }
        rung[r].vc.ost = avformat_new_stream(rung[r].ofmt, NULL);
        if (!rung[r].vc.ost) { ret = AVERROR(ENOMEM); goto end; }
        avcodec_parameters_from_context(rung[r].vc.ost->codecpar, rung[r].venc);
        rung[r].vc.ost->time_base = rung[r].venc->time_base;
    }

    /* shared audio: for EACH transcoded audio track (sel[0].aout[]), decode +
     * loudness-filter ONCE, then encode PER RUNG (per-rung -b:a) into an output
     * audio stream in EACH muxer. Source stream/decoder/codec from the first
     * rung's plan; per-rung -b:a from each rung. Audio COPY (AC-3 5.1, 2ch) rides
     * the passthrough list below (keeping demux_pass's wrap unwrap + DTS clamp). */
    for (k = 0; k < sel[0].n_aout && n_audio < PTV_MAX_AUDIO; k++) {
        AOutSpec      *spec = &sel[0].aout[k];
        /* 2.0.2 T-386: a deferred slot's track has no source stream yet — an AAC decoder with default parameters
         * (48 kHz stereo, mpegts time base) stands in until the slot binds; the track is silent until then */
        AVStream      *kist = spec->deferred ? NULL : inputs[spec->input].ifmt->streams[spec->stream];
        AVStream      *kplan = spec->plan >= 0 ? plan_fmt(&inputs[spec->input])->streams[spec->plan] : kist;   /* what it will be */
        AVRational     ktb  = kist ? kist->time_base : (AVRational){ 1, 90000 };
        const AVCodec *kdecoder = spec->deferred ? avcodec_find_decoder(AV_CODEC_ID_AAC) : spec->adec ? spec->adec
                                : avcodec_find_decoder(kist->codecpar->codec_id);
        AVCodecContext *kdec, *encs[PTV_MAX_RUNG] = {0};
        AudioState    *a;
        enum AVSampleFormat sfmt;
        const char    *af;
        AVChannelLayout ochl;
        int            nch = spec->ac > 0 ? spec->ac : 2;   /* -ac:a:N output channels (default stereo) */
        int            eok = 1;

        if (!kdecoder) { av_log(NULL, AV_LOG_WARNING, "audio track %d (stream %d): no decoder; skipped\n", k, spec->stream); continue; }
        av_channel_layout_default(&ochl, nch);              /* 2->stereo, 6->5.1, 1->mono */
        kdec = avcodec_alloc_context3(kdecoder);
        if (!kdec) { ret = AVERROR(ENOMEM); goto end; }
        if (kist)
            avcodec_parameters_to_context(kdec, kist->codecpar);
        else {
            kdec->sample_rate = 48000;
            av_channel_layout_default(&kdec->ch_layout, 2);
        }
        kdec->pkt_timebase = ktb;
        ptv_adec_opts(kdec);               /* #38: tolerant AAC decode (by name, optional) */
        if (avcodec_open2(kdec, kdecoder, NULL) < 0) {
            av_log(NULL, AV_LOG_WARNING, "audio track %d decoder failed; skipped\n", k);
            avcodec_free_context(&kdec); continue;
        }
        /* open all rung encoders into a temp array FIRST — so a mid-rung failure
         * leaves no orphan output streams in the earlier muxers. */
        for (r = 0; r < n_rung; r++) {
            const AVCodec *aenc = avcodec_find_encoder_by_name(spec->aenc ? spec->aenc : "aac");
            const char *abr = (k < sel[r].n_aout) ? sel[r].aout[k].abr : NULL;
            AVDictionary *aopts = NULL; AVCodecContext *e;
            if (!aenc) aenc = avcodec_find_encoder_by_name("aac");
            /* SHARE an encoder with an earlier rung whose settings are identical. Within one
             * audio track every other input to the encoder is fixed (48k, ochl, sample_fmt,
             * the same codec), so the key is exactly (codec, bitrate) — a 6-rung ladder over
             * 2 distinct bitrates opens 2 encoders, not 6, and the bytes are unchanged.
             * ⚠ IF A PER-RUNG AUDIO OPTION IS EVER ADDED (profile, cutoff, afterburner…) IT
             * MUST JOIN THIS KEY, or rungs would silently receive another rung's stream. */
            eowner[r] = r;
            if (g_aenc_share) {
                for (si = 0; si < r; si++) {
                    const char *sbr = (k < sel[si].n_aout) ? sel[si].aout[k].abr : NULL;
                    if (eowner[si] == si && encs[si] && encs[si]->codec == aenc &&
                        ((!sbr && !abr) || (sbr && abr && !strcmp(sbr, abr)))) {
                        eowner[r] = si; break;
                    }
                }
                if (eowner[r] != r) { encs[r] = NULL; continue; }
            }
            e = avcodec_alloc_context3(aenc);
            if (!e) { ret = AVERROR(ENOMEM); avcodec_free_context(&kdec); for (si = 0; si < r; si++) avcodec_free_context(&encs[si]); goto end; }
            e->sample_rate = 48000;
            e->ch_layout   = ochl;                          /* from -ac:a:N (stereo / 5.1 / …) */
            {   /* pick the encoder's first supported sample format. Use avcodec_get_supported_config()
                 * (the AVCodec.sample_fmts field is deprecated and REMOVED on current upstream — the
                 * build box clones fresh upstream, so the old field breaks the static Linux build). */
                const enum AVSampleFormat *sfmts = NULL;
                e->sample_fmt = (avcodec_get_supported_config(NULL, aenc, AV_CODEC_CONFIG_SAMPLE_FORMAT,
                                                              0, (const void **)&sfmts, NULL) >= 0
                                 && sfmts && sfmts[0] != AV_SAMPLE_FMT_NONE)
                              ? sfmts[0] : AV_SAMPLE_FMT_FLTP;
            }
            e->bit_rate    = 160000;
            e->time_base   = (AVRational){1, 48000};
            if (rung[r].ofmt->oformat->flags & AVFMT_GLOBALHEADER) e->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
            if (abr) av_dict_set(&aopts, "b", abr, 0);
            if (avcodec_open2(e, aenc, &aopts) < 0) {
                av_log(NULL, AV_LOG_WARNING, "audio track %d encoder (rung %d) failed; track skipped\n", k, r);
                avcodec_free_context(&e); av_dict_free(&aopts); eok = 0; break;
            }
            av_dict_free(&aopts);
            encs[r] = e;
        }
        if (!eok) { for (r = 0; r < n_rung; r++) avcodec_free_context(&encs[r]); avcodec_free_context(&kdec); continue; }

        /* commit: this is audio track n_audio (dense). Add an output stream per rung. */
        a = &as[n_audio];
        a->dec = kdec;
        a->dec_ts_carry = AV_NOPTS_VALUE;  /* pre19.1 [PTV-ASTAMP]: no extrapolation base yet (0 would be a valid pts) */
        for (r = 0; r < n_rung; r++) {
            AVStream *aos; AVDictionaryEntry *klang;
            a->enc[r]       = encs[eowner[r]];        /* aliased when shared */
            a->enc_owner[r] = eowner[r];
            aos = avformat_new_stream(rung[r].ofmt, NULL);
            if (!aos) { ret = AVERROR(ENOMEM); goto end; }
            avcodec_parameters_from_context(aos->codecpar, a->enc[r]);
            aos->time_base = a->enc[r]->time_base;
            if (kplan && (klang = av_dict_get(kplan->metadata, "language", NULL, 0)))
                av_dict_set(&aos->metadata, "language", klang->value, 0);
            if (spec->rule) {                                    /* 2.2: a rule's track carries its own tags (§7.2) */
                if (spec->olang[0]) av_dict_set(&aos->metadata, "language", spec->olang, 0);
                if (spec->title)    av_dict_set(&aos->metadata, "title", spec->title, 0);
                aos->disposition = spec->odisp;
            } else
                apply_stream_meta(&outs->groups[r], 'a', k, aos);   /* CLI -metadata:s:a:N / -disposition:a:N (G5) */
            a->ost[r] = aos;
        }
        sfmt = a->enc[0]->sample_fmt;
        af   = spec->filter;                              /* -filter:a:N (per-track); else global -af */
        if (!af) { af = og_get(&outs->groups[0], "af"); if (!af) af = og_get(&outs->groups[0], "filter:a"); }
        /* No -af: still route through aresample=async so the audio rides the HOUSE
         * clock (raw swr is identity 48k->48k with no resampler to stretch -> drifts).
         * The common-mode house-skew in audio_push then keeps A/V locked. */
        if (!af) af = "aresample=async=1000";
        a->out_chl    = ochl;                             /* from -ac:a:N (stereo / 5.1 / …) */
        a->out_rate   = 48000;
        a->out_sfmt   = sfmt;
        a->n_out      = n_rung;
        a->frame_size = a->enc[0]->frame_size > 0 ? a->enc[0]->frame_size : 1024;
        a->fifo       = av_audio_fifo_alloc(sfmt, 2, a->frame_size);
        if (!a->fifo) { ret = AVERROR(ENOMEM); goto end; }   /* used by the swr fallback path */
        a->ist_tb     = ktb;
        /* pre17 R1: OWNED copies — the demux reopen closes the old AVFormatContext, so an
         * AVStream* would dangle by the time the ADECWD watchdog reopen fires. */
        a->ist_par    = avcodec_parameters_alloc();
        if (a->ist_par) {
            if (kist) avcodec_parameters_copy(a->ist_par, kist->codecpar);
            else      avcodec_parameters_from_context(a->ist_par, kdec);
        }
        a->ist_pkt_tb = ktb;
        a->slot_deferred = spec->deferred;          /* 2.0.2 T-386: silent until the slot binds */
        av_strlcpy(a->bind_spec, spec->bind_spec, sizeof a->bind_spec);
        if (af && !g_plan_only && build_audio_filter(a, a->dec, ktb, af, sfmt) < 0) {
            av_log(NULL, AV_LOG_WARNING, "audio track %d filtergraph failed; plain resample\n", k);
            avfilter_graph_free(&a->afg); a->use_fg = 0;
        }
        if (!a->use_fg) {              /* no -af (or graph failed): plain resample */
            swr_alloc_set_opts2(&a->swr, &a->out_chl, sfmt, 48000,
                                &a->dec->ch_layout, a->dec->sample_fmt, a->dec->sample_rate, 0, NULL);
            if (!a->swr || swr_init(a->swr) < 0) {
                if (a->swr) swr_free(&a->swr);
                av_log(NULL, AV_LOG_WARNING,
                       "audio track %d path init failed (source audio undecodable/params unknown at open?) — "
                       "will rebuild from the first cleanly decoded frames [PTV-AFMT]\n", k);
            }
        }
        a->fg_af      = af;            /* remember the chain so audio_feed can rebuild on a source format change */
        /* v0.9.17.1: seed the tracked input params — but if the path FAILED to init (dead source
         * phase at open: Azorse's broken 7.1-signaled AAC decoded nothing → dec params garbage),
         * seed an IMPOSSIBLE rate instead so the first cleanly decoded frame is guaranteed to
         * differ and route through the [PTV-AFMT] hysteresis+rebuild — the skip is self-healing
         * once the source recovers (ffmpeg-parity behavior) instead of permanent. */
        if (a->use_fg) {
            /* 2.0.0-pre17 T-347/T-349: the graph's input is fixed (set by build_audio_filter); the converter in front
             * of it takes the probed source format — unknown/garbage params (a dead phase at open) leave it unformed,
             * the first 5 confirmed clean frames form it [PTV-AFMT] */
            a->cv_rate = -1;
            if (a->dec->sample_rate > 0 && a->dec->sample_fmt != AV_SAMPLE_FMT_NONE && a->dec->ch_layout.nb_channels > 0 &&
                ptv_cv_setup(a, a->dec->sample_rate, a->dec->sample_fmt, &a->dec->ch_layout) < 0)
                av_log(NULL, AV_LOG_WARNING, "audio track %d: no converter for the probed format — forms from the first "
                       "clean frames [PTV-AFMT]\n", k);
        } else if (a->swr) {
            a->fg_in_rate = a->dec->sample_rate;   /* live path: seed real params (no false trigger on frame 1) */
            a->fg_in_fmt  = a->dec->sample_fmt;
            av_channel_layout_copy(&a->fg_in_chl, &a->dec->ch_layout);
        } else {
            a->fg_in_rate = -1;                    /* dead path: force AFMT rebuild on first good frame */
            a->fg_in_fmt  = AV_SAMPLE_FMT_NONE;
        }
        asrc[n_audio]    = spec->stream;
        aplan[n_audio]   = spec->plan;
        aplan_map[n_audio] = spec->map;
        asrc_in[n_audio] = spec->input;
        alang[n_audio]   = spec->rule && spec->klang[0] ? spec->klang : NULL;
        n_audio++;
    }
    have_audio = n_audio > 0;

    /* shared passthrough (copy): each non-transcoded input stream — extra audio
     * (AC-3 5.1), DVB subtitles, data/SCTE-35 — gets an output stream in EVERY
     * muxer; the copied packets fan out. Built GROUPED BY INPUT so each input's
     * demux gets a contiguous pass[] slice (inputs[kk].da.pass). Created before
     * the headers are written. */
    /* per-type output stream-index counters for the CLI -metadata:s:<t>:N / -disposition:<t>:N
     * specifiers on COPY streams. Seeded past the transcoded streams of each type so the index
     * matches the muxer's per-type numbering: each output has 1 composite video (v:0) + n_audio
     * transcoded audio (a:0..n_audio-1); ptvencoder never transcodes subtitles/data, so those
     * start at 0. Incremented in stream-CREATION order (= FFmpeg's -metadata:s:s:N order). */
    /* cc_on was resolved at entry; the extracted CC stream owns the LOGICAL subtitle index
     * s:0 (its -metadata:s:s:0 / -disposition:s:0), so copied DVB-sub streams start at 1
     * instead of colliding with it. */
    /* Extracted CC tracks own the LOGICAL subtitle indices s:0 .. s:(n_cc-1) — one per
     * participating input, in input order — so copied DVB-subs start after them. NOTE the
     * PHYSICAL muxer order differs: the CC streams are created below, after this fan, because
     * their extradata must exist before write_header. So ffprobe lists the copied subs first
     * while -metadata:s:s:N / -c:s:N count the CC tracks first. The N used by the wrapper is
     * the logical one. A slot not live at the start keeps its CC track (2.2 T-072, empty until it
     * joins) and its index (T-432), so the wrapper's per-slot labels stay on their slots. */
    int copy_vidx = 1, copy_aidx = n_audio, copy_sidx = n_cc_req, copy_didx = 0;
    for (kk = 0; kk < n_input; kk++) {
        inputs[kk].da.pass = &pass[n_pass];          /* this input's contiguous slice */
        inputs[kk].da.n_pass = 0;
        for (si = 0; si < sel[0].n_copy && n_pass < PTV_MAX_PASS; si++) {
            int sidx, tidx; char tlet;
            AVStream *ist; AVDictionaryEntry *lang;
            AVCodecParameters *phpar = NULL;         /* 2.2: the placeholder's parameters (freed below) */
            const AVCodecParameters *ipar;
            AVRational itb;
            if (sel[0].copy_input[si] != kk) continue;
            sidx = sel[0].copy[si];
            pass_plan[n_pass] = sel[0].copy_plan[si];
            ist  = sidx >= 0 ? inputs[kk].ifmt->streams[sidx] :
                   pass_plan[n_pass] >= 0 ? plan_fmt(&inputs[kk])->streams[pass_plan[n_pass]] : NULL;
            if (!ist) {                              /* 2.2 D37: a declared SCTE-35 PID, no source stream yet */
                phpar = avcodec_parameters_alloc();
                if (!phpar) { ret = AVERROR(ENOMEM); goto end; }
                phpar->codec_type = AVMEDIA_TYPE_DATA;
                phpar->codec_id   = AV_CODEC_ID_SCTE_35;
            }
            ipar = ist ? ist->codecpar : phpar;
            itb  = ist ? ist->time_base : (AVRational){ 1, 90000 };
            lang = ist ? av_dict_get(ist->metadata, "language", NULL, 0) : NULL;
            switch (ipar->codec_type) {              /* type specifier + per-type output index */
                case AVMEDIA_TYPE_AUDIO:    tlet = 'a'; tidx = copy_aidx++; break;
                case AVMEDIA_TYPE_SUBTITLE: tlet = 's'; tidx = copy_sidx++; break;
                case AVMEDIA_TYPE_VIDEO:    tlet = 'v'; tidx = copy_vidx++; break;
                default:                    tlet = 'd'; tidx = copy_didx++; break;
            }
            memset(&pass[n_pass], 0, sizeof pass[n_pass]);
            av_strlcpy(pass_olang[n_pass], sel[0].copy_olang[si], sizeof pass_olang[0]);
            av_strlcpy(pass_klang[n_pass], sel[0].copy_klang[si], sizeof pass_klang[0]);
            pass[n_pass].input    = kk;
            pass[n_pass].in_index = sidx;
            pass[n_pass].is_scte  = ipar->codec_id == AV_CODEC_ID_SCTE_35;
            /* 2.2 D37: every SCTE-35 the output carries is declared, whichever map brought it (the default -map 0:d? too):
             * a source back from an outage without it keeps the PID, empty until it returns (cor-3 Fintech_247 restarted
             * ~1/day for a SCTE-35 PID a moment late) — no per-channel setting, and no PID for a source that never had one */
            pass[n_pass].declared = sel[0].copy_decl[si] || pass[n_pass].is_scte || sel[0].copy_sub[si];
            pass[n_pass].cname    = avcodec_get_name(ipar->codec_id);
            if (ist && (sidx < 0 || multiview || sel[0].copy_sub[si])) {   /* 2.4.1 T-554: the stream it waits for (a cell's:
                                                      * after an outage too; a rule's: another one standing in for it) */
                pass[n_pass].want_type = ipar->codec_type;
                pass[n_pass].want_id   = ipar->codec_id;
                pass[n_pass].want_pid  = ist->id;
                pass[n_pass].want_disp = ist->disposition;
                pass[n_pass].want_ch   = ipar->ch_layout.nb_channels;
                pass[n_pass].want_idx  = ist->index;
                pass[n_pass].want_any  = sel[0].copy_any[si];
                pass[n_pass].want_sub  = sel[0].copy_sub[si];
                av_strlcpy(pass[n_pass].want_sub_lang, sel[0].copy_slang[si], sizeof pass[n_pass].want_sub_lang);
                av_strlcpy(pass[n_pass].want_lang, lang ? lang->value : "", sizeof pass[n_pass].want_lang);
            }
            pass[n_pass].in_tb    = itb;
            pass[n_pass].last_dts = AV_NOPTS_VALUE;
            pass[n_pass].gated    = (ipar->codec_type == AVMEDIA_TYPE_AUDIO);  /* §7.5a: dense AC-3/MP2 ride the gate; sparse subs/data/SCTE-35 bypass */
            pass[n_pass].fill_end = AV_NOPTS_VALUE;
            pass[n_pass].real_end = AV_NOPTS_VALUE;
            /* 2.0.0-pre9.4 (T-084): a copied broadcast audio track whose parameters the probe never saw (no clean frame
             * in the probe window — Cinestar_Premiere 2026-10-06, two senders on one group: `ac3, 4 channels, fltp`,
             * no rate) made the mpegts header fail ("sample rate not set" → exit 1 every ~27 s, zero output). Its
             * codec fixes the rate in DVB/ATSC use: 48 kHz; the frames carry their own layout. */
            if (ist && ist->codecpar->codec_type == AVMEDIA_TYPE_AUDIO && ist->codecpar->sample_rate <= 0 &&
                (sidx < 0 ||                         /* (T-554: a sound born late, saved without its rate) */
                 ist->codecpar->codec_id == AV_CODEC_ID_AC3 || ist->codecpar->codec_id == AV_CODEC_ID_EAC3 ||
                 ist->codecpar->codec_id == AV_CODEC_ID_MP2 || ist->codecpar->codec_id == AV_CODEC_ID_MP3 ||
                 ist->codecpar->codec_id == AV_CODEC_ID_AAC)) {
                ist->codecpar->sample_rate = 48000;
                if (ist->codecpar->ch_layout.nb_channels <= 0) {
                    av_channel_layout_uninit(&ist->codecpar->ch_layout);
                    av_channel_layout_default(&ist->codecpar->ch_layout, 2);
                }
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] copy #%d (%s): no parameters from the probe (damaged source at "
                       "start) — declared 48 kHz, the frames carry their own layout\n", sidx,
                       avcodec_get_name(ist->codecpar->codec_id));
            }
            if (pass[n_pass].gated && n_input == 1 && g_hold_fill)   /* 2.0.0-pre6 D17: copied AC-3/E-AC-3 silence */
                pass[n_pass].sil = silent_copy_frame(ist->codecpar, ist->time_base, &pass[n_pass].sil_dur);
            for (r = 0; r < n_rung; r++) {
                AVStream *os = avformat_new_stream(rung[r].ofmt, NULL);
                if (!os) { ret = AVERROR(ENOMEM); goto end; }
                if ((ret = avcodec_parameters_copy(os->codecpar, ipar)) < 0) { avcodec_parameters_free(&phpar); goto end; }
                os->codecpar->codec_tag = 0;
                {   /* T-554: one label for a PID of several languages: the page of the one asked for */
                    const int u = ipar->codec_id == AV_CODEC_ID_DVB_TELETEXT ? 2 : ipar->codec_id == AV_CODEC_ID_DVB_SUBTITLE ? 5 : 0;
                    const int pg = sel[0].copy_page[si];
                    if (u && pg && os->codecpar->extradata_size >= (pg + 1) * u) {
                        memmove(os->codecpar->extradata, os->codecpar->extradata + pg * u, u);
                        os->codecpar->extradata_size = u;
                    }
                }
                os->time_base   = itb;
                os->disposition = ist ? ist->disposition : 0;
                if (lang) av_dict_set(&os->metadata, "language", lang->value, 0);
                if (pass_olang[n_pass][0]) av_dict_set(&os->metadata, "language", pass_olang[n_pass], 0);
                apply_stream_meta(&outs->groups[r], tlet, tidx, os);  /* CLI -metadata:s:<t>:N / -disposition (G5) — copy streams (subs/data/extra-audio) */
                pass[n_pass].ost[r] = os;
            }
            /* 2.2.1 T-493: a copied subtitle track whose language came from the source follows the source's PMT (glo-2
             * NOCTOCODE AI subs: the full PMT with eleven languages came 62 ms after the bind — "und" until a restart).
             * Not when -metadata or a rule set the language (the output then says what the operator asked for) */
            if (ist && ipar->codec_type == AVMEDIA_TYPE_SUBTITLE && !pass_olang[n_pass][0]) {
                const AVDictionaryEntry *ol = av_dict_get(pass[n_pass].ost[0]->metadata, "language", NULL, 0);
                if (lang ? ol && !strcmp(ol->value, lang->value) : !ol) {
                    pass[n_pass].lang_follow = 1;
                    av_strlcpy(pass[n_pass].lang_now, lang ? lang->value : "", sizeof pass[n_pass].lang_now);
                    if (ipar->extradata_size > 0 && ipar->extradata_size <= (int)sizeof pass[n_pass].lang_xd) {
                        memcpy(pass[n_pass].lang_xd, ipar->extradata, ipar->extradata_size);
                        pass[n_pass].lang_xd_n = ipar->extradata_size;
                    }
                    pass[n_pass].lang_hi = !!(ist->disposition & AV_DISPOSITION_HEARING_IMPAIRED);
                }
            }
            avcodec_parameters_free(&phpar);
            n_pass++;
            inputs[kk].da.n_pass++;
        }
        if (inputs[kk].da.n_pass > 0) n_copy_inputs++;
    }
    if (n_pass || g_data_refused)   /* refusals keep the line: "passthrough 0" after an EPG
                                    * refusal is information, silence would look like a fault */
        av_log(NULL, AV_LOG_INFO, "ptvencoder: passthrough %d stream(s) per output (copy), %d input(s)\n",
               n_pass, n_copy_inputs);

    /* -cc_extract: build the EIA-608 -> DVB-teletext path (ordering rationale in cc_setup),
     * ONE INDEPENDENT EXTRACTION PER PARTICIPATING INPUT — its own cc_dec on that input's own
     * decode thread, its own encoder, its own queue and thread, its own subtitle track. Each
     * binding is explicit; nothing is guessed. Single-input is just n_cc == 1 on input 0.
     * A hard failure here is fatal: the operator asked for captions. */
    if (cc_on) {
        int ci = 0;
        const char *ccl;
        for (kk = 0; kk < n_input; kk++) {
            if (!cc_want[kk]) continue;
            cc_slot[ci] = kk;
            ret = cc_setup(&cc[ci], &inputs[kk].dc.cc, &cc_q[ci], cc_dec_codec, cc_enc_codec,
                           plan_fmt(&inputs[kk]), rung, n_rung, outs, kk, cc_sidx[kk], !ci, multiview, sel[0].cc_olang[kk]);
            if (ret < 0) goto end;
            ccl = og_get(&outs->groups[0], "cc_lang");
            if (inputs[kk].deferred && (!ccl || !ccl[0])) {
                /* 2.2 T-072: the character set follows the slot's source, which only its bind knows */
                inputs[kk].cc_lang_join = 1;
                cc[ci].g0_join = &inputs[kk].cc_g0_join;
            }
            ci++;
        }
        g_cc_on = 1;
    }

    /* ---- deterministic output PID plan: every output stream now exists, none has been
     * written yet. See the pid_plan_* header for the rule. ---- */
    PidEnt ent[1 + PTV_MAX_AUDIO + PTV_MAX_PASS + PTV_MAX_INPUT];
    int plan_n = 0;
    if (pidp.on || g_layout_dir) {       /* (T-554: the outputs in words need the list too) */
        int n = 0, tsonly = 1;

        for (r = 0; r < n_rung; r++)
            if (strcmp(rung[r].ofmt->oformat->name, "mpegts")) tsonly = 0;
        if (!tsonly && pidp.on)
            av_log(NULL, AV_LOG_WARNING,
                   "[PTV-PID] output is not mpegts — the PID plan is an MPEG-TS layout and is "
                   "skipped (use -pid_plan off to silence this)\n");
        pidp.on = pidp.on && tsonly;
        if (pidp.on || g_layout_dir) {
            memset(ent, 0, sizeof ent);
            {   /* the rung's video: PID base of the video class, and mpegtsenc puts PCR on it */
                PidEnt *e = &ent[n++];
                for (r = 0; r < n_rung; r++) e->ost[r] = rung[r].vc.ost;
                e->cls = 0; e->mapped = 1; e->ord = 0;
                e->codec   = avcodec_get_name(rung[0].vc.ost->codecpar->codec_id);
                e->src_pid = vist ? vist->id : g_plan_vst ? g_plan_vst->id : -1;          /* 2.0.2 T-386: the first live slot (slot 0 may wait) */
                e->src_idx = multiview ? -1 : inputs[0].vstream;
                if (multiview) snprintf(e->srcs, sizeof e->srcs, "mosaic");
                else           snprintf(e->srcs, sizeof e->srcs, "in#0:%d", inputs[0].vstream);
            }
            for (k = 0; k < n_audio; k++) {          /* transcoded audio, in -map order */
                AVStream *ist = asrc[k] >= 0 ? inputs[asrc_in[k]].ifmt->streams[asrc[k]] :   /* T-386: deferred */
                                aplan[k] >= 0 ? plan_fmt(&inputs[asrc_in[k]])->streams[aplan[k]] : NULL;
                AVDictionaryEntry *lg = ist ? av_dict_get(ist->metadata, "language", NULL, 0) : NULL;
                PidEnt *e = &ent[n++];
                for (r = 0; r < n_rung; r++) e->ost[r] = as[k].ost[r];
                e->cls = 1; e->mapped = 1; e->ord = k;
                e->cid     = as[k].ost[0]->codecpar->codec_id;
                e->codec   = avcodec_get_name(e->cid);
                e->lang    = alang[k] ? alang[k] : lg ? lg->value : NULL;
                e->ch      = as[k].ost[0]->codecpar->ch_layout.nb_channels;   /* OUTPUT layout */
                e->rank    = pid_lang_rank(e->lang, e->norm);
                e->ad      = ist && !!(ist->disposition & (AV_DISPOSITION_VISUAL_IMPAIRED |
                                                           AV_DISPOSITION_DESCRIPTIONS));
                e->src_pid = ist ? ist->id : -1; e->in_idx = asrc_in[k]; e->src_idx = asrc[k];
                if (asrc[k] >= 0) snprintf(e->srcs, sizeof e->srcs, "in#%d:%d", asrc_in[k], asrc[k]);
                else     snprintf(e->srcs, sizeof e->srcs, "in#%d:(late)", asrc_in[k]);
            }
            for (k = 0; k < n_cc; k++) {             /* CC->teletext, in -cc_slots slot order */
                PidEnt *e = &ent[n++];
                for (r = 0; r < n_rung; r++) e->ost[r] = cc[k].ost[r];
                e->cls = 2; e->mapped = 1; e->ord = k;
                e->cid     = cc[k].ost[0]->codecpar->codec_id;
                e->codec   = avcodec_get_name(e->cid);
                e->lang    = cc[k].lang;                 /* the resolved -cc_lang, not the wire relabel */
                e->rank    = pid_lang_rank(e->lang, e->norm);
                e->src_pid = inputs[cc_slot[k]].vist ? inputs[cc_slot[k]].vist->id : -1;   /* T-072: a deferred slot */
                e->in_idx  = cc_slot[k]; e->src_idx = -1;
                snprintf(e->srcs, sizeof e->srcs, "cc in#%d", cc_slot[k]);
            }
            for (k = 0; k < n_pass; k++) {           /* copies: sorted by CONTENT, not by source order */
                AVStream *ist = pass[k].in_index >= 0 ? inputs[pass[k].input].ifmt->streams[pass[k].in_index] :
                                pass_plan[k] >= 0 ? plan_fmt(&inputs[pass[k].input])->streams[pass_plan[k]] : NULL;
                AVDictionaryEntry *lg = ist ? av_dict_get(ist->metadata, "language", NULL, 0) : NULL;
                PidEnt *e = &ent[n++];
                for (r = 0; r < n_rung; r++) e->ost[r] = pass[k].ost[r];
                if (!ist) {                          /* 2.2 D37: the declared SCTE-35 PID, no source stream yet */
                    e->cls = pid_cls_of(AVMEDIA_TYPE_DATA); e->cid = AV_CODEC_ID_SCTE_35; e->scte = 1;
                    e->codec = avcodec_get_name(e->cid); e->lang = NULL; e->ch = 0;
                    e->rank = pid_lang_rank(NULL, e->norm);
                    e->src_pid = -1; e->in_idx = pass[k].input; e->src_idx = -1;
                    snprintf(e->srcs, sizeof e->srcs, "in#%d:(scte35 declared)", pass[k].input);
                    continue;
                }
                e->cls    = pid_cls_of(ist->codecpar->codec_type);
                e->cid    = ist->codecpar->codec_id;
                e->scte   = e->cid == AV_CODEC_ID_SCTE_35;
                e->codec  = avcodec_get_name(e->cid);
                e->lang   = pass_klang[k][0] ? pass_klang[k] : lg ? lg->value : NULL;
                e->ch     = e->cls == 1 ? ist->codecpar->ch_layout.nb_channels : 0;  /* copy: out == in */
                e->rank   = pid_lang_rank(e->lang, e->norm);
                /* content sub-key, ascending (see PidEnt): a plain subtitle before the
                 * hearing-impaired one of the same language; 5.1 audio before its stereo
                 * downmix. Both are properties of the CONTENT, so they survive a source
                 * renumber that would otherwise flip the pair. */
                if (e->cls == 2)
                    e->ckey = !!(ist->disposition & AV_DISPOSITION_HEARING_IMPAIRED);
                else if (e->cls == 1) {
                    e->ckey = -ist->codecpar->ch_layout.nb_channels;
                    e->ad   = !!(ist->disposition & (AV_DISPOSITION_VISUAL_IMPAIRED |
                                                     AV_DISPOSITION_DESCRIPTIONS));
                }
                e->src_pid = ist->id; e->in_idx = pass[k].input; e->src_idx = pass[k].in_index;
                if (pass[k].in_index >= 0) snprintf(e->srcs, sizeof e->srcs, "in#%d:%d", pass[k].input, pass[k].in_index);
                else                       snprintf(e->srcs, sizeof e->srcs, "in#%d:(late)", pass[k].input);
            }
            if (pidp.on && (ret = pid_plan_apply(&pidp, ent, n, rung, n_rung, multiview)) < 0) goto end;
            plan_n = n;
            /* 2.2 T-071: -bind_report — what this command puts on the wire, one line per output stream in PID order,
             * the same for a classic -map command and a rule-based one (the wrapper parity diff compares the two) */
            for (k = 0; g_bind_report_us > 0 && pidp.on && k < n; k++) {
                const AVStream *os = ent[k].ost[0];
                const AVStream *is = ent[k].in_idx >= 0 && ent[k].src_idx >= 0 && inputs[ent[k].in_idx].ifmt &&
                                     ent[k].src_idx < (int)inputs[ent[k].in_idx].ifmt->nb_streams
                                   ? inputs[ent[k].in_idx].ifmt->streams[ent[k].src_idx] : NULL;
                const AVDictionaryEntry *wl = av_dict_get(os->metadata, "language", NULL, 0);
                const AVDictionaryEntry *sl = is ? av_dict_get(is->metadata, "language", NULL, 0) : NULL;
                char disp[96] = "", src[96], ch[16] = "";
                int bit;
                for (bit = 0; bit < 32; bit++)
                    if (os->disposition & (1 << bit) && av_disposition_to_string(1 << bit))
                        av_strlcatf(disp, sizeof disp, "%s%s", *disp ? "+" : " ", av_disposition_to_string(1 << bit));
                if (ent[k].cls == 1)
                    snprintf(ch, sizeof ch, " %dch", os->codecpar->ch_layout.nb_channels);
                if (is && ent[k].cls == 1)
                    snprintf(src, sizeof src, "in%d 0x%x %s %dch %s", ent[k].in_idx, is->id,
                             avcodec_get_name(is->codecpar->codec_id), is->codecpar->ch_layout.nb_channels,
                             sl && sl->value[0] ? sl->value : "und");
                else if (is)
                    snprintf(src, sizeof src, "in%d 0x%x %s", ent[k].in_idx, is->id, avcodec_get_name(is->codecpar->codec_id));
                else
                    snprintf(src, sizeof src, "%s", ent[k].srcs);
                av_log(NULL, AV_LOG_INFO, "[PTV-REPORT] pid=%d %s %s%s %s%s <- %s\n", os->id,
                       pid_cls_name[ent[k].cls < PTV_PID_CLASSES ? ent[k].cls : 3],
                       avcodec_get_name(os->codecpar->codec_id), ch, wl && wl->value[0] ? wl->value : "--", disp, src);
            }
        }
    }
    if (g_plan_only || g_layout_dir) {   /* 2.4.1 T-554: the outputs in words, compared once the late source is steady */
        AVBPrint b;
        const char *graph = fcomplex ? fcomplex : sel[0].vf;
        unsigned late = 0;
        char live[512] = "", held[512] = "";
        for (k = 0; k < n_input; k++) {
            late |= (unsigned)inputs[k].deferred << k;
            if (multiview && (inputs[k].vist || inputs[k].plan)) {
                const AVStream *st = inputs[k].vist ? inputs[k].vist : inputs[k].plan->streams[inputs[k].plan_v];
                const AVRational q = slot_rate(st);
                char *to = inputs[k].vist ? live : held;
                av_strlcatf(to, sizeof live, "%s%d:%d/%d:%d%s", *to ? "," : "", k, q.num, q.den, st->codecpar->field_order,
                            to == held ? "h" : "");
            }
        }
        av_bprint_init(&b, 0, AV_BPRINT_SIZE_UNLIMITED);
        av_bprintf(&b, "rate %d/%d\ngraph %s\n", out_fps.num, out_fps.den, graph ? graph : "-");
        k = multiview ? 0 : graph_size_follows(graph);
        if (k == 2)                      /* the size of the picture is the output's */
            av_bprintf(&b, "size %dx%d %d:%d\n", vdec->width, vdec->height, vdec->sample_aspect_ratio.num, vdec->sample_aspect_ratio.den);
        else if (k) {                    /* its shape is */
            const AVRational sar = vdec->sample_aspect_ratio.num > 0 ? vdec->sample_aspect_ratio : (AVRational){ 1, 1 };
            AVRational q;
            av_reduce(&q.num, &q.den, vdec->width, vdec->height, 1 << 20);
            av_bprintf(&b, "size shape %d:%d %d:%d\n", q.num, q.den, sar.num, sar.den);
        }
        for (k = 0; k < plan_n; k++) {
            const AVStream *os = ent[k].ost[0];
            const AVDictionaryEntry *wl = av_dict_get(os->metadata, "language", NULL, 0);
            int nth = 0, i;
            if (!ent[k].cls)
                continue;
            for (i = 0; i < k; i++)      /* (PIDs given in one row over all inputs: another input's say nothing here) */
                nth += ent[i].cls == ent[k].cls && ent[i].in_idx == ent[k].in_idx;
            av_bprintf(&b, "in%d %s=%d %s %s %s disp=%x", ent[k].in_idx, pidp.ver == 2 ? "pid" : "nth", pidp.ver == 2 ? os->id : nth, pid_cls_name[ent[k].cls < PTV_PID_CLASSES ? ent[k].cls : 3],
                       avcodec_get_name(os->codecpar->codec_id), wl && wl->value[0] && strcmp(wl->value, "und") ? wl->value : "-", (unsigned)os->disposition);
            if (ent[k].cls == 1)
                av_bprintf(&b, " %dch", os->codecpar->ch_layout.nb_channels);
            av_bprintf(&b, "\n");
        }
        if (g_plan_only) {
            if (av_bprint_is_complete(&b))
                printf("plan 1\n%send\n", b.str);
            fflush(NULL);
            _exit(0);
        }
        if (late && av_bprint_is_complete(&b))
            ptv_plan_arm(late, b.str, live, held);
        av_bprint_finalize(&b, NULL);
    }
    if (g_bind_report_us > 0) {        /* 2.2 T-071: -bind_report ends here, before any output is opened */
        av_log(NULL, AV_LOG_INFO, "[PTV-REPORT] %s — nothing encoded (-bind_report)\n",
               pidp.on ? "end" : "the PID plan is off: no report");
        ret = 0;
        goto end;
    }

    /* per-rung: open the output, bound the interleave (sparse-sub smoothing),
     * apply file -metadata, write the header. */
    for (r = 0; r < n_rung; r++) {
        OptionGroup *g = &outs->groups[r];
        const char *out_url = g->arg;
        if (!(rung[r].ofmt->oformat->flags & AVFMT_NOFILE))
            if ((ret = avio_open(&rung[r].ofmt->pb, out_url, AVIO_FLAG_WRITE)) < 0) {
                av_log(NULL, AV_LOG_ERROR, "open output '%s': %s\n", out_url, av_err2str(ret)); goto end;
            }
        /* 2.0.0-pre9.4 (T-083): 200 → 50 ms. The interleaver waits this long for a stream that stopped (the
         * source just went away: audio ends with it, the hold fill starts seconds later) while holding every
         * other stream — the ~330 ms wire pause at an outage onset (T-077, ~1.5 s on the fleet), measured 331 →
         * 108 ms at 50 ms on sync_gap_20. The delivery gates (§7.5a/§7.5b) already align audio with video, so
         * the muxer gets each audio packet right after the video packet that releases it; the 200 ms was a bound
         * on waiting for sparse subtitles, which a smaller value only shortens. */
        rung[r].ofmt->max_interleave_delta = 50000;
        {   /* forwarded muxer opts (-mpegts_flags/-pat_period/-pcr_period/...) + file -metadata */
            AVDictionary *mopts = NULL; int mi;
            av_dict_copy(&mopts, g->format_opts, 0);
            if (pidp.ver == 2 && !strcmp(rung[r].ofmt->oformat->name, "mpegts")) {   /* 2.0.0 T-068 */
                AVDictionaryEntry *pe = av_dict_get(mopts, "mpegts_pmt_start_pid", NULL, 0);
                if (pe && !r)
                    av_log(NULL, AV_LOG_INFO, "[PTV-PID] PMT on pid %s (-mpegts_pmt_start_pid "
                           "overrides the v2 default %s)\n", pe->value, PTV_V2_PMT);
                av_dict_set(&mopts, "mpegts_pmt_start_pid", PTV_V2_PMT, AV_DICT_DONT_OVERWRITE);
            }
            for (mi = 0; mi < g->nb_opts; mi++) {
                char kv[256], *eq;            /* -metadata service_name=CineStar (file-level) */
                if (strcmp(g->opts[mi].key, "metadata")) continue;
                snprintf(kv, sizeof kv, "%s", g->opts[mi].val);
                if ((eq = strchr(kv, '='))) { *eq = 0; av_dict_set(&rung[r].ofmt->metadata, kv, eq + 1, 0); }
            }
            ret = avformat_write_header(rung[r].ofmt, &mopts);
            av_dict_free(&mopts);
        }
        if (ret < 0) { av_log(NULL, AV_LOG_ERROR, "write header (output %d): %s\n", r, av_err2str(ret)); goto end; }
        rung[r].hdr_written = 1;
        av_dump_format(rung[r].ofmt, r, out_url, 1);   /* ffmpeg-style "Output #r ..." */
    }

    net_input = is_net_url(inputs[0].url);
    live = mode < 0 ? net_input : mode;
    g_afs = live && !(getenv("PTV_AFS") && atoi(getenv("PTV_AFS")) == 0);   /* 2.4 T-643; on by default since 2.4.0-pre4 */
    g_src_watch = live && n_input == 1 && !multiview && !getenv("PTV_NO_HOLD");   /* 2.0.0-pre3 */
    g_src_hold_act = g_src_watch && !getenv("PTV_HOLD_OBSERVE");                 /* 2.0.0-pre4 */
    g_hold_render  = !getenv("PTV_NO_HOLD_RENDER");                             /* 2.0.0-pre9 */

    /* 0.9.18 M1: resolve ALL cushion/queue sizing in one place (env parses + genlock default +
     * deep-prime side-cars + per-track audio depth + deep-prime target). Writes the same g_*
     * globals as before — runtime consumers (BANK escalate/decay, adaptive GROW/SHRINK, the mv
     * compositor, stats/logs) still read them — and mirrors everything into g_cp. Must run
     * before the first consuming allocation below and before any thread starts. */
    resolve_cushions(&g_cp, live, multiview, out_fps, n_audio);

    /* queues: per-input video_q, one audio_q per transcoded track, per-rung frame_q + mux_q */
    for (k = 0; k < n_input; k++) {
        if ((ret = av_thread_message_queue_alloc(&inputs[k].video_q, g_cp.videoq_pkts, sizeof(AVPacket *))) < 0) goto end;
        av_thread_message_queue_set_free_func(inputs[k].video_q, free_pkt_msg);
    }
    for (k = 0; k < n_audio; k++) {
        /* per-track depth rule (§13 deep-prime + v0.9.14.2 bank-ceiling sizing) moved to
         * resolve_cushions() (0.9.18 M1) */
        if ((ret = av_thread_message_queue_alloc(&audio_q[k], g_cp.audioq_pkts, sizeof(AVPacket *))) < 0) goto end;
        av_thread_message_queue_set_free_func(audio_q[k], free_pkt_msg);
    }
    for (r = 0; r < n_rung; r++) {
        /* T-553: a follower rung (single input, rung follow) gets PTV_RF_SLACK more room than rung 0 — it takes each
         * picture after rung 0 did, so at rung 0's cap it must still hold the one rung 0 shows */
        if ((ret = av_thread_message_queue_alloc(&rung[r].frame_q, g_cp.frameq_cap +
                                                 (r > 0 && g_rung_follow && !multiview ? PTV_RF_SLACK : 0),
                                                 sizeof(AVFrame *))) < 0) goto end;
        av_thread_message_queue_set_free_func(rung[r].frame_q, free_frame_msg);
        if ((ret = av_thread_message_queue_alloc(&rung[r].mux_q, PTV_QDEPTH, sizeof(AVPacket *))) < 0) goto end;
        av_thread_message_queue_set_free_func(rung[r].mux_q, free_pkt_msg);
    }
    /* §7.5a delivery-alignment gate: default ON for LIVE, single-input AND (since v0.9.12.1)
     * multiview (PTV_NO_DELIVERY / PTV_NO_DELIVERY_MV revert). Offline always bypasses →
     * byte-identical. Every transcoded audio track fans into EVERY rung's gate, so size the
     * hold-FIFO backstop by the track count (a 2x2 mosaic = 4 AAC x ~47pkt/s x 3s cap ≈ 570 >
     * the 512 single-input default; FFMAX only raises, nodes are per-enqueue not preallocated;
     * an explicit PTV_DELIVERY_MAXQ still wins). */
    delivery_on = live && g_delivery && (!multiview || g_delivery_mv);
    if (delivery_on) {
        int maxq = g_cp.delivery_maxq, n_gated = 0, k2;
        for (k2 = 0; k2 < n_pass; k2++)
            n_gated += pass[k2].gated;
        if (!getenv("PTV_DELIVERY_MAXQ")) {
            maxq = FFMAX(maxq, n_audio * 50 *
                         (int)(g_cp.delivery_cap_us / 1000000 + g_cushion_max_ms / 1000 + 5));
            /* per gated track: ~50 pkt/s x (gate cap + bank ceiling + clump surge headroom) —
             * the same sizing the deep-preroll path applies, computed automatically (v0.9.14.1) */
            /* 2.0.0 T-101: copied AC-3/MP2 ride this gate too and were not counted. After a sender pause the
             * BURST rejoin keeps the pause as delay, so a copy waits that long here: 1024 slots overflowed at a
             * 20 s pause and ~51 s of AC-3 was dropped (silently). Room for 300 s per copied track; nodes are
             * allocated per enqueue, so this is only the backstop. */
            maxq += n_gated * 50 * 300;
        }
        for (r = 0; r < n_rung; r++)
            dlv_init(&rung[r].gate, rung[r].mux_q, g_cp.delivery_cap_us, maxq);
        /* §7.5b (1.0.1-pre12) symmetric gate: arm the EARLY-VIDEO hold, keyed on the audio
         * delivered high-water. Multiview too since task #48 (2026-07-19): the 2026-07-13
         * fleet loudnorm rollout (~3s one-pass analysis fill) made EVERY mv audio track
         * wall-late, so the §7.5a gate reads dlvhold=0 (nothing early to hold) and the grids'
         * wire carried video ~2-3s ahead of audio with labels intact — the exact single-input
         * pre12 class, and mv had no closing mechanism. Slots share ONE gate per rung;
         * 1.0.1-pre18 (g_perstream_wm): the hold keys on the SLOWEST currently-LIVE stream's
         * per-stream delivered watermark (dlv_a_hi_key) instead of the least-delayed
         * aggregate — a mixed rung (loudnorm AAC + AC-3 copy) aligns to its slowest track,
         * and a stream silent >2s is excluded so a single dead slot/track still cannot wedge
         * video (the 6s audio-death escape keeps needing ALL tracks silent). Armed only when the
         * run HAS gated audio to key on (a transcoded track or dense copied AC-3/MP2): a
         * no-audio channel must not pay the audio-death escape timeout at birth.
         * PTV_NO_VDELIVERY=1 reverts. */
        if (g_vdelivery) {
            int have_gated_audio = n_audio > 0, gp;
            for (gp = 0; gp < n_pass && !have_gated_audio; gp++)
                if (pass[gp].gated) have_gated_audio = 1;
            if (!have_gated_audio)
                av_log(NULL, AV_LOG_INFO,
                       "[PTV-VDLV] no gated audio on this channel — early-video hold disabled\n");
            else
                for (r = 0; r < n_rung; r++) {
                    dlv_video_cfg(&rung[r].gate, PTV_VDLV_BAND_US, g_cp.vdlv_cap_us, g_cp.vdlv_maxq);
                    /* mv: flow at birth (audio anchors at first DISPLAY, so the §7.5a FIFO
                     * is legitimately empty at the first video packet — see ptvencoder.h) */
                    rung[r].gate.v_birth_flow = multiview;
                }
        }
    }
    /* 0.9.18 M3: register the per-rung gates + master tick with the escalation runtime —
     * cushion_escalate() is now the single writer of every gate->cap_us rewrite. Before any
     * thread starts; NULL gates when delivery is off, so the BANK arms skip them exactly as
     * the demux-side d->gate wiring below does. */
    g_curt.n_gate = n_rung;
    for (r = 0; r < n_rung; r++)
        g_curt.gate[r] = delivery_on ? &rung[r].gate : NULL;
    g_curt.tick_dur_us = av_rescale(1000000, out_fps.den, out_fps.num);

    /* per-input decode side. single-input: inputs[0].dc already holds the graph
     * (fg/fsrc/fsink/filtering) + feeds the rung frame_q inline. multiview: each
     * decode stages into hold; the compositor owns the graph + frame_q fan. */
    for (k = 0; k < n_input; k++) {
        DecodeCtx *d = &inputs[k].dc;
        d->in = &inputs[k];                              /* 2.0.2 T-386 */
        d->video_q = inputs[k].video_q; d->vdec = inputs[k].vdec; d->ist_tb = inputs[k].ist_tb;
        d->hc_last_pts = AV_NOPTS_VALUE;   /* 2.0.0 T-324 */
        d->h0 = &inputs[k].h0; d->h0_lock = &inputs[k].h0_lock; d->live = live;
        if (multiview) { d->hold = &inputs[k].hold; d->filtering = 0; d->n_rung = 0; }
        else { d->n_rung = n_rung; for (r = 0; r < n_rung; r++) d->frame_q[r] = rung[r].frame_q; }
        /* §13 deep startup cushion — target derivation moved to resolve_cushions() (0.9.18 M1) */
        d->deep_prime_packets = g_cp.deep_prime_pkts;
        d->hb_slot = k;                            /* 1.0.1-pre21: heartbeat slot key */
        d->vq_shed_req = &inputs[k].vq_shed_req;   /* 1.0.1-pre8 (a): head-GOP shed request slot */
        /* rr10 review fix (D1): the catch-up governor's INPUT-rate currency — measured
         * arrival pps (demux publishes) + the declared header rate.
         * Prefer avg_frame_rate. CAUTION (pre13 semantics): declared is now the TRUST
         * FLOOR (govern only when measured >= declared), so an OVERSTATED declared is a
         * standing trust veto — r_frame_rate's FIELD rate (2x packets, when
         * avg_frame_rate is missing on interlaced) silently disables governance on such
         * channels (DIAG shows gpps=M/D gov=0 with M ~= D/2). Fail-open = safe. */
        d->vin_pps = &inputs[k].da.vin_pps;
        d->vin_pps_wall = &inputs[k].da.vin_pps_wall;   /* pre13: publish-freshness gate */
        d->gov_gpps  = &inputs[k].gov_gpps;   /* pre16: per-input governor telemetry (mv DIAG + */
        d->gov_decl  = &inputs[k].gov_decl;   /* corrector feed; globals stay the input-0 alias) */
        d->gov_on    = &inputs[k].gov_on;
        d->shed_wall = &inputs[k].shed_wall;  /* pre16: per-input self-shed stamp (row 14) */
        d->shed_cnt  = &inputs[k].shed_cnt;
        {
            AVRational ifr = inputs[k].vist && inputs[k].vist->avg_frame_rate.num
                           ? inputs[k].vist->avg_frame_rate
                           : inputs[k].vist ? inputs[k].vist->r_frame_rate : (AVRational){0, 0};
            d->in_pps_decl = (ifr.num > 0 && ifr.den > 0) ? (ifr.num + ifr.den - 1) / ifr.den : 0;
        }
    }

    g_genlock_ok = (live && !multiview);             /* v0.9.0: genlock applies to single-input live only */

    if (multiview) {                                 /* compositor = the video house clock */
        comp.inputs = inputs; comp.n_input = n_input; comp.fg = fg; comp.n_rung = n_rung;
        comp.tick_dur_us = av_rescale(1000000, out_fps.den, out_fps.num);
        comp.out_fps = out_fps;                      /* v0.9.12 MV-EXACTTICK: exact measurement axis */
        comp.gate0 = delivery_on ? &rung[0].gate : NULL;   /* v0.9.13: dlvhold=/dlvforced= in the mv stats line */
        comp.live = live;
        /* stale cell -> bars after -freeze_max (2.0.2 T-385 row 16: was a fixed 5 s, -freeze_max ignored on a mosaic; the
         * default is the same 5 s; -freeze_max inf = 0 = the cell keeps its last picture, as on a single input) */
        comp.slate_after_us = live ? g_freeze_max_us : 0;
        for (k = 0; k < n_input; k++) comp.fsrc[k] = fsrc[k];
        for (r = 0; r < n_rung; r++) { comp.fsink[r] = vsink[r]; comp.frame_q[r] = rung[r].frame_q; }
    }

    /* per-rung output side */
    for (r = 0; r < n_rung; r++) {
        VideoCtx *vc = &rung[r].vc;
        vc->frame_q = rung[r].frame_q; vc->mux_q = rung[r].mux_q; vc->venc = rung[r].venc;
        if (n_input == 1)
            vc->framedrop_src = &inputs[0].dc.framedrop[r];
        vc->gate = delivery_on ? &rung[r].gate : NULL;   /* §7.5a: this rung's delivery-alignment FIFO */
        vc->out_tb = filtering ? av_buffersink_get_time_base(vsink[r]) : inputs[0].ist_tb;
        vc->tick_dur_us = av_rescale(1000000, out_fps.den, out_fps.num);
        vc->out_fps = out_fps;                       /* EXACTTICK: exact rational for content-index stamping */
        /* 2.1 T-413: a source faster than the house starts with its probed period (content_index()'s decision line;
         * the learner replaces it after 2 s of content) — the first ticks already show the picture at the tick */
        if (!multiview && vist && vist->avg_frame_rate.num > 0 && av_cmp_q(vist->avg_frame_rate, out_fps) > 0)
            vc->src_per_us = av_rescale(1000000, vist->avg_frame_rate.den, vist->avg_frame_rate.num);
        vc->live = live; vc->passthrough = multiview;
        vc->h0 = &inputs[0].h0; vc->h0_lock = &inputs[0].h0_lock;
        vc->house_skew = &inputs[0].house_skew;
        vc->est = &inputs[0].est;                /* R4: rate sensor rides input 0's clock, like h0/house_skew */
        vc->hr  = &house_rate;                   /* R4: house-rate actuation state, shared by the rung set */
        vc->vring = (!multiview && r == 0) ? &inputs[0].vring : NULL;  /* single-input: master rung feeds the A/V probe ring (multiview: compositor does) */
        vc->is_master = (r == 0);
        vc->rung = r;
        vc->rf = (g_rung_follow && live && !multiview && n_rung > 1) ? &g_rf : NULL;   /* 2.2.2 T-498 */
        vc->hold_pic = multiview ? NULL : &g_hold_pic[r];   /* 2.0.0-pre9: rendered hold pictures (T-078/T-079) */
        if (!multiview && r == 0) {              /* 2.0.0-pre6: the master fills these while input 0 holds */
            int t;
            vc->hold_da = &inputs[0].da;
            for (t = 0; t < n_audio; t++)
                if (audio_q[t]) vc->hold_aq[vc->n_hold_aq++] = audio_q[t];
        }
        vc->dbg_video_q = inputs[0].video_q; vc->dbg_dec_frames = &inputs[0].dc.dec_frames; vc->dbg_vcorrupt = &inputs[0].dc.vcorrupt;
        vc->dbg_vdrop = &inputs[0].da.vdrop; vc->dbg_pcorrupt = &inputs[0].da.vcorrupt;   /* stats: demux video_q drops + corrupt-pkt */
        vc->dbg_disc_resid = &inputs[0].da.disc_resid_us;   /* 0.9.18.7: hsres= (LAYERA erase-residue ledger) */
        rung[r].ma.ofmt = rung[r].ofmt; rung[r].ma.mux_q = rung[r].mux_q;
        rung[r].ma.is_master = (r == 0);                        /* Φ1′: wire-DTS sensor on rung 0 only */
        rung[r].ma.rung = r;                                    /* pre14: g_mux_sent_wc slot (wire watermark) */
        rung[r].ma.pass = pass; rung[r].ma.n_pass = n_pass;     /* 2.2.1 T-493: copied tracks follow the source's PMT */
        rung[r].ma.n_producers = 1 + n_audio + n_copy_inputs + n_cc;   /* video out + N audio + per-input copy fan + one CC emitter per extraction */
    }
    for (k = 0; k < n_cc; k++) {                 /* one emitter per extraction */
        int in = cc_slot[k];
        /* The stamping domain. Every rung shares out_tb/out_fps/tick_dur_us (one cadence for
         * the whole ladder), so those come from rung 0 either way; only h0 is per-slot. On
         * single-input that is input 0 = exactly what the rungs use, so the result is
         * unchanged. On multiview it is THIS SLOT's h0 — the same anchor its audio rides
         * (as[].h0), which is what puts a slot's captions on its own dialogue rather than on
         * whichever input happens to lead the mosaic. */
        cc[k].clk            = rung[0].vc;       /* copy the cadence fields... */
        cc[k].clk.h0         = &inputs[in].h0;   /* ...then re-point the anchor at this slot */
        cc[k].clk.h0_lock    = &inputs[in].h0_lock;
        cc[k].vring          = n_input > 1 && g_mv_ccvmap ? &inputs[in].vring : NULL;   /* 2.0.2 T-396 */
        cc[k].vc             = &cc[k].clk;
        cc[k].q              = cc_q[k];
        cc[k].n_out          = n_rung;
        for (r = 0; r < n_rung; r++) cc[k].mux_q[r] = rung[r].mux_q;
        inputs[in].dc.cc.q  = cc_q[k];           /* decode-thread tap -> this slot's emitter */
        inputs[in].dc.cc.on = 1;
    }
    /* Strip A53 side data on EVERY input, including ones -cc_slots excluded. xstack/hstack
     * allocate a fresh frame and drop side data, but overlay-type filters forward the main
     * frame intact — so an excluded slot's raw 608 could otherwise reach h264_nvenc (a53cc
     * defaults ON) and be re-injected as SEI on the composite, source-timeline-stamped,
     * alongside the teletext tracks. An unarmed tap has no decoder and does nothing else. */
    if (cc_on)
        for (k = 0; k < n_input; k++)
            if (!inputs[k].dc.cc.on) inputs[k].dc.cc.strip = 1;
    for (k = 0; k < n_audio; k++) {              /* per-track audio: source from its input's clock */
        as[k].audio_q = audio_q[k];
        as[k].h0 = &inputs[asrc_in[k]].h0; as[k].h0_lock = &inputs[asrc_in[k]].h0_lock;
        as[k].house_skew = &inputs[asrc_in[k]].house_skew;
        as[k].tl_lag     = n_input > 1 ? &inputs[asrc_in[k]].tl_lag_us : NULL;     /* 2.1 T-409 */
        as[k].tl_nlag    = n_input > 1 ? &inputs[asrc_in[k]].tl_nlag_us : NULL;
        as[k].tl_at      = n_input > 1 ? &inputs[asrc_in[k]].tl_at_us : NULL;
        as[k].tl_ahead   = n_input > 1 ? &inputs[asrc_in[k]].tl_ahead_us : NULL;
        as[k].tl_alim    = n_input > 1 ? &inputs[asrc_in[k]].tl_alim_us : NULL;
        as[k].tl_skip    = n_input > 1 ? &inputs[asrc_in[k]].tl_skip_us : NULL;
        as[k].tl_map     = n_input > 1 ? &inputs[asrc_in[k]].tl_map : NULL;   /* 2.4 T-643 */
        if (n_input > 1)
            atomic_store_explicit(&inputs[asrc_in[k]].tl_at_us, INT64_MAX, memory_order_relaxed);
        as[k].house_lag_true = (n_input > 1) ? &inputs[asrc_in[k]].house_lag_true : NULL;  /* multiview: true lag; single: NULL→house_skew */
        as[k].vring = &inputs[asrc_in[k]].vring;         /* A/V probe: pair this track's audio against its input's video ring */
        as[k].multiview = (n_input > 1);                 /* multiview-only: enable deterministic audio-follow */
        as[k].dbg_k = k; as[k].dbg_in = asrc_in[k]; as[k].dbg_first_out = AV_NOPTS_VALUE;
        as[k].glue_raw_last_us = AV_NOPTS_VALUE;         /* [PTV-AGLUE] no continuity reference yet */
        as[k].corr_epoch    = &inputs[asrc_in[k]].house_disturb;       /* pre14: corrector event feeds (its input slot) */
        as[k].shed_wall = &inputs[asrc_in[k]].shed_wall;   /* pre16: per-input self-shed window (AGLUE notes + */
        as[k].shed_cnt  = &inputs[asrc_in[k]].shed_cnt;    /* corrector quiet) — slot B never smears slot A */
        as[k].gov_on    = &inputs[asrc_in[k]].gov_on;      /* pre16: this track's OWN input's governor flag */
        as[k].v_arrive_wc = &inputs[asrc_in[k]].v_arrive_wc;  /* pre17: §3 per-input liveness — the corrector
                                                               * reads THIS input's arrival watermark */
        as[k].acomp_exp_us = AV_NOPTS_VALUE;             /* [PTV-ACOMP] no expected-pts reference yet */
        as[k].tick_dur_us = av_rescale(1000000, out_fps.den, out_fps.num);  /* 1.0.1: house tick = the PLL's vlag quantum (one house clock for all slots) */
        for (r = 0; r < n_rung; r++) {
            as[k].mux_q[r] = rung[r].mux_q;
            as[k].gate[r]  = delivery_on ? &rung[r].gate : NULL;   /* §7.5a: hold transcoded audio for the video front */
        }
    }
    for (kk = 0; kk < n_input; kk++) {           /* per-input demux args (pass/n_pass set in copy loop) */
        DemuxArgs *d = &inputs[kk].da;
        d->in = &inputs[kk];                            /* 2.0.2 T-386 */
        d->ifmt = inputs[kk].ifmt; d->video_q = inputs[kk].video_q;
        d->vstream = inputs[kk].vstream; d->drop = is_net_url(inputs[kk].url); d->n_out = n_rung;
        d->h0 = &inputs[kk].h0; d->h0_lock = &inputs[kk].h0_lock; d->house_skew = &inputs[kk].house_skew;
        d->disturb_epoch = &inputs[kk].house_disturb;   /* B3: discont absorber arms the PLL mid-run re-acquire */
        d->est = &inputs[kk].est;                       /* R4: this input's rate sensor (demux thread feeds it) */
        d->wrap_off = inputs[kk].wrap_off; d->wrap_last = inputs[kk].wrap_last;
        d->wrap_wall_last = inputs[kk].wrap_wall_last; d->video_fwd_us = 0;
        d->ts_outl = inputs[kk].ts_outl;                /* 2.0.0-pre9.2 (T-080 B) */
        d->edit_us = inputs[kk].edit_us;                /* pre9 sensor: per-stream label-edit ledger */
        d->rsync_slot = kk;                             /* pre16: EVERY input publishes its ledgers to g_rsx,
                                                         * video keyed by this slot (was single-input-only) */
        d->shed_wall = &inputs[kk].shed_wall;           /* pre16: per-input self-shed stamp */
        d->shed_cnt  = &inputs[kk].shed_cnt;
        d->v_arrive_wc = &inputs[kk].v_arrive_wc;       /* pre17: per-input arrival watermark (corrector §3) */
        /* pre17 R1: mv live net inputs reopen-retry on read error (single-input keeps
         * EOF = channel end, supervisor-owned; file inputs keep EOF = media end). */
        d->url       = inputs[kk].url;
        d->reopen    = live && is_net_url(inputs[kk].url) &&                     /* 2.0.0-pre5: single input too */
                       (multiview || !getenv("PTV_NO_REOPEN"));
        d->single    = !multiview;
        d->mv_vring  = multiview ? &inputs[kk].vring : NULL;   /* 2.0.0 T-342 */
        d->ifmt_home = &inputs[kk].ifmt;
        d->vq_shed_req = &inputs[kk].vq_shed_req;       /* 1.0.1-pre8 (a): overflow -> request head-GOP shed */
        d->autobank = g_autobank && !multiview && live && is_net_url(inputs[kk].url);   /* v0.9.14: single-input live only */
        for (r = 0; r < n_rung; r++) {
            d->mux_q[r] = rung[r].mux_q;
            d->gate[r]  = delivery_on ? &rung[r].gate : NULL;   /* §7.5a: dense copied audio rides the gate */
        }
        d->vcodec  = d->vstream >= 0 && inputs[kk].vdec ? inputs[kk].vdec->codec_id : 0;   /* 2.4.3 T-710: what the decoders run, */
        d->n_audio = 0;                                 /* also when the source is gone before the first packet and back in another codec */
        d->aplan   = d->aplan_fb = 0;
        for (k = 0; k < n_audio; k++)
            if (asrc_in[k] == kk) {
                d->audio_q[d->n_audio] = audio_q[k]; d->astream[d->n_audio] = asrc[k];
                d->acodec[d->n_audio] = asrc[k] >= 0 && as[k].dec && avcodec_find_decoder(d->ifmt->streams[asrc[k]]->codecpar->codec_id) ?
                                        as[k].dec->codec_id : 0;   /* (no decoder for it: a placeholder's) */
                av_strlcpy(d->abind[d->n_audio], as[k].bind_spec, sizeof d->abind[0]);   /* 2.0.2 T-386 */
                /* (a mosaic slot with one sound takes the one its -map picks, whatever its language: its label is the slot's) */
                if (aplan[k] >= 0 && aplan_map[k] && (!multiview || plan_sibling(k, n_audio, asrc_in, aplan_map)) &&
                    ptv_bind_ident(inputs[kk].plan, kk, aplan[k], d->aplan_lang[d->n_audio],
                                                    &d->aplan_role[d->n_audio]) >= 0) {   /* 2.4.1 T-554 */
                    d->aplan |= 1u << d->n_audio;
                    d->aplan_pid[d->n_audio] = inputs[kk].plan->streams[aplan[k]]->id;
                    d->aplan_map[d->n_audio] = aplan_map[k];
                }
                d->aglobal[d->n_audio] = k;   /* pre15: global track index — keys the per-track
                                               * published atomics (pad ledger, decode watermark, fill) */
                d->n_audio++;
            }
    }

    /* pre9 sensor track count / pre16 mv port: wired for BOTH modes now — the compositor
     * publishes per-slot video lineage, so mv lipsync= is real per-(slot,track) data, not
     * garbage. a_in[] is the track→slot map the shared stats builder keys the video term by
     * (identically 0 on single input); plain ints, set before any thread spawns. */
    g_rsx.n_a  = n_audio;
    for (k = 0; k < n_audio; k++)
        g_rsx.a_in[k] = asrc_in[k];
    if (multiview && g_rsync_sense && n_audio > 0) {
        /* startup track→slot map (mv only — trivial on single input, whose log stays
         * byte-identical to pre15): makes the always-on per-slot lipsync= self-describing. */
        char tm[16 + PTV_MAX_AUDIO * 12];
        int  tn = snprintf(tm, sizeof tm, "[PTV-RSYNC] tracks:");
        for (k = 0; k < n_audio && tn > 0 && tn < (int)sizeof tm - 12; k++)
            tn += snprintf(tm + tn, sizeof tm - tn, " a%d→in%d", k, asrc_in[k]);
        av_log(NULL, AV_LOG_INFO, "%s\n", tm);
    }

    if (!multiview)
        g_t_setup_us = av_gettime_relative();   /* 2.0.0 [PTV-START]: decoders, GPU, filters, encoders, muxers ready */
    av_log(NULL, AV_LOG_INFO,
        "ptvencoder: %s %d input(s) %d rung(s)  house %d/%d fps (%s)  v:%s->enc  a:%s  in:%s  pull-pipeline\n",
        multiview ? "MULTIVIEW" : "single", n_input, n_rung, out_fps.num, out_fps.den,
        live ? "live" : "offline", vdecoder ? vdecoder->name : "standby",
        have_audio ? "aac" : "none", net_input ? "net(drop)" : "file(block)");
    for (r = 0; r < n_rung; r++)
        av_log(NULL, AV_LOG_INFO, "  rung%d: %dx%d -> %s [%s]\n",
               r, rung[r].fw, rung[r].fh, outs->groups[r].arg, rung[r].ofmt->oformat->name);

    /* 2.4 T-643: which tracks run the audio frame sync. A mosaic slot's tracks share its lag and its steps: all of them or
     * none */
    for (k = 0; k < n_audio; k++)
        as[k].afs = g_afs && as[k].use_fg && as[k].afg && as[k].afsrc && as[k].fg_in_rate == as[k].out_rate;
    for (k = 0; g_afs && k < n_audio; k++) {
        int j;
        for (j = 0; j < n_audio && (as[j].afs || (multiview ? asrc_in[j] != asrc_in[k] : j != k)); j++)
            ;                                       /* the first track that keeps this one from it */
        if (j == k)
            av_log(NULL, AV_LOG_WARNING, "[PTV-AFS] a%d(in%d) cannot use the audio frame sync (%s) — %s on the classic "
                   "path\n", k, asrc_in[k], as[k].use_fg ? "its filter graph is not at the output rate" :
                   "it has no audio filter graph", multiview ? "all tracks of this slot stay" : "this track stays");
        if (j == n_audio && multiview && !inputs[asrc_in[k]].tl_map.on) {
            if ((ret = AVERROR(pthread_mutex_init(&inputs[asrc_in[k]].tl_map.lock, NULL))) < 0) goto end;
            inputs[asrc_in[k]].tl_map.on = 1;
        }
    }
    for (k = 0; k < n_audio; k++) {
        as[k].afs &= !multiview || inputs[asrc_in[k]].tl_map.on;
        g_rsx.afs_on[k] = as[k].afs;
        if (as[k].afs && (ret = afs_init(&as[k])) < 0) goto end;
    }

    if (g_standby_start) {      /* 2.4.1 T-506: the run begins as a hold — the bars are its picture from the first tick */
        int64_t nw = av_gettime_relative();
        if ((ret = ptv_hold_standby(&inputs[0].dc, g_sb_w, g_sb_h, g_sb_sar, inputs[0].geom_fmt,
                                    av_rescale(1000000, out_fps.den, out_fps.num))) < 0) goto end;
        atomic_store_explicit(&g_src_hold_start, nw, memory_order_relaxed);
        atomic_store_explicit(&g_src_state, 1, memory_order_relaxed);
        atomic_store_explicit(&g_standby, 1, memory_order_release);
    }

    /* spawn: N mux + N output + N watchdog + (per input) decode + demux + 1 audio
     * per track + (multiview) 1 compositor. */
    for (r = 0; r < n_rung; r++) {
        int pe = pthread_create(&rung[r].th_mux, NULL, mux_thread, &rung[r].ma);
        if (pe) { ret = AVERROR(pe); aborted = 1; goto shutdown; }
        rung[r].started_mux = 1;
    }
    for (r = 0; r < n_rung; r++) {
        int pe = pthread_create(&rung[r].th_output, NULL, output_thread, &rung[r].vc);
        if (pe) { ret = AVERROR(pe); aborted = 1; goto shutdown; }
        rung[r].started_output = 1;
    }
    for (r = 0; r < n_rung; r++)
        if (!pthread_create(&rung[r].th_wd, NULL, watchdog_thread, &rung[r].vc)) rung[r].started_wd = 1;
    for (k = 0; k < n_cc; k++) {                 /* BEFORE the decode threads: on a create
                                                  * failure the tap is disarmed with nothing
                                                  * yet pushing into the queue (no race) */
        if (!pthread_create(&th_cc[k], NULL, cc_thread, &cc[k])) { started_cc[k] = 1; continue; }
        av_log(NULL, AV_LOG_WARNING,
               "[PTV-CC] emitter thread create failed for input %d — no CC output from that "
               "input (the other extractions are unaffected)\n", cc_slot[k]);
        inputs[cc_slot[k]].dc.cc.on = 0;
        av_thread_message_queue_set_err_send(cc_q[k], AVERROR_EOF);
        /* this emitter's producer slot is retired by hand, or every muxer would wait for an
         * EOF marker that no thread will ever send */
        for (r = 0; r < n_rung; r++) { AVPacket *eof = NULL; av_thread_message_queue_send(rung[r].mux_q, &eof, 0); }
    }
    if (multiview) {                             /* AFTER the CC emitters: the compositor's
                                                  * stats line reads dc.cc.on, which the
                                                  * create-failure path above clears */
        int pe = pthread_create(&th_compositor, NULL, compositor_thread, &comp);
        if (pe) { ret = AVERROR(pe); aborted = 1; goto shutdown; }
        started_compositor = 1;
    }
    {   /* the stats line's cc= is meaningful only while at least one extraction is alive */
        int alive = 0;
        for (k = 0; k < n_cc; k++) alive += started_cc[k];
        if (cc_on && !alive) g_cc_on = 0;
    }
    for (k = 0; k < n_input; k++) {
        int pe = pthread_create(&inputs[k].th_decode, NULL, decode_thread, &inputs[k].dc);
        if (pe) { ret = AVERROR(pe); aborted = 1; goto shutdown; }
        inputs[k].started_decode = 1;
    }
    for (k = 0; k < n_audio; k++) {
        if (as[k].afs) {
            int pe = pthread_create(&th_afs[k], NULL, afs_reader_thread, &as[k]);
            if (pe) { ret = AVERROR(pe); aborted = 1; goto shutdown; }
            started_afs[k] = 1;
        }
        if (!pthread_create(&th_audio[k], NULL, audio_thread, &as[k])) started_audio[k] = 1;
        else if (started_afs[k]) {                  /* the reader sends this track's mux EOF */
            av_log(NULL, AV_LOG_WARNING, "audio thread %d create failed\n", k);
            av_thread_message_queue_set_err_send(as[k].audio_q, AVERROR_EOF);   /* no consumer: unblock demux */
            afs_eof(&as[k]);
        } else {
            av_thread_message_queue_set_err_send(as[k].audio_q, AVERROR_EOF);                                      /* this track produces nothing: send its mux EOF */
            av_log(NULL, AV_LOG_WARNING, "audio thread %d create failed\n", k);
            for (r = 0; r < n_rung; r++) { AVPacket *eof = NULL; av_thread_message_queue_send(rung[r].mux_q, &eof, 0); }
        }
    }
    for (k = 0; k < n_input; k++) {
        int pe = pthread_create(&inputs[k].th_demux, NULL, demux_thread, &inputs[k].da);
        if (pe) {                                   /* couldn't start this demux: EOF its consumers */
            av_thread_message_queue_set_err_recv(inputs[k].video_q, AVERROR_EOF);
            { int t; for (t = 0; t < inputs[k].da.n_audio; t++) av_thread_message_queue_set_err_recv(inputs[k].da.audio_q[t], AVERROR_EOF); }
            for (r = 0; inputs[k].da.n_pass > 0 && r < n_rung; r++) { AVPacket *eof = NULL; av_thread_message_queue_send(rung[r].mux_q, &eof, 0); }
            ret = AVERROR(pe);
        } else inputs[k].started_demux = 1;
    }
    for (k = 0; k < n_input; k++) if (inputs[k].started_demux) pthread_join(inputs[k].th_demux, NULL);

shutdown:
    if (aborted) {                                  /* force the pipeline to unwind: release ANY
                                                     * thread blocked in send OR recv on any queue */
        for (k = 0; k < n_input; k++) if (inputs[k].video_q) {
            av_thread_message_queue_set_err_send(inputs[k].video_q, AVERROR_EOF);
            av_thread_message_queue_set_err_recv(inputs[k].video_q, AVERROR_EOF);
        }
        for (k = 0; k < n_audio; k++) if (audio_q[k]) {
            av_thread_message_queue_set_err_send(audio_q[k], AVERROR_EOF);
            av_thread_message_queue_set_err_recv(audio_q[k], AVERROR_EOF);
        }
        for (k = 0; k < n_cc; k++) if (cc_q[k]) {
            av_thread_message_queue_set_err_send(cc_q[k], AVERROR_EOF);
            av_thread_message_queue_set_err_recv(cc_q[k], AVERROR_EOF);
        }
        for (r = 0; r < n_rung; r++) {
            rung[r].vc.output_done = 1;             /* stop the watchdog */
            if (rung[r].frame_q) {
                av_thread_message_queue_set_err_send(rung[r].frame_q, AVERROR_EOF);
                av_thread_message_queue_set_err_recv(rung[r].frame_q, AVERROR_EOF);
            }
            if (rung[r].mux_q) {
                av_thread_message_queue_set_err_send(rung[r].mux_q, AVERROR_EOF);
                av_thread_message_queue_set_err_recv(rung[r].mux_q, AVERROR_EOF);
            }
        }
    }
    for (k = 0; k < n_input; k++) if (inputs[k].started_decode) pthread_join(inputs[k].th_decode, NULL);
    for (k = 0; k < n_cc; k++)                   /* each decode thread EOF'd its own cc_q at exit */
        if (started_cc[k]) pthread_join(th_cc[k], NULL);
    if (started_compositor) pthread_join(th_compositor, NULL);
    for (r = 0; r < n_rung; r++) if (rung[r].started_output) pthread_join(rung[r].th_output, NULL);
    if (g_afs)
        afs_anchor_end();                        /* 2.4 T-643: the audio readers drain to the last house position */
    for (k = 0; k < n_audio; k++) if (started_audio[k]) pthread_join(th_audio[k], NULL);
    for (k = 0; k < n_audio; k++) if (started_afs[k]) pthread_join(th_afs[k], NULL);
    for (r = 0; r < n_rung; r++) if (rung[r].started_wd) pthread_join(rung[r].th_wd, NULL);
    for (r = 0; r < n_rung; r++) if (rung[r].started_mux) {
        if (!ret && rung[r].ma.err < 0) ret = rung[r].ma.err;
        pthread_join(rung[r].th_mux, NULL);
    }

    {
        int64_t dec_sum = 0, vpkt = 0, ppkt = 0;
        int64_t m_emit = multiview ? comp.emitted : rung[0].vc.emitted;
        int64_t m_dup  = multiview ? comp.dup     : rung[0].vc.dup;
        for (k = 0; k < n_input; k++) { dec_sum += inputs[k].dc.dec_frames; vpkt += inputs[k].da.vpkt; ppkt += inputs[k].da.ppkt; }
        av_log(NULL, AV_LOG_INFO,
            "ptvencoder: done — %d input(s) %d rung(s); video dec %"PRId64" out %"PRId64
            " (dup %"PRId64")  demux v:%"PRId64" p:%"PRId64"%s\n",
            n_input, n_rung, dec_sum, m_emit, m_dup, vpkt, ppkt, have_audio ? "" : "  [no audio]");
    }
    if (have_audio) {
        int64_t ain = 0, aout = 0, apkt = 0;
        for (k = 0; k < n_audio; k++) { ain += as[k].in_frames; aout += as[k].out_frames; }
        for (k = 0; k < n_input; k++) apkt += inputs[k].da.apkt;
        av_log(NULL, AV_LOG_INFO, "ptvencoder: audio %d track(s), in %"PRId64" frames, out %"PRId64" aac (demux a:%"PRId64")\n",
               n_audio, ain, aout, apkt);
    }
    if (ret > 0) ret = 0;

end:
    for (r = 0; r < n_rung; r++) {
        if (rung[r].hdr_written) av_write_trailer(rung[r].ofmt);
        if (rung[r].ofmt && !(rung[r].ofmt->oformat->flags & AVFMT_NOFILE) && rung[r].ofmt->pb)
            avio_closep(&rung[r].ofmt->pb);
    }
    for (k = 0; k < n_audio; k++) av_thread_message_queue_free(&audio_q[k]);
    for (k = 0; k < n_pass; k++) {                                /* 2.0.0-pre6 */
        int j;
        av_packet_free(&pass[k].sil);
        for (j = 0; j < pass[k].npark; j++) av_packet_free(&pass[k].park[j]);
        for (j = 0; j < pass[k].nvwait; j++) av_packet_free(&pass[k].vwait[j]);   /* 2.0.0 T-100 */
    }
    for (k = 0; k < n_cc; k++)                   /* the free func releases any queued ASS lines */
        av_thread_message_queue_free(&cc_q[k]);
    for (k = 0; k < n_cc; k++) avcodec_free_context(&cc[k].enc);
    for (r = 0; r < n_rung; r++) {
        dlv_destroy(&rung[r].gate);              /* §7.5a: free any held packets + the gate's mutex/cond */
        av_thread_message_queue_free(&rung[r].frame_q);
        av_thread_message_queue_free(&rung[r].mux_q);
        avcodec_free_context(&rung[r].venc);
        av_buffer_unref(&rung[r].fhwfr);
        if (rung[r].ofmt) avformat_free_context(rung[r].ofmt);
    }
    for (k = 0; k < n_audio; k++) {
        if (as[k].swr)  swr_free(&as[k].swr);
        swr_free(&as[k].cv_swr);
        av_channel_layout_uninit(&as[k].cv_chl);
        if (as[k].fifo) av_audio_fifo_free(as[k].fifo);
        if (as[k].af_fifo) av_audio_fifo_free(as[k].af_fifo);   /* 2.1 T-420 */
        avfilter_graph_free(&as[k].afg);
        afs_free(&as[k]);
        av_freep(&as[k].rl_wav);
        for (r = 0; r < n_rung; r++)             /* shared encoders are aliased: free once */
            if (as[k].enc_owner[r] == r) avcodec_free_context(&as[k].enc[r]);
        avcodec_free_context(&as[k].dec);
        avcodec_parameters_free(&as[k].ist_par);   /* pre17 R1: owned copy */
    }
    avfilter_graph_free(&fg);
    for (k = 0; k < n_input; k++) {
        avfilter_graph_free(&inputs[k].dc.fg);       /* single-input graph (multiview: NULL) */
        avcodec_free_context(&inputs[k].dc.cc.dec);  /* -cc_extract (NULL when off) */
        av_freep(&inputs[k].dc.cc.pend_ass);         /* a caption still inside the debounce */
        av_freep(&inputs[k].dc.cc.erase_ass);        /* a clear still inside the min-display hold */
        cc_block_reset(&inputs[k].dc.cc);            /* -cc_style block: the assembly */
        av_freep(&inputs[k].dc.cc.blk_pfx);
        avcodec_free_context(&inputs[k].vdec);
        av_thread_message_queue_free(&inputs[k].video_q);
        av_thread_message_queue_free(&inputs[k].hold.q);
        av_freep(&inputs[k].wrap_off);
        av_freep(&inputs[k].wrap_last);
        av_freep(&inputs[k].wrap_wall_last);
        av_freep(&inputs[k].ts_outl);
        av_freep(&inputs[k].edit_us);
        av_dict_free(&inputs[k].da.reopen_opts);   /* pre17 R1 */
        if (inputs[k].ifmt) avformat_close_input(&inputs[k].ifmt);
        pthread_mutex_destroy(&inputs[k].h0_lock);
        pthread_mutex_destroy(&inputs[k].hold.lock);
        pthread_mutex_destroy(&inputs[k].vring.lock);
        if (inputs[k].tl_map.on)
            pthread_mutex_destroy(&inputs[k].tl_map.lock);
    }
    avformat_free_context(g_plan_fmt);
    for (k = 0; multiview && k < n_input && k < PTV_MAX_INPUT; k++)
        avformat_free_context(inputs[k].plan);
    av_buffer_unref(&hw_device);
    cuda_dev_join();                                     /* 2.2 T-435: made but not taken (no CUDA filter, early exit) */
    av_buffer_unref(&g_cudadev.dev);
    return ret;
}

/* ---- ffmpeg-style command parsing (reuses cmdutils split_commandline) ----
 * We only name the STRUCTURAL options; unknown encoder/mux options (-preset,
 * -rc, -mpegts_flags, -pat_period, ...) fall through to opt_default and land in
 * each group's codec_opts/format_opts dicts, forwarded verbatim to libav. A few
 * ffmpeg-CLI-only opts are listed as recognized/no-op so real commands parse. */
static const OptionGroupDef ptv_groups[] = {
    { "output url", NULL, OPT_OUTPUT },   /* no separator: ended by a bare URL; must be first */
    { "input url",  "i",  OPT_INPUT  },
};

static const OptionDef ptv_options[] = {
    /* recognized-but-passive ffmpeg-CLI globals (so production commands parse) */
    { "v",                OPT_TYPE_STRING, 0,                        { .off = 0 }, "log level", "level" },
    { "loglevel",         OPT_TYPE_STRING, 0,                        { .off = 0 }, "log level", "level" },
    { "stats",            OPT_TYPE_BOOL,   0,                        { .off = 0 }, "print stats" },
    { "nostats",          OPT_TYPE_BOOL,   0,                        { .off = 0 }, "disable stats" },
    { "stats_period",     OPT_TYPE_STRING, 0,                        { .off = 0 }, "stats period", "t" },
    { "y",                OPT_TYPE_BOOL,   0,                        { .off = 0 }, "overwrite output" },
    { "n",                OPT_TYPE_BOOL,   0,                        { .off = 0 }, "never overwrite" },
    { "hide_banner",      OPT_TYPE_BOOL,   0,                        { .off = 0 }, "suppress startup banner" },
    { "init_hw_device",   OPT_TYPE_STRING, 0,                        { .off = 0 }, "init hw device", "args" },
    { "filter_hw_device", OPT_TYPE_STRING, 0,                        { .off = 0 }, "filter hw device", "name" },
    { "filter_complex",   OPT_TYPE_STRING, 0,                        { .off = 0 }, "filtergraph", "graph" },
    { "start_on",         OPT_TYPE_STRING, 0,                        { .off = 0 }, "when outputs start: video (single input), any|all (mosaic, default any)", "when" },
    { "slot_wait",        OPT_TYPE_STRING, 0,                        { .off = 0 }, "mosaic: wait this long for every slot, then start with the live ones (default 3s; inf; -regulate adds its delay)", "dur" },
    { "audio_lang_override", OPT_TYPE_STRING, 0,                     { .off = 0 }, "audio rules: relabel source languages first, KEY:LANG,… (KEY = 0xPID, audio index or language)", "list" },
    { "audio_codec_pref", OPT_TYPE_STRING, 0,                        { .off = 0 }, "audio rules: survivor codec order among same-programme duplicates (default eac3,ac3,aac,mp2,mp3)", "list" },
    { "audio_dedup",      OPT_TYPE_STRING, 0,                        { .off = 0 }, "audio rules: collapse same-programme duplicates (default on)", "on|off" },
    { "audio_dedup_chan_strict", OPT_TYPE_BOOL, 0,                   { .off = 0 }, "audio rules: the channel count also splits duplicate groups" },
    { "bind_report",      OPT_TYPE_STRING, 0,                        { .off = 0 }, "dry run: open the inputs (waiting at most this long), print every output stream with its PID and source, exit without encoding", "dur" },
    { "regulate",         OPT_TYPE_STRING, 0,                        { .off = 0 }, "read every udp:// input at its PCR time + this delay (absorbs burst-and-gap delivery; default 0.5s, 0 = off)", "dur" },
    { "layout_dir",       OPT_TYPE_STRING, 0,                        { .off = 0 }, "remember what each udp input carries in one small file per address in this directory (written after 60 s of a steady source); a start without the source then builds the outputs from it, on bars and silence", "dir" },
    { "standby",          OPT_TYPE_STRING, 0,                        { .off = 0 }, "single input: no source at the start = bars and silence at once in this format, the source joins later", "WxH@rate" },
    { "wait_input",       OPT_TYPE_STRING, 0,                        { .off = 0 }, "give up if the input has no video after this long (default inf)", "dur" },
    { "stall_min",        OPT_TYPE_STRING, 0,                        { .off = 0 }, "content gone + input silent this long = STALLED (default 3s)", "dur" },
    { "lost_after",       OPT_TYPE_STRING, 0,                        { .off = 0 }, "no video packets this long = LOST (default 30s)", "dur" },
    { "hold",             OPT_TYPE_STRING, 0,                        { .off = 0 }, "picture while the input is gone: bars (default: frozen, then EBU 75 % bars) | freeze (frozen, then black) | black | slate:<image> (frozen, then the image)", "mode" },
    { "freeze_max",       OPT_TYPE_STRING, 0,                        { .off = 0 }, "frozen picture this long, then bars / black / slate (default 5s; inf = keep)", "dur" },
    { "bars_shift",       OPT_TYPE_STRING, 0,                        { .off = 0 }, "move the bars / slate 4 px once per this period, 8 positions (default 60s; 0 = off)", "dur" },
    { "bars_dim_after",   OPT_TYPE_STRING, 0,                        { .off = 0 }, "bars at 50 % after this much hold (default off)", "dur" },
    { "fallback_rebind",  OPT_TYPE_STRING, 0,                        { .off = 0 }, "wrapper fallback start: exit 5 once the input has been live this long, for a re-probe", "dur" },
    { "reopen_backoff",   OPT_TYPE_STRING, 0,                        { .off = 0 }, "seconds between input attempts, the last repeats (default 1,2,5,10,30)", "list" },
    { "abort_on",         OPT_TYPE_STRING, 0,                        { .off = 0 }, "abort conditions", "flags" },
    /* per-output structural options (walked from g->opts[]) */
    { "map",              OPT_TYPE_STRING, OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "stream map", "spec" },
    { "c",                OPT_TYPE_STRING, OPT_SPEC | OPT_OUTPUT,    { .off = 0 }, "codec", "codec" },
    { "codec",            OPT_TYPE_STRING, OPT_SPEC | OPT_OUTPUT,    { .off = 0 }, "codec", "codec" },
    { "b",                OPT_TYPE_STRING, OPT_SPEC | OPT_OUTPUT,    { .off = 0 }, "bitrate", "rate" },
    { "metadata",         OPT_TYPE_STRING, OPT_SPEC | OPT_OUTPUT,    { .off = 0 }, "metadata", "key=val" },
    { "disposition",      OPT_TYPE_STRING, OPT_SPEC | OPT_OUTPUT,    { .off = 0 }, "disposition", "flags" },
    { "filter",           OPT_TYPE_STRING, OPT_SPEC | OPT_OUTPUT,    { .off = 0 }, "stream filtergraph", "graph" },
    { "vf",               OPT_TYPE_STRING, OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "video filtergraph", "graph" },
    { "af",               OPT_TYPE_STRING, OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "audio filtergraph", "graph" },
    { "r",                OPT_TYPE_STRING, OPT_SPEC | OPT_OUTPUT,    { .off = 0 }, "frame rate", "fps" },
    { "ar",               OPT_TYPE_STRING, OPT_SPEC | OPT_OUTPUT,    { .off = 0 }, "audio rate", "hz" },
    { "ac",               OPT_TYPE_STRING, OPT_SPEC | OPT_OUTPUT,    { .off = 0 }, "audio channels", "n" },
    { "fps_mode",         OPT_TYPE_STRING, OPT_SPEC | OPT_OUTPUT,    { .off = 0 }, "fps mode", "mode" },
    { "avoid_negative_ts",OPT_TYPE_STRING, OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "avoid negative ts", "mode" },
    { "max_muxing_queue_size", OPT_TYPE_STRING, OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "max muxing queue", "n" },
    { "t",                OPT_TYPE_STRING, OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "duration", "sec" },
    { "an",               OPT_TYPE_BOOL,   OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "no audio" },
    { "cc_extract",       OPT_TYPE_BOOL,   OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "extract EIA-608 closed captions to a DVB-teletext subtitle stream" },
    { "cc_auto",          OPT_TYPE_BOOL,   OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "with -cc_extract: only for an input without subtitles whose captions were seen in an earlier run (-layout_dir)" },
    { "cc_slots",         OPT_TYPE_STRING, OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "multiview: which inputs to extract CC from (default: all)", "list" },
    { "cc_lang",          OPT_TYPE_STRING, OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "language of the extracted CC stream (default: from audio)", "iso639-2" },
    { "cc_page",          OPT_TYPE_STRING, OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "teletext page for the extracted CC (default 0x88)", "page" },
    { "cc_style",         OPT_TYPE_STRING, OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "CC presentation: faithful (default, teletext mirrors the CC snapshot for snapshot) or block (opt-in, whole finished lines only)", "style" },
    { "cc_magazine",      OPT_TYPE_STRING, OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "teletext magazine for the extracted CC (1-8, default 8)", "n" },
    { "pid_plan",         OPT_TYPE_STRING, OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "output PID plan: v2 (default; content-keyed: PID = block + ISO 639-2 rank), v1[,<class>=<base>,...] (1.2.0 packed plan), or off (source-order PIDs)", "plan" },
    { "f",                OPT_TYPE_STRING, OPT_PERFILE | OPT_OUTPUT, { .off = 0 }, "force format", "fmt" },
    { NULL },
};

static void ptv_dump_group(const char *kind, OptionGroup *grp)
{
    const AVDictionaryEntry *e = NULL;
    int o;
    av_log(NULL, AV_LOG_INFO, "=== %s: %s ===\n", kind, grp->arg && *grp->arg ? grp->arg : "(global)");
    for (o = 0; o < grp->nb_opts; o++)
        av_log(NULL, AV_LOG_INFO, "    opt        %-12s = %s\n", grp->opts[o].key, grp->opts[o].val);
    while ((e = av_dict_iterate(grp->codec_opts, e)))
        av_log(NULL, AV_LOG_INFO, "    codec_opt  %-12s = %s\n", e->key, e->value);
    e = NULL;
    while ((e = av_dict_iterate(grp->format_opts, e)))
        av_log(NULL, AV_LOG_INFO, "    fmt_opt    %-12s = %s\n", e->key, e->value);
}

/* PTV_PARSE_DEBUG=1: parse an ffmpeg-style command and print the resolved plan,
 * then exit. Validates the cmdutils reuse before the pipeline is rewired. */
static int ptv_parse_and_print(int argc, char **argv)
{
    OptionParseContext octx;
    int g, gi, ret;
    ret = split_commandline(&octx, argc, argv, ptv_options, ptv_groups,
                            sizeof(ptv_groups) / sizeof(ptv_groups[0]));
    if (ret < 0) {
        av_log(NULL, AV_LOG_ERROR, "split_commandline failed: %s\n", av_err2str(ret));
        return ret;
    }
    ptv_dump_group("global", &octx.global_opts);
    for (g = 0; g < octx.nb_groups; g++) {
        OptionGroupList *l = &octx.groups[g];
        for (gi = 0; gi < l->nb_groups; gi++)
            ptv_dump_group(l->group_def->name, &l->groups[gi]);
    }
    uninit_parse_context(&octx);
    return 0;
}

/* ---- ffmpeg-style plan resolution (stage 1: resolve -map/-c, dry-run print) ---- */

/* last value of an exact-key option in a group (e.g. "f", "filter:v", "r") */
static const char *og_get(OptionGroup *g, const char *key)
{
    const char *v = NULL; int i;
    for (i = 0; i < g->nb_opts; i++)
        if (!strcmp(g->opts[i].key, key)) v = g->opts[i].val;
    return v;
}

/* most-specific per-stream string option: <p>:<t>:<idx>  >  <p>:<t>  >  <p>.
 * p = "c"/"b"/... , t = 'v'/'a'/'s'/'d', idx = output type-index. */
static const char *og_spec(OptionGroup *g, const char *p, char t, int idx)
{
    /* Buffers must hold the longest option name ("disposition", 11) plus the ":t" and
     * ":t:idx" suffixes; undersized buffers silently truncated -disposition / -disposition:a
     * so only the fully-indexed form matched. Sized with headroom for any future option. */
    char k0[24], k1[28], k2[32]; const char *best = NULL; int i, rank = -1;
    snprintf(k0, sizeof k0, "%s", p);
    snprintf(k1, sizeof k1, "%s:%c", p, t);
    snprintf(k2, sizeof k2, "%s:%c:%d", p, t, idx);
    for (i = 0; i < g->nb_opts; i++) {
        const char *k = g->opts[i].key; int r = -1;
        if (!strcmp(k, k0) || (!strcmp(p, "c") && !strcmp(k, "codec"))) r = 0;
        if (!strcmp(k, k1)) r = 1;
        if (!strcmp(k, k2)) r = 2;
        if (r > rank) { rank = r; best = g->opts[i].val; }
    }
    return best;
}

/* Apply CLI -metadata:s:<t>:idx (possibly several) and -disposition:<t>:idx onto
 * an output stream (G5). metadata overrides the source value set earlier;
 * disposition takes ffmpeg's "flag", "+flag+flag" or "0"/"none" forms. */
static void apply_stream_meta(OptionGroup *g, char t, int idx, AVStream *ost)
{
    char key[24]; int i;
    const char *disp = og_spec(g, "disposition", t, idx);
    if (disp) {
        if (!strcmp(disp, "0") || !strcmp(disp, "none")) {
            ost->disposition = 0;
        } else {
            char buf[128], *tok, *sp = NULL; int d = 0;
            snprintf(buf, sizeof buf, "%s", disp);
            for (tok = strtok_r(buf, "+", &sp); tok; tok = strtok_r(NULL, "+", &sp)) {
                int f = av_disposition_from_string(tok);
                if (f > 0) d |= f;
            }
            ost->disposition = d;
        }
    }
    snprintf(key, sizeof key, "metadata:s:%c:%d", t, idx);     /* -metadata:s:a:N key=val (repeatable) */
    for (i = 0; i < g->nb_opts; i++) {
        char kv[256], *eq;
        if (strcmp(g->opts[i].key, key)) continue;
        snprintf(kv, sizeof kv, "%s", g->opts[i].val);
        if ((eq = strchr(kv, '='))) { *eq = 0; av_dict_set(&ost->metadata, kv, eq + 1, 0); }
    }
}

/* strip a leading "<digits>:" file index and a trailing '?' from a -map value */
static const char *map_spec(const char *v, char *buf, size_t bufsz, int *optional, int *file_idx)
{
    const char *colon = strchr(v, ':'), *s = v; size_t L;
    if (file_idx) *file_idx = 0;
    if (colon && colon > v) {
        const char *p; int alldig = 1;
        for (p = v; p < colon; p++) if (*p < '0' || *p > '9') { alldig = 0; break; }
        if (alldig) { if (file_idx) *file_idx = atoi(v); s = colon + 1; }
    }
    snprintf(buf, bufsz, "%s", s);
    L = strlen(buf);
    *optional = (L && buf[L-1] == '?');
    if (*optional) buf[L-1] = 0;
    return buf;
}

/* DATA-COPY WHITELIST (1.2.1-pre1; generalises the 1.2.0-pre4 EIT refusal).
 *
 * A copied data stream is only useful if mpegtsenc can SIGNAL it in the PMT so a receiver
 * knows what the PID is. It can for exactly four codecs: scte_35 (stream_type 0x86 + CUEI,
 * patch 0002), timed_id3 (0x15 + "ID3 " metadata descriptor), smpte_2038 (private_data +
 * "VANC" registration) and smpte_klv ("KLVA"). Everything else — the lavf-synthesised EIT
 * (AV_CODEC_ID_EPG), a private stream the demuxer could not identify (bin_data / none) — is
 * re-emitted as an anonymous private_data PID with no descriptor, which no receiver reads and
 * on which every downstream prober burns its whole probesize (~118 s for ffprobe's defaults).
 * That is what turned the fleet's sync_check into a restart loop on healthy channels (RAV 7x,
 * Weather_nation 15x in 6 days, measured on cor-1 2026-08-12) via the copied EIT; pre4
 * refused the EIT, but the fault class is "unsignalled data PID on our output", so the rule is
 * now positive: copy only what we can signal.
 *
 * The refusal overrides an explicit -map 0:d:N too (WARNING instead of INFO) — an
 * explicitly mapped unidentifiable PID is almost always a mistake, and the damage is not
 * local to that PID. PTV_ALLOW_DATA_COPY=all, or a comma list of lavf codec names
 * (PTV_ALLOW_DATA_COPY=bin_data,epg), restores the copy; PTV_ALLOW_EPG_COPY=1 stays as the
 * documented alias for the EIT. Returns 1 when the stream must be dropped from the copy list. */
static int data_copy_allowed_env(enum AVCodecID id)
{
    static const char *spec = NULL;
    static int init = 0;
    const char *name = avcodec_get_name(id);
    if (!init) {
        spec = getenv("PTV_ALLOW_DATA_COPY");
        init = 1;
    }
    if (id == AV_CODEC_ID_EPG && getenv("PTV_ALLOW_EPG_COPY"))
        return 1;
    if (!spec || !spec[0])
        return 0;
    if (!strcmp(spec, "all"))
        return 1;
    {
        const char *q = spec;
        size_t nl = strlen(name);
        while (*q) {
            const char *e = strchr(q, ',');
            size_t l = e ? (size_t)(e - q) : strlen(q);
            if (l == nl && !strncmp(q, name, l)) return 1;
            if (!e) break;
            q = e + 1;
        }
    }
    return 0;
}

static int data_copy_refused(const AVStream *ist, int fidx, int si, int targeted, int verbose)
{
    enum AVCodecID id = ist->codecpar->codec_id;
    if (ist->codecpar->codec_type != AVMEDIA_TYPE_DATA)
        return 0;
    switch (id) {
    case AV_CODEC_ID_SCTE_35:
    case AV_CODEC_ID_TIMED_ID3:
    case AV_CODEC_ID_SMPTE_2038:
    case AV_CODEC_ID_SMPTE_KLV:
        return 0;
    default:
        break;
    }
    if (data_copy_allowed_env(id))
        return 0;
    g_data_refused = 1;
    if (verbose)
        av_log(NULL, targeted ? AV_LOG_WARNING : AV_LOG_INFO,
               "ptvencoder: input data stream #%d:%d (%s) not copied%s — mpegtsenc cannot signal "
               "it in the PMT; an unsignalled private PID stalls downstream probers "
               "(PTV_ALLOW_DATA_COPY=%s to force)\n",
               fidx, si, avcodec_get_name(id), targeted ? " despite being mapped explicitly" : "",
               id == AV_CODEC_ID_EPG ? "epg or PTV_ALLOW_EPG_COPY=1" : avcodec_get_name(id));
    return 1;
}

/* PTV_PLAN_DEBUG=1: parse an ffmpeg-style command, open the input, resolve each
 * -map to an input stream + its copy/encode decision (and applied opts), print. */
/* Resolve an output group's -map/-c into a Sel (transcode vs copy decision).
 * No -map -> auto (best video + first <=2ch audio + copy the rest), back-compat
 * (single-input only). Explicit -map K:... selects from input K (multiview).
 * verbose: narrate selection decisions (set on the first rung only — every rung
 * resolves the same input streams). */
/* 2.3 T-543 (decision 4): a declared track with no source in its language takes, in this order, an unclaimed und /
 * unlabelled stream (DEGRADED), or — only while no declared language is in the source at all — the first unclaimed
 * labelled one (MISMATCH, *mis = 1). Never audio description or commentary, never a stream in another declared language,
 * never a stream already feeding a track (claimed). Returns the stream or -1 */
static int decl_fallback(const AVFormatContext *f, int fidx, const OptionGroup *outg, uint64_t *claimed, int *mis,
                         uint64_t members)
{
    char dl[PTV_MAX_AUDIO][4], nl[4];
    int nd = 0, o, si, pass, j, exact = 0;
    PtvBindRule r;
    for (o = 0; o < outg->nb_opts && nd < PTV_MAX_AUDIO; o++) {
        const char *m = outg->opts[o].val;
        if (strcmp(outg->opts[o].key, "map"))
            continue;
        while (*m >= '0' && *m <= '9') m++;
        if (*m == ':' && ptv_bind_parse(m + 1, &r) > 0 && r.decl && r.arg && ptv_lang_norm(r.arg, dl[nd]) >= 0)
            nd++;
    }
    for (pass = 0; pass < 2; pass++)
        for (si = 0; si < (int)f->nb_streams && si < 64; si++) {
            int und;
            if (!(members >> si & 1))      /* T-626 (5th check M2): another programme counts for nothing, not even as */
                continue;                  /* 'a declared language is there' */
            if (!ptv_decl_lang_of(f, fidx, si, nl))       /* the language as the selection reads it (override) */
                continue;
            und = !strcmp(nl, "und");
            for (j = 0; !und && j < nd && strcmp(dl[j], nl); j++) ;
            if (!und && j < nd) {          /* another declared language: its own track's */
                exact = 1;
                continue;
            }
            if ((*claimed >> si & 1) || (pass == 0 ? !und : (exact || und)))
                continue;
            *claimed |= 1ULL << si;
            *mis = pass;
            return si;
        }
    return -1;
}

/* T-626 (Codex 5th check M1): the input-0 video the run will decode, as resolve_plan + transcode pick it — the first
 * -map that matches a video stream of input 0 (any option order), else the best stream with a decoder */
static int decl_video_index(AVFormatContext *f, OptionGroup *outg)
{
    const AVCodec *vd = NULL;
    int o, si, optional, fidx, vi = 0;
    if (f == g_plan_fmt && g_plan_vst)               /* the saved layout: the picture chosen at the start */
        return g_plan_vst->index;
    for (o = 0; o < outg->nb_opts; o++) {
        char buf[128];
        PtvBindRule r;
        const char *spec, *mv = outg->opts[o].val, *c;
        if (strcmp(outg->opts[o].key, "map"))
            continue;
        if (mv[0] == '[') {               /* a filter label is video output vi, as in resolve_plan */
            vi++;
            continue;
        }
        spec = map_spec(mv, buf, sizeof buf, &optional, &fidx);
        /* audio / subtitle / data selectors (incl. ptvencoder's own d:scte35, which lavf calls invalid) pick no video */
        if (spec[0] && strchr("asdt", spec[0]) && (!spec[1] || spec[1] == ':'))
            continue;
        if (ptv_bind_parse(spec, &r) != 0)
            continue;
        for (si = 0; si < (int)f->nb_streams; si++)
            if (f->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
                avformat_match_stream_specifier(f, f->streams[si], spec) > 0) {
                c = og_spec(outg, "c", 'v', vi++);
                if (fidx == 0 && !(c && !strcmp(c, "copy")))   /* a copied video is not the decoded one (6th check) */
                    return si;
            }
    }
    return av_find_best_stream(f, AVMEDIA_TYPE_VIDEO, -1, -1, &vd, 0);
}

/* 2.4.1 T-506: the first filter of a graph that is not known to give one picture out per picture in, with its time kept (NULL
 * = none). The bars go through the same graph as the source, on labels of their own: a filter that fills, drops, re-stamps
 * or adds pictures (fps, trim, setpts, movie, color ...) could swallow them, or mix the two up */
static int deint_by_field(const AVFilterContext *f)
{
    int64_t m = 0;                       /* the option as the graph sets it (named, positional or left at its default) */
    return (av_strstart(f->filter->name, "bwdif", NULL) || av_strstart(f->filter->name, "yadif", NULL)) &&
           av_opt_get_int((void *)f, "mode", AV_OPT_SEARCH_CHILDREN, &m) >= 0 && (m & 1);
}

static const char *standby_graph_no(const char *desc)
{
    static const char *const ok[] = { "null", "format", "split", "hwupload", "hwupload_cuda", "hwdownload", "scale", "scale_cuda",
        "scale_vt", "bwdif", "bwdif_cuda", "yadif", "yadif_cuda", "yadif_videotoolbox", "crop", "pad", "setsar", "setdar",
        "drawtext", "drawbox", "overlay", "overlay_cuda", "hstack", "vstack", "xstack" };
    static char bad[64];
    AVFilterGraph *g = desc ? avfilter_graph_alloc() : NULL;
    AVFilterGraphSegment *s = NULL;
    size_t i, k, n;
    bad[0] = 0;
    if (!desc)
        return NULL;
    if (!g || avfilter_graph_segment_parse(g, desc, 0, &s) < 0)
        av_strlcpy(bad, "(not readable)", sizeof bad);
    for (i = 0; s && !bad[0] && i < s->nb_chains; i++)
        for (k = 0; !bad[0] && k < s->chains[i]->nb_filters; k++) {
            const char *name = s->chains[i]->filters[k]->filter_name;
            for (n = 0; n < FF_ARRAY_ELEMS(ok) && strcmp(name, ok[n]); n++) ;
            if (n == FF_ARRAY_ELEMS(ok))
                av_strlcpy(bad, name, sizeof bad);
        }
    if (s && !bad[0] && (avfilter_graph_segment_create_filters(s, 0) < 0 || avfilter_graph_segment_apply_opts(s, 0) < 0))
        av_strlcpy(bad, "(not readable)", sizeof bad);
    for (i = 0; g && !bad[0] && i < g->nb_filters; i++)
        if (deint_by_field(g->filters[i]))           /* two pictures per picture: the second one's time is in between */
            snprintf(bad, sizeof bad, "%s in field mode", g->filters[i]->filter->name);
    avfilter_graph_segment_free(&s);
    avfilter_graph_free(&g);
    return bad[0] ? bad : NULL;
}

/* T-554: the saved layout has a sound whose channels (or rate) were never known: a -map that picks by them cannot be planned */
static int plan_ch_unknown(int rate)
{
    int i;
    for (i = 0; g_plan_fmt && i < (int)g_plan_fmt->nb_streams; i++)
        if (g_plan_fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO &&
            (!g_plan_fmt->streams[i]->codecpar->ch_layout.nb_channels ||
             (rate && !g_plan_fmt->streams[i]->codecpar->sample_rate)))
            return 1;
    return 0;
}

/* 2.4.1 T-506: can these outputs start before the source is known? NULL = yes, else why not (the run then waits for the
 * source, as without -standby). What stands on the source itself cannot: a copied picture or sound (its codec), a map by
 * stream number or programme or of every audio stream there is, no -map at all, several outputs taking the picture without a
 * filter graph (nothing fits it to them), a filter the bars cannot go through (standby_graph_no).
 * lay = the saved layout stands for the source (T-554): the sound it lists can be planned track by track, copied too.
 * vspec = the first direct video -map ("" = none): the picture the source has to bring (as resolve_plan) */
static const char *standby_plan_no(const OptionGroupList *outs, const char *fcomplex, int filtered, int lay, char *vspec, int vspec_size)
{
    static char why[96];
    const char *bad;
    int g, o;
    if (g_bind_report_us)
        return "-bind_report";
    if (!g_rung_follow || !g_hold_fill || getenv("PTV_NO_HOLD") || getenv("PTV_NO_HOLD_RENDER") || getenv("PTV_HOLD_OBSERVE"))
        return "PTV_NO_RUNG_FOLLOW / PTV_NO_SRC_FILL / PTV_NO_HOLD / PTV_NO_HOLD_RENDER / PTV_HOLD_OBSERVE is set";
    if (outs->nb_groups > 1 && !filtered)
        return "several outputs of the input's picture without a filter graph";
    if ((bad = standby_graph_no(fcomplex)))
        goto filter;
    for (g = 0; g < outs->nb_groups; g++) {
        OptionGroup *og = &outs->groups[g];
        int cnt[2] = { 0, 0 }, maps = 0;
        const char *vf = og_get(og, "filter:v");
        if (!vf) vf = og_get(og, "vf");
        if ((bad = standby_graph_no(vf)))
            goto filter;
        for (o = 0; o < og->nb_opts; o++) {
            char buf[128];
            const char *mv = og->opts[o].val, *spec, *c;
            int optional, fidx, a;
            PtvBindRule r;
            if (strcmp(og->opts[o].key, "map"))
                continue;
            maps++;
            if (mv[0] == '[') {
                cnt[0]++;
                continue;
            }
            spec = map_spec(mv, buf, sizeof buf, &optional, &fidx);
            if (!spec[0] || !strchr("vasdt", spec[0]) || (spec[1] && spec[1] != ':'))
                return "a -map by stream number or programme";
            if (spec[0] != 'v' && spec[0] != 'a')
                continue;
            a = spec[0] == 'a';
            if (a && lay) {                          /* :u = a part of its own (not of m:language:und) */
                const char *u = strstr(spec, ":u");
                u = u && (!u[2] || u[2] == ':') ? u : NULL;
                if ((u || av_strstart(spec, "a:multich", NULL)) && plan_ch_unknown(!!u))
                    return "the saved layout does not know the format of every sound";
            }
            if (a && ptv_bind_parse(spec, &r) > 0) {
                if (!lay && r.kind != PTV_BIND_MAIN && r.kind != PTV_BIND_LANG && r.kind != PTV_BIND_PID && r.kind != PTV_BIND_INDEX)
                    return "an audio rule that makes one track per source track";
                c = r.c ? r.c : og_spec(og, "c", 'a', -1);
                cnt[1]++;                            /* (numbered with the others, as resolve_plan does) */
            } else if (a && !lay && (spec[1] != ':' || !spec[2] || strspn(spec + 2, "0123456789") != strlen(spec + 2)))
                return "a -map of every audio stream";
            else
                c = og_spec(og, "c", spec[0], cnt[a]++);
            if (c && !strcmp(c, "copy") && !(a && lay))
                return a ? "a copied audio track" : "a copied video track";
            if (!a && (spec[1] != ':' || !spec[2] || strspn(spec + 2, "0123456789") != strlen(spec + 2)))
                return "a -map of every video stream";
            if (!a && cnt[0] > 1)
                return "a second video in one output";
            if (!a && !vspec[0])
                av_strlcpy(vspec, spec, vspec_size);
        }
        if (!maps)
            return "an output without -map";
    }
    return NULL;
filter:
    snprintf(why, sizeof why, "the filter %s", bad);
    return why;
}

/* 2.4.1 T-554: the plan was made on the saved layout: every track and copy keeps its stream there as what it waits for, and
 * has no source yet */
static void plan_defer(Input *inputs, Sel *s)
{
    int i;
    for (i = 0; i < s->n_aout; i++) {
        AOutSpec *a = &s->aout[i];
        a->plan = -1;
        if (inputs[a->input].ifmt || a->stream < 0)
            continue;
        a->plan   = a->stream;
        a->stream = -1;
        a->adec   = NULL;
        a->deferred = 1;
    }
    for (i = 0; i < s->n_copy; i++) {
        s->copy_plan[i] = -1;
        if (inputs[s->copy_input[i]].ifmt || s->copy[i] < 0)
            continue;
        s->copy_plan[i] = s->copy[i];
        s->copy[i]      = -1;
        s->copy_decl[i] = 1;
    }
}

static int resolve_plan(Input *inputs, int n_input, OptionGroup *outg, Sel *s, int verbose)
{
    uint64_t decl_claimed = 0;                         /* 2.3 T-543: streams already feeding a declared track */
    uint64_t decl_members = ~0ULL;                     /* T-626: the video's programme (ptv_prog_mask) */
    AVFormatContext *ifmt = inputs[0].ifmt;
    int o, si, tcnt[5] = {0}, nmap = 0, astream = -1;
    int no_audio = og_get(outg, "an") != NULL;   /* -an: suppress auto-selected audio */
    memset(s, 0, sizeof *s);
    s->vstream = -1;
    s->vf = og_get(outg, "filter:v"); if (!s->vf) s->vf = og_get(outg, "vf");
    for (o = 0; o < outg->nb_opts; o++) if (!strcmp(outg->opts[o].key, "map")) nmap++;
    s->have = nmap > 0;

    if (!nmap && !ifmt) {              /* T-506: nothing to select from yet */
        av_log(NULL, AV_LOG_ERROR, "-standby: a start without the source needs explicit -map options\n");
        return AVERROR(EINVAL);
    }
    if (!nmap) {                       /* no -map: auto-select on input 0 (back-compat) */
        s->vstream = av_find_best_stream(ifmt, AVMEDIA_TYPE_VIDEO, -1, -1, &s->vdec, 0);
        for (si = 0; si < (int)ifmt->nb_streams; si++) {
            AVCodecParameters *cp = ifmt->streams[si]->codecpar;
            if (cp->codec_type == AVMEDIA_TYPE_AUDIO &&
                cp->ch_layout.nb_channels > 0 && cp->ch_layout.nb_channels <= 2) { astream = si; break; }
        }
        if (no_audio) astream = -1;    /* -an: no transcoded audio and no audio copy */
        else if (astream < 0) astream = av_find_best_stream(ifmt, AVMEDIA_TYPE_AUDIO, -1, -1, NULL, 0);
        if (astream >= 0) {            /* one transcoded audio track (back-compat) */
            s->aout[0].input  = 0;
            s->aout[0].stream = astream;
            s->aout[0].adec   = avcodec_find_decoder(ifmt->streams[astream]->codecpar->codec_id);
            s->n_aout = 1;
        }
        for (si = 0; si < (int)ifmt->nb_streams; si++) {
            enum AVMediaType mt = ifmt->streams[si]->codecpar->codec_type;
            if (si == s->vstream || si == astream) continue;
            if (mt == AVMEDIA_TYPE_AUDIO && no_audio) continue;   /* -an: drop audio copy too */
            if (data_copy_refused(ifmt->streams[si], 0, si, 0, verbose)) continue;
            if ((mt == AVMEDIA_TYPE_AUDIO || mt == AVMEDIA_TYPE_SUBTITLE || mt == AVMEDIA_TYPE_DATA)
                && s->n_copy < PTV_MAX_PASS) { s->copy_input[s->n_copy] = 0; s->copy[s->n_copy++] = si; }
        }
        s->venc = og_get(outg, "c:v"); if (!s->venc) s->venc = og_get(outg, "c");
        s->vbr  = og_get(outg, "b:v"); if (!s->vbr)  s->vbr  = og_get(outg, "b");
        plan_defer(inputs, s);
        return 0;
    }

    for (o = 0; o < outg->nb_opts; o++) {              /* explicit -map plan */
        char buf[128]; int optional, fidx, targeted, isrule, lay; const char *spec, *rest, *mv = outg->opts[o].val;
        AVFormatContext *kfmt;
        if (strcmp(outg->opts[o].key, "map")) continue;
        if (mv[0] == '[') {                            /* filter-output label = this rung's video */
            int idx = tcnt[0]++;                       /* video output index */
            s->venc = og_spec(outg, "c", 'v', idx);    /* -c:v / -c:v:0 (NULL -> default encoder) */
            s->vbr  = og_spec(outg, "b", 'v', idx);    /* -b:v / -b:v:0 */
            continue;                                  /* video comes from the graph, not an input stream */
        }
        spec = map_spec(mv, buf, sizeof buf, &optional, &fidx);
        if (fidx < 0 || fidx >= n_input) {
            av_log(NULL, AV_LOG_ERROR, "-map %s: input %d out of range (%d input(s))\n", mv, fidx, n_input);
            return AVERROR(EINVAL);
        }
        kfmt = plan_fmt(&inputs[fidx]);
        lay  = !inputs[fidx].ifmt && kfmt;             /* T-554: planned as if the saved layout were the source */
        /* 2.2: an audio rule (spec §7.2) resolves here to source streams, each then handled like a -map K:a:N; its
         * per-track settings come from the rule's options, else the output's -c:a / -b:a / -ac / -filter:a (never the
         * index-addressed forms: a rule's track count is not known in advance) */
        if (s->n_rules < PTV_MAX_AUDIO && (isrule = ptv_bind_parse(spec, &s->rules[s->n_rules])) != 0) {
            PtvBindRule *br = &s->rules[s->n_rules++];
            PtvBindPick  pk[PTV_MAX_AUDIO + PTV_MAX_PASS];
            const char  *codec = br->c ? br->c : og_spec(outg, "c", 'a', -1);
            const char  *acs   = br->ac ? br->ac : og_spec(outg, "ac", 'a', -1);
            int          np, j, def = inputs[fidx].deferred && !(lay && !br->decl), fb = -1, fbheld = 0;
            if (isrule < 0) {
                av_log(NULL, AV_LOG_ERROR, "-map %s: malformed audio rule (a:main | a:langs | a:lang=xxx | a:multich | "
                       "a:pid=0x.. | a:index=N, then ,c= ,b= ,ac= ,af= ,lang= ,label= ,title= ,default=1)\n", mv);
                return AVERROR(EINVAL);
            }
            if (def && br->kind != PTV_BIND_MAIN && br->kind != PTV_BIND_LANG &&
                br->kind != PTV_BIND_PID && br->kind != PTV_BIND_INDEX) {
                if (verbose)
                    av_log(NULL, AV_LOG_WARNING, "[PTV-OUT] -map %s: slot %d not live — a many-track rule needs the "
                           "slot's audio at the start; skipped\n", mv, fidx);
                continue;
            }
            if (g_decl_on && !br->decl) {   /* 2.3 T-543 (re-review): -map a:lang=fra beside -audio_langs */
                av_log(NULL, AV_LOG_ERROR, "-audio_langs declares the audio: -map %s beside it is not allowed\n", mv);
                return AVERROR(EINVAL);
            }
            if (br->decl && (n_input > 1 || (codec && !strcmp(codec, "copy")))) {
                av_log(NULL, AV_LOG_ERROR, "-audio_langs: single input and transcoded audio only\n");
                return AVERROR(EINVAL);
            }
            if (def) {               /* 2.0.2 T-386: a placeholder, silent until the slot binds (the rule picks then) */
                memset(&pk[0], 0, sizeof pk[0]);
                pk[0].stream = -1;
                {   /* the language the rule names, tag and PID, as at a live start */
                    const char *l = br->kind == PTV_BIND_LANG ? br->arg : br->kind == PTV_BIND_MAIN ? br->lang : NULL;   /* (a pin: any language) */
                    if (l) av_strlcpy(pk[0].key_lang, l, sizeof pk[0].key_lang);
                    if (br->label) l = br->label;
                    if (l) av_strlcpy(pk[0].lang, l, sizeof pk[0].lang);
                }
                pk[0].disp = br->dflt || br->kind == PTV_BIND_MAIN ? AV_DISPOSITION_DEFAULT : 0;
                np = 1;
                if (verbose)
                    av_log(NULL, AV_LOG_WARNING, "[PTV-OUT] -map %s: slot %d not live — a:%d silent until it joins\n",
                           mv, fidx, tcnt[1]);
            } else if (br->decl) {   /* 2.3 T-543: never a stream another declared track already took; T-626: only the
                                      * video's programme (0 = 'all' to the selector: no call) */
                decl_members = ptv_prog_mask(kfmt, decl_video_index(kfmt, outg));
                np = ~decl_claimed & decl_members ?
                     ptv_bind_audio_in(kfmt, fidx, br, n_input > 1, ~decl_claimed & decl_members, NULL, 0, pk,
                                       FF_ARRAY_ELEMS(pk), verbose) : 0;
            }
            else {                   /* T-695: the sound of the picture's own programme, as at a late join (slot_bind); past
                                      * 64 streams the mask cannot name them all: every programme's, as before */
                const AVCodec *vd = NULL;
                const int vs = lay && n_input > 1 ? inputs[fidx].plan_v : fidx ? av_find_best_stream(kfmt, AVMEDIA_TYPE_VIDEO, -1, -1, &vd, 0) : decl_video_index(kfmt, outg);
                np = ptv_bind_audio_in(kfmt, fidx, br, n_input > 1, kfmt->nb_streams > 64 ? 0 : ptv_prog_mask(kfmt, vs), NULL, 0,
                                       pk, FF_ARRAY_ELEMS(pk), verbose);
            }
            if (br->decl) {
                /* 2.3 T-543: a declared track — one, always. Nothing in its language yet = a placeholder (the T-386
                 * stand-in decoder, silent from the first tick, adopted in-process when the language appears). Its
                 * language, PID and disposition are the declaration's in every case, never the source's: the PMT is the
                 * same whatever the source carries at the start */
                int mis = 0;
                if (np > 0 && pk[0].stream >= 0 && pk[0].stream < 64)
                    decl_claimed |= 1ULL << pk[0].stream;
                if (np <= 0 && (fb = decl_fallback(kfmt, fidx, outg, &decl_claimed, &mis, decl_members)) >= 0) {
                    fbheld = 1;
                    memset(&pk[0], 0, sizeof pk[0]);
                    pk[0].stream = fb;
                    if (verbose) {
                        char fl[4];
                        ptv_decl_lang_of(kfmt, fidx, fb, fl);
                        av_log(NULL, AV_LOG_WARNING, mis ?
                               "[PTV-DECL] in%d a:%d %s: MISMATCH — no declared language in the source; filled from pid 0x%x "
                               "(%s) until %s appears\n" :
                               "[PTV-DECL] in%d a:%d %s: not in the source — filled from pid 0x%x (%s) until %s appears\n",
                               fidx, tcnt[1], br->arg, kfmt->streams[fb]->id, fl, br->arg);
                    }
                } else if (np <= 0) {
                    memset(&pk[0], 0, sizeof pk[0]);
                    pk[0].stream = -1;
                    def = 1;
                    if (verbose)
                        av_log(NULL, AV_LOG_WARNING, "[PTV-DECL] in%d a:%d %s: not in the source yet — silent on its PID "
                               "until it appears\n", fidx, tcnt[1], br->arg);
                }
                /* a source with no decoder here: the declared track stays (a placeholder), never dropped from the PMT */
                if (!def && pk[0].stream >= 0 && !avcodec_find_decoder(kfmt->streams[pk[0].stream]->codecpar->codec_id)) {
                    if (verbose)
                        av_log(NULL, AV_LOG_WARNING, "[PTV-DECL] in%d a:%d %s: pid 0x%x (%s) has no decoder — silent on "
                               "its PID until a decodable %s appears\n", fidx, tcnt[1], br->arg,
                               kfmt->streams[pk[0].stream]->id,
                               avcodec_get_name(kfmt->streams[pk[0].stream]->codecpar->codec_id), br->arg);
                    memset(&pk[0], 0, sizeof pk[0]);
                    pk[0].stream = -1;
                    def = 1; fbheld = 0;
                }
                np = 1;
                av_strlcpy(pk[0].lang, br->arg, sizeof pk[0].lang);
                av_strlcpy(pk[0].key_lang, br->arg, sizeof pk[0].key_lang);
                pk[0].disp = br->dflt ? AV_DISPOSITION_DEFAULT : 0;
            }
            for (j = 0; j < np; j++) {
                AOutSpec *a;
                tcnt[1]++;
                if (!def && codec && !strcmp(codec, "copy")) {
                    if (s->n_copy < PTV_MAX_PASS) {
                        av_strlcpy(s->copy_olang[s->n_copy], pk[j].lang, sizeof s->copy_olang[0]);
                        av_strlcpy(s->copy_klang[s->n_copy], pk[j].key_lang, sizeof s->copy_klang[0]);
                        s->copy_any[s->n_copy] = br->kind == PTV_BIND_PID ? 2 : br->kind == PTV_BIND_INDEX ? 3 : 0;
                        s->copy_input[s->n_copy] = fidx; s->copy[s->n_copy++] = pk[j].stream;
                    }
                    continue;
                }
                if (s->n_aout >= PTV_MAX_AUDIO) break;
                a = &s->aout[s->n_aout++];
                a->input = fidx; a->stream = pk[j].stream; a->deferred = def;
                av_strlcpy(a->bind_spec, spec, sizeof a->bind_spec);   /* the slot's bind / a re-bind (T-427) */
                if (br->decl && fbheld) {                              /* 2.3 T-543: held by a fallback source */
                    char *dp = strstr(a->bind_spec, ",decl=1");
                    if (dp) dp[6] = '2';
                }
                a->aenc   = codec;
                a->abr    = br->b ? br->b : og_spec(outg, "b", 'a', -1);
                a->filter = br->af ? br->af : og_spec(outg, "filter", 'a', -1);
                a->ac     = acs ? atoi(acs) : 0;
                a->adec   = def ? NULL : avcodec_find_decoder(kfmt->streams[pk[j].stream]->codecpar->codec_id);
                a->rule   = 1;
                a->map    = o + 1;
                a->odisp  = pk[j].disp;
                a->title  = br->title;
                av_strlcpy(a->olang, pk[j].lang, sizeof a->olang);
                av_strlcpy(a->klang, pk[j].key_lang, sizeof a->klang);
            }
            continue;
        }
        /* 2.4.1 T-554: -map K:s:main[,label=mva][,lang=hrv] — the input's one subtitle track: the first in that language, else
         * the first (what the launcher's probe picked for a mosaic cell). None = nothing, or its captions (-cc_extract) */
        if (av_strstart(spec, "s:main", &rest) && (!*rest || *rest == ',')) {
            char rb[128], *sp = NULL, *tok;
            const char *label = NULL, *want = NULL;
            const AVCodec *vd = NULL;
            int nl = -1;
            av_strlcpy(rb, rest, sizeof rb);
            for (tok = av_strtok(rb, ",", &sp); tok; tok = av_strtok(NULL, ",", &sp))
                if (av_strstart(tok, "label=", &label) || av_strstart(tok, "lang=", &want))
                    continue;
                else {
                    av_log(NULL, AV_LOG_ERROR, "-map %s: malformed subtitle rule (s:main, then ,label= ,lang= )\n", mv);
                    return AVERROR(EINVAL);
                }
            s->sub_main |= 1U << fidx;
            si = !kfmt ? -1 : ptv_sub_main(kfmt, lay && n_input > 1 ? inputs[fidx].plan_v : fidx ? av_find_best_stream(kfmt, AVMEDIA_TYPE_VIDEO, -1, -1, &vd, 0) :
                                                 decl_video_index(kfmt, outg), want, 0, &nl);
            if (si >= 0 && s->n_copy < PTV_MAX_PASS) {
                if (label) {
                    av_strlcpy(s->copy_olang[s->n_copy], label, sizeof s->copy_olang[0]);
                    s->copy_page[s->n_copy] = FFMAX(nl, 0);
                }
                s->copy_sub[s->n_copy] = 1;
                av_strlcpy(s->copy_slang[s->n_copy], want ? want : "", sizeof s->copy_slang[0]);
                s->copy_input[s->n_copy] = fidx; s->copy[s->n_copy++] = si;
                s->sub_rule |= 1U << fidx;
            }
            if (label)
                av_strlcpy(s->cc_olang[fidx], label, sizeof s->cc_olang[0]);
            if (verbose)
                av_log(NULL, AV_LOG_INFO, "[PTV-BIND] %d:s:main → in%d %s%s\n", fidx, fidx, si >= 0 ? avcodec_get_name(kfmt->streams[si]->codecpar->codec_id) :
                       "no subtitle", si >= 0 ? nl >= 0 ? " (its language)" : " (the first)" : "");
            continue;
        }
        /* 2.2 (spec §8.2 / D37, fixed track set): -map K:d:scte35 — the SCTE-35 PID is declared at the start; the source's
         * SCTE-35 stream when it has one, else an empty placeholder that adopts the stream when it appears */
        if (!strcmp(spec, "d:scte35")) {
            int found = 0;
            for (si = 0; kfmt && si < (int)kfmt->nb_streams; si++)
                if (kfmt->streams[si]->codecpar->codec_id == AV_CODEC_ID_SCTE_35 && s->n_copy < PTV_MAX_PASS) {
                    s->copy_decl[s->n_copy] = 1;
                    s->copy_any[s->n_copy] = 1;      /* as found here: in any programme */
                    s->copy_input[s->n_copy] = fidx; s->copy[s->n_copy++] = si; found = 1;
                }
            if (!found && s->n_copy < PTV_MAX_PASS) {
                s->copy_decl[s->n_copy] = 1;
                s->copy_input[s->n_copy] = fidx; s->copy[s->n_copy++] = -1;
                if (verbose)
                    av_log(NULL, AV_LOG_INFO, "[PTV-OUT] -map %s: no SCTE-35 in in%d yet — its PID is declared, empty "
                           "until the source sends one\n", mv, fidx);
            }
            continue;
        }
        if (inputs[fidx].deferred && !(lay && spec[0] != 'v')) {
            /* 2.0.2 T-386: a slot not live at the start has no streams yet. Its audio map becomes a placeholder track
             * (the encoder and the output stream exist from the start, silent until the slot binds; numbered like a
             * real one, so -c:a:N / -metadata:s:a:N stay on their tracks); other maps of it are skipped (subtitle /
             * CC tracks of a slot exist only if it had them at the start: spec §9). */
            if ((!strncmp(spec, "a", 1) && (!spec[1] || spec[1] == ':')) && s->n_aout < PTV_MAX_AUDIO) {
                int idx = tcnt[1]++;
                AOutSpec *a = &s->aout[s->n_aout++];
                const char *acs = og_spec(outg, "ac", 'a', idx);
                a->input = fidx; a->stream = -1; a->deferred = 1;
                av_strlcpy(a->bind_spec, spec, sizeof a->bind_spec);
                a->aenc = og_spec(outg, "c", 'a', idx); a->abr = og_spec(outg, "b", 'a', idx);
                a->filter = og_spec(outg, "filter", 'a', idx);
                a->ac = acs ? atoi(acs) : 0;
                if (verbose)
                    av_log(NULL, AV_LOG_WARNING, "[PTV-OUT] -map %s: slot %d not live — a:%d silent until it joins\n",
                           mv, fidx, idx);
            } else if (g_standby_start && spec[0] == 'v' && !tcnt[0]) {   /* T-506: this output's picture is the bound video */
                int idx = tcnt[0]++;
                s->venc = og_spec(outg, "c", 'v', idx);
                s->vbr  = og_spec(outg, "b", 'v', idx);
                if (!inputs[fidx].vspec[0] && !(s->venc && !strcmp(s->venc, "copy")))
                    av_strlcpy(inputs[fidx].vspec, spec, sizeof inputs[fidx].vspec);
            } else if (verbose && (!optional || g_standby_start))
                av_log(NULL, AV_LOG_WARNING, "[PTV-OUT] -map %s: slot %d not live — skipped (spec §9: a slot's "
                       "subtitle / CC exist only if it had them at the start)\n", mv, fidx);
            continue;
        }
        /* a spec whose LAST colon-token is numeric picks one stream (-map 0:3, -map 0:d:1);
         * a bare type letter (-map 0:d?) — or a whole-input map (-map 0, where the digit is
         * the input index, not a stream) — is a wildcard. Only picks the EPG log level. */
        {
            const char *lt = strrchr(spec, ':');
            const char *p  = lt ? lt + 1 : spec;
            int alldig = *p != 0;
            for (; *p; p++) if (*p < '0' || *p > '9') { alldig = 0; break; }
            targeted = alldig && (lt != NULL || strchr(mv, ':') != NULL);
        }
        for (si = 0; si < (int)kfmt->nb_streams; si++) {
            enum AVMediaType mt; char t; int ti, idx; const char *codec;
            if (avformat_match_stream_specifier(kfmt, kfmt->streams[si], spec) <= 0) continue;
            mt  = kfmt->streams[si]->codecpar->codec_type;
            t   = mt==AVMEDIA_TYPE_VIDEO?'v':mt==AVMEDIA_TYPE_AUDIO?'a':
                  mt==AVMEDIA_TYPE_SUBTITLE?'s':mt==AVMEDIA_TYPE_DATA?'d':'?';
            ti  = mt==AVMEDIA_TYPE_VIDEO?0:mt==AVMEDIA_TYPE_AUDIO?1:
                  mt==AVMEDIA_TYPE_SUBTITLE?2:mt==AVMEDIA_TYPE_DATA?3:4;
            idx = tcnt[ti]++;
            codec = og_spec(outg, "c", t, idx);
            /* after tcnt/og_spec so refusing EPG keeps INPUT-side -c:d:N numbering stable.
             * OUTPUT-side data numbering (copy_didx: -metadata:s:d:N/-disposition:d:N) still
             * compacts when EPG disappears — unobservable on the wire, because mpegtsenc
             * writes no metadata/disposition for DATA streams, and nothing in the fleet
             * uses d:N output specifiers. -b:d:N is never read for data at all. */
            if (data_copy_refused(kfmt->streams[si], fidx, si, targeted, verbose)) continue;
            if (g_decl_on && mt == AVMEDIA_TYPE_AUDIO) {   /* 2.3 T-543 (merged review L2): -map 0:1, -map 0 */
                av_log(NULL, AV_LOG_ERROR, "-audio_langs declares the audio: -map %s maps audio stream #%d beside it — "
                       "not allowed\n", mv, si);
                return AVERROR(EINVAL);
            }
            if (codec && !strcmp(codec, "copy")) {
                if (s->n_copy < PTV_MAX_PASS) { s->copy_any[s->n_copy] = 1; s->copy_input[s->n_copy] = fidx; s->copy[s->n_copy++] = si; }
            } else if (mt == AVMEDIA_TYPE_VIDEO && s->vstream < 0 && fidx == 0) {
                s->vstream = si; s->venc = codec; s->vbr = og_spec(outg, "b", t, idx);
                s->vdec = avcodec_find_decoder(kfmt->streams[si]->codecpar->codec_id);
            } else if (mt == AVMEDIA_TYPE_AUDIO && s->n_aout < PTV_MAX_AUDIO) {
                AOutSpec *a = &s->aout[s->n_aout++];    /* one transcoded audio track per -map */
                const char *acs = og_spec(outg, "ac", t, idx);   /* -ac:a:N output channels */
                a->input = fidx; a->stream = si; a->aenc = codec; a->abr = og_spec(outg, "b", t, idx);
                a->filter = og_spec(outg, "filter", t, idx);     /* -filter:a:N (else global -af) */
                a->ac = acs ? atoi(acs) : 0;                      /* 0 = default stereo */
                a->adec = avcodec_find_decoder(kfmt->streams[si]->codecpar->codec_id);
                if (lay) {                                        /* T-554: it waits for what the -map names; of several, */
                    int k, n = 0;
                    for (k = 0; k < (int)kfmt->nb_streams; k++)
                        n += kfmt->streams[k]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO &&
                             avformat_match_stream_specifier(kfmt, kfmt->streams[k], spec) > 0;
                    av_strlcpy(a->bind_spec, spec, sizeof a->bind_spec);   /* ... for its language and role among them */
                    a->map = n > 1 || !spec[1] ? o + 1 : 0;   /* (-map 0:a: the file knew one) */
                }
            } else if (s->n_copy < PTV_MAX_PASS) {
                s->copy_any[s->n_copy] = 1;
                s->copy_input[s->n_copy] = fidx; s->copy[s->n_copy++] = si;   /* over the cap -> copy */
            }
        }
    }
    plan_defer(inputs, s);
    return 0;
}

static int plan_resolve_and_print(int argc, char **argv)
{
    OptionParseContext octx;
    AVFormatContext *ifmt = NULL;
    OptionGroupList *outs, *ins;
    OptionGroup *outg, *ing;
    const AVDictionaryEntry *e;
    int ret, o, si, tcnt[5] = {0};

    if ((ret = split_commandline(&octx, argc, argv, ptv_options, ptv_groups,
                                 sizeof(ptv_groups)/sizeof(ptv_groups[0]))) < 0)
        return ret;
    ins = &octx.groups[1]; outs = &octx.groups[0];
    if (ins->nb_groups < 1 || outs->nb_groups < 1) {
        av_log(NULL, AV_LOG_ERROR, "need -i <input> and an output url\n");
        uninit_parse_context(&octx); return AVERROR(EINVAL);
    }
    ing = &ins->groups[0]; outg = &outs->groups[0];
    if ((ret = avformat_open_input(&ifmt, ing->arg, NULL, &ing->format_opts)) < 0) {
        av_log(NULL, AV_LOG_ERROR, "open input '%s': %s\n", ing->arg, av_err2str(ret));
        uninit_parse_context(&octx); return ret;
    }
    avformat_find_stream_info(ifmt, NULL);
    av_log(NULL, AV_LOG_INFO, "PLAN  in=%s  out=%s  fmt=%s\n",
           ing->arg, outg->arg, og_get(outg, "f") ? og_get(outg, "f") : "(guess)");
    for (o = 0; o < outg->nb_opts; o++) {
        char buf[64]; int optional, matched = 0; const char *spec;
        if (strcmp(outg->opts[o].key, "map")) continue;
        if (outg->opts[o].val[0] == '[') {
            av_log(NULL, AV_LOG_INFO, "  map %-9s -> filter output (ladder phase, not yet wired)\n",
                   outg->opts[o].val);
            continue;
        }
        spec = map_spec(outg->opts[o].val, buf, sizeof buf, &optional, NULL);
        for (si = 0; si < (int)ifmt->nb_streams; si++) {
            enum AVMediaType mt; char t; int ti, idx; const char *codec, *br;
            if (avformat_match_stream_specifier(ifmt, ifmt->streams[si], spec) <= 0) continue;
            matched++;
            mt = ifmt->streams[si]->codecpar->codec_type;
            t  = mt==AVMEDIA_TYPE_VIDEO?'v':mt==AVMEDIA_TYPE_AUDIO?'a':
                 mt==AVMEDIA_TYPE_SUBTITLE?'s':mt==AVMEDIA_TYPE_DATA?'d':'?';
            ti = mt==AVMEDIA_TYPE_VIDEO?0:mt==AVMEDIA_TYPE_AUDIO?1:
                 mt==AVMEDIA_TYPE_SUBTITLE?2:mt==AVMEDIA_TYPE_DATA?3:4;
            idx = tcnt[ti]++;
            codec = og_spec(outg, "c", t, idx);
            br    = og_spec(outg, "b", t, idx);
            /* same predicate as the real plan (incl. the PTV_ALLOW_EPG_COPY override) so the
             * PTV_PLAN_DEBUG output can never diverge from what the encoder actually does */
            if (data_copy_refused(ifmt->streams[si], 0, si, 0, 0))
                av_log(NULL, AV_LOG_INFO, "  map %-9s -> in#%d %-9s : SKIPPED (EPG/EIT never copied)\n",
                       outg->opts[o].val, si, av_get_media_type_string(mt));
            else if (codec && !strcmp(codec, "copy"))
                av_log(NULL, AV_LOG_INFO, "  map %-9s -> in#%d %-9s : COPY (passthrough)\n",
                       outg->opts[o].val, si, av_get_media_type_string(mt));
            else
                av_log(NULL, AV_LOG_INFO, "  map %-9s -> in#%d %-9s : ENCODE %s%s%s\n",
                       outg->opts[o].val, si, av_get_media_type_string(mt),
                       codec ? codec : "(default)", br ? " @" : "", br ? br : "");
        }
        if (!matched)
            av_log(NULL, optional ? AV_LOG_INFO : AV_LOG_WARNING,
                   "  map %-9s -> no match%s\n", outg->opts[o].val, optional ? " (optional)" : " (REQUIRED!)");
    }
    av_log(NULL, AV_LOG_INFO, "  video filter: %s\n",
           og_get(outg,"filter:v") ? og_get(outg,"filter:v") :
           og_get(outg,"vf") ? og_get(outg,"vf") : "(none)");
    e = NULL; while ((e = av_dict_iterate(outg->codec_opts, e)))
        av_log(NULL, AV_LOG_INFO, "  enc-opt  %s=%s\n", e->key, e->value);
    e = NULL; while ((e = av_dict_iterate(outg->format_opts, e)))
        av_log(NULL, AV_LOG_INFO, "  mux-opt  %s=%s\n", e->key, e->value);
    avformat_close_input(&ifmt);
    uninit_parse_context(&octx);
    return 0;
}

/* ffmpeg-style startup banner: product name + FFmpeg build id + lib versions.
 * Emitted via av_log (so the [timestamp] prefix and -loglevel gating apply, like
 * the rest of the output); suppressed by -hide_banner. */
static void ptv_show_banner(void)
{
    av_log(NULL, AV_LOG_INFO, "Perception TV Encoder (ptvencoder) %s  FFmpeg %s\n", PTVENCODER_VERSION, av_version_info());
    av_log(NULL, AV_LOG_INFO, "  libavutil      %u.%u.%u\n",
           AV_VERSION_MAJOR(avutil_version()), AV_VERSION_MINOR(avutil_version()), AV_VERSION_MICRO(avutil_version()));
    av_log(NULL, AV_LOG_INFO, "  libavcodec     %u.%u.%u\n",
           AV_VERSION_MAJOR(avcodec_version()), AV_VERSION_MINOR(avcodec_version()), AV_VERSION_MICRO(avcodec_version()));
    av_log(NULL, AV_LOG_INFO, "  libavformat    %u.%u.%u\n",
           AV_VERSION_MAJOR(avformat_version()), AV_VERSION_MINOR(avformat_version()), AV_VERSION_MICRO(avformat_version()));
    av_log(NULL, AV_LOG_INFO, "  libavfilter    %u.%u.%u\n",
           AV_VERSION_MAJOR(avfilter_version()), AV_VERSION_MINOR(avfilter_version()), AV_VERSION_MICRO(avfilter_version()));
    av_log(NULL, AV_LOG_INFO, "  libswresample  %u.%u.%u\n",
           AV_VERSION_MAJOR(swresample_version()), AV_VERSION_MINOR(swresample_version()), AV_VERSION_MICRO(swresample_version()));
}

int main(int argc, char **argv)
{
    OptionParseContext octx;
    OptionGroupList *ins;
    OptionGroupList *outs;
    const char *fcomplex = NULL, *hwdev = NULL;
    int mode = -1, ret, gi, hide_banner = 0;

    g_t_start_us = av_gettime_relative();   /* 2.0.0 [PTV-START] */
    g_plan_argv = argv;
    g_plan_only = !!getenv("PTV_PLAN_ONLY");   /* 2.4.1 T-554: asked by a running channel (plan_ask) */
    if (g_plan_only) {                       /* nothing of the channel's: not its sockets, not its files */
        const char *p = getenv("PTV_PLAN_LIVE");
        const long top = sysconf(_SC_OPEN_MAX);
        int fd, k, n, d, fo;
        for (fd = 3; fd < (top > 0 ? FFMIN(top, 65536) : 65536); fd++)
            close(fd);
        for (; p && sscanf(p, "%d:%d/%d:%d", &k, &n, &d, &fo) == 4; p = (p = strchr(p, ',')) ? p + 1 : NULL)
            if (k >= 0 && k < PTV_MAX_INPUT) {
                g_plan_live[k].set = 1 + (p[strcspn(p, "h,")] == 'h');
                g_plan_live[k].fo  = fo;
                g_plan_live[k].r   = (AVRational){ n, d };
            }
    }
    init_dynload();
    av_log_set_level(AV_LOG_INFO);
    g_diag = !!getenv("PTV_DIAG");
    if (getenv("PTV_REPRIME")) g_reprime = 1;     /* fast buffer re-prime after a glue (default ON since v0.9.10; kept for compat) */
    if (getenv("PTV_NO_REPRIME")) g_reprime = 0;
    if (getenv("PTV_TL_OPEN_MS") && atoi(getenv("PTV_TL_OPEN_MS")) > 0)
        g_tl_open_us = atoi(getenv("PTV_TL_OPEN_MS")) * 1000LL;
    if (getenv("PTV_NO_ADAPTIVE")) g_adapt_cushion = 0;   /* fixed preroll target (pre-0.9.10 behavior) */
    /* PTV_CUSHION_MS parse moved to resolve_cushions() (0.9.18 M1) */
    if (getenv("PTV_NO_GENLOCK")) g_genlock = 0; /* v0.9.0: revert to free-run nominal pacing (+ old 350ms prime) = byte-identical */
    if (getenv("PTV_WUCR")) g_wucr = 1;          /* legacy opt-in (WUCR is the default since v0.9.10); its startup
                                                 * line was removed in 2.0.0 */
    if (getenv("PTV_NO_WUCR")) g_wucr = 0;       /* v0.9.10: WUCR default-on; revert to genlock/free-run */
    if (getenv("PTV_NO_GENLOCK_GUARD")) g_genlock_guard = 0;  /* v0.9.4: revert to the unbounded ±1%-gate FLL (A/B the runaway) */
    /* 0.9.18.7: PTV_GENLOCK_MAX_PPM / PTV_GENLOCK_REJECT_PPM / PTV_GENLOCK_WINDOW_MS /
     * PTV_GENLOCK_EMA_SHIFT internalized at the production defaults (300ppm / 700ppm / 3000ms / 6)
     * — see the g_gl_* declarations. The reject >= 2*max invariant holds statically (734 >= 2*314). */
    if (getenv("PTV_NO_REANCHOR")) g_reanchor = 0;   /* keep stale dup skew across outages (A/B) */
    if (getenv("PTV_NO_DISCONT")) g_discont = 0;     /* A/B: don't absorb source PTS discontinuities */
    if (getenv("PTV_NO_ADECWD")) g_adecwd = 0;       /* 1.0.1: disable the audio decode-death watchdog (error TOLERANCE stays on) */
    if (getenv("PTV_NO_ADTS_SPLIT")) g_adts_split = 0;     /* 1.0.1-pre19.1: revert the broken-phase probe/stamp fix (pre19 ticking) */
    if (getenv("PTV_NO_TOLERANT_DEC")) g_tolerant_dec = 0; /* 1.0.1-pre19.1: strict lavc AAC everywhere (pre-#38) */
    if (getenv("PTV_NO_ACHOP_REBUILD")) g_achop = 0; /* 1.0.1-pre19 #46: disable the sustained-chop full-path rebuild escape */
    { const char *e = getenv("PTV_ACHOP_ERRS_MIN");  if (e && atoi(e) > 0) g_achop_errs_min  = atoi(e); }
    { const char *e = getenv("PTV_ACHOP_SHEDS_MIN"); if (e && atoi(e) > 0) g_achop_sheds_min = atoi(e); }
    { const char *e = getenv("PTV_ACHOP_SUST_MIN");  if (e && atoi(e) > 0) g_achop_sust_min  = atoi(e); }
    { const char *e = getenv("PTV_ACHOP_RELIMIT_S"); if (e && atoi(e) > 0) g_achop_relimit_us = (int64_t)atoi(e) * 1000000; }
    if (getenv("PTV_NO_ANCHOR_HEADFILL")) g_anchor_headfill = 0;   /* 1.0.1: revert to first-packet-at-first_audio−h0 birth */
    /* 0.9.18.7: PTV_GAP_MIN_MS internalized (700ms — g_gap_min_us) */
    { const char *wg = getenv("PTV_WRAP_GUARD_S"); if (wg && atoi(wg) > 0) g_wrap_guard_us = (int64_t)atoi(wg) * 1000000; }  /* v0.9.16.1 wrap-guard threshold override (TEST ONLY) */
    if (getenv("PTV_NVENC_SERIALIZE")) g_nvenc_serialize = 1;  /* v0.9.16.5 scale fix B2 (opt-in): one process-wide mutex around video encoder calls — cuts concurrent NVIDIA RM-lock callers 6->1 per process */
    { const char *ag = getenv("PTV_AGLUE_MS");     if (ag) g_aglue_ms = atoi(ag); }          /* v0.9.16.3 label-step glue threshold; 0 disables */
    if (getenv("PTV_NO_CONVCAP")) g_convcap = 0;   /* 1.0.1-pre23 revert: above-cap steps all hand to aresample again
                                                    * (the #60 unbounded swr_inject_silence ladder — A/B only) */
    { const char *s = getenv("PTV_CONV_CAP_S");  if (s && atoi(s) > 0) g_conv_cap_us  = (int64_t)atoi(s) * 1000000; }
    { const char *s = getenv("PTV_SEAM_PARK_S"); if (s && atoi(s) > 0) g_seam_park_us = (int64_t)atoi(s) * 1000000; }  /* TEST ONLY (G4) */
    if (getenv("PTV_NO_DMGSTAT")) g_dmgstat = 0;   /* 2.0.2 T-402: learn steps / cadence across corrupt discards (old) */
    if (getenv("PTV_NO_RLCHECK")) g_rlcheck = 0;   /* 2.0.1 T-087: relabel content check off */
    if (getenv("PTV_NO_RLUNDO")) g_rlundo = 0;     /* 2.0.2 T-395: keep a silent no-verdict audio erase (2.0.1 behaviour) */
    if (getenv("PTV_RSCAL")) g_rs_cal = 1;             /* 2.2.3-pre5 T-534: the T-488 calibration back on (A/B only) */
    if (getenv("PTV_NO_RSCAL")) g_rs_cal = 0;          /* 2.2.1 T-488 */
    if (getenv("PTV_NO_B2STEP")) g_synchk_step = 0;  /* 2.2.1 T-480 step 5: the sync check observes only (rc5) */
    if (getenv("PTV_NO_SYNCCHK")) g_synchk = 0;    /* 2.2.1 T-480: no [PTV-SYNCCHK] lines (it only observes) */
    if (getenv("PTV_RL_RELABEL_MAX")) g_rl_relabel_max = atof(getenv("PTV_RL_RELABEL_MAX"));   /* 2.0.2 T-391 */
    if (getenv("PTV_NO_VOUTLIER")) g_voutlier = 0; /* 2.0.1 T-383: video timestamp outlier restamp off */
    { const char *s = getenv("PTV_RSCORR_SLEW_FAST");     if (s) g_rscorr_slew_fast = atoi(s) > 0 ? atoi(s) : 0; }  /* 0 = disabled (always the base clamp) */
    if (getenv("PTV_NO_MUXGUARD")) g_muxguard = 0;   /* 1.0.1-pre26: disable the survive-first backward-dts mux backstop (pre24 EINVAL-exit behavior) */
    { const char *s = getenv("PTV_MUXTEST_BACK_AT_S"); if (s && atoi(s) > 0) g_muxtest_back_at_us = (int64_t)atoi(s) * 1000000; }  /* TEST ONLY (pre26 gates) */
    { const char *s = getenv("PTV_MUXTEST_BACK_MS");   if (s && atoi(s) > 0) g_muxtest_back_ms = atoi(s); }                        /* TEST ONLY (pre26 gates) */
    { const char *s = getenv("PTV_MUXTEST_BACK_HOLD_S"); if (s && atoi(s) > 0) g_muxtest_back_hold_us = (int64_t)atoi(s) * 1000000; }  /* TEST ONLY (pre27 #62 GF gate) */
    { const char *s = getenv("PTV_MUXTEST_BACK_TYPE");                                                                                 /* TEST ONLY (pre27 #62 GH gate) */
      if (s) g_muxtest_back_type = s[0] == 's' ? AVMEDIA_TYPE_SUBTITLE :
                                   s[0] == 'd' ? AVMEDIA_TYPE_DATA : AVMEDIA_TYPE_AUDIO; }
    if (getenv("PTV_MUXDIAG")) g_muxdiag = 1;        /* pre26 D3: gated emission-point backward-label instrumentation */
    { const char *s = getenv("PTV_CCTEST_REBASE_AT_S");                                                        /* TEST ONLY (pre5 rebase-survival gate) */
      if (s && atof(s) > 0) {
          g_cctest_rebase_at_us = (int64_t)(atof(s) * 1000000);
          av_log(NULL, AV_LOG_WARNING,
                 "[PTV-CCTEST] PTV_CCTEST_REBASE_AT_S=%s — ONE forced subtitle baseline rebase "
                 "at that output time. TEST ONLY: never set this in production.\n", s);
      } }
    { const char *s = getenv("PTV_TEST_VDEC_RFERR_EVERY");                                                     /* TEST ONLY (T-390) */
      if (s && atoi(s) > 0) {
          g_test_vdec_rferr = atoi(s);
          av_log(NULL, AV_LOG_WARNING, "[PTV-TEST] every %dth video decoder output reports an error — TEST ONLY\n",
                 g_test_vdec_rferr);
      } }
    { const char *s = getenv("PTV_CCTEST_CORRUPT_EVERY");                                                      /* TEST ONLY (F6 gate) */
      if (s && atoi(s) > 0) {
          g_cctest_corrupt = atoi(s);
          /* Announce it: a knob that silently rewrites frame flags and leaves no trace in the
           * log is indistinguishable from a real decode fault when someone reads the run later. */
          av_log(NULL, AV_LOG_WARNING,
                 "[PTV-CCTEST] marking every %dth decoded video frame corrupt — TEST ONLY\n",
                 g_cctest_corrupt);
      } }
    if (getenv("PTV_NO_MUXTOL")) g_muxtol = 0;       /* 1.0.1-pre27 #62: any mux write error = fatal (pre26 behavior) */
    { const char *s = getenv("PTV_MUXFAIL_SIM");     /* TEST ONLY (pre27 #62 gates): <errno>:<start_s>:<dur_s> */
      if (s) {
          char name[16] = ""; int st = 0, du = 0;
          if (sscanf(s, "%15[a-z]:%d:%d", name, &st, &du) == 3 && st >= 0 && du > 0)
              g_muxfail_sim_err = !strcmp(name, "enomem") ? AVERROR(ENOMEM) :
                                  !strcmp(name, "eagain") ? AVERROR(EAGAIN) :
                                  !strcmp(name, "einval") ? AVERROR(EINVAL) : 0;
          if (g_muxfail_sim_err) {
              g_muxfail_sim_from_us = (int64_t)st * 1000000;
              g_muxfail_sim_to_us   = g_muxfail_sim_from_us + (int64_t)du * 1000000;
          } else
              av_log(NULL, AV_LOG_WARNING, "[PTV-MUXTOL] bad PTV_MUXFAIL_SIM '%s' "
                     "(want enomem|eagain|einval:<start_s>:<dur_s>) — ignored\n", s);
      } }
    { const char *s = getenv("PTV_NOVIDEO_EXIT_S"); if (s) g_novideo_exit_us = (int64_t)atoll(s) * 1000000; }  /* 1.0.1-pre23 startup sanity; 0 disables */
    /* 0.9.18.7: PTV_AGLUE_MAX_MS (1000ms) / PTV_DISCONT_MS (1000ms) / PTV_DISCONT_BACK_MS (80ms)
     * internalized — see g_aglue_max_ms / g_discont_ms / g_discont_back_ms */
    if (getenv("PTV_NO_PROG_OFF")) g_prog_off = 0;   /* P2: A/B — sparse copied streams get 33-bit wrap only (v0.6.23) */
    /* 0.9.18.7: PTV_PROGOFF_DEBOUNCE_MS internalized (1000ms — g_progoff_debounce_us) */
    if (getenv("PTV_NO_DUKF")) g_drop_until_kf = 0;  /* P2 2b: A/B — decode the post-splice corruption burst (v0.6.23) */
    /* 0.9.18.7: PTV_DUKF_ESCAPE_MS (5000ms) / PTV_DUKF_MIN_MS (1000ms) internalized —
     * see g_dukf_escape_us / g_dukf_min_ms */
    if (getenv("PTV_NO_AUDIO_FOLLOW")) g_audio_follow = 0;  /* A/B: multiview audio uses old floored/capped async skew */
    if (getenv("PTV_NO_H0_AT_DISPLAY")) g_h0_at_display = 0; /* A/B: multiview anchors h0 at first DECODE, not first DISPLAY */
    /* PTV_PREROLL_MS / PTV_VIDEOQ / PTV_CUSHION_MAX_MS / PTV_BANK_DECAY_S parses moved to resolve_cushions() (0.9.18 M1) */
    if (getenv("PTV_AUTOBANK") && atoi(getenv("PTV_AUTOBANK")) > 0) g_autobank = 1;   /* 2.3.0-pre6 T-589: opt-in */
    if (getenv("PTV_NO_AUTOBANK")) g_autobank = 0;
    if (getenv("PTV_NO_MV_CCVMAP")) g_mv_ccvmap = 0;   /* 2.0.2 T-396 */
    if (getenv("PTV_NO_VMAP")) g_vmap = 0;            /* 2.0.0 T-100: copies + captions on the read-time skew again */
    {   /* 2.0.0 T-103: pinned output delay (default: the bank ceiling, resolved where it is used) */
        const char *md = getenv("PTV_MAX_DELAY_MS");
        if (md)
            g_max_delay_us = (int64_t)atoll(md) * 1000;
    }   /* v0.9.14: revert to advisor-only (manual PTV_PREROLL_MS recipe) */
    if (getenv("PTV_NO_CLOCKFOLLOW")) g_clockfollow = 0;   /* v0.9.15: never follow a large source-clock offset (buffers pin + resampler churns on such sources) */
    if (getenv("PTV_SRCPER_MIN")) g_srcper_min = 1;         /* 2.2.2 T-512: the T-413 learner as before (the shortest step) */
    if (getenv("PTV_NO_VPHASE")) g_vphase = 0;              /* 2.2.2 T-499 kill switch: the sound stays on the label, as 2.2.1 */
    if (getenv("PTV_TEST_VPH_BIAS")) {                      /* T-499 test hook: every placement by the picture moves by B us */
        g_vph_bias_us = atoll(getenv("PTV_TEST_VPH_BIAS"));
        atomic_store(&g_vph_tgt_us, g_vphase ? g_vph_bias_us : 0);
    }
    /* PTV_FRAMEQ stays HERE (not resolve_cushions()): the multiview hold.q alloc consumes
     * g_frameq_cap before resolve_cushions() runs in transcode() setup (0.9.18 M1). */
    { const char *bp = getenv("PTV_FQ_BP"); if (bp && !atoi(bp)) g_fq_bp = 0; }   /* 2.2.1 T-482 */
    { const char *fq = getenv("PTV_FRAMEQ"); if (fq && atoi(fq) > 0) { int v = atoi(fq); if (v < PTV_FRAME_QDEPTH) v = PTV_FRAME_QDEPTH; if (v > 1024) v = 1024; g_frameq_cap = v; } }   /* frame_q (decode->output) capacity; raise + deep PTV_PREROLL_MS to absorb an ad-break decode-rate dip (AWE) */
    {   /* 0.9.16.5 postmortem guard: a frame_q deeper than the NVENC registration cache makes every
         * frame past the cache evict+re-register = 2 RM WRITE ioctls/frame/rung — at fleet scale that
         * was the RM rwlock spiral. Cache is 512 (v2 patch 0003) unless PTV_NVENC_REG_CAP lowers it;
         * an unpatched libavcodec is 64 and cannot be detected from here — patch 0003 is assumed. */
        int reg = 512; const char *rc = getenv("PTV_NVENC_REG_CAP");
        if (rc && atoi(rc) > 0) { reg = atoi(rc); if (reg < 64) reg = 64; if (reg > 512) reg = 512; }
        if (g_frameq_cap + 32 > reg)
            av_log(NULL, AV_LOG_WARNING,
                   "PTV_FRAMEQ %d (+in-flight margin) exceeds the NVENC registration cache (%d) — expect per-frame registration thrash; lower PTV_FRAMEQ or raise PTV_NVENC_REG_CAP\n",
                   g_frameq_cap, reg);
    }
    if (getenv("PTV_NO_EXACTTICK")) g_exacttick = 0;   /* revert to integer-us tick content index (the ~10ppm NTSC drift) */
    if (getenv("PTV_NO_PULLDOWN"))  g_pulldown = 0;    /* v0.9.11: revert telecine-aware emit (film segments back to dup-fill) */
    if (getenv("PTV_NO_CADDISARM")) g_cad_disarm = 0;  /* v0.9.18.1 M7: revert to flag-only pulldown disarm (dropouts drain frame_q again) */
    if (getenv("PTV_NO_MV_EXACTTICK")) g_mv_exacttick = 0;  /* v0.9.12: revert mv measurement axes to integer tick (re-enables the enforced ~10ppm mosaic drift) */
    if (getenv("PTV_NO_RESIDENCE")) g_mv_residence = 0;
    if (getenv("PTV_NO_AGLUE_CEIL"))   g_aglue_ceil = 0;     /* pre17 fix round: unbounded refused-step pursuit (pre-Fashion posture) */
    /* genlock preroll default + the three deep-prime side-cars moved to resolve_cushions() (0.9.18 M1) */
    if (getenv("PTV_KEEP_CORRUPT")) g_discardcorrupt = 0;   /* keep AV_PKT_FLAG_CORRUPT video packets (don't +discardcorrupt) */
    if (getenv("PTV_NO_DELIVERY")) g_delivery = 0;          /* §7.5a: disable the A/V delivery-alignment gate (audio sent direct = v0.6.23) */
    if (getenv("PTV_NO_VDELIVERY")) g_vdelivery = 0;        /* §7.5b (pre12): disable the symmetric EARLY-VIDEO hold (video sent direct = pre11 wire) */
    if (getenv("PTV_DELIVERY_MV")) g_delivery_mv = 1;       /* pre-0.9.12.1 opt-in — now the default; kept as a harmless no-op for existing configs */
    if (getenv("PTV_NO_DELIVERY_MV")) g_delivery_mv = 0;    /* v0.9.12.1: revert multiview to ungated wire staging (sync_check-visible audio lead) */
    /* PTV_DELIVERY_CAP_MS / PTV_DELIVERY_MAXQ override parses moved to resolve_cushions() (0.9.18 M1) */
    /* 0.9.18.7: PTV_AF_ACQUIRE_MS (100ms) / PTV_AF_RATE_MS_S (10) internalized —
     * see g_af_acquire_us / g_af_rate_us */
    { const char *ts = getenv("PTV_TEST_TL_MIN_S"); if (ts && atoi(ts) > 0) g_tl_min_us = FFMIN(atoi(ts), 60) * 1000000LL; }
    { const char *ts = getenv("PTV_TEST_VDEC_STALL_S"); if (ts && atoi(ts) > 0) g_test_vdec_stall_us = (int64_t)atoi(ts) * 1000000; }   /* TEST-ONLY: [PTV-STALL] live-fire */
    { const char *ts = getenv("PTV_TEST_VDEC_STALL_AT_S"); if (ts && atoi(ts) >= 0) g_test_vdec_stall_at_us = (int64_t)atoi(ts) * 1000000; }   /* TEST-ONLY (pre23): stall trigger time; 0 = startup wedge */
    /* 0.9.18.7: PTV_PLL_EMA_SHIFT (7) / PTV_PLL_TAU_MS (5000) / PTV_PLL_ACQUIRE_MS (40) /
     * PTV_PLL_ACQUIRE_N (32) / PTV_PLL_REFRACTORY_MS (12000) / PTV_PLL_NOISE_K (3) /
     * PTV_PLL_DEV_SHIFT (9) internalized — see the g_pll_* declarations */
    if (getenv("PTV_NO_QSHED"))    g_qshed    = 0;   /* 1.0.1-pre8 (a): revert to per-packet tail-drop on video_q overflow (the #32 fragmenter; A/B only) */
    if (getenv("PTV_NO_RATCHREL")) g_ratchrel = 0;   /* 1.0.1-pre8 (b): keep the bank decay even under the starvation contradiction */
    if (getenv("PTV_NO_SELFHEAL")) g_selfheal = 0;   /* 1.0.1-pre8 (c): no internal re-prime on sustained starvation */
    { const char *rs = getenv("PTV_RSYNC_SENSE"); if (rs && !atoi(rs)) g_rsync_sense = 0; }  /* 1.0.1-pre9: passive residual sensor default ON; =0 disables */
    /* 1.0.1-pre14 residual-sync corrector: DEFAULT ON (owner-directed 2026-07-17 — parked and
     * byte-inert on a healthy channel, so every channel runs it unmodified); PTV_NO_RSYNC_CORR=1
     * is the permanent kill switch; sensor off implies corrector off (it is the only input). */
    if (getenv("PTV_NO_RSYNC_CORR") || !g_rsync_sense) g_rsync_corr = 0;
    /* 1.0.1-pre15 glue classification (#33): one revert for the whole classifier. The §3
     * silence-fill is OPT-IN on top (observability-first rollout, owner call); the acorrupt
     * counters/[PTV-ADISC] stay on under every switch (unconditional observability). */
    if (getenv("PTV_NO_GLUECLASS")) g_glueclass = 0;
    if (getenv("PTV_NO_HSTICK_FILTER")) g_hstick_filter = 0;   /* 1.0.1-pre18 #51a: hs-tick steps count as corrector events again */
    if (getenv("PTV_NO_RSCORR_CEIL")) g_rscorr_ceil = 0;       /* 1.0.1-pre18 #51b: no starvation-ceiling engage */
    if (getenv("PTV_NO_VRESIZE")) g_vresize = 0;              /* T-406: a lasting size change exits 4 for a re-probe again */
    if (getenv("PTV_NO_CEIL_LEDGER")) g_ceil_ledger = 0;       /* 2.0.2: ceiling flatness on the whole R again */
    { const char *s = getenv("PTV_RSCORR_CEIL_MIN"); if (s && atoi(s) > 0) g_rscorr_ceil_us = (int64_t)atoi(s) * 60000000; }  /* #51b ceiling, minutes */
    if (getenv("PTV_NO_PERSTREAM_WM")) g_perstream_wm = 0;     /* 1.0.1-pre18: §7.5b back to the aggregate (least-delayed) key */
    if (getenv("PTV_NO_REBUILD_REANCHOR")) g_rebuild_reanchor = 0;  /* 1.0.1-pre20: AFMT rebuild carries the old base again (residual + corrector walk) */
    if (getenv("PTV_NBS_FILL") && g_glueclass) g_nbs_fill = 1;
    if (getenv("PTV_NO_SRC_FILL")) g_hold_fill = 0;   /* 2.0.0-pre6 kill switch: no fill while holding */
    if (getenv("PTV_NO_COPY_GAPFILL")) g_copy_gapfill = 0;   /* 2.0.0-pre9.4 kill switch */
    if (getenv("PTV_CC_NO_REWRAP")) g_cc_rewrap = 0;   /* 2.0.0 T-023(b) */
    { const char *hc = getenv("PTV_HOLD_CLEAN_MS"); if (hc) g_hold_clean_us = (int64_t)atoi(hc) * 1000; }   /* 2.0.0 T-324 */
    if (getenv("PTV_NO_RUNG_FOLLOW")) g_rung_follow = 0;   /* 2.2.2 T-498 kill switch: every rung its own clock again */
    if (getenv("PTV_REPRIME_QUIET")) g_reprime_quiet_off = 0;   /* 2.2.1 T-472 kill switch */     /* 2.2.1 T-472 kill switch: a rejoin starts on an empty frame queue */
    { const char *s = getenv("PTV_GLUE_HTOL_PCT");     if (s && atoi(s) > 0) g_glue_htol = atoi(s); }             /* tuning knob (G4) */
    { const char *s = getenv("PTV_NBS_QUANTUM_MS");    if (s && atoi(s) > 0) g_nbs_quantum_us = (int64_t)atoi(s) * 1000; }  /* TEST ONLY (G8) */
    { const char *s = getenv("PTV_BORN_SILENT_MS");    if (s && atoi(s) >= 0) g_born_silent_us = (int64_t)atoi(s) * 1000; }  /* T-470 */
    /* TEST-ONLY overrides (PTV_WRAP_GUARD_S precedent): shorten the dwell/quiet windows or move
     * the band/slew so the F-gate fixtures can exercise storm/authority paths in bounded wall
     * time. NEVER set in production — the 5min/3min/80ms/2ms/s defaults are the owner-approved
     * §4/§6 numbers. */
    { const char *s = getenv("PTV_RSCORR_ENGAGE_MS"); if (s && atoi(s) > 0) g_rscorr_engage_us = (int64_t)atoi(s) * 1000; }
    { const char *s = getenv("PTV_RSCORR_DWELL_S");   if (s && atoi(s) > 0) g_rscorr_dwell_us  = (int64_t)atoi(s) * 1000000; }
    { const char *s = getenv("PTV_RSCORR_QUIET_S");   if (s && atoi(s) > 0) g_rscorr_quiet_us  = (int64_t)atoi(s) * 1000000; }
    { const char *s = getenv("PTV_RSCORR_SLEW");      if (s && atoi(s) > 0) g_rscorr_slew_us_s = atoi(s); }
    if (getenv("PTV_NO_AENC_SHARE")) g_aenc_share = 0;  /* one audio encoder per rung (pre-1.2.0 behaviour) */
    if (getenv("PTV_NO_CC"))       g_cc       = 0;   /* CC->teletext kill switch: ignore -cc_extract entirely (byte-inert output) */
    if (getenv("PTV_NO_CUSHREL"))  g_cushrel  = 0;   /* 1.0.1-pre10 (e): keep the 6h zero-starvation cushion decay even under the contradiction */
    if (getenv("PTV_NO_CATCHGOV")) g_catchgov = 0;   /* 1.0.1-pre10 (f): deficit-recovery decode back to device max (the 2.2x catch-up bursts) */
    if (!getenv("PTV_NO_PHASEJIT")) {                /* 1.0.1-pre10 (g): per-PID +/-20% shed/heal cycle jitter (deterministic per PID) */
        unsigned jh = (unsigned)getpid() * 2654435761u;   /* Knuth multiplicative hash — spreads adjacent PIDs */
        g_jit_milli = 800 + (int)(jh % 401u);             /* 800..1200 = x0.8..x1.2 */
        /* rr10 advisory 3: multiview slots within ONE process share this jitter value BY
         * DESIGN — the target is de-phasing co-located INSTANCES on a shared device; slots
         * inside one instance already de-phase through their independent input timing. */
    }
    if (getenv("PTV_DEGRADED"))    g_degraded = 1;   /* 1.0.1-pre10 (h): opt-in sustained-deficit every-Kth-GOP admission */
    { const char *s = getenv("PTV_SLOW_US"); g_slow = s ? atoi(s) : 0; }
    { const char *s = getenv("PTV_SLOW_DEC_US"); g_slow_dec = s ? atoi(s) : 0;   /* 1.0.1-pre8 stress knob (slow-NVDEC stand-in) */
      if (g_slow_dec) {
          const char *fr = getenv("PTV_SLOW_DEC_FROM_S"), *fo = getenv("PTV_SLOW_DEC_FOR_S");
          int64_t nw0 = av_gettime_relative();
          g_slow_dec_on_us  = nw0 + (fr ? (int64_t)atoi(fr) * 1000000 : 0);
          g_slow_dec_off_us = fo ? g_slow_dec_on_us + (int64_t)atoi(fo) * 1000000 : 0;
      } }
    av_log_set_flags(AV_LOG_SKIP_REPEATED);   /* 2.0.0: collapse identical consecutive lines (as the ffmpeg CLI) */
    if (getenv("PTV_LOG_TS") && atoi(getenv("PTV_LOG_TS")))   /* native [timestamp] log prefix */
        av_log_set_callback(ptv_log_ts_callback);

    if (argc >= 2 && (!strcmp(argv[1], "-version") || !strcmp(argv[1], "--version"))) {
        printf("Perception TV Encoder (ptvencoder) %s  FFmpeg %s\n", PTVENCODER_VERSION, av_version_info());
        printf("  libavutil      %u.%u.%u\n", AV_VERSION_MAJOR(avutil_version()),
               AV_VERSION_MINOR(avutil_version()), AV_VERSION_MICRO(avutil_version()));
        printf("  libavcodec     %u.%u.%u\n", AV_VERSION_MAJOR(avcodec_version()),
               AV_VERSION_MINOR(avcodec_version()), AV_VERSION_MICRO(avcodec_version()));
        printf("  libavformat    %u.%u.%u\n", AV_VERSION_MAJOR(avformat_version()),
               AV_VERSION_MINOR(avformat_version()), AV_VERSION_MICRO(avformat_version()));
        printf("  libavfilter    %u.%u.%u\n", AV_VERSION_MAJOR(avfilter_version()),
               AV_VERSION_MINOR(avfilter_version()), AV_VERSION_MICRO(avfilter_version()));
        printf("  libswresample  %u.%u.%u\n", AV_VERSION_MAJOR(swresample_version()),
               AV_VERSION_MINOR(swresample_version()), AV_VERSION_MICRO(swresample_version()));
        return 0;
    }
    if (argc >= 2 && (!strcmp(argv[1], "-h") || !strcmp(argv[1], "--help"))) {
        show_help_default(NULL, NULL); return 0;
    }
    if (argc >= 2 && !strcmp(argv[1], "-log-legend")) {   /* full description of every log field/line */
        ptv_print_log_legend(); return 0;
    }
    if (ptv_decl_expand(&argc, &argv) < 0)     /* 2.3 T-543: -audio_langs → one declared audio rule per language */
        return 1;
    if (getenv("PTV_PARSE_DEBUG"))   /* validate the ffmpeg-style parser, then exit */
        return ptv_parse_and_print(argc, argv) < 0 ? 1 : 0;
    if (getenv("PTV_PLAN_DEBUG"))    /* resolve -map/-c against the input, print plan, exit */
        return plan_resolve_and_print(argc, argv) < 0 ? 1 : 0;

    /* ffmpeg-style: split argv into the input (-i) group + output (url) group(s) */
    if (ptv_ladder_expand(&argc, &argv) < 0)   /* 2.2: -ladder → one output block per rung (spec §16) */
        return 1;
    if (split_commandline(&octx, argc, argv, ptv_options, ptv_groups,
                           sizeof(ptv_groups)/sizeof(ptv_groups[0])) < 0) {
        av_log(NULL, AV_LOG_ERROR, "command parse failed\n"); return 1;
    }
    for (gi = 0; gi < octx.global_opts.nb_opts; gi++) {
        if (!strcmp(octx.global_opts.opts[gi].key, "nostats")) g_stats = 0;        /* honor -nostats */
        if (!strcmp(octx.global_opts.opts[gi].key, "filter_complex"))              /* shared split graph */
            fcomplex = octx.global_opts.opts[gi].val;
        if (!strcmp(octx.global_opts.opts[gi].key, "init_hw_device"))              /* cuda=cuda:N -> GPU N */
            hwdev = octx.global_opts.opts[gi].val;
        if (!strcmp(octx.global_opts.opts[gi].key, "stats_period")) {              /* progress-line interval */
            int64_t p; if (av_parse_time(&p, octx.global_opts.opts[gi].val, 1) >= 0 && p > 0) g_stats_period_us = p;
        }
        if (!strcmp(octx.global_opts.opts[gi].key, "hide_banner")) hide_banner = 1; /* suppress startup banner */
        if (!strcmp(octx.global_opts.opts[gi].key, "start_on")) {                   /* 2.0.0-pre2 */
            g_start_on = octx.global_opts.opts[gi].val;
            g_start_on_set = 1;
            if (strcmp(g_start_on, "video") && strcmp(g_start_on, "any") && strcmp(g_start_on, "all")) {
                av_log(NULL, AV_LOG_ERROR, "-start_on %s: %s\n", g_start_on,
                       !strcmp(g_start_on, "now") ? "not supported; supported: video (single input), any|all (mosaic)"
                                                  : "unknown value (video|any|all)");
                uninit_parse_context(&octx); return 1;
            }
        }
        if (!strcmp(octx.global_opts.opts[gi].key, "slot_wait")) {                  /* 2.0.2 T-386 */
            const char *v = octx.global_opts.opts[gi].val;
            if (!strcmp(v, "inf")) g_slot_wait_us = 0;
            else if (av_parse_time(&g_slot_wait_us, v, 1) < 0 || g_slot_wait_us <= 0) {
                av_log(NULL, AV_LOG_ERROR, "-slot_wait %s: expected a duration or inf\n", v);
                uninit_parse_context(&octx); return 1;
            }
        }
        if (!strcmp(octx.global_opts.opts[gi].key, "audio_lang_override"))          /* 2.2 audio rules (spec §7.1) */
            g_audio_lang_override = octx.global_opts.opts[gi].val;
        if (!strcmp(octx.global_opts.opts[gi].key, "audio_codec_pref"))
            g_audio_codec_pref = octx.global_opts.opts[gi].val;
        if (!strcmp(octx.global_opts.opts[gi].key, "audio_dedup_chan_strict"))
            g_audio_dedup_chan_strict = 1;
        if (!strcmp(octx.global_opts.opts[gi].key, "audio_dedup")) {
            const char *v = octx.global_opts.opts[gi].val;
            if (strcmp(v, "on") && strcmp(v, "off")) {
                av_log(NULL, AV_LOG_ERROR, "-audio_dedup %s: expected on or off\n", v);
                uninit_parse_context(&octx); return 1;
            }
            g_audio_dedup = !strcmp(v, "on");
        }
        if (!strcmp(octx.global_opts.opts[gi].key, "bind_report")) {                /* 2.2 T-071 */
            if (av_parse_time(&g_bind_report_us, octx.global_opts.opts[gi].val, 1) < 0 || g_bind_report_us <= 0) {
                av_log(NULL, AV_LOG_ERROR, "-bind_report %s: expected a duration\n", octx.global_opts.opts[gi].val);
                uninit_parse_context(&octx); return 1;
            }
        }
        if (!strcmp(octx.global_opts.opts[gi].key, "regulate")) {                   /* 2.2 T-423 */
            if (av_parse_time(&g_regulate_us, octx.global_opts.opts[gi].val, 1) < 0 || g_regulate_us < 0) {
                av_log(NULL, AV_LOG_ERROR, "-regulate %s: expected a duration\n", octx.global_opts.opts[gi].val);
                uninit_parse_context(&octx); return 1;
            }
        }
        if (!strcmp(octx.global_opts.opts[gi].key, "standby")) {                    /* 2.4.1 T-506 */
            const char *v = octx.global_opts.opts[gi].val, *at = strchr(v, '@');
            char sz[32];
            av_strlcpy(sz, v, at ? FFMIN(sizeof sz, (size_t)(at - v) + 1) : sizeof sz);
            if (!at || av_parse_video_size(&g_sb_w, &g_sb_h, sz) < 0 || (g_sb_w | g_sb_h) & 1 ||
                av_parse_video_rate(&g_sb_fps, at + 1) < 0 || av_q2d(g_sb_fps) < 1 || av_q2d(g_sb_fps) > 120) {
                av_log(NULL, AV_LOG_ERROR, "-standby %s: expected an even size and a rate, as 1920x1080@30000/1001\n", v);
                uninit_parse_context(&octx); return 1;
            }
        }
        if (!strcmp(octx.global_opts.opts[gi].key, "layout_dir"))                    /* 2.4.1 T-554 */
            g_layout_dir = octx.global_opts.opts[gi].val;
        if (!strcmp(octx.global_opts.opts[gi].key, "wait_input")) {
            const char *v = octx.global_opts.opts[gi].val;
            if (strcmp(v, "inf") && (av_parse_time(&g_wait_input_us, v, 1) < 0 || g_wait_input_us <= 0)) {
                av_log(NULL, AV_LOG_ERROR, "-wait_input %s: expected a duration or inf\n", v);
                uninit_parse_context(&octx); return 1;
            }
            if (!strcmp(v, "inf")) g_wait_input_us = 0;
        }
        if (!strcmp(octx.global_opts.opts[gi].key, "stall_min") || !strcmp(octx.global_opts.opts[gi].key, "lost_after")) {
            int64_t d;                                                              /* 2.0.0-pre3 */
            if (av_parse_time(&d, octx.global_opts.opts[gi].val, 1) < 0 || d < 500000) {
                av_log(NULL, AV_LOG_ERROR, "-%s %s: expected a duration of at least 0.5 s\n",
                       octx.global_opts.opts[gi].key, octx.global_opts.opts[gi].val);
                uninit_parse_context(&octx); return 1;
            }
            if (octx.global_opts.opts[gi].key[0] == 's') g_stall_min_us = d; else g_lost_after_us = d;
        }
        if (!strcmp(octx.global_opts.opts[gi].key, "hold")) {                 /* 2.0.0-pre6 */
            const char *v = octx.global_opts.opts[gi].val;
            if (!strcmp(v, "freeze"))      g_hold_mode = PTV_HOLD_FREEZE;
            else if (!strcmp(v, "black"))  g_hold_mode = PTV_HOLD_BLACK;
            else if (!strcmp(v, "bars"))   g_hold_mode = PTV_HOLD_BARS;              /* 2.0.0-pre9 (T-079) */
            else if (!strncmp(v, "slate:", 6)) {
                int r = ptv_hold_slate_load(v + 6);
                if (r < 0) {
                    av_log(NULL, AV_LOG_ERROR, "-hold %s: cannot read the slate image: %s\n", v, av_err2str(r));
                    uninit_parse_context(&octx); return 1;
                }
                g_hold_mode = PTV_HOLD_SLATE;
            } else {
                av_log(NULL, AV_LOG_ERROR, "-hold %s: expected freeze, black, bars or slate:<image>\n", v);
                uninit_parse_context(&octx); return 1;
            }
            g_hold_black = g_hold_mode == PTV_HOLD_BLACK;
        }
        if (!strcmp(octx.global_opts.opts[gi].key, "bars_shift") ||               /* 2.0.0-pre9 (T-079) */
            !strcmp(octx.global_opts.opts[gi].key, "bars_dim_after")) {
            int64_t d;
            if (av_parse_time(&d, octx.global_opts.opts[gi].val, 1) < 0 || d < 0) {
                av_log(NULL, AV_LOG_ERROR, "-%s %s: expected a duration (0 = off)\n",
                       octx.global_opts.opts[gi].key, octx.global_opts.opts[gi].val);
                uninit_parse_context(&octx); return 1;
            }
            if (octx.global_opts.opts[gi].key[5] == 's') g_bars_shift_us = d; else g_bars_dim_after_us = d;
        }
        if (!strcmp(octx.global_opts.opts[gi].key, "freeze_max")) {           /* 2.0.0-pre6 */
            const char *v = octx.global_opts.opts[gi].val;
            if (!strcmp(v, "inf")) g_freeze_max_us = 0;
            else if (av_parse_time(&g_freeze_max_us, v, 1) < 0 || g_freeze_max_us <= 0) {
                av_log(NULL, AV_LOG_ERROR, "-freeze_max %s: expected a duration or inf\n", v);
                uninit_parse_context(&octx); return 1;
            }
        }
        if (!strcmp(octx.global_opts.opts[gi].key, "fallback_rebind") &&     /* 2.0.0-pre7 */
            (av_parse_time(&g_fallback_rebind_us, octx.global_opts.opts[gi].val, 1) < 0 || g_fallback_rebind_us <= 0)) {
            av_log(NULL, AV_LOG_ERROR, "-fallback_rebind %s: expected a duration\n", octx.global_opts.opts[gi].val);
            uninit_parse_context(&octx); return 1;
        }
        if (!strcmp(octx.global_opts.opts[gi].key, "reopen_backoff") &&
            parse_backoff(octx.global_opts.opts[gi].val) < 0) {
            av_log(NULL, AV_LOG_ERROR, "-reopen_backoff %s: expected a comma list of seconds (1..3600)\n",
                   octx.global_opts.opts[gi].val);
            uninit_parse_context(&octx); return 1;
        }
    }
    if (!hide_banner) {
        ptv_show_banner();
        /* 2.3 (owner 2026-12-14): one pointer line, not the 453-line / 42 KB legend at every start */
        av_log(NULL, AV_LOG_INFO, "log legend: ptvencoder -log-legend (every status field and log line explained)\n");
    }
    if (octx.groups[1].nb_groups < 1 || octx.groups[0].nb_groups < 1) {
        av_log(NULL, AV_LOG_ERROR,
               "usage: ptvencoder [opts] -i <input> [-filter_complex ..] "
               "[-map .. -c:TYPE .. -b:TYPE ..] <output> [<output> ...]\n");
        uninit_parse_context(&octx); return 1;
    }
    ins  = &octx.groups[1];             /* all input groups (one per -i; 1/2/4 = multiview) */
    outs = &octx.groups[0];             /* all output groups (one per ABR rung) */
    if (g_bind_report_us > 0 && !g_wait_input_us)   /* 2.2 T-071: a report never waits forever for its input */
        g_wait_input_us = g_bind_report_us;
    if (g_regulate_us < 0)              /* 2.2 T-439: regulated by default, a short de-jitter delay */
        g_regulate_us = PTV_REGULATE_DEFAULT_US;
    for (int k = 0; k < ins->nb_groups; k++)       /* (-bind_report too: what this start would put out; it ends before a save) */
        ptv_layout_input(k, ins->groups[k].arg);   /* T-554: under the address given, not the regulator's */
    if (g_regulate_us > 0 && !g_plan_only) {            /* 2.2 T-423: every udp:// input through its regulator */
        int k;
        for (k = 0; k < ins->nb_groups && k < PTV_MAX_INPUT; k++) {
            char *lu = ptv_regulate_start(ins->groups[k].arg, g_regulate_us, k);
            if (lu)
                ins->groups[k].arg = lu;    /* lives for the process */
        }
    }
    ret  = transcode(ins, outs, fcomplex, hwdev, mode);
    ptv_regulate_stop();
    uninit_parse_context(&octx);
    return ret < 0 ? 1 : 0;
}
