#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

#include "libavutil/avutil.h"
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

#include <unistd.h>            /* memcap F2: _exit + sysconf for the RSS cap watchdog */
#if defined(__APPLE__)
#include <mach/mach.h>         /* memcap F2: task_info(MACH_TASK_BASIC_INFO) RSS on macOS */
#endif

#include "ptvencoder.h"

#define PTV_WD_DEADLINE_US (2 * (int64_t)AV_TIME_BASE)   /* watchdog stall threshold */
/* demux→decode video queue depth. Raised 48→256 (Phase B #1): at startup the decoder's init window
 * (finding a keyframe, building up) produces nothing while the realtime source keeps filling video_q,
 * so the old 48-deep queue overflowed and dropped ~30 frames → a content GAP → the position-anchored
 * composite video LEAPS to the newest content → audio left behind = per-slot picture-ahead. A deeper
 * queue ABSORBS the one-time init backlog (the decoder then drains it faster than realtime and catches
 * up — multicast/live is realtime steady-state, so video_q sits near-empty after). drop-newest remains
 * the backstop for genuine SUSTAINED overload. PTV_VIDEOQ overrides. */
static int     g_videoq = 512;       /* v0.9.14: default 256->512 — headroom for the runtime AUTO-BANK
                                      * (compressed packets, ~KBs each; 512 covers a 12s bank at 30fps
                                      * with margin, and removes the manual PTV_VIDEOQ for bursty channels) */
static int     g_preroll_set;        /* PTV_PREROLL_MS set explicitly → suppresses the v0.9.0 genlock ~1-GOP default */
static int     g_aq_cap = 576;       /* §13: effective pre-h0 audio ring depth (<= PTV_AQ_PREROLL). 2.0.0-pre18 T-316: 576 (~12.3 s at 48 kHz = the pinned 12 s delay; was 256 = 5.5 s: a burst source's audio head was dropped and replaced by silence); raised to PTV_AQ_PREROLL for a deep prime so audio buffers through the long video-decode delay. */
static _Atomic int64_t g_delivery_cap_us = 3000000;   /* PTV_DELIVERY_CAP_MS: force-release ceiling (≥ max encoder latency).
                                                * v0.9.16.2: _Atomic — runtime writer is the master output thread
                                                * (cushion GROW/SHRINK), readers are demux (bank stores) + init.
                                                * 3s (v0.7.3): the real steady-state hold under production load is ~2s
                                                * (box: TruBLU on cor-1 dlvhold=2055ms — A0's 845ms underestimated it),
                                                * so the old 2s default cap-saturated (dlvforced climbing); 3s lets the
                                                * precise DTS-match win (dlvforced→0) with margin, harmless on low-hold
                                                * channels (match wins well before 3s), still bounds a stuck encoder to 3s. */
static int     g_delivery_maxq = 1024;        /* PTV_DELIVERY_MAXQ: hold-FIFO size backstop (total-stall back-pressure point).
                                               * v0.9.14.1: default 512->1024 and auto-sized for the AUTO-BANK ceiling like
                                               * the deep-preroll path sizes itself (Unique_TV: a 10s bank holds ~470 audio
                                               * pkts steady + a 7s clump surge ~800 peak > the old 512 -> back-pressure ->
                                               * demux audio drops -> resampler comps = clicks WITH a perfect video bank).
                                               * Nodes are per-enqueue, not preallocated - a generous backstop is free. */
static int             g_cushion_ms = 4000;          /* RAISED tier (ms of frames); PTV_CUSHION_MS overrides, [1000,10000] */
CushionPlan     g_cp;                          /* resolved once in transcode() setup, before threads start */
void dlv_init(DlvGate *g, AVThreadMessageQueue *mux_q, int64_t cap_us, int maxq)
{
    pthread_mutex_init(&g->lock, NULL);
    pthread_cond_init(&g->space, NULL);
    g->head = g->tail = NULL;
    g->count = 0; g->closed = 0; g->inited = 1;
    g->mux_q = mux_q;
    atomic_store_explicit(&g->cap_us, cap_us > 0 ? cap_us : 2000000, memory_order_relaxed);
    g->maxq = maxq > 0 ? maxq : 512;
    atomic_store(&g->v_enc_dts_hi, INT64_MIN);
    atomic_store(&g->v_hi_change_wc, av_gettime_relative());   /* "advanced just now" so startup isn't seen as a stall */
    atomic_store(&g->st_hold_us, 0);
    atomic_store(&g->st_forced, 0);
    atomic_store(&g->st_dropped, 0);
    /* §7.5b video side: OFF until dlv_video_cfg() arms it (single-input live + gated audio) */
    g->v_on = 0;
    g->vhead = g->vtail = NULL; g->vcount = 0; g->vmaxq = 512;
    g->v_band_us = PTV_VDLV_BAND_US; g->v_cap_us = 6000000;
    g->v_cap_base = 6000000; g->v_lat_ema = 0; g->v_lat_seed = 0; g->v_cap_log_wc = 0;
    g->v_birth_flow = 0;
    g->v_disarmed = 0; g->v_disarm_wc = 0;
    atomic_store(&g->a_dlv_dts_hi, INT64_MIN);
    atomic_store(&g->a_hi_change_wc, av_gettime_relative());   /* "delivered just now": birth isn't an audio death */
    atomic_store(&g->st_vhold_us, 0);
    atomic_store(&g->st_vforced, 0);
    g->as_n = 0;                        /* pre18: per-stream watermark table (first-delivery registration) */
}

/* ===================== §7.5b (1.0.1-pre12) — SYMMETRIC delivery gate: the VIDEO side ==========
 * The §7.5a gate above holds EARLY AUDIO for the video encoder front. Its mirror problem
 * (owner-demonstrated live, AWE_Plus on cor-3, 2026-07-16): a buffering -af (the fleet-wide
 * loudnorm chain, ~3s analysis fill) delays AUDIO ~3s in WALL time while preserving its labels,
 * so at any wall instant the mux writes video PTS t next to audio PTS t−3s — ffprobe of the
 * output read video start 1134.03 vs audio start 1131.69 (audio content ~2.3s OLDER than the
 * concurrently-emitted video). Players are fine (PTS-aligned), but the WIRE is skewed:
 * sync_check-class monitors (video_last − audio_last) trip, and downstream buffers must cover
 * the gap. The audio-side gate has nothing to hold there — LATE audio is not queued anywhere;
 * video simply leaves first.
 * FIX: hold EARLY VIDEO, keyed on the AUDIO DELIVERED-DTS high-water (a_dlv_dts_hi — advanced
 * whenever dlv_drain/dlv_flush_all actually hands an audio/copy packet to mux_q): a video
 * packet whose DTS leads it by more than v_band_us queues here (FIFO, same DlvNode) until the
 * audio catches up. MEASURED, not assumed: on a channel whose audio is NOT wall-late, the audio
 * sits in the §7.5a gate AHEAD of the video front, so a_dlv_dts_hi tracks the front within a
 * tick and video always passes the band check inline — zero added latency, byte-identical wire.
 *
 * DEADLOCK INVARIANT (the two gates cannot close a cycle):
 *   - the AUDIO gate's release key is v_enc_dts_hi, published at ENCODE time
 *     (dlv_publish_video runs BEFORE the video packet can be held) — audio release never
 *     depends on video DELIVERY;
 *   - the VIDEO hold's release key is a_dlv_dts_hi, which advances whenever audio is DELIVERED
 *     — i.e. it depends only on v_enc_dts_hi + audio arrival, never on held video;
 *   - the video hold NEVER blocks its thread (append + return; a vmaxq overflow force-releases
 *     the OLDEST held packet — video is never dropped and never sleeps), so encoding always
 *     progresses and v_enc_dts_hi keeps advancing while frames flow.
 *   Chain: video encodes → v_enc_dts_hi advances → §7.5a delivers audio → a_dlv_dts_hi
 *   advances → held video releases. If the shape ever changes, the priority is explicit:
 *   the AUDIO gate yields — it must never gain a dependency on DELIVERED video.
 *
 * AUDIO-DEATH SAFETY (the make-or-break property): if a_dlv_dts_hi stops advancing for
 * v_cap_us (default 6s ≈ 2× the loudnorm class; PTV_VDELIVERY_CAP_MS) while video is held,
 * ALL held video flushes and the hold DISARMS (one WARNING) — an audio outage (dead track,
 * Azorse-class undecodable phase, source lost audio) degrades to the pre-pre12 wire, never a
 * frozen channel. It RE-ARMS (one INFO) when audio delivery advances again, and the hold then
 * re-forms so the skew re-closes. A per-packet age backstop (enqueue age > v_cap_us, counted
 * st_vforced) additionally releases through a flowing-but-permanently-behind audio path
 * (JLTV-class label spread), clamping the added latency at ~v_cap_us instead of pinning the
 * FIFO. All video-side state is single-threaded (the rung's video output thread) — no lock.
 * Single-input only: multiview slots' audio share one gate per rung, so the high-water would
 * key the hold to the LEAST-delayed slot — gated off at setup with a startup note.
 * PTV_NO_VDELIVERY=1 kills the video side everywhere (pre11 wire behavior). */
void dlv_video_cfg(DlvGate *g, int64_t band_us, int64_t cap_us, int vmaxq)
{
    g->v_band_us  = band_us > 0 ? band_us : PTV_VDLV_BAND_US;
    g->v_cap_us   = cap_us  > 0 ? cap_us  : 6000000;
    g->v_cap_base = g->v_cap_us;   /* 1.0.1-pre17: the configured value is the FLOOR — the live
                                    * cap auto-sizes to the measured audio lateness above it
                                    * (dlv_video_drain), ceiling PTV_VDLV_CEIL_US */
    g->vmaxq      = vmaxq   > 0 ? vmaxq   : 512;
    g->v_on       = 1;
}

/* deliver ONE audio/copy packet to mux_q and advance the audio delivered high-water (§7.5b's
 * release key). Takes ownership of *pkt. All callers run on the rung's video output thread
 * (dlv_drain + dlv_flush_all), so a_dlv_dts_hi is single-writer; atomics only for the stats
 * reader and style-consistency with v_enc_dts_hi. */
static void dlv_deliver_audio(DlvGate *g, AVPacket *pkt, int64_t dts_us)
{
    int sidx = pkt->stream_index;       /* read before the send consumes the packet */
    int64_t now = av_gettime_relative();
    if (av_thread_message_queue_send(g->mux_q, &pkt, 0) < 0)
        av_packet_free(&pkt);
    /* the high-water advances either way — content left the gate (muxer-gone is terminal) */
    if (dts_us > atomic_load_explicit(&g->a_dlv_dts_hi, memory_order_relaxed)) {
        atomic_store_explicit(&g->a_dlv_dts_hi, dts_us, memory_order_relaxed);
        atomic_store_explicit(&g->a_hi_change_wc, now, memory_order_relaxed);
    }
    /* pre18 per-stream watermark (g_perstream_wm): register on first delivery, then track
     * this stream's own high-water + freshness. Table overflow leaves the extra streams
     * unregistered — they simply never constrain the hold (fail-open, like the kill). */
    if (g_perstream_wm && sidx >= 0) {
        int i;
        for (i = 0; i < g->as_n; i++)
            if (g->as_idx[i] == sidx) {
                if (dts_us > g->as_hi[i]) g->as_hi[i] = dts_us;
                g->as_wc[i] = now;
                return;
            }
        if (g->as_n < PTV_DLV_MAX_AS) {
            g->as_idx[g->as_n] = sidx;
            g->as_hi[g->as_n]  = dts_us;
            g->as_wc[g->as_n]  = now;
            g->as_n++;
        }
    }
}

/* §7.5b release key (1.0.1-pre18, g_perstream_wm): the SLOWEST currently-LIVE gated audio
 * stream's delivered high-water — the shared a_dlv_dts_hi is the LEAST-delayed stream's,
 * which left a mixed rung's slower track (loudnorm'd AAC beside an AC-3 copy) riding the
 * wire late by its whole chain latency (pre17 (B) KNOWN OPEN, measured +843ms..+6.6s).
 * A stream silent >2s is STALE and excluded (a dead track must never hold video — that
 * would recreate the audio-outage hold the §7.5b disarm exists for; the disarm itself
 * stays keyed on the aggregate a_hi_change_wc = ALL tracks silent). No live registered
 * stream (birth, or kill switch) → the aggregate, i.e. exactly the pre17 behavior. */
static int64_t dlv_a_hi_key(DlvGate *g, int64_t now)
{
    int i, live = 0;
    int64_t mn = INT64_MAX;
    if (g_perstream_wm)
        for (i = 0; i < g->as_n; i++) {
            if (now - g->as_wc[i] > 2000000)
                continue;
            if (g->as_hi[i] < mn) mn = g->as_hi[i];
            live++;
        }
    if (!live)
        return atomic_load_explicit(&g->a_dlv_dts_hi, memory_order_relaxed);
    return mn;
}

/* send one held/passing video packet to mux_q. Returns the send error (mux gone) so the inline
 * caller can terminate the rung exactly as the pre-pre12 direct send did. */
static int dlv_video_send(DlvGate *g, AVPacket *pkt)
{
    int ret = av_thread_message_queue_send(g->mux_q, &pkt, 0);
    if (ret < 0)
        av_packet_free(&pkt);
    return ret;
}

/* §7.5b: route one just-encoded video packet — send now, or hold it as EARLY video. Takes
 * ownership of pkt. Video output thread only. Returns <0 only on a dead mux_q (rung exit). */
int dlv_video_deliver(DlvGate *g, AVPacket *pkt, int64_t dts_us)
{
    int64_t a_hi = dlv_a_hi_key(g, av_gettime_relative());   /* pre18: slowest LIVE stream */
    DlvNode *n;

    if (g->v_disarmed) {
        /* audio-death escape latched: video flows direct (pre-pre12 wire). Re-arm only when
         * audio DELIVERY has advanced again — a delivery that never advances the high-water
         * (frozen labels) must not re-arm, or the hold/escape pair would flap every v_cap_us. */
        if (atomic_load_explicit(&g->a_hi_change_wc, memory_order_relaxed) > g->v_disarm_wc) {
            g->v_disarmed = 0;
            av_log(NULL, AV_LOG_INFO,
                   "[PTV-VDLV] audio delivery resumed — early-video hold re-armed\n");
        } else
            return dlv_video_send(g, pkt);
    }

    if (!g->vcount) {                       /* FIFO order: with anything held, a newer packet must queue */
        int due;
        if (a_hi != INT64_MIN)
            due = dts_us <= a_hi + g->v_band_us;
        else if (g->v_birth_flow) {
            /* task #48 (mv): flow at birth unconditionally — mv audio anchors at first
             * DISPLAY, so count==0 here is the NORMAL mv birth, and holding would unbound
             * the encoder's startup race (held video bypasses mux_q backpressure) and flip
             * healthy channels to dlvhold=0/vdlvhold≈1s. A wall-late audio path converges
             * once its first delivery lands (one-time transient ≤ its fill time). */
            due = 1;
        } else {
            /* Nothing delivered yet (birth). If audio is already WAITING in the §7.5a gate
             * (count > 0 — the normal birth: near-zero-latency audio held for this very video
             * front), video must flow: it IS the release key, and the wire is not skewed.
             * Only a still-silent audio path (loudnorm analysis fill / dead track) holds. */
            pthread_mutex_lock(&g->lock);
            due = g->count > 0;
            pthread_mutex_unlock(&g->lock);
        }
        if (due)
            return dlv_video_send(g, pkt);
    }

    n = av_mallocz(sizeof(*n));
    if (!n)                                 /* OOM → degrade to unheld; never lose video */
        return dlv_video_send(g, pkt);
    n->pkt = pkt; n->dts_us = dts_us; n->enq_us = av_gettime_relative(); n->next = NULL;
    if (g->vtail) g->vtail->next = n; else g->vhead = n;
    g->vtail = n; g->vcount++;
    if (g->vcount > g->vmaxq) {             /* backstop: force-release the OLDEST (never block/drop) */
        DlvNode *h = g->vhead;
        g->vhead = h->next;
        if (!g->vhead) g->vtail = NULL;
        g->vcount--;
        atomic_fetch_add_explicit(&g->st_vforced, 1, memory_order_relaxed);
        dlv_video_send(g, h->pkt);          /* send error is non-terminal here (drain semantics) */
        av_free(h);
    }
    dlv_video_drain(g);                     /* audio may already cover part of the hold */
    return 0;
}

/* §7.5b: release held video the audio delivery has caught up to (dts ≤ a_dlv_dts_hi + band),
 * plus the aged backstop; run the audio-death escape. Called by the rung's video output thread
 * after every dlv_drain (a_hi may have advanced) and from dlv_video_deliver. */
void dlv_video_drain(DlvGate *g)
{
    int64_t now, a_hi, adv;
    DlvNode *p;

    if (!g->v_on || g->v_disarmed)
        return;
    now  = av_gettime_relative();
    a_hi = dlv_a_hi_key(g, now);        /* pre18: slowest LIVE stream (aggregate when none) */
    adv  = atomic_load_explicit(&g->a_hi_change_wc, memory_order_relaxed);
    /* 1.0.1-pre17 AUTO-SIZE (owner mandate: af-independence must never need per-channel
     * config): the escape/age cap tracks the MEASURED audio lateness. Sample the content
     * skew between the encoder front and the audio delivered high-water — at steady state
     * (both streams realtime) that content skew IS the audio chain's wall lateness — but
     * ONLY while audio is actively delivering (adv fresh <2s): an audio OUTAGE grows the
     * skew without bound and must not inflate the escape timer (the outage response stays
     * at the pre-outage cap). cap = clamp(base, 1.5×EMA, ceiling); EMA ÷256 per drain call
     * (per encoded video pkt → τ ≈ 4-10s). Runs on the video output thread only. */
    {
        int64_t vhi = atomic_load_explicit(&g->v_enc_dts_hi, memory_order_relaxed);
        if (vhi != INT64_MIN && a_hi != INT64_MIN && now - adv < 2000000) {
            int64_t sk = vhi - a_hi;
            int64_t want, ceil2 = FFMAX((int64_t)PTV_VDLV_CEIL_US, g->v_cap_base);
            if (sk < 0) sk = 0;
            if (!g->v_lat_seed) { g->v_lat_ema = sk; g->v_lat_seed = 1; }
            else g->v_lat_ema += (sk - g->v_lat_ema) / 256;
            want = g->v_lat_ema + g->v_lat_ema / 2;
            if (want < g->v_cap_base) want = g->v_cap_base;
            if (want > ceil2)         want = ceil2;
            if (llabs(want - g->v_cap_us) > 1000000 && now - g->v_cap_log_wc > 60000000) {
                g->v_cap_log_wc = now;
                av_log(NULL, AV_LOG_INFO,
                       "[PTV-VDLV] hold cap auto-sized %.1fs → %.1fs (measured audio lateness "
                       "%.1fs ×1.5; floor %.1fs, ceiling %.1fs)\n",
                       g->v_cap_us / 1e6, want / 1e6, g->v_lat_ema / 1e6,
                       g->v_cap_base / 1e6, ceil2 / 1e6);
            }
            g->v_cap_us = want;
        }
    }
    if (!g->vcount) {
        atomic_store_explicit(&g->st_vhold_us, 0, memory_order_relaxed);
        return;
    }

    if (now - adv > g->v_cap_us) {
        /* AUDIO-DEATH ESCAPE: nothing delivered for v_cap_us while video is held and flowing.
         * Release everything + disarm (one line) — degrade to the pre-pre12 wire, never a
         * frozen channel. Re-arms in dlv_video_deliver when delivery advances again. */
        int freed = g->vcount;
        while ((p = g->vhead)) {
            g->vhead = p->next;
            dlv_video_send(g, p->pkt);
            av_free(p);
        }
        g->vtail = NULL; g->vcount = 0;
        g->v_disarmed = 1; g->v_disarm_wc = now;
        atomic_store_explicit(&g->st_vhold_us, 0, memory_order_relaxed);
        av_log(NULL, AV_LOG_WARNING,
               "[PTV-VDLV] no audio delivered for %.1fs with video flowing — released %d held "
               "video pkts, early-video hold DISARMED until audio delivery resumes "
               "(PTV_NO_VDELIVERY=1 disables the hold entirely)\n",
               (now - adv) / 1e6, freed);
        return;
    }

    /* 2.0.0-pre9.6 (T-085): a stall keeps the hold latency it had when it began — the head's age at onset, the
     * actual latency, not a learned one (pre9.4's v_rel_age learned only at due releases and could stay 0 — the
     * Grid_2x1/Newsmax2 restart loop; pre9.5.1's measured floor sat 0.5-1 s above where bursty audio makes
     * packets due, so every audio idle paused the wire up to 1.1 s on sync_flapping). Video then leaves one-for-
     * one as it arrives: no pause beyond the 150 ms onset, no collapse; due releases set the latency again once
     * audio flows. */
    if (now - adv > 150000) {
        if (!g->v_stall_on) {
            g->v_stall_on   = 1;
            g->v_stall_age0 = g->vhead ? now - g->vhead->enq_us : 0;
        }
    } else
        g->v_stall_on = 0;
    while ((p = g->vhead)) {
        int due  = a_hi != INT64_MIN && p->dts_us <= a_hi + g->v_band_us;
        int aged = (now - p->enq_us) > g->v_cap_us;   /* audio flowing but permanently behind (label spread):
                                                       * clamp the added latency at ~v_cap_us */
        /* 2.0.0-pre9.4 (T-083): an audio STALL (nothing delivered for 150 ms — the track lost or undecodable,
         * before its silence fill delivers at 2 s) froze the key, so held video piled up and the WHOLE wire went
         * dark (725 ms measured, sync_audio_gap; the hold exists for a late-but-flowing audio path). While stalled,
         * video keeps leaving at the latency it had when the stall began (above): the wire stays continuous, the
         * steady hold and the 6 s audio-death escape are untouched. */
        int stall = g->v_stall_on && (now - p->enq_us) >= g->v_stall_age0;
        if (!due && !aged && !stall)
            break;
        if (due) {
            int64_t age = now - p->enq_us;
            g->v_rel_age += (age - g->v_rel_age) / 16;
        } else if (stall && !aged && now - g->v_stall_log_wc > 60000000) {
            g->v_stall_log_wc = now;
            av_log(NULL, AV_LOG_INFO, "[PTV-VDLV] audio delivery stalled %.1fs — held video keeps flowing at its "
                   "steady latency (%.0f ms), the wire stays continuous\n", (now - adv) / 1e6, g->v_stall_age0 / 1e3);
        }
        if (aged && !due)
            atomic_fetch_add_explicit(&g->st_vforced, 1, memory_order_relaxed);
        g->vhead = p->next;
        if (!g->vhead) g->vtail = NULL;
        g->vcount--;
        dlv_video_send(g, p->pkt);
        av_free(p);
    }
    atomic_store_explicit(&g->st_vhold_us,
                          g->vhead ? now - g->vhead->enq_us : 0, memory_order_relaxed);
}

/* the video encode_push calls this after handing each video packet downstream */
void dlv_publish_video(DlvGate *g, int64_t dts_us)
{
    int64_t cur = atomic_load_explicit(&g->v_enc_dts_hi, memory_order_relaxed);
    int advanced = 0;
    while (dts_us > cur) {
        if (atomic_compare_exchange_weak_explicit(&g->v_enc_dts_hi, &cur, dts_us,
                                                  memory_order_relaxed, memory_order_relaxed)) {
            advanced = 1;
            break;
        }
        /* cur reloaded on failure */
    }
    if (advanced)   /* high-water mark moved up → video is alive and progressing (resets the stall timer) */
        atomic_store_explicit(&g->v_hi_change_wc, av_gettime_relative(), memory_order_relaxed);
}

/* enqueue a dense audio/copy packet; takes ownership of *pkt. block=1 → back-pressure (the audio
 * thread blocks when the FIFO is full, so audio stalls WITH a stalled video and stays locked);
 * block=0 → drop-on-full (the shared demux/copy thread must never stall the whole input). */
void dlv_enqueue(DlvGate *g, AVPacket *pkt, int64_t dts_us, int block)
{
    DlvNode *n;
    pthread_mutex_lock(&g->lock);
    while (!g->closed && g->count >= g->maxq) {
        if (!block) {                       /* full + non-blocking → drop this copy packet */
            int64_t nd = atomic_fetch_add_explicit(&g->st_dropped, 1, memory_order_relaxed) + 1, now = av_gettime_relative();
            if (nd == 1 || now - g->drop_log_wc >= 60000000) {   /* 2.0.0 T-101: never silent */
                g->drop_log_wc = now;
                av_log(NULL, AV_LOG_WARNING, "[PTV-DLV] delivery gate full (%d packets): copied packet dropped "
                       "(%"PRId64" so far) — its video is %"PRId64" ms behind it\n", g->maxq, nd,
                       (dts_us - atomic_load_explicit(&g->v_enc_dts_hi, memory_order_relaxed)) / 1000);
            }
            pthread_mutex_unlock(&g->lock);
            av_packet_free(&pkt);
            return;
        }
        pthread_cond_wait(&g->space, &g->lock);   /* total video stall → block until drain or close */
    }
    if (g->closed) {                        /* video gone → send direct (no drainer left) */
        pthread_mutex_unlock(&g->lock);
        if (av_thread_message_queue_send(g->mux_q, &pkt, 0) < 0)
            av_packet_free(&pkt);
        return;
    }
    n = av_mallocz(sizeof(*n));
    if (!n) { pthread_mutex_unlock(&g->lock); av_packet_free(&pkt); return; }  /* OOM → drop */
    n->pkt = pkt; n->dts_us = dts_us; n->enq_us = av_gettime_relative(); n->next = NULL;
    if (g->tail) g->tail->next = n; else g->head = n;
    g->tail = n; g->count++;
    pthread_mutex_unlock(&g->lock);
}

/* release every held packet the video has caught up to (dts ≤ v_enc_dts_hi) OR — only when video has
 * STALLED (v_enc_dts_hi not advanced within cap_us) — every aged packet (forced: video dead/blocked,
 * degrade to "audio ahead", keep flowing). A long but healthy steady hold (video still advancing) is
 * NOT forced. Called by the rung's video output thread on each emit. Collect under lock, send after
 * (never hold the lock across a blocking mux_q send). */
void dlv_drain(DlvGate *g)
{
    int64_t hi  = atomic_load_explicit(&g->v_enc_dts_hi, memory_order_relaxed);
    int64_t now = av_gettime_relative();
    int64_t adv = atomic_load_explicit(&g->v_hi_change_wc, memory_order_relaxed);
    /* Force-release ONLY when video is genuinely stuck — its emitted DTS hasn't advanced within cap_us.
     * A healthy pipeline carries a long-but-steady hold (preroll + audio-ahead + encoder latency); video
     * keeps advancing, so packets drain naturally as it reaches them and we must NOT force them out early
     * (the old absolute packet-age cap did, on every jitter excursion past the steady hold → dlvforced
     * storms that also fed "audio-way-ahead" bursts into the downstream PLL). */
    int64_t cap_now = atomic_load_explicit(&g->cap_us, memory_order_relaxed);
    int video_stalled = (now - adv) > cap_now;
    DlvNode *out_head = NULL, *out_tail = NULL;   /* released, FIFO order */
    DlvNode *p, *prev, *nx;
    int64_t oldest = 0;
    int freed = 0, forced = 0;

    pthread_mutex_lock(&g->lock);
    prev = NULL; p = g->head;
    while (p) {
        int reached = (hi != INT64_MIN && p->dts_us <= hi);
        int cap     = video_stalled && (now - p->enq_us) > cap_now;
        nx = p->next;
        if (reached || cap) {
            if (prev) prev->next = nx; else g->head = nx;
            if (g->tail == p) g->tail = prev;
            g->count--; freed++;
            if (cap && !reached) forced++;
            p->next = NULL;
            if (out_tail) out_tail->next = p; else out_head = p;
            out_tail = p;
            p = nx;
        } else {
            int64_t age = now - p->enq_us;
            if (age > oldest) oldest = age;
            prev = p; p = nx;
        }
    }
    atomic_store_explicit(&g->st_hold_us, oldest, memory_order_relaxed);
    if (forced) atomic_fetch_add_explicit(&g->st_forced, forced, memory_order_relaxed);
    if (freed)  pthread_cond_broadcast(&g->space);    /* wake blocked enqueuers */
    pthread_mutex_unlock(&g->lock);

    for (p = out_head; p; ) {
        DlvNode *q = p->next;
        dlv_deliver_audio(g, p->pkt, p->dts_us);   /* §7.5b: each delivery advances a_dlv_dts_hi */
        av_free(p);
        p = q;
    }
}

/* video thread is done: release EVERYTHING still held (shutdown — don't drop the tail), then mark
 * closed + wake any blocked enqueuer so it falls through to a direct send (no hang). */
void dlv_flush_all(DlvGate *g)
{
    DlvNode *out_head, *p;
    /* §7.5b first: the held EARLY video (this runs on the video thread — the only vhead
     * toucher); the muxer's interleaver reorders it against the audio flushed below by DTS. */
    while ((p = g->vhead)) {
        g->vhead = p->next;
        if (av_thread_message_queue_send(g->mux_q, &p->pkt, 0) < 0)
            av_packet_free(&p->pkt);
        av_free(p);
    }
    g->vtail = NULL; g->vcount = 0;
    pthread_mutex_lock(&g->lock);
    out_head = g->head;
    g->head = g->tail = NULL; g->count = 0;
    g->closed = 1;
    pthread_cond_broadcast(&g->space);
    pthread_mutex_unlock(&g->lock);
    for (p = out_head; p; ) {
        DlvNode *q = p->next;
        dlv_deliver_audio(g, p->pkt, p->dts_us);
        av_free(p);
        p = q;
    }
}

void dlv_destroy(DlvGate *g)
{
    DlvNode *p;
    if (!g->inited) return;
    for (p = g->head; p; ) { DlvNode *q = p->next; av_packet_free(&p->pkt); av_free(p); p = q; }
    g->head = g->tail = NULL; g->count = 0;
    for (p = g->vhead; p; ) { DlvNode *q = p->next; av_packet_free(&p->pkt); av_free(p); p = q; }   /* §7.5b */
    g->vhead = g->vtail = NULL; g->vcount = 0;
    pthread_cond_destroy(&g->space);
    pthread_mutex_destroy(&g->lock);
    g->inited = 0;
}

CushionRt g_curt = { .lock = PTHREAD_MUTEX_INITIALIZER };

/* 0.9.18 M3 — cushion_escalate(): the single entry point for all four cushion-escalation
 * writers (pure code motion: same stores in the same order, same log lines, now under one
 * mutex). Callers keep their TRIGGER logic in place — the master output thread fires
 * CUSHION_GROW/SHRINK (and, 1.0.1-pre8, BANK_RELEASE on the starvation contradiction),
 * the demux thread fires BANK_ESCALATE/RETIRE; two threads, hence the lock. Both call sites hold no other lock, and this body takes none besides
 * rt->lock (relaxed atomics + gate cap_us atomic stores + av_log only). Per-event args:
 *   CUSHION_GROW:   a0 = wall gap since the previous starvation episode (us, log only),
 *                   a1 = the just-ended episode duration (us, log only)
 *   CUSHION_SHRINK: args unused
 *   BANK_ESCALATE:  a0 = worst observed stall (us), a1 = now (wall us, advisory limiter)
 *   BANK_RETIRE:    a0 = the quiet time that retired it (us, log only)
 *   BANK_RELEASE:   a0 = starvation-contradiction duration (us, log only)
 *   CUSHION_RELEASE: a0 = starvation-contradiction duration (us, log only)
 * NOTE (map §3.5, deliberate): GROW/SHRINK do NOT touch the live gate->cap_us — exactly
 * as before this motion (only the BANK arms rewrite the gates). Closing that gap is M5,
 * a behavior change with its own fixture; when it lands it is the same rt->gate loop the
 * BANK arms already run. */
void cushion_escalate(CushionEvent ev, int64_t a0, int64_t a1)
{
    CushionRt *rt = &g_curt;
    pthread_mutex_lock(&rt->lock);
    switch (ev) {
    case CUSHION_GROW: {
        rt->cur_sp = rt->raised_sp;                        /* GROW: 2nd episode within 60min; fill is lazy (gentle zone) */
        int64_t add = (int64_t)(rt->raised_sp - rt->base_sp) * rt->tick_dur_us;  /* audio gate rides the deeper video hold */
        int64_t nc  = atomic_fetch_add_explicit(&g_delivery_cap_us, add, memory_order_relaxed) + add;
        g_delivery_maxq = FFMAX(g_delivery_maxq, (int)(nc / 1000000 * 256));
        /* v0.9.18.3 M5 (plan §3.5): the raised cap must reach the LIVE gates — before this,
         * it reached a gate only if a later BANK event happened to rewrite cap_us, so a
         * RAISED-no-bank channel force-released held audio at the LEAN cap on a real video
         * wedge (~3s early). Same write the BANK arms do: live base + armed bank margin. */
        {
            int64_t bw = atomic_load_explicit(&g_bank_us, memory_order_relaxed);
            int r3;
            for (r3 = 0; r3 < rt->n_gate; r3++)
                if (rt->gate[r3])
                    atomic_store_explicit(&rt->gate[r3]->cap_us, nc + bw, memory_order_relaxed);
            if (g_diag)
                av_log(NULL, AV_LOG_INFO, "[PTV-GATE] caps -> %.1fs (base %.1fs + bank %.1fs) on %d gates (GROW)\n",
                       (nc + bw) / 1e6, nc / 1e6, bw / 1e6, rt->n_gate);
        }
        av_log(NULL, AV_LOG_INFO,
               "[PTV-CUSHION] target %d->%d frames (~%dms): 2 starvations within %lldmin (last %lldms)\n",
               rt->base_sp, rt->raised_sp, (int)((int64_t)rt->raised_sp * rt->tick_dur_us / 1000),
               (long long)(a0 / 60000000), (long long)(a1 / 1000));
        break;
    }
    case CUSHION_SHRINK: {
        rt->cur_sp = rt->base_sp;                          /* SHRINK: 6h with zero starvations; drains at ppm scale */
        /* v0.9.16.2: symmetric restore of the gate base — GROW added exactly this much;
         * without it, daily grow/shrink cycles RATCHET the stall force-release ceiling
         * ~+(raised−base) ticks per cycle FOREVER (months → minutes of held audio on a
         * real video wedge). maxq stays as a high-water backstop (RAM materializes only
         * while actually holding, and the restored cap bounds that duration). */
        int64_t nc2 = atomic_fetch_sub_explicit(&g_delivery_cap_us,
            (int64_t)(rt->raised_sp - rt->base_sp) * rt->tick_dur_us, memory_order_relaxed)
            - (int64_t)(rt->raised_sp - rt->base_sp) * rt->tick_dur_us;
        {   /* v0.9.18.3 M5: symmetric — the restored (lean) cap reaches the live gates too */
            int64_t bw2 = atomic_load_explicit(&g_bank_us, memory_order_relaxed);
            int r4;
            for (r4 = 0; r4 < rt->n_gate; r4++)
                if (rt->gate[r4])
                    atomic_store_explicit(&rt->gate[r4]->cap_us, nc2 + bw2, memory_order_relaxed);
            if (g_diag)
                av_log(NULL, AV_LOG_INFO, "[PTV-GATE] caps -> %.1fs (base %.1fs + bank %.1fs) on %d gates (SHRINK)\n",
                       (nc2 + bw2) / 1e6, nc2 / 1e6, bw2 / 1e6, rt->n_gate);
        }
        av_log(NULL, AV_LOG_INFO, "[PTV-CUSHION] target back to %d frames (quiet %lldmin)\n", rt->base_sp, (long long)(g_cushion_quiet_us / 60000000));
        break;
    }
    case CUSHION_RELEASE: {
        /* 1.0.1-pre10 (e): the starvation contradiction (frame_q starved with input FLOWING,
         * a0 = held duration) persisted >=60s while the tier was raised — holding a deeper
         * fill target for a buffer the decode deficit can never fill is the same contradiction
         * BANK_RELEASE answers, and the SHRINK release (6h of ZERO starvation episodes) is
         * unreachable while churning (every episode resets its clock). Same stores as SHRINK
         * (tier back to base + symmetric gate-cap restore), honest log. The caller guarantees
         * input was flowing (a genuine stall/outage keeps its cushion) and applies a 10min
         * post-release GROW suppression so the pair cannot flap once a minute under a
         * persistent deficit. g_delivery_maxq stays (design backstop, RAM-only high-water). */
        int64_t nc3, bw3;
        int r6;
        if (rt->cur_sp <= rt->base_sp)                     /* belt-and-braces: never double-restore */
            break;
        nc3 = atomic_fetch_sub_explicit(&g_delivery_cap_us,
            (int64_t)(rt->raised_sp - rt->base_sp) * rt->tick_dur_us, memory_order_relaxed)
            - (int64_t)(rt->raised_sp - rt->base_sp) * rt->tick_dur_us;
        bw3 = atomic_load_explicit(&g_bank_us, memory_order_relaxed);
        rt->cur_sp = rt->base_sp;
        for (r6 = 0; r6 < rt->n_gate; r6++)
            if (rt->gate[r6])
                atomic_store_explicit(&rt->gate[r6]->cap_us, nc3 + bw3, memory_order_relaxed);
        if (g_diag)
            av_log(NULL, AV_LOG_INFO, "[PTV-GATE] caps -> %.1fs (base %.1fs + bank %.1fs) on %d gates (RELEASE)\n",
                   (nc3 + bw3) / 1e6, nc3 / 1e6, bw3 / 1e6, rt->n_gate);
        av_log(NULL, AV_LOG_WARNING,
               "[PTV-CUSHREL] cushion released %d->%d frames: frame_q starved %.1fs with input "
               "flowing while the raised tier held — contradiction; gate caps restored, next "
               "GROW suppressed 10min (PTV_NO_CUSHREL disables)\n",
               rt->raised_sp, rt->base_sp, a0 / 1e6);
        break;
    }
    case BANK_ESCALATE: {
        int64_t worst_us = a0, now = a1;
        int64_t want_us = worst_us * 3 / 2;
        int64_t ceil_us = g_cp.bank_ceil_us;
        int64_t cur     = atomic_load_explicit(&g_bank_us, memory_order_relaxed);
        int     pkts, r;
        if (want_us > ceil_us) {
            want_us = ceil_us;
            /* at the ceiling AND still short: the one case left for a human — surface it, rate-limited */
            if (worst_us * 12 / 10 > ceil_us && now - rt->bank_advise_us > 60000000) {
                rt->bank_advise_us = now;
                av_log(NULL, AV_LOG_WARNING,
                       "[PTV-CUSHION] BANK at its %llds ceiling but the worst stall is %.1fs — stalls this size are "
                       "an upstream incident; raising PTV_CUSHION_MAX_MS is a conscious latency trade.\n",
                       (long long)(g_cushion_max_ms / 1000), worst_us / 1e6);
            }
        }
        if (want_us <= cur + 500000)                    /* hysteresis: gap jitter must not re-log identical escalations */
            break;
        pkts = (int)(want_us / 1000000 * g_cp.vid_pps) + 64;  /* v0.9.18.4 M6: video pkt/s from out_fps (was 35/s
                                                               * ~= 29.97+margin — undersized the bank ~30-42%
                                                               * on 50/59.94fps channels, so video_q clipped the
                                                               * real bank below its us target) + margin */
        if (pkts > g_cp.videoq_pkts - 32) pkts = g_cp.videoq_pkts - 32;
        atomic_store_explicit(&g_bank_us, want_us, memory_order_relaxed);
        atomic_store_explicit(&g_bank_pkts, pkts, memory_order_relaxed);
        for (r = 0; r < rt->n_gate; r++)                /* audio gate rides the deeper hold (waits out long stalls) */
            if (rt->gate[r])
                atomic_store_explicit(&rt->gate[r]->cap_us, g_delivery_cap_us + want_us, memory_order_relaxed);
        av_log(NULL, AV_LOG_WARNING,
               "[PTV-CUSHION] BANK escalated to %.1fs (worst stall %.1fs x1.5, ceiling %llds): stall latency is now "
               "RETAINED as a compressed video_q bank — self-heals within a stall cycle, no restart needed\n",
               want_us / 1e6, worst_us / 1e6, (long long)(g_cushion_max_ms / 1000));
        break;
    }
    case BANK_RETIRE: {
        int r2;
        atomic_store_explicit(&g_bank_lone, 0, memory_order_relaxed);
        atomic_store_explicit(&g_bank_us, 0, memory_order_relaxed);
        atomic_store_explicit(&g_bank_pkts, 0, memory_order_relaxed);
        for (r2 = 0; r2 < rt->n_gate; r2++)
            if (rt->gate[r2])
                atomic_store_explicit(&rt->gate[r2]->cap_us, g_delivery_cap_us, memory_order_relaxed);
        av_log(NULL, AV_LOG_INFO,
               "[PTV-CUSHION] BANK retired after %llds without qualifying stalls; banked latency drains via catch-up\n",
               (long long)((a0 > 0 ? a0 : g_bank_decay_us) / 1000000));
        break;
    }
    case BANK_RELEASE: {
        /* 1.0.1-pre8 (b): starvation contradiction — the master rung measured frame_q starved
         * (a0 = duration, us) with input FLOWING while the bank held latency and the gates held
         * audio for it. Holding latency for a buffer that is empty is a contradiction (the #32
         * wedge/aftermath shape: dlvhold ratcheted 12-25s, wucr_buf ~0, clean wire) — release
         * NOW instead of the decay: same stores as BANK_RETIRE, honest log. The master
         * rung's blocking push disarms with g_bank_pkts, so the retained latency drains via
         * the normal catch-up path. Normal deep-bank operation (buffers full / input absent)
         * never reaches here. */
        int64_t held = atomic_load_explicit(&g_bank_us, memory_order_relaxed);
        int r5;
        atomic_store_explicit(&g_bank_lone, 0, memory_order_relaxed);
        atomic_store_explicit(&g_bank_us, 0, memory_order_relaxed);
        atomic_store_explicit(&g_bank_pkts, 0, memory_order_relaxed);
        for (r5 = 0; r5 < rt->n_gate; r5++)
            if (rt->gate[r5])
                atomic_store_explicit(&rt->gate[r5]->cap_us, g_delivery_cap_us, memory_order_relaxed);
        av_log(NULL, AV_LOG_WARNING,
               "[PTV-CUSHION] BANK released (was %.1fs): frame_q starved %.1fs with input flowing while "
               "latency was held — contradiction; gate caps back to %.1fs, retained latency drains via "
               "catch-up (PTV_NO_RATCHREL disables)\n",
               held / 1e6, a0 / 1e6, g_delivery_cap_us / 1e6);
        break;
    }
    }
    pthread_mutex_unlock(&rt->lock);
}

/* 2.0.0-pre18 T-316: the first 30 s after the first decoded frame count as a STARTUP window in which the master
 * rung's frame queue is lossless, as with an armed bank. A burst source's first burst (8 s of content in ~0.1 s)
 * overflowed the 160-frame queue before any stall had armed the bank: 34 frames skipped = a 1.4 s video PTS hole
 * at 0.1 s on every sync_bursty_8 start. The burst now waits in video_q (512 packets) instead.
 * 2.0.0-pre21 (T-367): the window closes only once that backlog has drained INTO the frame queue (not full): closed on
 * the 30 s timer, the queue's drop-oldest shed what was still queued — video only: cor-3's pre20 restart had ten
 * channels drop 38-80 frames at t = 31 s, and a 11.6 s start-up backlog left a 5.4 s video PTS hole (fixture
 * sync_startstall_11). Kept, the backlog drains at the house catch-up like any held latency; the depth door bounds it.
 * Multiview publishes no g_frameq_depth (0): its window still closes at 30 s.
 * 2.0.0: the close is logged ([PTV-START]); a backlog kept past 30 s arms the "drained" line (ptv_startup_on_air). */
static _Atomic int64_t g_start_backlog_wc;   /* wall time a kept start-up backlog was noted; 0 = none / reported */

static int64_t start_queued_us(void)          /* content between the newest video read and the picture on air */
{
    int64_t vs = atomic_load_explicit(&g_ch_vsrc, memory_order_relaxed);
    int64_t vo = atomic_load_explicit(&g_ch_vout_src, memory_order_relaxed);
    return vs && vo ? vs - vo : 0;
}

int ptv_fq_startup_lossless(void)
{
    static _Atomic int64_t t0;
    static _Atomic int     closed;
    int64_t now = av_gettime_relative(), z = 0, open_us;
    if (atomic_load_explicit(&closed, memory_order_relaxed))
        return 0;
    if (!atomic_load_explicit(&t0, memory_order_relaxed))
        atomic_compare_exchange_strong(&t0, &z, now);
    open_us = now - atomic_load_explicit(&t0, memory_order_relaxed);
    if (open_us < 30000000 ||
        atomic_load_explicit(&g_frameq_depth, memory_order_relaxed) >= g_cp.frameq_cap - 8)
        return 1;
    atomic_store_explicit(&closed, 1, memory_order_relaxed);
    if (g_t_setup_us && open_us > 31000000) {   /* single input: held open by a backlog */
        atomic_store_explicit(&g_start_backlog_wc, now, memory_order_relaxed);
        av_log(NULL, AV_LOG_INFO, "[PTV-START] start-up window closed after %.0f s, held %.0f s past 30 s by a start-up "
               "backlog (%.1f s of content queued): kept, it drains at the catch-up\n",
               open_us / 1e6, open_us / 1e6 - 30, start_queued_us() / 1e6);
    } else if (g_t_setup_us)
        av_log(NULL, AV_LOG_INFO, "[PTV-START] start-up window closed after 30 s (%.1f s of content queued)\n",
               start_queued_us() / 1e6);
    return 0;
}

/* 2.0.0: start-up timing, single input (the master rung, per emitted fresh picture). The first call prints where the
 * start-up time went — the restart analyses inferred the GPU set-up (7 s on cor-3) and the backlog (12 s) from
 * unrelated lines. Afterwards it reports once when a kept start-up backlog has drained to the cushion (+1 s). */
void ptv_startup_on_air(int64_t vo_us, int64_t tick_us)
{
    static int done;
    int64_t now = av_gettime_relative(), wc;
    if (!g_t_setup_us)
        return;
    if (!done) {
        int64_t vs = atomic_load_explicit(&g_ch_vsrc, memory_order_relaxed);
        int64_t lv = atomic_load_explicit(&g_t_live_us, memory_order_relaxed);
        int64_t dc = atomic_load_explicit(&g_t_dec_us, memory_order_relaxed);
        done = 1;
        av_log(NULL, AV_LOG_INFO, "[PTV-START] first picture on air %.1f s after start: source live at %.1f s, set-up "
               "(GPU + encoders) done at %.1f s, first picture decoded at %.1f s; %.1f s of content queued behind it\n",
               (now - g_t_start_us) / 1e6, lv ? (lv - g_t_start_us) / 1e6 : -1.0, (g_t_setup_us - g_t_start_us) / 1e6,
               dc ? (dc - g_t_start_us) / 1e6 : -1.0, vs && vo_us ? (vs - vo_us) / 1e6 : 0.0);
        return;
    }
    wc = atomic_load_explicit(&g_start_backlog_wc, memory_order_relaxed);
    if (wc && start_queued_us() <= (int64_t)g_curt.cur_sp * tick_us + 1000000) {
        atomic_store_explicit(&g_start_backlog_wc, 0, memory_order_relaxed);
        av_log(NULL, AV_LOG_INFO, "[PTV-START] start-up backlog drained %.1f min after the window closed "
               "(%.1f s of content queued)\n", (now - wc) / 60e6, start_queued_us() / 1e6);
    }
}

/* 2.0.0: [PTV-FRAMEQ] event lines — a drop-oldest is a timestamp hole on the wire, and only the stats drop= counter
 * showed it. One line when a queue starts dropping, one when it has not dropped for 2 s (count + span). Followed on
 * the first queue that drops (every rung's queue drops the same pictures). */
static pthread_mutex_t fq_ep_lock = PTHREAD_MUTEX_INITIALIZER;
static AVThreadMessageQueue *fq_ep_q;
static int64_t fq_ep_n, fq_ep_t0, fq_ep_last;

static void frameq_episode(AVThreadMessageQueue *q, int dropped)
{
    int64_t now;
    if (!dropped && fq_ep_q != q)
        return;
    now = av_gettime_relative();
    pthread_mutex_lock(&fq_ep_lock);
    if (dropped && !fq_ep_q) {
        fq_ep_q = q; fq_ep_n = 0; fq_ep_t0 = now;
        av_log(NULL, AV_LOG_WARNING, "[PTV-FRAMEQ] frame queue full (%d pictures): dropping the oldest decoded "
               "pictures — a timestamp hole on the wire\n", av_thread_message_queue_nb_elems(q));
    }
    if (fq_ep_q == q) {
        if (dropped) {
            fq_ep_n += dropped;
            fq_ep_last = now;
        } else if (now - fq_ep_last >= 2000000) {
            av_log(NULL, AV_LOG_WARNING, "[PTV-FRAMEQ] stopped dropping: %"PRId64" pictures dropped over %.1f s\n",
                   fq_ep_n, (fq_ep_last - fq_ep_t0) / 1e6);
            fq_ep_q = NULL;
        }
    }
    pthread_mutex_unlock(&fq_ep_lock);
}

/* hand a frame to one rung's jitter buffer; drop-oldest in live so a stalled
 * encoder never blocks the shared decode (same behaviour as before, per rung). */
void push_frame_q(AVThreadMessageQueue *q, int live, int64_t *framedrop, AVFrame *out)
{
    int64_t fd0 = *framedrop;
    if (!live) {                                  /* offline: lossless back-pressure */
        if (av_thread_message_queue_send(q, &out, 0) < 0)
            av_frame_free(&out);
    } else {
        int ret = av_thread_message_queue_send(q, &out, AV_THREAD_MESSAGE_NONBLOCK);
        if (ret == AVERROR(EAGAIN)) {                /* full -> drop oldest, keep newest */
            AVFrame *old;
            /* v0.9.10: count drop-oldest — this is real skipped content (catch-up overflow = the latency-drain meter).
             * 2.2.2 T-501: counted BEFORE the drop takes effect (the queue mutex orders it before the output thread's
             * next pop), so the output never sees the gap our drop made with the old count (it would fill it as
             * source timing — T-084's backlog). Taken back if nothing was dropped */
            (*framedrop)++;
            if (av_thread_message_queue_recv(q, &old, AV_THREAD_MESSAGE_NONBLOCK) >= 0)
                av_frame_free(&old);
            else
                (*framedrop)--;
            if (av_thread_message_queue_send(q, &out, AV_THREAD_MESSAGE_NONBLOCK) < 0) {
                av_frame_free(&out);
                (*framedrop)++;
            }
        } else if (ret < 0) {
            av_frame_free(&out);
        }
        frameq_episode(q, (int)(*framedrop - fd0));
    }
    {   /* 0.9.18 #19: track the deepest any queue has ever been (fqhw=). Runs for the
         * blocking path too — deep-prime/bank-armed masters are exactly the queues
         * that pin deepest (the original early return blinded fqhw there). */
        int n  = av_thread_message_queue_nb_elems(q);
        int hw = atomic_load_explicit(&g_fq_hw, memory_order_relaxed);
        while (n > hw && !atomic_compare_exchange_weak(&g_fq_hw, &hw, n));
    }
}

/* memcap F2: process RSS in bytes (-1 = unknown). Linux: /proc/self/statm resident pages;
 * macOS: mach task_info. Called every ~10s from the master watchdog — negligible cost. */
static int64_t ptv_self_rss_bytes(void)
{
#if defined(__APPLE__)
    struct mach_task_basic_info mi;
    mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&mi, &cnt) == KERN_SUCCESS)
        return (int64_t)mi.resident_size;
    return -1;
#elif defined(__linux__)
    long tot = 0, res = -1;
    FILE *f = fopen("/proc/self/statm", "r");
    if (f) {
        if (fscanf(f, "%ld %ld", &tot, &res) != 2)
            res = -1;
        fclose(f);
    }
    return res > 0 ? (int64_t)res * sysconf(_SC_PAGESIZE) : -1;
#else
    return -1;
#endif
}

/* watchdog: flag (does not yet auto-recover) a stalled output/encoder so a hung
 * NVENC session is visible. A hung in-process session can't be safely torn down
 * from another thread, so auto-reinit needs process isolation — a follow-up. */
void *watchdog_thread(void *arg)
{
    VideoCtx *v = arg;
    int64_t hb_rl_vdec[PTV_MAX_INPUT] = {0};   /* 1.0.1-pre21: per-slot [PTV-STALL] rate limit (60s) */
    int64_t hb_rl_out = 0;
    /* memcap F2: RSS cap watchdog (the HTTV 26GB-in-46min runaway killed NEIGHBORS with
     * ENOMEM before the channel itself died — a per-process ceiling turns a box-wide
     * incident into one supervised respawn). PTV_RSS_CAP_MB, default 8192 (normal RSS
     * ~0.4GB; deep-prime/bank peaks measured ~2-3GB => >2.5x headroom), 0 disables.
     * Warn (60s rate limit) at >=75%; FATAL on 2 consecutive 10s samples >= cap —
     * _exit(1), never exit() (the pre26 wedge lesson). Master watchdog only. */
    int64_t rss_cap_bytes = -1, rss_warn_last = 0;
    int     rss_breaches = 0, wd_pass = 0;
    while (!v->output_done) {
        av_usleep(500000);
        if (v->is_master && ++wd_pass >= 20) {
            wd_pass = 0;
            if (rss_cap_bytes < 0) {
                /* pre27 review finding 4 — harden the parse: atoll("8G")=8 would arm an
                 * 8MB cap (a guaranteed ~20s respawn loop) and atoll("abc")=0 silently
                 * disabled the watchdog. Non-numeric = OFF with a warning; numeric 0
                 * (or negative) = OFF as documented; 0 < mb < 1024 = implausible,
                 * warn loudly and clamp to 1024. One line states the effective cap. */
                const char *rc = getenv("PTV_RSS_CAP_MB");
                int64_t mb = 8192;
                if (rc) {
                    char *end = NULL;
                    mb = strtoll(rc, &end, 10);
                    if (end == rc) {
                        av_log(NULL, AV_LOG_WARNING,
                               "[PTV-MEMCAP] PTV_RSS_CAP_MB='%s' is not a number — RSS cap "
                               "watchdog OFF\n", rc);
                        mb = 0;
                    } else if (mb > 0 && mb < 1024) {
                        av_log(NULL, AV_LOG_WARNING,
                               "[PTV-MEMCAP] PTV_RSS_CAP_MB='%s' < 1024 MB is implausible "
                               "(a unit suffix like '8G' parses as 8) — clamped to 1024 MB\n",
                               rc);
                        mb = 1024;
                    }
                }
                rss_cap_bytes = mb > 0 ? mb * 1048576 : 0;
                if (rss_cap_bytes > 0)
                    av_log(NULL, AV_LOG_INFO,
                           "[PTV-MEMCAP] RSS cap watchdog armed: %lld MB (10s samples; warn "
                           "at 75%%, exit on 2 consecutive samples >= cap)\n", (long long)mb);
                else
                    av_log(NULL, AV_LOG_INFO, "[PTV-MEMCAP] RSS cap watchdog OFF\n");
            }
            if (rss_cap_bytes > 0) {
                int64_t rss = ptv_self_rss_bytes();
                if (rss >= rss_cap_bytes) {
                    if (++rss_breaches >= 2) {
                        av_log(NULL, AV_LOG_FATAL,
                               "[PTV-MEMCAP] RSS %.2f GB >= cap %.2f GB on 2 consecutive samples — "
                               "memory runaway (HTTV class); exiting for supervised respawn "
                               "(PTV_RSS_CAP_MB=%lld, 0 disables)\n",
                               rss / 1073741824.0, rss_cap_bytes / 1073741824.0,
                               (long long)(rss_cap_bytes / 1048576));
                        fflush(NULL);
                        _exit(1);
                    }
                    av_log(NULL, AV_LOG_WARNING,
                           "[PTV-MEMCAP] RSS %.2f GB >= cap %.2f GB (sample 1 of 2) — fatal on the "
                           "next 10s sample\n", rss / 1073741824.0, rss_cap_bytes / 1073741824.0);
                } else {
                    rss_breaches = 0;
                    if (rss >= 0 && rss >= rss_cap_bytes - rss_cap_bytes / 4) {
                        int64_t wnow = av_gettime_relative();
                        if (wnow - rss_warn_last >= 60000000) {
                            rss_warn_last = wnow;
                            av_log(NULL, AV_LOG_WARNING,
                                   "[PTV-MEMCAP] RSS %.2f GB at >=75%% of the %.2f GB cap — "
                                   "memory growth under way (capture pmap + [PTV-AFMT]/[PTV-CUSHION] "
                                   "lines now; PTV_RSS_CAP_MB tunes the ceiling)\n",
                                   rss / 1073741824.0, rss_cap_bytes / 1073741824.0);
                        }
                    }
                }
            }
        }
        /* 1.0.1-pre21 thread-position heartbeats (design note at the g_hb_* externs): the
         * MASTER rung's watchdog (a different thread from every stamped one) checks the
         * stamps each pass. A vdec stamp >5s old while its input's demux stamp is fresh
         * (<2s) = the Azorse-wedge signature (vdec frozen in a futex, video_q full, frame_q
         * empty — input flowing); one line per 60s per slot names the position. The
         * output/stats beat is checked the same way (its "input" evidence is any fresh
         * demux). Reporting only — recovery stays with the supervisor/self-heal layers. */
        if (v->is_master) {
            int64_t hnow = av_gettime_relative();
            int s2, any_demux_fresh = 0;
            for (s2 = 0; s2 < PTV_MAX_INPUT; s2++) {
                int64_t dw = atomic_load_explicit(&g_hb_demux_wall[s2], memory_order_relaxed);
                int64_t vw = atomic_load_explicit(&g_hb_vdec_wall[s2], memory_order_relaxed);
                if (dw && hnow - dw < 2000000) any_demux_fresh = 1;
                if (!vw || !dw)
                    continue;                       /* slot never stamped = not an active input */
                if (hnow - vw > 5000000 && hnow - dw < 2000000 &&
                    hnow - hb_rl_vdec[s2] >= 60000000) {
                    hb_rl_vdec[s2] = hnow;
                    av_log(NULL, AV_LOG_ERROR,
                           "[PTV-STALL] vdec thread (in%d) stalled %.0fs at %s "
                           "(dec=%"PRId64", vq=%d, frameq=%d) — input flowing\n",
                           s2, (hnow - vw) / 1000000.0,
                           ptv_hb_name(atomic_load_explicit(&g_hb_vdec_pos[s2], memory_order_relaxed)),
                           atomic_load_explicit(&g_hb_vdec_dec[s2], memory_order_relaxed),
                           atomic_load_explicit(&g_hb_vq[s2], memory_order_relaxed),
                           atomic_load_explicit(&g_frameq_depth, memory_order_relaxed));
                }
            }
            {
                int64_t ow = atomic_load_explicit(&g_hb_out_wall, memory_order_relaxed);
                if (ow && hnow - ow > 5000000 && any_demux_fresh &&
                    hnow - hb_rl_out >= 60000000) {
                    hb_rl_out = hnow;
                    av_log(NULL, AV_LOG_ERROR,
                           "[PTV-STALL] output/stats thread stalled %.0fs at %s (frameq=%d)\n",
                           (hnow - ow) / 1000000.0,
                           ptv_hb_name(atomic_load_explicit(&g_hb_out_pos, memory_order_relaxed)),
                           atomic_load_explicit(&g_frameq_depth, memory_order_relaxed));
                }
            }
        }
        int64_t le = v->last_emit_us;
        if (v->emitted > 0 && le > 0) {
            int64_t age = av_gettime_relative() - le;
            if (age > PTV_WD_DEADLINE_US) {
                if (!v->stalled) {
                    av_log(NULL, AV_LOG_WARNING,
                        "[PTV-WATCHDOG] output stalled %.1fs — encoder not advancing (input keeps draining)\n",
                        age / 1000000.0);
                    v->stalled = 1;
                }
            } else {
                v->stalled = 0;
            }
        }
    }
    return NULL;
}

/* 0.9.18 M1 — resolve ALL cushion/queue sizing in ONE place: the env parses, the genlock
 * preroll default, the deep-prime side-cars (env-override-wins ordering preserved: side-cars
 * BEFORE the explicit PTV_DELIVERY_CAP_MS/PTV_DELIVERY_MAXQ reads), the per-track audio_q
 * depth rule and the deep-prime derivation — all moved VERBATIM from main()'s env block and
 * transcode()'s alloc sites. Writes the same g_* globals as before (they stay the source for
 * everything not yet repointed) and mirrors the results into *cp. Called once in transcode()
 * setup, after out_fps/n_audio/live are known and before the first consuming allocation —
 * i.e. before any thread starts, so cp is immutable once running.
 * NOTE: PTV_FRAMEQ (+ its NVENC registration-cache warning) stays in main(): g_frameq_cap is
 * consumed by the multiview hold.q alloc BEFORE this runs; mirrored into cp->frameq_cap here. */
void resolve_cushions(CushionPlan *cp, int live, int multiview,
                             AVRational out_fps, int n_audio)
{
    /* ONCE-ONLY: the deep-prime side-cars below ACCUMULATE onto g_delivery_cap_us/g_videoq
     * (+=/FFMAX) — a second call in one process would compound the sizing. transcode() runs
     * once per process today; keep it that way or make these idempotent first. */
    { const char *cm = getenv("PTV_CUSHION_MS"); if (cm && atoi(cm) > 0) { int x = atoi(cm); if (x < 1000) x = 1000; if (x > 10000) x = 10000; g_cushion_ms = x; } }   /* adaptive RAISED tier */
    { const char *pe = getenv("PTV_PREROLL_MS"); if (pe) { int v = atoi(pe); if (v < 0) v = 0; if (v > 30000) v = 30000; g_preroll_ms = v; g_preroll_set = 1; } }  /* §13: startup cushion target (ms), bounded 0-30s */
    { const char *vq = getenv("PTV_VIDEOQ"); if (vq && atoi(vq) > 0) g_videoq = atoi(vq); }   /* video_q depth (startup-burst absorb) */
    { const char *cm = getenv("PTV_CUSHION_MAX_MS"); if (cm && atoi(cm) > 0) g_cushion_max_ms = atoi(cm); }  /* v0.9.14: AUTO-BANK ceiling (default 12000) */
    { const char *cq = getenv("PTV_CUSHION_QUIET_S"); if (cq && atoi(cq) > 0) g_cushion_quiet_us = (int64_t)atoi(cq) * 1000000; }  /* T-682 test hook */
    { const char *bd = getenv("PTV_BANK_DECAY_S"); if (bd && atoi(bd) > 0) g_bank_decay_us = (int64_t)atoi(bd) * 1000000; }  /* v0.9.14: quiet time before bank retires (test hook; default 1 h since pre20) */
    if (g_genlock && !g_preroll_set) g_preroll_ms = 1000;  /* v0.9.1: default the single-input prime to ~1s (frame_q cushion) — smooths decode-rate dips while video+gate-hold stays under the 3s gate cap (cap scaling stays dormant). Deep video_q prime + cap-scale remain available for explicit high PTV_PREROLL_MS (bursty Fintech-class). PTV_PREROLL_MS overrides, PTV_NO_GENLOCK reverts to 350. */
    if (g_preroll_ms > 1600) g_delivery_cap_us += (int64_t)g_preroll_ms * 1000;  /* v0.9.0: the deep input prime delays VIDEO ~g_preroll_ms; the §7.5a gate holds audio+copy to match (it IS the audio-side of the whole-stream delay), so size its cap to the prime — else it force-releases and audio leaks ahead (TruBLU dlvforced). Explicit PTV_DELIVERY_CAP_MS (below) overrides. */
    if (g_preroll_ms > 1600) g_delivery_maxq = FFMAX(g_delivery_maxq, (int)(g_delivery_cap_us / 1000000 * 256));  /* v0.9.0: the deeper hold needs more FIFO nodes (≤ cap_s × Σ stream pkt-rates); without this a multi-audio channel (2 transcoded + copied AC-3) hits the maxq backstop and back-pressure-stalls before the cap. Explicit PTV_DELIVERY_MAXQ (below) overrides. */
    /* §13: a cushion deeper than frame_q (~1.6s) is carried by video_q -> size it to hold the
     * backlog (packets ~= preroll_ms x out_fps + margin), bounded. Default 350ms -> no change. */
    if (g_preroll_ms > 1600) { int pps = out_fps.num > 0 && out_fps.den > 0 ? (int)((out_fps.num + out_fps.den - 1) / out_fps.den) : 60;  /* v0.9.18.4 M6: exact video pkt/s (was pessimistic 60/s) — mutually consistent with deep_prime_pkts' out_fps sizing */
        int need = (int)((int64_t)g_preroll_ms * pps / 1000) + 64; if (need > 2048) need = 2048; if (g_videoq < need) g_videoq = need; g_aq_cap = PTV_AQ_PREROLL; }  /* deep prime: also raise the pre-h0 audio ring (default stays 256 = byte-identical) */
    /* 2.3 T-583: the gate holds what the source labels ahead of its pictures, as sent — the FIFO backstop must not be
     * the limit first. At 1024 nodes (21.8 s of one AAC track) a source restart that left the audio labelled 35 s ahead
     * filled it: the audio thread blocked on the full FIFO, the demux audio queue shed its oldest packets, and
     * aresample padded every shed stretch with as much silence — the lead never drained, ~0.1 s of sound per 1.7 s to
     * the end (the restartlate construct, labels 35 s apart). Sized for PTV_DLV_HOLD_S of lead at the file's
     * packet rate: the file's Σ 256/s, or 50/s per audio track (AAC 48 kHz ~47/s) + 64/s for the rest when more tracks
     * share the FIFO (a mosaic); nodes exist only while held, so a healthy channel (a hold of 2-3 s) is unchanged.
     * PTV_DELIVERY_MAXQ still overrides. Limit (Codex 2026-12-14, accepted): 50/s covers the broadcast codecs (AAC ~47,
     * MP2 ~42, AC-3 ~31); a PCM track (pcm_bluray 200/s) would fill it sooner */
    g_delivery_maxq = FFMAX(g_delivery_maxq, PTV_DLV_HOLD_S * FFMAX(256, 64 + 50 * FFMAX(n_audio, 0)));
    { const char *dc = getenv("PTV_DELIVERY_CAP_MS"); if (dc && atoi(dc) > 0) g_delivery_cap_us = (int64_t)atoi(dc) * 1000; }  /* force-release ceiling (A0 ≈1.5–2s) */
    { const char *dq = getenv("PTV_DELIVERY_MAXQ");   if (dq && atoi(dq) > 0) g_delivery_maxq = atoi(dq); }                    /* hold-FIFO size backstop */
    /* v0.9.18.4 M6: video_q must be able to HOLD the auto-bank ceiling. Measured (59.94 fixture,
     * A/B): the default capacity (512 pkts = 8.5s @59.94 + ~2.7s frame_q ~= 11.2s) covers most
     * escalations — the exposed corner is a 59.94fps channel banking at the FULL 12s ceiling
     * (11.2 < 12; NTSC holds ~17s, never bound). Close the corner: live channels (the only ones
     * that can bank) get capacity for ceiling x out_fps. Slots are pointers; memory materializes
     * only while a bank actually holds (~5MB compressed at 3Mbps x 12s). */
    if (live) {
        int pps2 = out_fps.num > 0 && out_fps.den > 0 ? (int)((out_fps.num + out_fps.den - 1) / out_fps.den) : 60;
        int bank_need = (int)(g_cushion_max_ms / 1000 * pps2) + 64;
        if (bank_need > 2048) bank_need = 2048;
        if (g_videoq < bank_need) g_videoq = bank_need;
    }

    {
        /* §13: deep prime delays video ~preroll_ms, so audio must buffer that long without the
         * demux dropping on a full audio_q during bursts. Size audio_q to the cushion (~50 audio
         * frames/s + margin), bounded; default 350ms -> PTV_QDEPTH unchanged. */
        int aqd = PTV_QDEPTH;
        /* v0.9.14.2 AUTO-BANK: clumped delivery slams a whole burst of audio into this queue at
         * once (Unique_TV live: 7s clump = ~330 pkts into the old 48-deep queue -> adrop ~25/s =
         * HALF the audio dropped at the demux door = the clicks, with a perfect video bank and an
         * idle gate). Size it for the bank ceiling with the SAME formula the manual deep preroll
         * uses — the last of its three sizing side-cars (video_q, gate FIFO, audio_q) applied
         * automatically. Live only; a pointer array, so capacity is free. */
        if (live) { int need = (int)(g_cushion_max_ms * 50 / 1000) + 48; if (need > 2048) need = 2048; if (aqd < need) aqd = need; }
        if (g_preroll_ms > 1600) { int need = (int)((int64_t)g_preroll_ms * 50 / 1000) + 48; if (need > 2048) need = 2048; if (aqd < need) aqd = need; }
        cp->audioq_pkts = aqd;
    }

    /* §13: deep startup cushion target (packets ~= preroll_ms x fps). Single-input + multiview inputs
     * (both can be bursty, v0.9.0), and only when the cushion exceeds frame_q (~1.6s) -> then decode_thread delays its start
     * until video_q banks this much. Default 350ms -> 0 -> no delay (byte-identical).
     * NOTE: out_fps approximates the INPUT packet rate (exact when in==out fps, i.e. no -r
     * conversion / not field-rate); bursty single-input channels have in==out so it holds.
     * CLAMP to g_videoq-32 so the prime-wait is always satisfiable (video_q is the cap the
     * banked packets sit in; a target above it could never be reached -> always time out). */
    cp->deep_prime_pkts = 0;
    if (!multiview && out_fps.num > 0) {         /* v0.9.1: deep video_q prime is single-input only; multiview relies on the compositor's hold.q (already a paced per-input de-jitter buffer) */
        int tgt = (int)((int64_t)g_preroll_ms * out_fps.num / (1000LL * out_fps.den));
        if (tgt > g_videoq - 32) tgt = g_videoq - 32;
        if (tgt > g_frameq_cap - 8) cp->deep_prime_pkts = tgt;
    }
    cp->deep_prime_budget_us = (int64_t)g_preroll_ms * 2000;   /* 2x preroll_ms, in us (decode start-delay budget) */
    cp->vid_pps = out_fps.num > 0 && out_fps.den > 0
                ? (int)((out_fps.num + out_fps.den - 1) / out_fps.den) : 60;  /* v0.9.18.4 M6; unknown rate -> pessimistic 60 */

    /* §7.5b (1.0.1-pre12) video-side hold sizing. Cap default 6s = the loudnorm ~3s audio-latency
     * class with margin (mirrors PTV_DELIVERY_CAP_MS practice: precise release must win before the
     * backstop). FIFO backstop = cap × video pkt/s + margin, bounded — nodes are per-enqueue, so
     * capacity is free; the packets themselves bound RSS at ~cap × rung bitrate (6s × 3.8Mbps top
     * rung ≈ 2.9MB, ≈ 7MB across the 6-rung ladder at the ladder's summed ~9.7Mbps). */
    cp->vdlv_cap_us = 6000000;
    { const char *vc = getenv("PTV_VDELIVERY_CAP_MS"); if (vc && atoi(vc) > 0) cp->vdlv_cap_us = (int64_t)atoi(vc) * 1000; }
    cp->vdlv_maxq = (int)(cp->vdlv_cap_us / 1000000 * cp->vid_pps) + 64;
    if (cp->vdlv_maxq < 512)  cp->vdlv_maxq = 512;
    if (cp->vdlv_maxq > 2048) cp->vdlv_maxq = 2048;

    cp->preroll_ms        = g_preroll_ms;
    cp->videoq_pkts       = g_videoq;
    cp->frameq_cap        = g_frameq_cap;
    cp->aq_prehold        = g_aq_cap;
    cp->delivery_cap_us   = g_delivery_cap_us;
    cp->delivery_maxq     = g_delivery_maxq;
    cp->cushion_raised_us = (int64_t)g_cushion_ms * 1000;
    cp->bank_ceil_us      = g_cushion_max_ms * 1000;
    cp->bank_decay_us     = g_bank_decay_us;
    (void)n_audio;   /* reserved: M6 folds the per-track pkt-rate sizing (35/50/60) in here */
}

