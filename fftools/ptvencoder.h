#ifndef FFTOOLS_PTVENCODER_H
#define FFTOOLS_PTVENCODER_H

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

#define PTV_QDEPTH      48     /* demux->decode packet queue (~1s jitter) */
/* 0.9.18 R1+R3/R4 (map: analysis/ptvencoder-0918-implementation-map.md §2): demux-side
 * rate-sensing state, hoisted verbatim from function-local statics in demux_dispatch (R1),
 * with the published rate atomics folded in (R3). One per INPUT — the instance lives in
 * the Input struct (R4), wired to the demux (writer) and output threads (readers) at
 * transcode() setup like h0/house_skew. Non-zero initializers are set in the per-input
 * init loop (former statics'/globals' initializers, verbatim). */
typedef struct RateEstimator {
    int64_t c0, w0, ema_q20;        /* tight-FLL sub-window anchor + rate EMA (Q20) */
    int_least64_t ep_prev;          /* disturbance epoch of the current sub-window */
    int     chunks;                 /* clean FLL chunks (lock at 8) */
    int64_t cf_ema_q20;             /* coarse clock-follow rate EMA (Q20) */
    int     cf_chunks, cf_wins, cf_la_acc, cf_la_tot, cf_frozen;
    /* published outputs (demux thread writes, output threads read; relaxed atomics) */
    _Atomic int64_t cf_rate_q20;    /* coarse source rate (content-us/wall-us, Q20) */
    _Atomic int     cf_locked;      /* 20 clean chunks (~60s) before the servo may follow */
    _Atomic int64_t src_rate_q20;   /* recovered source rate (content-µs/wall-µs), Q20 */
    _Atomic int     src_rate_locked;/* 0 until the FLL trusts the estimate */
    int     reg_k;                  /* 2.2.1 T-471: its regulator (input index; -1 = mosaic / none) */
} RateEstimator;
/* 0.9.18 R1+R3/R4: master-output-side house-rate actuation state (the ladder's memory).
 * One per HOUSE CLOCK — the instance is a transcode()-scope struct shared by the rung set
 * (master writes, all rungs apply rho_corr_ppm), wired via VideoCtx like h0/house_skew. */
typedef struct HouseRateState {
    int cf_following;               /* clock-follow hysteresis latch (arm >5000, release <2000 ppm) */
    int     cf_sat_dir;             /* 2.0.1 T-090: direction the occupancy servo is pinned at its ±0.6 % limit (+1 slow / -1 fast / 0) */
    int64_t cf_sat_since;           /* 2.0.1 T-090: wall time it got pinned there */
    int64_t occ_ema_milli;          /* WUCR: EMA-filtered master frame_q occupancy (milli-frames); master-thread only, non-atomic */
    int     occ_ema_seeded;         /* WUCR: seed the EMA to the first occupancy sample so there is no startup-ramp transient */
    int64_t reprime_start;          /* 0.9.10.1: wall time the CURRENT reprime engagement began (0 = idle). An
                                     * engagement is hard-capped at 10s, then a 300s cooldown applies UNCONDITIONALLY
                                     * — the 0.9.10 "continuing" clause let occupancy oscillating around the trigger
                                     * re-arm forever (observed live: AWE film segments pinned the house at 0.77x). */
    int64_t reprime_last_end;       /* wall time the last engagement ended (cooldown reference) */
    int64_t bk_arr_wc;              /* 2.0.1 T-361: the last video read the bank margin was sampled at (0 = none yet) */
    int     bk_have;                /* 2.0.1 T-361: video_q + frame_q at that read (packets + frames) */
    _Atomic int64_t rho_corr_ppm;   /* WUCR ρ: applied house-rate correction (ppm, corr>0 = house slower); ±6% clamp (±30% under re-prime) */
} HouseRateState;
/* 0.9.18 M1 — CushionPlan: ALL cushion/queue sizing derived in ONE place (resolve_cushions()),
 * in the units each value is consumed in. The g_* globals above stay authoritative for every
 * consumer not yet repointed (mv compositor, BANK escalate/decay writes, adaptive GROW/SHRINK
 * runtime stores, stats/log lines); resolve_cushions() assigns them AND mirrors them here. */
typedef struct CushionPlan {
    /* startup-resolved (env + genlock defaulting + deep-prime side-cars) */
    int      preroll_ms;           /* resolved: env | genlock 1000 | 350   (replaces g_preroll_ms reads) */
    int      videoq_pkts;          /* video_q capacity                     (g_videoq) */
    int      frameq_cap;           /* per-rung frame_q capacity            (g_frameq_cap; parse stays in main()) */
    int      audioq_pkts;          /* per-track audio_q capacity (live/deep rules folded in) */
    int      aq_prehold;           /* pre-h0 audio ring depth              (g_aq_cap) */
    int      deep_prime_pkts;      /* video_q startup bank; 0 = off        (single-input, from out_fps) */
    int64_t  deep_prime_budget_us; /* decode start-delay budget (2x preroll) */
    int64_t  delivery_cap_us;      /* gate force-release BASE (pre-bank)   (g_delivery_cap_us at init) */
    int      delivery_maxq;        /* gate FIFO backstop                   (g_delivery_maxq) */
    int64_t  cushion_raised_us;    /* adaptive RAISED tier                 (g_cushion_ms*1000) */
    int64_t  bank_ceil_us;         /* AUTO-BANK ceiling                    (g_cushion_max_ms*1000) */
    int64_t  bank_decay_us;        /* quiet time before the bank retires   (g_bank_decay_us) */
    int      vid_pps;              /* v0.9.18.4 M6: VIDEO packets/second = ceil(out_fps) — the ONE
                                    * seconds->video_q-packets rate (was three constants: bank 35/s,
                                    * side-car 60/s, deep-prime out_fps; a 50/59.94fps channel's bank
                                    * was sized ~30-42% under its us target). AUDIO sizing keeps its
                                    * own 50/s: that is an AAC frame rate (48kHz/1024 ~= 47/s), not
                                    * a video rate — intentionally NOT unified. */
    int64_t  vdlv_cap_us;          /* §7.5b video-hold escape/age backstop (PTV_VDELIVERY_CAP_MS, default 6s
                                    * = the loudnorm ~3s audio-latency class with margin) */
    int      vdlv_maxq;            /* §7.5b video hold FIFO backstop (vdlv_cap × vid_pps + margin) */
} CushionPlan;
/* ===================== §7.5a delivery-alignment gate (P1) — per output rung =====================
 * Dense near-zero-latency streams (transcoded audio + copied AC-3/MP2) are HELD here instead of
 * going straight to mux_q; the rung's VIDEO encode_push publishes its newest emitted DTS and DRAINS
 * every held packet whose DTS the video has reached — so audio/copy reach the muxer in lockstep with
 * the (≈1s later) video for the SAME content, instead of ~1s ahead on the wire. PTS are NEVER
 * modified — only WHEN a packet reaches the muxer. One drainer (the rung's video output thread),
 * many enqueuers (N audio threads + the demux/copy thread); a small mutex guards the list. NO control
 * loop — a deterministic release gate (NFR-SIMPLE). */
typedef struct DlvNode {
    AVPacket       *pkt;
    int64_t         dts_us;     /* packet DTS on the (content − h0) µs axis (shared with video) */
    int64_t         enq_us;     /* monotonic wall time enqueued (for the cap_us age release) */
    struct DlvNode *next;
} DlvNode;

typedef struct DlvGate {
    AVThreadMessageQueue *mux_q;        /* release target (this rung's muxer queue) */
    pthread_mutex_t lock;
    pthread_cond_t  space;              /* signalled when the drain frees a slot (blocking enqueuers wait) */
    DlvNode        *head, *tail;
    int             count, maxq;
    int             closed;             /* video thread done → enqueuers fall through to a direct send */
    int             inited;
    _Atomic int64_t cap_us;     /* v0.9.14: runtime-adjustable (AUTO-BANK extends it so audio waits out long stalls) */
    _Atomic int64_t v_enc_dts_hi;       /* newest video DTS the encoder has emitted (µs); INT64_MIN = none yet */
    _Atomic int64_t v_hi_change_wc;     /* monotonic wall time v_enc_dts_hi last ADVANCED — stall detector:
                                         * the cap force-release fires only when video is GENUINELY stuck
                                         * (this hasn't moved within cap_us), NOT when the pipeline merely
                                         * carries a long-but-healthy steady hold (preroll + audio-ahead +
                                         * encoder latency ≈ a few s). Absolute-age cap mis-fired there. */
    /* stats (NFR-OBS) */
    _Atomic int64_t st_hold_us;         /* age of the oldest still-held packet at the last drain */
    int64_t         drop_log_wc;        /* 2.0.0 T-101: wall us of the last [PTV-DLV] drop line (under lock) */
    _Atomic int64_t st_forced;          /* cap_us-forced releases (encoder latency > cap) */
    _Atomic int64_t st_dropped;         /* non-blocking copy drops on a full FIFO */
    /* ---- §7.5b (1.0.1-pre12) SYMMETRIC gate: the video-side hold (see ptvencoder_gate.c
     * header for the model + the deadlock invariant). vhead/vtail/vcount are touched ONLY by
     * the rung's video output thread (deliver + drain + flush all run there) — no lock. ---- */
    int             v_on;               /* video hold armed (single-input live + gated audio present) */
    DlvNode        *vhead, *vtail;      /* held EARLY video, FIFO (video output thread only) */
    int             vcount, vmaxq;      /* vmaxq: force-release-oldest backstop (never blocks, never drops) */
    int64_t         v_band_us;          /* tolerance: video may run this far past a_dlv_dts_hi (PTV_VDLV_BAND_US) */
    int64_t         v_cap_us;           /* audio-death escape + per-packet age backstop (PTV_VDELIVERY_CAP_MS) */
    int             v_birth_flow;       /* task #48 (mv): video FLOWS at birth until the first audio delivery —
                                         * mv audio anchors at first DISPLAY, so at the first video packet the
                                         * §7.5a FIFO is still empty (count==0) and the single-input birth rule
                                         * would hold video, unbounding the encoder's startup race past mux_q
                                         * backpressure and flipping healthy channels' equilibrium to
                                         * dlvhold=0/vdlvhold≈1s (measured). Flowing at birth keeps healthy mv
                                         * stock-identical; a wall-late audio path still converges once its
                                         * first delivery lands (one-time ≤fill transient). */
    int             v_disarmed;         /* audio-death escape tripped → video flows direct until audio resumes */
    int64_t         v_disarm_wc;        /* wall time of the disarm (re-arm when a_hi_change_wc passes it) */
    /* 1.0.1-pre17 (owner mandate: af-independence must never need per-channel config): the
     * escape/age cap AUTO-SIZES to the MEASURED audio-chain lateness. v_cap_base = the
     * configured floor (default 6s / PTV_VDELIVERY_CAP_MS, now an override-floor, not a
     * tuning knob); v_lat_ema = EMA of (v_enc_dts_hi − a_dlv_dts_hi) sampled per video
     * drain WHILE audio is actively delivering (a_hi_change_wc fresh <2s — an audio
     * OUTAGE must not inflate the escape timer); v_cap_us = clamp(base, 1.5×ema,
     * PTV_VDLV_CEIL_US) recomputed there. A >4s -af chain (the class the legend used to
     * say "raise the env for") now sizes its own hold; the 12s ceiling matches the
     * CUSHION_MAX posture (beyond it = an upstream incident, not something to buffer).
     * All fields video-output-thread-only (like the rest of the v-side). */
    int64_t         v_cap_base;         /* configured floor (env or 6s default) */
    int64_t         v_lat_ema;          /* EMA of the enc-vs-delivered content skew (µs) */
    int             v_lat_seed;         /* EMA seeded */
    int64_t         v_cap_log_wc;       /* rate limit for the cap-resize INFO line */
    int64_t         v_rel_age;          /* 2.0.0-pre9.4 (T-083): EMA of a held packet's age at a normal (due) release —
                                         * the steady hold latency an audio stall keeps flowing at */
    int64_t         v_stall_log_wc;     /* rate limit for the stall line */
    int             v_stall_on;         /* 2.0.0-pre9.6: an audio delivery stall is in progress */
    int64_t         v_stall_age0;       /* the hold latency (head age) when it began — kept during the stall (µs) */
    _Atomic int64_t a_dlv_dts_hi;       /* newest audio/copy DTS DELIVERED to mux_q (µs); INT64_MIN = none yet */
    _Atomic int64_t a_hi_change_wc;     /* wall time a_dlv_dts_hi last ADVANCED (escape/re-arm detector) */
    _Atomic int64_t st_vhold_us;        /* stats vdlvhold=: age of the oldest held video at the last video drain */
    _Atomic int64_t st_vforced;         /* backstop releases (vmaxq overflow + aged-while-audio-flowing) */
    /* ---- 1.0.1-pre18 PER-STREAM delivered watermarks (g_perstream_wm; the pre17 (B)
     * KNOWN OPEN, owner-approved): the shared a_dlv_dts_hi is the LEAST-delayed stream's
     * high-water, so on a MIXED rung (loudnorm'd AAC ~3s late + copied AC-3 ~0s) the
     * slower stream's wire alignment depended on latency coincidence. The video hold now
     * keys on the MINIMUM watermark across currently-LIVE gated audio streams (per output
     * stream_index); a stream with no delivery for >2s is stale and EXCLUDED, so a dead
     * track can never hold video (the §7.5b disarm's audio-outage class stays keyed on
     * the aggregate a_hi_change_wc). All fields video-output-thread-only (delivery and
     * the video hold both run there) — no lock, plain fields. */
#define PTV_DLV_MAX_AS 16
    int             as_n;                   /* registered gated audio streams (first-delivery) */
    int             as_idx[PTV_DLV_MAX_AS]; /* output stream_index per slot */
    int64_t         as_hi[PTV_DLV_MAX_AS];  /* per-stream delivered-DTS high-water (µs) */
    int64_t         as_wc[PTV_DLV_MAX_AS];  /* wall µs of that stream's last delivery (staleness) */
} DlvGate;

/* §7.5b auto-size ceiling (1.0.1-pre17): the measured-lateness cap growth stops here — an
 * audio chain claiming to buffer more than this is an upstream incident to surface, not
 * latency to add (the CUSHION_MAX philosophy). An explicit PTV_VDELIVERY_CAP_MS above the
 * ceiling still wins (the floor is never clipped). */
#define PTV_VDLV_CEIL_US 12000000
/* §7.5b tolerance band: a video packet may lead the audio DELIVERED high-water by this much
 * before it is held. Must exceed one video tick + one audio frame (~60ms) so a healthy channel
 * (audio waiting in the gate, a_hi tracking the video front within a tick) NEVER holds — and it
 * is the steady wire skew a held (loudnorm-class) channel converges to, so keep it well under
 * the ~2s sync_check class; 300ms also clears the muxer's 200ms max_interleave_delta. */
#define PTV_VDLV_BAND_US 300000

#define PTV_MAX_RUNG 8
#define PTV_MAX_AUDIO 8    /* max transcoded audio output tracks (multi-language, multiview slots) */
#define PTV_APARK 2048      /* per-track parked decoded frames (mosaic sound bound): ~43 s of 21 ms frames */
#define PTV_APARK_SPAN_US 6000000   /* 2.1 T-411 pre6: the sound line's depth in content (the slot's picture queue: ~5.3 s) */
#define PTV_HRING 256       /* T-586: frames kept from a hold (bounded by PTV_HRING_US) */
#define PTV_HRING_US 2000000
#define PTV_AQ_PREROLL 1024 /* per-track pre-h0 audio buffer (frames, ~21s @47fps): preserve a slot's audio head
                            * while its video decodes its first frame (sets h0), instead of dropping
                            * it (which made that slot's audio start ~h0-acquire-delay late). Bounded
                            * ring (drop-oldest) so a never-arriving video can't grow it unboundedly. */
#define PTV_MAX_INPUT 4    /* max composited inputs (multiview): 1 / 2 / 4 */
#define PTV_MV_SKEW_CAP_US 250000   /* multiview per-slot audio skew cap (async budget) */
#define PTV_MV_VLAG_ROUND_US 100000 /* 2.2.3 T-515: a mosaic slot's picture within this of its realized lag is tick
                                     * rounding (up to a tick at 20 fps and above), farther = off its place */

/* ===================== 1.0.1-pre15 — glue classification (#33) =====================
 * NORMATIVE DESIGN = analysis/ptvencoder-33-glue-classification.md (§refs below are its
 * sections). Classification/routing fixes on the pre4–pre7 glue machinery — the flush tree,
 * AGLUE verdicts, pair-expect handshake and absorber all stay; what changes is which OWNER
 * each event class routes to. One revert switch: PTV_NO_GLUECLASS=1 (g_glueclass).
 *   E5 pad ledger: per track, the last N applied GAP-pads {step_us, wall_us} not yet
 *   cancelled (written at the forward GAP verdict, consumed by §2.2 rule 3a — a backward
 *   step matching a recent pad is the pad's RETURN leg and must be APPLIED (aresample drops
 *   the pad's inserted silence), never relabel-erased: the rr14-A3 b1 round-trip bake).
 *   The NEWEST open entry is also published per track (atomics below) so the demux §5.A.2
 *   absorber can decline to erase the return leg at the packet layer (where sub-1s backward
 *   steps are normally absorbed before AGLUE ever sees them). Match rule (both sites):
 *   |step + pad| <= max(80ms, pad/4), pad younger than the TTL. */
#define PTV_GLUE_PAD_LED     4
/* 1.0.1-pre16 #47 (Fashion 2026-07-18): sanity bounds the two live incidents demanded.
 * MAX_ROUTE: a flush mismatch beyond this is REFUSED regardless of label health — source
 * A/V misalignment beyond ~2min has no content-alignment reality (largest REAL routed
 * mismatch ever observed: PATRIOT +30.8s; Fashion's ±11594s opposite-jump pair computed a
 * +23188s "mismatch" and pre15 routed it to the resampler). TW_CAP: the §2.4 tripwire may
 * synthesize at most this much at the swr boundary; a parked slip beyond it is upstream
 * chaos, not something to actuate (Fashion: tripwire synthesized ~2800s and pinned the
 * channel at async for hours). */
#define PTV_GLUE_TW_CAP_US    (2LL * AV_TIME_BASE)
/* 1.0.1-pre23 #60/#61 BOUNDED CONVERGENCE (g_convcap; PTV_NO_CONVCAP=1 reverts A+B+C as one).
 * The Avivando OOM class (2026-07-23, 183GB anon-RSS → whole-box outage): a channel with
 * RECURRING label-jump seams on a continuously flowing feed hands each above-cap AGLUE step
 * to "aresample converges it"; the convergence never completes before the next seam, the
 * re-measured step stacks the unconverged backlog (each order ~2× the last: +1.2s→+702s in
 * 23min), and every order is an UNCAPPED swr_inject_silence allocation. Three layers:
 *   A admission cap  — a single accepted order above PTV_CONV_CAP_S (default 60s) is never
 *     handed to the resampler: folded label-neutrally instead (glue_off, the pre20 fold —
 *     door labels continuous, nothing reaches swr). The 2026-07-18 Q5 mandate is PRESERVED
 *     for in-cap orders (PATRIOT 30.8s passes through; latency stays unbounded while a
 *     convergence SHRINKS).
 *   B ladder escape  — a NEW above-cap step arriving while an order is in flight, whose
 *     magnitude (≈ the re-measured total backlog — the shared-flush handshake re-measures
 *     A-vs-V including the unconverged remainder) is NOT SHRINKING vs the in-flight order,
 *     is the ladder signature: fold the entire backlog, don't stack a bigger order. A
 *     genuinely draining convergence (strictly shrinking between seams) is left alone.
 *   C seam-park      — ≥3 fold-escapes (A or B) on one track within a rolling hour puts the
 *     track in SEAM-PARK for the next hour: every above-cap step folds immediately (the
 *     rc1-like parking posture that survived the same sources, but label-neutral and loud).
 * ESC ring: escape wall-times kept for the rolling recurrence window. */
#define PTV_CONV_ESC          8
/* NBS silence-fill sentinel (§3): a zero-size AVPacket carrying this PRIVATE flag bit on a
 * track's audio_q tells the audio thread to synthesize one quantum of silence at the track's
 * expected next graph-door pts (demux-side corrupt-discard starvation — the thread itself is
 * blocked on recv and cannot self-detect). Bit chosen above libavcodec's AV_PKT_FLAG_* space;
 * never leaves the process. */
#define PTV_PKT_FLAG_NBS_FILL (1 << 16)
#define PTV_PKT_FLAG_HOLD_FILL (1 << 17)  /* 2.0.0-pre6: hold-fill sentinel (master output thread → audio_q) */
#define PTV_PKT_FLAG_RELABEL (1 << 18)    /* 2.0.1 T-087: the first audio packet after an audio-first backward erase (demux) */
#define PTV_PKT_FLAG_SLOT_FILL (1 << 19)  /* 2.0.2 T-386: a deferred mosaic slot's track: encode silence up to g_mv_house_us */
#define PTV_PKT_FLAG_SLOT_BIND (1 << 20)  /* 2.0.2 T-386: a deferred slot bound — pkt->opaque = PtvSlotBind (receiver frees) */
#define PTV_PKT_FLAG_CC_ONLY (1 << 21)    /* 2.1 T-326: the EIA-608 data of a corrupt-discarded video packet (A53 side data);
                                           * dts = its dts step after the previous video packet, pts = its pts - dts */
#define PTV_PKT_FLAG_STEP (1 << 22)       /* 2.4 T-656 (AFS): a step of this audio packet's labels is not answered */
#define PTV_PKT_FLAG_OPEN (1 << 24)       /* 2.4 T-686 (AFS): ... yet, it may still be: these labels are no lateness */
#define PTV_PKT_FLAG_ASK (1 << 23)        /* 2.4 T-663 (AFS): the first packet after a step back that goes out as sent: does the
                                           * sound repeat? pkt->opaque = PTV_ASK(question, the step back in us) */
#define PTV_ASK(id, us) ((void *)(intptr_t)((id) << 24 | (us)))     /* us < 16 s */
#define PTV_CC_PEND       8               /* T-326: such captions waiting for their place in display order */
#define PTV_CC_PEND_BYTES 96              /* ... cc_data of one picture: up to 31 triplets */
typedef struct PtvSlotBind { AVCodecParameters *par; AVRational tb, avg; int layout_n; } PtvSlotBind;   /* layout_n: ptv_layout_bind */

/* A/V PLL redesign Phase A probe (always built; feeds the [PTV-AVSYNC] offset=): per-input ring recording, for each DISTINCT
 * video content the cell displayed, the output time it went out at — (abs source pts → out_v, both
 * us). The audio drain pairs its emitted frame's source content against this ring to read the output
 * time the VIDEO showed that SAME content (§3.2b), giving the real lip-sync offset out_v(C)−out_a(C).
 * Written by the compositor (multiview) and the single-input output thread; read by audio_drain_fg.
 * Single-producer/single-consumer; the small lock keeps a torn read out of the diagnostic. */
#define PTV_VRING 512      /* distinct video contents kept (~10s @50fps; spans the V↔A content offset) */
typedef struct VOutRing {
    int64_t          src[PTV_VRING];   /* absolute source pts of the displayed content (us) */
    int64_t          out[PTV_VRING];   /* output time that content was emitted at (us, output-PTS axis) */
    int64_t          n;                /* total writes (monotonic); newest index = (n-1) % PTV_VRING */
    int64_t          seg_wc;           /* 2.0.0 T-089: wall time the current content segment started (multiview; 0 = never reset) */
    pthread_mutex_t  lock;
} VOutRing;
/* ===================== 1.0.1-pre9 — PASSIVE residual lip-sync SENSOR =====================
 * Component 1 of the residual-sync supervisor (analysis/ptvencoder-residual-sync-supervisor.md).
 * NON-BLIND by construction: each stream's SOURCE→OUTPUT content mapping is measured
 * independently against the post-demux (post-glue) label domain, PLUS a per-stream ledger of
 * every label EDIT the pipeline itself made, so any edit that shifts ONE stream's mapping
 * shows up while shared source discontinuities cancel:
 *   m_v = EMA[out_v − src_v]            (output thread, per emitted frame incl. dups —
 *                                        the dup ratchet and label-followed jumps are REAL
 *                                        presentation shifts and must be measured, not read
 *                                        from house_skew, which is a control variable)
 *   m_a = EMA[out_a − (sink_src − inj) − slip]
 *                                       (audio drain, per emitted frame; inj = the label
 *                                        offsets the audio thread itself injected at the graph
 *                                        door = AGLUE glue_off + corr + the PATH term (AVLOCK
 *                                        house_skew on single/non-follow, af_steer_us on the
 *                                        mv follow path — pre16 mirrors the door bus), so the
 *                                        reference recovers the RAW post-demux label; slip =
 *                                        the resampler's UN-REALIZED correction beyond a 50ms
 *                                        dead band — the parked-slip class [PTV-SWRDELAY]
 *                                        exists for, which label math alone cannot see.
 *                                        1.0.1-pre11: slip is scoped to the async-aresample
 *                                        FILTER boundary (its own in/out link label heads −
 *                                        swr_get_delay), NOT the whole -af graph — a buffering
 *                                        filter's hold (loudnorm ~3s) preserves labels, so it
 *                                        is latency, not slip; the pre9 whole-graph probe read
 *                                        it as a constant false audio-early = the hold)
 *   E_s = per-stream demux label-edit ledger (µs): discontinuity self-rebase (§5.A.2 absorbs),
 *         LAYERA flush applied_offset persists, pre5 retro-corrections. Pure 2^33 wraps are
 *         EXCLUDED (always genuine, always shared; including them would spike R by 26.5h
 *         during every A-before-V wrap straddle).
 *   R = (m_v + E_v) − (m_a + E_a)       (+ = video presented later = audio EARLY, the
 *                                        external oracle's convention; R = −(disc-oracle
 *                                        "ADDED" which prints + = audio made later))
 * Both m terms contain −h0 and both realized house retimings (AVLOCK) — those cancel in R:
 * shared latency is NOT desync (the wedge/AUTO-BANK posture). What does NOT cancel: AGLUE
 * relabel-erases (glue_off), per-stream-unequal demux rebases (E_v−E_a — the wrong-glue /
 * partner-step-bake class), parked resampler slip, and any label-followed single-stream jump.
 * PASSIVE: nothing consumes R — it feeds the stats line (`lipsync=`) and the [PTV-RSYNC]
 * DIAG line only. The corrector consumes R via rsync_track_R() (pre14; armed on mv since
 * pre17). PTV_RSYNC_SENSE=0 disables (sensor + slip probe + the pre15
 * realization tripwire, both modes).
 * 1.0.1-pre16 MV SENSOR PORT (analysis/ptvencoder-mv-sensor-port.md): the video half is
 * PER-SLOT — mv_ema/mv_wall/ev_us are arrays keyed by input slot. Single writer per field,
 * relaxed atomics, no locks: mv_ema/mv_wall[s] — ONE writer thread (the compositor on mv at
 * the sk-measurement/display site, per house tick incl. dup/residence holds; the master
 * output thread = slot 0 on single input); ev_us[s] — slot s's demux thread; ma_ema, ma_wall
 * and ea_us[k] — track k's audio/demux threads (unchanged, GLOBAL track index). A slated slot stops
 * publishing → mv_wall[s] stales past 3s → that slot's tracks read `--` (the single-input
 * stale-anchor rule, per slot). R pairs track k's audio terms with its OWN slot's video
 * terms inside rsync_track_R() — per-(slot,track) residuals, cross-slot independent. */
typedef struct RsyncSense {
    _Atomic int64_t mv_ema[PTV_MAX_INPUT];  /* per-slot video EMA(out−src) µs (compositor / master rung writes) */
    _Atomic int64_t mv_wall[PTV_MAX_INPUT]; /* wall µs of the slot's last video sample (freshness) */
    _Atomic int     mv_wait;                /* single input, T-681: mv_ema is from before a gap, its new seed not taken yet */
    _Atomic int64_t ev_us[PTV_MAX_INPUT];   /* per-slot video label-edit ledger E_v (µs, slot's demux writes) */
    _Atomic int64_t ma_ema[PTV_MAX_AUDIO];  /* per-track audio EMA (audio threads write) */
    _Atomic int64_t ma_wall[PTV_MAX_AUDIO]; /* wall µs of the last audio sample */
    _Atomic int64_t ea_us[PTV_MAX_AUDIO];   /* per-track audio stream ledger E_a (µs) */
    /* 1.0.1-pre24 #63 wall-evidence PROVENANCE ledgers (always measured, even under
     * PTV_NO_WALLEV — they feed the [PTV-WALLEV] conservation diag, never control):
     * cumulative UNEVIDENCED real-content deletions (µs, ≥0) — label erases whose event-time
     * wall evidence said the content was genuinely ABSENT (a real hole erased = a real on-air
     * desync of that amount on that stream). Erases of wall-FLOWING relabels (lies — correct
     * on air) are deliberately NOT counted: aseam-class pinned-R false positives read 0 here.
     * Demux thread posts (fetch_add; single logical writer per slot/track). */
    _Atomic int64_t uev_us[PTV_MAX_INPUT];  /* per-slot VIDEO unevidenced deletions */
    _Atomic int64_t uea_us[PTV_MAX_AUDIO];  /* per-track AUDIO unevidenced deletions (demux side;
                                             * the door adds its own AudioState.u_door_us) */
    /* 2.2.1 T-480 (the sync check, observe only): the part of ea_us that is the offset of an audio on a clock of its
     * own (the timeline's rep_big: placed by design, no desync), and the input's [PTV-TL] event number. The slot's
     * demux thread writes both (ptv_tl_ingest) */
    _Atomic int64_t eo_us[PTV_MAX_AUDIO];
    int             afs_on[PTV_MAX_AUDIO];  /* 2.4 T-656: the track runs the audio frame sync (set before any thread) */
    _Atomic int     chk_air[PTV_MAX_AUDIO]; /* 2.4 T-656 (AFS): a step of the labels of the sound leaving the graph (the
                                             * track's reader) is not answered: no lipsync= */
    _Atomic int64_t tl_ev[PTV_MAX_INPUT];
    /* 2.2.1 T-488: the averaged sensor's calibration — set at every post-event sync check verdict (single input) to the
     * difference between it and the verdict, so the corrector and lipsync= start each event where the verdict left the
     * track and act on drift only (rc6's "the slow corrector keeps drift only"). Before: lipsync= read every step as an
     * error of its own size and the corrector steered it back out at the next dwell (TruBLU: −4 s in 8 h on air) */
    _Atomic int64_t cal_us[PTV_MAX_AUDIO];
    /* 2.4.0-pre3 T-689 (a mosaic slot): the slot's lag in mv_ema / the lag in ma_ema and since
     * when the two differ (the audio thread, every frame; 0 = they agree) — picture and sound take a lag step at the same
     * place of the output, their threads get there at different times */
    _Atomic int64_t mv_lag[PTV_MAX_INPUT], ma_lag[PTV_MAX_AUDIO], lag_diff_wc[PTV_MAX_AUDIO];
    _Atomic int64_t mv_res[PTV_MAX_INPUT], ma_res[PTV_MAX_AUDIO];   /* 2.4.0 T-674: mv_ema / ma_ema without that lag */
    _Atomic int     mv_lag_set[PTV_MAX_INPUT], ma_lag_set[PTV_MAX_AUDIO];
    int             n_a;                    /* transcoded tracks wired (pre16: = n_audio ALWAYS, mv included) */
    int             a_in[PTV_MAX_AUDIO];    /* track → input slot map (stats printers; plain int,
                                             * set in transcode() before threads spawn) */
} RsyncSense;

/* ===================== 1.0.1-pre14 — residual-sync CORRECTOR =====================
 * Component 2 of the residual-sync supervisor (analysis/ptvencoder-corrector-design.md —
 * the normative spec; §ref in comments below are ITS sections). The actuation half of the
 * pre9/pre11 sensor: when input is healthy and the per-track residual R (the stats-line
 * `lipsync=`, + = audio EARLY) dwells outside a dead band, steer it to zero through the
 * resampler — the pre3 graph-door steer-bus actuator (§5), rate-clamped to 2ms/s. A trim
 * loop, NOT a controller: authority is deliberately too small to paper over a structural
 * glue failure (§6 damage bound, owner-approved caps: 5s/engagement, 10s lifetime).
 * MV-NORMATIVE (§8): one CorrState per (input-slot, audio-track), embedded in AudioState;
 * the corrector consumes R only through the rsync_track_R() accessor (pre16: per-slot video
 * ledgers keyed by AudioState.dbg_in — the slot hard-wire died inside the accessor).
 * 1.0.1-pre17: ARMED ON MULTIVIEW (the pre16 sensor-first hold removed): liveness is
 * per-RUNG (g_mux_sent_wc + gate watermarks, §3 — one dead rung holds the whole channel by
 * design) AND per-INPUT (the steered track's own input's arrival watermark,
 * Input.v_arrive_wc); event freeze is per-slot (all pre16 feeds resolve through
 * dbg_in/per-track state) + the sibling-slate condition (g_mv_slate_mask — while ANY slot
 * is black-slated, no track may engage: a sibling outage perturbs the shared compositor
 * pacing, so R is held un-actionable for the whole mosaic until slate + quiet clear).
 * DEFAULT ON single-input (owner-directed 2026-07-17); PTV_NO_RSYNC_CORR=1 kills it
 * outright (§6/§7).
 * All state below is owned by that track's audio thread; cross-thread visibility goes
 * through the g_corr_* published atomics only. */
enum {
    PTV_CORR_OFF = 0,      /* not opted in (or killed): no state machine, corr_us stays 0 */
    PTV_CORR_ARMED,        /* enabled, |R| inside the engage band (or no valid reading yet) */
    PTV_CORR_DWELL,        /* |R| > engage band — accumulating the 5min stable dwell (§4.3) */
    PTV_CORR_ENGAGED,      /* steering: proportional R/30s, slew-clamped 2ms/s (§4) */
    PTV_CORR_PARKED,       /* converged (|R|≤20ms held 60s): corr_us RETAINED, integration off */
    PTV_CORR_DISARMED      /* auto-disarm (§6): re-arm only via a fresh full dwell */
};
typedef struct CorrState {          /* all owned by that track's audio thread (§4) */
    int64_t corr_us;                /* cumulative applied trim (µs) — the steer-bus term */
    int     state;                  /* PTV_CORR_* */
    int64_t dwell_start_wc;         /* wall µs |R| first exceeded the engage band */
    int64_t dwell_r0;               /* R at dwell start (stability reference, §4.3) */
    int64_t ev_snap, ea_snap;       /* ledger snapshots at dwell start (event detect, §4.4) */
    int64_t epoch_snap;             /* input disturb_epoch snapshot */
    int     glue_snap;              /* glue_events snapshot */
    int     afmt_snap, reopen_snap; /* AFMT rebuilds / ADECWD reopens snapshots */
    int64_t bank_snap;              /* g_bank_us snapshot (armed-and-filling detect) */
    int64_t hs_snap;                /* house_skew at dwell start (|Δhs|<50ms freeze) */
    int64_t engage_r0;              /* R at engage (overshoot + convergence logging) */
    int64_t engaged_corr0;          /* corr_us at engage (per-engagement 5s authority) */
    int64_t engage_wc;              /* wall µs of the engage (PARK line duration) */
    int64_t park_wc;                /* wall µs |R| first inside the 20ms target band */
    int64_t implaus_wc;             /* wall µs R first read implausible (>5s) */
    int64_t last_event_wc;          /* wall µs of the last event hit (3min quiet + engaged 60s re-quiet) */
    int64_t slip_bad_wc;            /* wall µs rs_slip_us went nonzero while ENGAGED (60s → disarm) */
    int64_t rst_win_wc;             /* event-storm window start (≥3 counted dwell resets / 10min) */
    int     rst_cnt;                /* counted dwell resets in the window */
    int64_t holdoff_wc;             /* re-arm holdoff after a storm disarm (wall µs) */
    int64_t log_wc;                 /* HOLD-line rate limit (state-change lines are not limited) */
    int64_t diag_wc;                /* PTV_DIAG 30s progress-line rate limit while engaged */
    /* 1.0.1-pre18 #51b anti-starvation ceiling (the legacy-0007 PLL_HARD_CEILING/PLL_STUCK
     * pattern): the starvation SPAN — how long R has stayed large (>engage band) AND flat
     * (the §4.3 criterion vs starve_r0) with the sensor valid and delivery live, while the
     * corrector could not complete a dwell (resets, storm holdoffs included — the span runs
     * through ARMED/DWELL/DISARMED). Span ≥ the ceiling → ENGAGE anyway (rscorr_update). */
    int64_t starve_wc;              /* span start (wall µs); 0 = no open span */
    int64_t starve_r0;              /* ledger part of R (ev − ea) at span start — the whole-span flatness
                                     * reference (whole R with PTV_NO_CEIL_LEDGER) */
    int     perm_disarm;            /* 1.0.1-pre21 #24: lifetime-cap disarm is FINAL for this
                                     * process (10s of trim failed to close R — re-arming would
                                     * walk the same doomed staircase); logged once at the cap */
} CorrState;

/* 2.4 T-643 (PTV_AFS=1): the sync check's inputs when a frame was decoded; they travel with its sound */
typedef struct AfsMon {
    int64_t dmg;                    /* wall time of the last damage on the track */
    int64_t led, own;               /* the demux ledgers: ev - ea + eo, eo */
    int64_t rln;                    /* the erases judged relabels so far (rl_neutral_us) */
    int64_t tlev, epoch;            /* the input's timeline events, windows opened */
    int     nov;                    /* erases without a relabel verdict so far */
    int     rlp;                    /* a relabel verdict is pending */
    int     chk;                    /* T-656: a step of its labels is not answered; 2 = it may still be (T-686) */
} AfsMon;

/* ... and the reader's record of one output frame, silent ones too (the values of the last sound on air then): with a
 * filter that holds sound, the check sees every one of them when the frame leaves the graph, not when it was placed */
typedef struct AfsTag {
    int64_t off;                    /* the writer's label edit (glue_off) */
    int64_t door;                   /* the door it was placed with: D or L */
    int     gen, afmt, reop;        /* the label-edit generation, the format-switch / decoder-reopen counts */
    int     filled;                 /* the track is filled with silence */
    int     vmv;                    /* the sound is following a picture phase move */
    AfsMon  mon;
} AfsTag;

/* 2.2.1 T-480 step 4 — the post-event sync check (B2), OBSERVE ONLY: see synchk_update() in ptvencoder_audio.c.
 * One per transcoded track, owned by its audio thread (2.4 T-643, PTV_AFS=1: by its reader). */
typedef struct SyncChk {
    int         init;               /* the feeds are snapshotted (the first frame = event "start") */
    int         watch;              /* an event is waiting for its decision */
    int         paired;             /* this frame's sound found its picture in the vring (set by the pairing) */
    int64_t     ev_n;               /* this track's events so far (the id on the line) */
    const char *ev_why;             /* ... what the last one was */
    int64_t     ev_wc;              /* ... and its wall time */
    int64_t     epoch_snap, tl_snap, led_snap, rejoin_snap;     /* event feeds, consumed */
    int         glue_snap, afmt_snap, reopen_snap, fill_snap, slate_snap;
    int64_t     hs_last, hs_wc;     /* single input: house_skew at the last frame, wall time of its last step */
    int64_t     dirty_wc;           /* the source is clean since here (the last event, damage, hold, fill ...) */
    int64_t     dmg_snap;           /* 2.4 T-643: the newest damage stamp seen on air (AFS) */
    int         nov_snap;           /* ... the erases without a verdict seen on air */
    int64_t     agree_wc, lo, hi;   /* the readings agree since here, within [lo, hi] */
    int         n;                  /* ... this many of them */
    int64_t     led, own, last;     /* the last reading: its ledger part, the exempt own-clock offset, the sum */
    int64_t     log_wc;             /* PTV_DIAG: the last "undecided" line */
    int         rl_nov;             /* 2.2.1 T-480 step 5: an erase of this watch got NO relabel/repeat verdict */
    int         steps;              /* ... bounded corrections taken (the stats / end tally) */
    int         reads;              /* 2.3.0-pre6 T-593: readings since the watch opened (the give-up line's 'last') */
    int         rearm;              /* ... 0 = no give-up yet, 1 = gave up (re-open on clean pairing), 2 = re-opened */
} SyncChk;

/* 0.9.18 M3 — CushionRt: the runtime COORDINATION home for cushion escalation (map §1.3).
 * Holds the per-run wiring every escalation event needs (the per-rung delivery gates, the
 * master tick, the adaptive tier targets) plus the mutex that makes cushion_escalate() the
 * single serialized writer of every escalation-dependent store. The escalation DATA itself
 * (g_bank_us / g_bank_pkts / g_delivery_cap_us / g_delivery_maxq) stays in the globals
 * above — the hot-path readers (master blocking-push arming, dlv_drain cap loads, the
 * stats lines, the WUCR bank top-up floor) keep reading the same relaxed atomics
 * unchanged; moving the data home is a later step.
 * Registration: gate[]/n_gate/tick_dur_us are set in transcode() setup right after
 * dlv_init(), before any thread starts. base_sp/raised_sp/cur_sp are set by the MASTER
 * output thread at startup (they are per-run locals derived from the resolved preroll +
 * tick there); cur_sp is thereafter mutated ONLY inside cushion_escalate() on the
 * master's own GROW/SHRINK calls, so the master's unlocked trigger/stats reads are
 * same-thread-ordered and race-free (the demux-side BANK events never touch the tier
 * fields). */
typedef enum { CUSHION_GROW, CUSHION_SHRINK, BANK_ESCALATE, BANK_RETIRE,
               BANK_RELEASE,   /* 1.0.1-pre8 (b): starvation-contradiction fast release */
               CUSHION_RELEASE /* 1.0.1-pre10 (e): tier release on the same contradiction —
                                * the 6h zero-starvation SHRINK is unreachable while churning */ } CushionEvent;
typedef struct CushionRt {
    DlvGate        *gate[PTV_MAX_RUNG]; /* per-rung delivery gate (NULL = delivery off) */
    int             n_gate;
    int64_t         tick_dur_us;        /* master video tick (us) */
    int             base_sp;            /* adaptive tier: BASE frame_q target (ticks) */
    int             raised_sp;          /* adaptive tier: RAISED frame_q target (ticks) */
    _Atomic int     cur_sp;             /* adaptive tier: current target (escalate-owned; T-664: read by the demux and audio threads too) */
    int64_t         bank_advise_us;     /* v0.9.14: rate-limit for the at-ceiling advisory */
    pthread_mutex_t lock;               /* cold path: events are seconds-to-hours apart */
} CushionRt;
/* Multiview per-input jitter buffer: decode pushes each frame onto `q`; the
 * compositor pops ONE per house tick (absorbing bursty decode delivery, exactly
 * like the single-input frame_q) and dup-holds its last frame when `q` underruns,
 * so a late/dead slot never stalls the mosaic. A depth-1 "latest only" hold
 * instead would discard intra-burst frames -> massive dup/judder. */
typedef struct VideoHold {
    AVThreadMessageQueue *q;   /* decode -> compositor (AVFrame*) */
    int64_t         framedrop; /* drop-oldest count when q overflows (live) */
    pthread_mutex_t lock;      /* guards wall_us + eof */
    int64_t         wall_us;   /* when a frame was last pushed (staleness -> slate) */
    int             eof;       /* decode terminated for this input (terminal) */
    _Atomic int64_t newest_pts;   /* 2.1 T-414: source pts of the newest picture queued (AV_NOPTS_VALUE: none yet) */
    _Atomic int     depth_cap;    /* 2.1 T-414: pictures kept at most (0: the queue's own capacity) — set by the compositor */
    _Atomic int64_t ovf;          /* 2.1 T-411/T-414: pictures the full queue dropped so far (framedrop, published) */
} VideoHold;

/* ---- EIA-608 closed captions -> DVB-teletext subtitles (opt-in: -cc_extract) ----
 * The video decoder hands us the source's A53 CC bytes as frame side data; cc_dec turns
 * them into ASS dialog lines and the dvb_teletext encoder turns those into teletext PES
 * (page 888) on a synthetic subtitle stream in every rung.
 *
 * WHY THE WORK IS SPLIT ACROSS TWO THREADS:
 *  - cc_dec is STATEFUL and must see every frame's 608 pair exactly once, in order, so
 *    the tap sits in the DECODE thread — upstream of the frame_q drop-oldest, the dup
 *    emission and the QSHED head-sheds, all of which would corrupt the caption stream.
 *  - the PTS must come from the HOUSE clock, not the source, or the captions drift off
 *    the re-stamped video by the accumulated house-vs-content skew. So the decode thread
 *    only ships the caption plus the SOURCE pts of the frame that carried it, and the
 *    emitter stamps it through the very same content_index() the video frame goes
 *    through (ptvencoder_clock.c) — one arithmetic, no second copy to diverge.
 * The queue is bounded and the decode-side push is NONBLOCK (drop-newest): a wedged
 * emitter must never stall video. */
#define PTV_CC_QDEPTH          64        /* decode -> emitter events (~1 min of 1 Hz keepalive) */
#define PTV_CC_KEEPALIVE_US    1000000   /* zero-rect keepalive cadence (source-time domain) */
#define PTV_CC_MAX_DISPLAY_MS  10000     /* end_display_time clamp (cc_dec real_time returns -1) */
#define PTV_CC_ENC_BUF         4096      /* one teletext PES payload is 1 + 46*units bytes */
#define PTV_CC_BACKSTEP_US     500000    /* backward source jump => new timeline (reset baselines) */
/* The EMITTER's baseline is a different question from the tap's. A backward HOUSE stamp of
 * this size or less is not a new timeline at all — it is the multiview compositor moving a
 * slot's h0 (REANCHOR2 shifts 560ms..2.5s), so content_index() legitimately drops. Adopting
 * the lower baseline there is what silently deleted captions: the MUX high-water does not
 * move back with us, so [PTV-MUXGUARD] dropped every teletext packet until content climbed
 * past the old high-water — while caps=/cclate= counted them as delivered (live evidence:
 * "[PTV-MUXGUARD] rung N stream 7" x4 pkts x5 rungs). Below this bound we keep the monotone
 * +1ms bump instead: captions run at most `shift` late and converge on their own. Only a step
 * BEYOND it is treated as a genuine rebase (source pts jumps are absorbed upstream, so those
 * are rare). */
#define PTV_CC_REBASE_US      3000000    /* backward HOUSE step beyond this => real rebase */
/* DEBOUNCE (ported from legacy 0005 — load-bearing, not the CDN's "coalescing").
 * cc_dec real_time=1 emits on EVERY caption-memory change, so a roll-up caption arrives as
 * a stream of partial lines ("IN", "IN MY TIMES OF", "IN MY TIMES OF DISTRESS."). Turning
 * each into its own teletext page produced ~5-7 pages per real caption, which libzvbi
 * (ffplay/VLC) cannot reassemble — measured on air: nothing rendered at all. Two timers:
 *   SILENCE  emit once the text has stopped changing  (pop-on captions)
 *   DEADLINE emit anyway after this long pending      (roll-up never stops changing) */
#define PTV_CC_DEBOUNCE_US     500000    /* text stable this long => emit */
#define PTV_CC_DEADLINE_US     300000    /* pending this long => emit regardless */
/* MINIMUM on-screen time. A POP-ON source erases the screen (EIA-608 EDM) shortly before it
 * flips in the next caption, so cc_dec emits an empty caption (= "erase") within a few hundred
 * ms of almost every caption. Honouring those instantly put text on screen for 0.3-0.6s —
 * measured on air, unreadable. So an early erase is DEFERRED to shown_since_us + this, not
 * dropped, and it is RE-ARMED whenever a newer caption goes up (an erase still pending from the
 * previous page must not clear the new one; unarmed, that put a caption on screen for 1ms).
 * Measured on the wire, trublu_in0: shortest caption life 0.00s -> 0.43s, captions under 1.2s
 * 11 -> 9.
 *
 * Do NOT re-justify this by roll-up. Measured 2026-08-10 on three real roll-up feeds (NTD,
 * Weather_nation, Newsmax2 source multicast): RU2/RU3 + CR with ZERO EDM, i.e. erase=0
 * eheld=0 elate=0 — a roll-up source never asks for a clear, so this path is exercised by
 * pop-on only. An earlier version of this comment claimed the opposite.
 *
 * Also do not re-derive the numbers from `tsp -P teletext` cue times: TSDuck attributes a cue
 * start to a preceding stuffing-only keepalive, which invented a 6.6s "max page life" and a
 * 0.04s blank-gap median that the wire does not show (reader-independent: max 3.24s, unchanged
 * by this rule). Read the page addresses off the wire, or use CCExtractor. */
#define PTV_CC_MIN_DISPLAY_US 1200000
#define PTV_DLV_HOLD_S 60                       /* 2.3 T-583: seconds of audio-ahead the gate FIFO holds (labels as sent) */
#define PTV_CC_QUIET_US        60000000  /* captions absent this long while A53 keeps arriving
                                          * => one [PTV-CC] QUIET line (and one on recovery) */

/* ---- PRESENTATION STYLE (-cc_style, 1.2.0-pre5) ----------------------------------------
 * THE CAPTIONS STAY AMERICAN. Our viewers are the source's viewers: '>>' speaker markers,
 * music-note rows, the source's own roll-up window depth and its line breaks all go on the
 * wire exactly as the channel wrote them. What this style fixes is not the convention, it is
 * an ARTEFACT OF THE TAP.
 *
 * cc_dec hands us a SNAPSHOT of the 608 screen on every caption-memory change. In a roll-up
 * window that means a snapshot of a HALF-TYPED row every DEADLINE (~300ms), so a teletext
 * viewer reads partial words and watches the page churn — nobody chose that presentation, it
 * is just what transmitting every snapshot does. `faithful` (the DEFAULT — owner-directed
 * 2026-08-26: the teletext page should stay the SAME as the CC) is that behaviour: the page
 * mirrors the CC update for update, so words type out and scroll exactly as they do on the
 * source channel, which is what its viewers are used to.
 *
 * `block` (opt-in) transmits only what the source has actually FINISHED: a line goes on
 * the wire when the window scrolls it up (or when it has stalled long enough to be done), and
 * the completed lines the source is still showing are held on screen and scroll upwards
 * together, American roll-up style, at the SOURCE's own window depth — see cc_block_hold().
 * The row currently being typed is never transmitted. Nothing below the tap changes: the same
 * ASS goes to the same encoder, the same rows, the same away-switch page model.
 *
 * A POP-ON source is already whole-line and must not be touched (adding latency to a channel
 * that is already correct is a regression, not a feature), so block assembly only starts once
 * the tap has POSITIVELY IDENTIFIED a roll-up window — see cc_block_feed(). A source that
 * never rolls up therefore never latches and is byte-identical under either style (measured
 * on TruBLU and Daystar_esp). A pop-on caption FLIPPED IN over live roll-up content — an ad
 * break on a US news channel — does reach block assembly, and goes out whole and at once:
 * see the completeness rule in cc_block_feed()'s screen-replacement branch. */
enum {
    PTV_CC_STYLE_BLOCK = 0,   /* opt-in: assemble roll-up into whole-line blocks */
    PTV_CC_STYLE_FAITHFUL     /* default: teletext mirrors the CC, snapshot for snapshot */
};
/* Storage bound for the held lines. The number ACTUALLY held is decided per source from its
 * roll-up window depth (cc_block_hold): RU2 => 1, RU3 => 2, RU4 => 3. EIA-608 has no RU5, so
 * 3 is the real ceiling and not merely a clamp. */
#define PTV_CC_BLOCK_MAX_LINES 3
/* A roll-up line is finished when the window SCROLLS. Speech pauses mid-line, though, and a
 * half-written line must not sit un-emitted through the pause — so a line whose text has not
 * grown for this long is flushed as complete. It stays OPEN: if the speaker resumes and the
 * same row grows again, the block's bottom line is updated in place rather than pushed. */
#define PTV_CC_BLOCK_STALL_US  2500000
/* No new characters anywhere for this long => clear the block. A source EDM (roll-up sources
 * rarely send one) still takes the unchanged pre4 path — which means it is DEFERRED against
 * the block's minimum display, exactly as it is in `faithful`, not applied instantly — and
 * the encoder's 10s stale-content timer remains the backstop underneath both. */
#define PTV_CC_BLOCK_CLEAR_US  5000000

/* ---- the PACING FLOOR (1.2.0-pre7) ----
 *
 * A completed line is not the same thing as a line the viewer can read. Measured on the live
 * pre6 wire (NTD, 3 min): 54% of block advances arrived LESS THAN A SECOND after the previous
 * one, p10 line-visible 1.4 s, minimum 1.0 s — because NTD's captioner flushes whole sentences
 * in bursts (several completed lines inside ~1 s, then 3-6 s of quiet) and pre6 advanced the
 * window the instant a line completed. Owner verdict, watching it on air: "it looks too fast
 * to read for me."
 *
 * So the ADVANCES are paced, not the source: a completed line enters a per-tap FIFO and the
 * displayed block advances ONE step at a time, never sooner than this floor since the last
 * DISPLAYED change. During a burst the queue absorbs the lines and the window trails the
 * source by a bounded amount; the quiet periods drain it. NO LINE IS DROPPED TO PACE IT —
 * latency is bounded by advancing FASTER (see the catch-up thresholds), never by discarding
 * dialogue. The single exception, stated rather than hidden: a TIMELINE REBASE flushes the
 * whole assembly, queue included (cc_block_q_free), because those lines are stamped on a dead
 * timeline; that is a break, not pacing.
 *
 * THE QUEUE ADVANCES ON VIDEO FRAMES, like every other timer in the tap: an input that stops
 * delivering frames freezes the queue AND any source erase waiting behind it, so a page can
 * outlive its erase for as long as the freeze lasts. Accepted — the teletext encoder's 10 s
 * stale-content timer is the backstop underneath it, and a frameless input has larger problems
 * than a caption — but it is a real property, not an oversight.
 *
 * 0 = pacing off = pre6 behaviour, byte for byte (the queue is then a pass-through: every
 * enqueue is applied and emitted at the same point pre6 pushed and emitted). Env override
 * PTV_CC_BLOCK_HOLD_MS. */
#define PTV_CC_BLOCK_HOLD_MS   1500
/* Catch-up: with a backlog the floor drops so the queue drains inside the source's own quiet
 * periods instead of accumulating. Both are CEILINGS applied to the configured hold, never
 * raises — a box configured with a 500 ms hold keeps 500 ms. */
#define PTV_CC_BLOCK_CATCHUP1_N   3        /* queued lines => */
#define PTV_CC_BLOCK_CATCHUP1_US  800000   /*   max(this, HOLD/2) */
#define PTV_CC_BLOCK_CATCHUP2_N   6        /* queued lines => */
#define PTV_CC_BLOCK_CATCHUP2_US  400000   /*   this */
/* FIFO depth. NTD's sustained line rate is one per 1.7-5 s and its measured bursts are ~3
 * lines, so the reachable depth is a handful; this is a storage bound, not a policy. When it
 * is somehow hit the oldest step is forced out immediately rather than dropped. */
#define PTV_CC_BLOCK_QUEUE_MAX 32

/* One completed line waiting for its turn on the display (see PTV_CC_BLOCK_HOLD_MS). */
typedef struct CcBlkLine {
    char *text;      /* owned; EXACTLY as the source wrote it */
    int   x, y;      /* the line's own ASS x; y is the value blk_y takes when it is displayed */
    int   hold;      /* cc_block_push_n bound in force when it was queued */
    int   head;      /* 1 = this entry STARTS a display step; the entries behind it with
                      * head == 0 belong to the SAME step (a pop-on flip goes up whole) */
    int   replace;   /* head only: clear the displayed block before pushing this step */
    int   now;       /* head only: this step ignores the floor once it reaches the front */
} CcBlkLine;

/* What a queued event MEANS. All three reach the encoder — an empty/zero-rect subtitle is
 * how the teletext encoder is told to keep or clear the page, so it must never be filtered
 * out here; the kind exists for the counters and the state log. CAPTION and ERASE differ
 * only in whether the rect's text field is empty (cc_ass_has_text); both carry the rect. */
enum {
    PTV_CC_CAPTION = 0,   /* cc_dec produced displayable text */
    PTV_CC_ERASE,         /* cc_dec produced a rect with EMPTY text = the source cleared its
                           * caption memory (EDM/EOC) => the encoder erases the page now */
    PTV_CC_KEEPALIVE      /* nothing new; the 1 Hz floor (the only zero-rect event) */
};

/* One caption event in flight. `ass` is owned by the queue (freed by the queue's free
 * func or by the emitter after it is consumed); NULL for KEEPALIVE only. */
typedef struct CcEvent {
    char    *ass;        /* ASS dialog line from cc_dec (NULL = zero-rect subtitle) */
    int64_t  src_us;     /* SOURCE pts of the video frame that carried the CC (us) */
    uint32_t end_ms;     /* end_display_time, already clamped */
    int      kind;       /* PTV_CC_* */
    int      deferred;   /* ERASE held by the min-display rule; cclate= counts these in the
                          * EMITTER (after the encode), never here — a queue-full drop or an
                          * already-blank page must not read as a clear that went out */
    int      vmapped;    /* 2.0.0 T-100: vm_out_us holds the output time the video gave src_us */
    int64_t  vm_out_us;
    int64_t  vm_delay_us;  /* 2.0.0 T-318/T-312: src_us = the caption's own frame + this assembly wait; the video
                            * record is asked for that FRAME and the caption takes its output time (0 = src_us is it) */
} CcEvent;

/* Decode-thread side. One per input; wired to every input the extraction runs on
 * (single-input: input 0 by definition — see cc_setup()). */
typedef struct CcTap {
    int              on;               /* 0 = byte-inert (default) */
    int              strip;            /* 1 = strip A53 side data even though this input is
                                        * NOT extracted (-cc_slots excluded it): overlay-type
                                        * filters forward side data, and h264_nvenc's a53cc
                                        * would then re-inject raw 608 onto the composite */
    int              multi;            /* 1 = multiview: tag this tap's log lines with the slot */
    int              slot;             /* input index — the per-slot counter it feeds */
    AVCodecContext  *dec;              /* cc_dec (AV_CODEC_ID_EIA_608, real_time=1) */
    AVThreadMessageQueue *q;           /* -> CcCtx (CcEvent by value) */
    int64_t          last_src_us;      /* previous frame's source pts (backward-jump detector) */
    int64_t          last_evt_us;      /* source pts of the last QUEUED event (keepalive timer) */
    int64_t          err_log_us;       /* cc_dec error log rate limit */
    int              lost_warned;      /* the "emitter gone, captions being lost" line, once */
    /* debounce state (see PTV_CC_DEBOUNCE_US) */
    char            *pend_ass;         /* buffered ASS line awaiting emit (owned) */
    int              pend_end_ms;
    int64_t          pend_changed_us;  /* source pts when the text last CHANGED */
    int64_t          pend_first_us;    /* source pts when this pending cycle began */
    int64_t          shown_since_us;   /* source pts the current page went up (min-display) */
    /* DEFERRED source erase (see PTV_CC_MIN_DISPLAY_US): an erase that arrived before the
     * page had its minimum on-screen time is held here, not thrown away, and emitted once
     * erase_due_us is reached. A real caption arriving first cancels it. */
    char            *erase_ass;        /* the deferred erase rect's ASS line (owned) */
    uint32_t         erase_end_ms;
    int64_t          erase_due_us;     /* source pts the deferred erase may go out at */
    int              mrect_warned;     /* the "this source emits >1 rect per subtitle" line, once */
    /* ---- -cc_style block: roll-up -> whole-line block assembly (all unused in `faithful`,
     * which never enters cc_block_feed() at all) ---- */
    int              style;            /* PTV_CC_STYLE_* (resolved once in cc_setup) */
    int              mode608;          /* 2.0.0 T-023(b): the source's caption mode from its last 608 mode code, as
                                        * cc_dec reads it: 0 unknown, 1 pop-on (RCL), 2 roll-up (RU2-4), 3 paint-on (RDC),
                                        * 4 text (RTD) */
    int              rw_n;             /* pop-on captions re-wrapped (the first few are logged) */
    int              blk_rollup;       /* LATCH: this input has been positively identified as
                                        * a roll-up window. Until it sets, block mode is a
                                        * no-op and events take the pre4 path unchanged. */
    int              blk_grew;         /* pre-latch: the row we are watching has been seen to
                                        * grow character-by-character (half of the latch test) */
    int              blk_latch_logged;
    char            *blk_line[PTV_CC_BLOCK_MAX_LINES]; /* completed lines, [n-1] = newest (owned) */
    int              blk_lx[PTV_CC_BLOCK_MAX_LINES];   /* each line's own ASS x (its indent) */
    int              blk_n;            /* completed lines currently held (0..cc_block_hold()) */
    int              blk_depth;        /* the SOURCE's roll-up window depth, in rows, as counted
                                        * off the snapshot at a carriage return (RU2/RU3/RU4 =>
                                        * 2/3/4). 0 until one has been seen. cc_block_hold()
                                        * turns it into the number of COMPLETED lines held. */
    int              blk_depth_obs;    /* carriage returns measured so far (see cc_block_hold:
                                        * one is not yet evidence of the window's depth) */
    int              blk_y;            /* ASS y of the NEWEST line — the whole block rides it,
                                        * so the encoder sees one contiguous band and stacks it
                                        * upwards from the source's own row (rows 22+23 for a
                                        * two-line bottom-band block, 21+22+23 for three). */
    char            *blk_cur;          /* the growing bottom row, NOT yet complete (owned) */
    int              blk_cur_x, blk_cur_y;
    int64_t          blk_grow_us;      /* source pts blk_cur last GREW (the stall timer) */
    int              blk_cur_open;     /* blk_cur was stall-flushed into the block and may still
                                        * grow: further growth UPDATES the bottom line in place
                                        * instead of pushing a new one */
    int64_t          blk_act_us;       /* source pts of the last caption activity (5s clear) */
    char            *blk_sent;         /* last block ASS actually queued — re-emit suppression */
    char            *blk_pfx;          /* the "<readorder>,<layer>,<style>,...,," dialog prefix
                                        * of the last event, reused when we synthesise ours */
    /* pacing floor (see PTV_CC_BLOCK_HOLD_MS) */
    int64_t          blk_hold_us;      /* the floor, resolved once in cc_setup. 0 = OFF, and
                                        * then every path below is pre6 byte for byte. */
    CcBlkLine        blk_q[PTV_CC_BLOCK_QUEUE_MAX];  /* completed lines awaiting display */
    int              blk_q_n;          /* entries in blk_q (NOT display steps) */
    int64_t          blk_disp_us;      /* source pts of the last displayed ADVANCE. 0 = none.
                                        * An in-place update of the bottom line does NOT move
                                        * it: that text does not move under the viewer's eye. */
    int              blk_erase_pending;/* a source EDM is waiting for the queue to drain */
} CcTap;

/* Shared decode side of the ABR ladder (the ffmpeg model: decode the source
 * ONCE, run it through one filter graph — a -filter_complex `split`, a single
 * -filter:v chain, or none — and hand each rung its own frames via that rung's
 * frame_q). One decoder + one graph feeding N independent outputs.
 *
 * Multiview: `hold` is set and `filtering` is 0 — the decode thread stages each
 * frame into the per-input hold instead of running the graph; the compositor
 * owns the (N-input) graph and the frame_q fan. */
/* 2.0.0-pre9.2 (T-080 B): a single packet with a corrupt PES timestamp (PES headers carry no CRC — one bit error
 * upstream) must not move a stream's timeline. Per stream, the demux remembers enough to tell a one-packet outlier from
 * a real step: the packet before last and the normal step. */
typedef struct PtvTsOutlier {
    int64_t last2;          /* raw ts of the packet before wrap_last (AV_NOPTS_VALUE = none) */
    int64_t nom;            /* EMA of this stream's normal forward step (stream tb; 0 = unknown) */
    int64_t wrap_dw;        /* 2.0.1 T-320: the wrap step the LAST packet took (0 = none) — undone if it was an outlier */
    int64_t dmg_wc;         /* 2.0.2 T-402: wall time (us) a corrupt packet of this stream was last discarded (0 = never) */
} PtvTsOutlier;

struct Input;                                  /* 2.0.2 T-386: back-pointers for the late bind */
typedef struct DecodeCtx {
    AVThreadMessageQueue *video_q;            /* demux -> decode (AVPacket*) */
    AVCodecContext  *vdec;
    AVRational       ist_tb;                  /* decoder pkt time_base */
    int64_t         *h0;                      /* shared A/V input anchor (us) */
    pthread_mutex_t *h0_lock;
    int              live;
    VideoHold       *hold;                    /* multiview: stage frames here (NULL = filter inline) */
    int              bp_off;                  /* 2.2.1 T-482: back-pressure gave up (the master stopped taking pictures) */
    int64_t          hc_hold_id, hc_since, hc_flag_since, hc_last;   /* 2.0.0 T-324: the damaged hold's clean runs: frames
                                              * continuous / no corrupt data (wall us) */
    int              hc_drop, hc_passed;      /* ... frames discarded until it lasted; the run passed */
    int64_t          hc_last_pts, hc_min_dt;  /* ... its last frame (us), the source's own frame spacing (min seen) */
    int64_t          vf_odd_since;            /* 2.0.0 T-373: decoded pictures in another size / format than the graph
                                              * input since (wall us, 0 = none) ... */
    int              vf_odd_n;                /* ... how many were dropped */
    int              vf_new_w, vf_new_h, vf_new_fmt, vf_new_n;   /* T-406: the odd size seen on consecutive pictures, how many */
    int              vf_adopted;              /* T-406: that size is the source's: its pictures are scaled to the graph input */
    int              vf_seen_n, vf_seen[8][2];   /* T-406: sizes already logged (a switching source logs each size once) */
    int              vf_switches;             /* T-406: rendition switches adopted */
    struct SwsContext *vf_sws;                /* T-406: the scaler to the graph input */
    AVFrame         *xo;                      /* 2.0.1 T-383: a decoded picture leaping ahead of the last one, held for one */
    int64_t          xo_prev;                 /* ... the picture before it (ist_tb) */
    int64_t          xo_last;                 /* ... the last picture handed on (ist_tb) */
    int64_t          xo_dur;                  /* ... the source's normal picture step (ist_tb, EMA; 0 = unknown) */
    int              xo_have;                 /* ... xo_last is set */
    int64_t          vg_in_since_out;         /* T-373: frames into the graph since the last one came out, ... */
    int64_t          vg_out_wc;               /* ... and when the last one came out (wall us) */
    /* 2.0.0-pre9 (T-078/T-079): hold pictures rendered through the graph while input 0 holds */
    AVFrame         *hr_last;                 /* ref of the last decoded frame (single input; shape + freeze picture) */
    int64_t          hr_pts, hr_dur;          /* next render pts / one frame, in ist_tb */
    int64_t          hr_real_pts;             /* 2.2.1 T-474: the last REAL picture's pts (ist_tb; hr_pts runs on in a hold) */
    int              hr_real_set;
    int              hr_tail_said;     /* 2.2.1 T-486: the pre-gap tail line said for this hold (once per hold) */
    int64_t          rf_seq;           /* 2.2.2 T-498: serial of the last picture handed to the rungs (ptv_seq) */
    int64_t          hr_next;                 /* wall us of the next render */
    struct HoldPic  *hr_pic;                  /* bars / slate / black picture cache */
    /* filter graph: filtering -> N buffersinks (one per rung); else clone decode */
    int              filtering;
    AVFilterGraph   *fg;
    AVFilterContext *fsrc;
    int              n_rung;
    AVFilterContext *fsink[PTV_MAX_RUNG];
    AVThreadMessageQueue *frame_q[PTV_MAX_RUNG];
    int64_t          framedrop[PTV_MAX_RUNG];
    /* shared counters (the master output thread reports them) */
    int64_t          dec_frames, vcorrupt;
    int64_t          vdecerr;              /* 2.0.2 T-393: decoder errors (send / output / concealed) — the mosaic slot's damage evidence */
    int              deep_prime_packets;   /* §13: if >0, delay decode start until video_q banks this many packets (deep bursty-input cushion; single-input only) */
    /* 1.0.1-pre8 (a) GOP-coherent overflow: the decode side executes the head-GOP shed the
     * demux requests on video_q overflow (only the consumer can pop the queue head). */
    _Atomic int     *vq_shed_req;          /* -> Input.vq_shed_req (demux writes, decode consumes) */
    int64_t          shed_pkts;            /* cumulative head-shed packets */
    int64_t          shed_log_us;          /* [PTV-QSHED] decode-side log rate limit */
    int              heal_dropkf;          /* 1.0.1-pre8 (c): post-re-prime drop-until-IDR */
    int64_t          heal_arm_us;          /* (c): wall time the drop armed — 5s escape, the
                                            * Session-109 kf-gate rule (long-GOP sources must
                                            * not freeze waiting for an IDR that never comes) */
    /* 1.0.1-pre10 review fix (rr10 D1): the catch-up governor's rate currency is THIS
     * INPUT's real rate — each decode thread (mv slot or single) paces by its own input. */
    _Atomic int     *vin_pps;              /* -> DemuxArgs.vin_pps (demux-measured arrival pkts/s) */
    _Atomic int64_t *vin_pps_wall;         /* -> DemuxArgs.vin_pps_wall (wall time of the last publish —
                                            * 1.0.1-pre13: a stale value must never keep governing) */
    int              hb_slot;              /* 1.0.1-pre21: this input's slot — keys the g_hb_vdec_* heartbeats */
    int              in_pps_decl;          /* declared input rate, ceil(avg_frame_rate) — the
                                            * pre13 trust floor: a measured rate BELOW this is broken,
                                            * not a slow source (Newsmax2 live defect); 0 = unknown */
    /* 1.0.1-pre16: per-input published telemetry (→ Input fields). Governor gpps/decl/on
     * were single globals gated !hold, so on mv the governor RAN but said nothing (rr13
     * blindness); the globals remain as the input-0 alias for the single-input DIAG t= line
     * (log-string-identical). Self-shed wall/cnt mirror g_shed_wall/g_shed_cnt per input so
     * slot B's shed neither annotates slot A's AGLUE lines nor freezes slot A's corrector. */
    _Atomic int     *gov_gpps;             /* -> Input.gov_gpps */
    _Atomic int     *gov_decl;             /* -> Input.gov_decl */
    _Atomic int     *gov_on;               /* -> Input.gov_on */
    _Atomic int64_t *shed_wall;            /* -> Input.shed_wall */
    _Atomic int64_t *shed_cnt;             /* -> Input.shed_cnt */
    CcTap            cc;                   /* -cc_extract: EIA-608 tap (off = byte-inert) */
    /* 2.1 T-326: captions of corrupt-discarded video packets, tapped in display order before the next later picture */
    int64_t          cc_last_dts;          /* dts of the last video packet sent to the decoder (stream tb) */
    int              cc_pend_n;
    int64_t          cc_kept;              /* such captions tapped (log) */
    int              cc_off_seen;          /* 2.1 T-400: real 608 pairs seen while this run does not extract them (10 = logged) */
    struct { int64_t pts; int n; uint8_t d[PTV_CC_PEND_BYTES]; } cc_pend[PTV_CC_PEND];
    struct Input    *in;                      /* 2.0.2 T-386: its input (the late bind swaps in the real decoder) */
} DecodeCtx;

/* 2.2.2 T-498: one timing decision for the whole ladder. Each rung used to run the house clock's emit logic on its own
 * frame_q (own tick phase, own non-blocking pop, own monotonic guard): at a delivery starvation every rung decided its
 * own repeats, and a lower rung could show the same picture one or more ticks away from rung 0 until a later
 * starvation moved it again — while house_skew, the sensors and the shared audio all follow rung 0 (lip sync off by a
 * tick on that rung, every sensor reading 0). Now the master rung alone decides: per tick it records which picture it
 * shows (the decode thread's picture serial + the source time), on which output tick, and in which form (the picture,
 * the rendered hold picture, black). The other rungs (followers) emit from that record: the same picture on the same
 * tick, their own scaled copy of it. A follower never shows a picture the master did not show on that tick; a picture
 * it does not have (its queue dropped it) is a repeat of its last one. The master never waits for a follower.
 * PTV_NO_RUNG_FOLLOW=1 reverts (every rung its own clock). Single input, live, 2+ rungs; the mosaic composes once. */
#define PTV_RF_N 1024                /* records kept: a follower this many ticks behind skips forward */
#define PTV_RF_SLACK 32              /* 2.3 T-553: a follower's frame queue holds this many pictures more than rung 0's. At
                                     * the same capacity, rung 0 at its cap (blocking push: bank / deep prime) let the decode
                                     * hand every follower one more picture per tick before it had taken this tick's, and
                                     * drop-oldest dropped exactly the picture rung 0 was showing (cow-1 Western_Bound
                                     * 2026-12-03: rungs 1-5 repeated ~25 % of ticks for 60 s, 892 pictures dropped) */
typedef struct RungRec {
    int64_t vpts;                    /* the output tick */
    int64_t seq;                     /* the picture's serial (frame metadata ptv_seq; -1 = none) */
    int64_t src_us;                  /* its source time, us (AV_NOPTS_VALUE = none) */
    int     fo;                      /* decode fan-outs begun when this was recorded (see g_rf_fo_done) */
    uint8_t kind;                    /* 0 the picture, 1 the rendered hold picture, 2 black */
    uint8_t fresh;                   /* the master took a new picture on this tick */
    uint8_t pd;                      /* a repeat that is cadence residence (pd=), not a dup */
    int64_t park;                    /* 2.3 T-558: the serial of the picture the master holds out of its queue (parked
                                      * behind a content gap / the pulldown lookahead), -1 = none. A follower takes it out
                                      * of its own queue too: a full queue drops its oldest, and that picture was the
                                      * oldest in the follower's queue while safe in the master's hands (measured: 30 ticks
                                      * of rung 1 repeating 391 while rung 0 showed 412, at 3.3x over-delivery) */
} RungRec;
typedef struct RungFollow {
    pthread_mutex_t lock;
    pthread_cond_t  cond;
    RungRec         rec[PTV_RF_N];
    int64_t         head;            /* records written */
    int             eof;             /* the master's loop ended */
} RungFollow;
extern int         g_rung_follow;    /* PTV_NO_RUNG_FOLLOW=1 -> 0 */
extern RungFollow  g_rf;
/* the decode thread hands one decoded picture to every rung's frame_q in one pass (a fan-out). Begun / done counts tell
 * a follower whether a picture the master already shows can still arrive in its own queue */
extern _Atomic int g_rf_fo_begun, g_rf_fo_done;

/* Per-rung output side: pop this rung's frame_q on the house clock, stamp the
 * content-anchored PTS, encode, hand to this rung's mux_q. One per output. */
struct DemuxArgs;
typedef struct VideoCtx {
    AVThreadMessageQueue *frame_q;   /* decode -> output  (AVFrame*)  */
    AVThreadMessageQueue *mux_q;     /* output -> mux     (AVPacket*) */
    DlvGate         *gate;           /* §7.5a delivery-alignment gate for this rung (NULL = disabled) */
    AVRational       out_tb;         /* time_base of frames at this rung's sink (or ist_tb) */
    int64_t         *h0;             /* shared A/V input anchor (us) */
    pthread_mutex_t *h0_lock;
    _Atomic int64_t *house_skew;     /* master publishes house-vs-content skew (us) here */
    AVThreadMessageQueue *hold_aq[PTV_MAX_AUDIO];   /* 2.0.0-pre6: transcoded audio queues the master
                                                     * output thread fills while input 0 holds */
    int              n_hold_aq;
    int64_t          hold_fill_wc;   /* wall us of the last hold-fill sentinel round */
    struct DemuxArgs *hold_da;       /* 2.0.0-pre6: input 0's demux — its copied AC-3/E-AC-3 get silence too */
    _Atomic(AVFrame *) *hold_pic;    /* 2.0.0-pre9: this rung's latest rendered hold picture (single input) */
    RateEstimator   *est;            /* input 0's rate sensor (genlock fallback + cf/diag/stats reads) */
    HouseRateState  *hr;             /* per-house actuation state: master computes+publishes rho, all rungs apply it */
    VOutRing        *vring;          /* A/V probe: single-input video output ring (feeds the [PTV-AVSYNC] offset=) */
    AVCodecContext  *venc;
    AVStream        *ost;
    int64_t          tick_dur_us;
    AVRational       out_fps;        /* exact output rate — EXACTTICK content-index stamping (v0.9.9) */
    int              live;
    int              passthrough;    /* multiview: compositor already paced+stamped; encode 1:1 */
    int              is_master;      /* only the master rung prints stats/diag */
    RungFollow      *rf;             /* 2.2.2 T-498: the ladder's emit record (master writes, the others follow); NULL = off */
    int              rung;           /* this rung's index (log lines) */
    /* shared decode counters + queue, for the master's diag line */
    AVThreadMessageQueue *dbg_video_q;
    int64_t         *dbg_dec_frames, *dbg_vcorrupt;
    int64_t         *dbg_vdrop, *dbg_pcorrupt;       /* single-input stats: demux video_q drops + corrupt-pkt count */
    int64_t         *dbg_disc_resid;                 /* 0.9.18.7: input-0 LAYERA hs-residue ledger (hsres= on the stats line) */
    /* counters */
    int64_t          framedrop, emitted, dup, pd;   /* pd = intentional cadence holds (telecine residence), split from dup (health alarm) */
    const int64_t   *framedrop_src;  /* 2.0.0-pre9.6: single input — the decode thread's drop-oldest count for this rung
                                      * (push_frame_q counts there; VideoCtx->framedrop was never written: drop= read 0) */
    int64_t          decim;          /* v0.9.15.2: surplus frames decimated by content mapping (>house-rate source) */
    int64_t          late_drop;      /* 2.3 v2: pictures dropped because their slot had passed (frame sync) */
    int64_t          src_per_us;     /* 2.1 T-413: the source's picture period (median step of a 2 s content window, every
                                      * picture popped — 2.2.2 T-512, the shortest before; 0 = not learned) —
                                      * content_index()'s decision line for a faster source */
    /* watchdog */
    int64_t          last_emit_us;
    volatile int     output_done;
    int              stalled;
} VideoCtx;

/* CC emitter side (one instance; its own thread — see the CcTap header). It borrows the
 * MASTER rung's VideoCtx purely as the stamping domain: content_index() reads only h0 /
 * out_tb / out_fps / tick_dur_us, all of which every rung shares, so one stamp is
 * rung-coherent by construction. Sparse by design: no DlvGate (the gate exists to hold
 * DENSE audio for the video front), straight into each rung's mux_q. */
typedef struct CcCtx {
    AVThreadMessageQueue *q;                  /* <- CcTap (CcEvent by value) */
    /* Clock DESCRIPTOR, owned here, not a borrowed rung. content_index() reads exactly four
     * fields (h0 / out_tb / out_fps / tick_dur_us) and this carries them, so the single copy
     * of the stamping arithmetic serves both modes: single-input points h0 at input 0 (what
     * the rungs use — identical result), multiview points it at THIS SLOT's own h0, which is
     * the same reference that slot's audio rides. That is what keeps a slot's captions
     * locked to its own dialogue instead of to the mosaic's leader. */
    VideoCtx         clk;
    VideoCtx        *vc;                      /* == &clk; content_index() domain only */
    AVCodecContext  *enc;                     /* dvb_teletext (opened before write_header) */
    AVThreadMessageQueue *mux_q[PTV_MAX_RUNG];
    AVStream        *ost[PTV_MAX_RUNG];
    int              n_out;
    int              slot;                    /* input index this extraction belongs to (0 single) */
    int              multi;                   /* 1 = multiview: log lines carry the slot */
    VOutRing        *vring;                   /* 2.0.2 T-396: multiview = this slot's displayed-content ring (the
                                               * captions' video record, T-342's for copies); NULL single input */
    int64_t          last_dts;                /* house-domain us; strictly-increasing guard */
    int64_t          last_emit_wc;            /* wall clock of the last emitted packet — the
                                               * synthetic-keepalive timer for a frameless input */
    /* 2.0.0 T-098: how far the last REAL event's stamp led the master's output position
     * (g_house_out_us) when it was emitted — the pipeline's buffering. A synthetic keepalive
     * rides the output position plus this lead, so it cannot run ahead of the video. */
    int64_t          ka_lead_us;
    int              ka_lead_ok;
    int64_t          ka_real_us, ka_real_wc;      /* T-338: stamp + wall time of the last real (non-keepalive) event */
    /* 2.0.0 T-100: captions wait here (cc_thread only) until the video has shown their frame, then take its output time */
#define PTV_CC_VQ 256
    CcEvent          vq[PTV_CC_VQ];
    int64_t          vq_wc[PTV_CC_VQ];
    int              nvq;
    int64_t          vq_ok, vq_late, vq_fb, vq_log_wc;
    int64_t          err_log_us;              /* encoder-error log rate limit */
    /* state log (§2 observability): first caption, and the caption-went-quiet transition */
    int              seen_caption;
    int              quiet;                   /* 1 = currently in the QUIET state */
    int64_t          last_caption_us;         /* house us of the last CAPTION emitted */
    /* House stamp of the last CAPTION packet — the floor an ERASE is held to while the
     * monotone bump is active (see cc_emit). NOT last_caption_us: that one baselines on the
     * first event of ANY kind for the QUIET watchdog, so it is not a caption position.
     * AV_NOPTS_VALUE until a caption has gone out, and reset by a baseline rebase. */
    int64_t          last_cap_dts;
    /* ---- REBASE SURVIVAL (1.2.0-pre5) ----
     * A > PTV_CC_REBASE_US backward house step re-baselines our stamps, but the page a
     * viewer is looking at was transmitted on the OLD baseline and the muxer's high-water
     * still sits there. Before pre5 the consequence was measured on air as ccmux= (894/week
     * on Azorse, 72 on NTD, 35 on Daystar_esp): every teletext packet dropped until content
     * climbed back past the old high-water, i.e. the caption vanished for the length of the
     * step.
     *
     * The mux high-water CANNOT be dropped — it is lavf's own sti->cur_dts and clearing our
     * mirror of it only removes [PTV-MUXGUARD]'s protection and EINVALs the muxer (measured;
     * see the note in cc_emit). So the packets inside the window really are lost, and what
     * pre5 does instead is RECONCILE THE WIRE TO THE ENCODER at the far edge of the window:
     * the encoder's display state advanced through every dropped packet, so at the first
     * accepted stamp we re-assert whatever that state says the viewer should be seeing. */
    char            *last_cap_ass;            /* ASS of the page currently on screen (owned);
                                               * NULL when the page is blank */
    int              page_up;                 /* 1 = last thing emitted put text on screen */
    int64_t          rebase_hw;               /* stamp the MUXER still held when our baseline
                                               * rebased (== our last emitted dts). Everything
                                               * at or below it is refused by [PTV-MUXGUARD];
                                               * the wire is reconciled on the first event
                                               * above it. AV_NOPTS_VALUE = not rebasing. */
    int              rebase_dropped;          /* 1 = at least one packet was emitted inside
                                               * that window, so the wire is BEHIND the
                                               * encoder and the crossing must reconcile it */
    int              rebase_erase_pending;    /* 1 = the reconciliation re-asserted the page
                                               * only to get the encoder out of its blank
                                               * state (an erase through a blank encoder
                                               * encodes to nothing), and the erase the
                                               * viewer is owed rides the next keepalive */
    int              rebase_test_fired;       /* TEST ONLY: PTV_CCTEST_REBASE_AT_S, once */
    const char      *lang;                    /* the resolved -cc_lang (the REAL language,
                                               * before any -metadata relabel) — the PID
                                               * plan keys the track on it (1.2.1-pre1) */
    _Atomic int     *g0_join;                 /* 2.2 T-072: a deferred slot's Input.cc_g0_join (NULL = the subset is
                                               * fixed at the start) */
} CcCtx;

/* 2.4 T-643 (PTV_AFS=1, mosaic): a slot's lag as a function of the CONTENT LABEL, for its audio frame sync readers — the
 * only way they learn it. lag0, then one segment per lag step in label order: the content before min(skip, at) keeps the
 * lag before it, [skip, at) is skipped as the picture skips it, from at on it is lag. The compositor is the only writer;
 * a reader copies the map once per tick. A step the pictures have not reached (the last segment) may be rewritten, a new
 * one appended, but never below what a reader may have on air by then (mv_map_step), so every reader cuts the same content
 * without telling anyone what it took. The oldest segment goes when a new one needs its place; the content going back
 * collapses the map to the lag now. A slot has one only when all its tracks run the audio frame sync (on) */
#define PTV_LAG_SEGS 16
typedef struct PtvLagSeg {
    int64_t skip, at, lag;          /* skip from (INT64_MAX = none), boundary (labels, us), the lag from it on (us) */
} PtvLagSeg;
typedef struct PtvLagMap {
    pthread_mutex_t lock;
    int       on;                   /* the slot has a map (set before any thread starts) */
    int64_t   span;                 /* the longest audio frame of its readers (us) */
    struct PtvLagTab {
        int64_t   lag0;
        int64_t   gone;             /* the steps that went from it (a collapse counts one more: every run sees it) ... */
        int64_t   back;             /* ... at the last collapse */
        int       n;
        PtvLagSeg seg[PTV_LAG_SEGS];
    } t;
} PtvLagMap;

typedef struct AudioState {
    AVThreadMessageQueue *audio_q;
    AVThreadMessageQueue *mux_q[PTV_MAX_RUNG];   /* one per output muxer (fan-out) */
    DlvGate              *gate[PTV_MAX_RUNG];    /* §7.5a: per-rung delivery gate (NULL = send direct) */
    AVStream             *ost[PTV_MAX_RUNG];     /* audio out stream in each muxer */
    int              n_out;
    AVCodecContext  *dec;
    AVCodecContext  *enc[PTV_MAX_RUNG];          /* per rung; ALIASED when rungs share settings */
    /* Rungs whose encoder settings are identical share ONE encoder: enc_owner[r] is the rung
     * that owns enc[r], and only that rung's context is fed and freed. Production ladders run
     * 6 rungs over 2 distinct audio bitrates (160k x3, 64k x3), so 4 of 6 encodes were
     * byte-identical duplicates of another rung's. PTV_NO_AENC_SHARE=1 restores one encoder
     * per rung. */
    uint8_t          enc_owner[PTV_MAX_RUNG];
    AVRational       ist_tb;
    SwrContext      *swr;                         /* no -af: plain resample to 48k stereo */
    SwrContext      *fg_swr;                       /* -af path: the (async) aresample filter's internal SwrContext — swr_get_delay() = faithful resampler-slip sensor (PTS metrics are blind to it) */
    AVFilterContext *fg_swr_flt;                   /* 1.0.1-pre11: the aresample AVFilterContext owning fg_swr — its own in/out links scope the slip probe to the RESAMPLER boundary (a buffering -af's hold must not read as slip) */
    int64_t          fg_swr_delay_max_ms;          /* running peak of swr_get_delay for observability */
    AVFilterGraph   *afg;                         /* -af present: abuffer -> chain -> abuffersink */
    AVFilterContext *afsrc, *afsink;
    int64_t          fg_end_us;             /* T-665: where the last sound that went into this graph ends (door label); NOPTS = new graph */
    int              use_fg;
    /* Audio input-format reconfig (ported from legacy 0003 fftools/ffmpeg_filter.c). The -af graph /
     * swr is built once for the source's initial params; if the source then changes channel layout /
     * rate / fmt mid-stream (e.g. stereo→mono at an ad-splice) abuffersrc rejects the frame
     * ("Changing audio frame properties not supported") and the audio path wedges. We track the
     * configured input params and rebuild for the new ones (output stays pinned to out_chl/48k →
     * encoder keeps getting continuous stereo). Hysteresis ignores transient/corrupt single-frame
     * flips at the splice boundary. */
    const char      *fg_af;                /* the -af chain string (program-lifetime) for rebuilds */
    int              fg_in_rate;           /* input params the active path is configured for */
    enum AVSampleFormat fg_in_fmt;
    AVChannelLayout  fg_in_chl;
    int              afmt_pending_rate;    /* hysteresis: candidate new params */
    enum AVSampleFormat afmt_pending_fmt;
    AVChannelLayout  afmt_pending_chl;
    int              afmt_stable;          /* consecutive frames seen at the candidate params */
    /* 2.0.0-pre17 T-347/T-349: the -af graph's input is FIXED (48 kHz fltp, the track's output layout, fg_in_*);
     * the source format is converted in front of it. A source format switch changes only this converter: the
     * graph (loudnorm's 3 s window) was rebuilt at every switch → the audio PID dark ~2 s, the residual stepper
     * fed garbage (-192 ms), 5.1 sources normalized before their downmix (-27.7 instead of -23 LUFS). */
    struct SwrContext *cv_swr;             /* source format -> fg_in_* (NULL: the source IS in the graph's format) */
    int              cv_rate;              /* the source's current format (-1: not known yet) */
    enum AVSampleFormat cv_fmt;
    AVChannelLayout  cv_chl;
    int              cv_feeding;           /* audio_feed re-entered with a converted frame */
    int              cv_switches;          /* source format switches taken by the converter */
    int              cv_trim_left;         /* single input: frames after a converter switch (its replay) trimmed to the */
    int64_t          cv_trim_exp_us;       /* door's expected next label (a splice overlap must not reach the graph) */
    int64_t          cv_trim_us;           /* overlap trimmed at switches (total, us) */
    int64_t          bk_trim_us;           /* 2.0.0 T-356: backward graph-input step being trimmed (us so far) */
    /* 2.0.0-pre18 T-352: the ea ledger sampled every 0.5 s (mosaic slots) — the splice edit a format switch returns */
#define PTV_EA_HIST 16
    int64_t          ea_hist_v[PTV_EA_HIST], ea_hist_p[PTV_EA_HIST], ea_hist_wc[PTV_EA_HIST];   /* (_p: its picture's) */
    int              ea_hist_i;
    /* memcap F1: AFMT rebuild-storm circuit-breaker (flapping origins — CORELINK 44.1<->48kHz —
     * fire rebuilds continuously; each graph free/rebuild cycle churns ~2MB of allocator
     * fragmentation (measured, flat live-heap), unbounded ONLY in rebuild count = the HTTV
     * RSS-runaway class). Escalating minimum interval between rebuilds; see audio_feed. */
    int64_t          afmt_last_rb_us;      /* wall time of the last rebuild (0 = none yet) */
    int64_t          afmt_backoff_us;      /* current escalated min-interval (0 = no backoff) */
    int64_t          afmt_next_ok_us;      /* earliest wall time the next rebuild may run */
    int64_t          afmt_bk_dropped;      /* frames dropped while the breaker held */
    int64_t          afmt_bk_log_us;       /* rate limit for the breaker WARNING line */
    AVAudioFifo     *fifo;
    int              frame_size;
    int              out_rate;
    enum AVSampleFormat out_sfmt;
    AVChannelLayout  out_chl;
    int64_t         *h0;
    pthread_mutex_t *h0_lock;
    _Atomic int64_t *house_skew;    /* video's house-vs-content skew (us); -af audio rides it */
    _Atomic int64_t *house_lag_true;/* PTV_DIAG: uncapped true video lag for the lip-sync err (NULL single-input → use house_skew) */
    int              pts_set;
    int64_t          next_pts;
    int64_t          in_frames, out_frames;
    /* PTV_DIAG audio-side probe (temporary): identify per-track A/V offset on real feeds */
    int              dbg_k, dbg_in;
    int64_t          dbg_first_out, dbg_diag_last;
    int64_t          dbg_first_src, dbg_last_src;   /* source audio content span (us) for async-pad probe */
    AVFrame         *aq_pending[PTV_AQ_PREROLL];     /* pre-h0 audio buffer (preserve head until video anchors) */
    int              aq_npending;
    /* Multiview (n_input > 1): the slot's sound is placed by its frame synchronizer (2.1 T-409), emitted gapless. */
    int              multiview;
    int64_t          af_last_out;                    /* last emitted output pts (samples) */
    int              af_out_set;                      /* af_last_out valid */
    AVAudioFifo     *af_fifo;                         /* 2.1 T-420: the follow path's delay line — a correction shifts the
                                                       * sample stream exactly (silence in / samples out), frames leave it
                                                       * whole; empty in steady state */
    int64_t          af_drop;                         /* ... samples still to discard (the sound was late) */
    int64_t          af_line;                         /* 2.2.3 T-515: ... samples it holds after the last frame left: that
                                                       * frame's content is placed this much after its pts (the sensor) */
    int64_t          af_lag;                          /* 2.2.3 T-515: ... the slot's realized picture lag that frame was
                                                       * placed at (the sensor's video side) */
    int64_t          af_step_at;                      /* ... the lag-step boundary last taken */
    int              af_fade;                         /* ... samples of the fade-in still to apply after a junction */
    int64_t          af_nfix, af_log_wc;              /* ... corrections taken, and when the last was logged */
    int64_t          avsync_stat_last;               /* [PTV-AVSYNC] status: last print time (us) */
    int64_t          async_stat_last, async_prev_bal; /* v0.9.2: aresample-work rate (g_async_ppm) state (primary track) */
    /* A/V PLL redesign Phase A probe (read-only, printed by [PTV-AVSYNC]): real per-track A/V offset. */
    VOutRing        *vring;                           /* video output ring for this track's source input */
    int64_t          av_offset_us, av_vlag_us, av_alag_us;  /* latest MEASURED A/V offset (always computed, for the always-on [PTV-AVSYNC] line) */
    int              av_off_valid;                    /* a measurement has paired (else the status line prints offset=--) */
    int64_t          tick_dur_us;                     /* 1.0.1: house video tick (us) — the vlag measurement quantum; floors the ACQUIRE threshold at 1.5 ticks */
    /* 1.0.1-pre3 [PTV-ACOMP] — app-layer proxy for swr hard-compensation triggers: a graph-
     * input pts step beyond ~min_hard_comp is realized by aresample as an instantaneous
     * sample insert/drop (click risk), invisibly. Track the expected next input pts and log
     * (rate-limited) when the actual deviates. */
    int64_t          acomp_exp_us;                    /* expected next graph-input pts (us); NOPTS until first frame */
    int              cv_hold_end;                     /* T-640: a hold close decided before the converter (fed through it) */
    int64_t          acomp_cnt;                       /* input pts steps >25ms seen (hard-comp proxy count) */
    int64_t          acomp_log_us;                    /* log rate limit: last [PTV-ACOMP] line (wall) */
    /* v0.9.16.x lip-sync instrumentation (PTV_DIAG): where do audio label steps get eaten?
     * [PTV-ASTEP] fires on any in-pts (pre-graph) or sink-pts (post-graph) discontinuity;
     * [PTV-AFLOW] cumulative in/out sample counters — a graph CONTENT drop/pad shows as a
     * step in (in−out), a TIMELINE adoption shows sink-pts absorbing the step with (in−out)
     * unchanged. The pair discriminates what black-box runs could not. */
    int64_t          dbg_in_us, dbg_in_dur_us;        /* last in-pts (us) + expected frame span */
    int64_t          dbg_sink_us, dbg_sink_dur_us;    /* last sink-pts (us) + expected span */
    int64_t          dbg_in_samp, dbg_out_samp;       /* cumulative samples fed / drained */
    int64_t          dbg_flow_last_us;                /* [PTV-AFLOW] cadence */
    /* v0.9.16.3 [PTV-AGLUE] — symmetric audio label-step glue (see audio_feed). State is in the
     * RAW label domain (pre-glue, pre-AVLOCK) so LAYERA/house_skew actuation never looks like a
     * source step. glue_off_us accumulates erased relabels and is added to every graph-input pts. */
    int64_t          glue_off_us;                     /* cumulative relabel offset applied to input labels (us) */
    int64_t          mv_hold_prov_us, mv_hold_prov_wc; /* T-350: the last hold verdict (amount, wall) — undone when the
                                                       * resumed frame was the pre-gap PES tail and the return follows */
    int64_t          mvf_lo_us, mvf_hi_us;            /* T-093: door span of the last multiview fill phase (+ its pad) */
    int              mvf_open;                        /* T-093: a fill phase is feeding the door */
    int64_t          glue_raw_last_us;              /* last RAW in-pts (us); NOPTS until first frame */
    int64_t          glue_raw_dur_us;                 /* its frame span (us) */
    int64_t          glue_wall_last_us;               /* monotonic wall time of the previous fed frame */
    /* 2.2.1 T-478: the arrival bookkeeping before this frame — restored when the door drops the frame whole (it never
     * reaches the output: the silence fill must go on, not stop for a frame that is not played) */
    int64_t          gs_raw, gs_dur, gs_wall;
    int64_t          hfe_wc;                          /* T-478: wall time the last hold fill ended */
    int64_t          alag_us;                         /* 2.3 T-672: how far behind the picture on air its real sound comes (us) */
    int64_t          alag_dur, alag_lo, alag_hi;      /* ... this window: sound in it, its nearest and latest frame */
    int64_t          alag_plo, alag_phi;              /* ... the window before */
    int              alag_n;                          /* ... windows closed */
    int              gs_ok;
    int64_t          hsg_src, hsg_dur, hsg_hs, hsg_wc;  /* T-321: previous door frame's source pts / span / applied
                                                         * house_skew / wall time (2.3 v2, single input: hsg_hs =
                                                         * D of the last frame through the door) */
    int64_t          hsg_val, hsg_t0;                 /* T-321: house_skew kept for a short gap's return, since (wall) */
    int              hsg_seen, hsg_on, hsg_n;         /* T-321: a previous frame / keeping / events (log limit) */
    int              glue_events;                     /* RELABEL verdicts this run */
    int64_t          glue_log_win_us;                 /* 0.9.18: verdict-log rate-limit window start (wall) */
    int              glue_log_win_n;                  /* verdict lines emitted this window */
    int              glue_supp_n;                     /* verdicts suppressed this window (still applied) */
    int64_t          glue_supp_net_us;                /* net label movement of the suppressed verdicts */
    /* v0.9.16.3 [PTV-ANCHOR] — birth-relationship observability (Zimbo-class startup offsets). */
    int              anchor_drop_pre;                 /* frames dropped because content preceded h0 */
    int              anchor_drop_ring;                /* pre-h0 ring overflow drops (oldest evicted) */
    /* 1.0.1 [PTV-ADEC] decode-death tolerance + watchdog: hard decode errors are dropped
     * (rate-limited WARNING) instead of killing the thread; if packets keep arriving but
     * nothing decodes for 45s wall the decoder is reopened from ist->codecpar (anchor/pts
     * state preserved — mid-run recovery, aresample absorbs the gap). PTV_NO_ADECWD gates
     * only the reopen; the error tolerance is unconditional. */
    /* 1.0.1-pre17 fix round (R1): OWNED COPIES of the source stream's decode params — the
     * decode-death watchdog reopen must not dereference an AVStream* into an AVFormatContext
     * the demux reopen-retry may have closed (the old ctx must be CLOSED, not leaked: its udp
     * socket would otherwise keep draining the port the fresh open re-binds). */
    AVCodecParameters *ist_par;                       /* copied codecpar (watchdog reopen source) */
    AVRational       ist_pkt_tb;                      /* copied packet time_base */
    int64_t          dec_errs;                        /* hard decode errors tolerated (dropped) */
    int              dec_reopens;                     /* watchdog decoder reopens this run */
    int64_t          decerr_win_us;                   /* [PTV-ADEC] log rate-limit window start (wall) */
    int              decerr_win_n;                    /* lines emitted this window */
    int              decerr_supp;                     /* errors suppressed this window (still counted) */
    int64_t          wd_frame_us;                     /* wall time of the last decoded frame (seeded at first packet) */
    int64_t          wd_pkts;                         /* packets received since the last decoded frame */
    /* 1.0.1-pre19.1 [PTV-ASTAMP] — un-stamped decoded-frame extrapolation (g_adts_split).
     * When the source is opened DURING a broken-AAC phase (Azorse 7.1: lavf's strict probe
     * decoder rejects every frame → "Could not find codec parameters" → sample_rate 0 → the
     * mpegts AAC parser splits the 6-frames-per-PES payloads but avformat cannot compute
     * per-frame durations, so frames 2..6 of each PES carry NO pts), the NOPTS drop rule in
     * audio_push discarded 5 of 6 frames = 21ms audio + 107ms hole per 128ms "ticking".
     * Fix: stamp a NOPTS decoded frame from the previous frame's ts + nb_samples. The carry
     * is INVALIDATED on any decode error (the garbage-tail class the drop rule was added
     * for) and on a decoder swap, so only contiguous clean decode is ever extrapolated. */
    int64_t          dec_ts_carry;                    /* next expected decoded-frame ts (ist_tb); AV_NOPTS_VALUE = no valid base */
    int              astamp_logged;                   /* one-shot engage log */
    /* 1.0.1-pre19 #46 [PTV-ACHOP] — post-storm stuck-chop escape (g_achop). A track in
     * SUSTAINED chop (decode-error or self-shed rate above the floor for g_achop_sust_min
     * minutes — the Azorse variant where the corruption never ends and the slot warbles
     * until a process restart) escapes via a FULL audio-path rebuild: decoder swap +
     * graph/swr teardown + the 0.9.17.1 AFMT impossible-seed, so the path re-forms from
     * the next confirmed-clean frames. Rate-limited (g_achop_relimit_us per track) so a
     * permanently-broken source cycles quietly instead of chopping. */
    int64_t          achop_win_wc;                    /* 10s sample window start (wall µs) */
    int64_t          achop_win_errs;                  /* dec_errs snapshot at window start */
    int64_t          achop_win_sheds;                 /* shed count snapshot at window start */
    int              achop_sust;                      /* consecutive windows at/above the chop floor */
    int64_t          achop_last_wc;                   /* wall µs of the last escape (rate limit) */
    int              achop_rebuilds;                  /* escapes this run */
    int64_t          shed_mark;                       /* 1.0.1-pre8 (d): g_shed_cnt snapshot while no shed window is
                                                       * open; " [self: N pkts shed]" = cnt_now − mark on AGLUE/ASTEP
                                                       * lines within 5s of a self-inflicted queue drop */
    /* 1.0.1-pre9 residual sensor (PASSIVE — see RsyncSense): audio-side content mapping. */
    int64_t          rs_ma_ema;                       /* EMA of m_a = out − (sink_src − inj) − slip (µs) */
    int              rs_ma_seed;                      /* EMA seeded at first sample */
    int64_t          imposs_n, imposs_log_wc;          /* 2.0.0-pre9.6: decoded frames muted for impossible samples */
#define PTV_AFMT_QMAX 8
    AVFrame         *afmt_q[PTV_AFMT_QMAX];           /* 2.0.0-pre9.6: frames confirming a format change, held for the rebuild */
    int              afmt_qn;
    int64_t          afmt_qd[PTV_AFMT_QMAX];           /* 2.3.0-pre13 T-637: each held frame's ring D (NOPTS: none) */
    int              afmt_draining;                    /* 2.0.0-pre9.6: the old graph is being drained before a rebuild */
    int64_t          afmt_drop_us;                     /* its withheld partial tail (µs) */
    int64_t          afmt_drain_end_us;                /* door-domain content end the drain is cut at (µs) */
    int64_t          rs_ma_res;                       /* 2.0.0-pre9.6: EMA of m_a − (glue_off + house_skew) (µs) */
    int64_t          rs_pend_at, rs_pend_us;          /* 2.2.3 T-515: a mosaic lag step the sound has taken and the picture not
                                                       * yet (its boundary, the step): m_a reads the old lag until then */
    /* 2.0.1 T-087 relabel check: 10 ms RMS envelope of the decoded audio (channel 0) and one pending seam */
#define PTV_RL_ENV 512
#define PTV_RL_WAV 32768                            /* >= 3.7 s (a question's step is at most 2 s) */
    float            rl_env[PTV_RL_ENV];              /* ring of 10 ms RMS bins */
    int64_t          rl_n;                            /* bins written so far */
    float           *rl_wav;                          /* 2.4.0 T-655 (AFS): ring [PTV_RL_WAV] of the sound itself, averaged down to ~8 kHz */
    int64_t          rl_wn, rl_wpos;                  /* ... samples written so far, the seam's */
    double           rl_wacc;
    int              rl_wacc_n, rl_rate, rl_fmt_hit;  /* ... the sound's rate; a format change inside the pending seam's reach */
    int              rl_wdone;                        /* the waveform of the pending question was compared: */
    double           rl_w, rl_w_oth;
    double           rl_acc;                          /* partial bin: sum of squares */
    int              rl_acc_n, rl_bin;                /* samples in it, samples per bin */
    int              afs_step;                        /* 2.4 T-656: PTV_PKT_FLAG_STEP of the packet being decoded; 2 = _OPEN too */
    int              rl_armed;                        /* a flagged packet was sent: the next frame starts the seam */
    int              rl_pend;                         /* 1 = demux erase pending, 2 = graph-door (AGLUE) erase pending */
    int64_t          rl_ask_new, rl_ask;              /* 2.4 T-663: PTV_ASK of a packet sent / of the pending seam; 0 = none */
    int64_t          rl_pos, rl_S_us, rl_wc, rl_seq;  /* seam bin, erased step, wall time, demux sequence */
    int64_t          rl_ev_last, rl_ev_chg_wc;        /* this slot's video edit ledger: last value, wall µs of its last change */
    int              rl_ch;                           /* T-087: channel count of the last decoded frame */
    int              rl_fmt_have;                     /* ... and rl_fmt_n is set: */
    int64_t          rl_fmt_n;                        /* ... the envelope bin where the decoded channel layout last changed */
    int64_t          rl_undo_us, rl_undo_dl;          /* 2.0.2 T-395: a silent no-verdict erase to undo (µs) and its wall deadline */
    int64_t          rl_neutral_us;                   /* erases judged relabels: the sensor follows them (subtracted from m_a) */
    int64_t          rs_slip_us;                      /* latest net (dead-banded) resampler slip (DIAG) */
    int64_t          rs_log_last;                     /* [PTV-RSYNC] DIAG rate limit (wall µs) */
    /* 1.0.1-pre14 residual-sync corrector (see CorrState above; design doc §4/§8). The two
     * pointers wire this track's EVENT feeds (owned by its input slot): the disturbance epoch
     * (demux/compositor bump it) and the LAYERA buffer-active flag (plain int, demux-thread
     * written — read here ADVISORY only: a torn/late read merely delays an engage by one
     * evaluation, never corrupts state). afmt_rebuilds counts [PTV-AFMT] path rebuilds — a
     * rebuild is an event (§4.4). */
    CorrState        corr;
    SyncChk          sc;                              /* 2.2.1 T-480: the post-event sync check (observe only) */
    _Atomic int_least64_t *corr_epoch;                /* -> Input.house_disturb (event feed) */
    int              afmt_rebuilds;                   /* [PTV-AFMT] rebuild count (corrector event feed) */
    /* 1.0.1-pre16: per-input event feeds (this track's OWN input slot; NULL → global
     * fallback). Cross-slot independence: another slot's shed/governor must not annotate
     * this track's AGLUE lines or freeze this track's corrector quiet window. */
    _Atomic int64_t *shed_wall;                       /* -> Input.shed_wall (self-shed window) */
    _Atomic int64_t *shed_cnt;                        /* -> Input.shed_cnt */
    _Atomic int     *gov_on;                          /* -> Input.gov_on (catch-up governor engaged) */
    _Atomic int64_t *v_arrive_wc;                     /* 1.0.1-pre17 (§3 per-input liveness): -> Input.v_arrive_wc —
                                                       * THIS track's input's video-arrival watermark. NULL → the
                                                       * g_v_arrive_wc any-input fallback (identical on single input);
                                                       * on mv a dead sibling input no longer reads as "flowing". */
    /* 1.0.1-pre15 glue classification (#33; g_glueclass) — all owned by this track's audio
     * thread. E5 pad ledger (see the PTV_GLUE_PAD_* block): open GAP-pads awaiting a possible
     * return leg; 0 = consumed/empty slot. */
    int64_t          pad_led_us[PTV_GLUE_PAD_LED];    /* pad size (us, >0) per slot */
    int64_t          pad_led_wc[PTV_GLUE_PAD_LED];    /* wall us the pad was verdicted */
    int              pad_led_n;                       /* ring cursor (monotonic) */
    int64_t          dmg_wc;                          /* 2.0.0-pre9.3 (T-080 A2): wall us of this track's last decode error
                                                       * or silence-fill quantum (damaged audio) */
    int64_t          rl_last_us, rl_last_wc;          /* 2.0.0-pre9.2 (T-080 B2): last backward RELABEL erase (us, >0)
                                                       * and when — a matching forward step is its return leg */
    /* §2.4 realization tripwire: the last GAP/FLUSH-APPLY verdict's step, awaiting the
     * resampler's hard comp (instantaneous by design). Checked against the pre11 slip probe
     * ~2s after arming; a parked slip means the pad/drop was NOT realized — synthesize the
     * remainder at the swr boundary (inject_silence/drop_output) instead of shipping on faith. */
    int64_t          pend_comp_us;                    /* outstanding verdict step (us); 0 = none */
    int64_t          pend_comp_wc;                    /* wall us the verdict armed */
    int64_t          tw_synth_cnt;                    /* tripwire syntheses fired (observability) */
    /* §3 NBS starvation fill: track is living on synthesized silence while the demux discards
     * an undecodable source phase (opt-in PTV_NBS_FILL=1). nbs_feeding marks frames audio_feed
     * receives FROM the fill itself (they must not consume the resume classification). */
    int              nbs_fill_active;                 /* fill phase open */
    int              nbs_rel_pend;                    /* 2.3: single input, a real frame came: the fill is released when one passes the door */
    int              hold_cls_seq0;                   /* 2.3: g_rj_cls_seq when this hold fill began (T-315 burst test) */
    int              hold_drop_n;                     /* 2.3: frames not fed while the hold fill owns the track */
    /* 2.3.0-pre4 T-586: the newest real frames not fed in the hold (<= PTV_HRING_US of sound), fed when the source is
     * back: a source that returns with its sound first keeps the sound of its first pictures (the door trims what the
     * fill already played) */
    AVFrame         *hring[PTV_HRING];
    int              hring_h, hring_n;
    int64_t          hring_us;
    /* 2.3.0-pre13 T-637: each kept frame's D at its read (the map moves in the hold: the video's resync); the flush
     * places a kept frame by it, as an unheld read would have (hring_dset while that frame passes the door) */
    int64_t          hring_d[PTV_HRING];
    int64_t          hring_dcur;
    int              hring_dset;
    int64_t          door_far;                 /* 2.3.0 T-664: the frame at the door lies this far ahead of the house (us) and no D covers it; 0 = no */
    int64_t          door_far_wc;              /* ... last log, wall */
    int              nbs_feeding;                     /* inside nbs_fill_quantum's feed loop */
    int              nbs_fills;                       /* quanta synthesized this run (observability) */
    /* 2.0.0-pre6 (T-056 §5.1/§5.2): silence while input 0 holds, at door positions that follow where the video is
     * on air (raw labels untouched) */
    int              hold_feeding;                    /* inside hold_fill_quantum's feed loop */
    int64_t          hold_fill_us;                    /* door time this hold's fill covered (us) */
    int64_t          hold_fill_wc0;                   /* wall us this fill began */
    int64_t          hold_fresh_wc;                   /* wall us a fresh video frame was first seen after it */
    int64_t          nbs_engage_wc;                   /* 2.0.0-pre8: wall us the NBS fill engaged (afill=) */
    int64_t          sstep_us;               /* 2.2.1 T-488: the post-event sync check's steps, a door actuator beside corr */
    int64_t          vph_us;                 /* 2.2.2 T-499: this track's realised picture-phase term at the door (us) */
    int64_t          vph_wc, vph_mv_wc;      /* T-499: wall time of the last door frame / of the last frame still moving */
    int              vph_afmt, vph_reop;     /* T-499: afmt_rebuilds / dec_reopens at the last door frame */
    int64_t          vo_run_wc0, vo_last_wc;          /* 2.2.4 T-535: start / last arrival of the current run of real frames */
    int64_t          nbs_last_wall_us;                /* rr15 F9: wall of the previous quantum (elapsed base) */
    int64_t          nbs_carry_us;                    /* rr15 F9: sub-frame remainder carried between quanta */
    int64_t          nbs_last_house_us;               /* 2.2.5 T-542: the output clock at the previous quantum */
    /* 2.2.3 T-519: a mosaic slot's returning sound still inside the span its fill has played (a backlog catching up) */
    int64_t          nbs_lo_us;                       /* raw label the fill began at */
    int64_t          nbs_cu_ref, nbs_cu_wc;           /* the smallest distance to the fill's front so far (us), since when */
    int              nbs_cu_n;                        /* real frames dropped behind the front in this return */
    int64_t          nbs_cu_at, nbs_cu_wc0;           /* the last lag step taken (af_step_at) / the wall time at its first one */
    int64_t          glue_cad_us;                     /* rr15 R2: EMA of nonzero fed-frame wall gaps (PES-burst
                                                       * period) — the E3 cadence baseline for the pad-ledger gate */
    /* 1.0.1-pre20 REBUILD RE-ANCHOR (g_rebuild_reanchor; PTV_NO_REBUILD_REANCHOR=1 reverts).
     * An [PTV-AFMT] rebuild used to inherit the track's audio base from carried state
     * (glue_off_us polluted by broken-phase erasures; the swr-fallback next_pts counter
     * frozen across the outage) — the transition duration leaked in as a ~1s residual the
     * corrector then walked for ~10min (Azorse live 2026-07-20 10:54: R +1021ms, 599s walk).
     * The source is A/V-synced at the change, so the residual is OURS: at rebuild completion
     * the base is re-derived BIRTH-EQUIVALENT from the current house mapping (content − h0,
     * glue_off 0 — the [PTV-ANCHOR] birth formula, factored), carried corr is RETIRED, the
     * m_a EMA re-seeds (the pre17 baseline-redefinition rule), and for the first 10s a
     * one-shot bounded base step retires any residual the settled sensor still reads. */
    int64_t          reanch_wc;                       /* rebuild-completion wall µs; 0 = no open window */
    int              reanch_frames;                   /* emitted frames since the rebuild / last step (settle) */
    int64_t          reanch_step_us;                  /* cumulative (c) steps this window (±5s budget —
                                                       * fix round: MULTI-step, a seam's video ledger edit
                                                       * can land after the first fire) */
    /* pre20 fix round (F1, reviewer blocker): the retirement is LABEL-NEUTRAL (corr folds into
     * glue_off — inj sum unchanged, door labels continuous), so no backward step can arise there.
     * A NEGATIVE (c) residual step still moves door labels backward; this guard makes the mux
     * invariant absolute: post-step frames whose output label does not EXCEED the last emitted
     * one are DROPPED (the birth opts<0 rule, mirrored) until labels catch up naturally —
     * bounded by the step size, inside the already-audible rebuild. The mux must NEVER see a
     * backward audio DTS. Non-follow path only (mv audio-follow is clamped by af_last_out);
     * disarms ONLY on catch-up (a wall expiry would re-open the backward window). */
    int              reanch_mono;                     /* guard armed */
    int64_t          reanch_mono_dropped;             /* frames dropped by the guard (logged at release) */
    int64_t          out_last_pts;                    /* last emitted output label (out_rate samples) */
    int              out_pts_set;                     /* out_last_pts valid */
    int64_t          reopen_seen_wc;                  /* 1.0.1-pre20 rider (a): last consumed g_reopen_wc
                                                       * value for this track's input (ASTAMP carry inval) */
    /* 1.0.1-pre23 #60/#61 bounded convergence (g_convcap — see the PTV_CONV_ESC block).
     * All owned by this track's audio thread. */
    int64_t          conv_bl_us;                      /* in-flight accepted-convergence order magnitude (us); 0 = none */
    int64_t          conv_bl_wc;                      /* wall us the order was accepted */
    int64_t          conv_bl_dl;                      /* in-flight deadline (wall us): accept + 2×order + 60s —
                                                       * injected silence plays out ~1× realtime on a live-paced
                                                       * channel; past this the order is considered played out.
                                                       * The TTL can only MISS an escape (a slower drain reads as
                                                       * fresh), never fold a healthy independent step early —
                                                       * a recurring ladder re-trips B on its own re-measurement. */
    int64_t          conv_esc_wc[PTV_CONV_ESC];       /* fold-escape wall times (rolling recurrence window) */
    int              conv_esc_n;                      /* escape ring cursor (monotonic) */
    int64_t          seam_park_until;                 /* wall us; nonzero+future = SEAM-PARK: every above-cap
                                                       * step folds immediately (entry/expiry logged) */
    int64_t          conv_total_us;                   /* rr23: cumulative folded label motion (us) — the net
                                                       * label divergence the folds refused; published to
                                                       * g_conv_pub for the stats conv= token */
    /* 1.0.1-pre24 #63 WALL-EVIDENCE (g_wallev; PTV_NO_WALLEV=1 reverts the ACTION — the
     * measurement below stays on to feed the [PTV-WALLEV] conservation diag). Door side. */
    int64_t          u_door_us;                       /* Σ unevidenced REAL-content deletions this door made
                                                       * (µs, ≥0): folds/erases of steps whose own wall
                                                       * evidence (wall_gap ≥ step/2 + cadence) said the
                                                       * content was genuinely absent — the #63 leak term,
                                                       * measured. Feeds the [PTV-WALLEV] conservation diag. */
    int64_t          wev_out_us;                      /* outstanding wall-evidenced pad backlog (µs) — the
                                                       * conv-fold-exemption OOM backstop ledger; drains at
                                                       * ~1× realtime (decayed by wall elapsed) */
    int64_t          wev_out_wc;                      /* wall µs of the last wev_out update (decay ref) */
    int64_t          wev_fb_log_wc;                   /* rr24 F4: door-side bursty-fallback log rate limit */
    int64_t          md_warn_wc;                      /* pre26 D3: [PTV-MUXDIAG] emission-point rate limit */
    int64_t          wev_cons_last_us;                /* conservation diag: last logged A−V unevidenced
                                                       * deletion imbalance (µs) */
    int64_t          wev_cons_log_wc;                 /* conservation diag log rate limit (10s) */
    int              slot_deferred;               /* 2.0.2 T-386: a mosaic slot not live at the start — the track
                                                  * carries silence on the house axis until the slot binds */
    int64_t          pump_next;                   /* 2.0.2 T-386: next silent sample of a deferred track (output
                                                  * samples, the house axis: 0 = the first tick) */
    char             bind_spec[128];              /* 2.0.2 T-386: a deferred slot's -map specifier (2.3 T-543: was 32 — a longer rule was cut and never re-bound) */
    int64_t          res_step_seen;               /* ... the part already followed (us) */
    int              res_follow_n;                /* 2.0.2 T-343: [PTV-RESFOLLOW] lines logged */
    _Atomic int64_t *tl_lag;                      /* 2.1 T-409: its slot's realized picture lag (mosaic frame sync), */
    _Atomic int64_t *tl_nlag, *tl_at, *tl_ahead;  /* the lag after a boundary, the boundary, the sound's head */
    _Atomic int64_t *tl_alim;                     /* ... the sound's content bound (mosaic): decoded frames past it park */
    _Atomic int64_t *tl_skip;                     /* ... content the picture skipped before the boundary (dropped) */
    PtvLagMap       *tl_map;                      /* 2.4 T-643: its slot's lag map (AFS readers, mosaic) */
    AVFrame         *apark[PTV_APARK];            /* ... the parked frames (FIFO ring), oldest at apark_h */
    int              apark_h, apark_n;
    int64_t          apark_drop_us, apark_log_wc;   /* 2.1 T-411 pre6: sound dropped from the full line; last log */
    /* 2.4 T-643 slice 1 (PTV_AFS=1): audio frame sync. The audio thread decodes into a ring; a reader thread places one
     * frame per house tick and feeds the graph and encoders (ptvencoder_afs.c). 0 = the classic path */
    int              afs;
    struct AfsState *afs_st;
    int64_t          afs_base_samp;               /* the reader's graph stamps = this + the output sample position */
    _Atomic int      afs_gen;                     /* writer: label edits (relabel undo) so far, carried per ring item */
    int              afs_seen_gen;                /* reader: the generation its sensor is seeded on */
    AfsTag           afs_tag;                     /* reader: of the last frame out */
    _Atomic int64_t  afs_rl_pend;                 /* writer -> reader: relabel verdicts the sensor follows (us) */
    int64_t          afs_rln;                     /* writer: the relabel verdicts so far, and the erases without one */
    int              afs_nov;                     /* ... (AfsMon) */
    _Atomic int      afs_failed;                  /* reader -> writer: the reader failed, the track ends */
    int              afs_afmt, afs_reop;          /* reader: the format-switch / decoder-reopen counts of the frame placed */
} AudioState;

/* ---- demux + mux ---- */

#define PTV_MAX_PASS 16
typedef struct PassStream {
    int        input;                 /* source input index (multiview); 0 single-input */
    int        in_index;              /* input stream index being copied 1:1 (within that input) */
    int        is_scte;               /* 2.0.0-pre20: SCTE-35, set at bind — the master thread's vwait_drain must not read
                                       * d->ifmt (NULL while a LOST reopen closes the input: SIGSEGV, fixture 2026-10-14) */
    int        want_type, want_id, want_pid, want_disp;   /* 2.4.1 T-554: a copy planned from the saved layout waits for its */
    char       want_lang[256];        /* ... stream: type (0 = none planned), codec, language(s), role; then PID and channels decide */
    int        want_any;              /* ... mapped by a classic -map: from any programme, a rule's from the picture's; 2 = only its PID, 3 = by its number */
    int        want_sub;              /* ... picked by -map K:s:main: that rule again, in ... */
    char       want_sub_lang[8];      /* ... this language, else the first one after 3 s (since want_sub_wc) */
    int64_t    want_sub_wc;
    int        want_ch, want_idx;     /* ... its channels (audio, 0 = not known); its number in the saved layout (logs) */
    const char *cname;                /* 2.0.0-pre20: codec name for the master thread's fill logs (same reason) */
    int        declared;              /* 2.2 D37: a declared track (-map d:scte35): in_index -1 = waiting for its source */
    AVStream  *ost[PTV_MAX_RUNG];     /* output stream in each muxer (fan-out) */
    AVRational in_tb;                 /* input/output time_base (copy: identical) */
    int64_t    last_dts;              /* last emitted dts (monotonic guard; NOPTS until first) */
    int        gated;                 /* §7.5a: dense copied AUDIO (AC-3/MP2) → route via the delivery
                                       * gate; sparse subs/data/SCTE-35 bypass (their wire-arrival lead
                                       * is a feature) */
    /* 2.0.0-pre6 (T-056 §5.1, D17): silence for a copied AC-3/E-AC-3 track whose PID stops while video
     * repeats — one silent frame of the same codec/layout/bitrate encoded at bind, replayed by the master
     * output thread. All below under DemuxArgs.pass_lock. */
    AVPacket  *sil;                   /* the silent frame (NULL = this stream gets no fill) */
    int64_t    sil_dur;               /* its duration (in_tb) */
    int64_t    arr_wc;                /* wall us of the last real packet */
    int64_t    real_end;              /* last real packet's dts + duration (in_tb, output domain) */
    int64_t    absent_wc;             /* 2.0.0-pre9.6: first video-flowing look at a track with no packet yet (µs) */
    int        start_fill;            /* 2.0.0-pre9.6: filling a track absent since the start (follows the video output) */
    int64_t    hs_real;               /* house_skew (us) that packet was stamped with */
    int64_t    dup_real;              /* 2.0.0-pre9.4 (T-083): g_dup_out_us when that packet was stamped */
    int64_t    fill_end;              /* end of the replayed silence (in_tb); NOPTS = no fill */
    int        fill_n, drop_n;        /* frames replayed / real packets dropped below fill_end (hand-back) */
    /* 2.0.0-pre6: a dense copy resuming after >=300 ms of silence is parked (demux thread only) until the master
     * emits a fresh frame — stamped earlier it met the stale hold-grown house_skew: 18.6 s late after a 20 s
     * outage, held in the gate until its queue overflowed, ~18.6 s of real AC-3 lost (sync_ac3_gap_20) */
#define PTV_PARK_MAX 128
#define PTV_PARK_SB  512     /* T-554: at the join of a start on bars: the probe's whole backlog comes at once (AC-3: 16 s) */
    AVPacket  *park[PTV_PARK_SB];
    int        npark;
    int        fill_cls_seq0;         /* 2.0.0-pre8.5: g_rj_cls_seq when this copy's hold fill began */
    /* 2.0.0-pre9.4 (T-083): damage while video flows — silent frames put into gaps, overlapping frames dropped */
    int        gap_n, ovl_n;          /* since the last [PTV-SRC] copy damage line */
    int64_t    dmg_log_wc;            /* wall us of that line */
    /* 2.0.0 T-100: a SPARSE copy (subs, SCTE-35, data) waits here until the video has shown its content, then is
     * stamped through the video's record (g_vmap; single input; demux thread only) */
#define PTV_VWAIT_MAX 512
    AVPacket  *vwait[PTV_VWAIT_MAX];
    int64_t    vwait_wc[PTV_VWAIT_MAX];
    int64_t    vwait_po[PTV_VWAIT_MAX];   /* DemuxArgs.prog_off when it arrived (the SCTE-35 rebase term) */
    int64_t    vwait_vn[PTV_VWAIT_MAX];   /* 2.0.1 T-332: DemuxArgs.vunwrap_n when it arrived */
    int        nvwait;
    /* 2.2.1 T-493: the output carries what the source's PMT says about this track (language, DVB subtitle page ids and
     * type / teletext pages, hearing impaired) — lang_follow when no -metadata / rule language replaced it at bind.
     * lang_now / lang_xd / lang_hi are written by this input's demux thread under g_lang_lock, read by the mux threads */
    int        lang_follow;
    char       lang_now[64];
    uint8_t    lang_xd[64];
    int        lang_xd_n;
    int        lang_hi;
} PassStream;

#define PTV_DISC_THRESHOLD_US    (1 * AV_TIME_BASE)   /* 1 s: a label step this large is a discontinuity, not jitter */

typedef struct PtvTimeline PtvTimeline;   /* 2.1 T-409: the program timeline, source stage (ptvencoder_timeline.c) */

#define PTV_SRC_PIDS 128  /* T-003: PIDs remembered per program for the PMT diff = the membership test (2.3 T-543 review:
                           * every PID of a program — lavf mpegts reads up to 128; was 32) */
#define PTV_STREAM_SLACK_DECL 8   /* 2.3 T-543: a declared channel (-audio_langs) — its languages may come late */
#define PTV_STREAM_SLACK 4   /* 2.2: spare per-stream slots past the open count — a stream born later can be adopted */

typedef struct DemuxArgs {
    AVFormatContext      *ifmt;
    AVThreadMessageQueue *video_q;
    AVThreadMessageQueue *audio_q[PTV_MAX_AUDIO]; /* one per transcoded audio track */
    AVThreadMessageQueue *mux_q[PTV_MAX_RUNG];   /* one per output muxer (fan-out) */
    DlvGate              *gate[PTV_MAX_RUNG];    /* §7.5a: per-rung delivery gate (NULL = send direct) */
    int                   n_out;
    int                   vstream;
    int                   astream[PTV_MAX_AUDIO]; /* input stream feeding each audio_q */
    int                   n_audio;
    int                   aglobal[PTV_MAX_AUDIO];     /* 1.0.1-pre15: GLOBAL track index (dbg_k) of
                                                       * local track j — keys the per-track published
                                                       * atomics (pad ledger, decode watermark, fill) */
    /* 1.0.1-pre15 §3 (NBS) manifestation (c): the corrupt-discard site counted per TRACK
     * (video already had vcorrupt). Unconditional observability — even under
     * PTV_NO_GLUECLASS. [PTV-ADISC] log window is per track. */
    int64_t               acorrupt[PTV_MAX_AUDIO];    /* corrupt-flagged audio pkts discarded */
    int64_t               adisc_win_us[PTV_MAX_AUDIO];/* [PTV-ADISC] 10s log window start */
    int64_t               adisc_win_n[PTV_MAX_AUDIO]; /* discards in the open window */
    int64_t               nbs_last_fill_us[PTV_MAX_AUDIO]; /* last FILL sentinel sent (quantum pace) */
    int64_t               a_arr_us[PTV_MAX_AUDIO];   /* 2.0.0-pre6: wall us of each transcoded track's last packet */
    int64_t               v_last_arr_us;    /* 2.0.0-pre6: last video packet (wall us) */
    int64_t               v_flow_since_us;  /* 2.0.0-pre6: start of the current gap-free (<1 s) video arrival run */
    int64_t               glue_refuse_cnt;            /* §2.3 F2 refuse ledger (per input) */
    /* 1.0.1-pre16 #47-C: last KNOWN jump per media type (0=video 1=audio): magnitude + wall.
     * Stamped at LAYERA jump detects and audio GAP verdicts; consulted before a PARTIAL flush
     * releases one-sided (the sibling's matching jump = evidence the event is two-legged). */
    int64_t               sib_jump_us[2];
    int64_t               sib_jump_wall[2];
    int                   sib_jump_gap[2];      /* 2.0.0-pre9.6: that jump was a GAP verdict (labels carry it, content pads) */
    /* 2.0.0 T-336: the last wall-evidence split (stream, measured flowing part J−W, erase applied, wall) — a
     * sibling's split of the same source event adopts that erase (ptv_wallev_shared_flow) */
    int                   wev_ev_sidx;
    int64_t               wev_ev_est, wev_ev_flow, wev_ev_wall;
    int                   drop;          /* non-blocking + drop on full (network input) */
    PassStream           *pass;          /* copy-passthrough: extra audio, subs, data */
    int64_t               vm_po;                              /* 2.0.0 T-100: prog_off of the copy being released */
    int64_t               vunwrap_n;                          /* 2.0.1 T-332: video packets unwrapped (demux thread) */
    int64_t               vm_far_wc;                          /* 2.0.0 T-378: last far-future copy drop log */
    int64_t               vread_us;                           /* 2.0.0 T-378: newest video read (us, copies' timeline) */
    int                   vread_set;
    int64_t               vm_ok, vm_late, vm_fb, vm_log_wc;   /* 2.0.0 T-100: copies stamped through the video's record /
                                                               * dropped (content never shown or its moment passed) / old way (queue full) */
    int                   n_pass;
    int64_t              *h0;             /* house origin (us); copy ts rebased onto it */
    pthread_mutex_t      *h0_lock;
    _Atomic int64_t      *house_skew;     /* video's house-vs-content skew (us); copy rides it */
    _Atomic int_least64_t *disturb_epoch; /* B3: bump this input's disturbance epoch when the discont absorber fires */
    RateEstimator        *est;            /* this input's rate sensor (0.9.18 R4; demux thread is the sole feeder) */
    int64_t              *wrap_off;       /* per input stream: cumulative 33-bit wrap offset (stream tb) */
    int64_t              *wrap_last;      /* per input stream: last RAW ts seen (wrap detection) */
    int64_t              *wrap_wall_last; /* per input stream: wall-clock (us) of this stream's last packet — gap-vs-splice discriminator */
    PtvTsOutlier         *ts_outl;        /* 2.0.0-pre9.2: per input stream one-packet timestamp outlier state */
    int64_t               wallev_fb_log_us; /* fallback (bank/bursty) advisory rate limit */
    int64_t              *edit_us;        /* 1.0.1-pre9 sensor: per-stream label-EDIT ledger (µs) — the
                                           * non-wrap share of wrap_off (splice absorbs, LAYERA persists,
                                           * retro-corrections); demux thread only, published via g_rsx */
    int                   rsync_slot;     /* pre16: this input's slot index — keys g_rsx.ev_us[] (video
                                           * ledger publish; audio publishes by aglobal[j]). ALL inputs
                                           * publish now (was rsync_pub, single-input input 0 only) */
    _Atomic int64_t      *shed_wall;      /* pre16: -> Input.shed_wall (per-input self-shed stamp) */
    _Atomic int64_t      *shed_cnt;       /* pre16: -> Input.shed_cnt */
    _Atomic int64_t      *v_arrive_wc;    /* pre17: -> Input.v_arrive_wc (per-input arrival watermark) */
    /* 1.0.1-pre17 fix round (R1): live mv inputs RE-OPEN on any av_read_frame error instead of
     * EOF-latching the slot forever (rw_timeout expiry = the >=30min-outage class; owner
     * mandate: everything auto-resumes after ANY outage). The demux thread owns the swap:
     * close the dead ctx (frees its udp socket so the re-bind actually receives), open url
     * with a COPY of the original format opts, validate the stream layout (same count +
     * consumed-stream codec types), publish the new ctx to *ifmt_home for teardown. Bounded
     * backoff, retries forever; downstream sees the outage exactly like a <rw_timeout gap
     * (slate -> recovery machinery, V10-proven). Single-input keeps EOF = channel end. */
    const char           *url;            /* input url (reopen target) */
    AVDictionary         *reopen_opts;    /* copy of the ORIGINAL open format_opts */
    int                   reopen;         /* live && multiview && net input */
    AVFormatContext     **ifmt_home;      /* -> Input.ifmt (teardown's close target follows the swap) */
    int64_t               reopen_cnt;     /* successful reopens (log) */
    int                   nb_streams_cap;  /* 2.2: the per-stream arrays' room (open count + PTV_STREAM_SLACK) */
    int                   nb_streams_open; /* 1.2.2 T-064: stream count the per-stream arrays
                                            * (wrap_*, edit_us, ts_outl) were sized for at open */
    int                   late_stream_max; /* 1.2.2 T-064: highest late-born stream index logged */
    int64_t               short_wc;        /* 2.1 T-424: a reopen first came back with fewer streams (wall), 0 = no */
    uint64_t              short_sig;       /* 2.4.3 T-710: ... a slot: with these streams */
    enum AVCodecID        vcodec;          /* 2.2 T-428: the codec the video decoder runs (a PMT change swaps it) */
    enum AVCodecID        acodec[PTV_MAX_AUDIO];   /* ... and each audio track's decoder */
    enum AVCodecID        a_dec_id[PTV_MAX_AUDIO];   /* T-506: the codec a_dec_none was asked for */
    int                   a_dec_none[PTV_MAX_AUDIO]; /* ... it has no decoder here */
    int64_t               v_last_wc;      /* 2.0.2 T-387: wall time of the last packet of the bound video stream */
    int64_t               v_wait_wc;      /* 2.4.3 T-710: a slot's last reopen, until the first one */
    int                   vmove_n;        /* ... video packets of a late-born video stream while the bound one is silent */
    int                   vmove_force;    /* ... the video moved to a new PID: reopen now (single input: -> exit 4) */
    /* 2.2.1 T-484: an AUDIO stream that moved to a new PID (renumbered source) is taken over in-process: the new stream's
     * packets are routed to the bound stream's index (amove_to[new] = bound + 1; amove_from[bound] = new + 1) */
#define PTV_AMOVE_MAX 64
#define PTV_AMOVE_LAP_US 500000   /* 2.4.2 T-725: a clip's sound may start this long before the programme's stops */
    int8_t                amove_to[PTV_AMOVE_MAX], amove_from[PTV_AMOVE_MAX];
    int8_t                amove_alt[PTV_AMOVE_MAX];    /* 2.4 T-691: bound + 1: a PID that fed that stream before the one that feeds it now
                                                        * (an ad clip's, the programme's); it is back on it when it flows again */
    uint64_t              amove_ended;    /* 2.4.2 T-725: PIDs whose take-over ended, until their first pause; amove_run counts from that end */
    uint64_t              amove_clip;     /* 2.4 T-691: PIDs whose take-over only the video's move allowed, not the T-484 rule */
    struct { int id; char lang[8]; } amove_pid[PTV_AMOVE_MAX];   /* ... every stream's PID and language, for a reopen */
    int64_t               amove_seen[PTV_AMOVE_MAX];   /* wall time the late-born audio stream's first packet came */
    int64_t               sb_first[64], sb_last[64];   /* T-506 standby_adopt: a waiting sound's first / last packet (wall) */
    int64_t               amove_last[PTV_AMOVE_MAX], amove_run[PTV_AMOVE_MAX];   /* 2.4 T-691: each PID's own latest packet
                                                        * (taken over or not), the first since it was last away for 10 s */
    int64_t               vmove_wc;       /* 2.4 T-691: wall time the video was last taken over on another PID */
    /* 2.1 T-003 step 1: the source's program and mapped audio, checked once a second from the video path (ptv_src_check) */
    int64_t               src_chk_wc;     /* last check (wall) */
    int64_t               v_flow_wc;      /* the video flowing since (wall; a 1 s pause restarts it) */
    int                   pmt_seen;       /* the PMT below was recorded (0 after an open / reopen: record silently) */
    int64_t               pmt_reacq_wc;   /* T-621 (2): the followed program went away at this wall time; until the
                                           * next PMT is recorded no new declared binding is made (2 s, at most 4 s
                                           * while a program listing the video waits for its check) */
    int                   pmt_prog;       /* the program carrying our video at open (its id) */
    int                   pmt_ver;        /* the program's PMT version last seen */
    int                   pmt_n;          /* ... its streams: count and PIDs */
    int                   pmt_pid[PTV_SRC_PIDS];
    unsigned              a_silent;       /* mapped audio track j (bit j) logged silent while the video flows */
    int64_t               a_silent_wc[32];   /* ... when (wall) */
    int                   a_silent_pid[32];  /* ... and on which PID */
    int64_t               decl_warn_wc;   /* 2.3 T-543: last [PTV-DECL] DEGRADED/MISMATCH line (once a minute; 0 = ok) */
    int                   decl_pending;   /* 2.3 T-543: declared tracks waiting for their language (silent / filled) */
    int64_t               decl_cc_n, decl_cc_wc, decl_cc_us;   /* 2.4.1 T-559: pictures with captions, the last look, the video
                                                                * time without them since */
    char                  decl_unused[260];         /* 2.4.1 T-559: the undeclared languages last named in the log */
    uint64_t              a_seeded;       /* 2.3 T-543: audio streams given the video's clock state, no packet of their own
                                           * yet (their wrap_wall_last is the video's: not evidence of arrival) */
    uint64_t              reopen_new;     /* 2.3 T-620: audio streams NEW inside the open range, found by a reopen (T-484 candidates) */
    uint64_t              grow_new;       /* 2.4 T-691: audio streams born late behind a higher index that was adopted first: candidates
                                           * only for a track that stopped with the video's move to another PID */
    uint32_t              decl_lost;      /* 2.3 T-620 (Codex candidate review M2): declared tracks a reordered reopen unbound —
                                           * decl_reconcile reports what became of them */
    int64_t               late_wc[64];    /* 2.3 T-543: last packet of a stream past the open count (ignored) */
    int64_t               a_gone_wc[32];   /* 2.4.2 T-725: when a rule's bound stream was first seen gone (wall; 0 = there) */
    int64_t               a_bind_wc[64];   /* 2.3 T-543 review: when track j was bound to its stream at run time (wall) */
    int64_t               cc_raw_dts;     /* 2.1 T-326: raw dts of the last video packet (corrupt or not) */
    /* 2.0.0-pre17 T-348: AAC labels inside a PES. lavf labels the 2nd.. frames of a PES as the previous label
     * + 1024 / codecpar->sample_rate, the rate probed at open: after a 96 -> 48 kHz switch every frame read
     * 10.7 ms long and every PES label jumped +140 ms (aresample: drop, then pad — 4.8 s of silence in 26 s).
     * The demux re-derives them from the ADTS header's rate (true for HE-AAC too: 1024 core samples). */
#define PTV_AAC_LBL 64
    int64_t               aac_next[PTV_AAC_LBL]; /* per stream: last label + its true duration (stream tb) */
    uint8_t               aac_ok[PTV_AAC_LBL];
    int                   aac_rate[PTV_AAC_LBL]; /* the ADTS rate last logged */
    int                   aac_rate_cand[PTV_AAC_LBL], aac_rate_n[PTV_AAC_LBL], aac_rate_stable[PTV_AAC_LBL]; /* header rate, 3 in a row */
    int64_t               aac_fixed;             /* labels re-derived (differed from lavf's) */
    /* 2.3 T-608: a taken-over audio PID (T-484) is a late-born stream lavf never probed: no rate in its own context, so
     * lavf gives its frames duration 0 and labels only the first ADTS frame of each PES (cap-wbint: 3 of 4 frames
     * unlabelled after the move). The demux labels them as lavf does for a probed stream: the previous label + the
     * frame's duration, in the raw source domain, chained per bound stream from the physical stream it rides on */
    int64_t               tko_next[PTV_AAC_LBL]; /* last label + its duration (stream tb, raw) */
    int                   tko_phys[PTV_AAC_LBL]; /* the physical stream the chain follows */
    uint8_t               tko_ok[PTV_AAC_LBL], tko_n[PTV_AAC_LBL];   /* chain set / labels filled since its last label */
    int64_t               tko_fill;              /* labels filled */
    int                   tko_syn, tko_syn_si;   /* the packet in hand got its label here: demux_unwrap offsets it but
                                                  * learns nothing from it (wrap evidence, normal step, T-320 undo);
                                                  * cleared for every packet at the remap, demux_unwrap's one call
                                                  * site sees the same packet */
    int                   single;           /* 2.0.0-pre5: single-input run (strict reshape check, exit 4) */
    int                   tail_flushed;     /* 2.0.0-pre5: PES tails mpegts flushed at a read error, dropped */
    int64_t               tail_br;          /* 2.4.1 T-708: ... what had been read then; more = the source delivers again */
    int64_t               src_last_vdts_raw; /* 2.0.0-pre3: last video DTS, raw 33-bit (stream tb) */
    int64_t               src_last_vwall;   /* 2.0.0-pre3: wall us of that packet */
    int                   src_classified;   /* 2.0.0-pre3: rejoin of the current hold already classified */
    int64_t               src_cls_hold;     /* 2.2.2 T-502: the hold (g_src_hold_start) the classifier was armed for */
    int                   src_pend;         /* 2.0.0-pre3: first post-gap packet (the PES tail) seen */
    int64_t               src_pend_w, src_pend_raw; /* 2.0.0-pre3: its wall gap; the last pre-gap DTS */
    /* 2.0.0 T-103 (owner 2026-10-10: the output delay is pinned): a pause the burst bank cannot absorb is not kept as
     * delay — the returning catch-up is skipped up to the live content, all streams to one video keyframe */
    int64_t               pts_outlier_n;    /* 2.0.0 T-320: video packets whose corrupt PTS was dropped (PTS far from DTS) */
    int                   rj_skip;          /* 1 = dropping until a keyframe at the live point, 2 = cut found: other streams
                                             * drop what lies before it */
    int64_t               rj_skip_target, rj_skip_cut, rj_skip_wc, rj_skip_n;
    int64_t               rj_hs_base;       /* house_skew at the last skip's cut: the delay kept since is house_skew minus it
                                             * (a skip glues the skipped stretch over, house_skew keeps its repeats) */
    /* 2.0.0 T-316: the depth door — a live burst that would hold more than the max delay is cut at arrival, the same
     * content on every stream (the queues' own overflow sheds took different content per stream) */
    int                   door;             /* 1 = dropping arriving content, 2 = resumed at a keyframe: the other streams
                                             * drop what lies before it */
    int                   door_hold;        /* the output is held: depth is measured from the content it resumes at */
    int                   door_v0_arm;      /* a cut (or the start) was made: the next video let in is that content */
    int                   door_startup;     /* 2.0.0-pre20 T-364: the source has stayed LIVE since this cut began (pre21:
                                             * at any time; pre20 required it before the first picture) */
    int64_t               door_raw0, door_us0, door_cut, door_wc, door_n, door_v0, door_vo, door_vo_wc, door_vs_hold;
    /* 2.0.2 T-398: the door erases its own cut on the pictures' boundaries (see the door block) */
    int64_t               door_vhi;         /* PTS (video tb) of the newest picture let through */
    int                   door_vhi_ok;
    int                   door_erased;      /* this cut was erased at the door: drop what lies before door_vb */
    int64_t               door_vb;          /* PTS (video tb) of the keyframe the door resumed at */
    int64_t               dbg_door_wc;      /* T-316 diag: [PTV-DOORDBG] rate limit */
    int                   dbg_door_st;      /* 2.0.0: [PTV-DOORDBG] last printed state (door/active/hold/fresh) */
    int64_t               src_gap_pending;  /* 2.0.0-pre4: a hold's arrival gap awaiting its rejoin class */
    int                   src_gap_class;    /* 2.0.0-pre4: class known before the gap was counted: 1 BURST, 2 other */
    PtvTimeline          *tl;             /* 2.1 T-409: the program timeline */
    int64_t               video_fwd_us;   /* wall-clock (us) of the last VIDEO forward-discontinuity crossing (whole-program-splice indicator) */
    int64_t               prog_off;       /* P2 (§7.1): program-level discontinuity offset (90kHz, detected on the
                                           * DENSE video reference) applied to SPARSE copied streams (sub/data/SCTE)
                                           * which don't self-rebase — keeps them aligned to video across an ad-break
                                           * PTS jump instead of orphaned/vanishing. V/A keep per-stream self-rebase.
                                           * §5.A.2 (g_progoff_av): dense V/A self-rebase by the SHARED first-crosser amount. */
    int                   drop_until_kf;  /* P2 2b: armed on a video discontinuity → drop video until the next IDR */
    int64_t               kf_arm_us;      /* P2 2b: wall time the drop was armed (first-arm-only escape deadline) */
    int64_t               kf_arm_vdrop;   /* DIAG: vdrop count when DUKF armed (→ per-event drop count at resume) */
    /* 1.0.1-pre8 (a) GOP-coherent video overflow (QSHED): on a full video_q the demux
     * requests a head-GOP flush from the decoder and TAIL-drops the arriving stream to the
     * next IDR, so the queue never carries a headless GOP (the #32 wedge fragmenter). */
    _Atomic int          *vq_shed_req;    /* -> Input.vq_shed_req (decode consumes) */
    int                   vq_tail_drop;   /* in tail drop-until-IDR mode */
    int64_t               qshed_tail_arm_us; /* wall time the tail-drop armed — Session-109 time
                                            * escape (g_dukf_escape_us): never wait forever for
                                            * an IDR that never comes (intra-refresh sources) */
    int64_t               qshed_tail_n;   /* pkts dropped in the current tail episode */
    int64_t               qshed_tail_tot; /* cumulative tail-dropped pkts (log accounting) */
    int64_t               qshed_log_us;   /* [PTV-QSHED] demux-side log rate limit */
    /* 1.0.1-pre10 (h) DEGRADED MODE (opt-in PTV_DEGRADED=1): >=3min of persistent QSHED
     * full-cycles -> DEMAND-DRIVEN GOP admission at the live edge (admit an arriving GOP
     * only when video_q <= ~1s — the queue depth IS the throughput measurement; retained
     * latency self-scales with the deficit instead of accumulating, which is what kept
     * audio alive: A/V ride the same delay and the door buffers hold ~15s, not 60s);
     * entry flushes the stale backlog (selfheal re-prime); release after 60s of continuous
     * decode headroom (frame_q un-starved with vq shallow). */
    int                   deg_active;       /* currently degrading admission */
    int                   deg_admit;        /* current GOP is admitted (decided at its IDR) */
    int64_t               deg_train_us;     /* start of the current full-cycle train (0 = none) */
    int64_t               deg_last_full_us; /* last full-cycle arm (train continuity, 30s gap) */
    int64_t               deg_head_ok_us;   /* headroom continuously since (0 = not in headroom) */
    int64_t               deg_dropped;      /* total video pkts dropped by degraded admission */
    int64_t               deg_log_us;       /* [PTV-DEGRADED] status rate limit */
    /* 1.0.1-pre10 review fix (rr10 D1): per-input MEASURED video arrival rate — the catch-up
     * governor's rate currency. A 4s window over demux_dispatch video-packet arrivals; any
     * >1s arrival gap restarts the window (an outage boundary must never dilute the rate and
     * under-cap the governed drain). Published as pkts/s (0 until the first clean window
     * completes). 1.0.1-pre13: the governor now TRUSTS a publish only when it is ≥ the
     * declared rate AND fresh (<30s old, vin_pps_wall) — otherwise it fails OPEN. */
    int64_t               vin_win_us;       /* measurement window start (0 = unstarted) */
    int64_t               vin_last_us;      /* previous video-pkt arrival (gap guard) */
    int                   vin_win_cnt;      /* video pkts since the window-start packet */
    _Atomic int           vin_pps;          /* published measured arrival rate (pkts/s) */
    _Atomic int64_t       vin_pps_wall;     /* wall time of that publish (0 = never) — staleness gate */
    int64_t               vpkt, apkt, ppkt, vdrop, adrop, pdrop;
    int64_t               disc_resid_us;   /* 0.9.18.7 hs-residue ledger (REPORTING ONLY, never read by control):
                                            * Σ(−applied_offset) over LAYERA glue erases that shifted the VIDEO
                                            * label stream. Every erase shifts all subsequent content labels by
                                            * applied_offset, i.e. shifts the hs/sk reading by −applied_offset vs
                                            * the raw source labels — a jump-to-live erase (applied_offset<0)
                                            * parks the stall's dup-ratcheted skew in hs permanently. hs growing
                                            * IN STEP with this ledger = erased-discontinuity bookkeeping, not
                                            * retained buffer latency; hs growing with this flat = real hold. */
    /* v0.9.12 [PTV-BURSTY] advisor: detect HLS-burst-over-SRT delivery (video arrives in clumps
     * separated by multi-second stalls) and log a once-per-minute WARNING with the SIZED env
     * recipe (deep §13 packet prime). Detection = >=3 completed arrival gaps >=1.5s within 60s
     * (a periodic burst pattern — a single outage is 1 gap and never trips it). Silent when
     * PTV_PREROLL_MS already covers the observed gap (correctly configured channel). */
    int64_t               by_last_v_wall;   /* wall time of the previous video packet */
    int64_t               by_win_start;     /* rolling 60s window start */
    int64_t               by_max_gap;       /* max arrival gap in the window (us) */
    int                   by_gap_cnt;       /* completed gaps >=1.5s in the window */
    int                   autobank;         /* v0.9.14: runtime bank escalation armed for this input (single-input live) */
    int64_t               by_bank_last_q;   /* v0.9.14: wall time of the last QUALIFYING stall (decay reference) */
    int64_t               by_big_wc;        /* 2.0.0-pre20: wall time of the last >=3 s stall (a lone one does not arm) */
    int64_t               by_big_gap;       /* its length (us) */
    int64_t               by_pat_until;     /* 2.3.0-pre7 T-598: bank off — a PATTERN classification lives until (wall us) */
                                            /* (by_bank_advise_us moved to CushionRt.bank_advise_us — 0.9.18 M3) */
    int64_t               vcorrupt;       /* video packets flagged AV_PKT_FLAG_CORRUPT (discarded if g_discardcorrupt) */
    pthread_mutex_t       pass_lock;        /* 2.0.0-pre6: copy state shared with the master's AC-3 fill */
    VOutRing             *mv_vring;         /* 2.0.0 T-342: multiview — this slot's displayed content ring (sparse copies) */
    struct Input    *in;                      /* 2.0.2 T-386: its input (a deferred slot acquires + binds here) */
    char             abind[PTV_MAX_AUDIO][128];  /* ... each track's -map specifier, resolved at the bind */
    char             aplan_lang[PTV_MAX_AUDIO][8];   /* 2.4.1 T-554: planned from the saved layout: the language and role ... */
    int              aplan_role[PTV_MAX_AUDIO];      /* ... the rule picked there (aplan bit j) — it waits for these */
    int              aplan_pid[PTV_MAX_AUDIO], aplan_map[PTV_MAX_AUDIO];   /* ... its PID; which -map made the track */
    unsigned         aplan, aplan_fb;             /* fb bit j: another sound plays there until the planned one comes */
    unsigned         a_stood;                     /* 2.4.3 T-710: bit j: a slot's track may have a stand-in: had one, or its source came back changed */
    unsigned         a_sent;                      /* ... its stream sent something playable since the reopen */
    int64_t          a_miss_us[PTV_MAX_AUDIO], a_any_wc;   /* ... how long it has sent nothing while others did; the last sound of the slot */
    char             aid_lang[PTV_MAX_AUDIO][8];  /* 2.2 T-427: a rule track's identity (relabelled language + role), from */
    int              aid_role[PTV_MAX_AUDIO];     /* ... its first bind: a re-bind stays inside it (spec D36) */
    unsigned         aid_set, a_orphan;           /* ... identity taken (bit j); nothing in its group logged (bit j) */
    int64_t               dmg_keep_n;     /* 2.0.2 T-402: video backward steps after corrupt discards left unabsorbed */
    int64_t               dmg_keep_log_us; /* ... its log rate limit (10 s) */
} DemuxArgs;

/* One source input. Single-input uses inputs[0]; multiview uses 1/2/4. Each has
 * its own demuxer + video decoder + clock anchor (h0) + wrap state; multiview
 * decode stages into `hold` for the compositor instead of filtering inline. */
typedef struct Input {
    const char           *url;
    AVFormatContext      *ifmt;
    int                   vstream;
    const AVCodec        *vdecoder;
    AVCodecContext       *vdec;
    AVStream             *vist;
    AVRational            ist_tb;
    AVThreadMessageQueue *video_q;           /* demux -> decode */
    int64_t               h0;                /* this input's A/V anchor (us); decode sets it */
    pthread_mutex_t       h0_lock;
    _Atomic int64_t        house_skew;        /* compositor publishes; this input's audio/copy ride it */
    _Atomic int64_t        house_lag_true;     /* PTV_DIAG: compositor publishes the UNCAPPED signed video lag
                                               * (output−content) for the lip-sync probe; = house_skew unless the
                                               * 250ms cap / non-decreasing floor clips it (multiview only) */
    VOutRing              vring;             /* A/V probe: this input's (displayed content → out_v) ring */
    _Atomic int_least64_t house_disturb;     /* B3: per-input disturbance epoch — bumped on slate-return (compositor) AND
                                              * discont absorb (demux); TWO writer threads → atomic. The PLL's mid-run
                                              * acquire arms only when this advances (never on bare vlag noise). */
    RateEstimator         est;               /* 0.9.18 R4: this input's demux-side rate sensor (FLL genlock +
                                              * coarse clock-follow); non-zero fields seeded in the init loop */
    VideoHold             hold;              /* multiview: latest decoded frame for the compositor */
    int64_t              *wrap_off;          /* per stream: 33-bit wrap offset (stream tb) */
    int64_t              *wrap_last;         /* per stream: last RAW ts (wrap detection) */
    int64_t              *wrap_wall_last;    /* per stream: wall-clock (us) of last packet (gap-vs-splice discriminator) */
    PtvTsOutlier         *ts_outl;           /* 2.0.0-pre9.2: per stream one-packet timestamp outlier state */
    int64_t              *edit_us;           /* pre9 sensor: per-stream label-edit ledger storage (µs) */
    _Atomic int           vq_shed_req;       /* 1.0.1-pre8 (a): per-input head-GOP shed request */
    /* 1.0.1-pre16 per-input published telemetry (the globals g_shed_wall/g_shed_cnt and
     * g_gov_* stay stamped as the any-input aggregate / input-0 single-input alias; these
     * carry the SLOT-scoped copy for the per-track readers — AGLUE self-shed notes, the
     * corrector's quiet window and governor feed, the mv DIAG per-slot gpps/gov segment). */
    _Atomic int64_t       shed_wall;         /* wall µs of this input's last self-inflicted queue drop */
    _Atomic int64_t       shed_cnt;          /* cumulative self-shed pkts on this input */
    _Atomic int64_t       v_arrive_wc;       /* 1.0.1-pre17: wall µs of THIS input's last video pkt at its demux
                                              * (per-input twin of g_v_arrive_wc — the corrector's §3 per-input
                                              * liveness; the global stays as the any-input aggregate) */
    _Atomic int           gov_gpps;          /* catch-up governor: last measured arrival pps it saw */
    _Atomic int           gov_decl;          /* declared input pps (trust floor) */
    _Atomic int           gov_on;            /* 1 = governing this input's decode */
    DecodeCtx             dc;
    DemuxArgs             da;
    pthread_t             th_demux, th_decode;
    int                   started_demux, started_decode;
    int                   open_ret;          /* parallel-open result */
    /* 2.0.2 T-386 (spec §4 -start_on any / -slot_wait, E13): a mosaic slot's own acquire before the start */
    _Atomic int           acq_abort;         /* the coordinator gave up on this slot (interrupts its open/probe) */
    _Atomic int           acq_live;          /* the slot has video with known geometry */
    int64_t               acq_live_wc;       /* ... since (wall us) */
    pthread_t             acq_th;
    int                   acq_started;
    _Atomic int           acq_done;          /* its acquire thread returned */
    _Atomic int64_t       tl_lag_us;         /* 2.1 T-409: the slot's realized picture lag (output - (source - h0)), us */
    _Atomic int64_t       tl_nlag_us;        /* ... the lag from tl_at_us on (a step scheduled at a content boundary) */
    _Atomic int64_t       tl_at_us;          /* ... that boundary (source time, us; INT64_MAX = none pending) */
    _Atomic int64_t       tl_ahead_us;       /* ... the newest content the slot's sound has been placed for (us) */
    _Atomic int64_t       tl_skip_us;        /* ... a step down (2.2.3 T-523; an overflow step before): the content from here to the boundary is gone
                                              * from the picture (us; INT64_MAX = none) — the sound drops it too */
    _Atomic int64_t       tl_alim_us;        /* ... the newest content the sound MAY place (us; INT64_MAX = no bound):
                                              * the shown picture + the primed margin + 1 s while the cell advances */
    PtvLagMap             tl_map;            /* 2.4 T-643: the slot's lag map for the AFS readers */
    int                   deferred;          /* 2.0.2 T-386: not live at the mosaic start — placeholder cell, silent
                                              * audio track, binds when its source arrives */
    int                   geom_w, geom_h, geom_fmt;   /* ... the cell geometry it takes (its saved layout's, or the first live sibling's) */
    AVFormatContext      *plan;              /* 2.4.1 T-554: its saved source layout while the source is absent (plan_fmt) */
    int                   plan_v;            /* ... the picture in it */
    AVRational            geom_sar;
    int                   acq_mode;          /* 2.4.1 T-506: PTV_ACQ_* while acquiring, for the read interrupt (0 = running) */
    int64_t               acq_t0;            /* ... when it began */
    int64_t               look_end;          /* 2.4.3 T-702: ... when this look at the source is cut (wall; 0 = no look) */
    int                   acq_seen;          /* ... data arrived on this input (any attempt) */
    int                   idx;
    char                  vspec[64];         /* T-506: the first direct video -map of a standby start ("" = the best one) */
    int                   cc_lang_join;      /* 2.2 T-072: its CC track was declared before the source arrived and no
                                              * -cc_lang pins the language — the bind reads it from the source */
    _Atomic int           cc_g0_join;        /* ... the G0 subset the bind found, for the emitter (-1 = none pending) */
} Input;

/* Multiview compositor = the video house clock. Samples each input's hold at
 * each tick, feeds the N buffersrcs, pulls each rung's composited frame, and
 * publishes per-input house_skew. (Single-input never uses this — decode feeds
 * the graph inline and the per-rung output_thread is the house clock.) */
typedef struct CompositorCtx {
    Input                *inputs;
    int                   n_input;
    AVFilterGraph        *fg;
    AVFilterContext      *fsrc[PTV_MAX_INPUT];
    int                   n_rung;
    AVFilterContext      *fsink[PTV_MAX_RUNG];
    AVThreadMessageQueue *frame_q[PTV_MAX_RUNG];
    int64_t               framedrop[PTV_MAX_RUNG];
    int64_t               tick_dur_us;       /* 1/out_fps in us (INTEGER — pacing fallback only since v0.9.12) */
    AVRational            out_fps;           /* exact output rate — MV-EXACTTICK measurement axis (v0.9.12) */
    int                   live;
    int64_t               slate_after_us;    /* stale hold -> black cell (0 = never) */
    /* stats (compositor is the cadence owner in multiview) */
    int64_t               emitted, dup;
    struct DlvGate       *gate0;              /* rung-0 delivery gate for the stats readout (NULL = ungated) */
} CompositorCtx;


/* ==== cross-file globals (defined in ptvencoder.c unless noted) ==== */
extern int     g_diag;
extern int     g_reanchor;
extern int     g_mv_residence;
extern int     g_aglue_ceil;
extern int     g_discont;
extern int     g_adecwd;
extern int     g_adts_split;                              /* 1.0.1-pre19.1 broken-phase probe/stamp fix (PTV_NO_ADTS_SPLIT=1 reverts to pre19) */
extern int     g_tolerant_dec;                            /* 1.0.1-pre19.1 kill for the #38 tolerant AAC decode (PTV_NO_TOLERANT_DEC=1 = strict pre-#38) */
extern int     g_achop;                                   /* 1.0.1-pre19 #46 stuck-chop escape (see ptvencoder.c) */
extern int     g_achop_errs_min, g_achop_sheds_min, g_achop_sust_min;
extern int64_t g_achop_relimit_us;
extern int     g_anchor_headfill;
extern int64_t g_wrap_guard_us;
extern int     g_aglue_ms;
extern int     g_convcap;                /* 1.0.1-pre23 bounded convergence (A+B+C); PTV_NO_CONVCAP=1 reverts */
extern int64_t g_conv_cap_us;            /* A: single-order admission cap (PTV_CONV_CAP_S, default 60s) */
extern int64_t g_seam_park_us;           /* C: recurrence window AND park duration (3600s;
                                          * PTV_SEAM_PARK_S TEST-ONLY override for the G4 gate) */
extern int64_t g_novideo_exit_us;        /* 1.0.1-pre23 startup sanity: packets flowing but no video frame
                                          * decoded for this long since start → FATAL exit
                                          * (PTV_NOVIDEO_EXIT_S, default 300s; 0 disables) */
extern int     g_dmgstat;   /* 2.0.2 T-402: no step / cadence statistics across corrupt-discarded packets (PTV_NO_DMGSTAT=1 off) */
extern int     g_rlcheck;   /* 2.0.1 T-087: content check of a backward audio erase (PTV_NO_RLCHECK=1 off) */
extern int     g_synchk;    /* 2.2.1 T-480: the post-event sync check, observe only (PTV_NO_SYNCCHK=1 off) */
extern int     g_rs_cal;      /* 2.2.1 T-488: the averaged sensor calibrated at the sync check's verdicts */
extern int     g_synchk_step; /* 2.2.1 T-480 step 5: the sync check takes its one bounded step (PTV_NO_B2STEP=1 = observe) */
extern double  g_rl_relabel_max;   /* 2.0.2 T-391 */
extern int     g_voutlier;  /* 2.0.1 T-383: one-picture timestamp outlier restamped (PTV_NO_VOUTLIER=1 off) */
extern _Atomic int64_t g_house_out_us, g_house_tick_us;   /* master: last emitted vpts on the output axis, tick */
/* 2.2.1 T-493: a copied track's language / descriptor data follows the source's PMT. The demux thread of the track's input
 * writes PassStream.lang_* under g_lang_lock and bumps g_lang_gen; each rung's mux thread applies them to its own output
 * stream (the muxer reads them when it writes the PMT) and raises the PMT version */
extern _Atomic int      g_lang_gen;
extern pthread_mutex_t  g_lang_lock;
/* 2.0.0 T-100: the video's content -> output record (ptvencoder.c) */
#define PTV_VMAP_N 4096
extern int g_vmap;
extern int g_mv_ccvmap;        /* 2.0.2 T-396: mosaic captions wait for their slot's cell (PTV_NO_MV_CCVMAP=1 off) */
extern int     g_cc_rewrap;       /* 2.0.0 T-023(b): re-wrap pop-on captions to the teletext row (PTV_CC_NO_REWRAP=1 off) */
extern int64_t g_hold_clean_us;   /* 2.0.0 T-324: a hold that saw video damage ends after this much clean video */
extern int64_t g_max_delay_us;   /* 2.0.0 T-103: pinned output delay (us; 0 = off) */
void ptv_vmap_push(int64_t src_us, int64_t out_us, int64_t res_us);
int  ptv_vmap_lookup(int64_t c_us, int64_t *out_us, int64_t *gap_us);
int  ptv_vmap_lookup_res(int64_t c_us, int64_t *out_us, int64_t *gap_us, int64_t *res_us);   /* 2.2.3 T-517 */
int  ptv_vmap_newest(int64_t since_wc, int64_t *src_us, int64_t *out_us);   /* 2.0.0 T-335 */
/* 2.3 v2: the program map (ptvencoder.c) — D(S), the program delay, whole house ticks, by content label (us, the
 * frame-pts domain). out(S) = (S - h0) + D(S) for every stream of input 0 (single input). */
#define PTV_PMAP_N 64
extern _Atomic int64_t g_pmap_d_us, g_pmap_seq;
void    ptv_pmap_rate(AVRational fps);
int64_t ptv_pmap_ticks(int64_t label_us);      /* D at this label, ticks (AV_NOPTS_VALUE = the newest segment) */
int64_t ptv_pmap_us(int64_t label_us);         /* ... in us on the exact-rational tick axis */
void    ptv_pmap_set(int64_t from_us, int64_t d_ticks, const char *why);
int64_t ptv_pmap_t2us(int64_t ticks);
int64_t ptv_pmap_us2t(int64_t us);             /* rounded toward zero */
void ptv_copy_vwait(struct DemuxArgs *d);   /* the master (single input) / the mosaic compositor: release the copies the video has shown */
extern _Atomic int64_t g_vdisp_skew_us;  /* 2.0.0 T-095: where the master put the last fresh frame vs its content index */
extern _Atomic int64_t g_dup_out_us;     /* master: output time on ticks whose content did not advance (hold fills' clock) */
extern int64_t g_rscorr_slew_fast;       /* pre29 adaptive corrector slew above 150ms |R|, µs/s
                                          * (PTV_RSCORR_SLEW_FAST, 5000; 0 = always the base clamp;
                                          * 0.5%% rate < pitch JND) */
extern int     g_muxguard;               /* 1.0.1-pre26 survive-first backward-dts mux backstop
                                          * (PTV_NO_MUXGUARD=1 disables) */
extern int64_t g_muxtest_back_at_us;     /* TEST ONLY (pre26 gates): one injected backward audio
                                          * dts at the mux feed, t µs after mux start (0 = off) */
extern int64_t g_muxtest_back_ms;        /* TEST ONLY: injected backward magnitude (ms) */
extern int     g_muxdiag;                /* pre26 D3: gated emission-point backward-label instrumentation */
extern int64_t g_cctest_rebase_at_us;    /* TEST ONLY (pre5): force one CC baseline rebase at t */
extern int     g_cctest_corrupt;         /* TEST ONLY (F6 gate): mark every Nth decoded video frame
                                          * AV_FRAME_FLAG_CORRUPT (0 = off) */
extern int     g_prog_off;
extern int     g_drop_until_kf;
extern int     g_audio_follow;

/* 1.0.1-pre21 thread-position HEARTBEATS (live Azorse wedge 2026-07-21 10:43:58: the vdec
 * thread froze in a futex with video_q FULL and frame_q EMPTY — nothing in the log said
 * WHERE; this is how the next occurrence self-identifies). The vdec thread stamps its step
 * position + wall before every potentially-blocking stage; the master output thread (the
 * -stats printer) stamps its loop points; the demux stamps a per-input arrival watermark
 * (the "input flows" evidence). The existing per-rung watchdog_thread (a DIFFERENT thread,
 * 500ms cadence, always-on) checks the stamps: vdec stamp >5s old while the demux stamp is
 * fresh → one rate-limited [PTV-STALL] line naming the position. Stamps are relaxed atomics
 * — reporting only, no control consumer. */
enum {
    PTV_HB_NONE = 0,
    PTV_HB_VDEC_QRECV,       /* polling video_q for the next packet */
    PTV_HB_VDEC_BANK,        /* deep-prime bank wait / governed catch-up sleep */
    PTV_HB_VDEC_SENDPKT,     /* avcodec_send_packet */
    PTV_HB_VDEC_RECVFRAME,   /* avcodec_receive_frame */
    PTV_HB_VDEC_HWUP,        /* filter-graph push/pull (hwupload lives in the graph) */
    PTV_HB_VDEC_FQSEND,      /* frame_q / mv hold.q push */
    PTV_HB_OUT_LOOP,         /* output/stats thread loop top (tick pacing) */
    PTV_HB_OUT_ENC,          /* encode_push (encoder + delivery gate) */
    PTV_HB_OUT_STATS         /* stats/diag print section */
};
extern _Atomic int     g_hb_vdec_pos[PTV_MAX_INPUT];
extern _Atomic int64_t g_hb_vdec_wall[PTV_MAX_INPUT];
extern _Atomic int64_t g_hb_vdec_dec[PTV_MAX_INPUT];    /* dec_frames snapshot at last stamp */
extern _Atomic int64_t g_hb_demux_wall[PTV_MAX_INPUT];  /* input-flow evidence (demux read loop) */
extern _Atomic int     g_hb_vq[PTV_MAX_INPUT];          /* video_q depth (demux-published) */
extern _Atomic int     g_hb_out_pos;
extern _Atomic int64_t g_hb_out_wall;
const char *ptv_hb_name(int pos);
#define PTV_HB_VDEC(slot, p) do { if ((slot) >= 0 && (slot) < PTV_MAX_INPUT) { \
    atomic_store_explicit(&g_hb_vdec_pos[slot], (p), memory_order_relaxed); \
    atomic_store_explicit(&g_hb_vdec_wall[slot], av_gettime_relative(), memory_order_relaxed); } } while (0)
#define PTV_HB_OUT(p) do { \
    atomic_store_explicit(&g_hb_out_pos, (p), memory_order_relaxed); \
    atomic_store_explicit(&g_hb_out_wall, av_gettime_relative(), memory_order_relaxed); } while (0)
extern int     g_h0_at_display;
extern int64_t g_cushion_max_ms;
extern int64_t g_cushion_quiet_us;
extern int64_t g_bank_decay_us;
extern _Atomic int     g_bank_pkts;
extern _Atomic int64_t g_bank_us;
extern _Atomic int64_t g_bursty_until;
int ptv_src_bursty(void);   /* 2.3.0-pre6 T-589: bank armed, or classified bursty with the auto-bank off */
extern _Atomic int     g_bank_lone;
extern _Atomic int     g_vq_elems;
extern _Atomic int     g_fq_hw;
extern int     g_exacttick;
extern int     g_mv_exacttick;
/* 2.2.2 T-499: the sound follows the shown picture's sub-frame phase. The house stamps a picture on the nearest tick, so
 * it is on air r = tick time - label time away from its label (r on a circle of one rounding period P); the sound was
 * placed on the label exactly, so a sub-frame step of the source's picture labels (a splice) or a slow walk of them
 * against the house grid moved the lip sync by up to P/2 with no event. The master measures r per shown picture
 * (clock) and publishes a target; each transcoded track adds its own slewed copy at the house_skew door (audio).
 * Audio only: the video axis, house_skew, copies and the mosaic are not touched. PTV_NO_VPHASE=1 = off. */
extern int     g_srcper_min;     /* 2.2.2 T-512: PTV_SRCPER_MIN=1 — T-413 learns the shortest step, as before */
extern int     g_vphase;
extern int64_t g_vph_bias_us;            /* test hook PTV_TEST_VPH_BIAS (us): added to the target after the estimator */
extern _Atomic int64_t g_vph_tgt_us;     /* the target g = F(phase) (+ bias), us; 0 = not followed */
extern _Atomic int     g_vph_seam;       /* the followed phase is in the band next to +-P/2: the door may move at the far rate */
#define PTV_VPH_BAND_US   2000           /* F falls linearly to 0 in this band next to +-P/2 (wider than label wobble) */
#define PTV_VPH_SLEW      2              /* us per ms of audio (2 ms/s = 0.2 %) ... */
#define PTV_VPH_SLEW_FAR  4              /* ... 4 ms/s while more than PTV_VPH_FAR_US away, or in the band (g_vph_seam) */
#define PTV_VPH_FAR_US    20000
#define PTV_VPH_MOVE_US   3000           /* the sync check waits while a track is further than this from the target */
#define PTV_VGAP_SRC_US 200000           /* 2.2.2 T-501: largest source-timing gap filled (the 200 ms "a gap" line of T-413) */
extern int     g_pulldown;
extern int     g_cad_disarm;
extern int     g_frameq_cap;
extern int     g_preroll_ms;
extern int     g_discardcorrupt;
extern _Atomic int64_t g_muxed;
extern int     g_stats;
extern _Atomic int64_t g_ch_vsrc, g_ch_asrc, g_ch_vout_src, g_ch_aout_src;
/* 2.4 T-670: the source label (us) of the input's last picture shown, INT64_MIN = none yet (written by the thread that shows it) */
extern _Atomic int64_t g_pic_lab[PTV_MAX_INPUT];
extern _Atomic int64_t g_ch_vsrc_raw, g_ch_asrc_raw;
extern int     g_genlock;
extern int     g_genlock_ok;
extern int     g_clockfollow;
extern int     g_wucr;
extern int     g_reprime;
extern int     g_adapt_cushion;
extern CushionPlan g_cp;                 /* defined in ptvencoder_gate.c */
extern _Atomic int     g_frameq_depth;
extern _Atomic int     g_fq_bp_lim;
extern _Atomic int     g_fq_bp_wait;
extern int             g_fq_bp;
extern _Atomic int64_t g_fq0_tail_pts;
extern _Atomic int64_t g_vdmg_wc;
extern _Atomic int64_t g_vcorrupt_n, g_hold_vcorrupt_n0;   /* 2.0.0 T-324: corrupt video events; the count when the hold began */
extern _Atomic int64_t g_vcorrupt_wc;   /* 2.0.0 T-324: wall time of the last corrupt video data (no timeline steps) */
extern int     g_genlock_guard;
extern _Atomic int64_t g_async_ppm;
extern int64_t g_stats_period_us;
extern int     g_slow;
/* 1.0.1-pre8 #32 wedge fixes (defined in ptvencoder.c) */
extern int     g_qshed;                  /* (a) GOP-coherent video_q overflow (PTV_NO_QSHED reverts) */
extern int     g_ratchrel;               /* (b) ratchet release on starvation contradiction (PTV_NO_RATCHREL) */
extern int     g_selfheal;               /* (c) self-heal re-prime backstop (PTV_NO_SELFHEAL) */
extern _Atomic int     g_selfheal_req;   /* (c) master output thread -> decode thread */
extern _Atomic int64_t g_v_arrive_wc;    /* wall us of the last video pkt at the demux (input-flowing signal) */
/* 2.0.0-pre3 (T-056 spec §3): input-0 source state, OBSERVE-ONLY in pre3 (logs + stats, no behaviour change).
 * STALLED = no fresh frame AND video_q empty AND no video arrival, all for max(-stall_min, bank target);
 * the master output thread owns the transition, the demux thread classifies the rejoin. Single input only. */
extern int             g_src_watch;      /* detection armed (single live input, !PTV_NO_HOLD) */
extern int             g_decl_on;        /* 2.3 T-543: -audio_langs given (the stream slack is PTV_STREAM_SLACK_DECL) */
extern atomic_int      g_decl_state;     /* 2.3 T-543: declared audio (-audio_langs): 0 = none, 1 ok, 2 degraded, 3 mismatch */
extern int64_t         g_stall_min_us;   /* -stall_min (default 3 s, fleet-measured) */
extern int             g_hold_black;     /* 2.0.0-pre6: -hold black */
/* 2.0.0-pre9 (T-078/T-079): while input 0 holds, the decode thread feeds a picture through the filter graph once per
 * house tick — the held decoded frame, then black / bars / a slate — so per-frame filters (the SV_TIMESTAMP drawtext
 * clock) keep running and every rung gets the picture scaled like content. The output thread shows it in place of
 * its repeat; the downstream repeat / black stays the fallback when no rendered picture is fresh. */
enum { PTV_HOLD_FREEZE, PTV_HOLD_BLACK, PTV_HOLD_BARS, PTV_HOLD_SLATE };
extern int             g_hold_mode;      /* -hold bars (default, pre9.1)|freeze|black|slate:<png> */
extern int             g_hold_render;    /* PTV_NO_HOLD_RENDER=1 → 0: the pre9 downstream repeat / black only */
extern int64_t         g_bars_shift_us;  /* -bars_shift: one 4 px step per period over 8 positions (0 = off) */
extern int64_t         g_bars_dim_after_us; /* -bars_dim_after: bars at 50 % after this much hold (0 = off) */
extern _Atomic(AVFrame *) g_hold_pic[PTV_MAX_RUNG];
extern const char      ptv_hold_tag;     /* &ptv_hold_tag in AVFrame.opaque marks a rendered hold picture */
int  ptv_hold_slate_load(const char *path);
void ptv_hold_render(DecodeCtx *d);      /* decode thread, video_q empty: render one picture when due */
AVFrame *ptv_hold_bars_pic(DecodeCtx *d, const AVFrame *frame);   /* 2.2.1 T-474 */
void ptv_hold_note_frame(DecodeCtx *d, const AVFrame *frame);   /* emit_video: a real decoded frame */
void ptv_hold_route(AVFrame *out, int rung);   /* a rendered picture leaving the graph → the rung's slot */
AVFrame *ptv_hold_cell_pic(void **state, const AVFrame *ref, int64_t elapsed_us);   /* 2.0.0: a dead mosaic cell's
                                                                                    * no-signal picture (-hold), ref's shape */
void ptv_hold_cell_free(void **state);
void ptv_hold_uninit(DecodeCtx *d);
void ptv_graph_push(DecodeCtx *d, int i, AVFrame *out);
/* 2.4.1 T-506: the bars of a standby start carry labels no source has (from -1e8 s on): a filter that makes new pictures
 * (hstack) drops the tag, a temporal one (bwdif) gives them out behind the first source picture — the label tells */
#define PTV_SB_BAR_S (-100000000LL)
int  ptv_hold_is_bar(const AVFrame *f, AVRational tb);
int  ptv_hold_standby(DecodeCtx *d, int w, int h, AVRational sar, int fmt, int64_t tick_us);   /* 2.4.1 T-506: the shape of the bars before any source picture */
extern int64_t         g_freeze_max_us;  /* 2.0.0-pre6: -freeze_max, 0 = inf */
extern int64_t         g_fallback_rebind_us;   /* 2.0.0-pre7: -fallback_rebind, 0 = off */
extern int64_t         g_lost_after_us;  /* -lost_after (default 30 s); pre3: observe only */
extern _Atomic int     g_src_state;      /* 0 = LIVE, 1 = STALLED */
extern _Atomic int64_t g_src_hold_start; /* wall us the hold began (0 = not holding) */
/* 2.4.1 T-506 (-standby WxH@RATE): a single input started while its source was down. The outputs run on the standby format
 * from the first second: the hold's picture (bars), silence on every planned track. h0 stays unset, so no source label is
 * placed anywhere; the master sets it when the first source picture is scheduled (g_join_src_us = that picture's label: no
 * sound from before it is played over the bars). 1 until that picture is on air; also a hold (ptv_src_holding()). */
extern _Atomic int     g_standby;
extern _Atomic int64_t g_join_src_us;
extern _Atomic int64_t g_join_src_per;  /* the bound source's declared picture period, us (0 = none), for the join's first ticks */
extern int             g_standby_start;  /* this run started on standby (set once, before the threads) */
static inline int ptv_standby(void)
{
    return atomic_load_explicit(&g_standby, memory_order_acquire);
}
extern _Atomic int64_t g_src_vread_wc;   /* wall us of the last video packet READ (before any buffering) */
extern _Atomic int64_t g_src_aread_wc;   /* 2.0.0-pre9.8 (T-076): last transcoded-audio packet read (single input) */
extern int             g_src_hold_act;   /* 2.0.0-pre4: act on STALLED (engine freeze, accounting); 0 = observe
                                          * only (PTV_HOLD_OBSERVE=1, the pre3 behaviour) */
extern _Atomic int64_t g_src_rejoin_wall; /* 2.0.0-pre4: wall us of the last STALLED -> LIVE (0 = never) */
extern _Atomic int64_t g_src_fresh_wc;    /* 2.0.0-pre6: wall us of the master's last fresh (non-dup) frame,
                                           * stored after that tick's house_skew write */
extern _Atomic int     g_src_icb_armed;   /* 2.0.0-pre5: the no-video read interrupt is live (single input) */
extern int             g_backoff_s[8], g_backoff_n;   /* -reopen_backoff (s), 2.0.0-pre2/pre5 */
int ptv_src_interrupt(void *opaque);     /* 2.0.0-pre5: AVIOInterruptCB — no video read for -lost_after */
int ptv_src_audio_flowing(void);         /* 2.2.3 T-529: the single input's audio read in the last second */
void ptv_copy_fill(struct DemuxArgs *d, int64_t now);   /* 2.0.0-pre6: copied AC-3 silence */
extern _Atomic int64_t g_acq_since;      /* 2.0.0-pre7: wall us a single input began waiting for its source (0 = not) */
/* 2.0.0-pre8 (T-056 §5.1): the stats line's afill= — current silence-fill run per transcoded track (hold or NBS fill)
 * and per copied AC-3/E-AC-3 stream (us; 0 = not filling) */
extern _Atomic int64_t g_afill_us[PTV_MAX_AUDIO];
extern _Atomic int g_ahold_on[PTV_MAX_AUDIO];
extern _Atomic int     g_rj_cls_seq, g_rj_cls;   /* 2.0.0-pre8.1: rejoin classified (seq++), class 1 BURST 2 LIVE LOSS 3 NEW DOMAIN */
extern _Atomic int64_t g_src_jump_wc;            /* 2.0.0-pre8.1: wall us the master last showed a fresh frame whose content
                                                  * jumped > 0.5 s from the previous fresh one (stored after house_skew) */
extern _Atomic int64_t g_cfill_us[PTV_MAX_PASS];
extern _Atomic int     g_cfill_idx[PTV_MAX_PASS];   /* input stream index of that copy */
void ptv_acq_heartbeat(void);            /* 2.0.0-pre7: `src=waiting` stats heartbeat while acquiring */
/* 2.0.0-pre5: a udp/rtp open is passive — it listens for the whole read timeout, so a failed attempt
 * already waited; sleeping a backoff on top only delays the rejoin (no remote peer to spare) */
static inline int ptv_url_passive(const char *u)
{
    return u && (!strncmp(u, "udp://", 6) || !strncmp(u, "rtp://", 6));
}
/* 2.2 T-423: the input regulator (ptvencoder_regulate.c) — a udp:// input read at its PCR time + delay_us; returns the
 * loopback URL the input reads instead (av_free it), NULL = keep the original */
#define PTV_REGULATE_DEFAULT_US 500000   /* 2.2 T-439: no -regulate = 0.5 s (the jitter of every non-bursty source measured) */
char *ptv_regulate_start(const char *url, int64_t delay_us, int k);
void  ptv_regulate_stop(void);
/* 2.4.1 T-554: the saved source layout (ptvencoder_layout.c) */
extern const char *g_layout_dir;          /* -layout_dir (NULL = off) */
extern int         g_plan_only;           /* PTV_PLAN_ONLY=1: say what the outputs would be from the saved layouts, open nothing */
const char *ptv_layout_token(void);       /* the status line's " layout=...", "" = nothing to say */
extern char      **g_plan_argv;           /* this run's command */
void  ptv_plan_arm(unsigned late, const char *sig, const char *live, const char *held);   /* a start without these inputs: its outputs are checked later */
int   ptv_layout_captions(int k);
void  ptv_layout_unused(int k);          /* ptv_layout_load's result is not what this run is built from */
AVFormatContext *ptv_layout_load(int k, int *best, int *restart);   /* the saved layout as a context never opened; NULL = none */
void  ptv_layout_input(int k, const char *url);   /* input k's address as given, before the regulator */
void  ptv_layout_look(int k, AVFormatContext *f, int vstream, int64_t v_last_wc, int64_t now);   /* its demux thread, 1/s */
int   ptv_layout_bind(int k);             /* its video moves to another stream: the number of the decoder for it ... */
void  ptv_layout_decoder(int k, int n);   /* ... and that one is open */
void  ptv_layout_frame(int k, const AVFrame *f, int cc);   /* a decoded picture; cc = with real EIA-608 data */
int   ptv_regulate_on(int k);           /* 2.3 T-552: input k is read through a regulator */
int   ptv_regulate_unregulated(void);   /* 2.2 T-444: inputs passing unregulated now (no clock), for the status line */
int   ptv_regulate_seen(int k);           /* 2.4.1 T-506: input k's regulator has received data */
int   ptv_regulate_media(int k, int64_t since);   /* 2.4.3 T-746: ... more than its tables since then (1 = not regulated) */
int   ptv_regulated(int k);               /* 2.2.6 T-562: input k runs through a regulator (its clock follow = PCR only) */
int   ptv_regulate_rate(int k, int64_t *ppm, int64_t *se);   /* 2.2.1 T-471: input k's source clock rate measured on its PCR (1 = a measure) */
/* 2.2: audio track rules on -map (ptvencoder_bind.c, spec §7): a:main | a:langs | a:lang=xxx | a:multich | a:pid=0x.. |
 * a:index=N [,c=,b=,ac=,af=,lang=,label=,title=,default=1] */
enum { PTV_BIND_MAIN, PTV_BIND_LANGS, PTV_BIND_LANG, PTV_BIND_MULTICH, PTV_BIND_PID, PTV_BIND_INDEX };
typedef struct PtvBindRule {
    int         kind;
    const char *arg;                         /* lang= / pid= / index= value */
    const char *c, *b, *ac, *af, *lang, *label, *title;   /* track options (lang = a filter on the source language) */
    int         dflt;                        /* default=1 */
    int         decl;                        /* 2.3 T-543 decl=1: a declared track (-audio_langs): exists from the start
                                              * (a placeholder when nothing matches), its language and PID are arg= */
    char        buf[128];                    /* the strings above point in here */
} PtvBindRule;
typedef struct PtvBindPick {
    int  stream;                             /* input stream index */
    char lang[8];                            /* output language: label=, else the (relabelled) source language */
    char key_lang[8];                        /* the relabelled source language: places the PID */
    int  disp;                               /* output disposition: default (main / first), visual_impaired (AD) */
} PtvBindPick;
/* 1 = an audio rule (filled), 0 = a classic stream specifier, <0 = a malformed rule */
int ptv_bind_parse(const char *spec, PtvBindRule *r);
int lang_to_g0_subset(const char *lang);                  /* ISO 639-2 -> teletext G0 subset, -1 = none */
/* 2.3 T-543: a language tag normalised the way the v2 PID rule reads it (aliases folded to the /B code: ger = deu);
 * returns its rank (>= 0) or < 0 for a malformed tag */
int ptv_lang_norm(const char *tag, char norm[4]);
/* the rule's source streams on input f (index fidx), at most max; mosaic = never audio description. Among the streams in
 * present (bit = stream index; 0 = all) of one language + role group (id_lang NULL = any): a re-bind (spec D36: loose
 * within the language + role, never across) */
int ptv_bind_audio_in(const AVFormatContext *f, int fidx, const PtvBindRule *r, int mosaic, uint64_t present,
                      const char *id_lang, int id_role, PtvBindPick *out, int max, int verbose);
/* stream si's relabelled language (8 bytes) and role flags: a rule track's identity, taken at its first bind */
int ptv_bind_ident(const AVFormatContext *f, int fidx, int si, char *lang, int *role);
/* 2.3 T-543: stream si may feed a declared track (1); its relabelled, normalised language in nl ("und" = none) */
int ptv_decl_lang_of(const AVFormatContext *f, int fidx, int si, char nl[4]);
uint64_t ptv_prog_mask(const AVFormatContext *f, int vstream);
int      ptv_sub_main(const AVFormatContext *f, int vstream, const char *want, int codec, int *lang);
int standby_video(const Input *in);                /* 2.4.1 T-506 */
int ptv_prog_member(const AVFormatContext *f, int vstream, int si);
/* 2.2: -ladder (ptvencoder_ladder.c, spec §16 step 4a): the one output block written out per rung before parsing;
 * after the input opens, -max_res trims and the video graph is built (when no -filter_complex was given) */
struct OptionGroupList;
int ptv_ladder_on(void);
int ptv_ladder_expand(int *argc, char ***argv);
int ptv_ladder_finish(struct OptionGroupList *outs, int n_input, int src_w, int src_h, AVRational src_sar, int cuda,
                      const char **graph);
extern const char *g_audio_lang_override, *g_audio_codec_pref;
extern int         g_audio_dedup, g_audio_dedup_chan_strict;
/* 2.0.0-pre4: an input-0 hold is in progress and acted on (single input only) */
static inline int ptv_src_holding(void)
{
    return g_src_hold_act && atomic_load_explicit(&g_src_state, memory_order_relaxed);
}
extern int             g_reprime_quiet_off;     /* T-472: no RE-PRIME while no video arrives (ptvencoder_clock.c) */
extern _Atomic int64_t g_rj_prime_us;            /* master: the base cushion in house time (sp_cap(base_sp)) */
/* 2.0.0 T-315: has the input come back as a BURST (a sender catching up a pause) since cls_seq0? Only then are frames
 * that arrive while the hold is still on air the returning content. Any other class during a hold is damaged
 * fragments trickling in (Cinestar 50 % loss: NEW DOMAIN classified 107 s before the picture came back) — the fill
 * covers their time and they are dropped, as before T-315 (kept, 32 s of audio queued behind the delivery gate and
 * the channel came back with no sound). */
static inline int ptv_rj_burst_since(int cls_seq0)
{
    return atomic_load_explicit(&g_rj_cls_seq, memory_order_acquire) != cls_seq0 &&
           atomic_load_explicit(&g_rj_cls, memory_order_relaxed) == 1;
}
extern _Atomic int64_t g_shed_wall;      /* (d) wall us of the last self-inflicted queue drop (ANY input —
                                          * pre16: per-track readers use Input.shed_wall; this aggregate
                                          * stays for the catch-up governor + unwired fallback) */
extern _Atomic int64_t g_shed_cnt;       /* (d) cumulative self-shed pkts (video head+tail, audio drop-oldest) */
extern int     g_nvenc_serialize;        /* defined in ptvencoder_clock.c */
extern int     g_gop_align;              /* 2.2 T-426: output GOP in ticks, IDRs forced on its multiples (ptvencoder_clock.c) */
extern CushionRt g_curt;                 /* defined in ptvencoder_gate.c */
/* 1.0.1-pre10 birth-armed churn fixes (defined in ptvencoder.c) */
extern int     g_cushrel;                /* (e) cushion-tier release on starvation contradiction (PTV_NO_CUSHREL) */
extern int     g_catchgov;               /* (f) governed deficit-recovery decode, 1.25x realtime (PTV_NO_CATCHGOV) */
/* 1.0.1-pre13 catch-up governor observability (single-input decode publishes; DIAG t= line reads).
 * The Newsmax2 wedge was undiagnosable from logs — dec ≪ fps with vq pinned had NO gpps trace.
 * pre16: these globals are the INPUT-0 SINGLE-INPUT ALIAS (log strings unchanged); the per-input
 * truth lives in Input.gov_* (mv DIAG per-slot segment + the corrector's per-track feed). */
extern _Atomic int     g_gov_gpps;       /* last measured arrival pps the governor saw (0 = none) */
extern _Atomic int     g_gov_decl;       /* declared input pps (trust floor) */
extern _Atomic int     g_gov_on;         /* 1 = governing (sleeps active), 0 = disengaged/fail-open */
extern _Atomic int64_t g_gov_slip;       /* cumulative oversleep strikes (actuator overshooting) */
extern int     g_jit_milli;              /* (g) per-PID shed/heal phase jitter x1000 (800..1200; 1000 = PTV_NO_PHASEJIT) */
extern int     g_degraded;               /* (h) opt-in sustained-deficit every-Kth-GOP admission (PTV_DEGRADED=1) */
/* 1.0.1-pre9 residual sensor (defined in ptvencoder.c) */
extern int        g_rsync_sense;         /* PASSIVE sensor on (PTV_RSYNC_SENSE=0 disables) */
extern RsyncSense g_rsx;                 /* published sensor state (single-input, input 0) */
/* 1.0.1-pre14 residual-sync corrector (defined in ptvencoder.c; design doc §6/§7) */
extern int     g_rsync_corr;             /* DEFAULT ON; PTV_NO_RSYNC_CORR=1 kills */
extern int64_t g_rscorr_engage_us;       /* engage dead band (80ms default; PTV_RSCORR_ENGAGE_MS) */
extern int64_t g_rscorr_dwell_us;        /* stable-dwell length (300s; PTV_RSCORR_DWELL_S — TEST ONLY) */
extern int64_t g_rscorr_quiet_us;        /* trailing event-free window (180s; PTV_RSCORR_QUIET_S — TEST ONLY) */
extern int64_t g_rscorr_slew_us_s;       /* slew clamp, µs of trim per wall second (2000; PTV_RSCORR_SLEW — TEST ONLY) */
/* published cross-thread state (audio thread writes; stats line + master stale-track watchdog
 * read; the watchdog may CAS ENGAGED/DWELL→DISARMED when the track itself stopped emitting —
 * the one transition the owning thread cannot log, see rscorr_* in ptvencoder_audio.c) */
extern _Atomic int64_t g_corr_pub[PTV_MAX_AUDIO];        /* cumulative corr_us per track */
extern _Atomic int     g_corr_state_pub[PTV_MAX_AUDIO];  /* PTV_CORR_* per track */
extern _Atomic int64_t g_conv_pub[PTV_MAX_AUDIO];        /* rr23: cumulative folded label motion (us) */
extern _Atomic int64_t g_conv_park_pub[PTV_MAX_AUDIO];   /* rr23: seam_park_until wall us (0/past = unparked) */
extern _Atomic int     g_corr_disarm_req[PTV_MAX_AUDIO]; /* master watchdog → audio thread (silent sync) */
/* 1.0.1-pre17 sibling-slate condition (compositor writes, corrector reads): bit k set while
 * input slot k is black-slated. While ANY bit is set no mv track may engage — a sibling
 * outage perturbs the shared compositor pacing (finding 1, grid soak 2026-07-19), so R is
 * un-actionable mosaic-wide until the slate clears + the quiet window re-runs. Belt over
 * the pre17 sensor fix (the fixed sensor reads true through a sibling slate; this freeze
 * is the §4.4 defense-in-depth for whatever the fix did not anticipate). */
extern _Atomic int g_mv_slate_mask;
extern _Atomic int64_t g_mv_house_us;   /* 2.0.2 T-386: the compositor's output time of its current tick (us) */
/* per-rung wire-send watermark (§3, owner-approved "build it"): wall µs of the last SUCCESSFUL
 * av_interleaved_write_frame on that rung — the only liveness signal that is actually the wire
 * (the Newsmax2 dead rung read calm on every label-domain signal). One relaxed store per packet. */
extern _Atomic int64_t g_mux_sent_wc[PTV_MAX_RUNG];
/* 1.0.1-pre15 glue classification #33 (defined in ptvencoder.c; design doc
 * analysis/ptvencoder-33-glue-classification.md) */
extern int     g_glueclass;              /* the whole classifier; PTV_NO_GLUECLASS=1 reverts wholesale */
extern int     g_nbs_fill;               /* §3 starvation silence-fill — OPT-IN (PTV_NBS_FILL=1; owner Q2) */
extern int     g_hold_fill;              /* 2.0.0-pre6: audio silence while input 0 holds (PTV_NO_SRC_FILL=1 off) */
extern int64_t g_tl_min_us;              /* T-668: a minute of the timeline's slow check (60 s; shorter in tests) */
extern int     g_copy_gapfill;           /* 2.0.0-pre9.4 (T-083): copied AC-3 stays continuous while video flows
                                          * (PTV_NO_COPY_GAPFILL=1 off) */
extern int     g_glue_htol;              /* §2.3 label-health tolerance, percent (5; PTV_GLUE_HTOL_PCT — TEST/tuning) */
extern int64_t g_born_silent_us;         /* 2.2.1 T-470: born-silent threshold (0 = off) */
extern int64_t g_nbs_quantum_us;         /* fill quantum (100ms; PTV_NBS_QUANTUM_MS — TEST ONLY, G8) */
extern _Atomic int64_t g_acorrupt;                        /* total corrupt-discarded AUDIO pkts (acor= stats) */
extern _Atomic int64_t g_rl_step_us[PTV_MAX_AUDIO];      /* 2.0.1 T-087: per global track, the edit the demux posted with its
                                                           * last audio-first backward erase (+ = labels moved later) */
extern _Atomic int64_t g_rl_wc[PTV_MAX_AUDIO], g_rl_seq[PTV_MAX_AUDIO], g_rl_undone[PTV_MAX_AUDIO];
extern _Atomic int64_t g_rl_twice[PTV_MAX_AUDIO], g_rl_judged[PTV_MAX_AUDIO];   /* 2.4 T-663: per global track, the last question
                                                           * (PTV_ASK) whose sound repeats / that was judged, whatever the verdict */
extern _Atomic int64_t g_rl_force_us[PTV_MAX_AUDIO];     /* 2.2.1 rc8: per-stream erases of a joint relabel — sensor-neutral by construction */
extern _Atomic int64_t g_adamage_wc[PTV_MAX_AUDIO];      /* 2.0.0-pre9.3 (T-080 A2): per global track, wall us of the
                                                           * last corrupt-discarded packet (demux → audio thread) */
extern _Atomic int64_t g_mv_vdmg_wc[PTV_MAX_INPUT];     /* T-350: per multiview slot, wall us of its last corrupt video (compositor) */
extern _Atomic int64_t g_adec_frame_wc[PTV_MAX_AUDIO];    /* wall µs of track k's last DECODED frame (audio
                                                           * thread stamps; demux reads = the E6 starvation
                                                           * discriminator: packets arrive, nothing decodes) */
extern _Atomic int64_t g_pad_pub_step[PTV_MAX_AUDIO];     /* newest OPEN pad-ledger entry per track (audio thread */
extern _Atomic int64_t g_pad_pub_wc[PTV_MAX_AUDIO];       /* publishes; demux absorber reads — advisory) */
/* 1.0.1-pre18 #50 (defined in ptvencoder.c): gap-verdict/LAYERA one-remedy invariant */
extern int     g_hstick_filter;          /* #51a: ≤1-tick hs steps are not corrector events; PTV_NO_HSTICK_FILTER=1 reverts */
extern int     g_rscorr_ceil;            /* #51b: starvation-ceiling engage; PTV_NO_RSCORR_CEIL=1 reverts */
extern int64_t g_rscorr_ceil_us;         /* #51b ceiling span (15min default; PTV_RSCORR_CEIL_MIN minutes) */
extern int     g_vresize;               /* T-406: a lasting size change is scaled in-process; PTV_NO_VRESIZE=1 reverts */
extern int     g_ceil_ledger;           /* 2.0.2: ceiling flatness on ev − ea, not the PLL-moved dm; PTV_NO_CEIL_LEDGER=1 reverts */
extern int     g_rlundo;                /* 2.0.2 T-395: undo an audio-only erase whose check found silence; PTV_NO_RLUNDO=1 reverts */
extern int     g_perstream_wm;           /* §7.5b per-stream watermarks (slowest-live key); PTV_NO_PERSTREAM_WM=1 reverts */
extern int     g_rebuild_reanchor;       /* 1.0.1-pre20: AFMT-rebuild birth-equivalent re-anchor; PTV_NO_REBUILD_REANCHOR=1 reverts */
/* 1.0.1-pre20 rider (a) — rr191 F3: per-input demux-REOPEN stamp (wall µs; demux thread
 * stores at a successful [PTV-REOPEN], audio threads consume). The [PTV-ASTAMP] extrapolation
 * carry must never span a demux reopen: the fresh ctx is a fresh join and a first-frame NOPTS
 * extrapolated from the pre-outage carry would stamp it pre-outage-continuous. */
extern _Atomic int64_t g_reopen_wc[PTV_MAX_INPUT];
/* 1.0.1-pre20 rider (b) — proper `-t` (house-clock output media time; was parsed-and-ignored).
 * The cadence owner (single-input master rung / offline rung 0 / mv compositor) sets
 * g_t_stop once emitted output media time reaches g_t_us; every demux thread treats it as
 * EOF (stop pulling), so the whole pipeline flushes and exits through the proven file-EOF
 * teardown. The flushed pipeline residue means the final duration is >= -t by up to the
 * buffered cushion — -t bounds the INPUT pull, exactly what test cells need. 0 = no limit. */
extern int64_t g_t_us;
extern _Atomic int g_t_stop;
/* EIA-608 -> DVB-teletext CC extraction (defined in ptvencoder.c). OFF by default and
 * byte-inert unless -cc_extract is given; g_cc is the runtime kill switch (PTV_NO_CC),
 * g_cc_on the resolved "this run emits CC" flag (set once at setup, read-only after —
 * the stats line prints cc= whenever it is set, so a silent CC path is visible). */
extern int     g_aenc_share;
extern int     g_cc;
extern _Atomic int g_cc_on;
/* observability counters (relaxed atomics; reporting only — no control consumer reads them).
 * The triple a53/caps/keep is the diagnostic: a53=0 means the SOURCE carries no captions,
 * a53>0 with caps=0 means the extraction itself is producing nothing, and a keep= that stops
 * advancing means the tap or the emitter is wedged. */
extern _Atomic int64_t g_cc_real;        /* 2.4.1 T-559 ... with a pair the extractor reads, not only null padding */
extern _Atomic int64_t g_cc_a53;         /* decoded frames carrying A53 CC side data */
extern _Atomic int64_t g_cc_caps;        /* caption pages emitted (text-bearing ONLY) */
extern _Atomic int64_t g_cc_erase;
extern _Atomic int64_t g_cc_eskip;      /* DISTINCT clears DEFERRED (min display time) */     /* page erases emitted (source cleared its captions) */
extern _Atomic int64_t g_cc_elate;      /* deferred clears the ENCODER actually put on the wire */
extern _Atomic int64_t g_cc_mrect;      /* cc_dec subtitles with >1 rect (all rects processed) */
extern _Atomic int64_t g_cc_mux;        /* teletext pkts DROPPED by the mux backward-dts guard */
extern _Atomic int64_t g_cc_keep;        /* keepalive (stuffing) packets emitted */
extern _Atomic int64_t g_cc_err;         /* cc_dec + teletext encoder errors */
extern _Atomic int64_t g_cc_dropped;     /* events lost (queue full / unstampable / enc error) */
extern _Atomic int64_t g_cc_bump;        /* stamps pushed forward by the monotonic-DTS guard */
extern _Atomic int64_t g_cc_reset;       /* timeline resets (backward source/house step) */
/* per-INPUT breakdown. The totals above are fleet-wide; on a mosaic they cannot say WHICH
 * slot went dark, and "one of four slots lost its captions" is the failure that matters. */
extern _Atomic int64_t g_cc_caps_in[PTV_MAX_INPUT];
extern _Atomic int64_t g_cc_a53_in[PTV_MAX_INPUT];

/* ==== cross-file functions ==== */
/* ptvencoder_gate.c */
void dlv_init(DlvGate *g, AVThreadMessageQueue *mux_q, int64_t cap_us, int maxq);
void dlv_publish_video(DlvGate *g, int64_t dts_us);
void dlv_enqueue(DlvGate *g, AVPacket *pkt, int64_t dts_us, int block);
void dlv_drain(DlvGate *g);
void dlv_flush_all(DlvGate *g);
void dlv_destroy(DlvGate *g);
void dlv_video_cfg(DlvGate *g, int64_t band_us, int64_t cap_us, int vmaxq);   /* §7.5b: arm the video-side hold */
int  dlv_video_deliver(DlvGate *g, AVPacket *pkt, int64_t dts_us);            /* §7.5b: video output thread only */
void dlv_video_drain(DlvGate *g);                                             /* §7.5b: video output thread only */
void cushion_escalate(CushionEvent ev, int64_t a0, int64_t a1);
/* 2.3.0-pre6 T-589: did a hole the regulator measured play out (release timeline, wall us) within [s, e]? */
int ptv_reg_hole_overlaps(int64_t s, int64_t e);
int  ptv_fq_startup_lossless(void);
void ptv_startup_on_air(int64_t vo_us, int64_t tick_us);
/* 2.0.0 [PTV-START] start-up timing (wall, av_gettime_relative): process start, source live (in0), set-up done
 * (single input only — 0 on multiview, which disables the lines), first picture decoded */
extern int64_t g_t_start_us, g_t_setup_us;
extern _Atomic int64_t g_t_live_us, g_t_dec_us;
void push_frame_q(AVThreadMessageQueue *q, int live, int64_t *framedrop, AVFrame *out);
void resolve_cushions(CushionPlan *cp, int live, int multiview,
                      AVRational out_fps, int n_audio);
void *watchdog_thread(void *arg);
/* ptvencoder_clock.c */
void *output_thread(void *arg);
void *cc_thread(void *arg);   /* -cc_extract emitter: lives here for content_index() */
/* ptvencoder_audio.c */
void *audio_thread(void *arg);
/* 2.4 T-643 slice 1: audio frame sync (ptvencoder_afs.c) */
extern int g_afs;                                   /* PTV_AFS=1 */
int     afs_init(AudioState *a);                    /* all of the reader's allocations; < 0 = it cannot start */
void    afs_free(AudioState *a);
int     afs_put(AudioState *a, const AVFrame *f);   /* writer: one decoded frame in the graph's input format */
void    afs_eof(AudioState *a);                     /* writer: no more frames */
void afs_put_failed(AudioState *a, int err);
void   *afs_reader_thread(void *arg);
/* reader: what was put at out_samp — its label and the frame's record; 0 = a record without a reading (silence, a
 * junction: the label is not set), -1 = no record of it (neither is set) */
int     afs_content_at(AudioState *a, int64_t out_samp, int64_t *content_us, AfsTag *tag);
void    afs_anchor_publish(int64_t wall, int64_t house_us, int64_t per_tick, int64_t tick_dur);
void    afs_anchor_end(void);                       /* the house clock stopped for good (its threads joined) */
int64_t afs_door_us(AudioState *a, int64_t lab_us); /* where a label goes: D (single input) */
int64_t afs_vph_us(AudioState *a, const AVFrame *f);   /* + the shown picture's phase (single input) */
int     audio_drain_fg_afs(AudioState *a);          /* the reader's graph drain (the classic drain, AFS branches) */
int     audio_encode_push_afs(AudioState *a, AVFrame *frame);
void ptv_adec_opts(AVCodecContext *dec);   /* 1.0.1-pre19 #38: opt-in tolerant AAC decode (by name, missing-option tolerant) */
int  ptv_find_stream_info(AVFormatContext *ic);   /* 1.0.1-pre19.1: find_stream_info with the #38 tolerance on the AUDIO probe decoders */
void ptv_graph_in_params(AudioState *a);
int ptv_cv_setup(AudioState *a, int rate, enum AVSampleFormat fmt, const AVChannelLayout *chl);
int build_audio_filter(AudioState *a, AVCodecContext *adec, AVRational tb,
                       const char *af, enum AVSampleFormat out_fmt);
/* ptvencoder_demux.c */
void *demux_thread(void *arg);
/* 2.1 T-409: the program timeline (ptvencoder_timeline.c) and the demux helpers it calls */
extern int64_t g_tl_open_us;             /* a dense packet this far off its path opens an event (PTV_TL_OPEN_MS, 500) */
PtvTimeline *ptv_tl_alloc(int nb_streams, int cap);
void ptv_tl_grow(PtvTimeline *t, int nb_streams);   /* 2.2: an adopted stream joins (up to cap) */
void ptv_tl_follow(PtvTimeline *t, int from, int to); /* 2.2.3 T-533: a moved video continues the old stream's path */
void ptv_tl_reopened(PtvTimeline *t);                       /* 2.4 T-691: another opening of the source */
void ptv_tl_shrink(PtvTimeline *t, int nb_streams, int vs); /* 2.3 T-543: a reopen accepted with fewer streams */
void ptv_tl_drop(PtvTimeline *t, int si);                   /* 2.4.1 T-554: a reopen: nothing held of stream si goes out */
int  ptv_tl_permute(PtvTimeline *t, const int *perm, int nperm, int nst, int vs); /* 2.3 T-620: a reopen matched by PID */
void ptv_tl_free(PtvTimeline **t);
int  ptv_tl_ingest(DemuxArgs *d, AVPacket *pkt);
void ptv_tl_cut(DemuxArgs *d, int64_t cut_us);
int  ptv_tl_in_question(const DemuxArgs *d, int si);      /* 0 = no, 2 = its answer is still to come (T-686), 1 = else */
int  ptv_demux_dispatch(DemuxArgs *d, AVPacket *pkt);
void ptv_rsync_post_edit(DemuxArgs *d, int s, int64_t delta_us);
void ptv_vwait_rebase(DemuxArgs *d, int64_t from_us, int64_t old_end_us, int64_t open_wc, int64_t open_pos,
                      int64_t open_vn, int64_t dpo);
int  ptv_tl_settling(DemuxArgs *d);
int  ptv_tl_muted(DemuxArgs *d, int si);   /* 2.2.1 T-480: the stream is off the program clock, its packets not sent */
extern int64_t g_gap_min_us;
int ptv_slot_acquire(struct Input *in, int idx);   /* 2.0.2 T-386 */
/* ptvencoder_mv.c */
void *compositor_thread(void *arg);
/* ptvencoder_legend.c */
void ptv_print_log_legend(void);
/* 1.0.1-pre16 shared stats-line builders (single-input master printer in ptvencoder_clock.c
 * + the mv compositor printer in ptvencoder_mv.c). Byte-identical extraction of the pre9
 * lipsync= / pre14 corr= builders; the only semantic change is the per-slot video term
 * (g_rsx.mv_ema/mv_wall/ev_us keyed by g_rsx.a_in[ki] — identity 0 on single input). force_idx=1 (mv)
 * always prints the aK: prefix; 0 keeps the pre9 n_a>1 rule (single-input token-identical).
 * Both write "" when the field is absent. */
void ptv_stats_lipsync(char *buf, size_t size, int64_t now_us, int force_idx);
void ptv_stats_lipsync_in(char *buf, size_t size, int64_t now_us, int in);
int64_t ptv_rsx_dm_us(int in, int k, int64_t now_us);
void ptv_stats_corr(char *buf, size_t size, int force_idx);
void ptv_stats_conv(char *buf, size_t size, int64_t now_us, int force_idx);
/* 1.0.1-pre17: the pre14 stale-track corrector watchdog, shared by both cadence owners —
 * the single-input master rung (ptvencoder_clock.c) and the mv compositor (the passthrough
 * rung loop returns before the master block, so mv needed its own call site). Callers
 * rate-limit (~1s). Body unchanged from pre14 (CAS to DISARMED + silent disarm_req). */
void rscorr_stale_watchdog(int64_t now);
/* ptvencoder.c */
void vring_put(VOutRing *r, int64_t src_us, int64_t out_us);
int vring_shown(VOutRing *r, int64_t c_us, int64_t *out_us, int64_t *gap_us, int64_t *pic_us);
int vring_lookup(VOutRing *r, int64_t want_src, int64_t out_hint, int64_t *out_v, int64_t *matched_src);   /* out_hint: AV_NOPTS_VALUE = none (T-486) */

#endif /* FFTOOLS_PTVENCODER_H */
