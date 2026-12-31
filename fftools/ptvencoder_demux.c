#include <unistd.h>   /* _exit() — 2.0.0-pre5 reshaped-source exit, the pre26 wedge-free fatal path */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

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

#include "ptvencoder.h"

int64_t g_gap_min_us = 700000;            /* min wall-absence (us) to call a forward audio jump a real GAP when video did not also cross (internalized 0.9.18.7; was PTV_GAP_MIN_MS) */
/* 2.3 T-543: the first audio track bound to a source stream (a declared track may be a placeholder: no stream yet), -1 */
static int first_bound_audio(const DemuxArgs *d)
{
    int j;
    for (j = 0; j < d->n_audio; j++)
        if (d->astream[j] >= 0)
            return d->astream[j];
    return -1;
}

static int64_t g_dukf_escape_us = 5000000;   /* force-resume if no IDR within this (internalized 0.9.18.7; was PTV_DUKF_ESCAPE_MS) */
/* v0.9.5 phase-2a — LONG-BASELINE rate. The guard (below) only CAPS a fooled estimate; the actual cure
 * is to make the estimate ACCURATE so house_skew never accumulates. The 3s sub-window aliases bursty
 * delivery (→ ±1000ppm noise the EMA walks). A longer window averages the bursts out → the recovered
 * rate ≈ the true source rate → the house clock matches the source → house_skew stays ~0. Env-tunable;
 * DEFAULTS = the old 3s/shift-6 path (byte-identical) so this only engages if the (internalized 0.9.18.7) window constant is
 * raised (the sandbox A/B turns it on; promote the default once validated). The slew clamp scales with
 * the window so the ppm/s slew rate is preserved. */
static int64_t         g_gl_window_us  = 3000000;    /* internalized 0.9.18.7 (was PTV_GENLOCK_WINDOW_MS): 3000ms */
static int             g_gl_ema_shift  = 6;          /* internalized 0.9.18.7 (was PTV_GENLOCK_EMA_SHIFT): 6 (α≈1/64) */
static int64_t         g_gl_max_q20    = 314;        /* internalized 0.9.18.7 (was PTV_GENLOCK_MAX_PPM): 300ppm (≈314 in Q20) */
static int64_t         g_gl_reject_q20 = 734;        /* internalized 0.9.18.7 (was PTV_GENLOCK_REJECT_PPM): 700ppm (≈734 in Q20). KEEP ≥ 2×MAX:
                                                      * the reject is RELATIVE to the (bounded) estimate, so the band must span
                                                      * the full ±MAX envelope twice — else `ema` pinned at one bound could
                                                      * reject the windows pulling it to the opposite bound (a stuck zone). */
static int demux_send(AVThreadMessageQueue *q, AVPacket *pkt, int drop, int64_t *drops)
{
    int ret = av_thread_message_queue_send(q, &pkt, drop ? AV_THREAD_MESSAGE_NONBLOCK : 0);
    if (drop && ret == AVERROR(EAGAIN)) {   /* full -> drop */
        av_packet_free(&pkt);
        (*drops)++;
        return 0;
    }
    if (ret < 0)
        av_packet_free(&pkt);               /* queue closed */
    return ret;
}

/* Shift a SCTE-35 splice_info_section's pts_adjustment by offset_us (the same
 * offset demux_pass applies to the packet timestamps), so the wire
 * effective_splice_time = (splice_time + pts_adjustment) mod 2^33 rides the
 * house clock and a downstream splicer matches it against our output video PTS.
 * The muxer (mpegtsenc) writes the section verbatim, assuming this rebase ran. */
static void scte35_rebase_pts_adjustment(AVPacket *pkt, int64_t offset_us)
{
    const uint8_t *buf;
    uint8_t *wbuf;
    int len, section_length, ret;
    int64_t old_pts_adjustment, new_pts_adjustment, offset_90k;
    uint32_t crc;

    if (!offset_us || !pkt->data || pkt->size < 17)
        return; /* need at least header + 4-byte CRC */

    buf = pkt->data;
    len = pkt->size;

    if (buf[0] != 0xFC)         /* table_id must be splice_info_section */
        return;

    section_length = ((buf[1] & 0x0F) << 8) | buf[2];
    if (section_length + 3 > len)
        return;

    /* Read 33-bit pts_adjustment: byte 4 bit 0 (MSB) + bytes 5-8 (BE32). */
    old_pts_adjustment = ((int64_t)(buf[4] & 0x01) << 32) |
                         ((int64_t)buf[5] << 24) |
                         ((int64_t)buf[6] << 16) |
                         ((int64_t)buf[7] << 8)  |
                         buf[8];

    offset_90k = av_rescale(offset_us, 90000, AV_TIME_BASE);
    new_pts_adjustment = (old_pts_adjustment + offset_90k) & 0x1FFFFFFFFLL;

    ret = av_packet_make_writable(pkt);
    if (ret < 0)
        return;
    wbuf = pkt->data;

    /* Write 33-bit pts_adjustment back; preserve byte 4's top 7 bits
     * (encrypted_packet flag + encryption_algorithm). */
    wbuf[4] = (wbuf[4] & 0xFE) | ((new_pts_adjustment >> 32) & 0x01);
    wbuf[5] = (new_pts_adjustment >> 24) & 0xFF;
    wbuf[6] = (new_pts_adjustment >> 16) & 0xFF;
    wbuf[7] = (new_pts_adjustment >>  8) & 0xFF;
    wbuf[8] =  new_pts_adjustment        & 0xFF;

    /* Recompute the trailing CRC32 over the whole section. */
    crc = av_bswap32(av_crc(av_crc_get_table(AV_CRC_32_IEEE), -1,
                            wbuf, len - 4));
    wbuf[len - 4] = (crc >> 24) & 0xFF;
    wbuf[len - 3] = (crc >> 16) & 0xFF;
    wbuf[len - 2] = (crc >>  8) & 0xFF;
    wbuf[len - 1] =  crc        & 0xFF;

    av_log(NULL, AV_LOG_DEBUG,
           "ptvencoder: SCTE-35 pts_adjustment %"PRId64" -> %"PRId64" (%+.3fs)\n",
           old_pts_adjustment, new_pts_adjustment, (double)offset_90k / 90000.0);
}

/* demux_dispatch routes a post-unwrap packet to its queue; the timeline releases through it (ptv_demux_dispatch). */
static int demux_dispatch(DemuxArgs *d, AVPacket *out);

/* 1.0.1-pre9 residual-sensor label-edit ledger (PASSIVE — see RsyncSense in ptvencoder.h):
 * post every NON-WRAP label edit the demux makes to stream `s` (µs, the amount ADDED to the
 * stream's labels). Callers: the discontinuity self-rebase (−adj), the LAYERA flush persist
 * (+applied_offset), the pre5 retro-correct (+corr). Pure 2^33 wraps are deliberately NOT
 * posted (always genuine + shared; posting them would spike R by the wrap period during every
 * A-before-V wrap straddle). Demux thread only; published to g_rsx (pre16: EVERY input —
 * video keyed by this input's slot, audio by the GLOBAL track index) so the sensor's R sees
 * per-stream-UNEQUAL edits (the wrong-glue bake class) while shared edits cancel, per slot,
 * independently of every other slot. Ledger + publish are reporting-only — no control path
 * reads them. */
static void rsync_post_edit(DemuxArgs *d, int s, int64_t delta_us)
{
    int j;
    if (!g_rsync_sense || !d->edit_us || s < 0 || s >= (int)d->ifmt->nb_streams)
        return;
    d->edit_us[s] += delta_us;
    if (s == d->vstream) {
        if (d->rsync_slot >= 0 && d->rsync_slot < PTV_MAX_INPUT)
            atomic_store_explicit(&g_rsx.ev_us[d->rsync_slot], d->edit_us[s], memory_order_relaxed);
    } else
        /* pre16 latent-bug fix: key by the GLOBAL track index d->aglobal[j], not the
         * demux-LOCAL j (identity on single input; on mv input 1's first track would have
         * posted into ea_us[0] and corrupted another slot's reading). */
        for (j = 0; j < d->n_audio && j < PTV_MAX_AUDIO; j++)
            if (d->astream[j] == s &&
                d->aglobal[j] >= 0 && d->aglobal[j] < PTV_MAX_AUDIO)
                atomic_store_explicit(&g_rsx.ea_us[d->aglobal[j]], d->edit_us[s], memory_order_relaxed);
}

/* One silent frame of a copied AC-3 / E-AC-3 stream at ts (in_tb), routed like a real copy (delivery gate or mux_q).
 * Caller holds pass_lock and keeps ts above ps->last_dts. */
static void copy_emit_sil(DemuxArgs *d, PassStream *ps, int64_t ts)
{
    int64_t dropped = 0;
    int i;
    for (i = 0; i < d->n_out; i++) {
        AVPacket *c = av_packet_clone(ps->sil);
        if (!c) continue;
        c->pts = c->dts = ts;
        c->stream_index = ps->ost[i]->index;
        if (d->gate[i])
            dlv_enqueue(d->gate[i], c, av_rescale_q(ts, ps->in_tb, AV_TIME_BASE_Q), 0);
        else
            demux_send(d->mux_q[i], c, d->drop, &dropped);
    }
    ps->last_dts = ts;
}

/* Copy-passthrough: route an input packet we don't transcode (extra audio, DVB
 * subtitle, data/SCTE-35) straight to the muxer, rebased onto the same h0 house
 * timeline the encoded streams use so everything stays in sync. Packets that
 * precede the anchor are dropped (exactly like audio_push). */
/* 2.1 T-409: vwait_drain() releases dense copies with pass_lock already held (its callers take it) — demux_pass_one() then
 * must not take it again (non-recursive: the master deadlocked on the first picture). Per thread: the demux thread and
 * the master both drain the queue. */
static _Thread_local int t_pass_held;
static void pass_lock_take(DemuxArgs *d) { if (!t_pass_held) pthread_mutex_lock(&d->pass_lock); }
static void pass_lock_give(DemuxArgs *d) { if (!t_pass_held) pthread_mutex_unlock(&d->pass_lock); }

static int demux_pass_one(DemuxArgs *d, AVPacket *out, int64_t vm_out_us)
{
    int pi, i;
    for (pi = 0; pi < d->n_pass; pi++) {
        int64_t h0, h0_tb, ref, hs_used = 0;
        if (out->stream_index != d->pass[pi].in_index)
            continue;
        pthread_mutex_lock(d->h0_lock); h0 = *d->h0; pthread_mutex_unlock(d->h0_lock);
        if (h0 == AV_NOPTS_VALUE) { av_packet_free(&out); return 0; }  /* video not anchored yet */
        h0_tb = av_rescale_q(h0, AV_TIME_BASE_Q, d->pass[pi].in_tb);
        /* Ride the house clock: subtract h0, then ADD the video's house-vs-content
         * skew so copied streams (AC-3, subs, data) stay aligned with the dup-shifted
         * video instead of source-locked. Copied audio can't be resampled, so this is
         * a step (the skew grows in ~40ms tick increments) -> a small periodic A/V hop
         * on dense audio; sparse subs/data ride it invisibly. (Smooth would need rate-
         * discipline so dups -> 0; see option 2.) */
        if (d->single && !d->mv_vring) {
            /* 2.3 v2: one program map — out = (S - h0) + D(S), D read at the packet's own label (never the value at
             * the call: a parked packet takes the same stamp it would have taken at the read). A packet without a time
             * takes the newest D. A SCTE-35 cue placed before the output's start was never on the output: dropped
             * (2.3.0-pre4 T-584: placed, not labelled — after a step back further than the channel has run every label
             * lies before the anchor and D puts it on the output; the label test dropped every cue from then on) */
            int64_t ts  = out->dts != AV_NOPTS_VALUE ? out->dts : out->pts;
            int64_t lbl = ts != AV_NOPTS_VALUE ? av_rescale_q(ts, d->pass[pi].in_tb, AV_TIME_BASE_Q) : AV_NOPTS_VALUE;
            int first = 0;
            hs_used = ptv_pmap_us(lbl);
            if (g_standby_start && d->pass[pi].gated && lbl != AV_NOPTS_VALUE) {
                pass_lock_take(d);                   /* the master's silence writes them */
                first = d->pass[pi].start_fill || d->pass[pi].last_dts == AV_NOPTS_VALUE;
                pass_lock_give(d);
            }
            if (first &&
                lbl < atomic_load_explicit(&g_join_src_us, memory_order_acquire)) {   /* T-554: never over the bars */
                av_packet_free(&out);
                return 0;
            }
            if (d->pass[pi].is_scte && lbl != AV_NOPTS_VALUE && lbl - h0 + hs_used < 0) { av_packet_free(&out); return 0; }
            h0_tb -= av_rescale_q(hs_used, AV_TIME_BASE_Q, d->pass[pi].in_tb);
        } else if (d->house_skew) { /* the mosaic: WUCR-corrected: AVLOCK kept (copied streams ride house_skew so they stay matched to the dup-lagged video); ρ bounds house_skew so the dup-hop stays small */
            hs_used = *d->house_skew;
            h0_tb -= av_rescale_q(hs_used, AV_TIME_BASE_Q, d->pass[pi].in_tb);
        }
        if (vm_out_us != AV_NOPTS_VALUE) {
            /* 2.0.0 T-100: stamped where the video put this content (the video's record), not h0/house_skew */
            int64_t ts = out->dts != AV_NOPTS_VALUE ? out->dts : out->pts;
            h0_tb = -av_rescale_q(vm_out_us - av_rescale_q(ts, d->pass[pi].in_tb, AV_TIME_BASE_Q),
                                  AV_TIME_BASE_Q, d->pass[pi].in_tb);   /* the net offset, as the old path's -h0_tb */
        }
        if (out->pts != AV_NOPTS_VALUE) out->pts -= h0_tb;
        if (out->dts != AV_NOPTS_VALUE) out->dts -= h0_tb;
        ref = out->dts != AV_NOPTS_VALUE ? out->dts : out->pts;
        if (ref != AV_NOPTS_VALUE && ref < 0) { av_packet_free(&out); return 0; }  /* precedes anchor */
        /* SCTE-35: rebase the in-section pts_adjustment by the SAME net offset applied to this packet's
         * pts/dts so effective_splice_time = (splice_time + pts_adjustment) rides the OUTPUT timeline and a
         * downstream splicer matches it to the output video PTS. That net offset is (prog_off − h0): −h0_tb
         * here in demux_pass, PLUS the program-level discontinuity offset prog_off already added to this
         * DATA packet's container ts in demux_unwrap (P2 §7.1). Without the prog_off term the marker would
         * arrive at the right container time but point at the WRONG content PTS after an ad-break jump (the
         * 33-bit wrap is handled by the function's mod-2^33). */
        if (d->pass[pi].is_scte) {   /* pre20: not d->ifmt — vwait_drain reaches here from the master thread */
            int64_t adj_us = -av_rescale_q(h0_tb, d->pass[pi].in_tb, AV_TIME_BASE_Q);
            if (g_discont && g_prog_off)
                adj_us += av_rescale_q(vm_out_us != AV_NOPTS_VALUE ? d->vm_po : d->prog_off, d->pass[pi].in_tb, AV_TIME_BASE_Q);
            scte35_rebase_pts_adjustment(out, adj_us);
        }
        /* Monotonic-DTS guard for the copy path (final, after the SCTE rebase). The
         * house-skew rebase above (and source quirks / wrap edges) can nudge a copied
         * stream's dts backward between packets; the mpegts muxer rejects a backward
         * dts with EINVAL and the rung dies — this froze channels under the 50fps
         * field-rate dup-storm, and a rare dup-induced skew dip could trip it even at
         * the right rate. Clamp strictly increasing per copied stream, shifting pts by
         * the same amount so pts>=dts still holds. (On-wire SCTE-35 splice timing rides
         * pts_adjustment, not container dts, so a sub-ms nudge is invisible there.) */
        if (d->pass[pi].sil)                 /* 2.0.0-pre6 D17: the master's AC-3 fill shares this state */
            pass_lock_take(d);
        if (d->pass[pi].sil && out->dts != AV_NOPTS_VALUE) {
            PassStream *ps = &d->pass[pi];
            int64_t exp = ps->real_end;              /* where this track's next frame belongs */
            int64_t maxgap = 3000000;
            if (ps->start_fill && ps->fill_end != AV_NOPTS_VALUE && out->dts > ps->fill_end &&
                out->dts - ps->fill_end <= av_rescale_q(60000000, AV_TIME_BASE_Q, ps->in_tb)) {
                /* 2.0.0-pre9.6: the first real packet of a track absent since the start comes in ahead of the video
                 * output position the start fill follows (a start-up backlog: 6.5 s on the T-084 media) — the gap up
                 * to it is still the start fill's, bridge it. 2.4.1 T-703: with whole frames that end before it (was: up
                 * to half a frame past it — the packet was then dropped below, the next one bridged again, for 2 s) */
                int64_t cur = ps->fill_end;
                for (; cur + ps->sil_dur <= out->dts; cur += ps->sil_dur)
                    copy_emit_sil(d, ps, cur);
                ps->fill_end = cur;
            }
            if (ps->fill_end != AV_NOPTS_VALUE) {
                /* hand-back: real packets below the end of the replayed silence are dropped (a sub-frame gap
                 * is left), never re-stamped — bounded to 2 s of drops */
                if (out->dts < ps->fill_end &&
                    (int64_t)ps->drop_n * ps->sil_dur < av_rescale_q(2000000, AV_TIME_BASE_Q, ps->in_tb)) {
                    ps->drop_n++;
                    pass_lock_give(d);
                    av_packet_free(&out);
                    return 0;
                }
                if (ps->fill_n * ps->sil_dur >= av_rescale_q(3000000, AV_TIME_BASE_Q, ps->in_tb))
                    av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] copy #%d (%s) hold fill ended: %d silent frames, "
                           "%d real packets dropped at hand-back\n", ps->in_index,
                           ps->cname,
                           ps->fill_n, ps->drop_n);
                exp = ps->fill_end;
                maxgap = 60000000;       /* 2.4.2 T-722: the silence reaches the first real frame, as for a start fill (a
                                          * return after an outage: 2.9 s, over 3 s when the output ran slower before it) */
                ps->fill_end = AV_NOPTS_VALUE;
                ps->fill_n = ps->drop_n = 0;
                if (pi < PTV_MAX_PASS)
                    atomic_store_explicit(&g_cfill_us[pi], 0, memory_order_relaxed);
            }
            /* 2.0.0-pre9.4 (T-083): the copied track stays continuous through damage. A real frame up to 1 s
             * BEHIND where the track already is (the overlap a damaged PES leaves: the parser cut frames from
             * corrupt data and ran ahead) is dropped — the transcoded track's pre9.3 rule; it used to be bumped
             * 1 tick past the previous one, stacking frames on one instant. A frame up to 3 s AHEAD (frames lost
             * or corrupt-discarded, or a house_skew dup step; up to 60 s ahead after a fill) gets the gap filled with
             * silent frames first — nothing real is ever dropped for it. Longer gaps: the hold fill / copy_gap_watch. Both windows widen
             * by the house_skew change since the last real frame: the copy rides it, so a house_skew drop (the
             * video leapt over content: 1.08 s → 0 measured under loss) is an overlap of exactly the content the
             * video skipped, and a rise is time the video spent repeating frames. */
            if (g_copy_gapfill && exp != AV_NOPTS_VALUE) {
                int64_t gap = out->dts - exp, half = ps->sil_dur / 2, now = av_gettime_relative();
                int64_t hsd = av_rescale_q(hs_used - ps->hs_real, AV_TIME_BASE_Q, ps->in_tb);
                /* ... and a frame more than half a frame behind what is already on the wire (last_dts: real or
                 * silent), up to 5 s: the monotonic guard below would stack it on one instant (Cinestar 50 % loss:
                 * a parked run released behind the fill — 127 frames on one pts) */
                int64_t wire_behind = ps->last_dts != AV_NOPTS_VALUE ? ps->last_dts + ps->sil_dur - out->dts : 0;
                if ((gap <= -half && gap >= -av_rescale_q(1000000, AV_TIME_BASE_Q, ps->in_tb) + FFMIN(hsd, 0)) ||
                    (wire_behind > half && wire_behind <= av_rescale_q(5000000, AV_TIME_BASE_Q, ps->in_tb))) {
                    ps->ovl_n++;
                    pass_lock_give(d);
                    av_packet_free(&out);
                    return 0;
                }
                if (gap > half && gap <= av_rescale_q(maxgap, AV_TIME_BASE_Q, ps->in_tb) + FFMAX(hsd, 0)) {
                    int64_t cur = exp;
                    if (ps->last_dts != AV_NOPTS_VALUE && cur < ps->last_dts + ps->sil_dur)
                        cur = ps->last_dts + ps->sil_dur;   /* after the frame on the wire (2.0.0-pre9.4) */
                    for (; cur + half < out->dts; cur += ps->sil_dur, ps->gap_n++)
                        copy_emit_sil(d, ps, cur);
                }
                if ((ps->gap_n || ps->ovl_n) && now - ps->dmg_log_wc >= 10000000) {
                    av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] copy #%d (%s) kept continuous: %d silent frames put into "
                           "gaps, %d overlapping frames dropped (PTV_NO_COPY_GAPFILL=1 disables)\n", ps->in_index,
                           ps->cname, ps->gap_n, ps->ovl_n);
                    ps->gap_n = ps->ovl_n = 0;
                    ps->dmg_log_wc = now;
                }
            }
            ps->arr_wc   = av_gettime_relative();
            ps->real_end = out->dts + (out->duration > 0 ? out->duration : ps->sil_dur);
            ps->start_fill = 0;
            ps->hs_real  = hs_used;
            ps->dup_real = atomic_load_explicit(&g_dup_out_us, memory_order_relaxed);
        }
        if (out->dts != AV_NOPTS_VALUE) {
            if (d->pass[pi].last_dts != AV_NOPTS_VALUE && vm_out_us != AV_NOPTS_VALUE && !d->pass[pi].is_scte &&
                out->dts < d->pass[pi].last_dts - av_rescale_q(1000, AV_TIME_BASE_Q, d->pass[pi].in_tb)) {
                /* SCTE-35 is always sent (T-335: two cues released on the same frame shared its stamp). T-687: nor is a
                 * packet on the same picture as the last one late (a subtitle and its clear): just behind it, below */
                d->vm_late++;                    /* 2.0.0 T-100: stamped behind what is on the wire: its moment passed */
                if (d->pass[pi].sil)
                    pass_lock_give(d);
                av_packet_free(&out);
                return 0;
            }
            if (d->pass[pi].last_dts != AV_NOPTS_VALUE && out->dts <= d->pass[pi].last_dts) {
                int64_t bump = d->pass[pi].last_dts + 1 - out->dts;
                out->dts += bump;
                if (out->pts != AV_NOPTS_VALUE) out->pts += bump;
            }
            d->pass[pi].last_dts = out->dts;
        }
        out->pos = -1;
        d->ppkt++;
        for (i = 0; i < d->n_out; i++) {            /* fan the copy out to every muxer */
            AVPacket *c = av_packet_clone(out);
            if (!c) continue;
            c->stream_index = d->pass[pi].ost[i]->index;   /* ts already rebased onto h0 */
            if (d->pass[pi].gated && d->gate[i] && (c->dts != AV_NOPTS_VALUE || c->pts != AV_NOPTS_VALUE)) {
                /* §7.5a: dense copied AC-3/MP2 → hold for the video front. block=0: the shared demux
                 * thread must never stall the whole input (preserves copy's drop-on-full for net). */
                int64_t ts = c->dts != AV_NOPTS_VALUE ? c->dts : c->pts;
                dlv_enqueue(d->gate[i], c, av_rescale_q(ts, d->pass[pi].in_tb, AV_TIME_BASE_Q), 0);
            } else
                demux_send(d->mux_q[i], c, d->drop, &d->pdrop);   /* sparse subs/data/SCTE-35 bypass */
        }
        if (d->pass[pi].sil)
            pass_lock_give(d);
        av_packet_free(&out);
        return 0;
    }
    av_packet_free(&out);
    return 0;
}

/* 2.3 v2: stamp the parked runs (single input only). The stamp is a function of the label alone (the program map), so
 * a park only waits for the anchor: released as soon as h0 exists, in arrival order; force = the park is full */
static void park_drain(DemuxArgs *d, int force)
{
    int pi, j;
    for (pi = 0; pi < d->n_pass; pi++) {
        PassStream *ps = &d->pass[pi];
        int64_t h0;
        if (!ps->npark)
            continue;
        pthread_mutex_lock(d->h0_lock); h0 = *d->h0; pthread_mutex_unlock(d->h0_lock);
        if (!force && h0 == AV_NOPTS_VALUE)
            continue;
        for (j = 0; j < ps->npark; j++)
            demux_pass_one(d, ps->park[j], AV_NOPTS_VALUE);
        ps->npark = 0;
    }
}

/* Copy fan-out. */
/* 2.0.0 T-100: release the sparse copies the video has shown, in arrival order per stream, stamped where the video
 * put their content. Called under pass_lock, by the demux thread on every packet and by the master output thread on
 * every fresh frame (the demux thread sleeps in the read during an outage). A subtitle / data packet whose content was
 * never shown (skipped, erased, lost in the outage) or whose moment on the output passed more than 1 s ago is dropped:
 * shown now it would sit off its picture. SCTE-35 is always sent (its splice point lies ahead). force = the queue is
 * full: what the video has not reached yet takes the old stamp. */
/* where the video showed content c_us: the single-input record, or (2.0.0 T-342) this multiview slot's own ring. 2.3 v2:
 * only the sparse copies wait here on a single input (subtitles, teletext, SCTE-35: they belong to a picture, and the
 * frame sync moves D at the picture — a slip, a resync — after their read); the dense copies ride the program map */
static int copy_shown(DemuxArgs *d, int64_t c_us, int64_t *out_us, int64_t *gap_us, int sub)
{
    return d->mv_vring ? vring_shown(d->mv_vring, c_us, out_us, gap_us, sub ? out_us : NULL) : ptv_vmap_lookup(c_us, out_us, gap_us);
}

static void vwait_drain(DemuxArgs *d, int force)
{
    int pi;
    t_pass_held = 1;                   /* every caller holds pass_lock */
    int64_t now = av_gettime_relative(), pos = atomic_load_explicit(&g_house_out_us, memory_order_relaxed);
    for (pi = 0; pi < d->n_pass; pi++) {
        PassStream *ps = &d->pass[pi];
        int scte = ps->is_scte;   /* pre20: never d->ifmt here — the master thread calls this during a LOST reopen */
        int k = 0;
        while (k < ps->nvwait) {
            AVPacket *p = ps->vwait[k];
            int64_t ts = p->dts != AV_NOPTS_VALUE ? p->dts : p->pts, o = AV_NOPTS_VALUE, gap = 0;
            int r = ts == AV_NOPTS_VALUE ? -1 : copy_shown(d, av_rescale_q(ts, ps->in_tb, AV_TIME_BASE_Q), &o, &gap, !scte && !ps->gated);
            if (r == 0 && !force && !scte && !d->mv_vring && !ps->gated) {
                /* 2.0.0 T-378: a copy stamped far past the newest video the demux has READ is a corrupt timestamp — one
                 * bit-flipped DVB sub PTS (+1491 s, rich50b bitflip) waited for content that never came, and every
                 * subtitle behind it waited too. A real copy is muxed with its video (a few seconds either way). Dropped */
                if (d->vread_set && av_rescale_q(ts, ps->in_tb, AV_TIME_BASE_Q) > d->vread_us + 10000000) {
                    if (now - d->vm_far_wc >= 60000000) {
                        d->vm_far_wc = now;
                        av_log(NULL, AV_LOG_WARNING, "[PTV-VMAP] a copied packet stamped %.1f s past the newest video "
                               "read — a corrupt timestamp, dropped (it would hold the stream's later packets)\n",
                               (av_rescale_q(ts, ps->in_tb, AV_TIME_BASE_Q) - d->vread_us) / 1e6);
                    }
                    av_packet_free(&p);
                    d->vm_late++;
                    k++;
                    continue;
                }
            }
            if (r == 0 && scte && !force && d->vread_set &&
                av_rescale_q(ts, ps->in_tb, AV_TIME_BASE_Q) > d->vread_us + 10000000) {
                /* 2.2.0-rc5 T-453: a cue labelled far past the newest video read waits for content that will never be
                 * shown — mislabelled at a timeline event (rc3: moved by a -41523 s step; rc4: a new-content cue left on
                 * the old offset at a +45643 s jump). It headed the queue for good, every later cue waited behind it, and
                 * a full queue chained them all behind its label: no SCTE-35 on air until a restart. A cue's own time is
                 * the PCR it was read at, never ahead of the video read: it takes the newest video read and waits on it */
                int64_t lbl = av_rescale_q(ts, ps->in_tb, AV_TIME_BASE_Q);
                av_log(NULL, AV_LOG_WARNING, "[PTV-VMAP] a SCTE-35 cue labelled %.1f s past the newest video read — "
                       "relabelled to the video read\n", (lbl - d->vread_us) / 1e6);
                p->pts = p->dts = av_rescale_q(d->vread_us, AV_TIME_BASE_Q, ps->in_tb);
                ps->vwait_po[k] = d->prog_off;
                continue;                       /* evaluated again with the new label */
            }
            if (r == 0 && scte && !force && now - ps->vwait_wc[k] >= 60000000)
                r = -1;                         /* 2.2.0-rc5 T-453: not shown in 60 s (a burst leads by < 30 s): placed
                                                 * with the video's offset (T-335 below), never left heading the queue */
            if (r == 0 && !force && !(ps->gated && now - ps->vwait_wc[k] >= 1500000))
                break;                          /* its content is not on the output yet */
            if (ps->gated && r != 1) {
                /* a dense copy is never dropped for timing: not shown within 1.5 s (a video-only outage, a dead video
                 * PID) or older than the record — stamped the old way (house_skew), the track stays continuous */
                demux_pass_one(d, p, AV_NOPTS_VALUE);
                d->vm_fb++;
                k++;
                continue;
            }
            if (r < 0 && scte && !force && ts != AV_NOPTS_VALUE) {
                /* 2.0.0 T-316: copies now wait from before the anchor (a start-up burst); a cue whose content precedes
                 * the start was never on the output — dropped, as it was when it arrived before the anchor */
                int64_t h0;
                pthread_mutex_lock(d->h0_lock); h0 = *d->h0; pthread_mutex_unlock(d->h0_lock);
                int64_t lbl = av_rescale_q(ts, ps->in_tb, AV_TIME_BASE_Q);
                /* 2.3.0-pre4 T-584: placed before the start (the program map: label - h0 + D), not labelled before it */
                if (h0 != AV_NOPTS_VALUE && lbl - h0 + ptv_pmap_us(lbl) < 0) {
                    av_packet_free(&p);
                    d->vm_late++;
                    k++;
                    continue;
                }
            }
            if (r < 0 && scte && !force) {
                /* 2.0.0 T-335: a cue with no usable time of its own (the PCR rides the video PID: none while only the
                 * video is gone, or a stale one) took the read-time stamp, +8.96 s off its splice picture at a
                 * video-only outage's return. Its splice point lies ahead: it goes out with the offset the video runs
                 * on once it is back, up to 12 s (the output delay pin), then the old way */
                int64_t ns, no;
                if (!d->mv_vring && ptv_vmap_newest(ps->vwait_wc[k], &ns, &no)) {
                    p->pts = p->dts = av_rescale_q(ns, AV_TIME_BASE_Q, ps->in_tb);
                    d->vm_po = d->prog_off;     /* the video's content is unwrapped with the current prog_off */
                    demux_pass_one(d, p, no);
                    d->vm_ok++;
                    k++;
                    continue;
                }
                if (now - ps->vwait_wc[k] < 12000000)
                    break;
            }
            if (r == 1 && ps->gated && gap > 1000000) {
                demux_pass_one(d, p, AV_NOPTS_VALUE);   /* sound the video did not show as content (its own outage):
                                                         * kept, stamped the old way */
                d->vm_fb++;
            } else if (r == 1 && !scte && !ps->gated && (gap > 1000000 || o < pos - 1000000)) {
                av_packet_free(&p);
                d->vm_late++;
            } else if (r == 1) {
                d->vm_po = ps->vwait_po[k];     /* the prog_off this packet was unwrapped with */
                demux_pass_one(d, p, o);
                d->vm_ok++;
            } else if (r < 0 && !scte) {
                av_packet_free(&p);             /* older than anything the video still records */
                d->vm_late++;
            } else {
                demux_pass_one(d, p, AV_NOPTS_VALUE);
                d->vm_fb++;
            }
            k++;
        }
        if (k) {
            memmove(ps->vwait, ps->vwait + k, (ps->nvwait - k) * sizeof(*ps->vwait));
            memmove(ps->vwait_wc, ps->vwait_wc + k, (ps->nvwait - k) * sizeof(*ps->vwait_wc));
            memmove(ps->vwait_po, ps->vwait_po + k, (ps->nvwait - k) * sizeof(*ps->vwait_po));
            memmove(ps->vwait_vn, ps->vwait_vn + k, (ps->nvwait - k) * sizeof(*ps->vwait_vn));
            ps->nvwait -= k;
        }
    }
    t_pass_held = 0;
    if ((d->vm_late || d->vm_fb) && now - d->vm_log_wc >= 60000000) {
        av_log(NULL, AV_LOG_WARNING, "[PTV-VMAP] %s: %"PRId64" stamped where the video showed their content, "
               "%"PRId64" dropped (content never shown, or its moment had passed), %"PRId64" stamped the old way (queue "
               "full, or a dense copy not shown in time) — PTV_NO_VMAP=1 disables\n",
               "copies", d->vm_ok, d->vm_late, d->vm_fb);
        d->vm_ok = d->vm_late = d->vm_fb = 0;
        d->vm_log_wc = now;
    }
}

void ptv_copy_vwait(DemuxArgs *d)
{
    pthread_mutex_lock(&d->pass_lock);
    vwait_drain(d, 0);
    pthread_mutex_unlock(&d->pass_lock);
}

static int demux_pass(DemuxArgs *d, AVPacket *out)
{
    int pi;
    int pm = d->single && !d->mv_vring && !g_vmap;   /* PTV_NO_VMAP=1: sparse copies stamped at the read through the map */
    park_drain(d, 0);
    if (pm) {
        for (pi = 0; pi < d->n_pass; pi++) {
            PassStream *ps = &d->pass[pi];
            int64_t ts = out->dts != AV_NOPTS_VALUE ? out->dts : out->pts, lbl, h0;
            if (ps->gated || out->stream_index != ps->in_index)
                continue;
            lbl = ts != AV_NOPTS_VALUE ? av_rescale_q(ts, ps->in_tb, AV_TIME_BASE_Q) : AV_NOPTS_VALUE;
            if (lbl != AV_NOPTS_VALUE && d->vread_set && lbl > d->vread_us + 10000000) {
                int64_t now = av_gettime_relative();
                if (ps->is_scte) {
                    /* 2.2.0-rc5 T-453: a cue's own time is the PCR it was read at, never ahead of the video read */
                    av_log(NULL, AV_LOG_WARNING, "[PTV-VMAP] a SCTE-35 cue labelled %.1f s past the newest video read — "
                           "relabelled to the video read\n", (lbl - d->vread_us) / 1e6);
                    out->pts = out->dts = av_rescale_q(d->vread_us, AV_TIME_BASE_Q, ps->in_tb);
                } else {
                    /* 2.0.0 T-378: a corrupt timestamp (a real copy is muxed with its video, a few seconds either way) */
                    if (now - d->vm_far_wc >= 60000000) {
                        d->vm_far_wc = now;
                        av_log(NULL, AV_LOG_WARNING, "[PTV-VMAP] a copied packet stamped %.1f s past the newest video "
                               "read — a corrupt timestamp, dropped\n", (lbl - d->vread_us) / 1e6);
                    }
                    av_packet_free(&out);
                    return 0;
                }
            }
            /* 2.0.0 T-316: a start-up burst arrives before the first frame is decoded (h0) — kept until the anchor
             * exists (park_drain), then stamped through the map; content before the start is dropped there */
            pthread_mutex_lock(d->h0_lock); h0 = *d->h0; pthread_mutex_unlock(d->h0_lock);
            if (ps->npark || h0 == AV_NOPTS_VALUE) {
                if (ps->npark < PTV_PARK_MAX) {
                    ps->park[ps->npark++] = out;
                    return 0;
                }
                park_drain(d, 1);
            }
            break;
        }
    }
    if ((d->single || d->mv_vring) && g_vmap) {   /* 2.0.0 T-100 / T-342: sparse copies wait for the video (a multiview
                                                   * slot: its own cell) to show their content */
        pthread_mutex_lock(&d->pass_lock);
        vwait_drain(d, 0);
        for (pi = 0; pi < d->n_pass; pi++) {
            PassStream *ps = &d->pass[pi];
            /* 2.1 T-409: with the timeline the dense copies (AC-3 / MP2) wait too — the labels carry every kept hole
             * and erase, so house_skew at READ time is no longer the offset the video will show them with (a source
             * restart: +14 s while holding, -1.6 s after the rejoin map — the AC-3 landed behind its own hold fill and
             * was dropped for 15 s, gate sync_ac3_kill_return_20). See vwait_drain for their release rules */
            if ((ps->gated && (!d->mv_vring || !(ps->nvwait || ptv_tl_settling(d)))) || out->stream_index != ps->in_index)
                continue;                       /* 2.3 v2: a single input's dense copies ride the program map */
            /* 2.0.0 T-316: queued from before the anchor too. A bursty source delivers its first 6-10 s at once,
             * before the first frame is decoded (h0): every subtitle / cue of that burst was dropped here while its
             * video was buffered and shown (rich bursty_6: DVB sub 4-6, SCTE-35 5, DVB clear 3 lost). Waiting, they
             * go out on their pictures; content before the start is still dropped (the record never shows it). */
            if (ps->nvwait == PTV_VWAIT_MAX)
                vwait_drain(d, 1);
            if (d->ifmt->streams[ps->in_index]->codecpar->codec_id == AV_CODEC_ID_SCTE_35 &&
                out->dts != AV_NOPTS_VALUE && first_bound_audio(d) >= 0 &&   /* 2.3 T-543: track 0 may be a placeholder */
                d->wrap_last[first_bound_audio(d)] != AV_NOPTS_VALUE) {
                int ab = first_bound_audio(d);
                /* 2.0.0 T-345: a cue's time comes from the PCR, which rides the video PID: while only the video is gone
                 * it stays at the last PCR (every cue of a 20 s video outage read 30.700 s), so the cue was placed with
                 * the offset the video had before the outage — 2.07 s off its splice once the video came back on
                 * another one (rich sync_vnull_20, marker 50). More than 1 s behind the audio, which flows on: no
                 * time of its own — it waits for the video's offset like a cue without one (T-335) */
                const AVStream *as = d->ifmt->streams[ab];
                int64_t at = av_rescale_q(d->wrap_last[ab] + d->wrap_off[ab], as->time_base, AV_TIME_BASE_Q);
                if (av_rescale_q(out->dts, ps->in_tb, AV_TIME_BASE_Q) < at - 1000000)
                    out->dts = out->pts = AV_NOPTS_VALUE;
            }
            ps->vwait_wc[ps->nvwait] = av_gettime_relative();
            ps->vwait_po[ps->nvwait] = d->prog_off;
            ps->vwait_vn[ps->nvwait] = d->vunwrap_n;
            ps->vwait[ps->nvwait++]  = out;
            pthread_mutex_unlock(&d->pass_lock);
            return 0;
        }
        pthread_mutex_unlock(&d->pass_lock);
    }
    if (d->single && g_src_watch) {
        for (pi = 0; pi < d->n_pass; pi++) {
            PassStream *ps = &d->pass[pi];
            int unanchored, holding;
            if (!ps->gated || out->stream_index != ps->in_index)
                continue;
            /* 2.0.0-pre9.4 (T-083): also park while the video is not anchored yet — demux_pass_one drops a copy
             * that arrives before h0 exists, and h0 is set at the first DECODED frame, ~1 s of input later: the
             * copied AC-3 started 0.92 s after the video (the transcoded track has its ring). The drain releases
             * at the first fresh frame; demux_pass_one then keeps what is at or after the anchor. */
            pthread_mutex_lock(d->h0_lock);
            unanchored = *d->h0 == AV_NOPTS_VALUE;
            pthread_mutex_unlock(d->h0_lock);
            /* 2.0.0-pre9.4 (T-083): while the source HOLDS and this copy is being filled, a real packet is a fragment
             * that survived the damage (the video is dead): stamped now it rode the hold's house_skew — 108 s ahead of
             * the output at a 107 s hold (Cinestar 50 % loss); the track's timeline stayed there and every real frame
             * after the rejoin sat behind it (bumped, held by the delivery gate: AC-3 absent for good). The fill
             * covers its time: drop it (the transcoded track's rule, audio_feed). */
            holding = ptv_src_holding();
            if (holding) {
                pthread_mutex_lock(&d->pass_lock);
                holding = !(g_standby_start && ps->start_fill) &&   /* T-554: the join of a start on bars: real content */
                          ps->fill_end != AV_NOPTS_VALUE &&         /* ... and this copy is being filled */
                          /* 2.0.0 T-315: ... and the input has not come back as a BURST (a catch-up is real content) */
                          !ptv_rj_burst_since(ps->fill_cls_seq0);
                pthread_mutex_unlock(&d->pass_lock);
            }
            if (holding && !ps->npark) {
                av_packet_free(&out);
                return 0;
            }
            /* 2.3 v2: under the program map only the pre-anchor park is left (a resume is stamped at the read) */
            if (ps->npark || unanchored) {
                if (ps->npark < (g_standby_start ? PTV_PARK_SB : PTV_PARK_MAX)) {
                    ps->park[ps->npark++] = out;
                    return 0;
                }
                park_drain(d, 1);
            }
            break;
        }
    }
    return demux_pass_one(d, out, AV_NOPTS_VALUE);
}

/* a copy's number in the log: its input stream's; the saved layout's while it waits */
static int copy_no(const PassStream *ps)
{
    return ps->in_index < 0 && ps->want_type ? ps->want_idx : ps->in_index;
}

/* 2.0.0-pre6 (T-056 §5.1, D17), called by the master output thread while video repeats: a copied AC-3 /
 * E-AC-3 track whose PID has been silent 300 ms gets its pre-encoded silent frame, one per frame duration,
 * from the end of its last real packet up to that end + the output time on ticks whose content did not advance since
 * that packet was stamped (pre9.4; was the house_skew grown since — the same rule as the transcoded fill), so the silence
 * stays on the held video (never beyond the video front plus the lead it had). Routed like a real copy (delivery gate or mux_q). */
void ptv_copy_fill(DemuxArgs *d, int64_t now)
{
    int pi;

    pthread_mutex_lock(&d->pass_lock);
    for (pi = 0; pi < d->n_pass; pi++) {
        PassStream *ps = &d->pass[pi];
        int64_t target, cur;
        int n = 0;
        if (ps->sil && ps->real_end == AV_NOPTS_VALUE && ps->want_type && ps->in_index < 0 && ptv_standby()) {
            ps->real_end   = 0;                    /* T-554: a planned copy on the bars: silent from the output's start */
            ps->arr_wc     = now - 300000;
            ps->start_fill = 1;
            ps->dup_real   = 0;
        }
        if (!ps->sil || ps->real_end == AV_NOPTS_VALUE || now - ps->arr_wc < 300000)
            continue;
        /* 2.0.0-pre9.4 (T-083): the dup clock, not house_skew — see hold_fill_quantum() */
        target = ps->real_end + av_rescale_q(atomic_load_explicit(&g_dup_out_us, memory_order_relaxed) -
                                             ps->dup_real, AV_TIME_BASE_Q, ps->in_tb);
        cur    = ps->fill_end != AV_NOPTS_VALUE ? ps->fill_end : ps->real_end;
        if (ps->last_dts != AV_NOPTS_VALUE && cur < ps->last_dts + ps->sil_dur)
            cur = ps->last_dts + ps->sil_dur;   /* 2.0.0-pre9.4: after the frame on the wire, not 1 tick into it */
        while (cur + ps->sil_dur <= target && n < 100) {   /* at most 100 frames (~3 s) per call */
            copy_emit_sil(d, ps, cur);
            cur += ps->sil_dur;
            n++;
        }
        if (n) {
            if (!ps->fill_n) {   /* 2.0.0-pre8.5: the rejoin that ends this fill is the next classification */
                ps->fill_cls_seq0 = atomic_load_explicit(&g_rj_cls_seq, memory_order_acquire);
            }
            if (ps->fill_n * ps->sil_dur < av_rescale_q(3000000, AV_TIME_BASE_Q, ps->in_tb) &&
                (ps->fill_n + n) * ps->sil_dur >= av_rescale_q(3000000, AV_TIME_BASE_Q, ps->in_tb))
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] copy #%d (%s) hold fill: silent frames aligned to the "
                       "held video (PTV_NO_SRC_FILL=1 disables)\n", copy_no(ps),
                       ps->cname);
            ps->fill_n  += n;
            ps->fill_end = cur;
            atomic_store_explicit(&g_cfill_idx[pi], copy_no(ps), memory_order_relaxed);   /* 2.0.0-pre8: afill= */
            atomic_store_explicit(&g_cfill_us[pi], av_rescale_q((int64_t)ps->fill_n * ps->sil_dur, ps->in_tb,
                                                                AV_TIME_BASE_Q), memory_order_relaxed);
        }
    }
    pthread_mutex_unlock(&d->pass_lock);
}

/* 2.0.0-pre9.4 (T-083), demux thread on a video arrival: the source is delivering but a copied AC-3 / E-AC-3 PID has
 * delivered nothing usable (lost or corrupt-discarded) for 2 s of a gap-free video run — the transcoded NBS rule and
 * threshold (1-2 s interleave blips are normal). Silent frames follow the wall clock from the track's last real end,
 * 200 ms short of now so a resuming real frame meets the existing hand-back, which drops real frames below the fill.
 * A bursty source stalls every PID together, so it never fills here. Long holes only: shorter ones are filled when
 * the next real frame arrives (demux_pass_one). */
static void copy_gap_watch(DemuxArgs *d, int64_t now)
{
    int pi;
    int64_t h0;
    pthread_mutex_lock(d->h0_lock); h0 = *d->h0; pthread_mutex_unlock(d->h0_lock);
    pthread_mutex_lock(&d->pass_lock);
    for (pi = 0; pi < d->n_pass; pi++) {
        PassStream *ps = &d->pass[pi];
        int64_t target, cur;
        int n = 0;
        /* 2.0.0-pre9.6 (T-084 rest / T-083): a copied track that has delivered NOTHING since the start (T-084: its
         * PID absent on a damaged source — 5 of 8 segments without audio, and the CDN-side segmenter could not even
         * read the stream's parameters) gets silent frames from the video's start, under the same 2 s rule; its
         * first real packet takes over through the existing hand-back. */
        if (ps->sil && ps->real_end == AV_NOPTS_VALUE && h0 != AV_NOPTS_VALUE) {
            if (!ps->absent_wc)
                ps->absent_wc = now;
            else if (now - ps->absent_wc >= 2000000) {
                ps->real_end   = 0;            /* output timeline: 0 = the video anchor */
                ps->arr_wc     = ps->absent_wc;
                ps->start_fill = 1;
                ps->hs_real  = 0;
                ps->dup_real = atomic_load_explicit(&g_dup_out_us, memory_order_relaxed);
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] copy #%d (%s) absent since the start — silent frames from the "
                       "video's start until its first packet\n", copy_no(ps),
                       ps->cname);
            }
        }
        /* 2.2.1 T-463: packets queued for the video (vwait: stamped where the video shows their content, ~ the cushion
         * after arrival) are no absence — measured from the last RELEASE, a joint clock step (window + keyframe wait +
         * cushion > the 1 s damaged rule) started a fill ~1 s ahead of the real stamps: every real AC-3 packet then
         * dropped at hand-back / as overlap and the fill restarted, for good (sync_ac3_vfirst: AC-3 dead 110 s; measured
         * dts - fill_end = -0.97 s steady, nvwait 34-52) */
        if (!ps->sil || ps->real_end == AV_NOPTS_VALUE || ps->nvwait ||
            now - FFMAX(ps->arr_wc, d->v_flow_since_us) < 1000000)
            continue;
        /* 2.0.1 T-099: 1 s while the input is DAMAGED (corrupt video, or a corrupt-discarded packet on a transcoded
         * track, within 5 s), the T-379 rule of the transcoded track; clean sources keep 2 s. Measured (Cinestar
         * capture, 10 % loss, VT prod graph): the copied AC-3 PID dark 1.28 s at the onset while the AAC (1 s rule)
         * was 0.47 s and the video 0.35 s. */
        if (now - FFMAX(ps->arr_wc, d->v_flow_since_us) < 2000000) {
            int64_t dw = atomic_load_explicit(&g_vcorrupt_wc, memory_order_relaxed);
            int k;
            for (k = 0; k < d->n_audio; k++)
                if (d->aglobal[k] >= 0 && d->aglobal[k] < PTV_MAX_AUDIO)
                    dw = FFMAX(dw, atomic_load_explicit(&g_adamage_wc[d->aglobal[k]], memory_order_relaxed));
            if (!dw || now - dw >= 5000000)
                continue;
        }
        target = ps->real_end + av_rescale_q(now - ps->arr_wc - 200000, AV_TIME_BASE_Q, ps->in_tb);
        if (ps->start_fill)   /* the output timeline, not the wall: a long start-up probe leaves a backlog that drains
                               * ahead of the wall (T-084 media: 7.4 s) — the video's output position, 200 ms short */
            target = av_rescale_q(atomic_load_explicit(&g_house_out_us, memory_order_relaxed) - 200000,
                                  AV_TIME_BASE_Q, ps->in_tb);
        cur    = ps->fill_end != AV_NOPTS_VALUE ? ps->fill_end : ps->real_end;
        if (ps->last_dts != AV_NOPTS_VALUE && cur < ps->last_dts + ps->sil_dur)
            cur = ps->last_dts + ps->sil_dur;   /* 2.0.0-pre9.4: after the frame on the wire, not 1 tick into it */
        for (; cur + ps->sil_dur <= target && n < 100; cur += ps->sil_dur, n++)
            copy_emit_sil(d, ps, cur);
        if (!n)
            continue;
        if (!ps->fill_n) {
            ps->fill_cls_seq0 = atomic_load_explicit(&g_rj_cls_seq, memory_order_acquire);
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] copy #%d (%s) gap fill: no usable packets for %.1f s while video "
                   "flows — silent frames (PTV_NO_COPY_GAPFILL=1 disables)\n", copy_no(ps),
                   ps->cname, (now - FFMAX(ps->arr_wc, d->v_flow_since_us)) / 1e6);
        }
        ps->fill_n  += n;
        ps->fill_end = cur;
        atomic_store_explicit(&g_cfill_idx[pi], copy_no(ps), memory_order_relaxed);
        atomic_store_explicit(&g_cfill_us[pi], av_rescale_q((int64_t)ps->fill_n * ps->sil_dur, ps->in_tb,
                                                            AV_TIME_BASE_Q), memory_order_relaxed);
    }
    pthread_mutex_unlock(&d->pass_lock);
}

/* 2.0.1 T-332: a video packet comes out of lavf two packets after its PES started (the PES completes when the next one
 * starts, the h264 parser then holds one frame more), so a subtitle / cue that follows a video PES in the mux is read
 * BEFORE that video packet. When that video packet moves prog_off (a source step absorbed on it), the copies read in
 * between were unwrapped with the old prog_off although they belong to the new timeline. Measured (rich2997b
 * sync_bstep, step at content 45 s): the stepped video PES starts at TS packet 59885; the DVB sub at 59913 and the
 * SCTE-35 cue next to it were read before it (and before the old-timeline frame at 59840) and took prog_off 10800
 * instead of 21600: both −120 ms on the output. The copies still waiting for their picture that were read since the
 * video packet before the previous one and lie after this PES in the mux take the step too (a section has no pos:
 * it is read at its own packet, inside that window). */
/* 2.1 T-409: a SCTE-35 cue's effective splice time (splice_time + pts_adjustment, 90 kHz, 33 bit) — time_signal and
 * program splice_insert with a specified time; -1 = none (immediate, component mode, cancel, malformed) */
static int64_t scte35_splice_90k(const AVPacket *p)
{
    const uint8_t *b = p->data;
    int64_t adj, t;
    int type, o;
    if (!b || p->size < 20 || b[0] != 0xFC || (b[4] & 0x80))   /* encrypted: unreadable */
        return -1;
    adj  = ((int64_t)(b[4] & 1) << 32) | ((int64_t)b[5] << 24) | (b[6] << 16) | (b[7] << 8) | b[8];
    type = b[13];
    if (type == 0x06)
        o = 14;                                       /* time_signal: splice_time() */
    else if (type == 0x05) {
        if (p->size < 21 || (b[18] & 0x80))            /* splice_event_cancel_indicator */
            return -1;
        if (!(b[19] & 0x40) || (b[19] & 0x10))         /* component mode / splice_immediate */
            return -1;
        o = 20;
    } else
        return -1;
    if (p->size < o + 5 || !(b[o] & 0x80))             /* time_specified_flag */
        return -1;
    t = ((int64_t)(b[o] & 1) << 32) | ((int64_t)b[o + 1] << 24) | (b[o + 2] << 16) | (b[o + 3] << 8) | b[o + 4];
    return (t + adj) & 0x1FFFFFFFFLL;
}

/* 2.1 T-409: the timeline moved the program offset by dpo (90 kHz) at a picture boundary of source time from_us. Copies
 * queued for the video whose SOURCE time (label minus the prog_off they were unwrapped with) lies at or after it belong
 * to the new content — subtitles and cues are muxed ahead of their pictures, so they were read with the old offset
 * (gate sync_bstep: SCTE-35 / DVB subs 120 ms early after a -120 ms step erase). */
void ptv_vwait_rebase(DemuxArgs *d, int64_t from_us, int64_t old_end_us, int64_t open_wc, int64_t open_pos,
                      int64_t open_vn, int64_t dpo)
{
    int pi, k;
    if (!dpo)
        return;
    pthread_mutex_lock(&d->pass_lock);
    for (pi = 0; pi < d->n_pass; pi++) {
        PassStream *ps = &d->pass[pi];
        for (k = 0; k < ps->nvwait; k++) {
            AVPacket *p = ps->vwait[k];
            int64_t ts = p->dts != AV_NOPTS_VALUE ? p->dts : p->pts, src;
            if (ts == AV_NOPTS_VALUE)
                continue;
            src = av_rescale_q(ts, ps->in_tb, AV_TIME_BASE_Q) -
                  av_rescale_q(ps->vwait_po[k], (AVRational){ 1, 90000 }, AV_TIME_BASE_Q);
            if (ps->is_scte) {
                /* a cue belongs where it splices, not where its packet sits: cues lead their splice (the pre-roll),
                 * so one read before the step can splice into the new content (sync_bstep: cues -120 ms) */
                int64_t sp = scte35_splice_90k(p), raw90 = av_rescale_q(src, AV_TIME_BASE_Q, (AVRational){ 1, 90000 });
                if (sp >= 0) {
                    int64_t dlt = (sp - (raw90 & 0x1FFFFFFFFLL)) & 0x1FFFFFFFFLL;
                    if (dlt >= (1LL << 32))
                        dlt -= 1LL << 33;               /* nearest: the splice within +-13 h of its packet */
                    src += av_rescale_q(dlt, (AVRational){ 1, 90000 }, AV_TIME_BASE_Q);
                }
            }
            /* a step back overlaps the old content's source time [from, old_end): there the read order decides — read
             * after the step began = the new content (sync_bstep: DVB subs -120 ms). The step begins at the packet that
             * opened the window, which lavf hands out up to two video packets after its PES started: a copy read in that
             * lag that lies after it in the mux (a section has no pos: read in the lag) is new too (T-332: rich5994b
             * marker 60, the sub muxed after the stepped picture's PES but read 22 ms before it, cue with it: -120 ms) —
             * 2.2.0-rc4 T-453: only when its time is near the new content's start (within 10 s): across a big step back the
             * overlap is the whole old timeline, and a cue of the OLD content read in the lag (GYF: 0.77 s before the old
             * end, 33 ms before a -41523 s step's window) was moved by k — it then headed the queue unshown for good, every
             * cue waited behind it and went out chained behind a label k ahead: no SCTE-35 on air until a restart */
            /* 2.2.0-rc5 T-453: a forward jump leaves a gap (old_end, from): a copy there lies past the old content's end —
             * the new content's lead (GYF/FNF: a cue 0.7 s ahead of its picture, read 10 us before the window opened,
             * kept the old offset and was labelled 45643 s ahead of the video) — it is new when near the new start */
            if ((src < from_us && !(src >= old_end_us && from_us - src <= 10000000)) ||
                (src < old_end_us && ps->vwait_wc[k] < open_wc &&
                 !(ps->vwait_vn[k] >= open_vn - 2 && (p->pos < 0 || (open_pos >= 0 && p->pos > open_pos)) &&
                   src - from_us <= 10000000)))
                continue;
            if (p->pts != AV_NOPTS_VALUE) p->pts += av_rescale_q(dpo, (AVRational){ 1, 90000 }, ps->in_tb);
            if (p->dts != AV_NOPTS_VALUE) p->dts += av_rescale_q(dpo, (AVRational){ 1, 90000 }, ps->in_tb);
            ps->vwait_po[k] += dpo;
        }
    }
    pthread_mutex_unlock(&d->pass_lock);
}

/* Unwrap a packet's MPEG-TS PTS/DTS into a monotonic, extended timeline.
 * The source counter rolls every 2^pts_wrap_bits ticks (33 bits = ~26.5h at
 * 90kHz). The house clock makes that roll invisible to the re-encoded video, but
 * the copy-passthrough streams carry the source timestamps through: at the roll a
 * copied stream's DTS leaps backward a full cycle, which the muxer rejects as
 * non-monotonic — fatal for audio (mux.c exempts only SUBTITLE/DATA), so every
 * rung dies and the pipeline wedges. The roll also collapses the video
 * house-vs-content skew. We run the input with correct_ts_overflow=0 (raw 33-bit
 * in, predictable — libav's own extension is inconsistent across the B-frame
 * reorder boundary, which is what produced the leap) and add a per-stream
 * multiple-of-2^bits offset so every downstream consumer sees one continuous
 * timeline. Keyed on DTS (decode order, monotonic); the SAME offset is added to
 * PTS so A/V copy stays aligned. mpegtsenc masks back to 33 bits on the wire. */
/* 2.2.3 T-530: the program's position for a half-wrap step — the unwrapped last label of the other dense (video / audio)
 * stream delivered most recently within 10 s, in this stream's time base (same time base only, as in mpegts);
 * AV_NOPTS_VALUE when there is none (the stream decides on its own, as before) */
static int64_t halfwrap_ref(const DemuxArgs *d, int si, int64_t wall_now)
{
    const AVStream *st = d->ifmt->streams[si];
    int64_t best = AV_NOPTS_VALUE, best_wc = 0;
    int o;

    for (o = 0; o < d->nb_streams_open && o < (int)d->ifmt->nb_streams; o++) {
        const AVStream *os = d->ifmt->streams[o];
        if (o == si || d->wrap_last[o] == AV_NOPTS_VALUE || d->wrap_wall_last[o] <= best_wc ||
            wall_now - d->wrap_wall_last[o] > 10000000 || av_cmp_q(os->time_base, st->time_base) ||
            (os->codecpar->codec_type != AVMEDIA_TYPE_VIDEO && os->codecpar->codec_type != AVMEDIA_TYPE_AUDIO))
            continue;
        best    = d->wrap_last[o] + d->wrap_off[o];
        best_wc = d->wrap_wall_last[o];
    }
    return best;
}

static void demux_unwrap(DemuxArgs *d, AVPacket *pkt)
{
    AVStream *st = d->ifmt->streams[pkt->stream_index];
    int bits = st->pts_wrap_bits;
    int64_t mask, half, raw, off;
    int dmg = 0;

    if (bits <= 0 || bits >= 63)              /* only meaningful for a real TS wrap */
        return;
    mask = 1LL << bits;
    half = mask >> 1;
    raw  = pkt->dts != AV_NOPTS_VALUE ? pkt->dts : pkt->pts;   /* DTS = decode order = monotonic (B-frame-safe) */
    if (d->tko_syn && pkt->stream_index == d->tko_syn_si) {
        d->tko_syn = 0;                       /* 2.3 T-608: a label derived from its PES head is no evidence of its own */
        raw = AV_NOPTS_VALUE;                 /* (it gets the offset below, as an unlabelled packet did) */
    }
    if (raw != AV_NOPTS_VALUE) {
        int64_t wall_now = av_gettime_relative();
        int64_t last = d->wrap_last[pkt->stream_index];
        /* 2.0.2 T-402: the stream is in a damage phase (a corrupt packet of it discarded in the last 3 s, the T-350 window):
         * its delivered packets come out of a mangled PES stream — no "normal step" / delivery-cadence learning from them
         * and no small label edit on their evidence (see the step EMA and the video absorber below) */
        if (g_dmgstat && d->ts_outl && pkt->stream_index < d->nb_streams_open) {
            int64_t dw = d->ts_outl[pkt->stream_index].dmg_wc;
            dmg = dw && wall_now - dw < 3000000;
        }
        if (st->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            int64_t pwl = d->wrap_wall_last[pkt->stream_index];
            int64_t pg  = pwl > 0 ? wall_now - pwl : 0;
            /* T-327: a video pause (> 500 ms with no video packet) is damage evidence for the output clock: a content gap
             * behind it is content lost in the pause, filled at tick rate like a loss gap, not leapt. The post-gap frames
             * come out of the decoder right behind the pre-gap tail (lavf PES tail, decoder delay), so a pause measured
             * at the decoder output misses them; measured here it covers them (emit_video tags frames for 5 s). Flapping
             * at 50 fps: the one return whose cut carried no corrupt PES was leapt — a 1.68 s video PTS hole. Not after
             * a hold (STALLED): that return has its own rejoin mapping (kill_return_20 at 50 fps read 0.86 live share
             * on 3 of 3 runs with it, the control 0.86 / 0.89 / PASS). */
            if (pg > 500000 && !ptv_src_holding())
                atomic_store_explicit(&g_vdmg_wc, wall_now, memory_order_relaxed);
        }
        if (last != AV_NOPTS_VALUE) {
            int64_t delta = raw - last;
            PtvTsOutlier *ol = d->ts_outl && pkt->stream_index < d->nb_streams_open ? &d->ts_outl[pkt->stream_index] : NULL;
            /* 2.0.2 T-402: not across corrupt-discarded packets. In a corruption storm (live RAV slot 2, 2026-10-19: every
             * video PES corrupt for 50 min, the few intact ones 2-3 frames apart) the steps between delivered packets
             * spanned the discarded frames and walked the "normal step" from 33 to ~87 ms (each step up to twice it is
             * learned) — then a repeated label (a PES lavf emits twice) read as an 87 ms backward step, over the 80 ms bar,
             * and was absorbed: +87 ms on every later video label, ~21 times, while the all-discarded audio kept its
             * labels; the delivery cadence (above) walked to ~850 ms the same way and a 2168 ms hole lost 792 ms as
             * "flowing". Net video +1092 ms vs audio 0 = the slot's sound 1.1 s early after the storm on both canaries
             * (the edit ledgers ev / ea, content -1130 ms). PTV_NO_DMGSTAT=1 reverts. */
            if (ol && delta > 0 && delta <= av_rescale(250, st->time_base.den, (int64_t)st->time_base.num * 1000) &&
                (!ol->nom || delta <= 2 * ol->nom) && !dmg)   /* T-088: an excursion is not a normal step */
                ol->nom = ol->nom ? ol->nom + (delta - ol->nom) / 8 : delta;   /* the normal step */
            /* v0.9.16.1 sparse-PID wrap guard: past HALF the wrap period (13.26h @90kHz) of wall
             * silence, the ±half delta heuristic ALIASES both ways — a no-wrap gap >13.26h reads
             * as "late pre-roll" (−2^33 → the PID lands 26.5h in the past and demux_pass drops it
             * FOREVER), and ≥1 wraps crossed during the silence read as small deltas (the +2^33
             * is missed → same landing). SCTE-35 quiet overnight/weekend is the real-world case.
             * Below the threshold the delta branches are provably always right (gap G<13.26h ⇒
             * a genuine wrap gives delta<−half, no wrap gives |delta|<half), so nothing changes
             * for normal operation. Fix: re-anchor by WALL PROJECTION — choose the wrap count
             * that lands the packet nearest its wall-expected position (a live mux stamps a
             * resuming PID with the CURRENT STC, so projection is exact up to clock ppm ≪ half).
             * PTV_WRAP_GUARD_S overrides the threshold (test only). */
            int64_t wl        = d->wrap_wall_last[pkt->stream_index];
            int64_t period_us = av_rescale(mask, (int64_t)st->time_base.num * 1000000, st->time_base.den);
            int64_t guard_us  = g_wrap_guard_us > 0 ? g_wrap_guard_us : period_us / 2;
            /* 2.0.1 T-320: the wrap branches below read the delta to `last`, so a one-packet outlier near HALF the wrap
             * takes a wrap step (its delta just past half) that its return does not undo (that delta just inside half).
             * Measured (rich25b, one video PES PTS bit 32 flipped = +2^32 ticks + one frame from its predecessor): the
             * outlier took the late-pre-roll step (wrap_off −2^33), the good frames after it all landed 2^33 low, LAYERA
             * saw 13 of them on its "new" timeline, kept NEW and applied +47721.859 s: picture and sound lost for good.
             * A packet one normal step on from the packet BEFORE the outlier is back on its timeline: undo the outlier's
             * wrap step, then LAYERA's outlier rule drops the one corrupt packet. */
            int64_t wrap_dw = ol ? ol->wrap_dw : 0;
            if (ol)
                ol->wrap_dw = 0;
            if (wrap_dw && ol->nom > 0 && ol->last2 != AV_NOPTS_VALUE &&
                raw - ol->last2 > 0 && raw - ol->last2 <= 3 * ol->nom) {
                d->wrap_off[pkt->stream_index] -= wrap_dw;
                av_log(NULL, AV_LOG_WARNING, "[PTV-DISCONT] stream %d: the %+.3fs wrap step was taken on ONE corrupt "
                       "timestamp (the next packet is back on the old timeline) — wrap step reverted\n",
                       pkt->stream_index, wrap_dw * av_q2d(st->time_base));
            } else
            if (wl > 0 && wall_now - wl > guard_us) {
                int64_t expect = last + av_rescale(wall_now - wl, st->time_base.den,
                                                   (int64_t)st->time_base.num * 1000000);
                int64_t diff = expect - raw;
                int64_t k = diff >= 0 ? (diff + half) / mask : -((-diff + half) / mask);
                d->wrap_off[pkt->stream_index] += k * mask;
                av_log(NULL, AV_LOG_INFO,
                       "[PTV-DISCONT] stream %d: re-anchored after %.1fh silence (%+"PRId64" wraps; "
                       "delta heuristic aliases past %.1fh)\n",
                       pkt->stream_index, (wall_now - wl) / 3600.0e6, k, guard_us / 3600.0e6);
            }
            else if (llabs(llabs(delta) - half) < av_rescale(600, st->time_base.den, st->time_base.num) &&
                     (st->codecpar->codec_type == AVMEDIA_TYPE_VIDEO || st->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) &&
                     halfwrap_ref(d, pkt->stream_index, wall_now) != AV_NOPTS_VALUE) {
                /* 2.2.3 T-530: a step of about HALF the wrap (2^32 ticks, 13.25 h) reads +half on one stream and -half
                 * on the next by a few hundred ms either way — the +-half rule below decides each stream on its own,
                 * so the video and the audio of one program step ended 2^33 apart (glo-4 EPIC_BHARAT, an HLS source
                 * whose PCR and labels jump +2^32 - 1.2 s: [PTV-TL] video J +95443.758 s, the audio MUTED as off the
                 * program clock, wire A/V -15 s, sync_check restarts; key sync_halfwrap T056_HW_GAP=1.6: the audio
                 * 2^33 off, MUXGUARD exit). There the wrap count is the one that lands the packet nearest the other
                 * dense stream of the program (the one delivered last): the program steps once, its streams together.
                 * Also the return from one label with bit 32 set (EPIC 22:46): it lands back by the other stream.
                 * 2.2.4 T-537: the correction is counted in HALF wraps (2^32 ticks), not whole ones. glo-4 EPIC_MUSIC
                 * (2026-11-27 02:57 + 03:22 GMT, 2.2.3): only the VIDEO's labels (and its PCR) flipped bit 32 —
                 * -2^32 for 0.7 s, back, -2^32 for 0.3 s, back — and the audio never moved. Rounded to whole 2^33
                 * wraps, a 2^32 error stays 2^32 either way ('+0 wraps' / '+1 wraps'): [PTV-TL] then took one step as a
                 * new domain and the return as sent, video and sound left 2^32 apart (lipsync= +4.77e7 ms, sync_check
                 * restarts). In half wraps the stepped stream lands back next to the other one at every step; a whole
                 * program step of ~half (T-530) is then undone on each stream as it crosses (both stay together). */
                int64_t ref = halfwrap_ref(d, pkt->stream_index, wall_now);
                int64_t cur = raw + d->wrap_off[pkt->stream_index], k;
                int64_t diff = ref - cur;
                k = diff >= 0 ? (diff + half / 2) / half : -((-diff + half / 2) / half);
                if (k) {
                    d->wrap_off[pkt->stream_index] += k * half;
                    if (ol) ol->wrap_dw = k * half;
                }
                av_log(NULL, AV_LOG_WARNING, "[PTV-DISCONT] stream %d: a half-wrap step (%+.3f s) — wrap taken by the "
                       "program (%+"PRId64" half wraps, nearest the other stream)\n",
                       pkt->stream_index, delta * av_q2d(st->time_base), k);
            }
            else if (delta < -half) {
                d->wrap_off[pkt->stream_index] += mask;  /* 33-bit wrap: rolled forward */
                if (ol) ol->wrap_dw = mask;              /* T-320: undone if the next packet says "outlier" */
            } else if (delta >  half) {
                d->wrap_off[pkt->stream_index] -= mask;  /* late pre-roll pkt */
                if (ol) ol->wrap_dw = -mask;
            }
        }
        if (d->ts_outl && pkt->stream_index < d->nb_streams_open)
            d->ts_outl[pkt->stream_index].last2 = d->wrap_last[pkt->stream_index];   /* 2.0.0-pre9.2 */
        d->wrap_last[pkt->stream_index] = raw;
        d->wrap_wall_last[pkt->stream_index] = wall_now;   /* gap-fix: per-stream packet arrival wall-clock */
        if (pkt->stream_index < 64)
            d->a_seeded &= ~(1ULL << pkt->stream_index);    /* 2.3 T-543: a real arrival */
    }
    off = d->wrap_off[pkt->stream_index];   /* 33-bit mask + per-stream discontinuity self-rebase (dense V/A) */
    /* P2 §7.1: sparse copied streams (DVB-sub/teletext, data, SCTE-35) skip the per-stream absorber (their
     * multi-second gaps would false-trigger it) and instead ride the program offset. Dense V/A carry their
     * own per-stream rebase in wrap_off above (§5.A.2 makes that rebase use the SHARED amount, but it's still
     * applied per-stream at each stream's own crossing — NOT added to prog_off here). */
    if (g_discont && g_prog_off && (st->codecpar->codec_type == AVMEDIA_TYPE_SUBTITLE ||
                                    st->codecpar->codec_type == AVMEDIA_TYPE_DATA))
        off += d->prog_off;
    if (off) {
        if (pkt->pts != AV_NOPTS_VALUE) pkt->pts += off;
        if (pkt->dts != AV_NOPTS_VALUE) pkt->dts += off;
    }
    if (st->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
        d->vunwrap_n++;
    }
}

/* 1.0.1-pre17 fix round (R1): reopen a live mv net input after a read error. Closes the dead
 * context FIRST (its udp socket must release the port before the re-bind, or the stale
 * circular-buffer reader keeps draining the datagrams), then open/find with a COPY of the
 * original format opts, then validate the stream layout — the demux-side per-stream arrays
 * (wrap/edit/disc) and every consumed index (vstream/astream/pass) were sized and resolved
 * against the original layout, so a source that comes back RESHAPED must keep retrying, not
 * dispatch mis-indexed packets. Returns 0 on success (d->ifmt swapped + published), <0 on a
 * failed attempt (caller backs off and retries forever — owner mandate: everything
 * auto-resumes after ANY outage). */
/* 2.0.0-pre5: what a reopen must find again. Mosaic slots compare count + types (as since pre17);
 * a single input also compares PID, language and the video codec / coded size — a same-shape PID
 * swap would otherwise mis-bind tracks, and a size change would break the filtergraph. */
typedef struct ReopenShape {
    uint8_t    type;
    int        id, codec_id, w, h;
    char       lang[8];
    AVRational tb;                 /* 2.3 T-620: a stream matched to another index keeps its labels' time base */
    int        alias;              /* 2.3 T-620: a T-484 take-over: the PID its packets really come from (-1 = none) */
    char       alias_lang[8];      /* its language (Codex candidate review H1: each PID is judged on its own metadata) */
    int        role;               /* audio role bits (ptv_audio_role) */
} ReopenShape;

/* 2.3 T-620 (Codex candidate review H2): an audio stream's role classes — description (visual impaired), hearing
 * impaired, commentary, clean effects. A matched or taken-over audio may not GAIN a class (English main never continues
 * as English audio description); losing one is tolerated (Fable fix re-check M1: a probed AC-3 takes its disposition
 * from bsmod, a late-born or PMT-updated stream has the descriptor's bits — the same track, other bits) */
static int ptv_audio_role(const AVStream *st)
{
    int d = st->disposition, r = d & (AV_DISPOSITION_HEARING_IMPAIRED | AV_DISPOSITION_COMMENT |
                                      AV_DISPOSITION_CLEAN_EFFECTS);
    if (d & (AV_DISPOSITION_VISUAL_IMPAIRED | AV_DISPOSITION_DESCRIPTIONS))
        r |= AV_DISPOSITION_DESCRIPTIONS;
    return r;
}

#define PTV_ROLE_GAINS(now, was) (((now) & ~(was)) != 0)

#define PTV_REOPEN_RESHAPED AVERROR(EPROTO)   /* single input: the source came back different */

static const char *no_und(const char *l)             /* no language and "und" are the same thing */
{
    return l && strcmp(l, "und") ? l : "";
}

static void reopen_shape_fill(ReopenShape *sh, const AVStream *st)
{
    const AVDictionaryEntry *lg = av_dict_get(st->metadata, "language", NULL, 0);
    sh->type     = (uint8_t)st->codecpar->codec_type;
    sh->id       = st->id;
    sh->codec_id = st->codecpar->codec_id;
    sh->w        = st->codecpar->width;
    sh->h        = st->codecpar->height;
    snprintf(sh->lang, sizeof sh->lang, "%s", no_und(lg ? lg->value : NULL));
    sh->tb       = st->time_base;
    sh->alias    = -1;
    sh->alias_lang[0] = 0;
    sh->role     = ptv_audio_role(st);
}

/* 2.0.0-pre5: AVIOInterruptCB for the single input. A source that keeps sending PSI / nulls but no
 * video never returns from av_read_frame and never trips the read timeout (bytes keep arriving):
 * cut the blocked read once no video packet was read for -lost_after. Armed only while the demux
 * thread runs (never during the start-up probe); the reopen loop re-stamps the read clock so each
 * new open gets a full -lost_after. Must be set BEFORE avformat_open_input (the URLContext copies it). */
/* 2.0.0-pre7 (T-056 §4/§15): while a single input waits for its source at start there is no stats line, so a channel
 * waiting on purpose looked like a wedged process to sync_check (it trusts a src= reading newer than 2 x the stats
 * period). Print a stats-format heartbeat every -stats_period while acquiring. The open blocks for up to the read
 * timeout, so this runs from the I/O interrupt callback lavf polls during it, and between attempts. */
_Atomic int64_t g_acq_since;
static _Atomic int64_t g_acq_hb_last;
void ptv_acq_heartbeat(void)
{
    int64_t t0 = atomic_load_explicit(&g_acq_since, memory_order_relaxed), now, last;
    if (!t0 || !g_stats)
        return;
    now  = av_gettime_relative();
    last = atomic_load_explicit(&g_acq_hb_last, memory_order_relaxed);
    if (last && now - last < g_stats_period_us)
        return;
    if (!atomic_compare_exchange_strong(&g_acq_hb_last, &last, now))
        return;
    av_log(NULL, AV_LOG_INFO, "frame=    0 fps=0.0 src=waiting hold=%.1f\n", (now - t0) / 1e6);
}

/* 2.0.1 T-360: the single input's demux thread, for the copy release below */
static DemuxArgs *icb_da;
static pthread_t  icb_tid;

/* 2.2.3 T-529: the single input's audio keeps arriving (a transcoded-audio packet read in the last second) */
int ptv_src_audio_flowing(void)
{
    int64_t ar = atomic_load_explicit(&g_src_aread_wc, memory_order_relaxed);
    return ar && av_gettime_relative() - ar < 1000000;
}

int ptv_src_interrupt(void *opaque)
{
    int64_t vr;
    (void)opaque;
    ptv_acq_heartbeat();
    if (g_standby_start && atomic_load_explicit(&g_t_stop, memory_order_relaxed))
        return 1;                       /* T-506: -t reached on the bars — a source bound but gone again blocks no exit */
    /* 2.0.1 T-360: while the output holds (no fresh frame for 100 ms) the demux thread sits in the read and lavf calls
     * this every <= 100 ms: release the sparse copies on the last picture before the hold here (ptv_vmap_lookup's held
     * rule), on the demux thread itself (the reopen runs on the same thread and the drain never reads d->ifmt) */
    if (icb_da && pthread_equal(pthread_self(), icb_tid) &&
        av_gettime_relative() - atomic_load_explicit(&g_src_fresh_wc, memory_order_relaxed) >= 100000)
        ptv_copy_vwait(icb_da);
    if (!atomic_load_explicit(&g_src_icb_armed, memory_order_relaxed))
        return 0;
    vr = atomic_load_explicit(&g_src_vread_wc, memory_order_relaxed);
    /* 2.2.3 T-529: no cut while the source's audio keeps arriving — a video-only outage keeps the sound (spec §5.1). The
     * reopen stopped the reads for ~7 s and the hold's fill then covered the rest of the hole: a 90 s hole lost its last
     * 28 s, a 40 s hole (cut at 30 s) 8 s, on every build since 2.0.0-pre5. A moved video is taken over in-process
     * (T-387, T-533); once the audio stops too the read is cut at once (vr is older than -lost_after by then). */
    if (ptv_src_audio_flowing())
        return 0;
    return vr && av_gettime_relative() - vr > g_lost_after_us;
}

/* 1.0.1-pre17 fix round (R1): reopen a live mv net input after a read error (2.0.0-pre5: and a single
 * input). Closes the dead context FIRST (its udp socket must release the port before the re-bind, or the
 * stale circular-buffer reader keeps draining the datagrams), then open/find with a COPY of the original
 * format opts, then validate the stream layout against the layout AT OPEN (streams born later — T-064 — are
 * not part of it): the demux-side per-stream arrays and every consumed index were sized and resolved
 * against it. Returns 0 on success (d->ifmt swapped + published), PTV_REOPEN_RESHAPED when a single input
 * came back different, other <0 on a failed attempt (caller backs off and retries). */
static int decl_lang(const DemuxArgs *d, int j, char *lang);   /* 2.3 T-543, defined below */
static int decl_any(const DemuxArgs *d);
static void decl_reconcile(DemuxArgs *d);
static int decl_member(const DemuxArgs *d, int si);
static void open_seed(DemuxArgs *d, int k);
static void audio_seed(DemuxArgs *d, int si);

/* 2.4.1 T-554: a reopen brought track j's sound not back: it waits for it again as at the start (standby_adopt) */
static void track_waits(DemuxArgs *d, int j)
{
    d->astream[j] = -1;
    if (d->single || (d->aplan >> j & 1))        /* (a cell's keeps its own: another one only stands in, T-710; a planned
                                                  * one's is the plan's) */
        d->aid_set &= ~(1u << j);
    d->a_orphan &= ~(1u << j);
    d->a_silent &= ~(1u << j);
    d->aplan_fb &= ~(1u << j);
    memset(d->sb_first, 0, sizeof d->sb_first);
    memset(d->sb_last,  0, sizeof d->sb_last);
}

/* 2.3 T-620: open-layout stream i feeds the output (the video, a transcoded audio, a copy) */
static int reopen_decoded(const DemuxArgs *d, int i)   /* the picture or a transcoded sound */
{
    int j;
    if (i == d->vstream)
        return 1;
    for (j = 0; j < d->n_audio; j++)
        if (d->astream[j] == i)
            return 1;
    return 0;
}

static int reopen_consumed(const DemuxArgs *d, int i)
{
    int j;
    if (reopen_decoded(d, i))
        return 1;
    for (j = 0; j < d->n_pass; j++)
        if (d->pass[j].in_index == i)
            return 1;
    return 0;
}

/* Fable L5: stream i feeds a declared audio track (only those are re-assigned by language) */
static int reopen_decl_track(const DemuxArgs *d, int i)
{
    char w[4];
    int j;
    for (j = 0; j < d->n_audio; j++)
        if (d->astream[j] == i && decl_lang(d, j, w))
            return 1;
    return 0;
}

static int reopen_is_copy(const DemuxArgs *d, int i)
{
    int j;
    for (j = 0; j < d->n_pass; j++)
        if (d->pass[j].in_index == i)
            return 1;
    return 0;
}

static int reopen_pass_declared(const DemuxArgs *d, int i)
{
    int j;
    for (j = 0; j < d->n_pass; j++)
        if (d->pass[j].declared && d->pass[j].in_index == i)
            return 1;
    return 0;
}

/* 2.3 T-620 (Fable M6): the open layout found again in the new open. A stream born after the open sits at the END of lavf's
 * list; a fresh probe orders by the PMT, so a reopen finds the same streams at other indices (a new PID that sorts before
 * a data PID: read as RESHAPED, exit 4, ~25-40 s dark). Matched by PID first (the same PID, type, language, video codec,
 * time base), then what is left by type in order (the k-th unmatched old stream of a type takes the k-th unmatched new
 * one: a renumber, as the index check accepted it). perm[i] = the new index of old stream i (-1 = not found), inv[j] =
 * the old stream of new stream j (-1 = new). Returns the renumbered pairs (the PID differs) */
static int reopen_match(const AVFormatContext *nf, unsigned nb, unsigned old_nb, const ReopenShape *old, int *perm, int *inv)
{
    ReopenShape now;
    unsigned i, j;
    int renum = 0;
    for (i = 0; i < old_nb; i++)
        perm[i] = -1;
    for (j = 0; j < nb; j++)
        inv[j] = -1;
    for (i = 0; i < old_nb; i++)
        for (int pass = 0; pass < 3 && perm[i] < 0; pass++)
        for (j = 0; j < nb; j++) {
            /* T-620 (Fable L-b): a take-over's own PID second; Codex 4th re-check M1: the take-over PID once more, without
             * the role, when the original is not there (before the type order could pair another language) */
            int pass2 = pass == 1, want = pass2 ? old[i].alias : pass == 2 && old[i].alias < 0 ? -1 : old[i].id;
            if (want < 0 || nf->streams[j]->id != want)
                continue;
            reopen_shape_fill(&now, nf->streams[j]);
            if (inv[j] < 0 && now.type == old[i].type && !strcmp(now.lang, pass2 ? old[i].alias_lang : old[i].lang) &&
                !av_cmp_q(now.tb, old[i].tb) &&
                (pass || old[i].alias < 0 || now.type != AVMEDIA_TYPE_AUDIO || !PTV_ROLE_GAINS(now.role, old[i].role)) &&
                /* Codex fix re-check H1: a take-over PID back with another role leaves the original PID its chance;
                 * only there (2nd re-check H1/M1: elsewhere the verdict judges the role, a declared track re-assigns) */
                (now.type != AVMEDIA_TYPE_VIDEO || now.codec_id == old[i].codec_id)) {
                perm[i] = j;
                inv[j]  = i;
            }
            break;                               /* one stream per PID */
        }
    for (i = 0; i < old_nb; i++) {
        if (perm[i] >= 0)
            continue;
        for (j = 0; j < nb; j++) {
            const AVCodecParameters *cp = nf->streams[j]->codecpar;
            if (inv[j] >= 0 || cp->codec_type != old[i].type ||
                (old[i].type != AVMEDIA_TYPE_AUDIO && cp->codec_id != old[i].codec_id))
                continue;
            perm[i] = j;
            inv[j]  = i;
            renum  += nf->streams[j]->id != old[i].id;
            break;
        }
    }
    return renum;
}

/* the open's init of stream k's clock state: a stream that has not started */
static void stream_clear(DemuxArgs *d, int k)
{
    d->wrap_off[k] = 0;
    d->wrap_last[k] = AV_NOPTS_VALUE;
    d->wrap_wall_last[k] = 0;
    if (d->edit_us)
        d->edit_us[k] = 0;
    if (d->ts_outl) {
        memset(&d->ts_outl[k], 0, sizeof(d->ts_outl[k]));
        d->ts_outl[k].last2 = AV_NOPTS_VALUE;
    }
}

/* 2.3 T-620: the matched layout is not the identity — judged over the CONSUMED streams only (T-476: the mapped streams carry
 * on): each found with its language (a declared channel's audio: re-assigned by language), video codec and time base; a
 * declared copy or a declared channel's audio not found waits for its source; another consumed stream not found = the
 * source is incomplete (retried 10 s, as T-424) or, with an unexplained new stream beside it, reshaped. Accepted: the
 * demux state moves to the new indices (the per-stream ledgers, the AAC labels, the video / audio / copy bindings and
 * their queued packets, the timeline); nothing is swapped yet. Returns 0 accepted, else the attempt's verdict */
static int reopen_by_pid(DemuxArgs *d, const AVFormatContext *nf, unsigned nb, unsigned old_nb, const ReopenShape *old,
                         int *perm, const int *inv, int *renum_io, int dcl, int *resized, int *moved, int *waits)
{
    typedef struct { int64_t off, last, wall, edit; PtvTsOutlier ol; } Save;
    int64_t an[PTV_AAC_LBL];
    uint8_t ao[PTV_AAC_LBL];
    int ar[PTV_AAC_LBL], arc[PTV_AAC_LBL], arn[PTV_AAC_LBL], ars[PTV_AAC_LBL];
    Save *sv;
    int *tlp;
    unsigned i, j;
    int missing = 0, unexpl = 0, top = -1, cap = d->nb_streams_cap, pi, k, vold = d->vstream, ok, r;
    for (j = 0; j < nb; j++)                     /* Fable L1: lavf's synthetic EPG stream is no stream of the source */
        unexpl += inv[j] < 0 && nf->streams[j]->codecpar->codec_id != AV_CODEC_ID_EPG;
    int renum = 0;                               /* Fable L2: only a consumed stream on another PID is a renumber here */
    for (i = 0; i < old_nb; i++)
        renum += perm[i] >= 0 && reopen_consumed(d, i) && nf->streams[perm[i]]->id != old[i].id &&
                 nf->streams[perm[i]]->id != old[i].alias;   /* L3: a take-over back on its own PID is none */
    *renum_io = renum;                           /* re-check L1: the log reports what the verdict used */
    *moved = *waits = 0;
    for (i = 0; i < old_nb; i++) {
        ReopenShape now;
        int p = perm[i];
        if (!reopen_consumed(d, i)) {
            if (p >= cap)
                perm[i] = -1;                    /* no room for it; nothing reads it */
            continue;
        }
        if (p < 0) {
            if (!d->single || reopen_pass_declared(d, i))   /* (T-710: slot_match has judged a cell's) */
                (*waits)++;
            else if (!(dcl && reopen_decl_track(d, i)))   /* candidate review M2: re-assigned by language, reported there */
                missing++;
            continue;
        }
        if (p >= cap)
            return PTV_REOPEN_RESHAPED;
        reopen_shape_fill(&now, nf->streams[p]);
        if (reopen_is_copy(d, i) && now.codec_id != old[i].codec_id) {   /* Codex candidate review L1: say which */
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 copied pid 0x%x came back as pid 0x%x %s (was %s)\n", old[i].id,
                   now.id, avcodec_get_name(now.codec_id), avcodec_get_name(old[i].codec_id));
            return PTV_REOPEN_RESHAPED;
        }
        /* Codex review (T-620) H1: a copied stream keeps its codec (its output's parameters and silence are that codec's);
         * M3: a declared channel's audio stays inside the language selection's 64 indices; candidate review H1: each PID
         * against its own language, H2: an audio keeps its role (a declared track: re-assigned by language below) */
        if ((d->single && strcmp(now.lang, now.id == old[i].alias ? old[i].alias_lang : old[i].lang) &&
             !(dcl && reopen_decl_track(d, i))) ||   /* Fable L-d */
            (d->single && now.type == AVMEDIA_TYPE_AUDIO && now.id != old[i].id && now.id != old[i].alias &&   /* another PID only (Codex */
             PTV_ROLE_GAINS(now.role, old[i].role) && !(dcl && reopen_decl_track(d, i))) ||   /* 3rd re-check M1) */
            (d->single && now.type == AVMEDIA_TYPE_VIDEO && now.codec_id != old[i].codec_id) || av_cmp_q(now.tb, old[i].tb) ||
            (dcl && reopen_decl_track(d, i) && p >= 64))
            return PTV_REOPEN_RESHAPED;
        if (now.type == AVMEDIA_TYPE_VIDEO && now.w && old[i].w && (now.w != old[i].w || now.h != old[i].h))
            *resized = 1;
        *moved += p != (int)i;
    }
    if (renum && unexpl && d->single)            /* T-476: a renumber together with new streams could put a new one on a */
        return PTV_REOPEN_RESHAPED;              /* mapped stream */
    if (missing) {
        int64_t now = av_gettime_relative();
        if (unexpl)
            return PTV_REOPEN_RESHAPED;
        if (!d->short_wc) {
            d->short_wc = now;
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 came back incomplete (%d mapped stream%s not found, %u of %u "
                   "streams) — retrying for up to 10 s before calling it reshaped\n", missing, missing > 1 ? "s" : "",
                   nb, old_nb);
        }
        return now - d->short_wc < 10000000 ? AVERROR(EAGAIN) : PTV_REOPEN_RESHAPED;
    }
    for (i = 0; i < old_nb; i++)
        top = FFMAX(top, perm[i]);
    /* self-check before anything moves: every consumed stream lands on a found stream of its type, on its own PID unless
     * a renumber was accepted */
    for (i = 0; i < old_nb; i++) {
        int p = perm[i];
        if (p < 0 || !reopen_consumed(d, i))
            continue;
        if (p > top || inv[p] != (int)i || nf->streams[p]->codecpar->codec_type != old[i].type ||
            (!renum && nf->streams[p]->id != old[i].id && nf->streams[p]->id != old[i].alias)) {
            av_log(NULL, AV_LOG_ERROR, "[PTV-SRC] in0 reopen: the PID match failed its check (stream %u -> %d)\n", i, p);
            return PTV_REOPEN_RESHAPED;
        }
    }
    if (!(sv = av_malloc(FFMAX(old_nb, 1) * (sizeof(*sv) + sizeof(int)))))
        return AVERROR(ENOMEM);
    tlp = (int *)(sv + FFMAX(old_nb, 1));
    /* Codex candidate review M1: an unconsumed audio paired with ANOTHER PID is a new stream (seeded from the video after
     * the swap): its timeline slot starts fresh — no clock repairs, mute or held packets of the stream it replaced */
    for (i = 0; i < old_nb; i++) {
        tlp[i] = perm[i];
        if (perm[i] >= 0 && old[i].type == AVMEDIA_TYPE_AUDIO && !reopen_consumed(d, i) &&
            nf->streams[perm[i]]->id != old[i].id)
            tlp[i] = -1;
    }
    if ((r = ptv_tl_permute(d->tl, tlp, old_nb, top + 1, vold >= 0 && vold < (int)old_nb ? perm[vold] : -1)) < 0) {
        av_free(sv);
        return r;
    }
    for (i = 0; i < old_nb; i++)                 /* T-554: nor what is held of a subtitle or data stream nobody carries */
        if (tlp[i] >= 0 && old[i].type != AVMEDIA_TYPE_VIDEO && old[i].type != AVMEDIA_TYPE_AUDIO && !reopen_consumed(d, i))
            ptv_tl_drop(d->tl, tlp[i]);
    for (i = 0; i < old_nb && i < (unsigned)cap; i++) {
        sv[i].off  = d->wrap_off[i];
        sv[i].last = d->wrap_last[i];
        sv[i].wall = d->wrap_wall_last[i];
        sv[i].edit = d->edit_us ? d->edit_us[i] : 0;
        if (d->ts_outl)
            sv[i].ol = d->ts_outl[i];
    }
    memcpy(an, d->aac_next, sizeof an);   memcpy(ao, d->aac_ok, sizeof ao);   memcpy(ar, d->aac_rate, sizeof ar);
    memcpy(arc, d->aac_rate_cand, sizeof arc); memcpy(arn, d->aac_rate_n, sizeof arn);
    memcpy(ars, d->aac_rate_stable, sizeof ars);
    for (k = 0; k < cap; k++)
        stream_clear(d, k);
    memset(d->aac_next, 0, sizeof d->aac_next); memset(d->aac_ok, 0, sizeof d->aac_ok);
    memset(d->aac_rate, 0, sizeof d->aac_rate); memset(d->aac_rate_cand, 0, sizeof d->aac_rate_cand);
    memset(d->aac_rate_n, 0, sizeof d->aac_rate_n); memset(d->aac_rate_stable, 0, sizeof d->aac_rate_stable);
    for (i = 0; i < old_nb && i < (unsigned)cap; i++) {
        int p = tlp[i];                          /* Fable fix re-check L1: a replacement audio's ledgers start fresh too */
        if (p < 0)
            continue;
        d->wrap_off[p] = sv[i].off;
        d->wrap_last[p] = sv[i].last;
        d->wrap_wall_last[p] = sv[i].wall;
        if (d->edit_us)
            d->edit_us[p] = sv[i].edit;
        if (d->ts_outl)
            d->ts_outl[p] = sv[i].ol;
        if (i < PTV_AAC_LBL && p < PTV_AAC_LBL) {
            d->aac_next[p] = an[i]; d->aac_ok[p] = ao[i]; d->aac_rate[p] = ar[i];
            d->aac_rate_cand[p] = arc[i]; d->aac_rate_n[p] = arn[i]; d->aac_rate_stable[p] = ars[i];
        }
    }
    av_free(sv);
    d->vstream = vold >= 0 && vold < (int)old_nb ? perm[vold] : -1;   /* matched (a missing video returned above) */
    if (d->in)
        d->in->vstream = d->vstream;
    for (j = 0; j < (unsigned)d->n_audio; j++)
        if (d->astream[j] >= 0) {
            d->astream[j] = d->astream[j] < (int)old_nb ? perm[d->astream[j]] : -1;   /* -1: re-assigned by language */
            if (d->astream[j] < 0 && (g_standby_start || !d->single) && !decl_any(d))
                track_waits(d, j);
            if (d->astream[j] < 0 && j < 32)         /* candidate review M2: decl_reconcile reports the outcome */
                d->decl_lost |= 1u << j;
        }
    pthread_mutex_lock(&d->pass_lock);
    for (pi = 0; pi < d->n_pass; pi++) {
        PassStream *ps = &d->pass[pi];
        int in = ps->in_index, np = in >= 0 && in < (int)old_nb ? perm[in] : -1;
        if (in < 0)
            continue;
        ps->in_index = np;
        if (np >= 0) {
            ps->in_tb = nf->streams[np]->time_base;
            for (k = 0; k < ps->npark; k++)
                ps->park[k]->stream_index = np;
            for (k = 0; k < ps->nvwait; k++)
                ps->vwait[k]->stream_index = np;
        } else {                                 /* a declared copy waiting for its source: what it held is of the old one */
            for (k = 0; k < ps->npark; k++)
                av_packet_free(&ps->park[k]);
            for (k = 0; k < ps->nvwait; k++)
                av_packet_free(&ps->vwait[k]);
            ps->npark = ps->nvwait = 0;
        }
    }
    pthread_mutex_unlock(&d->pass_lock);
    d->nb_streams_open = top + 1;
    d->late_stream_max = -1;
    ok = d->vstream >= 0 && d->vstream <= top;
    for (j = 0; ok && j < (unsigned)d->n_audio; j++)
        ok = d->astream[j] <= top;
    if (!ok) {
        av_log(NULL, AV_LOG_ERROR, "[PTV-SRC] in0 reopen: a binding left the matched range after the PID match\n");
        return PTV_REOPEN_RESHAPED;
    }
    return 0;
}

/* 2.4 T-691: a bound audio that several PIDs fed (an ad clip's in place of the programme's) is matched on the one the new open
 * has: the last one, else an earlier one. None of them there: as if the ad clip's had never been followed. Each attempt anew
 * (the old context is closed: PIDs and languages from amove_pid) */
static void reopen_alias_pick(const DemuxArgs *d, const AVFormatContext *nf, unsigned nb, unsigned old_nb, ReopenShape *old)
{
    unsigned i, k, n;
    for (i = 0; i < old_nb && i < PTV_AMOVE_MAX; i++) {
        int cur = d->amove_from[i] - 1, pick = -1, rank = 0;
        if (cur < 0)
            continue;
        for (k = 0; k < PTV_AMOVE_MAX; k++) {
            int clip = d->amove_clip >> k & 1, here = 0, q;
            if ((int)k != cur && d->amove_alt[k] != (int)i + 1)
                continue;
            for (n = 0; n < nb; n++)
                if (nf->streams[n]->id == d->amove_pid[k].id) {      /* a clip's: the same sound, else no evidence */
                    const AVDictionaryEntry *l = av_dict_get(nf->streams[n]->metadata, "language", NULL, 0);
                    here |= !clip || (!strcmp(no_und(l ? l->value : NULL), d->amove_pid[k].lang) &&
                                      !PTV_ROLE_GAINS(ptv_audio_role(nf->streams[n]), old[i].role));
                }
            q = here ? ((int)k == cur ? 4 : clip ? 2 : 3) : !clip;
            if (q > rank) {
                rank = q;
                pick = k;
            }
        }
        old[i].alias = pick < 0 ? -1 : d->amove_pid[pick].id;
        snprintf(old[i].alias_lang, sizeof old[i].alias_lang, "%s", pick < 0 ? "" : d->amove_pid[pick].lang);
    }
}

static int mv_reopen_interrupt(void *opaque)
{
    (void)opaque;
    return atomic_load_explicit(&g_t_stop, memory_order_relaxed);   /* a mosaic slot waiting for its source blocks no -t */
}

static int want_score(const PassStream *ps, const AVStream *st);
static int in_a_pmt(const AVFormatContext *f, int si);
static int pmt_lists(const DemuxArgs *d, int id);

/* copy ps is empty until its stream appears again (adopted as late-born); under the pass lock */
static void pass_release(PassStream *ps)
{
    int q;
    ps->in_index = -1;
    for (q = 0; q < ps->npark; q++)
        av_packet_free(&ps->park[q]);
    for (q = 0; q < ps->nvwait; q++)
        av_packet_free(&ps->vwait[q]);
    ps->npark = ps->nvwait = 0;
}

/* is the picture in a programme just now? Not in a PMT that is not complete, nor between a PAT and its new PMT: then a cell's
 * subtitle stays as it is */
static int picture_listed(const AVFormatContext *f, int vstream)
{
    unsigned i, k;
    for (i = 0; i < f->nb_programs; i++)
        for (k = 0; k < f->programs[i]->nb_stream_indexes; k++)
            if ((int)f->programs[i]->stream_index[k] == vstream)
                return 1;
    return !f->nb_programs;
}

/* audio description or commentary now, and it was not: no rule takes it for what it was */
static int now_ad(const ReopenShape *now, const ReopenShape *old)
{
    return PTV_ROLE_GAINS(now->role & (AV_DISPOSITION_VISUAL_IMPAIRED | AV_DISPOSITION_DESCRIPTIONS | AV_DISPOSITION_COMMENT),
                          old->role);
}

/* a mosaic cell was opened again as nf: is the stream at the place of copy ps still the one it carries (was = what stood there)?
 * no = the copy waits, want_scan finds its stream, wherever it is now */
static int copy_stays(const DemuxArgs *d, const AVFormatContext *nf, const PassStream *ps, int vs, int si,
                      const ReopenShape *was)
{
    ReopenShape now;
    int j, lang, same;
    reopen_shape_fill(&now, nf->streams[si]);
    if (now.type != was->type || now.codec_id != was->codec_id)
        return 0;
    same = now.id == was->id && !strcmp(now.lang, was->lang);
    for (j = 0; j < d->n_pass && !same; j++)     /* another PID now: one that a copy is pinned to is that copy's */
        if (&d->pass[j] != ps && d->pass[j].want_any == 2 && d->pass[j].want_pid == now.id)
            return 0;
    if (ps->want_sub) {                          /* its rule; the same one stands in for the language asked for until that comes,
                                                  * a new one only after want_scan's 3 s */
        if (!picture_listed(nf, vs))
            return same;
        j = ptv_sub_main(nf, vs, ps->want_sub_lang, ps->want_id, &lang);
        return ptv_prog_member(nf, vs, si) &&
               (lang >= 0 ? j == si : same || (j == si && !strcmp(no_und(now.lang), no_und(ps->want_lang))));
    }
    if (ps->want_any == 2)                       /* pinned to its PID */
        return now.id == ps->want_pid;
    if (ps->want_any == 3 && si == ps->in_index)     /* by its number, at its place */
        return 1;
    if (ps->want_type == AVMEDIA_TYPE_AUDIO && ps->want_any != 1 &&
        (!ptv_prog_member(nf, vs, si) || (!ps->want_any && now_ad(&now, was))))
        return 0;                                /* a number's or a rule's: of the picture's programme; a rule's: no audio description */
    for (j = 0; j < (int)nf->nb_streams && !same; j++)
        if (want_score(ps, nf->streams[j]) > want_score(ps, nf->streams[si]) &&
            (ps->want_any == 1 ? in_a_pmt(nf, j) : ptv_prog_member(nf, vs, j)))
            return 0;                            /* its own is elsewhere */
    return 1;
}

static int slot_exact(const ReopenShape *now, const ReopenShape *old)
{
    return now->type == old->type && ((now->id == old->id && !strcmp(now->lang, old->lang)) ||
                                      (now->id == old->alias && !strcmp(now->lang, old->alias_lang)));
}

/* does track j follow a rule (not a pinned PID / number, not a classic -map)? */
static int track_rule(const DemuxArgs *d, int j, PtvBindRule *r)
{
    return ptv_bind_parse(d->abind[j], r) > 0 && r->kind != PTV_BIND_PID && r->kind != PTV_BIND_INDEX;
}

/* the stream the pin of a slot's track (its PID, its number) names; does it name stream k, any? */
static int pin_stream(const DemuxArgs *d, const AVFormatContext *nf, const PtvBindRule *r)
{
    PtvBindPick pk;
    return ptv_bind_audio_in(nf, FFMAX(d->rsync_slot, 0), r, 1, 0, NULL, 0, &pk, 1, 0) == 1 ? pk.stream : -1;
}

static int pin_names(const DemuxArgs *d, const AVFormatContext *nf, const PtvBindRule *r, int k)
{
    return pin_stream(d, nf, r) == k;
}

/* a slot's stream i: is new stream k what it was, for what plays it? A rule's sound: of the programme of the picture (vs); a
 * rule's or a classic -map's: no audio description or commentary now; a pinned number: still that one */
static int slot_own(const DemuxArgs *d, const AVFormatContext *nf, int vs, int i, int k, const ReopenShape *old)
{
    PtvBindRule r;
    ReopenShape now;
    int j;
    reopen_shape_fill(&now, nf->streams[k]);
    if (!slot_exact(&now, old) || (now.type == AVMEDIA_TYPE_AUDIO && !avcodec_find_decoder(now.codec_id)))
        return 0;
    for (j = 0; j < d->n_audio; j++) {
        if (d->astream[j] != i)
            continue;
        if (track_rule(d, j, &r) ? !ptv_prog_member(nf, vs, k) || now_ad(&now, old) :
            !d->abind[j][0] ? now_ad(&now, old) : !pin_names(d, nf, &r, k) &&
                                                  (r.kind == PTV_BIND_INDEX || pin_stream(d, nf, &r) >= 0))
            return 0;                            /* (a pinned PID's take-over goes on only while the PID itself is not there) */
    }
    return 1;
}

/* is stream n in the programme a slot follows? */
static int slot_followed(const DemuxArgs *d, const AVFormatContext *nf, int n)
{
    unsigned i, k;
    for (i = 0; i < nf->nb_programs; i++)
        for (k = 0; nf->programs[i]->id == d->pmt_prog && k < nf->programs[i]->nb_stream_indexes; k++)
            if ((int)nf->programs[i]->stream_index[k] == n)
                return 1;
    return 0;
}

/* is stream n on the PID of a picture that was there beside a slot's own? */
static int slot_beside(const DemuxArgs *d, const AVFormatContext *nf, int n, unsigned old_nb, const ReopenShape *old)
{
    unsigned i;
    for (i = 0; i < old_nb; i++)
        if ((int)i != d->vstream && old[i].type == AVMEDIA_TYPE_VIDEO && old[i].id == nf->streams[n]->id)
            return 1;
    return 0;
}

/* the picture of a slot in nf (whatever its codec: T-428): in its programme, else of its codec, else the only one. Its PID first,
 * then a new PID (at its place, else the first), a picture that was there beside it last; one nothing decodes after every other
 * of the programme. -1 = none */
static int slot_picture(const DemuxArgs *d, const AVFormatContext *nf, unsigned nb, unsigned old_nb, const ReopenShape *old)
{
    const ReopenShape *was = &old[d->vstream];
    unsigned n;
    int best = 0, si = -1, videos[2] = { 0 };    /* all, those a decoder is there for */
    for (n = 0; n < nb; n++)
        if (nf->streams[n]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            videos[0]++;
            videos[1] += !!avcodec_find_decoder(nf->streams[n]->codecpar->codec_id);
        }
    for (n = 0; n < nb; n++) {
        const AVStream *st = nf->streams[n];
        const int fresh = !slot_beside(d, nf, n, old_nb, old), plays = !!avcodec_find_decoder(st->codecpar->codec_id);
        int sc;
        if (st->codecpar->codec_type != AVMEDIA_TYPE_VIDEO)
            continue;
        sc = 64 * slot_followed(d, nf, n);
        if (st->id == was->id)
            sc += 16;
        else if (sc || st->codecpar->codec_id == was->codec_id)
            sc += 2 + 4 * fresh + (fresh && (int)n == d->vstream);
        else if (videos[plays] == 1)
            sc = 1;
        if (sc && plays)
            sc += 32;
        if (sc > best) {
            best = sc;
            si = n;
        }
    }
    return si;
}

/* a slot's streams past nb are missing now: does it do without them? */
static int slot_tail_unused(const DemuxArgs *d, unsigned nb, unsigned old_nb)
{
    unsigned i;
    int pi;
    for (i = nb; i < old_nb; i++) {                    /* missing: a planned or declared copy waits for its stream (want_scan), what */
        if (reopen_decoded(d, i))                /* nobody uses is not missed */
            return 0;
        for (pi = 0; pi < d->n_pass; pi++)
            if (d->pass[pi].in_index == (int)i && !d->pass[pi].want_type && !d->pass[pi].declared)
                return 0;
    }
    return 1;
}

/* a mosaic slot was opened again as nf: is all it uses exactly where it was? (its copies: copy_stays) */
static int slot_in_place(const DemuxArgs *d, const AVFormatContext *nf, unsigned nb, unsigned old_nb, const ReopenShape *old)
{
    unsigned i;
    if (d->vstream < 0 || d->vstream >= (int)old_nb || slot_picture(d, nf, nb, old_nb, old) != d->vstream)
        return 0;                                /* (its PIDs can be another programme's now) */
    for (i = 0; i < FFMIN(nb, old_nb); i++) {
        const int type = nf->streams[i]->codecpar->codec_type;
        if (reopen_decoded(d, i) ? !slot_own(d, nf, d->vstream, i, i, &old[i]) :
            type != old[i].type &&               /* (its subtitles and data: copy_stays) */
            (type == AVMEDIA_TYPE_AUDIO || type == AVMEDIA_TYPE_VIDEO ||
             old[i].type == AVMEDIA_TYPE_AUDIO || old[i].type == AVMEDIA_TYPE_VIDEO))
            return 0;
    }
    return slot_tail_unused(d, nb, old_nb);
}

/* 2.4.3 T-710: the sound of old stream i is not there as it was: another one of its language and role, by the rule of the track
 * it feeds, that no other track has (inv = who has a stream). Several tracks on it: only one they all take. -1 = none */
static int slot_sound(const DemuxArgs *d, const AVFormatContext *nf, unsigned nb, int vs, int i, const int *inv)
{
    uint64_t mask = ptv_prog_mask(nf, vs);
    unsigned n;
    int j, si = -1;
    for (n = 0; n < 64; n++)
        if (n >= nb || (inv[n] >= 0 && reopen_decoded(d, inv[n])) ||
            !avcodec_find_decoder(nf->streams[n]->codecpar->codec_id))
            mask &= ~(1ULL << n);
    for (j = 0; j < d->n_audio; j++) {
        PtvBindRule r;
        PtvBindPick pk;
        if (d->astream[j] != i)
            continue;
        if (!mask || j >= 32 || !(d->aid_set >> j & 1) || !track_rule(d, j, &r) ||
            ptv_bind_audio_in(nf, FFMAX(d->rsync_slot, 0), &r, 1, mask, d->aid_lang[j], d->aid_role[j], &pk, 1, 0) != 1 ||
            (si >= 0 && si != pk.stream))
            return -1;
        si = pk.stream;
    }
    return si;
}

/* may new stream n play for old stream i (its tracks: astream) of a slot? */
static int slot_fits(const DemuxArgs *d, const AVFormatContext *nf, int vs, int i, int n, const ReopenShape *old, const int *inv)
{
    ReopenShape now;
    int j;
    if (nf->streams[n]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO || (inv[n] >= 0 && reopen_decoded(d, inv[n])) ||
        !avcodec_find_decoder(nf->streams[n]->codecpar->codec_id))
        return 0;
    reopen_shape_fill(&now, nf->streams[n]);
    for (j = 0; j < d->n_audio; j++) {
        PtvBindRule r;
        if (d->astream[j] != i || ptv_bind_parse(d->abind[j], &r) <= 0)
            continue;
        if (track_rule(d, j, &r) ? !ptv_prog_member(nf, vs, n) || now_ad(&now, old) : !pin_names(d, nf, &r, n))
            return 0;
    }
    return 1;
}

/* ... of no rule: a pin's is the one it names; a classic -map's one of its language, at its place if that one is, else anywhere
 * (no language says nothing). -1 = none */
static int slot_named(const DemuxArgs *d, const AVFormatContext *nf, unsigned nb, unsigned old_nb, int vs, int i,
                      const ReopenShape *old, const int *inv)
{
    ReopenShape now;
    PtvBindRule r;
    unsigned n;
    int j, pin = 0;
    for (j = 0; j < d->n_audio; j++)
        if (d->astream[j] == i) {
            if (track_rule(d, j, &r))
                return -1;
            pin |= ptv_bind_parse(d->abind[j], &r) > 0;
        }
    if (nb == old_nb && !pin) {
        reopen_shape_fill(&now, nf->streams[i]);
        if (!strcmp(now.lang, old->lang) && !now_ad(&now, old) && slot_fits(d, nf, vs, i, i, old, inv))
            return i;
    }
    for (n = 0; n < nb && (pin || *old->lang); n++) {
        reopen_shape_fill(&now, nf->streams[n]);
        if ((pin || (!strcmp(now.lang, old->lang) && !now_ad(&now, old))) && slot_fits(d, nf, vs, i, n, old, inv))
            return n;
    }
    return -1;
}

/* ... nor anywhere else: what is on its PID now, else, as many streams as before, what is at its place. Another language or none
 * there: a rule's track has it until its own comes (slot_stand_ins). Not for a rule: a sound of another programme, audio
 * description or commentary; nor for a pin: another PID / number. -1 = none */
static int slot_stand_in(const DemuxArgs *d, const AVFormatContext *nf, unsigned nb, unsigned old_nb, int vs, int i,
                         const ReopenShape *old, const int *inv)
{
    unsigned n;
    for (n = 0; n < nb; n++)
        if ((nf->streams[n]->id == old->id || nf->streams[n]->id == old->alias) && slot_fits(d, nf, vs, i, n, old, inv))
            return n;
    return nb == old_nb && slot_fits(d, nf, vs, i, i, old, inv) ? i : -1;
}

/* taken by the order, as every slot before 2.4.3: sounds and pictures at the same places; more or fewer streams only with what is
 * decoded on its own PIDs and nothing missed that is used. 1 = done, 0 = not so (perm, inv as they were) */
static int slot_by_place(const DemuxArgs *d, const AVFormatContext *nf, unsigned nb, unsigned old_nb, const ReopenShape *old,
                         int *perm, int *inv)
{
    unsigned i;
    for (i = 0; i < FFMIN(nb, old_nb); i++) {
        const int type = nf->streams[i]->codecpar->codec_type, id = nf->streams[i]->id;
        if (type != old[i].type && (type == AVMEDIA_TYPE_AUDIO || type == AVMEDIA_TYPE_VIDEO ||
                                    old[i].type == AVMEDIA_TYPE_AUDIO || old[i].type == AVMEDIA_TYPE_VIDEO))
            return 0;
        if (nb != old_nb && reopen_decoded(d, i) && id != old[i].id && id != old[i].alias)
            return 0;
    }
    if (!slot_tail_unused(d, nb, old_nb))
        return 0;
    for (i = 0; i < nb; i++)
        inv[i] = i < old_nb && nf->streams[i]->codecpar->codec_type == old[i].type ? (int)i : -1;
    for (i = 0; i < old_nb; i++)
        perm[i] = i < nb ? inv[i] : -1;
    return 1;
}

/* the stream that is just what old stream i was, for its tracks; -1 = none */
static int slot_same(const DemuxArgs *d, const AVFormatContext *nf, unsigned nb, int vs, int i, const ReopenShape *old)
{
    unsigned n;
    for (n = 0; n < nb; n++)
        if (slot_own(d, nf, vs, i, n, old))
            return n;
    return -1;
}

/* by the order: does a rule's sound stay at its place? In its language, of the programme, no audio description now, and its own
 * stream is nowhere (another one of that language, better by the rule, may never send a packet: rule_rebind waits for that) */
static int slot_stays(const DemuxArgs *d, const AVFormatContext *nf, unsigned nb, int vs, int i, const ReopenShape *old)
{
    ReopenShape now;
    PtvBindRule r;
    int j;
    reopen_shape_fill(&now, nf->streams[i]);
    for (j = 0; j < d->n_audio; j++)
        if (d->astream[j] == i && !track_rule(d, j, &r))
            return 0;
    return now.type == AVMEDIA_TYPE_AUDIO && !strcmp(no_und(now.lang), no_und(old->lang)) && ptv_prog_member(nf, vs, i) &&
           !now_ad(&now, old) && slot_same(d, nf, nb, vs, i, old) < 0;
}

/* does a slot use the sound of old stream i (-1 = any) by its number (a classic -map, a:index=)? */
static int slot_by_number(const DemuxArgs *d, const ReopenShape *old, int i)
{
    PtvBindRule r;
    int j, si;
    for (j = 0; j < d->n_audio; j++)
        if ((si = d->astream[j]) >= 0 && (i < 0 || si == i) &&
            (ptv_bind_parse(d->abind[j], &r) <= 0 || r.kind == PTV_BIND_INDEX))
            return 1;
    for (j = 0; j < d->n_pass; j++)
        if ((si = d->pass[j].in_index) >= 0 && (i < 0 || si == i) && old[si].type == AVMEDIA_TYPE_AUDIO &&
            (d->pass[j].want_any == 1 || d->pass[j].want_any == 3))
            return 1;
    return 0;
}

/* 2.4.3 T-710: a mosaic slot is back and not all it uses is where it was (T-707: a stream ahead of it is enough): found by PID as
 * a single input's (reopen_match), a sound also by its rule. Was: only the old layout, tried for good, the cell on bars.
 * Where the order fits (what 2.4.2 took) it is taken: the picture and the copies stay at their places, nothing is waited for, only
 * a rule's or a pinned PID's sound that is not at its place is looked for. Not so when the picture is elsewhere for certain (its PID; its
 * programme, its place is in another; nothing decodes what is at its place; a new one, its place has one that was beside it), but for a sound used by its number: that means the place, whatever is there.
 * (was = old with its streams as they were: old has a taken-over sound on its new PID)
 * Returns how many of its sounds and unplanned copies are not there, <0 = its picture is not, or a sound nothing could bind
 * again (a classic -map) */
static int slot_match(const DemuxArgs *d, const AVFormatContext *nf, unsigned nb, unsigned old_nb, const ReopenShape *old,
                      const ReopenShape *was, int *perm, int *inv)
{
    unsigned i;
    int j, pi, si, vs, pass, order, miss = 0;
    if (d->vstream < 0 || d->vstream >= (int)old_nb)
        return AVERROR(EINVAL);
    vs    = slot_picture(d, nf, nb, old_nb, old);
    order = (vs < 0 || vs == d->vstream || slot_by_number(d, was, -1) ||
             !(nf->streams[vs]->id == was[d->vstream].id ||
               (d->vstream < (int)nb && avcodec_find_decoder(nf->streams[vs]->codecpar->codec_id) &&
                !avcodec_find_decoder(nf->streams[d->vstream]->codecpar->codec_id)) || (slot_followed(d, nf, vs) && !slot_followed(d, nf, d->vstream)) ||
               (d->vstream < (int)nb && slot_beside(d, nf, d->vstream, old_nb, was) && !slot_beside(d, nf, vs, old_nb, was)))) &&
            slot_by_place(d, nf, nb, old_nb, was, perm, inv);
    if (order)
        vs = d->vstream;
    if (vs < 0)
        return AVERROR(EINVAL);
    for (i = 0; i < old_nb; i++)                 /* (not by the order alone; a copy: copy_stays) */
        if (perm[i] >= 0 && (perm[i] == vs || (int)i == d->vstream ||
                             (reopen_decoded(d, i) && !(order && slot_by_number(d, was, i)) &&
                              !slot_own(d, nf, vs, i, perm[i], &old[i]) && !(order && slot_stays(d, nf, nb, vs, i, &old[i])))))
            perm[i] = inv[perm[i]] = -1;
    perm[d->vstream] = vs;
    inv[vs] = d->vstream;
    for (pass = 0; pass < 2; pass++)             /* every sound's own first, then what stands in for it */
        for (i = 0; i < old_nb; i++) {
            if (perm[i] >= 0 || !reopen_decoded(d, i))
                continue;
            si = pass ? slot_stand_in(d, nf, nb, old_nb, vs, i, &old[i], inv) : slot_same(d, nf, nb, vs, i, &old[i]);
            if (!pass && si >= 0 && inv[si] >= 0 && reopen_decoded(d, inv[si]))
                si = -1;
            if (!pass && si < 0 && (si = slot_sound(d, nf, nb, vs, i, inv)) < 0)
                si = slot_named(d, nf, nb, old_nb, vs, i, &old[i], inv);
            if (si >= 0 && order && inv[si] >= 0 && slot_by_number(d, was, inv[si]))
                si = -1;                         /* a copy has that place by its number */
            if (si < 0) {
                for (j = 0; j < d->n_audio && pass; j++)
                    if (d->astream[j] == (int)i && !d->abind[j][0])
                        return AVERROR(EINVAL);
                miss += pass;
                continue;
            }
            if (inv[si] >= 0)
                perm[inv[si]] = -1;              /* (no track plays that one; a copy of it waits) */
            perm[i] = si;
            inv[si] = i;
        }
    for (si = 0; si < (int)nb; si++)             /* a sound that is left over in the place of one nobody used: the open range */
        for (i = 0; i < old_nb && inv[si] < 0 &&     /* reaches it, rule_rebind sees it if the one bound never sends */
                    nf->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO; i++)
            if (perm[i] < 0 && was[i].type == AVMEDIA_TYPE_AUDIO && !reopen_consumed(d, i)) {
                perm[i] = si;
                inv[si] = i;
            }
    for (pi = 0; pi < d->n_pass; pi++) {
        si = d->pass[pi].in_index;
        miss += si >= 0 && si < (int)old_nb && perm[si] < 0 && !reopen_decoded(d, si) && !d->pass[pi].want_type &&
                !d->pass[pi].declared;
    }
    return order ? 0 : miss;
}

/* 2.4.3 T-710: is the sound of a slot's track of another language or role than the track had, or of none? -1 = nothing to say */
static int slot_stands_in(const DemuxArgs *d, int j)
{
    PtvBindRule r;
    int role;
    char l[8];
    const int plan = d->aplan >> j & 1, rule = track_rule(d, j, &r);
    const char *own = plan ? d->aplan_lang[j] : d->aid_set >> j & 1 ? d->aid_lang[j] : "";
    if (d->astream[j] < 0 || !*own || (!plan && !*no_und(own)) || !(rule || (plan && ptv_bind_parse(d->abind[j], &r) <= 0)) ||
        ptv_bind_ident(d->ifmt, FFMAX(d->rsync_slot, 0), d->astream[j], l, &role) < 0)
        return -1;
    return strcmp(l, own) || role != (plan ? d->aplan_role[j] : d->aid_role[j]);
}

/* a slot was opened again: what stands in does so until its track's own sound comes (standby_adopt) */
static void slot_stand_ins(DemuxArgs *d)
{
    int j, fb;
    d->a_orphan = 0;                             /* (of the old source: judged anew) */
    d->a_sent = 0;
    for (j = 0; j < d->n_audio; j++)             /* a source that comes and goes adds up; its own sound has 1 s to come first */
        d->a_miss_us[j] = av_clip64(d->a_miss_us[j], 0, FFMAX(g_lost_after_us - 1000000, 0));
    for (j = 0; j < d->n_audio && j < 32; j++) {
        if ((fb = slot_stands_in(d, j)) < 0)
            continue;
        if (!fb && (d->aplan_fb & d->aplan) >> j & 1)
            d->aid_set &= ~(1u << j);            /* the planned one instead of what stood in */
        d->aplan_fb = (d->aplan_fb & ~(1u << j)) | (unsigned)fb << j;
        d->a_stood |= d->aplan_fb & 1u << j;
    }
}

static int demux_reopen_once(DemuxArgs *d, unsigned old_nb, ReopenShape *old)
{
    AVFormatContext *nf = NULL;
    AVDictionary *o2 = NULL;
    int r;
    unsigned i, nb, extra = 0;
    int renum = 0, resized = 0, dcl = d->single && decl_any(d), *pm_inv = NULL, *pm = NULL;
    uint64_t rn_keep = d->reopen_new;          /* T-620 re-check M2: take-over candidates survive a reopen */
    uint64_t gn_keep = d->grow_new;            /* T-691: the same */
    uint64_t rn_seed = 0;                      /* Fable L-a: paired new PIDs join the program clock */
    for (r = 0; r < d->n_audio; r++)           /* 2.4.3 T-710: gone before a sound's first packet: its decoder is of the old codec */
        if (!d->acodec[r] && d->astream[r] >= 0 && d->astream[r] < (int)old_nb)
            d->acodec[r] = old[d->astream[r]].codec_id;
    if (!(nf = avformat_alloc_context()))
        return AVERROR(ENOMEM);
    if (d->single)
        nf->interrupt_callback = (AVIOInterruptCB){ ptv_src_interrupt, NULL };
    else
        nf->interrupt_callback = (AVIOInterruptCB){ mv_reopen_interrupt, NULL };
    av_dict_copy(&o2, d->reopen_opts, 0);
    r = avformat_open_input(&nf, d->url, NULL, &o2);
    av_dict_free(&o2);
    if (r < 0)
        return r;
    r = ptv_find_stream_info(nf);   /* pre19.1: tolerant AUDIO probe (same as the initial open) */
    if (r < 0)
        goto bad;
    nf->max_probe_packets = 1;      /* 1.2.2 T-073: no codec probe for streams born after the open */
    r = d->single ? PTV_REOPEN_RESHAPED : AVERROR(EINVAL);
    /* lavf adds a synthetic EPG stream (PID 0x12, in no program) when an EIT section arrives within the probe: RAV
     * (cor-3, 2026-10-13) came back from a 57 s video outage with video / audio / SCTE-35 as before plus that stream,
     * read as RESHAPED and restarted (~25 s dark). Trailing EPG streams beyond the open layout are ignored like any
     * stream born after the open (T-064: their packets are dropped before anything indexes them) */
    nb = nf->nb_streams;
    while (nb > old_nb && nf->streams[nb - 1]->codecpar->codec_id == AV_CODEC_ID_EPG)
        nb--;
    reopen_alias_pick(d, nf, nb, old_nb, old);

    /* 2.3 T-620: a single input finds its streams by PID; the same streams at the same indices (or a renumber in place, a
     * tail missing, streams added at the end) = the index checks below, exactly as before. PTV_NO_REOPEN_PIDMATCH=1 = off */
    if (d->single ? !getenv("PTV_NO_REOPEN_PIDMATCH") : !slot_in_place(d, nf, nb, old_nb, old)) {
        int *perm = av_malloc_array(FFMAX(old_nb, 1) + FFMAX(nb, 1), sizeof(*perm)), *inv, ident = d->single, moved = 0, waits = 0;
        int miss = 0;
        if (!perm) {
            r = AVERROR(ENOMEM);
            goto bad;
        }
        inv = perm + FFMAX(old_nb, 1);
        /* Codex review (T-620) H2: an audio taken over in-process (T-484: the bound stream's packets come from a new PID) is
         * matched on the PID it really rides; that physical stream claims nothing on its own */
        ReopenShape *sh = av_malloc_array(FFMAX(old_nb, 1), sizeof(*sh));
        if (!sh) {
            av_free(perm);
            r = AVERROR(ENOMEM);
            goto bad;
        }
        memcpy(sh, old, old_nb * sizeof(*sh));
        for (i = 0; i < old_nb; i++) {
            unsigned k2;
            if (old[i].alias < 0)
                continue;
            ident = 0;                        /* re-check M1: the old index checks compare the logical stream's PID */
            for (k2 = 0; k2 < old_nb; k2++)
                if (k2 != i && old[k2].id == old[i].alias) {
                    sh[k2].id   = -1;
                    sh[k2].type = (uint8_t)AVMEDIA_TYPE_NB;   /* matches no stream */
                }
            sh[i].alias = old[i].id;          /* tried second (the source moved back during the outage) */
            sh[i].id    = old[i].alias;
            memcpy(sh[i].lang, old[i].alias_lang, sizeof sh[i].lang);       /* each PID with its own language */
            memcpy(sh[i].alias_lang, old[i].lang, sizeof sh[i].alias_lang);
        }
        renum = reopen_match(nf, nb, old_nb, sh, perm, inv);
        if (!d->single && (miss = slot_match(d, nf, nb, old_nb, sh, old, perm, inv))) {   /* T-710: 10 s of this layout, as T-424 */
            uint64_t sig = 1;
            int64_t now = av_gettime_relative();
            for (i = 0; i < nb; i++) {
                ReopenShape s;
                reopen_shape_fill(&s, nf->streams[i]);
                if (s.codec_id == AV_CODEC_ID_EPG)       /* (lavf's own, there or not) */
                    continue;
                sig = sig * 31 + s.id;
                for (const char *l = s.lang; *l; l++)
                    sig = sig * 31 + *l;
            }
            if (!d->short_wc || d->short_sig != sig) {
                d->short_wc  = now;
                d->short_sig = sig;
            }
            if (miss < 0 || now - d->short_wc < 10000000) {
                av_free(sh);
                av_free(perm);
                goto bad;
            }
        }
        for (i = 0; i < old_nb && !d->single; i++)
            sh[i].type = old[i].type;             /* (a taken-over PID's own stream can have a track again) */
        for (i = 0; i < old_nb && ident; i++)
            ident = perm[i] == (int)i || (perm[i] < 0 && i >= nb);   /* (0 already with an active take-over) */
        if (!ident) {
            uint64_t rn_pair = 0;                 /* Fable L-a: an unconsumed audio paired with ANOTHER PID = a new stream */
            for (i = 0; i < old_nb; i++)
                if (perm[i] >= 0 && perm[i] < 64 && old[i].type == AVMEDIA_TYPE_AUDIO && !reopen_consumed(d, i) &&
                    nf->streams[perm[i]]->id != sh[i].id)
                    rn_pair |= 1ULL << perm[i];
            for (int pi = 0; pi < d->n_pass && !d->single; pi++) {
                const int si = d->pass[pi].in_index;
                if (si < 0 || si >= (int)old_nb || perm[si] < 0 ||
                    copy_stays(d, nf, &d->pass[pi], perm[d->vstream], perm[si], &old[si]))
                    continue;                    /* (not found: below) */
                pthread_mutex_lock(&d->pass_lock);
                pass_release(&d->pass[pi]);
                pthread_mutex_unlock(&d->pass_lock);
            }
            r = reopen_by_pid(d, nf, nb, old_nb, sh, perm, inv, &renum, dcl, &resized, &moved, &waits);
            if (r < 0) {
                if (!d->single)
                    r = AVERROR(EINVAL);
                av_free(sh);
                av_free(perm);
                goto bad;
            }
            /* Codex fix re-check M1: a replacement audio past the 64-bit masks (a large mux) is seeded too — inv = -2 */
            for (i = 0; i < old_nb; i++)
                if (perm[i] >= 64 && perm[i] < d->nb_streams_open && sh[i].type == AVMEDIA_TYPE_AUDIO &&
                    !reopen_consumed(d, perm[i]) && nf->streams[perm[i]]->id != sh[i].id)
                    inv[perm[i]] = -2;
            av_free(sh);
            d->short_wc = 0;
            if (!d->single)
                d->a_stood = UINT32_MAX;          /* a sound chosen anew can stop again: then what flows, as before its choice */
            for (i = 0; i < nb && d->single; i++)
                extra += inv[i] == -1 && nf->streams[i]->codecpar->codec_id != AV_CODEC_ID_EPG;   /* Fable L-f; -2 = a
                                                                     * replacement past the masks, no extra stream */
            if (!d->single)
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d came back with another stream layout (%u streams, was %u) — what the "
                       "cell uses found by PID, language and rule%s\n", d->rsync_slot, nb, old_nb,
                       miss ? "; what is not there after 10 s is chosen again as it comes" : "");
            else if (moved)
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 came back with its streams in another order (%d mapped stream%s "
                       "on a new index%s%s) — matched by PID, resumed in-process\n", moved, moved == 1 ? "" : "s",
                       renum ? ", renumbered" : "", waits ? ", declared tracks waiting for their source" : "");
            else                                 /* Fable candidate review L2: an audio take-over kept, nothing moved */
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 came back matched by PID (the mapped streams at their indices%s%s) "
                       "— resumed in-process\n", renum ? ", renumbered" : "",
                       waits ? ", declared tracks waiting for their source" : "");
            if (d->nb_streams_open < 64)     /* Fable candidate review M1: only inside the kept range (the arrays' room) */
                rn_pair &= (1ULL << d->nb_streams_open) - 1;
            rn_keep = rn_pair;
            rn_seed = rn_pair;
            gn_keep = 0;
            for (i = 0; i < old_nb && i < 64; i++)
                if (perm[i] >= 0 && perm[i] < 64) {
                    rn_keep |= (d->reopen_new >> i & 1) << perm[i];
                    gn_keep |= (d->grow_new   >> i & 1) << perm[i];
                }
            pm = perm;                        /* freed after the swap (the new streams inside the range are seeded) */
            pm_inv = inv;
            goto accepted;
        }
        av_free(sh);
        av_free(perm);
        renum = 0;
    }

    /* 2.2.1 T-476 (owner 2026-11-15: a reshaped return rejoins in-process, like a professional encoder keeping its
     * configured outputs): streams beyond the open layout are ignored like any stream born after the open (T-064 drops
     * their packets) — the mapped ones carry on. Only when the ones there before keep their PIDs: a renumber AND new
     * streams together could put a new track at a mapped index (stays RESHAPED). Was: exit 4 (~25-40 s dark) */
    if (nb > old_nb) {
        /* a mosaic slot too (T-554): one inserted ahead of what it uses fails the PID check below, one at the end harms
         * nothing (rc8 retried every new sound: a slot that came back without its unused second sound, and then with it
         * again after the next outage, stayed on bars) */
        extra = nb - old_nb;
        nb = old_nb;
    }
    /* 2.2 (spec §6 / E9): a PID renumber with the layout unchanged — the same streams in the same order, the same
     * languages, the same video codec and size — is the same source (the video moved to a new PID, a provider's mux
     * renumbered): resumed like an outage, the -map indices still point at the same content (the output PIDs are
     * content-keyed). A reordered or changed layout stays RESHAPED (exit 4 for a re-probe). Was: any PID change = exit 4 */
    for (i = 0; i < nb && d->single; i++) {      /* (a slot: slot_in_place) */
        ReopenShape now;
        reopen_shape_fill(&now, nf->streams[i]);
        if (now.type != old[i].type)
            goto bad;
        if (now.id != old[i].id)
            renum++;
        if (d->single && reopen_is_copy(d, i) && now.codec_id != old[i].codec_id) {   /* Codex fix re-check L1 */
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 copied pid 0x%x came back as pid 0x%x %s (was %s)\n", old[i].id,
                   now.id, avcodec_get_name(now.codec_id), avcodec_get_name(old[i].codec_id));
            goto bad;
        }
        if (d->single &&
            ((strcmp(now.lang, old[i].lang) && !(dcl && now.type == AVMEDIA_TYPE_AUDIO)) ||
             (now.type == AVMEDIA_TYPE_AUDIO && now.id != old[i].id && now.id != old[i].alias && reopen_consumed(d, i) &&
              PTV_ROLE_GAINS(now.role, old[i].role) && !(dcl && reopen_decl_track(d, i))) ||   /* 2nd re-check H1: a
              * renumbered mapped audio gains no role; the same PID may (a probe derives AC-3 roles from bsmod or not) */
             (now.type == AVMEDIA_TYPE_VIDEO && now.codec_id != old[i].codec_id) ||
             (reopen_is_copy(d, i) && now.codec_id != old[i].codec_id)))   /* T-620 re-check H2: a copy keeps its codec */
            goto bad;                        /* 2.3 T-543: a declared channel re-assigns its audio by language below */
        /* 2.2.1 T-476: a new video size is fitted in-process like a mid-stream size switch (T-406), not a re-probe */
        if (d->single && now.type == AVMEDIA_TYPE_VIDEO && now.w && old[i].w && (now.w != old[i].w || now.h != old[i].h))
            resized = 1;
    }
    if (extra && renum)
        goto bad;
    /* 2.1 T-424: fewer streams, the ones there as before = the source is not complete yet, not reshaped. A provider's
     * encoder restart came back with video + audio and its SCTE-35 PID a moment later (cor-3 Fintech_247, ~1/day): read
     * as RESHAPED, exit 4, the wrapper's re-probe found the same three streams — ~40 s dark for nothing. Retried as a
     * failed attempt; still short after 10 s = a real change (exit 4 as before) */
    if (nb < old_nb) {   /* 2.2 D37: only declared tracks (-map d:scte35) missing = the source as configured, not incomplete */
        unsigned m;
        int pi, decl = 1;
        for (m = nb; m < old_nb && decl && d->single; m++) {   /* (a slot: slot_in_place has judged them) */
            for (pi = 0, decl = 0; pi < d->n_pass && !decl; pi++)
                decl = d->pass[pi].declared && (d->pass[pi].in_index == (int)m ||
                       (d->pass[pi].want_sub &&      /* T-554: one it let go before */
                        old[m].type == AVMEDIA_TYPE_SUBTITLE && !reopen_consumed(d, (int)m)));
            if (!decl && dcl)                  /* 2.3 T-543: missing audio of a declared channel — re-assigned below */
                decl = old[m].type == AVMEDIA_TYPE_AUDIO;
            for (pi = 0; pi < d->n_audio && decl; pi++)   /* T-554: a sound that is transcoded too: that track must be able to wait */
                decl = d->astream[pi] != (int)m || dcl || (g_standby_start && d->single && d->abind[pi][0]);
        }
        if (decl) {
            pthread_mutex_lock(&d->pass_lock);    /* T-620 re-check M3: the master scans in_index under it */
            for (pi = 0; pi < d->n_pass; pi++)
                if ((d->pass[pi].declared || !d->single) && d->pass[pi].in_index >= (int)nb)
                    pass_release(&d->pass[pi]);
            pthread_mutex_unlock(&d->pass_lock);
            for (pi = 0; pi < d->n_audio && !dcl; pi++)
                if (d->astream[pi] >= (int)nb)
                    track_waits(d, pi);
            int miss_a = 0, miss_d = 0, miss_u = 0;
            for (m = nb; m < old_nb; m++) {
                if (!d->single && (old[m].type == AVMEDIA_TYPE_AUDIO || old[m].type == AVMEDIA_TYPE_VIDEO)) miss_u++;
                else if (old[m].type == AVMEDIA_TYPE_AUDIO) miss_a++;
                else                                   miss_d++;
            }
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d came back without %s%s%s (%u of %u streams) — %s\n",
                   FFMAX(d->rsync_slot, 0), miss_d ? "its declared copies (SCTE-35, subtitles)" : "", miss_d && miss_a ? " and " : "",
                   miss_a ? "declared-audio sources" : miss_u && !miss_d ? "a sound it does not use" : "", nb, old_nb,
                   miss_a ? "the declared tracks are assigned again, their PIDs stay" : !miss_d ? "resumed" :
                            "their PIDs stay, empty until the source sends them again");
            d->nb_streams_open = nb;
            ptv_tl_shrink(d->tl, nb, d->vstream);   /* its slots past nb = streams that have not started */
            for (m = nb; m < old_nb && m < (unsigned)d->nb_streams_cap; m++)   /* ... a missing sound's or picture's clock */
                if (old[m].type == AVMEDIA_TYPE_AUDIO || old[m].type == AVMEDIA_TYPE_VIDEO)   /* state is not the next one's */
                    stream_clear(d, m);                                        /* that comes at its index */
            if (nb < 64) {                       /* nor is its mark as a take-over candidate */
                rn_keep &= (1ULL << nb) - 1;
                gn_keep &= (1ULL << nb) - 1;
            }
            old_nb = nb;
        }
    }
    if (nb < old_nb) {
        int64_t now = av_gettime_relative();
        if (!d->short_wc) {
            d->short_wc = now;
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 came back incomplete (%u of %u streams, the ones there as "
                   "before) — retrying for up to 10 s before calling it reshaped\n", nb, old_nb);
        }
        if (now - d->short_wc < 10000000)
            r = AVERROR(EAGAIN);
        goto bad;
    }
    d->short_wc = 0;
    if (renum)
        av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 came back with %d of its %u streams on new PIDs, the layout unchanged — "
               "resumed (the same source renumbered)\n", renum, nb);
    for (i = 0; i < d->n_pass && !d->single; i++) {   /* T-554: a cell's copies are found by what they carry, not by their place */
        const int si = d->pass[i].in_index;
        ReopenShape now;
        if (si < 0 || si >= (int)nb || copy_stays(d, nf, &d->pass[i], d->vstream, si, &old[si]))
            continue;
        reopen_shape_fill(&now, nf->streams[si]);
        av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d copied pid 0x%x came back as pid 0x%x %s %s (was %s %s) — its output waits "
               "for its own stream\n", FFMAX(d->rsync_slot, 0), old[si].id, now.id, avcodec_get_name(now.codec_id), now.lang,
               avcodec_get_name(old[si].codec_id), old[si].lang);
        pthread_mutex_lock(&d->pass_lock);
        pass_release(&d->pass[i]);
        pthread_mutex_unlock(&d->pass_lock);
        ptv_tl_drop(d->tl, si);                  /* what the timeline holds of the old one is nobody's */
    }
    for (i = 0; i < nb && !d->single; i++)       /* nor a packet of a subtitle or data stream no copy carries: one may be bound here */
        if (old[i].type != AVMEDIA_TYPE_VIDEO && old[i].type != AVMEDIA_TYPE_AUDIO && !reopen_consumed(d, i))
            ptv_tl_drop(d->tl, i);
accepted:
    if (extra || resized)
        av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d came back reshaped%s%s — rejoined in-process: the mapped streams carry "
               "on%s\n", d->rsync_slot > 0 ? d->rsync_slot : 0, extra ? " (more streams than at the start)" : "",
               resized ? " (a new video size)" : "",
               !extra ? "" : dcl ? ", the new ones are ignored unless a declared track takes one ([PTV-DECL])" :
                                   ", the new ones are ignored");
    d->ifmt = nf;
    if (d->ifmt_home) *d->ifmt_home = nf;      /* teardown close target follows the swap */
    d->pmt_seen = 0;                           /* T-003: the new open's PMT is the reference */
    d->pmt_reacq_wc = 0;
    d->cc_raw_dts = AV_NOPTS_VALUE;            /* T-326: a new open's labels are a new domain */
    d->reopen_cnt++;
    if (d->rsync_slot >= 0 && d->rsync_slot < PTV_MAX_INPUT)   /* rider (a), rr191 F3: the ASTAMP
                                                                * extrapolation carry must not span the reopen */
        atomic_store_explicit(&g_reopen_wc[d->rsync_slot], av_gettime_relative(), memory_order_relaxed);
    memset(d->amove_to, 0, sizeof(d->amove_to));     /* 2.2.1 T-484: new demuxer, new stream indices */
    memset(d->amove_from, 0, sizeof(d->amove_from));
    memset(d->amove_alt, 0, sizeof(d->amove_alt));
    d->amove_clip = d->amove_ended = 0;
    memset(d->amove_seen, 0, sizeof(d->amove_seen));
    memset(d->amove_last, 0, sizeof(d->amove_last));
    memset(d->amove_run, 0, sizeof(d->amove_run));
    memset(d->a_gone_wc, 0, sizeof(d->a_gone_wc));
    memset(d->sb_first, 0, sizeof(d->sb_first));
    memset(d->sb_last, 0, sizeof(d->sb_last));
    ptv_tl_reopened(d->tl);
    d->vmove_wc = 0;
    memset(d->tko_ok, 0, sizeof(d->tko_ok));         /* 2.3 T-608: a new demuxer's labels are a new domain */
    memset(d->tko_phys, 0xff, sizeof(d->tko_phys));
    memset(d->late_wc, 0, sizeof(d->late_wc));        /* 2.3 T-543 (merged review L1): evidence of the old open */
    d->a_seeded = 0;
    d->reopen_new = rn_keep;
    d->grow_new   = gn_keep;
    for (i = 0; i < 64 && rn_seed; i++)
        if (rn_seed >> i & 1)
            audio_seed(d, i);
    if (pm) {                                  /* T-620: a new stream inside the kept range enters it like a grown one */
        for (i = 0; i < (unsigned)d->nb_streams_open && i < nb; i++)
            if (pm_inv[i] == -2)
                audio_seed(d, i);             /* a replacement past the masks: the program clock, nothing of the old PID */
            else if (pm_inv[i] < 0) {
                /* Fable M1: a new audio joins the program clock now (a later re-bind or take-over to it keeps the
                 * accumulated offset) and stays a T-484 take-over candidate like a late-born stream */
                if (nf->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
                    audio_seed(d, i);
                    if (i < 64)
                        d->reopen_new |= 1ULL << i;
                }
                open_seed(d, i);
            }
        av_freep(&pm);
    }
    if (dcl)
        decl_reconcile(d);                     /* 2.3 T-543 (design step 7): before any packet of the new open */
    if (!d->single) {
        slot_stand_ins(d);
        d->v_wait_wc = av_gettime_relative();    /* its picture's PID may be listed and never sent: video_take_over */
    }
    for (i = 0; i < FFMIN(nb, d->nb_streams_open) && !d->single; i++)   /* a cell's declared SCTE-35 PID that waits (a stream past
                                                * these: with its first packet) */
        if (nf->streams[i]->codecpar->codec_id == AV_CODEC_ID_SCTE_35 && in_a_pmt(nf, i))
            open_seed(d, i);
    d->decl_lost = 0;
    av_log(NULL, AV_LOG_WARNING,
           "[PTV-REOPEN] input '%s' re-opened after read failure (#%"PRId64") — resuming as a "
           "fresh join (slate/recovery machinery downstream)\n", d->url, d->reopen_cnt);
    return 0;
bad:
    if (r == PTV_REOPEN_RESHAPED)
        av_log(NULL, AV_LOG_ERROR, "[PTV-SRC] in0 came back RESHAPED (%u streams, was %u): a mapped stream is gone or "
               "changed its type, language, role (audio), video codec, time base or (a copy) its codec, or the PIDs moved "
               "together with new streams — on %s\n",
               nf->nb_streams, old_nb, d->url);   /* T-486: a PID move alone, a new size, added streams rejoin (rc7) */
    avformat_close_input(&nf);
    return r;
}

static void by_count_gap(DemuxArgs *d, int64_t gap, int64_t now);   /* 2.0.0-pre4, defined below */
static void door_arrived(DemuxArgs *d, int si, int64_t nw);          /* 2.0.0-pre20 T-364, defined below */
static void door_erase(DemuxArgs *d, const AVStream *vst, int64_t vb);   /* 2.0.2 T-398, defined below */

/* 2.0.0 T-345: raw (a video packet after a gap) is still on the pre-gap timeline: 0..500 ms past ref (33-bit wrap) */
static int src_tail_more(const AVStream *vst, int64_t raw, int64_t ref)
{
    int64_t delta = raw - ref;
    if (vst->pts_wrap_bits > 0 && vst->pts_wrap_bits < 63) {
        int64_t m = 1LL << vst->pts_wrap_bits;
        delta &= m - 1;
        if (delta >= m >> 1) delta -= m;
    }
    delta = av_rescale_q(delta, vst->time_base, AV_TIME_BASE_Q);
    return delta >= 0 && delta < 500000;
}

/* 2.0.2 T-386 (spec §9 late join): a deferred mosaic slot's source arrived — set up what the start-up does for a live
 * slot (per-stream state, video stream, LAYERA buffer), resolve each of its tracks' -map specifier, and hand the
 * decoders over to the decode / audio threads through their own queues (BIND sentinels: every AudioState / DecodeCtx
 * write stays on its owner thread). A later outage of the slot takes the normal reopen. */
static int audio_bind_send(DemuxArgs *d, AVFormatContext *f, int j, int si);

/* the video decoder for f's stream vs, handed to the decode thread ahead of the stream's next packet (a deferred slot's
 * first bind; 2.2 T-428 a codec change on the bound stream) */
static int video_bind_send(DemuxArgs *d, AVFormatContext *f, int vs)
{
    AVPacket *bp = av_packet_alloc();
    PtvSlotBind *b = av_mallocz(sizeof(*b));
    if (!bp || !b || !(b->par = avcodec_parameters_alloc()) ||
        avcodec_parameters_copy(b->par, f->streams[vs]->codecpar) < 0) {
        if (b) avcodec_parameters_free(&b->par);
        av_free(b); av_packet_free(&bp);
        return AVERROR(ENOMEM);
    }
    b->tb  = f->streams[vs]->time_base;
    b->avg = f->streams[vs]->avg_frame_rate;
    b->layout_n = ptv_layout_bind(FFMAX(d->rsync_slot, 0));
    bp->opaque = b;
    bp->flags |= PTV_PKT_FLAG_SLOT_BIND;
    if (av_thread_message_queue_send(d->video_q, &bp, 0) < 0) {
        avcodec_parameters_free(&b->par); av_free(b); av_packet_free(&bp);
        return AVERROR_EXIT;
    }
    d->vcodec = f->streams[vs]->codecpar->codec_id;
    return 0;
}

/* 2.2.3 T-533: the video moved to stream ni — it continues the bound stream's timeline. Every per-stream state the unwrap
 * and the timeline keep (the program offset k inside wrap_off, the wrap and wall references, the edit ledger the sync
 * check reads, the path) moves with it, as the audio's take-over keeps its stream's; a label difference at the move is
 * then an ordinary timeline event. Was: ni started from zero — after a program event (cow-1 Western_Bound_Int 2026-11-23,
 * an SSAI break: -120.1 s erased, k +120.1 s, then video and audio to new PIDs 5 s later) the video ran 120 s behind the
 * program clock while the audio, on its own stream's offset, stayed on it: the sound placed +100..+119 s, 30 s of
 * silence, sync_check restarts */
static void video_follow(DemuxArgs *d, int was, int ni)
{
    AVRational tf = d->ifmt->streams[was]->time_base, tt = d->ifmt->streams[ni]->time_base;
    d->wrap_off[ni] = av_rescale_q(d->wrap_off[was], tf, tt);
    d->wrap_last[ni] = d->wrap_last[was] == AV_NOPTS_VALUE ? AV_NOPTS_VALUE : av_rescale_q(d->wrap_last[was], tf, tt);
    d->wrap_wall_last[ni] = d->wrap_wall_last[was];
    if (d->ts_outl)         d->ts_outl[ni]         = d->ts_outl[was];
    if (d->edit_us)         d->edit_us[ni]         = d->edit_us[was];
    ptv_tl_follow(d->tl, was, ni);
}

/* 2.0.2 T-387 / 2.2 / 2.2.3 T-533: stream si (video, not the bound one) delivers while the bound video is silent >= 2 s:
 * after 25 such packets the video has moved — taken over in-process (a decoder for it ahead of its next packet, the
 * picture resumes at its next keyframe). Since T-533 also a stream followed before: the source moving BACK (an SSAI break
 * ends on the PIDs it left; was: those packets were dropped, the picture dark until the 30 s LOST reopen). Returns 1 when
 * taken over, 0 when not (yet); no decoder to bind = the reopen, as before */
static int video_take_over(DemuxArgs *d, int si)
{
    int64_t now = av_gettime_relative(), last = d->v_last_wc ? d->v_last_wc : d->v_wait_wc;
    int was = d->vstream;
    if (!d->reopen || d->vmove_force || was < 0 || si == was ||
        d->ifmt->streams[si]->codecpar->codec_type != AVMEDIA_TYPE_VIDEO)
        return 0;
    if (!last || now - last < 2000000 ||
        (!d->v_last_wc && !ptv_prog_member(d->ifmt, was, si))) {     /* T-710: its picture is only late, this is another's */
        d->vmove_n = 0;
        return 0;
    }
    if (++d->vmove_n < 25)
        return 0;
    if (si < d->nb_streams_cap && video_bind_send(d, d->ifmt, si) >= 0) {
        av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] input '%s': video moved to pid 0x%x (pid 0x%x silent %.1f s) — "
               "taken over in-process, the picture resumes at its next keyframe\n", d->url, d->ifmt->streams[si]->id,
               d->ifmt->streams[was]->id, (now - last) / 1e6);
        ptv_tl_grow(d->tl, si + 1);
        video_follow(d, was, si);
        d->vstream = si;
        if (d->in) d->in->vstream = si;
        d->vmove_n = 0;
        d->v_last_wc = now;
        d->v_flow_wc = now;                      /* it was silent for 2 s or more: flowing from here (T-003) */
        d->vmove_wc  = now;
        return 1;
    }
    d->vmove_force = 1;
    av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] input '%s': video moved to pid 0x%x (pid 0x%x silent %.1f s) — reopening\n",
           d->url, d->ifmt->streams[si]->id, d->ifmt->streams[was]->id, (now - last) / 1e6);
    return 0;
}

static void decl_reconcile(DemuxArgs *d);
static int decl_member(const DemuxArgs *d, int si);
static void open_grow(DemuxArgs *d, int top);

/* T-506: does a decoder open for this stream? Asked before a single input's bind is committed: the decode thread opens the
 * real one later and could only report a failure (the channel would stay on its bars for good) */
static int video_decoder_opens(const AVStream *st)
{
    const AVCodec *c = avcodec_find_decoder(st->codecpar->codec_id);
    AVCodecContext *x = c ? avcodec_alloc_context3(c) : NULL;
    int ret = !c ? AVERROR_DECODER_NOT_FOUND : !x ? AVERROR(ENOMEM) : avcodec_parameters_to_context(x, st->codecpar);
    if (ret >= 0) {
        x->pkt_timebase = st->time_base;
        ret = avcodec_open2(x, c, NULL);
    }
    avcodec_free_context(&x);
    return ret;
}

/* 2.4.1 T-554: does stream st suit a copy that was planned from the saved layout and waits? 0 = no: another codec, language or
 * role is another track (not for ad cues: a new label on them is the same cues). The same PID, then the same channels
 * decide between two that do */
static int want_score(const PassStream *ps, const AVStream *st)
{   /* (a -map K:s:main has a rule of its own: want_sub_pick) */
    const AVDictionaryEntry *lg = av_dict_get(st->metadata, "language", NULL, 0);
    const int roles = AV_DISPOSITION_VISUAL_IMPAIRED | AV_DISPOSITION_HEARING_IMPAIRED | AV_DISPOSITION_COMMENT |
                      AV_DISPOSITION_DESCRIPTIONS | AV_DISPOSITION_DUB | AV_DISPOSITION_CLEAN_EFFECTS |
                      AV_DISPOSITION_DEPENDENT | AV_DISPOSITION_KARAOKE;
    const int ch = st->codecpar->ch_layout.nb_channels;
    if (!ps->want_type || ps->want_sub || (int)st->codecpar->codec_type != ps->want_type ||
        (int)st->codecpar->codec_id != ps->want_id)
        return 0;
    if (ps->want_any == 2)                         /* pinned to its PID, whatever it carries */
        return st->id == ps->want_pid ? 7 : 0;
    if (ps->want_id != AV_CODEC_ID_SCTE_35 &&
        (strcmp(no_und(lg ? lg->value : NULL), no_und(ps->want_lang)) || (st->disposition ^ ps->want_disp) & roles))
        return 0;
    return 1 + 2 * (ps->want_type != AVMEDIA_TYPE_AUDIO || (ch && ps->want_ch && (ch > 2) == (ps->want_ch > 2))) +
           4 * (st->id == ps->want_pid);
}

/* what -map K:s:main picks for copy ps in the source as it is now, of the codec the output has; *sure = in the language asked for,
 * or the planned one. -1 = nothing (or another copy has it; or this one carries a stream, and the
 * language asked for is not there) */
static int want_sub_pick(const DemuxArgs *d, const PassStream *ps, int *sure)
{
    const AVDictionaryEntry *lg;
    int lang, j, si;
    if (!ps->want_sub || !picture_listed(d->ifmt, d->vstream) ||
        (si = ptv_sub_main(d->ifmt, d->vstream, ps->want_sub_lang, ps->want_id, &lang)) < 0 || si >= d->nb_streams_cap ||
        (ps->in_index >= 0 && lang < 0))
        return -1;
    for (j = 0; j < d->n_pass; j++)
        if (d->pass[j].in_index == si)
            return -1;
    lg = av_dict_get(d->ifmt->streams[si]->metadata, "language", NULL, 0);
    *sure = lang >= 0 || !strcmp(no_und(lg ? lg->value : NULL), no_und(ps->want_lang));
    return si;
}

static void want_take(DemuxArgs *d, int pi, int si)
{
    const AVStream *st = d->ifmt->streams[si];
    const AVDictionaryEntry *lg = av_dict_get(st->metadata, "language", NULL, 0);
    if (st->codecpar->codec_type == AVMEDIA_TYPE_AUDIO && d->wrap_last[si] == AV_NOPTS_VALUE && d->vstream >= 0 &&
        d->wrap_last[d->vstream] != AV_NOPTS_VALUE)
        audio_seed(d, si);                         /* born after the join: the program clock's state, before its first packet */
    if (d->pass[pi].want_sub)
        ptv_tl_drop(d->tl, si);                    /* held from before it was the programme's */
    pass_lock_take(d);                             /* the master scans in_index under it */
    if (d->pass[pi].in_index >= 0)
        pass_release(&d->pass[pi]);                /* one that stood in: what is held of it does not follow the change */
    d->pass[pi].in_index = si;
    d->pass[pi].in_tb    = st->time_base;
    pass_lock_give(d);
    av_log(NULL, AV_LOG_INFO, "[PTV-BIND] in%d pid 0x%x %s %s → its planned copy #%d\n", FFMAX(d->rsync_slot, 0), st->id,
           avcodec_get_name(st->codecpar->codec_id), lg && lg->value[0] ? lg->value : "-", pi);
}

/* may stream si feed this copy (or, any = 1, a -map that names streams of every programme)? In a PMT, and a rule's in the
 * picture's programme; a stream dropped from the PMT is nobody's */
static int in_a_pmt(const AVFormatContext *f, int si)
{
    int i, k;
    for (i = 0; i < (int)f->nb_programs; i++)
        for (k = 0; k < (int)f->programs[i]->nb_stream_indexes; k++)
            if ((int)f->programs[i]->stream_index[k] == si)
                return 1;
    return !f->nb_programs;
}

static int want_member(const DemuxArgs *d, int any, int si)
{
    return any && any != 3 ? in_a_pmt(d->ifmt, si) : decl_member(d, si);
}

/* one stream, at its first packet: the waiting copy it suits best takes it. Another PID with other (or unknown) channels
 * waits for want_scan, which sees them all. 1 = taken */
static int want_adopt(DemuxArgs *d, int si)
{
    AVFormatContext *f = d->ifmt;
    int pi, sc, i, best = -1, bs = 2;
    for (pi = 0; pi < d->n_pass; pi++) {
        int sure;
        if (d->pass[pi].in_index == si)
            return 0;                              /* one stream, one output */
        if (want_sub_pick(d, &d->pass[pi], &sure) == si && sure) {
            want_take(d, pi, si);
            return 1;
        }
        if (d->pass[pi].in_index >= 0)
            continue;
        if ((sc = want_score(&d->pass[pi], f->streams[si])) <= bs || !want_member(d, d->pass[pi].want_any, si))
            continue;
        for (i = 0; f->streams[si]->id != d->pass[pi].want_pid && i < (int)f->nb_streams; i++)
            if (f->streams[i]->id == d->pass[pi].want_pid && want_score(&d->pass[pi], f->streams[i]) && in_a_pmt(f, i))
                break;                             /* its own PID is there: want_scan gives it that one */
        if (f->streams[si]->id == d->pass[pi].want_pid || i == (int)f->nb_streams)
            best = pi, bs = sc;
    }
    if (best < 0)
        return 0;
    want_take(d, best, si);
    return 1;
}

/* every stream of the source's programme for every copy that still waits, the best pair first: at the join, and once a second
 * (a language or a role can come with a later PMT, on a stream that is long followed; a reopen can bring one back) */
static void want_scan(DemuxArgs *d)
{
    AVFormatContext *f = d->ifmt;
    int nb = FFMIN((int)f->nb_streams, d->nb_streams_cap), pi, si, j, top = -1;
    for (pi = 0; pi < d->n_pass; pi++) {           /* the PMT took it from the picture's programme: another one may still send it */
        PassStream *ps = &d->pass[pi];
        if (!ps->want_sub || ps->in_index < 0 || !picture_listed(f, d->vstream) || ptv_prog_member(f, d->vstream, ps->in_index))
            continue;
        av_log(NULL, AV_LOG_WARNING, "[PTV-BIND] in%d pid 0x%x is no longer in the programme — its copy #%d waits for "
               "another subtitle\n", FFMAX(d->rsync_slot, 0), f->streams[ps->in_index]->id, pi);
        pass_lock_take(d);
        pass_release(ps);
        pass_lock_give(d);
    }
    for (;;) {
        int bp = -1, bsi = -1, bs = 0;
        for (pi = 0; pi < d->n_pass; pi++) {
            if (!d->pass[pi].want_type || d->pass[pi].in_index >= 0)
                continue;
            for (si = 0; si < nb; si++) {
                int sc = want_score(&d->pass[pi], f->streams[si]);
                for (j = 0; j < d->n_pass && sc > bs; j++)
                    if (d->pass[j].in_index == si)
                        sc = 0;
                if (sc > bs && want_member(d, d->pass[pi].want_any, si))
                    bp = pi, bsi = si, bs = sc;
            }
        }
        if (bp < 0)
            break;
        want_take(d, bp, bsi);
        top = FFMAX(top, bsi);
    }
    for (pi = 0; pi < d->n_pass; pi++) {           /* a cell's one subtitle: another language when its own has not come in 3 s,
                                                    * its own again when that comes */
        PassStream *ps = &d->pass[pi];
        int sure = 0;
        const int64_t now = av_gettime_relative();
        if ((si = want_sub_pick(d, ps, &sure)) < 0)
            ps->want_sub_wc = 0;
        else if (!sure && (!ps->want_sub_wc || now - ps->want_sub_wc < 3000000))
            ps->want_sub_wc = ps->want_sub_wc ? ps->want_sub_wc : now;
        else {
            ps->want_sub_wc = 0;
            want_take(d, pi, si);
            top = FFMAX(top, si);
        }
    }
    if (top >= d->nb_streams_open)                 /* after the pairs are made: it looks at the streams in between too */
        open_grow(d, top);
}

/* 2.4.1 T-554: the stream (of those in mask) for track j, planned from the saved layout by an audio rule or a -map of several
 * sounds: what it picks in the planned language and role, not one another track of the same -map has. fb: nothing there, and
 * it is the first track: the main sound (it is a memory, not a declaration: a changed language must not leave the channel
 * silent), of the streams no other track is planned for if there is one; the planned one takes over when it comes.
 * mask = the picture's programme (a rule), any = every programme (a classic -map). -1 = none, -2 = not such a track */
static int plan_pick(DemuxArgs *d, AVFormatContext *f, int j, uint64_t mask, uint64_t any, int fb)
{
    PtvBindRule r;
    PtvBindPick pk;
    const int slot = FFMAX(d->rsync_slot, 0), rule = ptv_bind_parse(d->abind[j], &r) > 0;
    uint64_t m;
    int i, k, role, best = -1;
    char l[8];
    if (!(d->aplan >> j & 1) || (rule && (r.kind == PTV_BIND_PID || r.kind == PTV_BIND_INDEX)))
        return -2;
    if (!rule)
        mask = any;
    for (i = 0; !rule && i < 64; i++)              /* a classic -map: only what it names */
        if ((mask >> i & 1) && (i >= (int)f->nb_streams || avformat_match_stream_specifier(f, f->streams[i], d->abind[j]) <= 0))
            mask &= ~(1ULL << i);
    m = mask;
    for (i = 0; i < d->n_audio; i++)
        if (i != j && d->astream[i] >= 0 && d->astream[i] < 64 && d->aplan_map[i] == d->aplan_map[j] &&
            !(d->aplan_fb >> i & 1) &&
            !strcmp(d->aplan_lang[i], d->aplan_lang[j]) && d->aplan_role[i] == d->aplan_role[j])
            m &= ~(1ULL << d->astream[i]);
    if (rule) {
        if (m && ptv_bind_audio_in(f, slot, &r, !d->single, m, d->aplan_lang[j], d->aplan_role[j], &pk, 1, 0) == 1)
            return pk.stream;
    } else {
        for (i = 0; i < FFMIN((int)f->nb_streams, 64); i++)
            if ((m >> i & 1) && ptv_bind_ident(f, slot, i, l, &role) >= 0 && !strcmp(l, d->aplan_lang[j]) &&
                role == d->aplan_role[j] && (best < 0 || f->streams[i]->id == d->aplan_pid[j]))
                best = i;
        if (best >= 0)
            return best;
    }
    if (!fb || j || !mask || (rule && r.kind != PTV_BIND_LANGS && r.kind != PTV_BIND_MAIN))
        return -1;
    m = mask;
    for (i = 0; i < FFMIN((int)f->nb_streams, 64); i++)
        if ((m >> i & 1) && ptv_bind_ident(f, slot, i, l, &role) >= 0)
            for (k = 1; k < d->n_audio; k++)
                if ((d->aplan >> k & 1) && !strcmp(d->aplan_lang[k], l) && d->aplan_role[k] == role)
                    m &= ~(1ULL << i);
    if (!rule)
        for (i = 0, m = m ? m : mask; i < 64; i++)
            if (m >> i & 1)
                return i;
    r.kind = PTV_BIND_MAIN;
    if (m && ptv_bind_audio_in(f, slot, &r, !d->single, m, NULL, 0, &pk, 1, 0) == 1)
        return pk.stream;
    return ptv_bind_audio_in(f, slot, &r, !d->single, mask, NULL, 0, &pk, 1, 0) == 1 ? pk.stream : -1;
}

static int slot_bind(DemuxArgs *d)
{
    struct Input *in = d->in;
    AVFormatContext *f = in->ifmt;
    int nb = f->nb_streams, si, j, vs;
    int cap = FFMAX(nb + PTV_STREAM_SLACK_DECL, 64);   /* room for the streams born after the join: a planned sound may be the last */
    uint64_t memb, dec, any = 0;

    vs = standby_video(in);                          /* (the acquire accepted the source for this very stream) */
    if (vs < 0)
        return AVERROR_STREAM_NOT_FOUND;   /* (before anything is set up: the caller tries again) */
    if (d->single) {
        int r = video_decoder_opens(f->streams[vs]);
        if (r < 0) {
            av_log(NULL, AV_LOG_ERROR, "[PTV-BIND] in%d: no working decoder for its video (%s: %s) — still on standby, trying "
                   "again\n", d->rsync_slot, avcodec_get_name(f->streams[vs]->codecpar->codec_id), av_err2str(r));
            return r;
        }
    }
    in->wrap_off        = av_calloc(cap, sizeof(*in->wrap_off));
    in->wrap_last       = av_malloc_array(cap, sizeof(*in->wrap_last));
    in->wrap_wall_last  = av_calloc(cap, sizeof(*in->wrap_wall_last));
    in->edit_us         = av_calloc(cap, sizeof(*in->edit_us));
    in->ts_outl         = av_calloc(cap, sizeof(*in->ts_outl));
    if (!in->wrap_off || !in->wrap_last || !in->wrap_wall_last || !in->edit_us || !in->ts_outl)
        return AVERROR(ENOMEM);
    for (si = 0; si < cap; si++) {
        in->wrap_last[si] = AV_NOPTS_VALUE;
        in->ts_outl[si].last2 = AV_NOPTS_VALUE;
    }
    in->vstream = d->vstream = vs;
    in->vist    = f->streams[vs];
    dec = memb  = ptv_prog_mask(f, vs);
    for (si = 0; si < FFMIN(nb, 64); si++)
        if (f->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO &&
            !avcodec_find_decoder(f->streams[si]->codecpar->codec_id))
            dec &= ~(1ULL << si);
        else if (f->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO && in_a_pmt(f, si))
            any |= 1ULL << si;
    d->wrap_off = in->wrap_off; d->wrap_last = in->wrap_last; d->wrap_wall_last = in->wrap_wall_last;
    d->ts_outl = in->ts_outl; d->edit_us = in->edit_us;
    d->nb_streams_open = nb;
    d->nb_streams_cap  = cap;
    d->late_stream_max = -1;
    d->cc_raw_dts = AV_NOPTS_VALUE;
    /* audio: each deferred track's -map specifier against the arrived layout; a track whose source has no match keeps
     * its silence (logged) */
    for (j = 0; j < d->n_audio; j++) {
        PtvBindRule br;
        PtvBindPick pk;
        int r;
        if (d->astream[j] >= 0 || !d->abind[j][0] || g_decl_on)   /* (declared tracks: reconciled together, below) */
            continue;
        if ((r = plan_pick(d, f, j, dec, any, 0)) != -2)      /* (the main sound instead: 1 s later, standby_adopt) */
            si = r < 0 ? nb : r;
        else if (ptv_bind_parse(d->abind[j], &br) > 0) {      /* 2.2: an audio rule (spec §7) picks by content; T-506,
                                                          * T-695: within the picture's programme, as resolve_plan.
                                                          * What can be decoded first. Only such: a single input's
                                                          * track waits for one (standby_adopt); a mosaic's is bound
                                                          * all the same, its PID may change to a codec we decode */
            si = nb;
            if ((dec || br.kind == PTV_BIND_PID || br.kind == PTV_BIND_INDEX) && (d->single || nb <= 64) &&
                ptv_bind_audio_in(f, d->rsync_slot, &br, !d->single, dec, NULL, 0, &pk, 1, 0) == 1)
                si = pk.stream;
            else if (!d->single &&
                     ptv_bind_audio_in(f, d->rsync_slot, &br, 1, nb <= 64 ? memb : 0, NULL, 0, &pk, 1, 0) == 1)
                si = pk.stream;
        } else
            for (si = 0; si < nb; si++)
                if (f->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO && (!d->single || in_a_pmt(f, si)) &&
                    avformat_match_stream_specifier(f, f->streams[si], d->abind[j]) > 0)
                    break;
        if (si == nb) {
            av_log(NULL, AV_LOG_WARNING, "[PTV-BIND] %d:%s → no such audio in in%d — the track stays silent\n",
                   d->rsync_slot, d->abind[j], d->rsync_slot);
            continue;
        }
        if ((r = audio_bind_send(d, f, j, si)) == AVERROR(ENOMEM))
            return r;
        if (r < 0)
            continue;
        {
            AVDictionaryEntry *lg = av_dict_get(f->streams[si]->metadata, "language", NULL, 0);
            av_log(NULL, AV_LOG_INFO, "[PTV-BIND] %d:%s → in%d pid 0x%x %s %dch %s (slot %d)\n", d->rsync_slot,
                   d->abind[j], d->rsync_slot, f->streams[si]->id, avcodec_get_name(f->streams[si]->codecpar->codec_id),
                   f->streams[si]->codecpar->ch_layout.nb_channels, lg ? lg->value : "und", d->rsync_slot);
        }
    }
    if (in->cc_lang_join) {   /* 2.2 T-072: the CC track's character set, as cc_setup picks it for a live slot */
        const char *lang = NULL;
        int g0;
        for (si = 0; si < nb && !lang; si++) {
            AVDictionaryEntry *le = av_dict_get(f->streams[si]->metadata, "language", NULL, 0);
            if (f->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO && le && le->value[0] && strcmp(le->value, "und"))
                lang = le->value;
        }
        g0 = lang_to_g0_subset(lang ? lang : "eng");
        atomic_store_explicit(&in->cc_g0_join, FFMAX(g0, 0), memory_order_relaxed);
        av_log(NULL, AV_LOG_INFO, "[PTV-CC] in%d joined: source language \"%s\" -> G0 subset %d\n",
               d->rsync_slot, lang ? lang : "eng", FFMAX(g0, 0));
    }
    {   /* video last: the decoder opens before the first packet of the slot reaches it */
        int r = video_bind_send(d, f, vs);
        if (r < 0)
            return r;
    }
    d->ifmt = f;                                     /* *d->ifmt_home == in->ifmt already (the acquire set it) */
    if (d->single) {                                 /* 2.4.1 T-506: a single input that started on standby */
        const AVRational fr = f->streams[vs]->avg_frame_rate;   /* (its pictures come after this, from this thread) */
        if (fr.num > 0 && fr.den > 0)
            atomic_store_explicit(&g_join_src_per, av_rescale(1000000, fr.den, fr.num), memory_order_release);
        if (g_decl_on)
            decl_reconcile(d);
        want_scan(d);                                /* T-554: the planned copies */
        for (si = 0; si < nb; si++)                  /* the declared SCTE-35 PID takes the stream already there */
            if (f->streams[si]->codecpar->codec_id == AV_CODEC_ID_SCTE_35 && in_a_pmt(f, si))
                open_seed(d, si);
        av_log(NULL, AV_LOG_INFO, "[PTV-SRC] in%d the source is there: its first picture follows the bars\n",
               d->rsync_slot);
        return 0;
    }
    want_scan(d);                                    /* T-554: a slot's planned copies (its subtitle) */
    for (si = 0; si < nb; si++)                      /* ... and its declared SCTE-35 PID */
        if (f->streams[si]->codecpar->codec_id == AV_CODEC_ID_SCTE_35 && in_a_pmt(f, si))
            open_seed(d, si);
    av_log(NULL, AV_LOG_INFO, "[PTV-SRC] in%d WAITING → LIVE: slot %d joins the mosaic\n", d->rsync_slot, d->rsync_slot);
    return 0;
}

/* 2.1 T-326: the EIA-608 data of an H.264 access unit (SEI user_data_registered, ATSC A/53 "GA94" cc_data) — the bytes the
 * decoder would export as AV_FRAME_DATA_A53_CC: cc_count triplets. Checked as the decoder checks them (T.35 country 0xB5,
 * provider 0x0031, GA94, type 3, process_cc_data_flag, the 0xFF marker after the triplets). Returns the byte count. */
static int ptv_a53_from_h264(const uint8_t *buf, int size, uint8_t *out, int cap)
{
    uint8_t rbsp[1024];
    int i = 0, n = 0;
    while (i + 3 < size) {
        int s, e, r = 0, z = 0, k;
        if (buf[i] || buf[i + 1] || buf[i + 2] != 1) {
            i++;
            continue;
        }
        s = i + 3;
        for (e = s; e + 2 < size && (buf[e] || buf[e + 1] || buf[e + 2] > 1); e++) ;
        if (e + 2 >= size)
            e = size;
        i = e;
        if ((buf[s] & 0x1f) != 6)                   /* SEI */
            continue;
        for (k = s + 1; k < e && r < (int)sizeof(rbsp); k++) {   /* drop the emulation prevention bytes */
            if (z >= 2 && buf[k] == 3) {
                z = 0;
                continue;
            }
            z = buf[k] ? 0 : z + 1;
            rbsp[r++] = buf[k];
        }
        for (k = 0; k + 2 < r && rbsp[k] != 0x80; ) {
            int type = 0, len = 0;
            while (k < r && rbsp[k] == 0xff) type += rbsp[k++];
            if (k >= r) break;
            type += rbsp[k++];
            while (k < r && rbsp[k] == 0xff) len += rbsp[k++];
            if (k >= r) break;
            len += rbsp[k++];
            if (k + len > r)
                break;
            if (type == 4 && len >= 11 && rbsp[k] == 0xb5 && rbsp[k + 1] == 0x00 && rbsp[k + 2] == 0x31 &&
                !memcmp(rbsp + k + 3, "GA94", 4) && rbsp[k + 7] == 3 && (rbsp[k + 8] & 0x40)) {
                int cnt = rbsp[k + 8] & 0x1f;
                if (10 + 3 * cnt < len && rbsp[k + 10 + 3 * cnt] == 0xff && n + 3 * cnt <= cap) {
                    memcpy(out + n, rbsp + k + 10, 3 * cnt);
                    n += 3 * cnt;
                }
            }
            k += len;
        }
    }
    return n;
}

/* 2.1 T-326: a corrupt video packet is discarded before decode, and the EIA-608 pair its SEI carried went with it ("oice"
 * for "choice" on TruBLU). The SEI leads the access unit and usually survives a damaged tail: send its captions on as a
 * caption-only packet. Its timestamps here are raw (unwrap and timeline come later), so it carries them relative to the
 * previous video packet — the decode thread places it on that packet's dts. */
static void ptv_cc_salvage(DemuxArgs *d, AVPacket *pkt)
{
    const AVStream *st = d->ifmt->streams[pkt->stream_index];
    int64_t prev = d->cc_raw_dts;
    d->cc_raw_dts = pkt->dts;
    if (!(pkt->flags & AV_PKT_FLAG_CORRUPT) || !g_discardcorrupt || st->codecpar->codec_id != AV_CODEC_ID_H264 ||
        prev == AV_NOPTS_VALUE || pkt->dts == AV_NOPTS_VALUE || pkt->pts == AV_NOPTS_VALUE) {
        return;
    } else {
        uint8_t cc[PTV_CC_PEND_BYTES];
        int n = ptv_a53_from_h264(pkt->data, pkt->size, cc, sizeof(cc));
        int64_t m = st->pts_wrap_bits > 0 && st->pts_wrap_bits < 63 ? 1LL << st->pts_wrap_bits : 0;
        int64_t step = pkt->dts - prev, reord = pkt->pts - pkt->dts;
        AVPacket *cp;
        uint8_t *sd;
        if (m) {                                    /* nearest 33-bit wrap */
            step &= m - 1; if (step >= m >> 1) step -= m;
            reord &= m - 1; if (reord >= m >> 1) reord -= m;
        }
        if (!n || step <= 0 || av_rescale_q(step, st->time_base, AV_TIME_BASE_Q) > 1000000 ||
            llabs(av_rescale_q(reord, st->time_base, AV_TIME_BASE_Q)) > 1000000 || !(cp = av_packet_alloc()))
            return;                                 /* no captions, or labels no neighbour can place */
        if (!(sd = av_packet_new_side_data(cp, AV_PKT_DATA_A53_CC, n))) {
            av_packet_free(&cp);
            return;
        }
        memcpy(sd, cc, n);
        cp->stream_index = pkt->stream_index;
        cp->flags        = PTV_PKT_FLAG_CC_ONLY;
        cp->dts          = step;
        cp->pts          = reord;
        demux_send(d->video_q, cp, d->drop, &(int64_t){ 0 });   /* a full queue drops it uncounted: not a picture */
    }
}

/* the audio track j's decoder for f's stream si (the audio thread swaps it in: a deferred slot's first bind — f is the
 * slot's new open, d->ifmt is set only after — or a re-bind) */
static int audio_bind_send(DemuxArgs *d, AVFormatContext *f, int j, int si)
{
    AVPacket *bp;
    PtvSlotBind *b;
    if (!(bp = av_packet_alloc()) || !(b = av_mallocz(sizeof(*b))) || !(b->par = avcodec_parameters_alloc()) ||
        avcodec_parameters_copy(b->par, f->streams[si]->codecpar) < 0) {
        if (bp && bp->opaque) av_free(bp->opaque);
        av_packet_free(&bp);
        return AVERROR(ENOMEM);
    }
    b->tb = f->streams[si]->time_base;
    bp->opaque = b;
    bp->flags |= PTV_PKT_FLAG_SLOT_BIND;
    if (av_thread_message_queue_send(d->audio_q[j], &bp, 0) < 0) {
        avcodec_parameters_free(&b->par); av_free(b); av_packet_free(&bp);
        return AVERROR(EAGAIN);
    }
    d->astream[j] = si;
    d->acodec[j]  = f->streams[si]->codecpar->codec_id;
    if (j < 64)
        d->a_bind_wc[j] = av_gettime_relative();
    return 0;
}

/* 2.3 T-543: is track j declared (-audio_langs)? Its declared language in lang (4 bytes); 0 = not declared */
static int decl_lang(const DemuxArgs *d, int j, char *lang)
{
    PtvBindRule r;
    if (!d->abind[j][0] || ptv_bind_parse(d->abind[j], &r) <= 0 || !r.decl || !r.arg)
        return 0;
    av_strlcpy(lang, r.arg, 4);
    return r.decl;                                   /* 1 = declared, 2 = held by a fallback source until its language */
}

static int decl_any(const DemuxArgs *d)
{
    char w[4];
    int j;
    for (j = 0; j < d->n_audio; j++)
        if (decl_lang(d, j, w))
            return 1;
    return 0;
}

/* 2.3 T-543: stream si may feed a declared track: audio, not audio description / commentary; its language as the selection
 * reads it (-audio_lang_override applied, normalised; "und" when it has none) in nl */
static int decl_eligible(const DemuxArgs *d, int si, char *nl)
{
    return ptv_decl_lang_of(d->ifmt, d->rsync_slot > 0 ? d->rsync_slot : 0, si, nl);
}

/* 2.3 T-543: is nl the declared language of some track? */
static int decl_is_declared(const DemuxArgs *d, const char *nl)
{
    char w[4];
    int k;
    for (k = 0; k < d->n_audio; k++)
        if (decl_lang(d, k, w) && !strcmp(w, nl))
            return 1;
    return 0;
}

static void audio_seed(DemuxArgs *d, int si);

/* 2.3 T-543 (review): the open count grows to top + 1 (an adoption, a reopen's re-assignment, an und fill past it): the
 * timeline grows; on a declared channel an audio stream left behind joins the program clock now (the video's offset and
 * wrap), not later from zero; a declared SCTE-35 still waiting in the range is taken now (its adoption runs only for
 * streams past the open count — else its cues were dropped for good) */
/* 2.3 T-620: one stream entering the followed range — from open_grow, or a new stream inside the range a reopen kept */
static void open_seed(DemuxArgs *d, int k)
{
    AVFormatContext *f = d->ifmt;
    int pi, slot = d->rsync_slot > 0 ? d->rsync_slot : 0;
    if (decl_any(d) && k < 64 && f->streams[k]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO &&
        d->wrap_last[k] == AV_NOPTS_VALUE)
        audio_seed(d, k);
    if (want_adopt(d, k))
        return;
    if (f->streams[k]->codecpar->codec_id == AV_CODEC_ID_SCTE_35) {
        for (pi = 0; pi < d->n_pass && d->pass[pi].in_index != k; pi++) ;
        if (pi < d->n_pass)
            return;                                /* already carried (review: one stream, one output) */
        for (pi = 0; pi < d->n_pass; pi++)
            if (d->pass[pi].declared && d->pass[pi].in_index < 0 && d->pass[pi].is_scte && !d->pass[pi].want_type) {
                pass_lock_take(d);                 /* T-620 (Codex M4): the master scans in_index under it */
                d->pass[pi].in_index = k;
                d->pass[pi].in_tb    = f->streams[k]->time_base;
                pass_lock_give(d);
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d SCTE-35 appeared on pid 0x%x — carried on the declared "
                       "output PID\n", slot, f->streams[k]->id);
                break;
            }
    }
}

static void open_grow(DemuxArgs *d, int top)
{
    AVFormatContext *f = d->ifmt;
    int k, os = d->nb_streams_open;
    if (top < os)
        return;
    d->nb_streams_open = top + 1;
    ptv_tl_grow(d->tl, d->nb_streams_open);
    for (k = os; k <= top && k < (int)f->nb_streams; k++) {
        open_seed(d, k);
        /* 2.4 T-691: an audio born ahead of the adopted stream is inside the open range from here on, where the late-born
         * check (T-484) no longer sees it: Western Bound's ad clip lists its sound ahead of its video — the video moved to
         * the clip, its sound never did */
        if (k < 64 && k != top && f->streams[k]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO)
            d->grow_new |= 1ULL << k;
    }
}

/* 2.3 T-543 (design step 7): after an in-process reopen the declared tracks are assigned again on the new layout by the
 * start's rule — each its own language first; an unfilled one an unclaimed und stream, or (no declared language there at
 * all) the first unclaimed labelled one; else silent until its language appears. A track whose stream or codec changed
 * gets its decoder for the new stream ahead of its next packet */
static void decl_reconcile(DemuxArgs *d)
{
    AVFormatContext *f = d->ifmt;
    char want[PTV_MAX_AUDIO][4], nl[4];
    int dk[PTV_MAX_AUDIO], pick[PTV_MAX_AUDIO], kind[PTV_MAX_AUDIO];
    uint64_t claimed = 0;
    int j, si, nexact = 0, pass, slot = d->rsync_slot > 0 ? d->rsync_slot : 0, top = -1;
    /* Codex merged review H3: the new open's audio past the old open count (the same streams plus a trailing one) is in
     * the window too — a pick there grows the open count below */
    int lim = FFMIN3((int)f->nb_streams, d->nb_streams_cap, 64);
    d->decl_pending = 0;
    for (j = 0; j < d->n_audio && j < PTV_MAX_AUDIO; j++) {
        pick[j] = -1; kind[j] = 1;
        PtvBindRule r;
        PtvBindPick pk;
        uint64_t avail = 0;
        if (!(dk[j] = decl_lang(d, j, want[j])) || ptv_bind_parse(d->abind[j], &r) <= 0)
            continue;
        for (si = 0; si < lim; si++)
            if (!(claimed >> si & 1) && decl_member(d, si))   /* T-626: programme members only */
                avail |= 1ULL << si;
        /* the start's selection (language override, codec ranking, default flag), on what is there now */
        if (avail && ptv_bind_audio_in(f, slot, &r, 0, avail, NULL, 0, &pk, 1, 0) == 1 && pk.stream >= 0 &&
            pk.stream < 64 && avcodec_find_decoder(f->streams[pk.stream]->codecpar->codec_id)) {
            pick[j] = pk.stream; claimed |= 1ULL << pk.stream; nexact++;
        }
    }
    for (pass = 0; pass < 2; pass++)
        for (j = 0; j < d->n_audio && j < PTV_MAX_AUDIO; j++) {
            if (!dk[j] || pick[j] >= 0 || (pass && nexact))
                continue;
            for (si = 0; si < lim && pick[j] < 0; si++) {
                /* pass 0 = an und stream; pass 1 = a labelled one, only while no declared language is there at all */
                if ((claimed >> si & 1) || !decl_eligible(d, si, nl) || !strcmp(nl, "und") != !pass ||
                    !decl_member(d, si))
                    continue;
                if (decl_is_declared(d, nl))
                    continue;              /* another declared language's stream */
                pick[j] = si; kind[j] = 2; claimed |= 1ULL << si;
            }
        }
    for (j = 0; j < d->n_audio && j < PTV_MAX_AUDIO; j++)
        top = FFMAX(top, pick[j]);
    open_grow(d, top);                             /* followed from here on, on the program clock (as an adoption) */
    for (j = 0; j < d->n_audio && j < PTV_MAX_AUDIO; j++) {
        char *dp;
        int was = d->astream[j];
        if (!dk[j])
            continue;
        if ((dp = strstr(d->abind[j], ",decl=")))
            dp[6] = '0' + kind[j];
        d->decl_pending += pick[j] < 0 || kind[j] == 2;
        if ((si = pick[j]) < 0) {
            if (was >= 0 || (j < 32 && (d->decl_lost >> j & 1)))   /* T-620: unbound by a reordered reopen */
                av_log(NULL, AV_LOG_WARNING, "[PTV-DECL] in%d a:%d %s: not in the source after the reopen — silent on its "
                       "PID until it appears\n", slot, j, want[j]);
            d->astream[j] = -1;
            continue;
        }
        if (j < 32) {
            d->aid_set  &= ~(1u << j);             /* identity taken again on the new layout (its language may differ) */
            d->a_orphan &= ~(1u << j);
        }
        if (j < 32 && d->a_silent_pid[j] != f->streams[si]->id)   /* the mark is one PID's, whatever its codec */
            d->a_silent &= ~(1u << j);
        if (si == was && f->streams[si]->codecpar->codec_id == d->acodec[j])
            continue;                              /* (the same PID logged silent = still so, until its own packet comes) */
        if (audio_bind_send(d, f, j, si) < 0) {
            d->astream[j] = -1;
            continue;
        }
        av_log(NULL, AV_LOG_WARNING, "[PTV-DECL] in%d a:%d %s after the reopen: pid 0x%x (%s%s)\n", slot, j, want[j],
               f->streams[si]->id, avcodec_get_name(f->streams[si]->codecpar->codec_id),
               kind[j] == 2 ? ", filled: not its language" : "");
    }
}

/* 2.3 T-543: stream si joins the program clock — a stream born after the open starts from zero, so it takes the video's
 * program offset, wrap and wall references and edit ledger (what video_follow moves for the video; here a copy, the video
 * keeps its own). Its timeline slot stays a stream that has not started: its first packet is an ordinary start */
static void audio_seed(DemuxArgs *d, int si)
{
    int vs = d->vstream;
    AVRational tf, tt;
    if (vs < 0 || vs == si || si < 0 || si >= d->nb_streams_cap)   /* T-620: never past the per-stream arrays */
        return;
    tf = d->ifmt->streams[vs]->time_base; tt = d->ifmt->streams[si]->time_base;
    d->wrap_off[si]  = av_rescale_q(d->wrap_off[vs], tf, tt);
    d->wrap_last[si] = d->wrap_last[vs] == AV_NOPTS_VALUE ? AV_NOPTS_VALUE : av_rescale_q(d->wrap_last[vs], tf, tt);
    if (d->ts_outl) d->ts_outl[si] = d->ts_outl[vs];
    if (d->edit_us) d->edit_us[si] = d->edit_us[vs];
    d->wrap_wall_last[si] = d->wrap_wall_last[vs];
    if (si < 64)
        d->a_seeded |= 1ULL << si;
}

/* audio ls may feed bound audio os: the same codec, the same language when both carry one, no role gained (T-620 H2) */
static int amove_fits(const AVStream *ls, const AVStream *os)
{
    const AVDictionaryEntry *nl = av_dict_get(ls->metadata, "language", NULL, 0);
    const AVDictionaryEntry *ol = av_dict_get(os->metadata, "language", NULL, 0);
    return os->codecpar->codec_type == AVMEDIA_TYPE_AUDIO && os->codecpar->codec_id == ls->codecpar->codec_id &&
           !PTV_ROLE_GAINS(ptv_audio_role(ls), ptv_audio_role(os)) && !(nl && ol && strcmp(nl->value, ol->value));
}

/* 2.4 T-691: bound stream oi feeds no track any more (the track rule bound its output elsewhere): the PIDs that fed it are
 * streams of their own again */
static void amove_drop(DemuxArgs *d, int oi)
{
    int k;
    d->amove_from[oi] = 0;
    for (k = 0; k < PTV_AMOVE_MAX; k++)
        if (d->amove_to[k] == oi + 1 || d->amove_alt[k] == oi + 1)
            d->amove_to[k] = d->amove_alt[k] = 0, d->amove_seen[k] = 0;
}

/* 2.4.2 T-725: PID si still carries the codec of the stream it feeds (an ad in another one: not for that stream's decoder) */
static int amove_codec(const DemuxArgs *d, int si)
{
    return d->ifmt->streams[si]->codecpar->codec_id == d->ifmt->streams[d->amove_to[si] - 1]->codecpar->codec_id;
}

/* 2.4 T-691: a PID the T-484 rule itself had taken over feeds (or fed) bound stream oi: that rule takes it over once only */
static int amove_held(const DemuxArgs *d, int oi)
{
    int k;
    for (k = 0; k < PTV_AMOVE_MAX; k++)
        if ((d->amove_from[oi] == k + 1 || d->amove_alt[k] == oi + 1) && !(d->amove_clip >> k & 1))
            return 1;
    return 0;
}

/* 2.2.1 T-484 (moved out of the read loop for T-620): audio stream si_new (late-born, or new inside the range a reopen kept)
 * delivering while a bound audio of the same codec is silent = the move */
static void audio_move_check(DemuxArgs *d, int si_new, const AVStream *ls)
{
    int ni = si_new, oi, best = -1, only_clip = 0;
    int grown = ni < 64 && (d->grow_new >> ni & 1) && !(d->reopen_new >> ni & 1);   /* T-691: only together with the video */
    int64_t now = av_gettime_relative();
    if (d->amove_alt[ni] || d->amove_to[ni])
        return;                                /* T-691: it has its track: back on it with its next packet (T-725: or its codec) */
    if (!d->amove_seen[ni])
        d->amove_seen[ni] = now;
    /* rc8 (rc7 review, high): evidence of a MOVE, not a pause — the video flows, the new stream was born
     * after the bound one's last packet, the bound one feeds an output track, the language is the same when
     * both carry one, no role gained (2.3 T-620; an exact role first: Codex 3rd re-check H1); the FIRST such stream
     * (two same-language tracks of one codec keep their order); then T-691: only one that stopped with the video's move */
    if (now - d->amove_seen[ni] >= 1000000 && d->v_last_wc && now - d->v_last_wc < 1000000) {
        for (int exact = 1; exact >= 0 && best < 0; exact--)
        for (int late = 1; late >= 0 && best < 0; late--)
        for (oi = 0; oi < (int)d->nb_streams_open && oi < PTV_AMOVE_MAX && best < 0; oi++) {
            const AVStream *os = d->ifmt->streams[oi];
            int mapped = 0, j;
            int cur = d->amove_from[oi] - 1;          /* the PID that feeds it now (-1 = its own) */
            int64_t own = cur < 0 ? (d->wrap_wall_last ? d->wrap_wall_last[oi] : 0) : d->amove_last[oi];
            int64_t olast = cur < 0 ? own : d->amove_last[cur];
            /* the T-484 rule, on the bound PID's own last packet. T-691: a sound taken over only with the video's move does
             * not stand in its way (without that take-over it would never have) */
            int t484 = !grown && own && d->amove_seen[ni] >= own && !amove_held(d, oi);
            /* T-691: it stopped with the VIDEO's move to another PID, just now (the takeover takes ~3 s), and this one came
             * after it: born, or back after 10 s away (an ad clip's PID at a later break) */
            int with_video = d->vmove_wc && now - d->vmove_wc < 5000000 && olast <= d->vmove_wc && olast > d->vmove_wc - 5000000;
            int clip = with_video && ((!grown && d->amove_seen[ni] >= olast) ||
                                      (d->amove_run[ni] >= olast - PTV_AMOVE_LAP_US && now - d->amove_run[ni] >= 1000000));
            for (j = 0; j < d->n_audio; j++)
                mapped |= d->astream[j] == oi;
            if (!mapped || !olast || now - olast < 2000000 || !(late ? t484 : clip) || !amove_fits(ls, os) ||
                (exact && ptv_audio_role(ls) != ptv_audio_role(os)))
                continue;
            best = oi;
            only_clip = !t484;
        }
        if (best >= 0) {
            int was = d->amove_from[best] ? d->amove_from[best] - 1 : best;
            if (was != best) {
                d->amove_to[was]   = 0;
                d->amove_seen[was] = 0;
                d->amove_alt[was]  = best + 1;
            }
            d->amove_clip = (d->amove_clip & ~(1ULL << ni)) | (uint64_t)only_clip << ni;
            d->amove_to[ni]     = best + 1;
            d->amove_from[best] = ni + 1;
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] input '%s': audio moved to pid 0x%x (pid 0x%x silent %.1f s) — "
                   "taken over in-process on the same track\n", d->url, ls->id, d->ifmt->streams[was]->id,
                   (now - (was != best ? d->amove_last[was] : d->wrap_wall_last[best])) / 1e6);
        }
    }
}

/* 2.3 T-543: late-born audio stream si may still be adopted by a waiting declared track — its language is not known yet
 * (the stream comes with the PMT update, its first packets ahead of the descriptor): not "ignored" yet */
static int decl_waits(const DemuxArgs *d, int si)
{
    const AVStream *ls = d->ifmt->streams[si];
    char want[4];
    int j;
    if (!d->single || si >= 64 || ls->codecpar->codec_type != AVMEDIA_TYPE_AUDIO ||
        av_dict_get(ls->metadata, "language", NULL, 0))
        return 0;
    for (j = 0; j < d->n_audio; j++)
        switch (decl_lang(d, j, want)) {
        case 2: return 1;
        case 1: if (d->astream[j] < 0) return 1;
        }
    return 0;
}

/* T-621 (2): between a replacement PAT and its PMT the followed program is gone and the membership test is off — no new
 * declared binding then (a PID of the old program would be taken); bounded: 2 s, up to 4 s while a program listing the
 * video waits for its check */
static int decl_reacquiring(const DemuxArgs *d)
{
    unsigned i, k;
    int64_t age;
    if (!d->pmt_reacq_wc)
        return 0;
    age = av_gettime_relative() - d->pmt_reacq_wc;
    if (age < 2000000)
        return 1;
    if (age >= 4000000)
        return 0;                        /* re-check M1: a hard bound (the source check may not run: video stopped) */
    /* Codex review (pre11) L1: past the 2 s, a program that carries the video is in the source but not recorded yet
     * (its PMT came after the last check) — wait for the next ptv_src_check, which records it; at most 4 s in all */
    for (i = 0; i < d->ifmt->nb_programs; i++)
        for (k = 0; k < d->ifmt->programs[i]->nb_stream_indexes; k++)
            if ((int)d->ifmt->programs[i]->stream_index[k] == d->vstream)
                return 1;
    return 0;
}

/* T-621 / T-626 (Codex 3rd check M1): stream si belongs to the programme — in the recorded PMT; before one is recorded (the
 * start, a service-ID change) in the first program lavf lists the video in; no such program = nothing to judge against */
static int decl_member(const DemuxArgs *d, int si)
{
    int b;
    if (d->pmt_seen) {
        for (b = 0; b < d->pmt_n && d->pmt_pid[b] != d->ifmt->streams[si]->id; b++) ;
        return b < d->pmt_n;
    }
    return ptv_prog_member(d->ifmt, d->vstream, si);   /* 4th check M2: the first program with the video, as recorded */
}

/* 2.3 T-543: a late-born audio stream si in the language of a declared track that has no source yet → that track's
 * (exact language, aliases folded). 1 = adopted */
static int decl_adopt(DemuxArgs *d, int si)
{
    const AVStream *ls = d->ifmt->streams[si];
    char want[4], got[4];
    int j, k;
    if (!d->single || si >= d->nb_streams_cap || si >= 64 || decl_reacquiring(d) || !decl_eligible(d, si, got) ||
        !strcmp(got, "und"))
        return 0;
    for (k = 0; k < d->n_audio; k++)
        if (d->astream[k] == si)
            return 0;                                /* already feeds a track: one source, one track */
    if (!decl_member(d, si))   /* review: a PID the PMT dropped (its PES still coming) is not the language's source */
        return 0;
    for (j = 0; j < d->n_audio; j++) {
        int dk = decl_lang(d, j, want), was = d->astream[j];
        char *dp;
        /* waiting (no source), held by a fallback, or its own stream gone past -lost_after (the language moved to a new
         * PID that T-427 cannot see: born after the open) */
        if (!dk || (was >= 0 && dk != 2 && !(j < 32 && (d->a_orphan >> j & 1))) || strcmp(want, got))
            continue;
        ptv_tl_grow(d->tl, si + 1);
        if (d->wrap_last[si] == AV_NOPTS_VALUE)
            audio_seed(d, si);                       /* born after the open: the program clock's state */
        if (audio_bind_send(d, d->ifmt, j, si) < 0)
            return 0;
        if (dk == 2 && (dp = strstr(d->abind[j], ",decl=2")))
            dp[6] = '1';                             /* its own language from here on: never handed back */
        d->aid_set  &= ~(1u << j);                   /* the re-bind identity is taken again from the new stream */
        d->a_orphan &= ~(1u << j);
        d->a_silent &= ~(1u << j);
        d->decl_pending = d->decl_pending > 0 ? d->decl_pending - 1 : 0;
        if (was >= 0)
            av_log(NULL, AV_LOG_WARNING, "[PTV-DECL] in%d a:%d %s appeared on pid 0x%x (%s) — takes its declared track "
                   "over from the %s pid 0x%x, no restart\n", d->rsync_slot > 0 ? d->rsync_slot : 0, j, want,
                   ls->id, avcodec_get_name(ls->codecpar->codec_id), dk == 2 ? "fallback" : "gone", d->ifmt->streams[was]->id);
        else
            av_log(NULL, AV_LOG_WARNING, "[PTV-DECL] in%d a:%d %s appeared on pid 0x%x (%s) — adopted on its declared "
                   "track, no restart\n", d->rsync_slot > 0 ? d->rsync_slot : 0, j, want, ls->id,
                   avcodec_get_name(ls->codecpar->codec_id));
        return 1;
    }
    return 0;
}

/* 2.4.1 T-506: a planned track of a standby start whose sound was not there when the source was bound (the picture came
 * first, the sound with a later PMT) takes the first stream its -map names — was: silent for the run. Every track whose
 * -map names it, as at a live start */
static int standby_adopt(DemuxArgs *d, int si, int junk)
{
    uint32_t way = 0;                            /* T-710: a slot's tracks whose stream is gone, free for another language */
    AVFormatContext *f = d->ifmt;
    uint64_t memb = 0, any = 0, flow = 0;
    int64_t now = av_gettime_relative(), dt;
    int j, cur, n = 0, slot = d->rsync_slot > 0 ? d->rsync_slot : 0;
    if (d->single ? !g_standby_start : junk)     /* (a mosaic slot that joined late too: only its unbound tracks are looked at; */
        return 0;                                /* a packet that is thrown away is no sound) */
    dt = FFMIN(now - d->a_any_wc, 500000);       /* (a hole in the whole source is nobody's silence) */
    if (f->streams[si]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO && avcodec_find_decoder(f->streams[si]->codecpar->codec_id)) {
        d->a_any_wc = now;
        if (!d->single && si < d->nb_streams_cap && si < 64)
            d->sb_last[si] = now;                /* it flows, whoever plays it */
    } else
        dt = 0;
    for (j = 0; j < d->n_audio && j < 32 && !d->single && d->a_any_wc == now; j++) {
        if ((cur = d->astream[j]) < 0)
            continue;
        if (cur == si) {
            d->a_miss_us[j] = 0;
            d->a_sent |= 1u << j;
            if ((d->aplan_fb >> j & 1) && !slot_stands_in(d, j)) {
                d->aplan_fb &= ~(1u << j);       /* its language came: it is the track's own again */
                if (d->aplan >> j & 1)
                    d->aid_set &= ~(1u << j);
            }
            continue;
        }
        d->a_miss_us[j] += dt;                   /* lost: as long as -lost_after; no more in the PMT (rule_rebind): 1 s */
        if ((((d->aplan_fb | d->a_stood) >> j & 1) || !(d->a_sent >> j & 1)) &&
            (d->a_miss_us[j] >= g_lost_after_us ||
             (d->a_miss_us[j] >= 1000000 && (d->a_orphan >> j & 1) &&
              !pmt_lists(d, f->streams[cur < PTV_AMOVE_MAX && d->amove_from[cur] ? d->amove_from[cur] - 1 : cur]->id))))
            way |= 1u << j;
    }
    for (j = 0; j < d->n_audio && ((d->astream[j] >= 0 && !((d->aplan_fb | way) >> j & 1)) || !d->abind[j][0] || d->astream[j] == si); j++) ;
    if (j == d->n_audio || si >= d->nb_streams_cap || si >= 64 || decl_any(d) ||
        f->streams[si]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO ||
        !avcodec_find_decoder(f->streams[si]->codecpar->codec_id))
        return 0;
    if (!d->sb_first[si])
        d->sb_first[si] = now;
    d->sb_last[si] = now;
    /* a rule picks among what the programme holds now; 1 s after this one's first packet, only among those that flow (a
     * better one the PMT names but nobody sends must not keep the track silent) */
    for (j = 0; j < FFMIN((int)f->nb_streams, 64); j++)
        if (f->streams[j]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO &&
            (now - d->sb_first[si] < 1000000 || now - d->sb_last[j] < 1000000)) {
            memb |= (uint64_t)!!decl_member(d, j) << j;
            any  |= (uint64_t)!!want_member(d, 1, j) << j;
        }
    for (j = 0; j < FFMIN((int)f->nb_streams, 64); j++)
        flow |= (uint64_t)(now - d->sb_last[j] < 1000000) << j;
    for (j = 0; j < d->n_audio; j++) {
        PtvBindRule r;
        PtvBindPick pk;
        int pp, fb = 0, was = d->astream[j];
        const uint64_t some = j < 32 && (way >> j & 1) ? flow : UINT64_MAX, mm = memb & some, aa = any & some;
        if ((was >= 0 && !((d->aplan_fb | way) >> j & 1)) || was == si || !d->abind[j][0])
            continue;                                /* (its own is lost: mm, aa only what flows, however good the others) */
        if ((pp = plan_pick(d, f, j, mm, aa, 0)) != -2) {   /* T-554 */
            if (pp == -1 && (was < 0 || (way >> j & 1)) && (some == flow || now - d->sb_first[si] >= 1000000))
                pp = plan_pick(d, f, j, mm, aa, 1), fb = 1;
            if (pp != si)
                continue;
        } else if (ptv_bind_parse(d->abind[j], &r) > 0) {
            /* T-710: a cell's track that had a sound: that language and role; the rule's choice only stands in for it */
            const int had = !d->single && d->aid_lang[j][0];
            if (!mm && r.kind != PTV_BIND_PID && r.kind != PTV_BIND_INDEX)
                continue;
            if (!had || ptv_bind_audio_in(f, slot, &r, 1, mm, d->aid_lang[j], d->aid_role[j], &pk, 1, 0) != 1) {
                if ((was >= 0 && !(way >> j & 1)) ||
                    ptv_bind_audio_in(f, slot, &r, !d->single, mm, NULL, 0, &pk, 1, 0) != 1)
                    continue;
                fb = had;
            }
            if (pk.stream != si)
                continue;
        } else if (!in_a_pmt(f, si) || avformat_match_stream_specifier(f, f->streams[si], d->abind[j]) <= 0)
            continue;
        ptv_tl_grow(d->tl, si + 1);
        if (d->wrap_last[si] == AV_NOPTS_VALUE)
            audio_seed(d, si);                       /* born after the open: the program clock's state */
        if (audio_bind_send(d, f, j, si) < 0)
            continue;
        n++;
        d->aplan_fb = (d->aplan_fb & ~(1u << j)) | (unsigned)fb << j;
        d->a_stood |= (unsigned)fb << j;
        d->a_sent |= 1u << j;
        d->a_miss_us[j] = 0;
        if (was >= 0) {                              /* the planned one is there: its own identity again (T-427) */
            if (!fb)
                d->aid_set &= ~(1u << j);
            d->a_orphan &= ~(1u << j);
            d->a_silent &= ~(1u << j);
        }
        av_log(NULL, AV_LOG_WARNING, "[PTV-BIND] in%d %s appeared on pid 0x%x (%s) — taken by its planned track a:%d%s\n",
               slot, d->abind[j], f->streams[si]->id, avcodec_get_name(f->streams[si]->codecpar->codec_id), j,
               fb ? " (not the planned language: until that comes)" : was >= 0 ? " (the planned language, instead of the stand-in)" : "");
    }
    return n > 0;
}

/* 2.3 T-543 (Codex merged review H1/H2/H4): declared track j gives up its source (why) — an und stream that feeds no
 * track and is in the PMT fills it (decl=2), else it is silent on its PID until its language appears (decl=1) */
/* an und stream that feeds no track, is in the PMT and FLOWS (a real packet in the last second; re-review: a dead one was
 * kept for good) → track j's fill (decl=2). 1 = filled */
/* a declared track has its own language from a live source (not orphaned / silent): labelled fills are not allowed then
 * (kept or taken — one rule, review) */
static int decl_own_live(const DemuxArgs *d)
{
    char w[4];
    int k;
    for (k = 0; k < d->n_audio && k < 32; k++)
        if (decl_lang(d, k, w) == 1 && d->astream[k] >= 0 && !((d->a_orphan | d->a_silent) >> k & 1))
            return 1;
    return 0;
}

static int decl_fill_und(DemuxArgs *d, int j, int skip, const char *want, const char *why)
{
    int64_t now = av_gettime_relative();
    int si, k, pass, anyd = 0, slot = d->rsync_slot > 0 ? d->rsync_slot : 0;
    char nl[4], *dp = strstr(d->abind[j], ",decl=");
    int lim = FFMIN3((int)d->ifmt->nb_streams, d->nb_streams_cap, 64);
    if (decl_reacquiring(d))
        return 0;
    anyd = decl_own_live(d);   /* a labelled fill (MISMATCH) only while no declared track has its own (as kept, H2) */
    for (pass = 0; pass < (anyd ? 1 : 2); pass++)
    for (si = 0; si < lim; si++) {   /* review: also a stream born after the open (its ignored packets: late_wc) */
        int64_t last = si >= d->nb_streams_open ? d->late_wc[si] :
                       d->wrap_wall_last && !(d->a_seeded >> si & 1) ? d->wrap_wall_last[si] : 0;
        if (si == skip || !(last && now - last < 1000000) || !decl_eligible(d, si, nl) ||
            !strcmp(nl, "und") == !!pass || decl_is_declared(d, nl))
            continue;
        for (k = 0; k < d->n_audio && d->astream[k] != si; k++) ;
        if (k < d->n_audio || !decl_member(d, si))
            continue;
        open_grow(d, si);
        if (audio_bind_send(d, d->ifmt, j, si) < 0)
            continue;
        if (dp) dp[6] = '2';
        if (j < 32) {
            d->aid_set &= ~(1u << j); d->a_orphan &= ~(1u << j); d->a_silent &= ~(1u << j);
        }
        av_log(NULL, AV_LOG_WARNING, "[PTV-DECL] in%d a:%d %s: %s — filled from pid 0x%x (%s) until %s appears\n",
               slot, j, want, why, d->ifmt->streams[si]->id, nl, want);
        return 1;
    }
    return 0;
}

static void decl_release(DemuxArgs *d, int j, const char *want, const char *why)
{
    int was = d->astream[j], slot = d->rsync_slot > 0 ? d->rsync_slot : 0;
    char *dp = strstr(d->abind[j], ",decl=");
    d->astream[j] = -1;
    if (j < 32) {
        d->aid_set &= ~(1u << j); d->a_orphan &= ~(1u << j); d->a_silent &= ~(1u << j);
    }
    if (decl_fill_und(d, j, was, want, why))
        return;
    if (dp) dp[6] = '1';
    av_log(NULL, AV_LOG_WARNING, "[PTV-DECL] in%d a:%d %s: %s — silent on its PID until it appears\n", slot, j, want, why);
}

/* 2.4.1 T-559: the languages the followed program carries that nobody declared, named once and again when they change.
 * No fault: they are not on the output */
static void decl_unused(DemuxArgs *d)
{
    char l[260] = "", nl[4], fl[4];        /* 64 languages */
    int si, k, n = 0;

    if (!d->pmt_seen || decl_reacquiring(d))   /* the followed program is not known: the list stays */
        return;
    for (si = 0; si < (int)d->ifmt->nb_streams && si < d->nb_streams_cap; si++) {
        if (!decl_eligible(d, si, nl))
            continue;
        for (k = 0; k < d->n_audio && !(d->astream[k] >= 0 && decl_eligible(d, d->astream[k], fl) && !strcmp(fl, nl)); k++) ;
        if (k == d->n_audio && strcmp(nl, "und") && !decl_is_declared(d, nl) &&
            decl_member(d, si) && !strstr(l, nl) && strlen(l) + 5 <= sizeof l) {
            av_strlcatf(l, sizeof l, " %s", nl);         /* (one that feeds a track is on the output) */
            n += !strstr(d->decl_unused, nl);
        }
    }
    if (!n && strlen(l) == strlen(d->decl_unused))       /* the same ones, in whatever order */
        return;
    av_strlcpy(d->decl_unused, l, sizeof d->decl_unused);
    if (l[0])
        av_log(NULL, AV_LOG_INFO, "[PTV-DECL] in%d the source also carries%s: not declared, not on the output\n",
               FFMAX(d->rsync_slot, 0), l);
}

/* 2.4.1 T-559: minutes the source has sent pictures without any caption data while the output has a caption track; 0 below
 * 10 (a programme or an ad break without captions is normal) */
static int decl_cc_missing(DemuxArgs *d, int64_t now)
{
    static int64_t lim;
    int64_t n = atomic_load_explicit(&g_cc_real, memory_order_relaxed);
    if (!lim) {
        const char *e = getenv("PTV_DECL_CC_S");
        lim = (e && atoi(e) > 0 ? atoi(e) : 600) * 1000000LL;
    }
    if (!atomic_load_explicit(&g_cc_on, memory_order_relaxed))
        return 0;
    if (n != d->decl_cc_n)
        d->decl_cc_us = 0;
    else if (d->decl_cc_wc && now - d->v_last_wc < 5000000)      /* only time with video counts (it may come in bursts): an outage says nothing */
        d->decl_cc_us += FFMIN(now - d->decl_cc_wc, 5000000);
    d->decl_cc_n  = n;
    d->decl_cc_wc = now;
    return d->decl_cc_us < lim ? 0 : FFMAX(1, (int)(d->decl_cc_us / 60000000));
}

/* 2.3 T-543 (T-559 audio part, decision 6 = alarm only): the declared layout against the source, once a second. ok =
 * every declared track on its own language; degraded = a track silent (its language absent) or filled (und, or a fallback
 * beside a matched language); mismatch = no declared language in the source at all while it carries other audio. The
 * state goes to the status line (decl=); not ok = one [PTV-DECL] WARNING a minute naming each track. Never a restart */
static void decl_watch(DemuxArgs *d, int64_t now)
{
    AVBPrint bp;
    char want[4], nl[4];
    int j, si, dk, nd = 0, own = 0, other = 0, st, ccm, pend = 0, slot = d->rsync_slot > 0 ? d->rsync_slot : 0;
    char why[160];
    /* a fallback whose own stream now carries the declared language (a PMT update on the same PID): its own. T-621 (3):
     * first, so the releases and fills below (decl_own_live) already count it as the language's own source */
    for (j = 0; j < d->n_audio; j++) {
        char *dp;
        si = d->astream[j];
        if (decl_lang(d, j, want) == 2 && si >= 0 && decl_eligible(d, si, nl) && !strcmp(nl, want) &&
            (dp = strstr(d->abind[j], ",decl=2"))) {
            dp[6] = '1';
            av_log(NULL, AV_LOG_WARNING, "[PTV-DECL] in%d a:%d %s: pid 0x%x now carries %s — its own language from "
                   "here on\n", slot, j, want, d->ifmt->streams[si]->id, want);
        }
    }
    /* Codex merged review H4: a bound declared track's stream that stopped being programme audio (a PMT update flagged it
     * audio description / commentary, or moved it to a codec with no decoder here) is let go */
    for (j = 0; j < d->n_audio; j++) {
        int sj = d->astream[j], dkj = decl_lang(d, j, want);
        if (!dkj || sj < 0 || sj >= (int)d->ifmt->nb_streams)
            continue;
        if (!decl_eligible(d, sj, nl))
            snprintf(why, sizeof why, "pid 0x%x is no longer programme audio (audio description, commentary or no "
                     "decoder)", d->ifmt->streams[sj]->id);
        /* Fable review L2: a DVB supplementary-audio descriptor can overwrite an own track's language on its PID */
        else if (dkj == 1 && strcmp(nl, want) && strcmp(nl, "und"))
            snprintf(why, sizeof why, "pid 0x%x now carries %s", d->ifmt->streams[sj]->id, nl);
        /* Fable review M1: its stream gone / silent past -lost_after (T-427 found nothing in its language) — an und
         * stream that flows fills it, else silent; the stream coming back is adopted again (decl_adopt / the fill) */
        else if (j < 32 && (d->a_orphan >> j & 1))
            snprintf(why, sizeof why, "pid 0x%x gone", d->ifmt->streams[sj]->id);
        else
            continue;
        decl_release(d, j, want, why);
    }
    /* Codex re-review H3: a fallback's stream now carries ANOTHER declared language (a PMT update labelled it) — it goes
     * to that language's track when that one has no source of its own; the displaced track is released (an und fill, or
     * silent until its language appears). Merged review H1: released also when that track has its own — never two
     * tracks in one language, one stream on one track */
    for (j = 0; j < d->n_audio; j++) {
        int k, sj = d->astream[j], nomove;
        char wk[4];
        if (decl_lang(d, j, want) != 2 || sj < 0 || !decl_eligible(d, sj, nl) || !strcmp(nl, want) || !strcmp(nl, "und") ||
            !decl_is_declared(d, nl))
            continue;                    /* a labelled fill in an undeclared language: H2 below */
        /* Codex review (pre11) M1: no hand-over to the other track while the program is re-acquired, nor of a PID the
         * followed program does not list — the displaced fill is released all the same (re-check M2) */
        nomove = decl_reacquiring(d) || !decl_member(d, sj);
        snprintf(why, sizeof why, "pid 0x%x (its fill) now carries %s", d->ifmt->streams[sj]->id, nl);
        for (k = 0; !nomove && k < d->n_audio; k++) {
            int dkk = decl_lang(d, k, wk);
            char *dp;
            if (k == j || !dkk || strcmp(wk, nl) ||
                !(d->astream[k] < 0 || dkk == 2 || (k < 32 && (d->a_orphan >> k & 1))))
                continue;
            if (audio_bind_send(d, d->ifmt, k, sj) < 0)
                break;
            if ((dp = strstr(d->abind[k], ",decl=2")))
                dp[6] = '1';
            if (k < 32) {
                d->aid_set &= ~(1u << k); d->a_orphan &= ~(1u << k); d->a_silent &= ~(1u << k);
            }
            av_log(NULL, AV_LOG_WARNING, "[PTV-DECL] in%d pid 0x%x now carries %s — moved from a:%d %s (filled) to its "
                   "declared track a:%d\n", slot, d->ifmt->streams[sj]->id, nl, j, want, k);
            break;
        }
        if (d->astream[j] == sj)
            decl_release(d, j, want, why);
    }
    /* re-review: a declared track without a source takes an und stream that flows (the start's rule, at run time: an und
     * stream that appears or comes back) */
    for (j = 0; j < d->n_audio; j++)
        if (decl_lang(d, j, want) && d->astream[j] < 0)
            decl_fill_und(d, j, -1, want, "not in the source");
    /* Codex merged review H2: a labelled fill is only for a source with no declared language at all — once a declared
     * track has its own, a track filled from another language's stream gives it up (und fills stay) */
    own = decl_own_live(d);
    for (j = 0; own && j < d->n_audio; j++) {
        int sj = d->astream[j];
        if (decl_lang(d, j, want) != 2 || sj < 0 || !decl_eligible(d, sj, nl) || !strcmp(nl, "und") || !strcmp(nl, want))
            continue;
        snprintf(why, sizeof why, "a declared language is in the source now — pid 0x%x (%s) is not its fill any more",
                 d->ifmt->streams[sj]->id, nl);
        decl_release(d, j, want, why);
    }
    own = 0;
    for (j = 0; j < d->n_audio; j++)
        if ((dk = decl_lang(d, j, want))) {
            si = d->astream[j];
            nd++;
            pend += si < 0 || dk == 2 || (j < 32 && ((d->a_orphan | d->a_silent) >> j & 1));
            own += dk == 1 && si >= 0 && j < 32 &&
                   !((d->a_orphan | d->a_silent) >> j & 1);   /* its stream gone / silent = not ok */
        }
    d->decl_pending = pend;
    if (!nd)
        return;
    /* mismatch needs other audio the source carries NOW: an undeclared language, in the PMT, with a packet in the last
     * second (a stream past the open count: its ignored packets) — a declared language present but silent is degraded */
    for (si = 0; si < (int)d->ifmt->nb_streams && si < d->nb_streams_cap && !other; si++) {
        int64_t last = si >= 64 ? 0 : si >= d->nb_streams_open ? d->late_wc[si] :
                       d->wrap_wall_last && !(d->a_seeded >> si & 1) ? d->wrap_wall_last[si] : 0;
        if (!decl_eligible(d, si, nl) || !strcmp(nl, "und") || decl_is_declared(d, nl))
            continue;
        if (!decl_member(d, si))
            continue;
        if (!(last && now - last < 1000000))
            continue;
        other = 1;
    }
    decl_unused(d);
    ccm = decl_cc_missing(d, now);
    st = own == nd ? ccm ? 2 : 1 : !own && other ? 3 : 2;
    atomic_store_explicit(&g_decl_state, st, memory_order_relaxed);
    if (st == 1) {
        if (d->decl_warn_wc)
            av_log(NULL, AV_LOG_WARNING, "[PTV-DECL] in%d every declared track has its own source again\n", slot);
        d->decl_warn_wc = 0;
        return;
    }
    if (d->decl_warn_wc && now - d->decl_warn_wc < 60000000)
        return;
    d->decl_warn_wc = now;
    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_AUTOMATIC);
    for (j = 0; j < d->n_audio; j++) {
        if (!(dk = decl_lang(d, j, want)))
            continue;
        si = d->astream[j];
        av_bprintf(&bp, "%sa:%d %s %s", bp.len ? ", " : "", j, want,
                   si < 0 ? "silent" : j < 32 && ((d->a_orphan | d->a_silent) >> j & 1) ? "silent (its stream gone)" :
                   dk == 2 ? "filled" : "ok");
        if (si >= 0 && dk == 2)
            av_bprintf(&bp, " from pid 0x%x", d->ifmt->streams[si]->id);
    }
    if (ccm)
        av_bprintf(&bp, ", captions: none in the source for %d min", ccm);
    av_log(NULL, AV_LOG_WARNING, "[PTV-DECL] in%d %s: %s\n", slot,
           st == 3 ? "MISMATCH — no declared language in the source" : "DEGRADED", bp.str);
    av_bprint_finalize(&bp, NULL);
}

static int pmt_lists(const DemuxArgs *d, int id)
{
    int b;
    for (b = 0; b < d->pmt_n; b++)
        if (d->pmt_pid[b] == id)
            return 1;
    return 0;
}

/* 2.2 T-427 (spec §7.3, D36): a rule's track follows its source inside its language + role. Its stream gone from the PMT
 * or silent past -lost_after → the rule runs again on what is there now, limited to the track's identity; the original
 * back and ranking first again → back to it. Nothing in the group → the track stays silent (strict across languages).
 * Another stream counts only while in the PMT with a packet in the last second; the bound one until -lost_after. Pins
 * (a:pid / a:index) and copied tracks never move. Demux thread, once a second, while the video flows. */
static void rule_rebind(DemuxArgs *d, int64_t now)
{
    AVFormatContext *f = d->ifmt;
    int slot = d->rsync_slot > 0 ? d->rsync_slot : 0, j, si;
    for (j = 0; j < d->n_audio && j < 32; j++) {
        PtvBindRule r;
        PtvBindPick pk;
        uint64_t present = 0;
        int cur = d->astream[j], feed, leaving, moved, moving;
        if (cur < 0 || !d->abind[j][0] || ptv_bind_parse(d->abind[j], &r) <= 0 ||
            r.kind == PTV_BIND_PID || r.kind == PTV_BIND_INDEX)
            continue;
        if (!(d->aid_set & (1u << j))) {
            if (ptv_bind_ident(f, slot, cur, d->aid_lang[j], &d->aid_role[j]) < 0)
                continue;
            d->aid_set |= 1u << j;
        }
        feed = cur < PTV_AMOVE_MAX && d->amove_from[cur] ? d->amove_from[cur] - 1 : cur;   /* T-725: the PID it comes from */
        for (si = 0; si < d->nb_streams_open && si < 64; si++) {
            int64_t last = d->wrap_wall_last ? d->wrap_wall_last[si] : 0;
            int k;
            if (si < PTV_AMOVE_MAX && ((d->amove_to[si] && amove_codec(d, si)) ||
                                       (d->amove_alt[si] && reopen_consumed(d, d->amove_alt[si] - 1))))
                continue;                    /* T-620 (Codex re-check H1): its packets go on as the bound stream's (T-484);
                                              * T-691: so will a linked one's */
            if (r.decl) {   /* 2.3 T-543 (merged review H1): a stream another track feeds is that track's */
                for (k = 0; k < d->n_audio && (k == j || d->astream[k] != si); k++) ;
                if (k < d->n_audio)
                    continue;
            }
            /* 2.3 T-543 (review), 2.4.1 T-506 every rule: a bound stream that never sent a packet counts from its bind (or
             * the video's flow) — gone after -lost_after like a stream that stopped; was present for good */
            if (!last && si == cur)
                last = FFMAX(d->a_bind_wc[j], 1);
            if (pmt_lists(d, f->streams[si == cur ? feed : si]->id) && avcodec_find_decoder(f->streams[si]->codecpar->codec_id) &&
                (si != cur || feed == cur || amove_fits(f->streams[feed], f->streams[cur])) &&   /* (its codec, no new role) */
                (si == cur ? !last || now - FFMAX(last, d->v_flow_wc) < g_lost_after_us
                           : last && now - last < 1000000 && !(d->a_seeded >> si & 1)))
                present |= 1ULL << si;   /* 2.3 T-543: a seeded stream's wall stamp is the video's, not an arrival */
        }
        if (!d->pmt_seen)
            continue;                    /* the PMT not read yet (start, a reopen): nothing to judge against */
        /* 2.4.2 T-725: the picture is on its way to another PID too (an ad clip, the return from one): audio_move_check follows
         * the program with both, on this stream's program clock. A re-bind here came first, on the other stream's. Its two
         * windows (the sound's stop to the video's move, that to its own) are over 10 s after this stream went */
        if (cur < 64 && (present >> cur & 1))
            d->a_gone_wc[j] = 0;
        else if (!d->a_gone_wc[j])
            d->a_gone_wc[j] = now;
        leaving = !pmt_lists(d, f->streams[d->vstream]->id);     /* its move is still to come */
        moved   = d->vmove_wc && now - d->vmove_wc < 5000000;
        moving = cur < PTV_AMOVE_MAX && d->a_gone_wc[j] && now - d->a_gone_wc[j] < 10000000 && d->reopen && !decl_any(d) &&
                 (leaving || moved);
        /* Codex re-review (T-543) M4: present = 0 means "all" to the selector — here it means nothing qualifies; a pick
         * past the 64-stream window or (a declared track) one without a decoder is no pick either */
        if (!present || ptv_bind_audio_in(f, slot, &r, !d->single, present, d->aid_lang[j], d->aid_role[j],
                                          &pk, 1, 0) != 1 || pk.stream < 0 || pk.stream >= 64 ||
            (r.decl && !avcodec_find_decoder(f->streams[pk.stream]->codecpar->codec_id))) {
            if ((cur >= 64 || !(present >> cur & 1)) && !moving && !(d->a_orphan & (1u << j)) &&
                !(feed != cur && amove_codec(d, feed) && now - d->amove_last[feed] < 2000000)) {   /* (still heard, for want of a better one) */
                d->a_orphan |= 1u << j;
                av_log(NULL, AV_LOG_WARNING, "[PTV-BIND] in%d a:%d %s: pid 0x%x gone and no other %s track — silent until "
                       "one comes (the output track stays)\n", slot, j, d->abind[j], f->streams[cur]->id, d->aid_lang[j]);
            }
            continue;
        }
        d->a_orphan &= ~(1u << j);
        if (moving && pk.stream != cur && ((d->reopen_new | d->grow_new) >> pk.stream & 1) &&      /* one it looks at */
            !reopen_consumed(d, pk.stream) && d->amove_run[pk.stream] >= d->amove_last[feed] - PTV_AMOVE_LAP_US &&
            /* the sound stopped for the picture's last move, or for the one to come (2.5-3 s after its last packet): within 5 s of it */
            (moved && d->amove_last[feed] <= d->vmove_wc ? d->vmove_wc - d->amove_last[feed] < 5000000 :
             leaving && d->v_last_wc - d->amove_last[feed] < 3000000) &&
            amove_fits(f->streams[pk.stream], f->streams[cur]))
            continue;
        if (pk.stream == cur || audio_bind_send(d, d->ifmt, j, pk.stream) < 0)
            continue;
        d->a_silent &= ~(1u << j);       /* (the stream it left was) */
        d->a_gone_wc[j] = 0;
        av_log(NULL, AV_LOG_WARNING, "[PTV-BIND] in%d a:%d %s re-bound: pid 0x%x → 0x%x %s %dch %s (%s)\n", slot, j,
               d->abind[j], f->streams[cur]->id, f->streams[pk.stream]->id,
               avcodec_get_name(f->streams[pk.stream]->codecpar->codec_id),
               f->streams[pk.stream]->codecpar->ch_layout.nb_channels, d->aid_lang[j],
               cur < 64 && (present >> cur & 1) ? "ranks first again" : "its stream is gone; same language + role");
    }
}

/* the followed program's PMT has a new version (checked per packet: a re-bind follows it at once, T-427) */
static int pmt_moved(const DemuxArgs *d)
{
    unsigned i;
    if (!d->pmt_seen)
        return 0;
    for (i = 0; i < d->ifmt->nb_programs; i++)
        if (d->ifmt->programs[i]->id == d->pmt_prog)
            return d->ifmt->programs[i]->pmt_version != d->pmt_ver;
    return 0;
}

/* 2.1 T-003 step 1: what changed in the source, logged once — the PMT's version (with the PIDs it added and dropped) and
 * a MAPPED audio stream that goes silent while the video flows (sync_check restarts such a channel as DEAD_AUDIO_TRACK
 * with nothing in our log to say why). Called from the demux loop at most once a second. */
static void ptv_src_check(DemuxArgs *d, int64_t now)
{
    AVFormatContext *f = d->ifmt;
    int slot = d->rsync_slot > 0 ? d->rsync_slot : 0, i, j;
    d->src_chk_wc = now;
    if (d->pmt_seen) {   /* 2.3 T-543 review: a service-ID change (a backup mux) empties the followed program — the one with
                          * the video is followed from here (its PIDs are the membership test of T-427 / declared audio) */
        int ok = 0;
        for (i = 0; i < (int)f->nb_programs && !ok; i++)
            ok = f->programs[i]->id == d->pmt_prog && f->programs[i]->nb_stream_indexes > 0;
        if (!ok) {
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d program %d gone from the source — following the program with "
                   "the video\n", slot, d->pmt_prog);
            d->pmt_seen = 0;
            d->pmt_reacq_wc = now;
        }
    }
    for (i = 0; i < (int)f->nb_programs; i++) {
        const AVProgram *p = f->programs[i];
        int has_v = 0, n = 0, pid[PTV_SRC_PIDS];
        for (j = 0; j < (int)p->nb_stream_indexes; j++)
            has_v |= (int)p->stream_index[j] == d->vstream;
        if (d->pmt_seen ? p->id != d->pmt_prog : !has_v)
            continue;                               /* followed by id: a PMT update rebuilds its stream list */
        for (j = 0; j < (int)p->nb_stream_indexes && n < PTV_SRC_PIDS; j++)
            pid[n++] = f->streams[p->stream_index[j]]->id;
        if (d->pmt_seen && p->pmt_version != d->pmt_ver) {
            char add[160] = "", del[160] = "";
            int a, b;
            for (a = 0; a < n; a++) {
                for (b = 0; b < d->pmt_n && d->pmt_pid[b] != pid[a]; b++) ;
                if (b == d->pmt_n)
                    av_strlcatf(add, sizeof(add), " 0x%x", pid[a]);
            }
            for (b = 0; b < d->pmt_n; b++) {
                for (a = 0; a < n && pid[a] != d->pmt_pid[b]; a++) ;
                if (a == n)
                    av_strlcatf(del, sizeof(del), " 0x%x", d->pmt_pid[b]);
            }
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d PMT version %d \xe2\x86\x92 %d (program %d): %d streams; added:%s; "
                   "gone:%s\n", slot, d->pmt_ver, p->pmt_version, p->id, n, *add ? add : " -", *del ? del : " -");
        }
        d->pmt_seen = 1;
        d->pmt_reacq_wc = 0;
        d->pmt_prog = p->id;
        d->pmt_ver  = p->pmt_version;
        d->pmt_n    = n;
        memcpy(d->pmt_pid, pid, n * sizeof(*pid));
        break;
    }
    want_scan(d);                                   /* T-554 */
    /* 2.2.1 T-493: a copied subtitle track follows what the source's PMT now says about it — ffmpeg updates the input
     * stream at a new PMT version (language, page ids / type, hearing impaired); the mux threads put it on the outputs.
     * Compared every check, not only at a version change: the version the bind saw may already be the new one */
    for (i = 0; i < d->n_pass && d->pass; i++) {
        PassStream *ps = &d->pass[i];
        const AVStream *is;
        const AVDictionaryEntry *nl;
        int nx, hi;
        if (!ps->lang_follow || ps->in_index < 0 || ps->in_index >= (int)f->nb_streams)
            continue;
        is = f->streams[ps->in_index];
        nl = av_dict_get(is->metadata, "language", NULL, 0);
        if (!nl || !nl->value[0])
            continue;                               /* a PMT without the language keeps the last one */
        nx = is->codecpar->extradata_size > 0 && is->codecpar->extradata_size <= (int)sizeof ps->lang_xd ?
             is->codecpar->extradata_size : 0;
        hi = !!(is->disposition & AV_DISPOSITION_HEARING_IMPAIRED);
        if (!strcmp(nl->value, ps->lang_now) && hi == ps->lang_hi && nx == ps->lang_xd_n &&
            (!nx || !memcmp(is->codecpar->extradata, ps->lang_xd, nx)))
            continue;
        av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d pid 0x%x (%s): the source's PMT says %s%s (was %s) — the output "
               "follows\n", slot, is->id, avcodec_get_name(is->codecpar->codec_id), nl->value,
               hi ? ", hearing impaired" : "", ps->lang_now[0] ? ps->lang_now : "und");
        pthread_mutex_lock(&g_lang_lock);
        av_strlcpy(ps->lang_now, nl->value, sizeof ps->lang_now);
        if (nx)
            memcpy(ps->lang_xd, is->codecpar->extradata, nx);
        ps->lang_xd_n = nx;
        ps->lang_hi   = hi;
        pthread_mutex_unlock(&g_lang_lock);
        atomic_fetch_add_explicit(&g_lang_gen, 1, memory_order_release);
    }
    for (j = 0; j < d->n_audio && j < 32; j++) {
        int s = d->astream[j];
        const AVDictionaryEntry *lang;
        int64_t last;
        if (s >= 0 && s < d->nb_streams_open && d->a_silent_pid[j] != f->streams[s]->id)
            d->a_silent &= ~(1u << j);              /* the mark is one PID's: another one starts without it */
        if (s < 0 || s >= d->nb_streams_open || !d->wrap_wall_last || !(last = d->wrap_wall_last[s]))
            continue;                               /* not mapped to this source / never flowed */
        last = FFMAX(last, d->v_flow_wc);           /* a whole-source outage is not the audio's silence */
        lang = av_dict_get(f->streams[s]->metadata, "language", NULL, 0);
        if (!(d->a_silent & (1u << j)) && now - last >= 10000000 && now - d->v_last_wc < 1000000) {
            d->a_silent |= 1u << j;
            d->a_silent_wc[j]  = now;
            d->a_silent_pid[j] = f->streams[s]->id;
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d audio track %d (stream #%d, pid 0x%x, %s) silent for %.0f s "
                   "while the video flows\n", slot, j, s, f->streams[s]->id, lang ? lang->value : "und",
                   (now - last) / 1e6);
        } else if ((d->a_silent & (1u << j)) && d->wrap_wall_last[s] > d->a_silent_wc[j]) {   /* its own packet since, whatever the video does */
            d->a_silent &= ~(1u << j);
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d audio track %d (stream #%d, pid 0x%x) flowing again\n",
                   slot, j, s, f->streams[s]->id);
        }
    }
    if (d->pmt_seen && now - d->v_last_wc < 1000000)   /* 2.2 T-427: not during a whole-source outage (the hold's) */
        rule_rebind(d, now);
    decl_watch(d, now);
}

void *demux_thread(void *arg)
{
    DemuxArgs *d = arg;
    AVPacket *pkt = av_packet_alloc();
    int64_t diag_last = av_gettime_relative();
    int phys = -1;                         /* 2.3 T-608: the packet's stream before a T-484 take-over remap */
    int ret = 0;
    int rd_ret = 0, rd_force = 0;   /* 2.0.0-pre5: read result / forced reopen */

    if (d->reopen && d->single)     /* 2.0.0-pre5: the no-video read interrupt goes live with the thread */
        atomic_store_explicit(&g_src_icb_armed, 1, memory_order_relaxed);
    if (d->single && g_vmap) {      /* 2.0.1 T-360: the read interrupt releases held copies on this thread */
        icb_tid = pthread_self();
        icb_da  = d;
    }

    if (!pkt)
        goto end;
    for (;;) {
        if (g_t_us > 0 && atomic_load_explicit(&g_t_stop, memory_order_relaxed)) {
            av_log(NULL, AV_LOG_INFO, "ptvencoder: -t reached — input '%s' stops pulling (flush to clean exit)\n", d->url);
            break;                                 /* rider (b): ride the file-EOF teardown */
        }
        if (!d->ifmt) {   /* 2.0.2 T-386: a mosaic slot not live at the start — acquire it here (no heartbeat while
                           * waiting: a slot without a source is not a wedged decoder), then bind it */
            int br = -1;
            if (!d->in || ptv_slot_acquire(d->in, d->rsync_slot) < 0 || (br = slot_bind(d)) < 0) {
                if (d->single && br == AVERROR(ENOMEM)) {   /* T-506: half bound — nothing to try again on */
                    av_log(NULL, AV_LOG_ERROR, "[PTV-SRC] in0 no memory to bind the source — exiting 4 for a re-probe\n");
                    fflush(NULL);
                    _exit(4);
                }
                if (d->in && d->in->ifmt && !d->ifmt)
                    avformat_close_input(&d->in->ifmt);
                if (atomic_load_explicit(&g_t_stop, memory_order_relaxed))
                    break;
                av_usleep(1000000);
            }
            continue;
        }
        /* 1.0.1-pre21 heartbeat: input-flow evidence + video_q depth for the [PTV-STALL]
         * watchdog (a vdec stall only reports while THIS keeps advancing — a dead input is
         * starvation, not a wedge). */
        if (d->rsync_slot >= 0 && d->rsync_slot < PTV_MAX_INPUT) {
            atomic_store_explicit(&g_hb_demux_wall[d->rsync_slot],
                                  av_gettime_relative(), memory_order_relaxed);
            atomic_store_explicit(&g_hb_vq[d->rsync_slot],
                                  av_thread_message_queue_nb_elems(d->video_q),
                                  memory_order_relaxed);
        }
        {   /* 2.0.0-pre5: video gone while other packets keep flowing — reopen after 2 x -lost_after. 2.2.3 T-529: not
             * while the source's audio arrives (the sound continues through a video-only outage, spec §5.1) */
            int64_t vr = atomic_load_explicit(&g_src_vread_wc, memory_order_relaxed);
            rd_force = (d->reopen && d->single && vr && !ptv_src_audio_flowing() &&
                        av_gettime_relative() - vr > 2 * g_lost_after_us) || d->vmove_force;
        }
        if (rd_force || (rd_ret = av_read_frame(d->ifmt, pkt)) < 0) {
            /* pre17 R1: a live mv net input must NEVER EOF-latch its slot (rw_timeout expiry
             * on a >=30min outage previously slated the cell forever AND held the corrector
             * mosaic-wide via the slate mask). Reopen-retry with bounded backoff, forever;
             * validation failures (source reshaped) keep retrying too. The old ctx keeps
             * carrying the reads until a validated replacement lands. */
            if (d->reopen) {
                /* the layout AT OPEN: streams lavf added later (T-064) are not part of it — with the
                 * live count a clean source never matched again after one corrupt PID */
                unsigned old_nb = d->nb_streams_open, oi;
                ReopenShape old_buf[64], *old_shape = old_buf;
                int64_t backoff = 1000000, rlog = 0, lost_t0 = av_gettime_relative();
                int attempt = 0;
                /* every stream of the open layout is validated (2.3 T-543 review: was the first 64 only — a shorter or
                 * changed return past them went unseen, a mapped index past the new count read out of bounds) */
                if (old_nb > 64 && !(old_shape = av_malloc_array(old_nb, sizeof(*old_shape)))) {
                    av_log(NULL, AV_LOG_ERROR, "[PTV-SRC] in0 no memory to validate the %u-stream layout on a reopen — "
                           "exiting 4 for a re-probe\n", old_nb);   /* never a partly validated layout (review) */
                    fflush(NULL);
                    _exit(4);
                }
                for (oi = 0; oi < old_nb; oi++)
                    reopen_shape_fill(&old_shape[oi], d->ifmt->streams[oi]);
                for (oi = 0; oi < d->ifmt->nb_streams && oi < PTV_AMOVE_MAX; oi++) {   /* T-620 (Fable): a take-over stream is
                                                                * late-born; T-691: matched per attempt (reopen_alias_pick) */
                    const AVDictionaryEntry *pl = av_dict_get(d->ifmt->streams[oi]->metadata, "language", NULL, 0);
                    d->amove_pid[oi].id = d->ifmt->streams[oi]->id;   /* Fable L-c; candidate review H1: its own language, the */
                    snprintf(d->amove_pid[oi].lang, sizeof d->amove_pid[oi].lang, "%s", no_und(pl ? pl->value : NULL));   /* original's kept */
                    if (d->amove_alt[oi] && !(d->amove_clip >> oi & 1) &&      /* T-691: the programme's PID behind a clip's: a */
                        (d->amove_clip >> (d->amove_from[d->amove_alt[oi] - 1] - 1) & 1))     /* T-484 candidate after it */
                        d->reopen_new |= 1ULL << oi;
                }
                if (d->single) {
                    int64_t vr = atomic_load_explicit(&g_src_vread_wc, memory_order_relaxed);
                    av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 LOST: %s (no video for %.1f s, %d flushed "
                           "PES tails dropped) — reopening\n",
                           d->vmove_force ? "the video moved to a new PID" :
                           rd_force ? "video gone while other packets flow" :
                           rd_ret == AVERROR_EXIT ? "no video or sound" :   /* T-570: the -lost_after cut, not a shutdown */
                           av_err2str(rd_ret),
                           vr ? (lost_t0 - vr) / 1e6 : 0.0, d->tail_flushed);
                    d->tail_flushed = 0;
                    atomic_store_explicit(&g_src_icb_armed, 0, memory_order_relaxed);
                } else if (d->tail_flushed) {
                    av_log(NULL, AV_LOG_WARNING, "[PTV-REOPEN] input '%s' read failed (%s) — %d flushed PES tails "
                           "dropped\n", d->url, av_err2str(rd_ret), d->tail_flushed);
                    d->tail_flushed = 0;
                }
                rd_force = 0;
                d->vmove_force = 0; d->vmove_n = 0; d->v_last_wc = 0;
                /* Close the dead ctx BEFORE retrying: its udp socket (with the fifo reader
                 * thread) stays bound otherwise and STEALS the datagrams from the re-bind —
                 * measured: the reopen loop failed forever after the source resumed (r1 gate,
                 * first round). We are in an outage; there is nothing left to read from it. */
                avformat_close_input(&d->ifmt);
                if (d->ifmt_home) *d->ifmt_home = NULL;
                for (;;) {
                    if (g_t_us > 0 && atomic_load_explicit(&g_t_stop, memory_order_relaxed)) {
                        if (old_shape != old_buf)
                            av_freep(&old_shape);
                        goto end;                  /* rider (b): -t ends the retry-forever loop too */
                    }
                    int rr;
                    int64_t at0;
                    if (d->single) {   /* each attempt gets a full -lost_after before the no-video cut */
                        atomic_store_explicit(&g_src_vread_wc, av_gettime_relative(), memory_order_relaxed);
                        atomic_store_explicit(&g_src_icb_armed, 1, memory_order_relaxed);
                    }
                    attempt++;
                    at0 = av_gettime_relative();
                    rr = demux_reopen_once(d, old_nb, old_shape);
                    if (!d->single && rr != AVERROR(EINVAL))
                        d->short_wc = 0;               /* T-710: the 10 s are of a source that is there */
                    if (rr >= 0)
                        break;
                    if (rr == PTV_REOPEN_RESHAPED) {
                        /* 2.0.0 exits for a supervised respawn: the wrapper re-probes and builds the new
                         * plan (in-process re-binding is 2.1). Exit 4 (3 = the wrapper's duplicate refusal). */
                        av_log(NULL, AV_LOG_ERROR, "[PTV-SRC] in0 reshaped source — exiting 4 for a re-probe\n");
                        fflush(NULL);
                        _exit(4);
                    }
                    if (d->single) {
                        backoff = (int64_t)g_backoff_s[FFMIN(attempt, g_backoff_n) - 1] * 1000000;
                        if (ptv_url_passive(d->url))   /* the attempt was the wait; keep 1 s between starts
                                                          * (measured: stop_300 rejoined 19 s after the source) */
                            backoff = FFMAX(0, 1000000 - (av_gettime_relative() - at0));
                        atomic_store_explicit(&g_src_icb_armed, 0, memory_order_relaxed);
                    }
                    if (!rlog || av_gettime_relative() - rlog > 30000000) {
                        rlog = av_gettime_relative();
                        if (d->single) {
                            /* 2.2.7 T-570: AVERROR_EXIT here is the -lost_after cut of ptv_src_interrupt (its only
                             * non-zero return), not a shutdown: name it ("Immediate exit requested" read as an abort) */
                            char why[AV_ERROR_MAX_STRING_SIZE + 32];
                            if (rr == AVERROR_EXIT)
                                snprintf(why, sizeof(why), "no video within %.0f s", g_lost_after_us / 1e6);
                            else
                                av_strlcpy(why, av_err2str(rr), sizeof(why));
                            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 LOST %.0f s on %s — reopen attempt #%d "
                                   "failed (%s), next in %.0f s\n", (av_gettime_relative() - lost_t0) / 1e6,
                                   d->url, attempt, why, backoff / 1e6);
                        } else
                            av_log(NULL, AV_LOG_WARNING,                 /* T-486: EINVAL = it came back, other layout */
                                   "[PTV-REOPEN] input '%s' %s — retrying (backoff %.0fs)\n", d->url,
                                   rr == AVERROR(EINVAL) ? "came back with another stream layout, not taken" : "still down",
                                   backoff / 1e6);
                    }
                    /* in 0.1 s steps: -t ends the wait too (review of T-554) */
                    for (int64_t left = backoff; left > 0 && !(g_t_us > 0 &&
                         atomic_load_explicit(&g_t_stop, memory_order_relaxed)); left -= 100000)
                        av_usleep((unsigned)FFMIN(left, 100000));
                    if (!d->single && backoff < 5000000) backoff += 1000000;
                }
                if (old_shape != old_buf)
                    av_freep(&old_shape);
                if (d->single)
                    av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 LOST \xe2\x86\x92 reopened after %.1f s (attempt #%d)\n",
                           (av_gettime_relative() - lost_t0) / 1e6, attempt);
                continue;
            }
            break;
        }
        /* 2.0.0-pre5: a failed read makes mpegts hand back its pending PES (one per call) BEFORE the
         * error; pb->error is already set. These are pre-gap tails arriving a read timeout late:
         * classified as a rejoin they armed a false BURST (BANK to 12 s) and re-stamped video arrival.
         * The reopen follows, so drop them (a lone stale frame/audio frame under a hold).
         * 2.2 T-449: a mosaic slot too — kept, the tail was the slot's last arrival, so the hole measured from the
         * timeout and the timeline erased the timeout's length of it as flow (cor-3 Curiosity 2026-11-06: 1801 s of a
         * 19 h outage; the slot re-locked +1801 s and its audio never came back) */
        /* 2.4.1 T-708: the error stays set in pb when the source delivers again on the same socket (the timeout fell inside a
         * reopen's probe that then succeeded, or mpegts looked for its sync over it): every packet from then on was dropped
         * as a tail, a mosaic cell stayed on bars until a restart. It is over once more has been read than at its first tail */
        if (d->reopen && d->ifmt->pb && d->ifmt->pb->error && d->tail_flushed && !d->ifmt->pb->eof_reached &&
            d->ifmt->pb->bytes_read > d->tail_br) {
            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d delivers again after a read timeout — %d packets from before it "
                   "dropped\n", FFMAX(d->rsync_slot, 0), d->tail_flushed);
            d->ifmt->pb->error = 0;
            d->tail_flushed    = 0;
        }
        if (d->reopen && d->ifmt->pb && d->ifmt->pb->error) {
            if (!d->tail_flushed || d->ifmt->pb->eof_reached)      /* (or it fell silent once more) */
                d->tail_br = d->ifmt->pb->bytes_read;
            d->tail_flushed++;
            memset(d->tko_ok, 0, sizeof(d->tko_ok));   /* 2.3 T-608: a dropped packet ends every label chain */
            av_packet_unref(pkt);
            continue;
        }
        /* 1.2.2 T-064: lavf adds an AVStream mid-run for every new PMT PID and, with auto_guess,
         * for any unknown PID that starts a PES — one corrupt TS header after an outage is enough.
         * The per-stream arrays are sized to the stream count at open, and a late-born stream is
         * routed nowhere (dispatch matches only the streams bound at open): drop its packets here,
         * before any bookkeeping indexes them (was a heap overflow in demux_unwrap). */
        /* 2.2.1 T-484: a moved audio PID's packets go on as the bound stream's (taken over below); the bound PID itself
         * flowing again ends it (the source moved back) */
        phys = pkt->stream_index;                  /* 2.3 T-608: the stream lavf read it from */
        d->tko_syn = 0;
        if (pkt->stream_index < PTV_AMOVE_MAX) {
            int si = pkt->stream_index;
            int64_t awc = av_gettime_relative(), away = awc - d->amove_last[si];
            /* T-691: away for longer than the window in audio_move_check: a stream that ran across the bound one's stop is
             * never born anew */
            /* (T-725: its pause within 10 s of a take-over's end, too: the PID of a clip, back at the next one however soon) */
            if (!d->amove_run[si] || awc - d->amove_last[si] > ((d->amove_ended >> si & 1) &&
                                                                d->amove_last[si] - d->amove_run[si] < 10000000 ? 2000000 : 10000000)) {
                d->amove_run[si] = awc;
                d->amove_ended  &= ~(1ULL << si);
            }
            d->amove_last[si] = awc;
            if (d->amove_from[si]) {
                int ni = d->amove_from[si] - 1, k;
                for (k = 0; k < PTV_AMOVE_MAX; k++)
                    if (d->amove_alt[k] == si + 1 || k == ni) {
                        d->amove_alt[k]  = 0, d->amove_seen[k] = 0;
                        d->amove_ended  |= 1ULL << k;
                        d->amove_run[k]  = awc;
                    }
                d->amove_to[ni] = 0;
                d->amove_from[si] = 0;
                d->amove_seen[ni] = 0;
                if (si < PTV_AAC_LBL)
                    d->tko_ok[si] = 0;                 /* T-608: the bound PID's own labels from here */
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] input '%s': audio pid 0x%x flows again — the take-over of pid 0x%x "
                       "ends\n", d->url, d->ifmt->streams[si]->id, d->ifmt->streams[ni]->id);
            } else {
                int tg = (d->amove_to[si] ? d->amove_to[si] : d->amove_alt[si]) - 1;
                if (tg >= 0 && !reopen_consumed(d, tg))
                    amove_drop(d, tg);
                if (d->amove_alt[si] && !amove_fits(d->ifmt->streams[si], d->ifmt->streams[tg]))
                    d->amove_alt[si] = 0, d->amove_seen[si] = 0;     /* another sound on that PID now */
                if (d->amove_alt[si]) {            /* T-691: one that fed the track before arrives anew: back at once; an ad clip's,
                                                    * and any other: only once the one that feeds it has stopped */
                    int oi = d->amove_alt[si] - 1, cur = d->amove_from[oi] - 1;
                    if ((away >= 1000000 && !(d->amove_clip >> si & 1)) || awc - d->amove_last[cur] >= 2000000) {
                        d->amove_to[cur]  = 0;
                        d->amove_alt[cur] = oi + 1;
                        d->amove_alt[si]  = 0;
                        d->amove_to[si]   = oi + 1;
                        d->amove_from[oi] = si + 1;
                        av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] input '%s': audio pid 0x%x flows again — the take-over of pid 0x%x "
                               "ends\n", d->url, d->ifmt->streams[si]->id, d->ifmt->streams[cur]->id);
                    }
                }
                if (d->amove_to[si] && amove_codec(d, si))
                    pkt->stream_index = d->amove_to[si] - 1;
            }
        }
        if (pkt->stream_index >= d->nb_streams_open) {
            const AVStream *ls = d->ifmt->streams[pkt->stream_index];
            int adopt = 0, pi;
            /* 2.2 (spec §8.2 / D37): a declared SCTE-35 PID still waiting for its source adopts the first SCTE-35 stream
             * that appears (the spare per-stream slots past the open count hold its state). Was: ignored for the run —
             * every cue lost until a restart (measured: the PID 20 s late, 0 cues on the output) */
            if (pkt->stream_index < d->nb_streams_cap && want_adopt(d, pkt->stream_index))
                adopt = 1;
            if (!adopt && pkt->stream_index < d->nb_streams_cap && ls->codecpar->codec_id == AV_CODEC_ID_SCTE_35)
                for (pi = 0; pi < d->n_pass; pi++)
                    if (d->pass[pi].declared && d->pass[pi].in_index < 0 && d->pass[pi].is_scte && !d->pass[pi].want_type) {
                        pass_lock_take(d);
                        d->pass[pi].in_index = pkt->stream_index;
                        d->pass[pi].in_tb    = ls->time_base;
                        pass_lock_give(d);
                        adopt = 1;
                        av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d SCTE-35 appeared on pid 0x%x — carried on the declared "
                               "output PID\n", d->rsync_slot > 0 ? d->rsync_slot : 0, ls->id);
                        break;
                    }
            /* 2.0.2 T-387: the source moved its video to a new PID (PMT update; cor-3 2026-10-08 Curiosity Now: the
             * audio flowed on, the slot's picture stayed dead until a restart 200 s later; a single input waited out
             * 2 x -lost_after, then re-probed). A late-born VIDEO stream that delivers 1 s of packets while the bound
             * video is silent >= 2 s = the move. 2.2: taken over in-process (its slot past the open count; a decoder for
             * it ahead of its next packet; the picture resumes at its next keyframe) — no reopen, so nothing already
             * played is read again and the cushion is not primed again (the reopen's rough resume: audio overlap trimmed,
             * the picture ~2 s ahead of the sound). No spare slot left: the reopen, as before */
            if (!adopt && video_take_over(d, pkt->stream_index))
                adopt = 1;
            /* 2.3 T-543: a declared track still waiting for its language adopts the first audio stream that appears in it
             * (a PMT update, a new PID): followed from here on, on the program clock, its decoder opened ahead of its
             * next packet — the same track and output PID, no restart */
            if (!adopt && (decl_adopt(d, pkt->stream_index) ||
                           standby_adopt(d, pkt->stream_index, (pkt->flags & AV_PKT_FLAG_CORRUPT) && g_discardcorrupt)))
                adopt = 1;
            /* 2.2.1 T-484: the source renumbered its audio (renumber_return: 0x101 -> 0x201 with the video's move; the
             * video was taken over above, the sound stayed dark for good — "audio track 0 silent for 10 s"). A late-born
             * AUDIO stream that delivers for 1 s while a bound audio stream of the same codec is silent >= 2 s (the same
             * language preferred) = the move: its packets go on as the bound stream's — same track, decoder, timeline and
             * output PID; a label difference is an ordinary timeline event. Like a hardware decoder following the PMT */
            /* 2.3 T-543 (review): not on a declared channel — its tracks follow their LANGUAGE (an orphaned track's language
             * on a new PID is adopted, an und stream fills), never a PID routed under another stream's identity */
            if (!adopt && d->reopen && ls->codecpar->codec_type == AVMEDIA_TYPE_AUDIO &&
                pkt->stream_index < PTV_AMOVE_MAX && !decl_any(d))
                audio_move_check(d, pkt->stream_index, ls);
            if (adopt)                               /* the stream is followed from here on, like one present at the open */
                open_grow(d, pkt->stream_index);
        }
        if (pkt->stream_index >= d->nb_streams_open) {
            if (pkt->stream_index < 64)
                d->late_wc[pkt->stream_index] = av_gettime_relative();   /* 2.3 T-543: decl_watch's evidence */
            if (pkt->stream_index > d->late_stream_max && !decl_waits(d, pkt->stream_index)) {
                const AVStream *ls = d->ifmt->streams[pkt->stream_index];
                d->late_stream_max = pkt->stream_index;
                /* 2.2: a SCTE-35 the output has no PID for (the source started without one) — its cues are lost until a
                 * restart. Named on its own line so the fleet sweep can count how often this really happens before
                 * anything more is built for it (-map 0:d:scte35 / SV_SCTE35=declared declares the PID at the start) */
                if (ls->codecpar->codec_id == AV_CODEC_ID_SCTE_35)
                    av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d SCTE-35 appeared on pid 0x%x after the start — NOT on the "
                           "output (no SCTE-35 at the start; SV_SCTE35=declared carries it), cues lost until a restart\n",
                           d->rsync_slot > 0 ? d->rsync_slot : 0, ls->id);
                else
                av_log(NULL, AV_LOG_WARNING,
                       "[PTV-DEMUX] input '%s': stream #%d (pid 0x%x, %s) appeared after open "
                       "(%d at open) — ignored\n", d->url, pkt->stream_index, ls->id,
                       av_get_media_type_string(ls->codecpar->codec_type) ?
                       av_get_media_type_string(ls->codecpar->codec_type) : "unknown",
                       d->nb_streams_open);
            }
            av_packet_unref(pkt);
            continue;
        }
        /* T-506: a sound born later than one adopted before it, or one the open count holds, still waited for by its track */
        if (pkt->stream_index != d->vstream)
            standby_adopt(d, pkt->stream_index, (pkt->flags & AV_PKT_FLAG_CORRUPT) && g_discardcorrupt);
        /* 2.3 T-620 (Fable M1): an audio a reopen found new inside the kept range is still a T-484 take-over candidate */
        if (pkt->stream_index < 64 && ((d->reopen_new | d->grow_new) >> pkt->stream_index & 1) && d->reopen && !decl_any(d) &&
            !d->amove_to[pkt->stream_index] && !reopen_consumed(d, pkt->stream_index))   /* re-check H1: not bound */
            audio_move_check(d, pkt->stream_index, d->ifmt->streams[pkt->stream_index]);
        /* 2.3 T-543: an audio stream inside the open count that feeds no track (born late but behind a higher index adopted
         * first, or present from the open) — still adoptable while a declared track waits for its language */
        if (d->decl_pending && d->ifmt->streams[pkt->stream_index]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
            int k;
            for (k = 0; k < d->n_audio && d->astream[k] != pkt->stream_index; k++) ;
            if (k == d->n_audio)
                decl_adopt(d, pkt->stream_index);
        }
        /* 2.2.3 T-533: the video moving back to a stream followed before (the SSAI break ends on the PIDs it left) */
        if (pkt->stream_index != d->vstream && d->vstream >= 0 &&
            d->ifmt->streams[pkt->stream_index]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO)
            video_take_over(d, pkt->stream_index);
        {
            int64_t pnow = av_gettime_relative();
            int looked = 0;
            if (pkt->stream_index == d->vstream) {
                /* 2.2 T-428 (spec §6): a PMT update changed the video codec on the same PID (lavf rewrites the stream's
                 * codec in place): the decoder is swapped before this packet, the picture resumes at the new codec's next
                 * keyframe (repeated until then). Was: the old decoder fed the new codec — frozen for as long as it lasted */
                enum AVCodecID vc = d->ifmt->streams[d->vstream]->codecpar->codec_id;
                if (!d->vcodec)
                    d->vcodec = vc;
                else if (vc != d->vcodec && vc != AV_CODEC_ID_NONE) {
                    enum AVCodecID was = d->vcodec;
                    if (video_bind_send(d, d->ifmt, d->vstream) >= 0)
                        av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d video codec %s → %s on pid 0x%x — decoder swapped, the "
                               "picture resumes at the next keyframe\n", d->rsync_slot > 0 ? d->rsync_slot : 0,
                               avcodec_get_name(was), avcodec_get_name(vc), d->ifmt->streams[d->vstream]->id);
                    else
                        d->vcodec = vc;                  /* the swap failed: do not retry on every packet */
                }
                if (pnow - d->v_last_wc > 1000000)
                    d->v_flow_wc = pnow;             /* T-003: silence counts only while the video flows */
                d->v_last_wc = pnow;                 /* 2.0.2 T-387 */
            } else {
                int j;   /* 2.2 T-428: the same for a transcoded audio track's stream (mp2 -> aac on one PID: was silent) */
                for (j = 0; j < d->n_audio && j < PTV_MAX_AUDIO; j++) {
                    enum AVCodecID ac;
                    if (d->astream[j] != pkt->stream_index)
                        continue;
                    ac = d->ifmt->streams[pkt->stream_index]->codecpar->codec_id;
                    if (!d->acodec[j])
                        d->acodec[j] = ac;
                    else if (ac != d->acodec[j] && ac != AV_CODEC_ID_NONE) {
                        enum AVCodecID was = d->acodec[j];
                        if (audio_bind_send(d, d->ifmt, j, pkt->stream_index) >= 0)
                            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in%d audio track %d: codec %s → %s on pid 0x%x — decoder "
                                   "swapped, the track continues from it\n", d->rsync_slot > 0 ? d->rsync_slot : 0, j,
                                   avcodec_get_name(was), avcodec_get_name(ac), d->ifmt->streams[pkt->stream_index]->id);
                        else
                            d->acodec[j] = ac;           /* the swap failed: do not retry on every packet */
                    }
                }
            }
            if (pnow - d->src_chk_wc >= 1000000 || pmt_moved(d))   /* T-003: any stream — a PMT update can move the video
                                                                  * itself; 2.2 T-427: a new PMT at once (a re-bind) */
                ptv_src_check(d, pnow), looked = 1;
            if (looked)                              /* T-554: what this source carries, remembered for a start without it */
                ptv_layout_look(FFMAX(d->rsync_slot, 0), d->ifmt, d->vstream, d->v_last_wc, pnow);
        }
        /* 2.0.0-pre17 T-348 (see aac_next): a frame without its own PES label (pos < 0: lavf split it out of the
         * PES and interpolated its label) gets the previous label + the previous frame's ADTS duration */
        if (pkt->stream_index < PTV_AAC_LBL && pkt->size >= 7 &&
            d->ifmt->streams[pkt->stream_index]->codecpar->codec_id == AV_CODEC_ID_AAC &&
            pkt->data[0] == 0xFF && (pkt->data[1] & 0xF6) == 0xF0) {
            static const int adts_rate[16] = { 96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050,
                                               16000, 12000, 11025, 8000, 7350 };
            const AVStream *ast = d->ifmt->streams[pkt->stream_index];
            int si = pkt->stream_index, rate = adts_rate[(pkt->data[2] >> 2) & 0xF], hdr = rate;
            if (d->tko_phys[si] != phys) {
                /* 2.3 T-608: another physical stream (a take-over starts or ends): its header rate is learned afresh
                 * (the old PID's stable rate re-timed the new PID's first PES) and no label chain crosses */
                if (phys != si)
                    av_log(NULL, AV_LOG_INFO, "[PTV-DEMUX] input '%s': stream #%d now from pid 0x%x (never probed) — "
                           "labels of its frames inside a PES derived from their ADTS headers\n", d->url, si,
                           d->ifmt->streams[phys]->id);
                d->tko_phys[si]        = phys;
                d->tko_ok[si]          = 0;
                d->aac_rate_cand[si]   = d->aac_rate_n[si] = d->aac_rate_stable[si] = 0;
                d->aac_ok[si]          = 0;
            }
            /* only a STABLE header rate (3 frames in a row) counts, and only while it differs from the rate lavf times
             * the frames with: one damaged header (bit flips, loss) must never re-time a PES — it did (+405 ms for
             * good after sync_bitflip_100, -555 ms after loss_100: a forward re-time padded, the next PES label then
             * read as a backward relabel and was erased). An unswitched stream is left exactly as lavf labels it. */
            if (phys != si && (pkt->flags & AV_PKT_FLAG_CORRUPT))
                ;                                  /* 2.3 T-608: a corrupt taken-over frame's header teaches no rate */
            else if (rate == d->aac_rate_cand[si]) {
                if (d->aac_rate_n[si] < 3 && ++d->aac_rate_n[si] == 3)
                    d->aac_rate_stable[si] = rate;
            } else {
                d->aac_rate_cand[si] = rate;
                d->aac_rate_n[si]    = 1;
            }
            rate = d->aac_rate_stable[si];
            if (phys != si) {
                /* 2.3 T-608 (see tko_next): a taken-over PID's frame without a label gets the previous label + the
                 * frame's duration, 1024 / the ADTS rate (the core rate for HE-AAC): the stable header rate (T-348, 3 in a
                 * row: one damaged header does not re-time a PES); before there is one, its own header's only when the
                 * header before it said the same (else no chain: the frames stay unlabelled, as before). A corrupt
                 * packet or another physical stream ends the chain; at most 64 in a row (longer than any PES). A label
                 * derived here is this chain's alone: T-348 below leaves it be */
                int     fr = rate > 0 ? rate : d->aac_rate_n[si] >= 2 && hdr == d->aac_rate_cand[si] ? hdr : 0;
                int64_t fd = fr > 0 ? av_rescale_q(1024, (AVRational){ 1, fr }, ast->time_base) : 0;
                int     lab;
                if ((pkt->flags & AV_PKT_FLAG_CORRUPT) || fd <= 0)
                    d->tko_ok[si] = 0;
                if (pkt->pts == AV_NOPTS_VALUE && pkt->dts == AV_NOPTS_VALUE && d->tko_ok[si] && d->tko_n[si] < 64) {
                    pkt->pts = pkt->dts = d->tko_next[si];
                    d->tko_n[si]++;
                    d->tko_fill++;
                    d->tko_syn    = 1;
                    d->tko_syn_si = si;
                }
                lab = pkt->pts != AV_NOPTS_VALUE || pkt->dts != AV_NOPTS_VALUE;
                if (lab && !d->tko_syn)
                    d->tko_n[si] = 0;
                if (lab && !(pkt->flags & AV_PKT_FLAG_CORRUPT) && fd > 0) {
                    d->tko_next[si] = (pkt->pts != AV_NOPTS_VALUE ? pkt->pts : pkt->dts) + fd;
                    d->tko_ok[si]   = 1;
                    if (pkt->duration <= 0)
                        pkt->duration = fd;
                } else
                    d->tko_ok[si] = 0;
            }
            if (rate > 0 && ast->codecpar->sample_rate > 0 &&     /* lavf: frame_size / sample_rate (2048 for HE-AAC) */
                av_rescale_q(ast->codecpar->frame_size > 0 ? ast->codecpar->frame_size : 1024,
                             (AVRational){ 1, ast->codecpar->sample_rate }, ast->time_base) !=
                av_rescale_q(1024, (AVRational){ 1, rate }, ast->time_base)) {
                int64_t dur = av_rescale_q(1024, (AVRational){ 1, rate }, ast->time_base);
                if (!d->tko_syn && pkt->pos < 0 && d->aac_ok[si] && pkt->pts != AV_NOPTS_VALUE && pkt->pts != d->aac_next[si] &&
                    !(pkt->flags & AV_PKT_FLAG_CORRUPT)) {
                    if (rate != d->aac_rate[si]) {
                        d->aac_rate[si] = rate;
                        av_log(NULL, AV_LOG_WARNING, "[PTV-DEMUX] input '%s': stream #%d (pid 0x%x) AAC now %d Hz "
                               "(lavf times its frames at %d Hz) — labels inside a PES re-derived from the ADTS "
                               "header\n", d->url, si, ast->id, rate, ast->codecpar->sample_rate);
                    }
                    pkt->pts = pkt->dts = d->aac_next[si];
                    d->aac_fixed++;
                }
                if (pkt->pts != AV_NOPTS_VALUE) {
                    d->aac_next[si] = pkt->pts + dur;
                    d->aac_ok[si]   = 1;
                    pkt->duration   = dur;
                }
            } else
                d->aac_ok[si] = 0;                 /* lavf's timing is right: nothing to chain */
        } else if (pkt->stream_index < PTV_AAC_LBL) {
            d->tko_ok[pkt->stream_index] = 0;      /* 2.3 T-608: no ADTS frame: no label chain across it, and on a */
            if (phys != pkt->stream_index)         /* taken-over PID the next ADTS frame starts afresh (rate, take-over */
                d->tko_phys[pkt->stream_index] = -1;   /* line); a bound stream keeps its rate (Fable review of pre8) */
        }
        if (g_diag) {
            int64_t now = av_gettime_relative();
            if (now - diag_last >= 1000000) {
                /* Layer-A probe: the APPLIED A/V wrap_off differential (audio − video), rescaled to ms.
                 * For A/V sync the CHANGE in this across a splice must be ~0 (both rebased equally). A
                 * persistent jump that accumulates over splices is the per-stream-rebase divergence we're
                 * chasing; a value that returns to baseline after a straddle is only a transient. */
                int64_t avoff_ms = 0;
                if (first_bound_audio(d) >= 0 && d->vstream >= 0) {
                    int va = d->vstream, aa = first_bound_audio(d);
                    avoff_ms = av_rescale_q(d->wrap_off[aa], d->ifmt->streams[aa]->time_base, (AVRational){1,1000})
                             - av_rescale_q(d->wrap_off[va], d->ifmt->streams[va]->time_base, (AVRational){1,1000});
                }
                av_log(NULL, AV_LOG_INFO, "[PTV-DIAG] demux vpkt=%"PRId64" vdrop=%"PRId64" vcorrupt=%"PRId64
                       " apkt=%"PRId64" adrop=%"PRId64" ppkt=%"PRId64" pdrop=%"PRId64" avoff=%"PRId64"ms\n",
                       d->vpkt, d->vdrop, d->vcorrupt, d->apkt, d->adrop, d->ppkt, d->pdrop, avoff_ms);
                diag_last = now;
            }
        }
        AVPacket *out = av_packet_alloc();
        if (!out) { av_packet_unref(pkt); break; }
        av_packet_move_ref(out, pkt);
        /* [PTV-CHAIN] RAW source-content tap — BEFORE demux_unwrap, so rawA-V reflects the
         * source's native A/V relationship. Compared against the post-unwrap srcA-V below, this
         * separates source-inherent A/V drift (rawA-V grows) from demux_unwrap per-stream rebase
         * divergence (rawA-V flat, srcA-V grows = unwrap_inj) — the number that decides §5.A vs §5.B. */
        if (out->pts != AV_NOPTS_VALUE) {
            if (out->stream_index == d->vstream)
                atomic_store_explicit(&g_ch_vsrc_raw, av_rescale_q(out->pts, d->ifmt->streams[d->vstream]->time_base, AV_TIME_BASE_Q), memory_order_relaxed);
            else if (d->n_audio > 0 && out->stream_index == d->astream[0])
                atomic_store_explicit(&g_ch_asrc_raw, av_rescale_q(out->pts, d->ifmt->streams[out->stream_index]->time_base, AV_TIME_BASE_Q), memory_order_relaxed);
        }
        /* 1.0.1-pre17 fix round (R3b, THE Fashion load-bearing fix): discard corrupt-flagged
         * packets BEFORE demux_unwrap and the LAYERA machinery. The corrupt check used to
         * live only in demux_dispatch — DOWNSTREAM of LAYERA — so a corrupt packet's garbage
         * dts fed jump DETECTION, false BASE recording, sib_jump stamps, last_dts continuity
         * refs and the wrap state before being thrown away. Fashion live (2026-07-18
         * 20:05:45.733): a corrupt audio packet with a wrapped dts (7869470123 ≈ 87438s →
         * post-unwrap −8005.7s = EXACTLY the video's post-jump domain) classified NEW against
         * the video's fresh bases, recorded FALSE audio bases + transitioned the stream, and
         * the 72ms-later "shared" flush rebased the UN-crossed audio +11594s — every
         * downstream disaster (one-sided cycle B, permanent avoff +11594s, the −73Mppm
         * pursuit) descends from that one poisoned classification. Bookkeeping must never
         * learn from a packet the pipeline is about to discard. The demux_dispatch check
         * stays as the belt for re-injected/other paths. */
        /* 2.0.0 T-320: a video packet whose PTS lies more than PTV_DISC_THRESHOLD_US from its own DTS carries a corrupt
         * PTS (one bit error in a PES header — no CRC). Measured on the 29.97 bitflip_100 timing media: PTS 82.826 s with
         * DTS 36.190 s (lavf interpolated the DTS across the damage, the header gave only the bad PTS); LAYERA watches DTS
         * and saw nothing, the decoder stamped the frame 46.6 s ahead and the master followed it — a 46.5 s output PTS
         * hole, and subtitles / SCTE-35 lost behind it for 30 s at 25 and 59.94 fps. Real reordering is a few frames.
         * The frame is kept; its PTS is dropped and the decoder falls back to the (continuous) DTS. */
        if (out->stream_index == d->vstream && out->pts != AV_NOPTS_VALUE && out->dts != AV_NOPTS_VALUE) {
            const AVStream *vst2 = d->ifmt->streams[out->stream_index];
            int64_t pd = out->pts - out->dts;
            if (vst2->pts_wrap_bits > 0 && vst2->pts_wrap_bits < 63) {      /* nearest 33-bit wrap */
                int64_t m = 1LL << vst2->pts_wrap_bits;
                pd &= m - 1;
                if (pd >= m >> 1) pd -= m;
            }
            if (llabs(av_rescale_q(pd, vst2->time_base, AV_TIME_BASE_Q)) > PTV_DISC_THRESHOLD_US) {
                if (!d->pts_outlier_n++ || !(d->pts_outlier_n % 100))
                    av_log(NULL, AV_LOG_WARNING, "[PTV-LAYERA] video PTS %+.3f s away from its DTS — a corrupt label, "
                           "PTS dropped, the frame keeps its DTS (%"PRId64" so far)\n",
                           av_rescale_q(pd, vst2->time_base, AV_TIME_BASE_Q) / 1e6, d->pts_outlier_n);
                out->pts = AV_NOPTS_VALUE;
            }
        }
        if (out->stream_index == d->vstream)
            ptv_cc_salvage(d, out);         /* 2.1 T-326: a corrupt picture's captions go on without it */
        if ((out->flags & AV_PKT_FLAG_CORRUPT) && g_discardcorrupt) {
            ret = demux_dispatch(d, out);   /* dispatch = the existing counted discard path */
            if (ret < 0) break;
            continue;
        }
        /* 2.0.0-pre3 (T-056 §3/§5.4), at READ time — before demux_unwrap (which already self-rebases
         * per-stream discontinuities) and before the LAYERA buffer (which can hold packets while input
         * flows): (1) stamp video arrival for the STALLED test; (2) classify the rejoin at the first video
         * packet after a hold on the RAW 33-bit DTS: A = content advance, W = wall gap. BURST = contiguous
         * content (delivery paused); LIVE LOSS = the source kept running (A ~ W); NEW DOMAIN = anything
         * else (restart, PTS reset). OBSERVE-ONLY: logged, nothing acts on it yet (pre4). */
        if (g_src_watch && out->stream_index == d->vstream) {
            int64_t now = av_gettime_relative();
            int64_t raw = out->dts != AV_NOPTS_VALUE ? out->dts : out->pts;
            atomic_store_explicit(&g_src_vread_wc, now, memory_order_relaxed);
            if (raw != AV_NOPTS_VALUE) {
                const AVStream *vst = d->ifmt->streams[d->vstream];
                /* lavf completes a video PES only when the NEXT one starts (unbounded PES length), so the
                 * first video packet out after a gap is the pre-gap TAIL frame (contiguous content, by
                 * construction). The first genuinely post-gap frame is the SECOND packet: classify on it,
                 * against the last packet before the gap (A), with the wall gap of the first (W). */
                /* 2.0.0-pre8.5: a classification in progress finishes even if the hold ended between its two
                 * packets (copied AC-3 + mid-GOP cut: the state flipped back to LIVE after the tail, the class was
                 * never set, the audio waiting for it ran into its 4 s cap and video waited at the gate: 1.9 s dark) */
                if ((atomic_load_explicit(&g_src_state, memory_order_relaxed) && !ptv_standby()) || d->src_pend) {
                    /* 2.2.2 T-502: a class belongs to ONE hold — the classifier is armed again when the next hold
                     * begins (g_src_hold_start, as the audio's rejoin buffer is: T-489), not only by a video packet read
                     * while LIVE. A return that ends as its hold ends (back for 1 s: the last picture is read as the
                     * master shows the first) left no such packet: the second hold's return was never classified, the
                     * audio waited for the class with its real frames buffered and the fill stopped — the 4 s cap
                     * released them (blip1000/sync_blip_20: 189 frames held 4.1 s, the audio PID dark 4.1 s) */
                    int64_t hid = atomic_load_explicit(&g_src_hold_start, memory_order_relaxed);
                    if (hid && hid != d->src_cls_hold) {
                        d->src_cls_hold   = hid;
                        d->src_classified = 0;
                        d->src_pend       = 0;
                    }
                    if (!d->src_classified && d->src_last_vwall) {
                        if (!d->src_pend) {                 /* first packet after the gap: the held tail */
                            d->src_pend     = 1;
                            d->src_pend_w   = now - d->src_last_vwall;
                            d->src_pend_raw = d->src_last_vdts_raw;   /* last packet BEFORE the gap */
                        } else if (d->src_pend < 3 && src_tail_more(vst, raw, d->src_pend_raw)) {
                            /* 2.0.0 T-345: a cut can leave TWO pre-gap tail frames (T-089): the second was classified,
                             * A = +0.04 s → BURST after a 20 s video-only outage (rich50b sync_vnull_20; the jump to the
                             * live content came one packet later). BURST counted the gap toward AUTO-BANK, the armed
                             * bank disabled the wall evidence and the real 20 s hole was erased as a splice: 18 s of
                             * silence, A/V +20 s. Up to two more packets still on the old timeline are tail too; a real
                             * burst stays contiguous and is classified BURST on the next one */
                            d->src_pend++;
                        } else {                            /* second: the first post-gap content */
                            int64_t delta = raw - d->src_pend_raw, A, W = d->src_pend_w;
                            if (vst->pts_wrap_bits > 0 && vst->pts_wrap_bits < 63) {   /* nearest 33-bit wrap */
                                int64_t m = 1LL << vst->pts_wrap_bits;
                                delta &= m - 1;
                                if (delta >= m >> 1) delta -= m;
                            }
                            A = av_rescale_q(delta, vst->time_base, AV_TIME_BASE_Q);
                            int burst = A >= 0 && A < 500000;
                            /* 2.0.0 T-103: the delay this pause would keep (house_skew has grown through the hold) */
                            int64_t kept = (d->house_skew ? *d->house_skew : 0) - d->rj_hs_base;
                            int64_t maxd = g_max_delay_us >= 0 ? g_max_delay_us : g_cushion_max_ms * 1000;
                            /* 2.0.0 T-316 (bursts longer than the ceiling): the delay this return would carry is at least
                             * W — the hold came after the queues ran dry, so the first returning content is W behind the
                             * source. house_skew's growth alone missed the bank the output had played out before the hold
                             * (sync_bursty_20: kept 5.7 s, W 19.9 s): no skip, the burst overflowed the queues and video and
                             * audio each shed different content (59.94: video GOPs, audio +1…+2.4 s late; 25 fps: audio
                             * oldest-first, −6…−9.7 s). A channel with the bank armed keeps the bank's worth of the burst
                             * (the next pause needs it): the cut leaves bank (≤ max delay) of delay, the same content on
                             * every stream; otherwise the skip goes to the live content, as before. */
                            int64_t bank = atomic_load_explicit(&g_bank_us, memory_order_relaxed);
                            int64_t keep = bank > 0 ? FFMIN(bank, maxd) : 0;
                            int skip = burst && d->single && maxd > 0 && FFMAX(kept, W) > maxd;
                            if (skip) {
                                d->rj_skip        = 1;
                                d->rj_skip_target = d->src_pend_raw + av_rescale_q(W - keep, AV_TIME_BASE_Q, vst->time_base);
                                d->rj_skip_wc     = now;
                                d->rj_skip_n      = 0;
                                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 rejoin: keeping this pause would hold %.1f s of "
                                       "delay (max %.0f s) — skipping the catch-up to %s (PTV_MAX_DELAY_MS=0 keeps it)\n",
                                       FFMAX(kept, W) / 1e6, maxd / 1e6, keep > 0 ? "the bank's depth" : "the live content");
                            }
                            av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 rejoin class %s (A=%+.2f s, W=%.2f s)%s\n",
                                   burst ? "BURST" :
                                   llabs(A - W) <= FFMAX(1000000, W / 10) ? "LIVE LOSS" : "NEW DOMAIN",
                                   A / 1e6, W / 1e6, g_src_hold_act ? "" : " (observe-only)");
                            if (g_src_hold_act) {           /* 2.0.0-pre4: settle the hold's arrival gap */
                                if (d->src_gap_pending) {
                                    if (burst)
                                        by_count_gap(d, d->src_gap_pending, now);
                                    d->src_gap_pending = 0;
                                } else
                                    d->src_gap_class = burst ? 1 : 2;   /* the gap packet is still to be dispatched */
                            }
                            d->src_classified = 1;
                            if (!skip) {                    /* a skip publishes its class at the cut */
                                atomic_store_explicit(&g_rj_cls, burst ? 1 :                       /* 2.0.0-pre8.1 */
                                                      llabs(A - W) <= FFMAX(1000000, W / 10) ? 2 : 3, memory_order_relaxed);
                                atomic_fetch_add_explicit(&g_rj_cls_seq, 1, memory_order_release);
                            }
                            d->src_pend       = 0;
                        }
                    }
                } else {
                    d->src_classified = 0;
                    d->src_pend       = 0;
                }
                d->src_last_vdts_raw = raw;
                d->src_last_vwall    = now;   /* timestamped packets only: a broken PES without PTS (corrupt
                                               * resume) must not reset the gap the next packet measures */
            }
        }
        /* 2.0.0 T-103: skipping a pause's catch-up (decided at the rejoin class above). Every stream drops until a video
         * keyframe at the live point (the content the source would be at had it not paused); then the other streams drop
         * what lies before that keyframe, so picture and sound resume at the same content. A source that does not catch
         * up within 2 s (content arriving in real time) resumes where it is: its pause stays as delay, skipping more
         * would only starve the output. The class goes out at the cut, as BURST: the returning content settles when the
         * hold ends. */
        if (d->rj_skip) {
            const AVStream *vst = d->ifmt->streams[d->vstream], *st = d->ifmt->streams[out->stream_index];
            int64_t raw = out->dts != AV_NOPTS_VALUE ? out->dts : out->pts, nw = av_gettime_relative();
            int isv = out->stream_index == d->vstream;
            if (d->rj_skip == 1) {
                int at_live = 0;
                if (isv && raw != AV_NOPTS_VALUE) {
                    int64_t dl = raw - d->rj_skip_target;
                    if (vst->pts_wrap_bits > 0 && vst->pts_wrap_bits < 63) {
                        int64_t m = 1LL << vst->pts_wrap_bits;
                        dl &= m - 1;
                        if (dl >= m >> 1) dl -= m;
                    }
                    at_live = dl >= 0;
                }
                if (isv && raw != AV_NOPTS_VALUE && (out->flags & AV_PKT_FLAG_KEY) && (at_live || nw - d->rj_skip_wc > 2000000)) {
                    d->rj_skip     = 2;
                    d->rj_skip_cut = raw;
                    d->rj_skip_wc  = nw;
                    d->door_v0      = 0;          /* T-316: the held output resumes here — the door measures from it */
                    d->door_v0_arm  = 1;
                    d->door_vs_hold = atomic_load_explicit(&g_ch_vsrc, memory_order_relaxed);
                    if (at_live && d->house_skew)
                        d->rj_hs_base = *d->house_skew;   /* the hold's repeats are not delay any more */
                    /* settle when the hold ends (BURST's rule): the content lands on the house position — nothing for
                     * the rejoin map to move, no jump for LIVE LOSS's settle to wait for (t103a: audio held 4.1 s, dark) */
                    atomic_store_explicit(&g_rj_cls, 1, memory_order_relaxed);
                    atomic_fetch_add_explicit(&g_rj_cls_seq, 1, memory_order_release);
                    av_log(NULL, AV_LOG_WARNING, at_live ?
                           "[PTV-SRC] in0 rejoin: skipped the catch-up (%"PRId64" packets) — resuming at the live content, "
                           "picture and sound together\n" :
                           "[PTV-SRC] in0 rejoin: the source did not catch up within 2 s (%"PRId64" packets skipped) — resuming "
                           "where it is; its pause stays as delay\n", d->rj_skip_n);
                } else {
                    d->rj_skip_n++;
                    av_packet_free(&out);
                    continue;
                }
            } else if (!isv && raw != AV_NOPTS_VALUE) {
                int64_t dl = raw - av_rescale_q(d->rj_skip_cut, vst->time_base, st->time_base);
                if (st->pts_wrap_bits > 0 && st->pts_wrap_bits < 63) {
                    int64_t m = 1LL << st->pts_wrap_bits;
                    dl &= m - 1;
                    if (dl >= m >> 1) dl -= m;
                }
                if (dl < 0) {
                    av_packet_free(&out);
                    continue;
                }
            }
            if (d->rj_skip == 2 && nw - d->rj_skip_wc > 3000000)
                d->rj_skip = 0;
        }
        /* 2.0.0 T-316: the depth door. A burst longer than the max delay arriving while LIVE overflowed the queues, and each
         * queue shed on its own: video whole GOPs at its head and tail, audio its oldest frames — different content per
         * stream, so the output lost lip sync by seconds (sync_bursty_20: 25 fps audio −2.5…−6.5 s, 59.94 video +2.9…+6.4 s).
         * Content already past the queues cannot be taken back consistently (audio runs seconds ahead of video into the
         * delivery gate), so the cut is made here, at arrival: once the content held between this door and the output
         * (the newest video read minus the video on air) passes the max delay, every stream drops what arrives; video
         * resumes at a keyframe once the depth is back 1 s under it, the other streams at that keyframe's content (what
         * arrives late for content before the door closed still passes: a subtitle trails its picture in the mux). The door
         * stands aside only while a rejoin skip (T-103 above) drops to its cut; after the cut it holds the returning burst to
         * the same max (sync_bursty_20 59.94: 16 s came in behind a skip while the hold ended, and the queues shed on their
         * own again). It keeps dropping while the rejoin classifies, so no stray packets carry a second content step. */
        if (d->single && g_src_watch && g_src_hold_act) {
            const AVStream *vst = d->ifmt->streams[d->vstream], *st = d->ifmt->streams[out->stream_index];
            int64_t raw = out->dts != AV_NOPTS_VALUE ? out->dts : out->pts, nw = av_gettime_relative();
            int64_t maxd = g_max_delay_us >= 0 ? g_max_delay_us : g_cushion_max_ms * 1000;
            int isv = out->stream_index == d->vstream;
            int active = d->rj_skip != 1;
            int64_t vs = atomic_load_explicit(&g_ch_vsrc, memory_order_relaxed);
            int64_t vo = atomic_load_explicit(&g_ch_vout_src, memory_order_relaxed), ref;
            int64_t tick = atomic_load_explicit(&g_house_tick_us, memory_order_relaxed);
            int fresh;
            if (tick <= 0 && vst->avg_frame_rate.num > 0)   /* before the first output tick (a start-up burst) */
                tick = av_rescale(1000000, vst->avg_frame_rate.den, vst->avg_frame_rate.num);
            if (vo != d->door_vo) {
                d->door_vo    = vo;
                d->door_vo_wc = nw;
            }
            /* the output's content: what is on air while it plays new content; while it is held (nothing new on air for
             * 0.5 s, or nothing yet at the start), the content it resumes at — the first video let in after a cut made
             * during the hold (a rejoin skip's or this door's), or at the start. A hold without a cut (a real loss: the
             * first packet back is the pre-gap PES tail, then content far ahead) gives no reading: the door stays open,
             * and one already closed reopens at the next keyframe. */
            fresh = vo && nw - d->door_vo_wc < 500000;
            if (fresh)
                d->door_hold = 0;
            else if (!d->door_hold) {
                d->door_hold    = 1;
                d->door_vs_hold = vs;
                d->door_v0      = 0;
                d->door_v0_arm  = !vo;
            }
            if (d->door_v0_arm && vs != d->door_vs_hold) {
                d->door_v0     = vs;
                d->door_v0_arm = 0;
            }
            ref = fresh ? vo : d->door_v0;
            /* T-364: a cut is erased only while the source stays LIVE: a source pause inside it is repeated through,
             * and its wall evidence must stand (sync_bursty_20: the first burst's cut lasted into the silence) */
            if (d->door_startup && (atomic_load_explicit(&g_src_state, memory_order_relaxed) || d->src_pend || d->rj_skip))
                d->door_startup = 0;
            /* T-316 diag. 2.0.0: event-driven — on a state change, and 1/s only while the door is closed or the depth is
             * within 2 s of the max (it was 1/s always: 3 500 lines/h for a door idle 99.9 % of the time) */
            if (g_diag && isv && ((d->door * 8 + active * 4 + d->door_hold * 2 + fresh) != d->dbg_door_st ||
                                  ((d->door || (ref && vs - ref > maxd - 2000000)) && nw - d->dbg_door_wc >= 1000000))) {
                d->dbg_door_wc = nw;
                d->dbg_door_st = d->door * 8 + active * 4 + d->door_hold * 2 + fresh;
                av_log(NULL, AV_LOG_INFO, "[PTV-DOORDBG] door=%d active=%d fresh=%d hold=%d vs=%.3f vo=%.3f v0=%.3f ref=%.3f "
                       "depth=%.3f st=%d rj=%d pend=%d vq=%d\n", d->door, active, fresh, d->door_hold, vs / 1e6, vo / 1e6,
                       d->door_v0 / 1e6, ref / 1e6, ref ? (vs - ref) / 1e6 : -1.0,
                       atomic_load_explicit(&g_src_state, memory_order_relaxed), d->rj_skip, d->src_pend,
                       av_thread_message_queue_nb_elems(d->video_q));
            }
            if (!active || maxd <= 0) {
                d->door = 0;
            } else if (d->door != 1 && isv && raw != AV_NOPTS_VALUE && vs && ref && vs - ref > maxd &&
                       (int64_t)(av_thread_message_queue_nb_elems(d->video_q) +
                                 atomic_load_explicit(&g_frameq_depth, memory_order_relaxed)) * tick >= maxd - 2000000) {
                /* also right after a resume: a whole burst can arrive while the other streams finish that cut
                 * (59.94: it did, and the video queue shed on its own again). The labels alone are not enough: the
                 * frames actually buffered must hold most of the max delay too — a label jump with nothing queued is
                 * not a burst (pre19 gate: a LIVE LOSS rejoin's lone pre-gap tail on air read 20.1 s, a bit-flipped
                 * PTS 93.9 s; the door cut live content: a 0.8 s video PTS hole, lip sync −3.4 s) */
                d->door     = 1;
                d->door_startup = 1;                /* T-364: the source is LIVE — cleared if it pauses in the cut */
                d->door_raw0 = out->pts != AV_NOPTS_VALUE ? out->pts : raw;   /* PTS: the clock vs and the copies use */
                d->door_us0  = vs;
                d->door_wc   = nw;
                d->door_n    = 0;
                av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 burst: %.1f s of content held (max %.0f s) — dropping the "
                       "arriving content on every stream until it is back under\n", (vs - ref) / 1e6, maxd / 1e6);
            } else if (d->door == 1) {
                int resume = 0;
                if (isv && raw != AV_NOPTS_VALUE && (out->flags & AV_PKT_FLAG_KEY)) {
                    int64_t dl = (out->pts != AV_NOPTS_VALUE ? out->pts : raw) - d->door_raw0;
                    if (vst->pts_wrap_bits > 0 && vst->pts_wrap_bits < 63) {
                        int64_t m = 1LL << vst->pts_wrap_bits;
                        dl &= m - 1;
                        if (dl >= m >> 1) dl -= m;
                    }
                    /* a held output that has played out everything let in resumes at this keyframe */
                    resume = !ref || d->door_us0 + av_rescale_q(dl, vst->time_base, AV_TIME_BASE_Q) - ref <= maxd - 1000000;
                }
                if (resume) {
                    d->door     = 2;
                    d->door_cut = raw;
                    d->door_wc  = nw;
                    d->door_v0      = 0;
                    d->door_v0_arm  = 1;
                    d->door_vs_hold = vs;
                    d->door_erased  = 0;
                    if (d->door_startup && d->door_vhi_ok && out->pts != AV_NOPTS_VALUE &&
                        vst->avg_frame_rate.num > 0 && vst->avg_frame_rate.den > 0)
                        door_erase(d, vst, out->pts);
                    /* 2.0.0: say which way the cut goes (T-364/T-368) — only the kept case used to show (WALLEV) */
                    av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 burst: back under the max delay — resuming at a keyframe, "
                           "picture and sound together (%"PRId64" packets dropped; %s)\n", d->door_n, d->door_startup ?
                           "the source stayed live: the cut is erased, no timestamp jump" :
                           "the source paused in the cut: it stays as a hole the output repeats through");
                } else {
                    int early = 0;
                    if (!isv && raw != AV_NOPTS_VALUE) {
                        int64_t dl = raw - av_rescale_q(d->door_raw0, vst->time_base, st->time_base);
                        if (st->pts_wrap_bits > 0 && st->pts_wrap_bits < 63) {
                            int64_t m = 1LL << st->pts_wrap_bits;
                            dl &= m - 1;
                            if (dl >= m >> 1) dl -= m;
                        }
                        early = dl <= 0;      /* content up to the picture that closed the door is on air */
                        if (d->door_vhi_ok && vst->avg_frame_rate.num > 0) {
                            /* T-398: ... up to the end of the newest picture let through, where the erase joins */
                            int64_t va = d->door_vhi + av_rescale_q(1, av_inv_q(vst->avg_frame_rate), vst->time_base);
                            dl = raw - av_rescale_q(va, vst->time_base, st->time_base);
                            if (st->pts_wrap_bits > 0 && st->pts_wrap_bits < 63) {
                                int64_t m = 1LL << st->pts_wrap_bits;
                                dl &= m - 1;
                                if (dl >= m >> 1) dl -= m;
                            }
                            early = dl < 0;
                        }
                    }
                    if (!early) {
                        /* a dropped picture still arrived (as the DUKF / corrupt drops): without the stamp the door's
                         * own drop span read as one stall and escalated the bank to 12 s for hours (cor-3 restart
                         * 2026-10-13: a 13.8 s "stall" that was this door, then BURSTY churn on clean sources) */
                        if (isv)
                            d->by_last_v_wall = nw;
                        if (d->door_startup)
                            door_arrived(d, out->stream_index, nw);
                        d->door_n++;
                        av_packet_free(&out);
                        continue;
                    }
                }
            } else if (d->door == 2 && d->door_erased && raw != AV_NOPTS_VALUE &&
                       (isv || st->codecpar->codec_type == AVMEDIA_TYPE_AUDIO)) {
                /* T-398: an erased cut joins at the keyframe's PTS — what lies before it (the keyframe's leading pictures,
                 * the sound before its picture) belongs to the erased span */
                int64_t t  = out->pts != AV_NOPTS_VALUE ? out->pts : raw;
                int64_t dl = t - av_rescale_q(d->door_vb, vst->time_base, st->time_base);
                if (st->pts_wrap_bits > 0 && st->pts_wrap_bits < 63) {
                    int64_t m = 1LL << st->pts_wrap_bits;
                    dl &= m - 1;
                    if (dl >= m >> 1) dl -= m;
                }
                if (dl < 0) {
                    door_arrived(d, out->stream_index, nw);
                    av_packet_free(&out);
                    continue;
                }
            } else if (d->door == 2 && !isv && raw != AV_NOPTS_VALUE) {
                int64_t dl = raw - av_rescale_q(d->door_cut, vst->time_base, st->time_base);
                if (st->pts_wrap_bits > 0 && st->pts_wrap_bits < 63) {
                    int64_t m = 1LL << st->pts_wrap_bits;
                    dl &= m - 1;
                    if (dl >= m >> 1) dl -= m;
                }
                if (dl < 0) {
                    if (d->door_startup)
                        door_arrived(d, out->stream_index, nw);
                    av_packet_free(&out);
                    continue;
                }
            }
            if (d->door == 2 && nw - d->door_wc > 3000000)
                d->door = 0;
            if (isv && out->pts != AV_NOPTS_VALUE) {   /* T-398: the newest picture let through (wrap-aware) */
                int64_t dl = out->pts - d->door_vhi;
                if (vst->pts_wrap_bits > 0 && vst->pts_wrap_bits < 63) {
                    int64_t m = 1LL << vst->pts_wrap_bits;
                    dl &= m - 1;
                    if (dl >= m >> 1) dl -= m;
                }
                if (!d->door_vhi_ok || dl > 0 || dl < -(int64_t)av_rescale_q(10 * AV_TIME_BASE, AV_TIME_BASE_Q, vst->time_base)) {
                    d->door_vhi    = out->pts;
                    d->door_vhi_ok = 1;
                }
            }
        }
        demux_unwrap(d, out);               /* 33-bit source wrap -> monotonic extended ts (ONCE) */
        /* 2.1 T-409: one classifier, one remedy for every stream of the input (ptv_tl_ingest dispatches) */
        if (!d->tl && !(d->tl = ptv_tl_alloc(d->nb_streams_open, d->nb_streams_cap))) {
            av_packet_free(&out);
            ret = AVERROR(ENOMEM);
            break;
        }
        ret = ptv_tl_ingest(d, out);
        if (ret < 0)
            break;
    }
end:
    ptv_tl_free(&d->tl);                     /* 2.1 T-409: held packets of an open window are dropped at the end */
    /* producer done → signal CONSUMERS to drain then get EOF. recv() returns
     * err_recv (set_err_send is invisible to receivers), so this MUST be
     * set_err_recv or decode/audio block forever (the offline-EOF deadlock). */
    av_thread_message_queue_set_err_recv(d->video_q, AVERROR_EOF);
    { int k; for (k = 0; k < d->n_audio; k++)
        av_thread_message_queue_set_err_recv(d->audio_q[k], AVERROR_EOF); }
    if (d->n_pass > 0) {                     /* copy-passthrough producer EOF, per muxer */
        int i;
        for (i = 0; i < d->n_out; i++) {
            AVPacket *eof = NULL;
            av_thread_message_queue_send(d->mux_q[i], &eof, 0);
        }
    }
    if (icb_da == d)
        icb_da = NULL;
    av_packet_free(&pkt);
    return NULL;
}

/* Route one post-unwrap input packet to its queue: corrupt-discard, then video
 * (DUKF + genlock + CHAIN tap + video_q) or audio (fan to audio_q[] + copy via
 * demux_pass). Extracted verbatim from demux_thread so the disc-buffer flush can
 * re-inject kept NEW packets through the identical path. Takes ownership of out
 * (frees it). Returns 0, or <0 on a queue-closed error. */
/* v0.9.14 AUTO-BANK escalation: raise the runtime bank target to 1.5x the worst observed stall,
 * capped at PTV_CUSHION_MAX_MS. Arming flips the master rung to blocking pushes (deep-prime
 * semantics), so each subsequent stall's own latency is RETAINED as a compressed-packet bank in
 * video_q instead of draining — the channel self-heals within a stall cycle or two. Idempotent:
 * the target only ever rises (decay handles the way down); every qualifying stall refreshes the
 * decay reference. Runs in the demux thread; readers are the decode pushes (g_bank_pkts) and the
 * gate drains (cap_us) — all relaxed atomics, no ordering needed (advisory values).
 * 0.9.18 M3: the write body (target computation + ceiling advisory + stores + gate rewrite +
 * log) moved verbatim to cushion_escalate(BANK_ESCALATE); the demux-side decay bookkeeping
 * stays here. */
/* 2.3.0-pre6 T-589: the auto-bank is opt-in; where it would have armed, the input is still classified bursty for as long as
 * the bank would have lived (a lone stall 10 min, a pattern the bank decay) — the clock estimator's v0.9.15.3 guard
 * (clump windows are not a clock measurement) keys on that, not on a bank (Codex review 2026-12-13) */
static void ptv_bursty_mark(int64_t now, int64_t life_us)
{
    int64_t until = now + life_us;
    if (until > atomic_load_explicit(&g_bursty_until, memory_order_relaxed))
        atomic_store_explicit(&g_bursty_until, until, memory_order_relaxed);
}

static void ptv_autobank_escalate(DemuxArgs *d, int64_t worst_us, int64_t now)
{
    d->by_bank_last_q = now;
    cushion_escalate(BANK_ESCALATE, worst_us, now);
}

/* 2.0.2 T-398: the depth door erases its own cut. Left to the paths downstream, a cut was erased by whichever one its
 * label step reached — LAYERA with the audio's offset (whole AAC frames: the pictures moved off the house grid), or
 * AGLUE padding the audio by its own label step while the house took whole ticks back (ATRIM) — each leaving a sub-frame
 * remainder as a permanent content A/V step: GYF's production replay walked −4 → +39 ms in an hour of 12 s burst cuts
 * (one step at every cut, 20 ms the largest). The door knows the cut: from the end of the newest picture let through to
 * the keyframe it resumes at, whole pictures. 2.1 T-409 (the timeline): the cut is erased from the program offset (the
 * timeline moves every stream alike); the audio is let through on the same boundaries, its sub-frame rest is the
 * audio's own continuity (padded / trimmed by its labels). */
static void door_erase(DemuxArgs *d, const AVStream *vst, int64_t vb)
{
    int64_t fd = av_rescale_q(1, av_inv_q(vst->avg_frame_rate), vst->time_base);
    int64_t cut = vb - (d->door_vhi + fd), cut_us;
    if (vst->pts_wrap_bits > 0 && vst->pts_wrap_bits < 63) {
        int64_t m = 1LL << vst->pts_wrap_bits;
        cut &= m - 1;
        if (cut >= m >> 1) cut -= m;
    }
    cut_us = av_rescale_q(cut, vst->time_base, AV_TIME_BASE_Q);
    if (cut <= 0 || cut_us > 60 * (int64_t)AV_TIME_BASE || !d->tl)
        return;
    ptv_tl_cut(d, cut_us);                   /* 2.1 T-409: the program offset, every stream alike */
    d->door_erased = 1;
    d->door_vb     = vb;
    av_log(NULL, AV_LOG_WARNING, "[PTV-SRC] in0 burst: the cut is erased at the door — %.3f s (%"PRId64" pictures) on every "
           "stream, joined on the pictures' boundaries\n", cut_us / 1e6, cut / fd);
}

/* 2.0.0-pre20 T-364: a packet the depth door drops while the source is LIVE still ARRIVED. The wall-evidence split reads
 * a content jump with no arrivals behind it as a real hole the house repeats through; while the source flows the output
 * plays its queue and repeats nothing, so the cut must read as flowing (erased) — kept, a mass restart's start-up backlog
 * cut left a 13.3 s video PTS hole (audio padded instead) and the ffmpeg HLS segmenter logged ~34 000 timestamp
 * discontinuities. Once the source pauses inside the cut, its wall evidence stands: a burst source's silence is repeated
 * through (stamping there erased 8 s of a sync_bursty_20 return on video only — audio whole-step under the armed bank:
 * lip sync +8 s). pre21: pre20 required the cut to begin before the first picture; cor-3's pre20 restart had Azorse_TV
 * start with 11.6 s queued, cadence holds took it over 12 s once on air → the same 12.9 s hole */
static void door_arrived(DemuxArgs *d, int si, int64_t nw)
{
    if (d->wrap_wall_last && si >= 0 && (unsigned)si < d->nb_streams_open)
        d->wrap_wall_last[si] = nw;
    if (si >= 0 && si < 64)
        d->a_seeded &= ~(1ULL << si);              /* 2.3 T-543 (merged review L1): a real arrival */
}

/* count one completed >=1.5 s video arrival stall toward [PTV-BURSTY] / AUTO-BANK */
static void by_count_gap(DemuxArgs *d, int64_t gap, int64_t now)
{
    d->by_gap_cnt++;
    if (gap > d->by_max_gap) d->by_max_gap = gap;
    if (d->autobank && gap >= 3000000) {    /* BIG stalls (sparse-glitch class) */
        /* 2.0.0-pre20 (owner 2026-10-14): one stall is an incident, a second within 30 min a pattern. A lone stall used
         * to arm the bank for 6 h and fill it: the channel then held 9-12 s of latency (fixture: one 6 s pause, 1.3 ->
         * 9.6 s), or under real delivery jitter churned repeats (cor-3 restart 2026-10-13: 25-490 repeated frames an
         * hour on six clean sources, 0 on cor-1). The bank still arms for the stall itself — it is what keeps picture
         * and sound together while the catch-up burst is absorbed (not arming shed 24 video frames from the full frame
         * queue: sound +801 ms for 5 s) — but a LONE stall's bank does not top up and retires after 10 min of quiet */
        int recent = d->by_big_wc && now - d->by_big_wc <= 1800000000LL;
        int armed  = atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0;
        if (recent || (armed && !atomic_load_explicit(&g_bank_lone, memory_order_relaxed))) {
            if (atomic_exchange_explicit(&g_bank_lone, 0, memory_order_relaxed))
                av_log(NULL, AV_LOG_INFO, "[PTV-BURSTY] a second %.1f s stall within 30 min — a pattern: the bank stays "
                       "and fills, retires after %llds of quiet\n", gap / 1e6, (long long)(g_cp.bank_decay_us / 1000000));
            ptv_autobank_escalate(d, recent ? FFMAX(gap, d->by_big_gap) : gap, now);
        } else {
            atomic_store_explicit(&g_bank_lone, 1, memory_order_relaxed);
            ptv_autobank_escalate(d, gap, now);
            av_log(NULL, AV_LOG_INFO, "[PTV-BURSTY] one %.1f s stall — banked for this one only: no top-up, retires after "
                   "10 min of quiet unless another comes within 30 min\n", gap / 1e6);
        }
        d->by_big_wc  = now;
        d->by_big_gap = gap;
    } else if (!d->autobank && d->single && gap >= 3000000) {   /* 2.3.0-pre6 T-589: no bank, still bursty */
        /* 2.3.0-pre7 T-598: a stall while a pattern's classification still lives refreshes it, as the armed pattern bank
         * escalates on any stall (not only one within 30 min): a lone 3 s stall 40 min after a cadence got 10 min, the
         * coarse estimator re-acquired 40 min before the bank would have retired (Codex review of pre6). Unregulated
         * inputs only: a regulated one follows its regulator's PCR fit, which the classification would bar 60 min more
         * (Codex review of the fix). The bank retired at a 60 s window close, the classification at its exact time: a
         * stall in between is a pattern with the bank, lone here (accepted, LOW) */
        int recent = (d->by_big_wc && now - d->by_big_wc <= 1800000000LL) ||
                     (now < d->by_pat_until && !ptv_regulate_on(d->est ? d->est->reg_k : -1));
        ptv_bursty_mark(now, recent ? g_cp.bank_decay_us : 600000000LL);
        if (recent)
            d->by_pat_until = now + g_cp.bank_decay_us;
        if (g_diag)
            av_log(NULL, AV_LOG_INFO, "[PTV-BURSTY] no bank: a %.1f s stall (%s) — classified bursty %.0f s more\n",
                   gap / 1e6, recent ? "pattern" : "lone",
                   (atomic_load_explicit(&g_bursty_until, memory_order_relaxed) - now) / 1e6);
        d->by_big_wc  = now;
        d->by_big_gap = gap;
    }
}

/* v0.9.0 genlock estimator: recover the source frame rate as a SLIDING-window FLL. Each ~4s
 * sub-window contributes an UNBIASED rate (Σdc/Σdw over the window — averages out the bursty
 * per-packet delivery jitter that a per-packet Δc/Δw cannot: UDP delivers video in clumps).
 * Each sub-rate folds into an EMA (τ≈64 chunks×4s≈4-5min) that TRACKS slow drift (NOT a
 * latch-forever cumulative mean — crystal drift over a day must be followed), with a per-chunk
 * slew clamp (bounds d(rate)/dt, PCR-friendly) and a wild-chunk reject (±1%, so a glitched
 * window can't bias the rate). Single-input live only; published to ALL rungs via
 * e->src_rate_q20; locks after ~8 chunks (~24s). A disturbance epoch bump (splice/wrap/gap)
 * re-anchors the CURRENT sub-window (discards the partial, can't skew Σdc) but KEEPS the learned
 * rate+lock (the source's physical clock is continuous across a content splice). */
/* 0.9.18 R2 (map §2.4): extracted verbatim from demux_dispatch. Feeds BOTH sensors —
 * the tight FLL (genlock) and the coarse clock-follow estimator — one video packet's
 * (content c_now, wall w_now, disturbance-epoch ep) sample at a time. Publishes via the
 * e->src_rate/cf atomics exactly as before (R3 folded them into the struct). Demux
 * thread only — non-reentrant. */
static void rate_estimator_feed(RateEstimator *e, int64_t c_now, int64_t w_now,
                                int_least64_t ep)
{
    if (e->c0 == AV_NOPTS_VALUE || ep != e->ep_prev) {   /* (re)anchor the current sub-window; keep ema+lock */
        e->ep_prev = ep; e->c0 = c_now; e->w0 = w_now;
    } else {
        int64_t win_w = w_now - e->w0, win_c = c_now - e->c0;
        if (win_w >= g_gl_window_us) {                          /* close a sub-window (default 3s; longer = less aliased) */
            if (win_c > 0) {
                int64_t r  = av_rescale(win_c, 1 << 20, win_w); /* unbiased sub-window rate, Q20 */
                int64_t lo = (1 << 20) - ((1 << 20) / 100);     /* coarse sane gate (±1%) */
                int64_t hi = (1 << 20) + ((1 << 20) / 100);
                /* v0.9.15 CLOCK-FOLLOW coarse estimator: the same unbiased rate, WIDE
                 * envelope (±3%) with its own outlier reject (±3000ppm vs own EMA after
                 * lock) and a slower lock (20 clean chunks ≈ 60s). Sensor-only for the
                 * WUCR follow; the tight FLL below keeps its crystal-scale guards. */
                {
                    int64_t cf_env = ((int64_t)(1 << 20)) * 3 / 100;    /* ±3% */
                    /* v0.9.15.1: reject band 3000→8000ppm — at lock the EMA sits at only
                     * ~72% of a true offset (alpha 1/16 x 20 chunks), so a ±3000 band
                     * rejected every honest window of a clean +12000ppm source and the
                     * estimate deadlocked below truth (NewsNation first deploy). 8000
                     * still rejects burst-alias spikes; max honest gap at lock for the
                     * ±2% follow cap is ~5500. */
                    int64_t cf_rej = ((int64_t)(1 << 20)) * 8 / 1000;   /* ±8000ppm */
                    /* v0.9.15.3: FREEZE + RESET while the auto-bank is armed — clump
                     * delivery aliases the sub-window rates (DTS advances in bursts), and a
                     * burst-poisoned ema must not survive into follow (Unique TV latched
                     * +28450ppm). The BURSTY classifier is exactly the "windows are garbage
                     * here" signal. Re-acquires from scratch if the bank ever decays away. */
                    if (ptv_src_bursty()) {   /* 2.3.0-pre6 T-589: bank armed, or bursty with the bank off */
                        if (!e->cf_frozen) {
                            e->cf_frozen = 1;
                            av_log(NULL, AV_LOG_WARNING,
                                   "[PTV-CLOCK] estimator frozen+reset — BURSTY channel (%s), "
                                   "clump windows are not a clock measurement\n",
                                   atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0 ? "bank armed" : "stalls");
                        }
                        e->cf_ema_q20 = (1 << 20); e->cf_chunks = 0; e->cf_la_acc = e->cf_la_tot = 0;
                        atomic_store_explicit(&e->cf_rate_q20, (int64_t)(1 << 20), memory_order_relaxed);
                        atomic_store_explicit(&e->cf_locked, 0, memory_order_relaxed);
                    } else {
                    e->cf_frozen = 0;
                    e->cf_wins++;
                    if (r > (1 << 20) - cf_env && r < (1 << 20) + cf_env &&
                        (e->cf_chunks < 20 || (r - e->cf_ema_q20 < cf_rej && e->cf_ema_q20 - r < cf_rej))) {
                        e->cf_ema_q20 += (r - e->cf_ema_q20) >> 4;      /* alpha 1/16, tau ~50s */
                        if (e->cf_chunks < 100000) e->cf_chunks++;
                        atomic_store_explicit(&e->cf_rate_q20, e->cf_ema_q20, memory_order_relaxed);
                        if (e->cf_chunks >= 20)
                            atomic_store_explicit(&e->cf_locked, 1, memory_order_relaxed);
                        if (e->cf_chunks > 20) e->cf_la_acc++;
                    }
                    /* v0.9.15.3 stuck-latch unlock: post-lock, if the reject band throws away
                     * most windows for ~2min, the LOCKED estimate is what's wrong (an honest
                     * source accepts nearly every window post-0.9.15.1) — unlock and
                     * re-acquire instead of holding a value reality keeps contradicting. */
                    if (e->cf_chunks > 20 && ++e->cf_la_tot >= 40) {
                        if (e->cf_la_acc < 10) {
                            /* 2.0.0: DIAG — an internal re-acquire, every few minutes on a noisy (healthy) source clock */
                            av_log(NULL, g_diag ? AV_LOG_WARNING : AV_LOG_VERBOSE,
                                   "[PTV-CLOCK] estimator unlatched — locked ema %+lldppm rejected %d/%d "
                                   "recent windows; re-acquiring\n",
                                   (long long)(((e->cf_ema_q20 - (1 << 20)) * 1000000) >> 20),
                                   e->cf_la_tot - e->cf_la_acc, e->cf_la_tot);
                            e->cf_ema_q20 = (1 << 20); e->cf_chunks = 0;
                            atomic_store_explicit(&e->cf_rate_q20, (int64_t)(1 << 20), memory_order_relaxed);
                            atomic_store_explicit(&e->cf_locked, 0, memory_order_relaxed);
                        }
                        e->cf_la_acc = e->cf_la_tot = 0;
                    }
                    /* v0.9.15.1 breadcrumb: if the estimator can't lock, say why (once per
                     * ~3min of windows). v0.9.17: PTV_DIAG-gated — on chronically wandering
                     * sources (AWE-class) the estimator NEVER durably locks by design and
                     * this line becomes permanent chatter (~15-25/h, owner-flagged); the
                     * FOLLOW/release + unlatch events stay always-on and tell the real story. */
                    if (g_diag &&
                        !atomic_load_explicit(&e->cf_locked, memory_order_relaxed) &&
                        e->cf_wins % 60 == 0)
                        av_log(NULL, AV_LOG_INFO,
                               "[PTV-CLOCK] estimator: %d/%d windows accepted, ema %+lldppm (lock needs 20)\n",
                               e->cf_chunks, e->cf_wins,
                               (long long)(((e->cf_ema_q20 - (1 << 20)) * 1000000) >> 20));
                    }
                }
                /* GUARD-B: relative outlier reject — a burst-aliased window that jumps far from the
                 * running estimate is jitter, not a real rate change; skip it (slide the window
                 * anyway). Anchored by GUARD-A's bound so `ema` can't itself wander far. ONLY after
                 * lock (chunks>=8): pre-lock we must ACQUIRE freely, else a jittery source whose
                 * sub-window rates straddle the band would never accumulate the 8 chunks to lock
                 * (genlock would silently disable → revert to the old drift). The runaway is a
                 * post-lock phenomenon, so post-lock rejection is exactly what's needed. */
                int reject = g_genlock_guard && e->chunks >= 8 &&
                             (r - e->ema_q20 > g_gl_reject_q20 || e->ema_q20 - r > g_gl_reject_q20);
                if (r >= lo && r <= hi && !reject) {
                    int64_t step = (r - e->ema_q20) >> g_gl_ema_shift; /* EMA (default α≈1/64 → τ≈4-5min) */
                    int64_t dmax = av_rescale((1 << 20) / 100000, g_gl_window_us, 3000000); /* slew ≈10ppm per 3s-window, scaled with the window → constant ppm/s */
                    if (step > dmax) step = dmax;
                    else if (step < -dmax) step = -dmax;
                    e->ema_q20 += step;
                    /* GUARD-A: hard absolute bound — the applied house-clock rate can never exceed a
                     * physical envelope, so a fooled estimate cannot drive the house_skew runaway. */
                    if (g_genlock_guard) {
                        int64_t emin = (1 << 20) - g_gl_max_q20, emax = (1 << 20) + g_gl_max_q20;
                        if (e->ema_q20 > emax) e->ema_q20 = emax;
                        else if (e->ema_q20 < emin) e->ema_q20 = emin;
                    }
                    atomic_store_explicit(&e->src_rate_q20, e->ema_q20, memory_order_relaxed);
                    if (e->chunks < 100000) e->chunks++;
                    if (e->chunks >= 8)                         /* ~24s+ of clean chunks → trust + apply */
                        atomic_store_explicit(&e->src_rate_locked, 1, memory_order_relaxed);
                }
            }
            e->c0 = c_now; e->w0 = w_now;                      /* slide to the next sub-window */
        }
    }
}

int ptv_demux_dispatch(DemuxArgs *d, AVPacket *pkt)   /* 2.1 T-409: the timeline releases through here */
{
    int q = ptv_tl_in_question(d, pkt->stream_index);
    if (q)
        pkt->flags |= PTV_PKT_FLAG_STEP | (q == 2 ? PTV_PKT_FLAG_OPEN : 0);    /* 2.4 T-656, T-686 */
    return demux_dispatch(d, pkt);
}

void ptv_rsync_post_edit(DemuxArgs *d, int s, int64_t delta_us)
{
    rsync_post_edit(d, s, delta_us);
}

static int demux_dispatch(DemuxArgs *d, AVPacket *out)
{
    int ret = 0;
    if ((out->flags & AV_PKT_FLAG_CORRUPT) && g_discardcorrupt) {
        if (d->ts_outl && out->stream_index < d->nb_streams_open)   /* 2.0.2 T-402: the stream's damage phase (demux_unwrap) */
            d->ts_outl[out->stream_index].dmg_wc = av_gettime_relative();
        /* = -fflags +discardcorrupt, ALL streams — but COUNTED (video) so frame loss shows in stats
         * (libavformat's own flag discards silently, hiding the count). Drop before decode: a corrupt
         * frame, like a dropped one, becomes a content gap the position-anchored composite leaps
         * across → desync. PTV_KEEP_CORRUPT=1 disables (lets the decoder try to use them). */
        if (out->stream_index == d->vstream) {
            d->vcorrupt++;
            atomic_store_explicit(&g_vdmg_wc, av_gettime_relative(), memory_order_relaxed);   /* pre9.4 */
            atomic_store_explicit(&g_vcorrupt_wc, av_gettime_relative(), memory_order_relaxed);   /* 2.0.0 T-324 */
            atomic_fetch_add_explicit(&g_vcorrupt_n, 1, memory_order_relaxed);
            /* pre24 #63: a corrupt-discarded video packet IS a delivery arrival — the
             * [PTV-BURSTY]/AUTO-BANK advisor measures DELIVERY stalls (HLS-burst clumping),
             * and leaving these unstamped made every TEI corrupt storm read as arrival
             * stalls: auto-bank escalated on a channel whose transport was flowing
             * perfectly, and the armed bank then disabled the wall-evidence split exactly
             * when it was needed (storm1 fixture, first battery). Content absence is the
             * wall-evidence machinery's business; the bank is for delivery. */
            d->by_last_v_wall = av_gettime_relative();
        } else {
            /* 1.0.1-pre15 #33 §3 (NBS manifestation (c)): audio was discarded here SILENTLY,
             * UNCOUNTED — the track's thread blocks on recv (no recovery logic can run), ADECWD
             * is structurally blind (wd_pkts never advances), the sensor label-walks and the
             * corrector refuses: restart-only. Part 1 (UNCONDITIONAL, even under
             * PTV_NO_GLUECLASS): count per track + rate-limited [PTV-ADISC] + acor= stats.
             * Part 2 (g_glueclass + OPT-IN PTV_NBS_FILL): while the track's packets keep
             * arriving-and-discarding but nothing has decoded for >2s and video is alive, send
             * one FILL sentinel per quantum — the audio thread synthesizes stamped silence at
             * the expected next graph-door pts, so labels stay dense, delivery stays alive and
             * the sensor keeps a valid ≈0 reading instead of a label-walk. */
            int k;
            for (k = 0; k < d->n_audio; k++) {
                int64_t nw;
                if (d->astream[k] != out->stream_index)
                    continue;
                nw = av_gettime_relative();
                d->acorrupt[k]++;
                atomic_fetch_add_explicit(&g_acorrupt, 1, memory_order_relaxed);
                if (d->aglobal[k] >= 0 && d->aglobal[k] < PTV_MAX_AUDIO)   /* 2.0.0-pre9.3 (T-080 A2) */
                    atomic_store_explicit(&g_adamage_wc[d->aglobal[k]], nw, memory_order_relaxed);
                if (nw - d->adisc_win_us[k] >= 10000000) {
                    if (d->adisc_win_n[k])
                        av_log(NULL, AV_LOG_WARNING,
                               "[PTV-ADISC] a%d corrupt-discard %"PRId64" pkts in last 10s — source "
                               "undecodable phase (total %"PRId64")\n",
                               d->aglobal[k], d->adisc_win_n[k], d->acorrupt[k]);
                    d->adisc_win_us[k] = nw;
                    d->adisc_win_n[k]  = 0;
                }
                d->adisc_win_n[k]++;
                if (g_glueclass && g_nbs_fill &&
                    nw - d->nbs_last_fill_us[k] >= g_nbs_quantum_us) {
                    int64_t fw = atomic_load_explicit(&g_adec_frame_wc[d->aglobal[k]],
                                                      memory_order_relaxed);
                    int64_t va = atomic_load_explicit(&g_v_arrive_wc, memory_order_relaxed);
                    if (fw && nw - fw > 2000000 && va && nw - va < 5000000) {
                        AVPacket *fs = av_packet_alloc();
                        if (fs) {
                            fs->stream_index = out->stream_index;
                            fs->flags |= PTV_PKT_FLAG_NBS_FILL;
                            if (av_thread_message_queue_send(d->audio_q[k], &fs,
                                                             AV_THREAD_MESSAGE_NONBLOCK) < 0)
                                av_packet_free(&fs);   /* queue full/closed — no fill needed/possible */
                        }
                        d->nbs_last_fill_us[k] = nw;
                    }
                }
            }
        }
        av_packet_free(&out);
        return 0;
    }
        if (out->stream_index == d->vstream) {
            if (d->drop_until_kf) {   /* P2 2b: post-splice → drop video until the next IDR (bounded by the escape) */
                if (out->flags & AV_PKT_FLAG_KEY) {
                    d->drop_until_kf = 0;                                  /* IDR → clean resume; send it */
                    /* 1.0.1-pre15 #33 (b4, owner call 2026-07-18): DUKF's post-splice content
                     * drop is ACCEPTED as a bounded (≤GOP) known cost, but it gets always-on
                     * one-line observability — it was g_diag-only, a candidate contributor to
                     * small flushless bakes that never showed in fleet logs. Rare by
                     * construction (arms only on ≥1s video jumps). */
                    av_log(NULL, AV_LOG_INFO,
                        "[PTV-DUKF] resume at keyframe — dropped %"PRId64" video frames over %"PRId64"ms; frame_q now %d (it drained while video was paused)\n",
                        d->vdrop - d->kf_arm_vdrop, (av_gettime_relative() - d->kf_arm_us)/1000,
                        atomic_load_explicit(&g_frameq_depth, memory_order_relaxed));
                } else if (av_gettime_relative() - d->kf_arm_us > g_dukf_escape_us) {
                    d->drop_until_kf = 0;                                  /* escape: no IDR in time → don't freeze */
                    av_log(NULL, AV_LOG_WARNING,   /* pre15: always-on (see the resume line above) */
                        "[PTV-DUKF] escape — no IDR within %"PRId64"ms; dropped %"PRId64" video frames; frame_q now %d\n",
                        g_dukf_escape_us/1000, d->vdrop - d->kf_arm_vdrop,
                        atomic_load_explicit(&g_frameq_depth, memory_order_relaxed));
                } else {
                    /* pre24 #63: a DUKF-dropped packet is also a delivery arrival (see the
                     * corrupt-branch note) — without the stamp, hole + DUKF span read as one
                     * ≥3s stall and single-stall auto-bank escalation could fire post-hole. */
                    d->by_last_v_wall = av_gettime_relative();
                    d->vdrop++; av_packet_free(&out); return 0;           /* drop the mid-GOP new-timeline burst */
                }
            }
            d->vpkt++;
            {   /* [PTV-BURSTY]/AUTO-BANK — burst detection drives the runtime cushion escalation
                 * (v0.9.14) on qualifying inputs, and remains a log-only advisor otherwise. */
                int64_t bw = av_gettime_relative();
                if (d->by_last_v_wall) {
                    int64_t gap = bw - d->by_last_v_wall;
                    if (gap >= 1500000) {                       /* a completed >=1.5s arrival stall */
                        /* 2.0.0-pre4 (T-056 §3): a gap that was a source HOLD counts toward AUTO-BANK
                         * only if its rejoin class is BURST (delivery paused, content kept); a LIVE
                         * LOSS / NEW DOMAIN is an outage, not burstiness, and must not bank 12 s of
                         * latency for hours. The class is decided on the 2nd post-gap packet, which
                         * may come after this one is dispatched: then the gap waits for it. */
                        if (g_src_hold_act && (atomic_load_explicit(&g_src_state, memory_order_relaxed) ||
                                               d->src_pend || d->src_gap_class)) {
                            if (d->src_gap_class == 1)
                                by_count_gap(d, gap, bw);
                            else if (!d->src_gap_class)
                                d->src_gap_pending = gap;
                            d->src_gap_class = 0;
                        } else
                            by_count_gap(d, gap, bw);
                    }
                }
                d->by_last_v_wall = bw;
                if (!d->by_win_start) d->by_win_start = bw;
                if (bw - d->by_win_start >= 60000000) {         /* 60s window closes */
                    /* per-minute burst visibility (owner-requested): any window with stalls logs
                     * count + worst gap + how the bank is handling it; quiet windows stay silent.
                     * (Current fill level is on the stats line as bank=actual/target.) */
                    if (d->autobank && d->by_gap_cnt > 0) {
                        int64_t bt = atomic_load_explicit(&g_bank_us, memory_order_relaxed);
                        if (bt > 0)
                            av_log(NULL, AV_LOG_INFO,
                                   "[PTV-BURSTY] %d stall%s >=1.5s in the last 60s (worst %.1fs) — auto-bank target %.1fs\n",
                                   d->by_gap_cnt, d->by_gap_cnt == 1 ? "" : "s", d->by_max_gap / 1e6, bt / 1e6);
                        else
                            av_log(NULL, AV_LOG_INFO,
                                   "[PTV-BURSTY] %d stall%s >=1.5s in the last 60s (worst %.1fs) — below auto-bank threshold\n",
                                   d->by_gap_cnt, d->by_gap_cnt == 1 ? "" : "s", d->by_max_gap / 1e6);
                    } else if (d->single && d->by_gap_cnt > 0 && !ptv_regulate_on(d->est ? d->est->reg_k : -1)) {
                        /* 2.3.0-pre6 T-589: the auto-bank is opt-in — the minute is still said (a regulated input says it
                         * at its regulator) */
                        av_log(NULL, AV_LOG_INFO,
                               "[PTV-BURSTY] %d stall%s >=1.5s in the last 60s (worst %.1fs) — no bank (the burst buffer is "
                               "opt-in: -regulate D)\n", d->by_gap_cnt, d->by_gap_cnt == 1 ? "" : "s", d->by_max_gap / 1e6);
                    } else if (!d->single && d->by_gap_cnt > 0)  /* 2.2 T-438: a mosaic slot measured but never said */
                        av_log(NULL, AV_LOG_INFO, "[PTV-BURSTY] in%d %d stall%s >=1.5s in the last 60s (worst %.1fs) — "
                               "mosaic slot\n", d->rsync_slot, d->by_gap_cnt, d->by_gap_cnt == 1 ? "" : "s",
                               d->by_max_gap / 1e6);
                    if (d->by_gap_cnt >= 3) {                   /* HLS-burst cadence */
                        if (d->autobank) {
                            if (atomic_exchange_explicit(&g_bank_lone, 0, memory_order_relaxed))   /* a cadence: a pattern */
                                av_log(NULL, AV_LOG_INFO, "[PTV-BURSTY] stalls in a cadence — a pattern: the bank stays and "
                                       "fills, retires after %llds of quiet\n", (long long)(g_cp.bank_decay_us / 1000000));
                            ptv_autobank_escalate(d, d->by_max_gap, bw);
                        } else if (d->single && (ptv_bursty_mark(bw, g_cp.bank_decay_us), d->by_pat_until = bw + g_cp.bank_decay_us, 1) &&
                                   !ptv_regulate_on(d->est ? d->est->reg_k : -1) &&
                                   (int64_t)g_preroll_ms < (d->by_max_gap * 12 / 10) / 1000) {
                            /* 2.3 T-552: the advice names the one opt-in, -regulate (was the v0.9 deep prime
                             * PTV_PREROLL_MS/PTV_VIDEOQ); a regulated input is advised by its regulator */
                            int64_t need_ms = (d->by_max_gap * 3 / 2) / 1000;   /* 1.5x worst gap */
                            need_ms = FFMIN(((need_ms + 999) / 1000) * 1000, 12000);
                            av_log(NULL, AV_LOG_WARNING,
                                   "[PTV-BURSTY] video arrives in bursts: %d stalls >=1.5s in the last 60s "
                                   "(worst %.1fs) and the input is not regulated — set -regulate %llds in the "
                                   "channel config (fixed delay %llds)\n",
                                   d->by_gap_cnt, d->by_max_gap / 1e6,
                                   (long long)(need_ms / 1000), (long long)(need_ms / 1000));
                        }
                    }
                    /* v0.9.14 decay: a long quiet spell retires the bank (latency then bleeds via
                     * the normal catch-up path once the master rung returns to drop-oldest). */
                    if (g_diag && atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0)
                        av_log(NULL, AV_LOG_INFO, "[PTV-BANK] window close: quiet=%.1fs decay_after=%llds gap_cnt=%d\n",
                               d->by_bank_last_q ? (bw - d->by_bank_last_q) / 1e6 : -1.0,
                               (long long)(g_bank_decay_us / 1000000), d->by_gap_cnt);
                    if (d->autobank && d->by_bank_last_q &&
                        atomic_load_explicit(&g_bank_us, memory_order_relaxed) > 0 &&
                        bw - d->by_bank_last_q > (atomic_load_explicit(&g_bank_lone, memory_order_relaxed) ?
                                                  600000000LL : g_cp.bank_decay_us))
                        cushion_escalate(BANK_RETIRE, atomic_load_explicit(&g_bank_lone, memory_order_relaxed) ?
                                         600000000LL : g_cp.bank_decay_us, 0);   /* 0.9.18 M3: write body moved */
                    d->by_win_start = bw; d->by_gap_cnt = 0; d->by_max_gap = 0;
                }
                atomic_store_explicit(&g_vq_elems, av_thread_message_queue_nb_elems(d->video_q), memory_order_relaxed);
            }
            if (out->pts != AV_NOPTS_VALUE)   /* [PTV-CHAIN] video source-content at demux (us) */
                atomic_store_explicit(&g_ch_vsrc, av_rescale_q(out->pts, d->ifmt->streams[d->vstream]->time_base, AV_TIME_BASE_Q), memory_order_relaxed);
            /* v0.9.0 genlock estimator + v0.9.15 coarse clock-follow — body moved verbatim
             * to rate_estimator_feed() above (0.9.18 R2). Single-input live only. */
            if (g_genlock && g_genlock_ok && out->dts != AV_NOPTS_VALUE)
                rate_estimator_feed(d->est,
                    av_rescale_q(out->dts, d->ifmt->streams[d->vstream]->time_base, AV_TIME_BASE_Q),
                    av_gettime_relative(),
                    d->disturb_epoch ? atomic_load_explicit(d->disturb_epoch, memory_order_relaxed) : 0);
            /* 1.0.1-pre8: input-flowing signal for the (b)/(c) starvation-contradiction detectors
             * — a video packet reached the demux dispatch just now (clean-wire evidence).
             * 1.0.1-pre17: ALSO stamped per input (Input.v_arrive_wc) — the corrector's §3
             * per-input liveness; the global stays as the any-input aggregate for the
             * single-input detectors above (identical there: one input). */
            atomic_store_explicit(&g_v_arrive_wc, av_gettime_relative(), memory_order_relaxed);
            if (d->v_arrive_wc)
                atomic_store_explicit(d->v_arrive_wc, av_gettime_relative(), memory_order_relaxed);
            /* 2.0.0-pre6 (T-056 §5.1, D24/D25): video flows but a transcoded track's packets stopped for
             * 2 s (measured: above the 1-2 s interleave blips, below the 3 s+ real holes) — the NBS
             * silence fill, default-on: its thread is blocked on an empty audio_q, so this (the live
             * demux thread) sends the sentinels; labels advance with wall time (house_skew is not
             * moving while video flows). PTV_NO_SRC_FILL=1 off. Only silence DURING a
             * gap-free video run counts: after an input gap the track's last packet is as old as the gap,
             * and filling there (pre-gap label continuation) stepped the door back by the gap at a rejoin.
             * 2.0.0 T-093: multiview slots too (each slot is its own input) — Grid_2x2 live 2026-10-09: a slot
             * source stopped its audio while its video flowed, the slot's audio PID went dead on the wire 4.5 min
             * and sync_check restarted the mosaic (DEAD_AUDIO_TRACK). The copied-track watch stays single input. */
            if (g_standby_start && d->single)    /* T-554: parked at the join, and nothing but video since */
                park_drain(d, 0);
            if (g_hold_fill && g_glueclass) {
                int64_t nw = av_gettime_relative();
                int k;
                if (!d->v_last_arr_us || nw - d->v_last_arr_us > 1000000)
                    d->v_flow_since_us = nw;
                d->v_last_arr_us = nw;
                for (k = 0; k < d->n_audio; k++) {
                    AVPacket *fs;
                    /* 2.0.0 (T-099 class): 1 s while the input is DAMAGED (corrupt video or a corrupt-discarded packet on
                     * this track within 5 s) — the 1-2 s interleave blips the 2 s threshold rides over are clean-source
                     * behaviour; under loss a missing audio stretch is lost audio, and waiting 2 s left the track's PID
                     * dark 1.8 s on the wire (AWE capture, 10 % loss: source audio absent 2.56 s while video flowed) */
                    int64_t dw = d->aglobal[k] >= 0 && d->aglobal[k] < PTV_MAX_AUDIO ?
                                 atomic_load_explicit(&g_adamage_wc[d->aglobal[k]], memory_order_relaxed) : 0;
                    if (d->single)
                        dw = FFMAX(dw, atomic_load_explicit(&g_vcorrupt_wc, memory_order_relaxed));
                    /* 2.2.1 T-470 (owner 2026-11-13: fill silence): a planned track that has NEVER decoded a frame while
                     * the video flowed g_born_silent_us (3 s) — the source sends no audio (glo-4 Black_Headline_News, for
                     * hours): the track is born silent on the house axis (the T-386 deferred-slot pump: encoder-only, no
                     * graph) so the output carries audio from the start; real audio joins on its content time. Keyed on
                     * "never decoded", not "no packets": a source whose audio arrives but never decodes is the same */
                    /* 2.3 T-543: a declared track with no source yet (a placeholder) — silence from the first picture,
                     * not after 3 s: its PID is declared, it must carry sound from the start */
                    if (d->single && d->aglobal[k] >= 0 && d->aglobal[k] < PTV_MAX_AUDIO &&
                        !atomic_load_explicit(&g_adec_frame_wc[d->aglobal[k]], memory_order_relaxed) &&
                        (d->astream[k] < 0 ||
                         (g_born_silent_us > 0 && nw - d->v_flow_since_us >= g_born_silent_us))) {
                        if (nw - d->nbs_last_fill_us[k] >= g_nbs_quantum_us) {
                            d->nbs_last_fill_us[k] = nw;
                            if ((fs = av_packet_alloc())) {
                                fs->stream_index = d->astream[k];
                                fs->flags |= PTV_PKT_FLAG_SLOT_FILL;
                                if (av_thread_message_queue_send(d->audio_q[k], &fs, AV_THREAD_MESSAGE_NONBLOCK) < 0)
                                    av_packet_free(&fs);
                            }
                        }
                        continue;
                    }
                    /* 2.3 T-543: a declared track whose language left the source at a reopen (no stream now, it played
                     * before): silence where the video is on air — the hold fill's stamping. The NBS fill below continues
                     * the track's pre-gap labels: stepped back by the hole, all of it dropped at the door (measured: the
                     * PID dark, the picture held up to 12 s for it) */
                    if (d->astream[k] < 0) {
                        if (nw - d->nbs_last_fill_us[k] >= 100000 && (fs = av_packet_alloc())) {
                            d->nbs_last_fill_us[k] = nw;
                            fs->stream_index = -1;
                            fs->flags |= PTV_PKT_FLAG_HOLD_FILL;
                            if (av_thread_message_queue_send(d->audio_q[k], &fs, AV_THREAD_MESSAGE_NONBLOCK) < 0)
                                av_packet_free(&fs);
                        }
                        continue;
                    }
                    /* 2.2.1 T-480: a track the timeline muted (its audio off the program clock) is silence from the
                     * first quantum — its packets arrive, they are not sent: no 1-2 s wait (the PID dark on the wire) */
                    /* 2.3 T-640: a track still filling the hold (g_ahold_on: nothing real since) keeps filling: the
                     * hold sentinel stops with the fresh picture, a 1-2 s wait here left the audio PID dark */
                    if (!d->a_arr_us[k] || (!ptv_tl_muted(d, d->astream[k]) &&
                                            !(d->aglobal[k] >= 0 && d->aglobal[k] < PTV_MAX_AUDIO &&
                                              atomic_load_explicit(&g_ahold_on[d->aglobal[k]], memory_order_relaxed)) &&
                                            nw - FFMAX(d->a_arr_us[k], d->v_flow_since_us) <
                                            (dw && nw - dw < 5000000 ? 1000000 : 2000000)) ||
                        nw - d->nbs_last_fill_us[k] < g_nbs_quantum_us)
                        continue;
                    d->nbs_last_fill_us[k] = nw;
                    if (!(fs = av_packet_alloc())) continue;
                    fs->stream_index = d->astream[k];
                    fs->flags |= PTV_PKT_FLAG_NBS_FILL;
                    if (av_thread_message_queue_send(d->audio_q[k], &fs, AV_THREAD_MESSAGE_NONBLOCK) < 0)
                        av_packet_free(&fs);
                }
                if (g_copy_gapfill && d->single && d->n_pass && !ptv_src_holding())   /* 2.0.0-pre9.4 (T-083) */
                    copy_gap_watch(d, nw);
            }
            /* 1.0.1-pre10 review fix (rr10 D1): measure THIS input's video arrival rate — the
             * catch-up governor's pacing currency (the master OUT tick was the wrong currency:
             * any input whose pps exceeds 1.25x out-fps was governed below its own arrival
             * rate and the governor manufactured a permanent shed cycle). 4s windows; a >1s
             * arrival gap restarts the window so an outage can never dilute the measured rate
             * (under-measuring is the dangerous direction — it would under-cap the drain). */
            {
                int64_t anw = av_gettime_relative();
                if (!d->vin_win_us || anw - d->vin_last_us > 1000000) {
                    d->vin_win_us = anw; d->vin_win_cnt = 0;   /* startup or a gap: fresh window */
                } else {
                    d->vin_win_cnt++;
                    if (anw - d->vin_win_us >= 4000000) {
                        atomic_store_explicit(&d->vin_pps,          /* round to nearest: a floor would
                                                                     * under-cap low-fps inputs */
                            (int)((d->vin_win_cnt * 1000000LL + (anw - d->vin_win_us) / 2) /
                                  (anw - d->vin_win_us)),
                            memory_order_relaxed);
                        atomic_store_explicit(&d->vin_pps_wall, anw, memory_order_relaxed);
                        /* pre13: publish age gates trust — a droughty dispatch pattern (>1s gaps
                         * more often than every 4s, e.g. a stalled/clumped source) stops publishes
                         * entirely, and the governor must not keep pacing on a frozen value. */
                        d->vin_win_us = anw; d->vin_win_cnt = 0;
                    }
                }
                d->vin_last_us = anw;
            }
            /* 1.0.1-pre10 (h) DEGRADED MODE (opt-in PTV_DEGRADED=1 — no-op otherwise): while a
             * sustained decode deficit keeps QSHED full-cycling (entry armed below at the
             * tail-arm site after a >=3min train), admission goes DEMAND-DRIVEN at the live
             * edge: an arriving GOP is admitted only when the queued backlog is nearly
             * consumed (video_q <= ~1s) — the queue depth IS the decode-throughput
             * measurement, no estimator needed, and retained latency self-scales with the
             * deficit (~2s of content / utilization) instead of accumulating. (The first
             * modulus-K cut kept vq at 8s of content = 60s of DECODE TIME at a 12% box —
             * hs grew +59s and audio, A/V-locked to that delay, overflowed at the demux door
             * at ~40/s; the defaults churn keeps hs bounded 8-14s by head-shedding old
             * content, which audio demonstrably rides.) All decisions happen at IDR
             * boundaries only (admission never flips mid-GOP — the queue stays GOP-coherent);
             * release = 60s of CONTINUOUS decode headroom (frame_q un-starved with vq
             * shallow); re-entry needs a fresh 3min full-cycle train (hysteresis). */
            if (g_degraded && d->drop && d->deg_active) {
                int64_t dnw = av_gettime_relative();
                if (out->flags & AV_PKT_FLAG_KEY) {
                    int vqe = av_thread_message_queue_nb_elems(d->video_q);
                    d->deg_admit = vqe <= g_cp.vid_pps;
                    if (vqe < g_cp.videoq_pkts / 4 &&
                        atomic_load_explicit(&g_frameq_depth, memory_order_relaxed) > 2) {
                        if (!d->deg_head_ok_us) d->deg_head_ok_us = dnw;
                        else if (dnw - d->deg_head_ok_us >= 60LL * 1000000) {
                            d->deg_active = 0; d->deg_train_us = 0; d->deg_admit = 1;
                            av_log(NULL, AV_LOG_WARNING,
                                   "[PTV-DEGRADED] released: 60s of decode headroom — full admission "
                                   "resumes at this IDR (%"PRId64" pkts dropped while degraded)\n",
                                   d->deg_dropped);
                        }
                    } else
                        d->deg_head_ok_us = 0;
                }
                if (d->deg_active && !d->deg_admit) {
                    d->deg_dropped++;
                    if (dnw - d->deg_log_us >= 30000000) {
                        d->deg_log_us = dnw;
                        av_log(NULL, AV_LOG_WARNING,
                               "[PTV-DEGRADED] demand admission at the live edge (vq %d/%d; "
                               "%"PRId64" pkts dropped total)\n",
                               av_thread_message_queue_nb_elems(d->video_q),
                               g_cp.videoq_pkts, d->deg_dropped);
                    }
                    av_packet_free(&out);
                    return 0;
                }
            }
            /* 2.0.0 T-378: the newest video content read (the copies' timeline) — a copy far past it is a corrupt timestamp */
            if (out->dts != AV_NOPTS_VALUE || out->pts != AV_NOPTS_VALUE) {
                d->vread_us  = av_rescale_q(out->dts != AV_NOPTS_VALUE ? out->dts : out->pts,
                                            d->ifmt->streams[d->vstream]->time_base, AV_TIME_BASE_Q);
                d->vread_set = 1;
            }
            /* 1.0.1-pre8 (a) GOP-COHERENT VIDEO OVERFLOW (the #32 wedge core fix). The old
             * policy tail-dropped the ARRIVING packet per-packet, MID-GOP, so under sustained
             * overflow ~70% of packets vanished at random and the decoder received GOP
             * fragments — it then ran at ~11% of realtime and the queue never drained: the
             * drop policy fragmented its own input forever on a clean wire (live-proven,
             * cor-3 2026-07-15). New policy, two coherent halves:
             *   HEAD: request the decoder to flush the queue head to the next keyframe
             *         boundary (whole oldest GOPs — only the consumer can pop the head);
             *   TAIL: while full, drop the arriving stream to the next IDR that fits, so the
             *         queue never holds a headless GOP.
             * Every enqueued GOP stays contiguous and decodable. PTV_NO_QSHED reverts. */
            if (g_qshed && d->drop) {
                int64_t nw = av_gettime_relative();
                if (d->vq_tail_drop) {
                    /* Session-109 time escape (rr8 review defect 1): an intra-refresh / no-IDR
                     * source (or GOP longer than the queue) never delivers the KEY this mode
                     * waits for — without a deadline the demux stops sending FOREVER: permanent
                     * freeze-frame with live audio. After g_dukf_escape_us without an IDR,
                     * resume sending non-IDR packets (the decoder re-syncs on what arrives —
                     * strictly better than freezing; identical to DUKF's escape semantics). */
                    int esc = (nw - d->qshed_tail_arm_us > g_dukf_escape_us);
                    int r3 = AVERROR(EAGAIN);   /* non-key: never attempt (stay GOP-coherent) */
                    if ((out->flags & AV_PKT_FLAG_KEY) || esc)
                        r3 = av_thread_message_queue_send(d->video_q, &out,
                                                          AV_THREAD_MESSAGE_NONBLOCK);
                    if (r3 < 0 && r3 != AVERROR(EAGAIN)) {   /* queue closed → terminate like demux_send */
                        av_packet_free(&out);
                        return r3;
                    }
                    if (r3 >= 0) {              /* IDR + space → clean GOP boundary re-entry */
                        if (esc && !(out->flags & AV_PKT_FLAG_KEY))
                            av_log(NULL, AV_LOG_WARNING,
                                   "[PTV-QSHED] tail escape after %"PRId64"s without IDR — resuming "
                                   "non-IDR (dropped %"PRId64" pkts this episode; total tail %"PRId64" pkts)\n",
                                   g_dukf_escape_us / 1000000, d->qshed_tail_n, d->qshed_tail_tot);
                        else if (nw - d->qshed_log_us >= 5000000) {
                            d->qshed_log_us = nw;
                            av_log(NULL, AV_LOG_WARNING,
                                   "[PTV-QSHED] video_q overflow: tail-dropped %"PRId64" pkts to the IDR "
                                   "boundary — enqueue resumed GOP-coherent (total tail %"PRId64" pkts)\n",
                                   d->qshed_tail_n, d->qshed_tail_tot);
                        }
                        d->vq_tail_drop = 0;
                        d->qshed_tail_n = 0;
                        ret = 0;
                    } else {
                        if (esc)                /* escaped but the queue is genuinely full again:
                                                 * re-arm the deadline so every freeze episode
                                                 * stays bounded by the escape, never a full GOP */
                            d->qshed_tail_arm_us = nw;
                        if (d->vq_shed_req)
                            atomic_store_explicit(d->vq_shed_req, 1, memory_order_relaxed);
                        d->vdrop++; d->qshed_tail_n++; d->qshed_tail_tot++;
                        atomic_store_explicit(&g_shed_wall, nw, memory_order_relaxed);
                        atomic_fetch_add_explicit(&g_shed_cnt, 1, memory_order_relaxed);
                        if (d->shed_wall) atomic_store_explicit(d->shed_wall, nw, memory_order_relaxed);
                        if (d->shed_cnt)  atomic_fetch_add_explicit(d->shed_cnt, 1, memory_order_relaxed);
                        av_packet_free(&out);
                        ret = 0;
                    }
                } else {
                    ret = av_thread_message_queue_send(d->video_q, &out, AV_THREAD_MESSAGE_NONBLOCK);
                    if (ret == AVERROR(EAGAIN)) {   /* full → GOP-coherent shed engages */
                        if (d->vq_shed_req)
                            atomic_store_explicit(d->vq_shed_req, 1, memory_order_relaxed);
                        d->vq_tail_drop = 1;
                        d->qshed_tail_arm_us = nw;   /* arm the Session-109 escape deadline */
                        d->qshed_tail_n = 1; d->qshed_tail_tot++;
                        d->vdrop++;
                        /* 1.0.1-pre10 (h): full-cycle train tracking for DEGRADED entry. Each
                         * tail-arm is one full-cycle; cycles <=30s apart (measured median 6.2s)
                         * form a train, and a >=3min train is a sustained capacity deficit the
                         * shed/refill cycle cannot exit — enter every-Kth-GOP admission. A
                         * full-cycle occurring WHILE degraded means K is still too generous. */
                        if (g_degraded) {
                            if (!d->deg_train_us || nw - d->deg_last_full_us > 30000000)
                                d->deg_train_us = nw;
                            d->deg_last_full_us = nw;
                            if (!d->deg_active && nw - d->deg_train_us >= 180LL * 1000000) {
                                d->deg_active = 1;
                                d->deg_admit = 1; d->deg_head_ok_us = 0;
                                /* live-edge start: flush the accumulated stale backlog via the
                                 * pre8 re-prime (decode thread drops video_q + resumes at the
                                 * next IDR = our next admitted GOP) — degraded playout must
                                 * ride fresh content, not a 13s-old queue.
                                 * rr10 advisory 4: with PTV_NO_SELFHEAL this flush is SKIPPED —
                                 * degraded admission then rides the stale backlog until demand
                                 * admission drains it (slower live-edge convergence, no wedge).
                                 * Documented interaction, changelog (7h). Only the single-input
                                 * decode thread consumes this request — PTV_DEGRADED is
                                 * single-input only (rr10 D2, gated at transcode() setup). */
                                if (g_selfheal)
                                    atomic_store_explicit(&g_selfheal_req, 1, memory_order_relaxed);
                                av_log(NULL, AV_LOG_WARNING,
                                       "[PTV-DEGRADED] entering: QSHED full-cycles persisted %"PRId64"s — "
                                       "demand admission at the live edge until 60s of decode headroom; "
                                       "backlog flush requested (PTV_DEGRADED=1 experiment lever)\n",
                                       (nw - d->deg_train_us) / 1000000);
                            } else if (d->deg_active)
                                d->deg_head_ok_us = 0;   /* a full-cycle while degraded = no headroom */
                        }
                        atomic_store_explicit(&g_shed_wall, nw, memory_order_relaxed);
                        atomic_fetch_add_explicit(&g_shed_cnt, 1, memory_order_relaxed);
                        if (d->shed_wall) atomic_store_explicit(d->shed_wall, nw, memory_order_relaxed);
                        if (d->shed_cnt)  atomic_fetch_add_explicit(d->shed_cnt, 1, memory_order_relaxed);
                        if (nw - d->qshed_log_us >= 5000000) {
                            d->qshed_log_us = nw;
                            av_log(NULL, AV_LOG_WARNING,
                                   "[PTV-QSHED] video_q full (%d pkts) — shedding whole GOPs: head flush "
                                   "requested from the decoder, arriving pkts dropped to the next IDR\n",
                                   av_thread_message_queue_nb_elems(d->video_q));
                        }
                        av_packet_free(&out);
                        ret = 0;
                    } else if (ret < 0) {
                        av_packet_free(&out);       /* queue closed */
                        if (d->reopen)              /* 2.0.2 T-390: a live input never ends silently */
                            av_log(NULL, AV_LOG_ERROR, "[PTV-SRC] in%d the video decoder stopped (%s) — "
                                   "the input ends\n", d->rsync_slot, av_err2str(ret));
                    }
                }
            } else
                ret = demux_send(d->video_q, out, d->drop, &d->vdrop);
        } else {
            /* Fan one source PID to every transcoded audio track on it (a clone
             * each), then hand the original to demux_pass (copy-passthrough; it
             * frees it, whether or not it's a copy stream). demux_unwrap ran ONCE
             * above, so every clone carries the same unwrapped ts (load-bearing:
             * never unwrap per-clone — the per-stream wrap state is stateful). */
            if (d->n_audio > 0 && out->stream_index == d->astream[0] && out->pts != AV_NOPTS_VALUE)  /* [PTV-CHAIN] primary-audio source-content at demux (us) */
                atomic_store_explicit(&g_ch_asrc, av_rescale_q(out->pts, d->ifmt->streams[out->stream_index]->time_base, AV_TIME_BASE_Q), memory_order_relaxed);
            if (d->n_audio > 0 && out->stream_index == first_bound_audio(d) && out->pts != AV_NOPTS_VALUE) {
                /* 2.0.0 T-378: the read head follows the audio too — a video-only outage stops the video reads while the
                 * subtitles flow on with the audio */
                int64_t au = av_rescale_q(out->pts, d->ifmt->streams[out->stream_index]->time_base, AV_TIME_BASE_Q);
                d->vread_us  = d->vread_set ? FFMAX(d->vread_us, au) : au;
                d->vread_set = 1;
            }
            int k;
            for (k = 0; k < d->n_audio; k++) {
                AVPacket *c;
                if (d->astream[k] != out->stream_index) continue;
                /* T-506: a codec without a decoder here is a sound that does not arrive: silence by the fills, and never
                 * into the decoder of the codec before it (or a placeholder's) */
                if (d->acodec[k] != d->a_dec_id[k]) {
                    d->a_dec_id[k]   = d->acodec[k];
                    d->a_dec_none[k] = !avcodec_find_decoder(d->acodec[k]);
                }
                if (d->a_dec_none[k]) continue;
                if (!(c = av_packet_clone(out))) continue;
                d->apkt++;
                d->a_arr_us[k] = av_gettime_relative();   /* 2.0.0-pre6: absence trigger */
                if (d->single)
                    atomic_store_explicit(&g_src_aread_wc, d->a_arr_us[k], memory_order_relaxed);
                /* 1.0.1-pre8 (a): audio overflow sheds whole frames OLDEST-first (audio frames
                 * are independent — no GOP structure). The old drop-NEWEST pinned the stalest
                 * content in the queue; keeping the freshest drains latency instead. */
                if (g_qshed && d->drop) {
                    int r2 = av_thread_message_queue_send(d->audio_q[k], &c, AV_THREAD_MESSAGE_NONBLOCK);
                    if (r2 == AVERROR(EAGAIN)) {
                        AVPacket *oldp;
                        if (av_thread_message_queue_recv(d->audio_q[k], &oldp,
                                                         AV_THREAD_MESSAGE_NONBLOCK) >= 0) {
                            if (oldp->flags & PTV_PKT_FLAG_SLOT_BIND) {   /* T-506: a decoder change is never shed: sent again,
                                                                           * into the place just freed */
                                PtvSlotBind *b = oldp->opaque;
                                if (b) avcodec_parameters_free(&b->par);
                                av_freep(&oldp->opaque);
                                audio_bind_send(d, d->ifmt, k, d->astream[k]);
                            }
                            av_packet_free(&oldp);
                            d->adrop++;
                            atomic_store_explicit(&g_shed_wall, av_gettime_relative(), memory_order_relaxed);
                            atomic_fetch_add_explicit(&g_shed_cnt, 1, memory_order_relaxed);
                            if (d->shed_wall) atomic_store_explicit(d->shed_wall, av_gettime_relative(), memory_order_relaxed);
                            if (d->shed_cnt)  atomic_fetch_add_explicit(d->shed_cnt, 1, memory_order_relaxed);
                        }
                        if (av_thread_message_queue_send(d->audio_q[k], &c,
                                                         AV_THREAD_MESSAGE_NONBLOCK) < 0) {
                            av_packet_free(&c);
                            d->adrop++;
                        }
                    } else if (r2 < 0)
                        av_packet_free(&c);
                } else
                    demux_send(d->audio_q[k], c, d->drop, &d->adrop);
            }
            ret = demux_pass(d, out);       /* copy fan + monotonic-DTS clamp; frees out */
        }
        return ret;
}

