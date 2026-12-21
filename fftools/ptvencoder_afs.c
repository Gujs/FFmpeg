/*
 * ptvencoder 2.4 T-643 slice 1 (PTV_AFS=1): audio frame sync.
 *
 * The audio thread (the writer) decodes, converts to the graph's input format and appends each frame to a ring. A
 * reader thread per track runs on the house clock: once per audio frame it places what the ring holds for that
 * output span, fills the rest with silence and feeds exactly one frame into the -af graph, then on to the encoders.
 * A frame goes to label - h0 + D(label) (+ the shown picture's phase) on single input, label - h0 + L on a mosaic
 * slot; within half a frame of the previous frame's end it joins it. Sound that arrives after its place is dropped,
 * missing sound is silence: the track never stops and never waits.
 *
 * Ownership: label edits (glue_off) and decoder events are the writer's and ride on each ring item; placement, the
 * graph, the encoders and the sensor are the reader's.
 *
 * Slice 1 has no phase loop (rate follow) and no corrector: snap-or-step only.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>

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

#include "ptvencoder.h"

int g_afs;

#define AFS_CAP_ITEMS 8192          /* frames in the ring or the reader's queue */
#define AFS_CAP_SEC   60            /* sound held at most (a 60 s lead, T-583) */
#define AFS_REC       512           /* output frames whose content label is kept for the sync sensor */
#define AFS_FILL_MIN  100000        /* afill= shows a silence run from this long (us) */
#define AFS_TAIL_US   500000        /* at the end: sound placed up to this far past the last picture */

typedef struct AfsItem {
    AVFrame *f;
    int64_t  lab_us;                /* the frame's label (us) */
    int64_t  off_us;                /* the writer's label edit when it was decoded (glue_off) */
    int      gen;                   /* the writer's label-edit generation (the sensor re-seeds on a change) */
    int      afmt, reop;            /* the writer's format-switch / decoder-reopen counts (the phase term) */
    int64_t  pos;                   /* its first sample's output position (samples) */
    int64_t  door;                  /* the door it was placed with (D or L, us, without the phase) */
    int      off;                   /* samples already used or dropped */
    int      fixed;                 /* pos is final: part of it is on air or dropped */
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
    int64_t  cont;                  /* the last placed frame's end (samples) */
    int      cont_set;
    int64_t  rec_p[AFS_REC], rec_c[AFS_REC], rec_o[AFS_REC], rec_d[AFS_REC];
    int      rec_g[AFS_REC];
    uint8_t  rec_ok[AFS_REC];
    int64_t  late_samp, late_logged, pre_samp, qovf_samp, late_log_wc, end_samp;
    int64_t  sil_samp;
} AfsState;

/* the house anchor: the last tick's wall time and output position (seqlock, one writer), and its end */
static _Atomic uint32_t anc_seq;
static _Atomic int64_t  anc_wall, anc_house, anc_pt, anc_td;
static _Atomic int      anc_end;

void afs_anchor_publish(int64_t wall, int64_t house_us, int64_t per_tick, int64_t tick_dur)
{
    uint32_t s = atomic_load_explicit(&anc_seq, memory_order_relaxed);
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
        uint32_t s1 = atomic_load_explicit(&anc_seq, memory_order_acquire), s2;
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

int afs_init(AudioState *a)
{
    AfsState *st = av_mallocz(sizeof(*st));
    if (!st)
        return AVERROR(ENOMEM);
    st->ring.it = av_calloc(AFS_CAP_ITEMS, sizeof(AfsItem));
    st->q.it    = av_calloc(AFS_CAP_ITEMS, sizeof(AfsItem));
    if (!st->ring.it || !st->q.it || pthread_mutex_init(&st->lock, NULL)) {
        av_freep(&st->ring.it);
        av_freep(&st->q.it);
        av_free(st);
        return AVERROR(ENOMEM);
    }
    a->afs_st = st;
    a->afs    = 1;
    return 0;
}

void afs_free(AudioState *a)
{
    AfsState *st = a->afs_st;
    if (!st)
        return;
    fifo_clear(&st->ring);
    fifo_clear(&st->q);
    pthread_mutex_destroy(&st->lock);
    av_freep(&a->afs_st);
}

int afs_put(AudioState *a, const AVFrame *f)
{
    AfsState *st = a->afs_st;
    int64_t   ts = f->pts != AV_NOPTS_VALUE ? f->pts : f->best_effort_timestamp;
    AfsItem   it = { 0 };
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
    it.lab_us = av_rescale_q(ts, a->ist_tb, AV_TIME_BASE_Q);
    it.off_us = g_aglue_ms > 0 ? a->glue_off_us : 0;
    it.gen    = atomic_load_explicit(&a->afs_gen, memory_order_relaxed);
    it.afmt   = a->afmt_rebuilds;
    it.reop   = a->dec_reopens;
    pthread_mutex_lock(&st->lock);
    st->ovf_samp += fifo_room(&st->ring, f->nb_samples, (int64_t)AFS_CAP_SEC * a->fg_in_rate);
    fifo_push(&st->ring, &it);
    pthread_mutex_unlock(&st->lock);
    return 0;
}

void afs_eof(AudioState *a)
{
    AfsState *st = a->afs_st;
    pthread_mutex_lock(&st->lock);
    st->eof = 1;
    pthread_mutex_unlock(&st->lock);
}

int afs_content_at(AudioState *a, int64_t out_samp, int64_t *content_us, int64_t *off_us, int64_t *door_us, int *gen)
{
    AfsState *st = a->afs_st;
    int64_t   fs = a->frame_size > 0 ? a->frame_size : 1024, t, p;
    int       i;
    if (out_samp < 0)
        return 0;
    t = out_samp / fs;
    p = t * fs;
    i = (int)(t % AFS_REC);
    if (st->rec_p[i] != p || !st->rec_ok[i])
        return 0;
    *content_us = st->rec_c[i] + av_rescale(out_samp - p, 1000000, a->fg_in_rate);
    if (off_us)
        *off_us = st->rec_o[i];
    if (door_us)
        *door_us = st->rec_d[i];
    if (gen)
        *gen = st->rec_g[i];
    return 1;
}

/* take what the writer has appended; returns the eof flag (after the take) */
static int take_ring(AudioState *a, AfsState *st)
{
    int64_t cap = (int64_t)AFS_CAP_SEC * a->fg_in_rate;
    int eof;
    pthread_mutex_lock(&st->lock);
    while (st->ring.n) {
        AfsItem it = *fifo_front(&st->ring);
        fifo_pop(&st->ring, 0);
        st->qovf_samp += fifo_room(&st->q, it.f->nb_samples - it.off, cap);
        fifo_push(&st->q, &it);
    }
    eof = st->eof;
    pthread_mutex_unlock(&st->lock);
    return eof;
}

static void note_late(AudioState *a, AfsState *st, int64_t n, int pre)
{
    int64_t now;
    if (pre) {
        st->pre_samp += n;
        return;
    }
    st->late_samp += n;
    now = av_gettime_relative();
    if (now - st->late_log_wc >= 10000000) {
        st->late_log_wc = now;
        av_log(NULL, AV_LOG_WARNING, "[PTV-AFS] a%d(in%d) %.1f ms of sound came after its place on air — dropped "
               "(total %.1f ms)\n", a->dbg_k, a->dbg_in,
               (st->late_samp - st->late_logged) * 1000.0 / a->fg_in_rate, st->late_samp * 1000.0 / a->fg_in_rate);
        st->late_logged = st->late_samp;
    }
}

/* fill out (silence, fs samples) with the sound placed in [P, P + fs). A frame keeps following the door (D, L, the
 * phase) until part of it is on air or dropped; the phase is read once per tick */
static void place_tick(AudioState *a, AfsState *st, AVFrame *out, int64_t P, int64_t h0)
{
    int     fs = out->nb_samples, ch = out->ch_layout.nb_channels, rate = a->fg_in_rate;
    int64_t wpos = P, covered = 0, c0 = 0, o0 = 0, d0 = 0, vph = 0;
    int     have_c = 0, contig = 1, g0 = 0, ri = (int)((P / fs) % AFS_REC), vph_set = 0;
    AfsItem *it;
    while ((it = fifo_front(&st->q))) {
        int     nb = it->f->nb_samples, n;
        int64_t s0, c;
        if (!it->fixed) {
            int64_t t, pos;
            if (!vph_set) {
                a->afs_afmt = it->afmt;
                a->afs_reop = it->reop;
                vph = afs_vph_us(a, out);
                vph_set = 1;
            }
            it->door = afs_door_us(a, it->lab_us);
            t   = it->lab_us + it->off_us - h0 + it->door + vph;
            pos = av_rescale(t, rate, 1000000);
            if (st->cont_set && llabs(pos - st->cont) < fs / 2)
                pos = st->cont;                      /* joins the previous frame: no click, no gap */
            it->pos = pos;
        }
        if (it->pos + nb <= wpos) {                  /* wholly before what is still open: too late */
            note_late(a, st, nb - it->off, it->pos + nb <= 0);
            fifo_pop(&st->q, 1);
            continue;
        }
        s0 = it->pos + it->off;
        if (s0 < wpos) {                             /* its head is late: cut */
            int k = (int)(wpos - s0);
            note_late(a, st, k, wpos <= 0);         /* before the first tick: pre-anchor, not late */
            it->off   += k;
            it->fixed  = 1;
            st->q.samp -= k;
            s0 = wpos;
        }
        if (s0 >= P + fs)                            /* not due yet */
            break;
        n = (int)FFMIN(nb - it->off, P + fs - s0);
        av_samples_copy(out->extended_data, it->f->extended_data, (int)(s0 - P), it->off, n, ch, out->format);
        c = it->lab_us + it->off_us + av_rescale(it->off, 1000000, rate);   /* the content at s0 */
        if (!have_c) {
            contig = s0 == P;
            c0 = c - av_rescale(s0 - P, 1000000, rate);
            o0 = it->off_us;
            d0 = it->door;
            g0 = it->gen;
            have_c = 1;
        } else if (s0 != wpos || llabs(c - (c0 + av_rescale(s0 - P, 1000000, rate))) > 1000 ||
                   it->off_us != o0 || it->door != d0 || it->gen != g0) {
            contig = 0;                              /* a hole or a label step inside the tick: no reading */
        }
        covered     += n;
        it->off     += n;
        it->fixed    = 1;
        st->q.samp  -= n;
        wpos         = s0 + n;
        st->cont     = it->pos + nb;
        st->cont_set = 1;
        if (a->multiview && a->tl_ahead) {          /* the newest content placed (the compositor's boundaries) */
            int64_t hd  = it->lab_us + it->off_us + av_rescale(it->off, 1000000, rate);
            int64_t cur = atomic_load_explicit(a->tl_ahead, memory_order_relaxed);
            while (hd > cur && !atomic_compare_exchange_weak_explicit(a->tl_ahead, &cur, hd,
                                                                     memory_order_relaxed, memory_order_relaxed))
                ;
        }
        if (it->off < nb)
            break;
        fifo_pop(&st->q, 1);
    }
    st->rec_p[ri]  = P;
    st->rec_c[ri]  = c0;
    st->rec_o[ri]  = o0;
    st->rec_d[ri]  = d0;
    st->rec_g[ri]  = g0;
    st->rec_ok[ri] = have_c && contig && covered == fs;   /* one contiguous run over the whole frame only */
    st->sil_samp   = covered ? 0 : st->sil_samp + fs;
    if (a->dbg_k >= 0 && a->dbg_k < PTV_MAX_AUDIO) {
        int64_t sil = av_rescale(st->sil_samp, 1000000, rate);
        atomic_store_explicit(&g_afill_us[a->dbg_k], sil >= AFS_FILL_MIN ? sil : 0, memory_order_relaxed);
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
           "at its label, holes silent (the door, the fills, the corrector and the post-event sync check are off)\n",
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
                    !anchor_read(&w, &hu, &pt, &td) || hu >= T)
                    break;
                dl  = w + av_rescale(T - hu, pt, td) + td;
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
        if (eof && !st->q.n)
            break;                                   /* all the writer's sound is out: no padding after it */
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
            place_tick(a, st, out, P, h0);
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
fail:                                                /* the writer ends the track too: demux is unblocked, no silent run */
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
    if (st->late_samp || st->ovf_samp || st->qovf_samp || st->end_samp)
        av_log(NULL, AV_LOG_INFO, "[PTV-AFS] a%d(in%d) end: %.1f ms of late sound dropped, %.1f ms over the %d s "
               "ring dropped, %.1f ms past the last picture not placed\n", a->dbg_k, a->dbg_in,
               st->late_samp * 1000.0 / rate, (st->ovf_samp + st->qovf_samp) * 1000.0 / rate, AFS_CAP_SEC,
               st->end_samp * 1000.0 / rate);
    for (i = 0; i < a->n_out; i++) {                 /* EOF marker to each muxer */
        AVPacket *e = NULL;
        av_thread_message_queue_send(a->mux_q[i], &e, 0);
    }
    return NULL;
}
