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

typedef struct AfsItem {
    AVFrame *f;
    int64_t  lab_us;                /* the frame's label (us) */
    int64_t  off_us;                /* the label edit in force when it was decoded (glue_off) */
    int64_t  pos;                   /* its first sample's output position (samples), once placed */
    int      off;                   /* samples already used or dropped */
    int      placed;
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
    int64_t  ovf_samp;              /* dropped at the writer: the reader did not take them (lock held) */
    int64_t  bad_n;                 /* frames not in the graph's format (never expected) */
    /* the reader's own */
    AfsFifo  q;
    int64_t  cont;                  /* the last placed frame's end (samples) */
    int      cont_set;
    int64_t  rec_p[AFS_REC], rec_c[AFS_REC], rec_o[AFS_REC];
    uint8_t  rec_ok[AFS_REC];
    int64_t  late_samp, late_logged, pre_samp, qovf_samp, late_log_wc;
    int64_t  sil_samp;
} AfsState;

/* the house anchor: the last tick's wall time and output position (seqlock, one writer) */
static _Atomic uint32_t anc_seq;
static _Atomic int64_t  anc_wall, anc_house, anc_pt, anc_td;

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

static int anchor_read(int64_t *wall, int64_t *house, int64_t *pt, int64_t *td)
{
    uint32_t s1, s2;
    do {
        s1 = atomic_load_explicit(&anc_seq, memory_order_acquire);
        if (!s1)
            return 0;
        if (s1 & 1)
            continue;
        *wall  = atomic_load_explicit(&anc_wall,  memory_order_relaxed);
        *house = atomic_load_explicit(&anc_house, memory_order_relaxed);
        *pt    = atomic_load_explicit(&anc_pt,    memory_order_relaxed);
        *td    = atomic_load_explicit(&anc_td,    memory_order_relaxed);
        atomic_thread_fence(memory_order_acquire);
        s2 = atomic_load_explicit(&anc_seq, memory_order_relaxed);
    } while (s1 != s2 || (s1 & 1));
    return *td > 0 && *pt > 0;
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
    int64_t   cap = (int64_t)AFS_CAP_SEC * a->fg_in_rate;
    AVFrame  *drop = NULL;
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
    pthread_mutex_lock(&st->lock);
    if (st->ring.n >= AFS_CAP_ITEMS || st->ring.samp > cap) {   /* the reader is not taking: drop the oldest */
        AfsItem *o = fifo_front(&st->ring);
        st->ovf_samp += o->f->nb_samples - o->off;
        drop = o->f;
        fifo_pop(&st->ring, 0);
    }
    fifo_push(&st->ring, &it);
    pthread_mutex_unlock(&st->lock);
    av_frame_free(&drop);
    return 0;
}

void afs_eof(AudioState *a)
{
    AfsState *st = a->afs_st;
    pthread_mutex_lock(&st->lock);
    st->eof = 1;
    pthread_mutex_unlock(&st->lock);
}

int afs_content_at(AudioState *a, int64_t out_samp, int64_t *content_us, int64_t *off_us)
{
    AfsState *st = a->afs_st;
    int64_t   fs = a->frame_size, t, p;
    int       i;
    if (fs <= 0 || out_samp < 0)
        return 0;
    t = out_samp / fs;
    p = t * fs;
    i = (int)(t % AFS_REC);
    if (st->rec_p[i] != p || !st->rec_ok[i])
        return 0;
    *content_us = st->rec_c[i] + av_rescale(out_samp - p, 1000000, a->fg_in_rate);
    if (off_us)
        *off_us = st->rec_o[i];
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
        if (st->q.n >= AFS_CAP_ITEMS || st->q.samp > cap) {
            AfsItem *o = fifo_front(&st->q);
            st->qovf_samp += o->f->nb_samples - o->off;
            fifo_pop(&st->q, 1);
        }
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

/* fill out (silence, fs samples) with the sound placed in [P, P + fs) */
static void place_tick(AudioState *a, AfsState *st, AVFrame *out, int64_t P, int64_t h0)
{
    int     fs = out->nb_samples, ch = out->ch_layout.nb_channels, rate = a->fg_in_rate;
    int64_t wpos = P, covered = 0, c0 = 0, o0 = 0, ti = P / fs;
    int     have_c = 0, ri = (int)(ti % AFS_REC);
    AfsItem *it;
    while ((it = fifo_front(&st->q))) {
        int     nb = it->f->nb_samples, n;
        int64_t s0;
        if (!it->placed) {
            int64_t t = it->lab_us + it->off_us - h0 + afs_door_us(a, it->f, it->lab_us);
            int64_t pos = av_rescale(t, rate, 1000000);
            if (st->cont_set && llabs(pos - st->cont) < fs / 2)
                pos = st->cont;                      /* joins the previous frame: no click, no gap */
            it->pos    = pos;
            it->placed = 1;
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
            it->off += k;
            st->q.samp -= k;
            s0 = wpos;
        }
        if (s0 >= P + fs)                            /* not due yet */
            break;
        n = (int)FFMIN(nb - it->off, P + fs - s0);
        av_samples_copy(out->extended_data, it->f->extended_data, (int)(s0 - P), it->off, n, ch, out->format);
        if (!have_c) {
            c0 = it->lab_us + it->off_us + av_rescale(it->off, 1000000, rate) - av_rescale(s0 - P, 1000000, rate);
            o0 = it->off_us;
            have_c = 1;
        }
        covered     += n;
        it->off     += n;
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
    st->rec_ok[ri] = have_c && covered * 2 >= fs;
    st->sil_samp   = covered ? 0 : st->sil_samp + fs;
    if (a->dbg_k >= 0 && a->dbg_k < PTV_MAX_AUDIO) {
        int64_t sil = av_rescale(st->sil_samp, 1000000, rate);
        atomic_store_explicit(&g_afill_us[a->dbg_k], sil >= AFS_FILL_MIN ? sil : 0, memory_order_relaxed);
    }
}

void *afs_reader_thread(void *arg)
{
    AudioState *a  = arg;
    AfsState   *st = a->afs_st;
    AVRational  stb = a->afsrc->outputs[0]->time_base;
    int         fs = a->frame_size > 0 ? a->frame_size : 1024, rate = a->fg_in_rate, eof = 0, i;
    int64_t     P = 0, h0 = AV_NOPTS_VALUE, w, hu, pt, td;

    av_log(NULL, AV_LOG_INFO, "[PTV-AFS] a%d(in%d) audio frame sync: one %d-sample frame per house tick, sound placed "
           "at its label, holes silent (the door, the fills and the corrector are off)\n", a->dbg_k, a->dbg_in, fs);
    a->afs_base_samp = 0;
    while (!anchor_read(&w, &hu, &pt, &td)) {        /* the house clock has not ticked yet */
        if ((eof = take_ring(a, st)))
            goto flush;
        av_usleep(2000);
    }
    for (;;) {
        int64_t T = av_rescale(P, 1000000, rate), now;
        AVFrame *out;
        if (!eof) {
            for (;;) {                               /* due when the picture passed T, at the latest a tick after it */
                int64_t dl;
                if (!anchor_read(&w, &hu, &pt, &td) || hu >= T)
                    break;
                dl  = w + av_rescale(T - hu, pt, td) + td;
                now = av_gettime_relative();
                if (now >= dl)
                    break;
                av_usleep((unsigned)FFMIN(dl - now, 2000));
            }
        }
        eof = take_ring(a, st);
        if (eof && !st->q.n)
            break;
        if (h0 == AV_NOPTS_VALUE) {                  /* a slot that has not bound yet: silence */
            pthread_mutex_lock(a->h0_lock); h0 = *a->h0; pthread_mutex_unlock(a->h0_lock);
        }
        out = av_frame_alloc();
        if (!out)
            break;
        out->format      = a->fg_in_fmt;
        out->sample_rate = rate;
        out->nb_samples  = fs;
        av_channel_layout_copy(&out->ch_layout, &a->fg_in_chl);
        if (av_frame_get_buffer(out, 0) < 0) {
            av_frame_free(&out);
            break;
        }
        av_samples_set_silence(out->extended_data, 0, fs, out->ch_layout.nb_channels, out->format);
        if (h0 != AV_NOPTS_VALUE) {
            pthread_mutex_lock(a->h0_lock); h0 = *a->h0; pthread_mutex_unlock(a->h0_lock);
            place_tick(a, st, out, P, h0);
        }
        out->pts = av_rescale_q(a->afs_base_samp + P, (AVRational){ 1, rate }, stb);
        if (av_buffersrc_add_frame(a->afsrc, out) < 0 || audio_drain_fg_afs(a) < 0) {
            av_frame_free(&out);
            break;
        }
        av_frame_free(&out);
        P += fs;
    }
flush:
    if (av_buffersrc_add_frame(a->afsrc, NULL) >= 0)
        audio_drain_fg_afs(a);
    audio_encode_push_afs(a, NULL);
    if (st->late_samp || st->ovf_samp || st->qovf_samp)
        av_log(NULL, AV_LOG_INFO, "[PTV-AFS] a%d(in%d) end: %.1f ms of late sound dropped, %.1f ms over the %d s "
               "ring dropped\n", a->dbg_k, a->dbg_in, st->late_samp * 1000.0 / rate,
               (st->ovf_samp + st->qovf_samp) * 1000.0 / rate, AFS_CAP_SEC);
    for (i = 0; i < a->n_out; i++) {                 /* EOF marker to each muxer */
        AVPacket *e = NULL;
        av_thread_message_queue_send(a->mux_q[i], &e, 0);
    }
    return NULL;
}
