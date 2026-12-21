/*
 * ptvencoder 2.4 T-643 slice 1 (PTV_AFS=1): audio frame sync.
 *
 * The audio thread (the writer) decodes, converts to the graph's input format and appends each frame to a ring. A
 * reader thread per track runs on the house clock: once per audio frame it places what the ring holds for that
 * output span, fills the rest with silence and feeds exactly one frame into the -af graph, then on to the encoders.
 * A run of continuous sound starts at label - h0 + D(label) (+ the shown picture's phase) on single input, label - h0
 * + L on a mosaic slot, and then plays on contiguously: the phase loop (slice 2, contract 8) keeps it on its place by a
 * resampling ratio within +-1 % (time constant 30 s) and one faded step when it is half a frame off (for 1 s on single
 * input, at once on a mosaic slot). A hole or a label step starts a new run at its place. Sound that arrives after its
 * place is dropped, missing sound is silence: the track never stops and never waits.
 *
 * Ownership: label edits (glue_off) and decoder events are the writer's and ride on each ring item; placement, the
 * graph, the encoders and the sensor are the reader's.
 *
 * No corrector yet (slice 3).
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
#include "libavutil/opt.h"
#include "libswresample/swresample.h"

#include "ptvencoder.h"

int g_afs;

#define AFS_CAP_ITEMS 8192          /* frames in the ring or the reader's queue */
#define AFS_CAP_SEC   60            /* sound held at most (a 60 s lead, T-583) */
#define AFS_REC       512           /* output frames whose content label is kept for the sync sensor */
#define AFS_FILL_MIN  100000        /* afill= shows a silence run from this long (us) */
#define AFS_TAIL_US   500000        /* at the end: sound placed up to this far past the last picture */
#define AFS_WIN       64            /* phase loop: per-tick errors in the median (~1.4 s at 1024 / 48 kHz) */
#define AFS_WIN_MIN   16            /* ... at least this many before the ratio follows them */
#define AFS_TAU_US    30000000.0    /* phase loop time constant (critically damped PI: Kp = 2/tau, Ki = 1/tau^2) */
#define AFS_RATIO_MAX 0.01          /* +-1 % */
#define AFS_META      64            /* fed frames whose start the output has not passed yet */
#define AFS_CHUNK     64            /* samples fed to the resampler at a time (keeps its input buffer small) */

typedef struct AfsItem {
    AVFrame *f;
    int64_t  lab_us;                /* the frame's label (us) */
    int64_t  off_us;                /* the writer's label edit when it was decoded (glue_off) */
    int      gen;                   /* the writer's label-edit generation (the sensor re-seeds on a change) */
    int      afmt, reop;            /* the writer's format-switch / decoder-reopen counts (the phase term) */
    int      off;                   /* samples already used or dropped */
    int      fixed;                 /* part of it is fed or dropped: it belongs to a run */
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
    int64_t  src_raw;               /* label (raw, us) of the next source sample to feed */
    int64_t  src_off;               /* its label edit (glue_off) */
    int64_t  fed;                   /* source samples fed into this run's resampler */
    struct AfsMeta { int64_t in, lab, off; int gen, afmt, reop; } meta[AFS_META];   /* where each fed frame starts */
    int      meta_h, meta_n;
    int64_t  door_prev;             /* last control's door + phase (us): its movement is fed forward */
    int      door_set;
    double   integ, ratio, acc;     /* the PI's integral, the PI's ratio - 1, the fractional sample delta carried */
    int64_t  e_win[AFS_WIN];        /* per-tick errors of accepted ticks (us) */
    int      e_n, e_i;
    int64_t  dwell_p;               /* where the error first reached half a frame (samples), -1 = not */
    int64_t  pend_sil, pend_drop;   /* a faded step still to apply (samples) */
    int      fade_in, fade_out;     /* samples of the run still to fade in / out */
    int64_t  step_e;                /* the step the fade-out leads to (us) */
    int      step_door;             /* ... caused by a door / phase jump */
    int      ctl;                   /* a control point is due (a tick start, a slot's lag boundary) */
    int64_t  steps, resets, max_ppm, step_log_wc, tail_drop;
    int      seam;                  /* the output crossed a change of generation / edit / format / decoder */
    int64_t  meta_lost;             /* frame starts the list had to discard (never expected) */
    int64_t  step_at, skip_at;      /* a slot's lag boundary whose step / skip is taken (INT64_MIN = none) */
    int64_t  b_at, b_sk, b_lo, b_ln;    /* the latched boundary ahead: at (INT64_MIN = none), skip from, old / new lag */
    int      fade_bnd;              /* the fade-out runs into a lag boundary (its event follows there, not step_e) */
    int64_t  skip_samp, bsteps;     /* content skipped at lag steps down (samples); lag steps taken */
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

/* the metadata of the next sample out of the run: its label (raw, us), edit, generation. The resampler may still hold
 * samples of an earlier frame than the one fed last: the frame starts are kept until the output passes them */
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

/* the metadata of the next sample out of the run: its label (raw, us, to the resampler's phase), edit, generation. The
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

static void meta_push(AudioState *a, AfsState *st, const AfsItem *it, int64_t lab)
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
    m->in = st->fed; m->lab = lab; m->off = it->off_us; m->gen = it->gen; m->afmt = it->afmt; m->reop = it->reop;
}

/* the run's sound into dst [off, off + n): feeds the queue's next frames while they continue the run (within half a
 * frame of its label, else a hole or a step ends it). Returns what came out (short = the run has ended), < 0 = error */
static int pull_run(AudioState *a, AfsState *st, AVFrame *dst, int off, int n)
{
    int      rate = a->fg_in_rate, half_us = (int)av_rescale(a->frame_size > 0 ? a->frame_size : 1024, 500000, rate);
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
        if (!(it = fifo_front(&st->q)))
            return got;                                  /* nothing came: an outage, the run ends */
        if (!it->fixed) {                                /* a new frame: does it continue the run? */
            if (llabs(it->lab_us + it->off_us - (st->src_raw + st->src_off)) > half_us)
                return got;                              /* a hole or a label step */
            it->fixed = 1;
            meta_push(a, st, it, it->lab_us + av_rescale(it->off, 1000000, rate));
            st->src_off = it->off_us;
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
            st->src_raw = it->lab_us + av_rescale(it->off, 1000000, rate);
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

/* a run ends: what the resampler still holds is the run's last sound — kept for the next samples on air (tail), unless
 * the run was fading out (it is silent by then: dropped). What does not fit one tick is dropped and counted */
static int end_run(AudioState *a, AfsState *st, int keep)
{
    int r;
    if (keep) {
        uint8_t *op[64];
        frame_ptrs(st->tail, 0, op);
        r = swr_convert(st->swr, op, st->tail->nb_samples, NULL, 0);
        if (r < 0)
            return r;
        st->tail_n = r; st->tail_off = 0;
    }
    if (!keep || st->tail_n == st->tail->nb_samples)    /* (a flush that fit holds only the filter's own delay) */
        st->tail_drop += FFMAX(swr_get_delay(st->swr, a->fg_in_rate), 0);
    st->run = 0;
    st->pend_sil = st->pend_drop = 0;
    st->fade_in = st->fade_out = st->fade_bnd = 0;
    st->meta_n = 0;
    win_reset(st);
    return 0;
}

/* a slot's lag boundary (2.2.3 T-523 semantics, the classic delay line's): the content before the skip keeps the old lag,
 * [tl_skip, tl_at) is skipped as the picture skips it (a step down), from tl_at on the new lag; a step with no skip
 * interval takes the lag difference there: silence for a step up, a drop for a step down. The reader places sound after
 * its pictures: the compositor may commit the step (and clear the boundary) before the sound reaches it — the boundary
 * is latched when seen (it is published ahead of the sound placed, mv_tl_step) and kept until the sound passes it */
static void bnd_latch(AudioState *a, AfsState *st)
{
    int64_t at;
    if (!a->multiview || !a->tl_at || !a->tl_skip || !a->tl_lag || !a->tl_nlag)
        return;
    at = atomic_load_explicit(a->tl_at, memory_order_acquire);
    if (at == INT64_MAX || at == INT64_MIN || at == st->step_at)
        return;
    st->b_at = at;
    st->b_sk = atomic_load_explicit(a->tl_skip, memory_order_relaxed);
    st->b_lo = atomic_load_explicit(a->tl_lag, memory_order_relaxed);
    st->b_ln = atomic_load_explicit(a->tl_nlag, memory_order_relaxed);
}

/* the door of label lab: a latched boundary's lags while it is ahead, else the slot's published one (afs_door_us) */
static int64_t door_of(AudioState *a, AfsState *st, int64_t lab)
{
    if (st->b_at != INT64_MIN)
        return lab >= st->b_at ? st->b_ln : st->b_lo;
    return afs_door_us(a, lab);
}

/* the latched boundary's event point still to reach (label, us), INT64_MAX = none; *skip = it is a skip's start */
static int64_t bnd_next(AfsState *st, int *skip)
{
    *skip = 0;
    if (st->b_at == INT64_MIN)
        return INT64_MAX;
    if (st->b_sk < st->b_at && st->skip_at != st->b_at) {
        *skip = 1;
        return st->b_sk;
    }
    return st->b_at;
}

/* the latched boundary is taken (a step, a skip, a run placed past it) */
static void bnd_done(AfsState *st)
{
    st->step_at = st->skip_at = st->b_at;
    st->b_at    = INT64_MIN;
}

/* the control point at output position W: the phase loop's error, the faded step's decision; at a tick start (full)
 * also the slew. Inside a tick (a slot's lag boundary) only a step is decided */
static int control(AudioState *a, AfsState *st, int64_t W, int64_t h0, int64_t vph, int fs, int full, int *measured,
                   int64_t *e_out, struct AfsMeta *m0)
{
    int     rate = a->fg_in_rate;
    int64_t half_us = av_rescale(fs, 500000, rate);
    struct AfsMeta m = out_meta(a, st, NULL);
    int64_t door = door_of(a, st, m.lab), tgt = door + vph, mv = st->door_set ? tgt - st->door_prev : 0;
    int64_t e = m.lab + m.off - h0 + tgt - av_rescale(W, 1000000, rate);
    double  ff = 0, cmd;
    int     step = 0, dstep = 0, d, ret, cap = fs / 100;   /* at most 1 % per command: floor(fs * 0.01) samples */
    *m0 = m; *e_out = e;
    if (llabs(mv) > half_us)
        step = dstep = 1;                                /* a program / lag step, a phase reset: not slewed */
    else {
        ff = (double)mv / 1000000;                       /* the target's ramp (T-499's p, a small D move): fed forward */
        if (llabs(e) >= half_us) {
            if (a->multiview)
                step = 1;                                /* a mosaic slot: at once (its residual stays within half a frame) */
            else if (st->dwell_p < 0)
                st->dwell_p = W;
            else if (W - st->dwell_p >= rate)
                step = 1;                                /* single input: half a frame off for 1 s */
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

/* fill out (silence, fs samples) for [P, P + fs): the run plays on, or a new run starts at its place. < 0 = error */
static int place_tick(AudioState *a, AfsState *st, AVFrame *out, int64_t P, int64_t h0)
{
    int     fs = out->nb_samples, rate = a->fg_in_rate, F = FFMIN(rate / 200, fs);   /* the 5 ms fade */
    int64_t wpos = P, covered = 0, vph = 0, e = 0, F_us = av_rescale(F, 1000000, rate);
    int     ri = (int)((P / fs) % AFS_REC), junction = 0, measured = 0, ret;
    struct AfsMeta m0 = { 0 };
    AfsItem *it;

    if (st->run) {
        struct AfsMeta m = out_meta(a, st, NULL);
        a->afs_afmt = m.afmt;
        a->afs_reop = m.reop;
    } else if ((it = fifo_front(&st->q))) {
        a->afs_afmt = it->afmt;
        a->afs_reop = it->reop;
    }
    vph = afs_vph_us(a, out);                            /* the picture phase, once per tick (T-499 ramps it) */
    st->ctl  = 1;
    st->seam = 0;
    bnd_latch(a, st);

    while (wpos < P + fs) {
        int     got, k, n, fading, skip;
        int64_t at = st->b_at, X;
        double  lab;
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
            if (st->pend_sil) {                          /* a faded step: its silence (out is silent already) */
                k = (int)FFMIN(st->pend_sil, P + fs - wpos);
                st->pend_sil -= k;
                wpos += k;
                junction = 1;
                continue;
            }
            if (st->pend_drop) {                         /* a faded step: the sound it was behind */
                k   = (int)FFMIN(st->pend_drop, fs);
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
            n = (int)(P + fs - wpos);
            X = bnd_next(st, &skip);
            if (X != INT64_MAX) {                        /* a lag boundary: the run reaches its event point exactly */
                out_meta(a, st, &lab);
                if (lab >= X) {                          /* there: the first sample whose label is >= the point */
                    int64_t dl = st->b_ln - (st->door_prev - vph);   /* from where the sound is: never taken twice */
                    if (st->fade_bnd)
                        st->fade_in = F;                 /* (it faded out into the boundary) */
                    st->fade_out = st->fade_bnd = 0;
                    junction = 1;
                    if (skip && lab < at) {              /* a step down: the skipped content goes, as the picture's */
                        int64_t c0 = st->skip_samp;
                        while (lab < at) {
                            k   = (int)av_clip64((int64_t)((at - lab) * rate / 1e6 * (1 - 1.05 * AFS_RATIO_MAX)), 1, fs);
                            got = pull_run(a, st, st->scr, 0, k);
                            if (got < 0)
                                return got;
                            st->skip_samp += got;
                            if (got < k)
                                break;
                            out_meta(a, st, &lab);
                        }
                        st->fade_in = F;
                        if (st->skip_samp > c0)
                            st->bsteps++;
                        if (lab < at) {                  /* the run ended inside the skip: the next run is placed */
                            st->skip_at = at;
                            if ((ret = end_run(a, st, 0)) < 0)
                                return ret;
                            continue;
                        }
                    } else {                             /* the boundary (no skip, or one seen too late): the lag step */
                        if (dl > 0)
                            st->pend_sil  = av_rescale(dl, rate, 1000000);    /* a step up: in full, below half a frame too */
                        else if (dl < 0)
                            st->pend_drop = av_rescale(-dl, rate, 1000000);
                        if (dl)
                            st->fade_in = F;
                        st->bsteps++;
                    }
                    st->door_prev = st->b_ln + vph;      /* (the door's own step is taken: the control sees none) */
                    bnd_done(st);
                    win_reset(st);
                    continue;
                }
                if (!st->fade_bnd && !st->fade_out && lab >= X - F_us && (skip || st->b_ln != st->door_prev - vph)) {
                    st->fade_out = FFMAX((int)ceil((X - lab) * rate / 1e6), 1);   /* fade out into the boundary */
                    st->fade_bnd = 1;
                }
                /* never past it: what is surely before it at 1 % off, then sample by sample near it */
                n = (int)FFMIN(n, FFMAX((int64_t)((X - lab) * rate / 1e6 * (1 - 1.05 * AFS_RATIO_MAX)), 1));
            }
            if (st->ctl && !st->fade_out && !st->fade_bnd) {   /* a control point */
                int ms = 0;
                if ((ret = control(a, st, wpos, h0, vph, fs, wpos == P, &ms, &e, &m0)) < 0)
                    return ret;
                measured = ms;
                st->ctl = 0;
            }
            if (st->fade_out && !st->fade_bnd)
                n = FFMIN(n, st->fade_out);
            got = pull_run(a, st, out, (int)(wpos - P), n);
            if (got < 0)
                return got;
            if (st->fade_in && got > 0) {
                k = FFMIN(st->fade_in, got);
                fade(out, (int)(wpos - P), k, (double)(F - st->fade_in) / F, 1.0 / F);
                st->fade_in -= k;
            }
            fading = st->fade_out || st->fade_bnd;
            if (st->fade_bnd && got > 0) {               /* into a boundary: to zero there (silent if it comes later) */
                k = FFMIN(st->fade_out, got);
                if (k)
                    fade(out, (int)(wpos - P), k, (double)st->fade_out / F, -1.0 / F);
                if (got > k)
                    fade(out, (int)(wpos - P) + k, got - k, 0, 0);
                st->fade_out -= k;
            } else if (st->fade_out && got > 0) {        /* (a run that ends inside: faded to zero over what came) */
                double g0 = (double)st->fade_out / F;
                fade(out, (int)(wpos - P), got, g0, -(got < n ? g0 / got : 1.0 / F));
            }
            if (st->fade_out && !st->fade_bnd && got == n) {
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
            if (a->multiview && a->tl_ahead && got > 0) {   /* the newest content on air (the compositor's boundaries) */
                struct AfsMeta mo = out_meta(a, st, NULL);
                int64_t hd  = mo.lab + mo.off;
                int64_t cur = atomic_load_explicit(a->tl_ahead, memory_order_relaxed);
                while (hd > cur && !atomic_compare_exchange_weak_explicit(a->tl_ahead, &cur, hd,
                                                                         memory_order_relaxed, memory_order_relaxed))
                    ;
            }
            if (got < n) {                               /* the run ended (a hole, a step, an outage): no step taken */
                if ((ret = end_run(a, st, !fading)) < 0)
                    return ret;
                junction = 1;
            }
            continue;
        }
        if (!(it = fifo_front(&st->q)))
            break;
        {   /* a new run starts at its place */
            int     nb = it->f->nb_samples;
            int64_t door, pos, s0, lab0 = it->lab_us + av_rescale(it->off, 1000000, rate);
            X = bnd_next(st, &skip);
            if (X != INT64_MAX && lab0 >= X) {           /* a lag boundary this content is at or past: placed with it */
                if (skip && lab0 < at) {                 /* inside the skip: goes, as the picture's */
                    k = (int)FFMIN(av_rescale_rnd(at - lab0, rate, 1000000, AV_ROUND_UP), nb - it->off);
                    st->skip_samp += k;
                    it->off       += k;
                    st->q.samp    -= k;
                    if (it->off >= nb) {
                        fifo_pop(&st->q, 1);
                        continue;
                    }
                }
                door = st->b_ln;
                bnd_done(st);
            } else
                door = door_of(a, st, it->lab_us + av_rescale(it->off, 1000000, rate));
            pos  = av_rescale(it->lab_us + it->off_us - h0 + door + vph, rate, 1000000);
            if (pos + nb <= wpos) {                      /* wholly before what is still open: too late */
                note_late(a, st, nb - it->off, pos + nb <= 0);
                fifo_pop(&st->q, 1);
                continue;
            }
            s0 = pos + it->off;
            if (s0 < wpos) {                             /* its head is late: cut */
                k = (int)(wpos - s0);
                note_late(a, st, k, wpos <= 0);         /* before the first tick: pre-anchor, not late */
                it->off    += k;
                st->q.samp -= k;
                s0 = wpos;
            }
            if (s0 >= P + fs)                            /* not due yet */
                break;
            if ((ret = swr_init(st->swr)) < 0)
                return ret;
            wpos          = s0;
            st->run       = 1;
            st->fed       = 0;
            st->meta_n    = 0;
            st->src_raw   = it->lab_us + av_rescale(it->off, 1000000, rate);
            st->src_off   = it->off_us;
            meta_push(a, st, it, st->src_raw);
            st->door_prev = door + vph;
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
    st->rec_p[ri]  = P;
    st->rec_c[ri]  = m0.lab + m0.off;
    st->rec_o[ri]  = m0.off;
    st->rec_d[ri]  = st->door_prev - vph;
    st->rec_g[ri]  = m0.gen;
    st->rec_ok[ri] = measured;
    st->sil_samp   = covered ? 0 : st->sil_samp + fs;
    if (a->dbg_k >= 0 && a->dbg_k < PTV_MAX_AUDIO) {
        int64_t sil = av_rescale(st->sil_samp, 1000000, rate);
        atomic_store_explicit(&g_afill_us[a->dbg_k], sil >= AFS_FILL_MIN ? sil : 0, memory_order_relaxed);
    }
    return 0;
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
    st->dwell_p = -1;
    st->step_at = st->skip_at = st->b_at = INT64_MIN;
    if (swr_alloc_set_opts2(&st->swr, &a->fg_in_chl, a->fg_in_fmt, rate, &a->fg_in_chl, a->fg_in_fmt, rate, 0, NULL) < 0 ||
        av_opt_set_int(st->swr, "swr_flags", SWR_FLAG_RESAMPLE, 0) < 0 || swr_init(st->swr) < 0 ||
        !(st->scr = av_frame_alloc()))
        goto fail;
    st->scr->format      = a->fg_in_fmt;
    st->scr->sample_rate = rate;
    st->scr->nb_samples  = fs;
    if (av_channel_layout_copy(&st->scr->ch_layout, &a->fg_in_chl) < 0 || av_frame_get_buffer(st->scr, 0) < 0 ||
        !(st->tail = av_frame_clone(st->scr)) || av_frame_make_writable(st->tail) < 0)
        goto fail;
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
    av_log(NULL, AV_LOG_INFO, "[PTV-AFS] a%d(in%d) end: %.1f ms of late sound dropped, %.1f ms over the %d s ring "
           "dropped, %.1f ms past the last picture not placed; phase loop: %"PRId64" runs, %"PRId64" faded steps, "
           "ratio at most %+"PRId64" ppm off, %.1f ms of run ends dropped; %"PRId64" lag steps, %.1f ms skipped with the "
           "picture; %"PRId64" frame starts lost\n", a->dbg_k, a->dbg_in,
           st->late_samp * 1000.0 / rate, (st->ovf_samp + st->qovf_samp) * 1000.0 / rate, AFS_CAP_SEC,
           st->end_samp * 1000.0 / rate, st->resets, st->steps, st->max_ppm, st->tail_drop * 1000.0 / rate,
           st->bsteps, st->skip_samp * 1000.0 / rate, st->meta_lost);
    swr_free(&st->swr);
    av_frame_free(&st->scr);
    av_frame_free(&st->tail);
    for (i = 0; i < a->n_out; i++) {                 /* EOF marker to each muxer */
        AVPacket *e = NULL;
        av_thread_message_queue_send(a->mux_q[i], &e, 0);
    }
    return NULL;
}
