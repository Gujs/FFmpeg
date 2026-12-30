/*
 * Copyright (c) 2026 Gregor Fuis
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

/**
 * @file
 * Live loudness normalization without lookahead.
 *
 * The gain law of loudnorm's dynamic mode, applied causally: every 100 ms the
 * desired gain is target - integrated loudness, except where the short-term
 * loudness strays more than LRA/2 from the integrated one, which is then pulled
 * back to target +- LRA/2. loudnorm centres a 2 s Gaussian on that gain and so
 * holds 3 s of audio; here the gain is smoothed by a one-pole filter and applied
 * to the samples as they arrive: no added latency, nothing held when the input
 * pauses. The gain is held while the input is quiet (below the relative gate).
 * Without lookahead a sudden loud passage shows in the short-term loudness only
 * over 3 s, so the momentary loudness (400 ms) also caps the gain at once: the
 * output's momentary loudness stays within fast LU of target + LRA/2.
 *
 * The baseline is the integrated loudness (BS.1770: 400 ms blocks, relative gate at -10 LU) of the last memory
 * seconds of audible sound, not of the whole run: averaged over days it does not move any more, the gain becomes a
 * constant and a programme quieter or louder than the average stays so. Blocks below floor (silence, noise) are not
 * counted and do not age the others. A loud ad break must not pull the programme down with it: a block counts at
 * most loud LU above the level that 35% of the blocks stay below. And no minute may stray far: the baseline is kept
 * within over LU below and under LU above the loudness of the last minute, so ads that go on come down to
 * target + over and a long quiet programme comes up to target - under, while a scene keeps its level.
 * In a passage below the relative gate of the last minute the gain recovers from what was loud before it, but does not
 * rise above the memory's level: the noise would come up with it.
 * The baseline moves by slew dB/s at most (faster in the first minute); the gain never exceeds max_gain.
 * Peaks are not limited here; follow with alimiter (oversampled for true peak).
 */

#include <math.h>

#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "avfilter.h"
#include "audio.h"
#include "ebur128.h"
#include "filters.h"
#include "formats.h"

#define BINS 900            ///< block loudness in 0.1 LU steps from -70 LUFS

typedef struct LoudLiveContext {
    const AVClass *class;
    double target_i;
    double target_lra;
    double smooth;
    double fast;
    double hold;
    double memory;
    double floor;
    double slew;
    double max_gain;
    double loud, over, under;
    int dual_mono;

    FFEBUR128State *r128;
    int block;          ///< samples per gain update (100 ms)
    int pos;            ///< samples into the current block
    int64_t nb_in;      ///< samples measured so far
    int64_t hold_until; ///< no gain increase before this sample count (after a fast cut)
    double cap;         ///< the fast cut: the gain stays at or below it, released after the hold
    double alpha;       ///< smoothing coefficient per block
    double gain_db;     ///< target - base + rel, at most max_gain and cap
    double base;        ///< the baseline: the integrated loudness of the memory, slew limited
    double all;         ///< the integrated loudness of the memory
    double gate;        ///< relative gate of the last minute: below it the gain only recovers
    double rel;         ///< smoothed correction against the baseline (outside +- LRA/2)
    uint16_t *mem;      ///< block loudness (bin) of the last memory seconds of audible sound (ring), one per 100 ms
    int mem_size, mem_nb, mem_pos;
    int hist[BINS];     ///< the blocks in mem
    int hist_min[BINS]; ///< the last minute of them
    double energy[BINS];
    int heard;          ///< blocks of audible sound since the start, up to one minute
    double from, to;    ///< linear gain ramp across the current block
} LoudLiveContext;

#define OFFSET(x) offsetof(LoudLiveContext, x)
#define FLAGS AV_OPT_FLAG_AUDIO_PARAM|AV_OPT_FLAG_FILTERING_PARAM

static const AVOption loudlive_options[] = {
    { "I",         "set integrated loudness target",      OFFSET(target_i),   AV_OPT_TYPE_DOUBLE, {.dbl = -24.}, -70., -5., FLAGS },
    { "i",         "set integrated loudness target",      OFFSET(target_i),   AV_OPT_TYPE_DOUBLE, {.dbl = -24.}, -70., -5., FLAGS },
    { "LRA",       "set loudness range target",           OFFSET(target_lra), AV_OPT_TYPE_DOUBLE, {.dbl =   7.},   1., 50., FLAGS },
    { "lra",       "set loudness range target",           OFFSET(target_lra), AV_OPT_TYPE_DOUBLE, {.dbl =   7.},   1., 50., FLAGS },
    { "smooth",    "set gain smoothing time constant (s)", OFFSET(smooth),    AV_OPT_TYPE_DOUBLE, {.dbl = 0.4},    0., 10., FLAGS },
    { "fast",      "set momentary excess over target + LRA/2 that cuts the gain at once (LU)", OFFSET(fast), AV_OPT_TYPE_DOUBLE, {.dbl = 0.}, 0., 99., FLAGS },
    { "hold",      "set how long the gain may not rise after a fast cut (s)", OFFSET(hold), AV_OPT_TYPE_DOUBLE, {.dbl = 0.}, 0., 10., FLAGS },
    { "memory",    "set how much audible sound the integrated loudness covers (s)", OFFSET(memory), AV_OPT_TYPE_DOUBLE, {.dbl = 1200.}, 60., 86400., FLAGS },
    { "floor",     "set the loudness below which sound is not measured (LUFS)", OFFSET(floor), AV_OPT_TYPE_DOUBLE, {.dbl = -50.}, -70., -20., FLAGS },
    { "slew",      "set the maximum speed of the baseline (dB/s)", OFFSET(slew), AV_OPT_TYPE_DOUBLE, {.dbl = 0.2}, 0.001, 100., FLAGS },
    { "max_gain",  "set the maximum gain (dB)",           OFFSET(max_gain),   AV_OPT_TYPE_DOUBLE, {.dbl = 20.},   0., 60., FLAGS },
    { "dual_mono", "treat mono input as dual-mono",       OFFSET(dual_mono),  AV_OPT_TYPE_BOOL,   {.i64 = 0},      0,   1,  FLAGS },
    { "loud",      "set how far above the usual level a block counts (LU)", OFFSET(loud), AV_OPT_TYPE_DOUBLE, {.dbl = 3.}, 0., 90., FLAGS },
    { "over",      "set how far one minute may stay above the target (LU)", OFFSET(over), AV_OPT_TYPE_DOUBLE, {.dbl = 0.}, 0., 90., FLAGS },
    { "under",     "set how far one minute may stay below the target (LU)", OFFSET(under), AV_OPT_TYPE_DOUBLE, {.dbl = 4.}, 0., 90., FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(loudlive);

/* the integrated loudness of nb blocks, those above bin top counted as top: the mean of what passes the relative gate */
static double hist_loudness(const LoudLiveContext *s, const int *hist, int nb, int top)
{
    double sum = 0., gate;
    int n = 0;

    for (int i = 0; i < BINS; i++)
        sum += hist[i] * s->energy[FFMIN(i, top)];
    gate = sum / nb * 0.1;              /* -10 LU */
    sum  = 0.;
    for (int i = 0; i < BINS; i++)
        if (s->energy[FFMIN(i, top)] >= gate) {
            sum += hist[i] * s->energy[FFMIN(i, top)];
            n   += hist[i];
        }
    return 10. * log10(sum / n);
}

/* add a block to the memory; returns where the baseline should be */
static double remember(LoudLiveContext *s, double momentary)
{
    int bin = av_clip(lrint((momentary + 70.) * 10.), 0, BINS - 1), n = 0, usual = 0;
    double minute;

    if (s->mem_nb >= 600) {
        int old = s->mem[(s->mem_pos + s->mem_size - 600) % s->mem_size];
        s->hist_min[old]--;
    }
    if (s->mem_nb == s->mem_size)
        s->hist[s->mem[s->mem_pos]]--;
    s->mem[s->mem_pos] = bin;
    s->mem_pos = (s->mem_pos + 1) % s->mem_size;
    s->mem_nb  = FFMIN(s->mem_nb + 1, s->mem_size);
    s->hist[bin]++;
    s->hist_min[bin]++;

    while ((n += s->hist[usual]) * 20LL < s->mem_nb * 7LL)      /* 35% */
        usual++;
    s->all = hist_loudness(s, s->hist, s->mem_nb, FFMIN(usual + (int)lrint(s->loud * 10.), BINS - 1));
    minute = hist_loudness(s, s->hist_min, FFMIN(s->mem_nb, 600), BINS - 1);
    s->gate = minute - 10.;
    if (momentary < s->gate)
        return FFMIN(s->base, FFMAX(s->all, minute - s->over));
    return FFMIN(FFMAX(s->all, minute - s->over), minute + s->under);
}

static void update_gain(AVFilterContext *ctx)
{
    LoudLiveContext *s = ctx->priv;
    double shortterm, momentary, lra2 = s->target_lra / 2., gain = 0., ceiling;
    double before = s->rel - s->base;

    ff_ebur128_loudness_momentary(s->r128, &momentary);
    if (s->nb_in >= 4LL * s->block && momentary > s->floor) {
        double loudness, step;

        s->heard = FFMIN(s->heard + 1, 600);
        loudness = remember(s, momentary);
        /* the first minute: up to 6 dB over the time heard so far */
        step    = s->heard < 600 ? FFMAX(s->slew * 0.1, 6. / s->heard) : s->slew * 0.1;
        if (s->heard == 1)
            s->base  = loudness;
        else if (s->heard <= 30)
            s->base += s->alpha * (loudness - s->base);
        else
            s->base += av_clipd(loudness - s->base, -step, step);
    }
    if (s->mem_nb) {
        /* the short-term window is not full yet: steer on the integrated loudness alone */
        if (s->nb_in < 30LL * s->block)
            shortterm = s->base;
        else
            ff_ebur128_loudness_shortterm(s->r128, &shortterm);

        /* a quiet passage (below the relative gate) keeps its distance to the baseline: a raise is held */
        if (shortterm > s->floor && shortterm >= s->base - 10.) {
            double rel = s->base - shortterm + av_clipd(shortterm - s->base, -lra2, lra2);

            if (rel < s->rel || momentary > s->floor)   /* a pause is not raised above the baseline's gain */
                s->rel += s->alpha * (rel - s->rel);
        } else if (s->rel < 0.) {   /* what a loud passage before it left */
            s->rel -= s->alpha * s->rel;
        }
        /* a quiet passage: the gain recovers to the memory's level, not above; where it was higher it stays */
        if (momentary < s->gate)
            s->rel = FFMIN(s->rel, s->base + FFMAX(before, -s->all));
        gain = FFMIN(s->target_i - s->base + s->rel, s->max_gain);
    }

    /* A sudden loud passage takes the short-term window up to 3 s to show; loudnorm sees it coming
     * through its lookahead. Without one, the momentary loudness (400 ms) caps the gain at once, so
     * the output's momentary loudness stays within fast LU of the top of the range. The cap is let go
     * at 6 dB/s after the hold, whatever the level then is. */
    if (s->nb_in < s->hold_until)
        s->cap = FFMIN(s->cap, s->gain_db);
    else
        s->cap += 0.6;
    ceiling = s->target_i + lra2 + s->fast - momentary;
    if (momentary > -70. && FFMIN(gain, s->cap) > ceiling) {
        s->cap        = ceiling;
        s->hold_until = s->nb_in + (int64_t)(s->hold * ctx->inputs[0]->sample_rate);
    }
    s->cap     = FFMIN(s->cap, 100.);
    s->gain_db = FFMIN(gain, s->cap);
}

static int filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext *ctx = inlink->dst;
    LoudLiveContext *s = ctx->priv;
    const int nch = inlink->ch_layout.nb_channels;
    double *data;
    int n = 0, ret;

    ret = ff_inlink_make_frame_writable(inlink, &in);
    if (ret < 0) {
        av_frame_free(&in);
        return ret;
    }
    data = (double *)in->data[0];
    /* one NaN would stay in the meter's filters for good */
    for (int i = 0; i < in->nb_samples * nch; i++)
        if (!isfinite(data[i]))
            data[i] = 0.;

    while (n < in->nb_samples) {
        int len = FFMIN(in->nb_samples - n, s->block - s->pos);

        ff_ebur128_add_frames_double(s->r128, data + n * nch, len);
        for (int i = 0; i < len; i++) {
            double g = s->from + (s->to - s->from) * (s->pos + i) / s->block;
            for (int c = 0; c < nch; c++)
                data[(n + i) * nch + c] *= g;
        }
        n        += len;
        s->pos   += len;
        s->nb_in += len;
        if (s->pos == s->block) {
            update_gain(ctx);
            s->from = s->to;
            s->to   = pow(10., s->gain_db / 20.);
            s->pos  = 0;
        }
    }

    return ff_filter_frame(ctx->outputs[0], in);
}

static int config_input(AVFilterLink *inlink)
{
    AVFilterContext *ctx = inlink->dst;
    LoudLiveContext *s = ctx->priv;

    s->r128 = ff_ebur128_init(inlink->ch_layout.nb_channels, inlink->sample_rate, 0,
                              FF_EBUR128_MODE_S);
    if (!s->r128)
        return AVERROR(ENOMEM);
    if (inlink->ch_layout.nb_channels == 1 && s->dual_mono)
        ff_ebur128_set_channel(s->r128, 0, FF_EBUR128_DUAL_MONO);

    s->block = (inlink->sample_rate + 5) / 10;   /* as the meter rounds */
    s->cap   = 100.;
    s->alpha = s->smooth > 0. ? 1. - exp(-0.1 / s->smooth) : 1.;
    s->from  = s->to = 1.;
    s->mem_size = lrint(s->memory * 10.);
    if (!(s->mem = av_calloc(s->mem_size, sizeof(*s->mem))))
        return AVERROR(ENOMEM);
    for (int i = 0; i < BINS; i++)
        s->energy[i] = pow(10., (i - 700) / 100.);
    return 0;
}

static av_cold void uninit(AVFilterContext *ctx)
{
    LoudLiveContext *s = ctx->priv;

    if (s->r128)
        ff_ebur128_destroy(&s->r128);
    av_freep(&s->mem);
}

static const AVFilterPad loudlive_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_AUDIO,
        .filter_frame = filter_frame,
        .config_props = config_input,
    },
};

const FFFilter ff_af_loudlive = {
    .p.name        = "loudlive",
    .p.description = NULL_IF_CONFIG_SMALL("EBU R128 loudness normalization without lookahead"),
    .p.priv_class  = &loudlive_class,
    .priv_size     = sizeof(LoudLiveContext),
    .uninit        = uninit,
    FILTER_INPUTS(loudlive_inputs),
    FILTER_OUTPUTS(ff_audio_default_filterpad),
    FILTER_SINGLE_SAMPLEFMT(AV_SAMPLE_FMT_DBL),
};
