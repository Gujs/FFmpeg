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
 * The integrated loudness (BS.1770: 400 ms blocks, relative gate at -10 LU) covers the last memory seconds of
 * audible sound, not the whole run: averaged over days it does not move any more, the gain becomes a constant and
 * a programme quieter or louder than the average stays so. Blocks below floor (silence, noise) are not counted and
 * do not age the others. The baseline that follows it moves by slew dB/s at most (faster in the first minute), so
 * a scene keeps its level against the rest of the programme, and the gain never exceeds max_gain.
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
    int dual_mono;

    FFEBUR128State *r128;
    int block;          ///< samples per gain update (100 ms)
    int pos;            ///< samples into the current block
    int64_t nb_in;      ///< samples measured so far
    int64_t hold_until; ///< no gain increase before this sample count (after a fast cut)
    double alpha;       ///< smoothing coefficient per block
    double gain_db;     ///< target - base + rel
    double base;        ///< the baseline: the integrated loudness of the memory, slew limited
    double rel;         ///< smoothed correction against the baseline (outside +- LRA/2)
    int have_gain;
    double *mem;        ///< block energies of the last memory seconds of audible sound (ring), one per 100 ms
    int mem_size, mem_nb, mem_pos;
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
    { "memory",    "set how much audible sound the integrated loudness covers (s)", OFFSET(memory), AV_OPT_TYPE_DOUBLE, {.dbl = 300.}, 10., 86400., FLAGS },
    { "floor",     "set the loudness below which sound is not measured (LUFS)", OFFSET(floor), AV_OPT_TYPE_DOUBLE, {.dbl = -50.}, -70., -20., FLAGS },
    { "slew",      "set the maximum speed of the baseline (dB/s)", OFFSET(slew), AV_OPT_TYPE_DOUBLE, {.dbl = 0.1}, 0.001, 100., FLAGS },
    { "max_gain",  "set the maximum gain (dB)",           OFFSET(max_gain),   AV_OPT_TYPE_DOUBLE, {.dbl = 20.},   0., 60., FLAGS },
    { "dual_mono", "treat mono input as dual-mono",       OFFSET(dual_mono),  AV_OPT_TYPE_BOOL,   {.i64 = 0},      0,   1,  FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(loudlive);

/* the integrated loudness of the memory: the mean energy of the blocks above the relative gate */
static double memory_loudness(const LoudLiveContext *s)
{
    double sum = 0., gate;
    int n = 0;

    for (int i = 0; i < s->mem_nb; i++)
        sum += s->mem[i];
    gate = sum / s->mem_nb * 0.1;       /* -10 LU */
    sum  = 0.;
    for (int i = 0; i < s->mem_nb; i++)
        if (s->mem[i] >= gate) {
            sum += s->mem[i];
            n++;
        }
    return 10. * log10(sum / n);
}

static void update_gain(AVFilterContext *ctx)
{
    LoudLiveContext *s = ctx->priv;
    AVFilterLink *inlink = ctx->inputs[0];
    double shortterm, momentary, lra2 = s->target_lra / 2., ceiling;
    double prev = s->gain_db;

    ff_ebur128_loudness_momentary(s->r128, &momentary);
    if (s->nb_in >= 2LL * inlink->sample_rate / 5 && momentary > s->floor) {
        double loudness, step;

        s->mem[s->mem_pos] = pow(10., momentary / 10.);
        s->mem_pos = (s->mem_pos + 1) % s->mem_size;
        s->mem_nb  = FFMIN(s->mem_nb + 1, s->mem_size);
        loudness   = memory_loudness(s);
        /* the first minute: up to 6 dB over the time heard so far */
        step    = FFMAX(s->slew * 0.1, 6. / s->mem_nb);
        s->base = s->mem_nb <= 30 ? loudness : s->base + av_clipd(loudness - s->base, -step, step);
    }
    if (!s->mem_nb)
        return;
    /* the short-term window is not full yet: steer on the integrated loudness alone */
    if (s->nb_in < 3LL * inlink->sample_rate)
        shortterm = s->base;
    else
        ff_ebur128_loudness_shortterm(s->r128, &shortterm);

    /* a quiet passage (below the relative gate) keeps its distance to the baseline: rel is held */
    if (shortterm > s->floor && shortterm >= s->base - 10.) {
        double rel = s->base - shortterm + av_clipd(shortterm - s->base, -lra2, lra2);

        s->rel += s->alpha * (rel - s->rel);
    }
    s->gain_db   = FFMIN(s->target_i - s->base + s->rel, s->max_gain);
    if (!s->have_gain)
        prev = s->gain_db;
    s->have_gain = 1;

    /* A sudden loud passage takes the short-term window up to 3 s to show; loudnorm sees it coming
     * through its lookahead. Without one, the momentary loudness (400 ms) caps the gain at once, so
     * the output's momentary loudness stays within fast LU of the top of the range. */
    if (s->nb_in < s->hold_until && s->gain_db > prev)
        s->gain_db = prev;

    ceiling = s->target_i + lra2 + s->fast - momentary;
    if (momentary > -70. && s->gain_db > ceiling) {
        s->gain_db    = ceiling;
        s->hold_until = s->nb_in + (int64_t)(s->hold * inlink->sample_rate);
    }
    s->rel = s->gain_db - s->target_i + s->base;
}

static int filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext *ctx = inlink->dst;
    AVFilterLink *outlink = ctx->outputs[0];
    LoudLiveContext *s = ctx->priv;
    const int nch = inlink->ch_layout.nb_channels;
    const double *src = (const double *)in->data[0];
    AVFrame *out = in;
    double *dst;
    int n = 0;

    if (!av_frame_is_writable(in)) {
        out = ff_get_audio_buffer(outlink, in->nb_samples);
        if (!out) {
            av_frame_free(&in);
            return AVERROR(ENOMEM);
        }
        av_frame_copy_props(out, in);
    }
    dst = (double *)out->data[0];

    while (n < in->nb_samples) {
        int len = FFMIN(in->nb_samples - n, s->block - s->pos);

        ff_ebur128_add_frames_double(s->r128, src + n * nch, len);
        for (int i = 0; i < len; i++) {
            double g = s->from + (s->to - s->from) * (s->pos + i) / s->block;
            for (int c = 0; c < nch; c++)
                dst[(n + i) * nch + c] = src[(n + i) * nch + c] * g;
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

    if (out != in)
        av_frame_free(&in);
    return ff_filter_frame(outlink, out);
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

    s->block = inlink->sample_rate / 10;
    s->alpha = s->smooth > 0. ? 1. - exp(-0.1 / s->smooth) : 1.;
    s->from  = s->to = 1.;
    s->mem_size = lrint(s->memory * 10.);
    if (!(s->mem = av_calloc(s->mem_size, sizeof(*s->mem))))
        return AVERROR(ENOMEM);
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
