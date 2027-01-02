/*
 * ptvencoder — the input regulator (2.2 T-423)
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

/* 2.2 T-423 (owner design rule 2026-10-24, GOALS 6: transport problems are fixed in FRONT of the encoder). A udp:// input
 * given -regulate D is read here instead of by the demuxer: its TS packets go into one FIFO as they arrive and leave, to a
 * loopback port the input then reads, at their PCR time + D — burst-and-gap delivery (HLS repackaged over SRT/UDP) reaches
 * the encoder as a real-time stream. The open / reopen / reshape logic is unchanged: it reads the loopback URL.
 * Measured with the prototype (test-results/v210-pre7/t423/pcrpace.py): Fintech's 6 s bursts every 6 s, house_skew +6.8 s
 * and 411 repeats direct, 0 ms / 0 through D = 8 s.
 * - the first PCR anchors arrival + D; every packet leaves at anchor + (its PCR - the anchor's), packets without a PCR with
 *   the last PCR'd one;
 * - a PCR jump (backwards by 0.1 s or more, or forwards > 1 s: a source restart, a wrap, a loop) continues the schedule
 *   from the last scheduled time
 *   (the prototype took a fresh D at a file loop and stalled the encoder 8.5 s; the later of the two moved a bursty source
 *   later at every jump — Fintech's +2 s PCR jumps arrive early in their burst: 12 s held, 305 repeats); only after a
 *   real outage (the arrivals stopped for 1 s or more, or a reopen) does it take arrival + D again, as a gateway
 *   re-buffers to its latency — a jump while the data flowed keeps the schedule even when its time has passed (2.2
 *   T-443: a wandering PCR's packet + D added its wander to the hold); a forward jump that comes with an
 *   arrival stop of the same length is a hole (content lost in real time, T-437) and keeps the PCR schedule;
 * - more than D + 10 s held (a source faster than real time for long): the oldest go, logged;
 * - 2.2 T-439 (regulated by default, D 0.5 s): the schedule follows the source's delivery. Per 10 s, the packet that came
 *   earliest against its PCR should wait exactly D; the schedule runs -(its wait - D) / 30 s faster or slower (at most
 *   2 % faster, 1 % slower: T-567) — a de-jitter buffer, not a de-wander one. Measured on 30 min of 8 production sources (test-results/t439): their
 *   arrival against the PCR wanders up to 1 s over minutes (glo-3 origins; TOLLY after a PCR glitch delivered 3.7 s at
 *   1.0067x real time); anchored once, the hold took all of it as delay (0.5 -> 4.9 s), and a source drifting the other
 *   way would empty it for good. Packets later than D pass as they come (as unregulated), reported per minute;
 * - 2.2.7 T-567: the refill (the schedule running slower, the hold growing back after a hole) is capped at 1 %. At 2 %
 *   it outran the output's occupancy servo (then at most 1.5 % slower, ptvencoder_clock.c): the 0.5 % gap came out of the
 *   1 s frame queue, which ran dry ~75 s into a refill of a few seconds -> a repeated picture every ~7 s for the rest of
 *   it plus a false [PTV-SELFHEAL] (glo Otaku / Unique_TV / EPIC_MUSIC / REDE_GOSPEL with -regulate 8-11, 2026-12-07;
 *   key sync_late_6). 1 % keeps the gap inside that servo even with a source 0.5 % slow; a hole of N s now refills in
 *   ~N x 100 s. Draining (a source that delivered early) stays at 2 %;
 * - the FIFO grows as it fills (a 0.5 s hold of a 5 Mb/s source is ~250 datagrams), up to the D + 10 s cap;
 * - 2.2 T-441: a PCR that is no clock is not paced by — the input passes as it arrives (as unregulated), said once:
 *   - it runs ahead of the arrivals: the earliest packet waits more than D + max(1 s, D / 2), longer in three 2 s windows
 *     in a row (the servo at its limit and losing). One packager's sources (Lukentv: Heartland, Retro, Revn) stamp each 4 s
 *     segment with 5.8 s of PCR and step back 1.8 s at the next, their PTS / DTS exact (fixture-media/cap-heartland-t441):
 *     paced by that PCR the hold grew 1.8 s per segment (cor-3 pre10: 73 s in 3 min, the FIFO cap, 9905 of 14611 frames
 *     repeated). A hole or a jitter burst raises the wait once, then it falls;
 *   - it is too sparse: three times in 60 s the data flowed for more than 1 s with no PCR (Nothing But Sportz: one per
 *     8.3 s segment; the spec says 0.1 s). A burst's PCR jump (Fintech's +2 s) comes with PCR packets close together;
 * - 2.2 T-444: the switch is reversible. The schedule keeps running on the PCR while the input passes; 10 min without
 *   either sign (no 1 s PCR gap while the data flowed, no 2 s window whose earliest packet would wait more than
 *   D + max(1 s, D / 2)) and the input is regulated again: its current packet leaves now and the servo builds the hold
 *   up to D (at most 1 %, T-567; ~1 min for D 0.5 s) — no step. Permanent, a glitch switched for good (cor-3 pre11: Western Bound
 *   Port. on a PCR step, T-443; TruBLU on a third PCR gap inside 5 min of source damage, 7 such gaps in 3 h otherwise,
 *   never three in 60 s) and over months every channel would end unregulated; Heartland's and Sportz's PCR never
 *   look like a clock for 10 min, so they stay as they arrive.
 * - 2.3 T-630: a PCR that keeps time against the arrivals but wanders against the pictures is not paced by — paced by
 *   it, the hold re-imposes the wander on the pictures (ForwardOps: PCR vs arrival 2.1 s, the pictures vs arrival
 *   0.35 s; the timeline slipped 11-29 times in 30 min, 16-39 pictures repeated; the same bytes with the PCR rebuilt
 *   from the pictures: 0 and 0). Three clocks — the arrivals, the PCR, the video DTS: the odd one out is the faulty one.
 *   Per 2 s bin: whether they wander = the lowest DTS - PCR in the stream itself (each picture against a PCR of the
 *   last 0.2 s); which one wanders = the earliest PCR - arrival and the earliest DTS - arrival. Judged at every bin
 *   close over the last 2 min (from 30 s on), each as its 5th-95th percentile spread: the DTS - PCR spread above 1.2 s
 *   AND the PCR - arrival spread larger than the DTS - arrival spread at 5 closes in a row (10 s) = the PCR is the odd
 *   one (the DTS running over 1 s ahead of the PCR between measured pictures while the PCR ran under 0.5 s is a
 *   relabel: taken out of the measure, which goes on); from then on the schedule takes, in place of each PCR,
 *   the pictures' own timestamps (the latest video DTS) — what an ingest that rebuilds the PCR from the pictures
 *   delivers: arrival stalls are held through, holes and jumps classified as with the PCR. A source whose pictures are
 *   the odd one (a DTS step, a wandering DTS) stays on its PCR. The switch in and out is taken as a PCR jump (the
 *   schedule continues); at the switch in, the hold drops by how far the DTS - PCR now lags its window's 95th
 *   percentile (cc_retime; not again within 2 min on the same measure). Content mode is renewed while the DTS - PCR
 *   spread stays at 0.75 s or more and the PCR is still the worse clock; otherwise back on the PCR after 10 min — at
 *   once after 5 s without video timestamps, a video PID change or a reopen.
 *   T-441 decides first (an input its rules unregulate is not switched). PTV_NO_REG_CONTENTCLOCK=1: never switched (the
 *   2.3.0-pre11 behaviour). */

#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

#include "libavformat/avio.h"
#include "libavutil/avstring.h"
#include "libavutil/bprint.h"
#include "libavutil/common.h"
#include "libavutil/mathematics.h"
#include "libavutil/log.h"
#include "libavutil/mem.h"
#include "libavutil/time.h"

#include "ptvencoder.h"

#define REG_DGRAM 1316                              /* 7 TS packets, the source's own datagram size */
#define REG_SV_WIN   10000000                       /* T-439: the servo's window (us) */
#define REG_SV_TAU   30                             /* T-439: its time constant (s) */
#define REG_SV_MAX   20000                          /* T-439: its largest rate change (ppm) */
#define REG_SV_REFILL 10000                         /* T-567: its largest refill (ppm): below the 2 % the output's
                                                     * occupancy servo can slow (clock.c), so a refill never empties
                                                     * the 1 s frame queue behind it */
#define REG_CAP0     2048                           /* T-439: the FIFO's first size (datagrams) */
#define REG_RETRUST  600000000                      /* T-444: a clock again for this long (us) = regulated again */
#define REG_FE_BIN   2000000                        /* T-471: the rate measure's bin (us): its earliest packet */
#define REG_FE_NB    30                             /* T-471: bins in the fit (60 s) */
#define REG_FE_MIN   8                              /* T-471: bins before the measure is used (16 s) */
#define REG_FE_RMS   40000                          /* T-471: the fit's largest residual RMS (us) to be a measure */
#define REG_ADV_WIN  10                             /* 2.3 T-552: the -regulate advice reads the last 10 one-minute windows */
#define REG_ADV_CAP  12000000                       /* T-552: the largest D it advises (us) = the bank ceiling's default */
#define REG_CC_NB    60                             /* 2.3 T-630: bins judged (2 min of REG_FE_BIN) */
#define REG_CC_MIN   15                             /* T-630: bins before it judges (30 s) */
#define REG_CC_IN    1200000                        /* T-630: the DTS - PCR range that switches to the pictures' clock (us) */
#define REG_CC_OUT   750000                         /* T-630: below it for REG_CC_BACK = back on the PCR (us) */
#define REG_CC_BACK  600000000                      /* T-630 (us) */
#define REG_CC_CR    8                              /* T-630: credit episodes kept apart (more: the oldest two merge) */
#define REG_CC_RUN   5                              /* T-630: bin closes in a row (10 s) */

typedef struct RegItem {
    int64_t due;
    int64_t dts;                                    /* T-630: the latest video DTS at its arrival (unwrapped 90 kHz), or
                                                     * AV_NOPTS_VALUE */
    int64_t fx;                                     /* T-630: the input's flowing time at its arrival (us) */
    int     len;
    uint8_t data[REG_DGRAM];
} RegItem;

typedef struct Regulator {
    int             k;
    char           *src_url;
    int             port;
    int64_t         delay;
    pthread_t       rd, wr;
    int             rd_ok, wr_ok;
    pthread_mutex_t lock;
    pthread_cond_t  cond;
    RegItem        *ring;
    int             cap, cap_max, head, n;
    int64_t         dropped, drop_log_wc, jump_log_wc;
    /* the schedule (reader thread only) */
    int             pcr_pid;
    int64_t         anchor_t, acc, last_pcr, last_due;
    int64_t         last_pcr_wc;                    /* T-437: the previous PCR's arrival (wall) */
    int             pid_moved;                      /* T-439: the PCR just moved PID — its first step is no hole */
    int64_t         first_wc;                       /* the first packet before any PCR (wall), 0 = said / done */
    /* 2.2 T-436: [PTV-BURSTY] at the socket (reader thread only) — the demuxer reads the paced loopback and sees none */
    int64_t         by_last, by_win, by_max, held_min, held_max;
    int             by_cnt;
    int64_t         adv_max[REG_ADV_WIN];           /* T-552: each window's worst stall, a ring */
    int             adv_cnt[REG_ADV_WIN], adv_i, adv_n;
    /* 2.2 T-439: the drift servo + the late-packet report (reader thread only) */
    int64_t         sv_win, sv_max, sv_rho, sv_frac;
    int64_t         lt_win, lt_worst;
    int             lt_cnt, lt_n;
    /* 2.2 T-441: is the PCR a clock (reader thread only) */
    int             untrusted;
    int64_t         tr_win, tr_max, tr_prev, sp_win, rd_last, stop_max;
    int64_t         bad_wc;                         /* T-444: while untrusted, the last sign that its PCR is no clock */
    int64_t         retrust;                        /* T-444: REG_RETRUST (PTV_TEST_REG_RETRUST: TEST-ONLY, s) */
    int             tr_cnt, sp_cnt;
    /* 2.2.1 T-471: the source's clock rate measured on its PCR (reader thread; published for the house clock) */
    int64_t         sv_p;                           /* the servo's phase term (ppm); sv_rho = sv_p - fe_ppm */
    int64_t         fe_y, fe_bin_t, fe_bin_min, fe_bin_x, fe_ppm;
    int64_t         fe_x[REG_FE_NB], fe_o[REG_FE_NB];
    int             fe_on, fe_bin_has, fe_n, fe_head, fe_ok;
    _Atomic int     seen;                           /* 2.4.1 T-506: data has arrived */
    _Atomic int64_t media_wc;                       /* 2.4.3 T-746: when the newest start of a PES / scrambled packet arrived */
    _Atomic int64_t fe_ppm_pub;                     /* + = the source's clock runs fast */
    _Atomic int     fe_ok_pub;
    _Atomic int64_t fe_se_pub, fe_pub_wc;           /* rc8: the slope's standard error (ppm); when last published */
    /* 2.3 T-630: does the PCR follow the pictures (reader thread only) */
    int             cc_off, cc_on, cc_jump, cc_pend, cc_exit, cc_cnt, cc_vpid, cc_n, cc_head, cc_pa_has, cc_da_has, cc_dts_has;
    int64_t         cc_pcr_u, cc_last_pcr, cc_last_wc, cc_dts_u, cc_dts_wc, cc_bin_t, cc_pa, cc_da, cc_good, cc_back;
    int64_t         cc_fed, cc_fed_wc;              /* the DTS the schedule took last (content mode) + when it was seen */
    int64_t         cc_obs_wc, cc_obs_stop, cc_stop_pend, cc_flow;   /* the content's own hole evidence: when the
                                                     * newest DTS was seen, the longest arrival stop before it (since the
                                                     * one fed), the longest since it; flowing arrival time since it */
    int64_t         cc_gap, cc_stop, cc_dt;         /* that evidence for the schedule's step (reg_schedule): arrival
                                                     * gap, longest stop, the whole step it covers (90 kHz) */
    int             cc_evid;                        /* this step carries the content's evidence (a new timestamp) */
    int             cc_direct;                      /* this step is the continuation's: applied as it is */
    int64_t         cc_cont;                        /* the continuation fed while the video timestamps stand (90 kHz) */
    int64_t         cc_prev_pcr;                    /* the PCR before the newest one (a forced exit re-bases on it) */
    int64_t         cc_charged_wc;                  /* when the hold was last cut at a switch in */
    int64_t         cc_fx, cc_obs_fx, cc_fed_fx;    /* the input's flowing time (us; read steps < 1 s): now, at the
                                                     * newest DTS, at the DTS fed */
    int64_t         cc_ph, cc_obs_ph, cc_fed_ph, cc_ph_cur;   /* holes the PCR's own steps confirmed (us, a running
                                                     * total): now, at the newest DTS's arrival, at the DTS fed's (what
                                                     * its evidence covers), the newest PCR's part — the rest is settled at
                                                     * a forced exit */
    int64_t         cc_cr[REG_CC_CR], cc_cr_wc[REG_CC_CR];   /* round 12 (Codex): the credit per episode (us), oldest
                                                     * first: spent first, each expiring 60 s after its own episode */
    int             cc_cr_n;
    int64_t         cc_credit, cc_cu, cc_cumax;   /* a continuation the pictures came back behind (us):
                                                     * paid by their net catch-up beyond its best so far (content minus
                                                     * arrivals since then), for 60 s at most */
    int             cc_pjump, cc_pts_only, cc_dts_pts;   /* the PCR jumped across a stop (>= 1 s) and the content step
                                                     * after it is not taken yet (a splice: no catch-up, Codex round
                                                     * 11b-d); this PES's timestamp is a PTS (no DTS); the newest
                                                     * accepted one was */
    int64_t         cc_pjump_wc, cc_resume_wc;      /* the first arrival after that stop; the first after the newest
                                                     * stop >= 1 s */
    int             cc_charged;                     /* the window's phase was taken off the hold at a switch in: a
                                                     * switch back in on the same window (after a forced exit) re-times
                                                     * without a second cut */
    int64_t         cc_x[REG_CC_NB], cc_pab[REG_CC_NB], cc_dab[REG_CC_NB];
    double          cc_lg[3];                       /* the switch line's PCR / pictures vs arrival ranges and span (s) */
    int64_t         cc_pend_wc;                     /* when the pending decision was taken (round 12) */
    int64_t         cc_qa, cc_qab[REG_CC_NB];      /* round 12 redesign: the pictures' DTS - PCR in the stream itself
                                                     * (arrival-free), per bin its lowest */
    int             cc_qa_has;
    int64_t         cc_doff;                        /* the relabel steps taken out of the measure (us): the pictures'
                                                     * DTS is measured less them (Codex merged review) */
    int64_t         cc_rl_dts, cc_rl_pcr;           /* the newest measured picture's DTS and its PCR (90 kHz, unwrapped) */
    int             cc_rl_has;
    int64_t         cc_q_last, cc_q_dts, cc_qhi, cc_qbin;   /* the newest in-stream DTS - PCR sample (the phase now)
                                                     * and its DTS; at a decision: the window's 95th percentile and the
                                                     * last bin's lowest — the cut is taken at the switch (Codex) */
    int             cc_reo_has;                     /* round 12 (Codex): the last PCR before a reopen, the exit's re-base */
    int64_t         cc_reo_pcr;
} Regulator;

static Regulator  *regs[PTV_MAX_INPUT];
static _Atomic int reg_stop;
static _Atomic int reg_unreg;                       /* T-444: inputs passing as they arrive now (the status line) */

static int reg_interrupt(void *opaque)
{
    (void)opaque;
    return atomic_load_explicit(&reg_stop, memory_order_relaxed);
}

/* 2.3 T-552 (owner 2026-12-04): the burst buffer is per channel opt-in, like a pre-buffer — the log says when a channel
 * needs it, every minute while it does. A pattern = >= 3 stalls of >= 1.5 s in the last 10 minutes (one source dropout is
 * no pattern); advised D = 1.5 x the worst of them, to the nearest second, capped; said while D < 1.2 x the worst (the gap between
 * the two keeps the line from coming back once the advice is taken). An input whose PCR is no clock is not paced by any
 * D — its own line says so. Called at each window close. */
static void reg_advise(Regulator *r)
{
    int64_t w = 0, need;
    int i, n = 0;
    r->adv_cnt[r->adv_i] = r->by_cnt;
    r->adv_max[r->adv_i] = r->by_max;
    r->adv_i = (r->adv_i + 1) % REG_ADV_WIN;
    r->adv_n = FFMIN(r->adv_n + 1, REG_ADV_WIN);
    for (i = 0; i < REG_ADV_WIN; i++) {
        n += r->adv_cnt[i];
        w  = FFMAX(w, r->adv_max[i]);
    }
    if (r->untrusted || n < 3 || r->delay * 5 >= w * 6)
        return;
    need = FFMIN((w * 3 / 2 + 500000) / 1000000 * 1000000, REG_ADV_CAP);   /* nearest second: 1.5 x is the margin */
    if (need <= r->delay)                           /* the cap reached: D already holds the most it advises */
        return;
    av_log(NULL, AV_LOG_WARNING, "[PTV-BURSTY] in%d bursty source: %d stalls >=1.5s in the last %d min (worst %.1fs), "
           "longer than the hold (D %.1f s) — set -regulate %llds in the channel config (fixed delay +%.1f s)%s\n",
           r->k, n, r->adv_n, w / 1e6, r->delay / 1e6, (long long)(need / 1000000), (need - r->delay) / 1e6,
           need == REG_ADV_CAP && w * 3 / 2 > REG_ADV_CAP ? "; the worst stall is longer than this can hide" : "");
}

/* 2.2 T-436: the arrival-stall report of an unregulated input ([PTV-BURSTY], ptvencoder_demux.c), measured where the
 * source arrives — a regulated input's demuxer reads the paced loopback, so its own report goes quiet exactly on the
 * channels that burst. Per 60 s window with a >= 1.5 s stall: the count, the worst, and how much the FIFO held (its
 * lowest near 0 = D barely covers the gaps). A reopen (outage) restarts the measure, as the demuxer's excludes outages. */
static void reg_bursty(Regulator *r, int64_t now)
{
    int64_t held;
    if (r->last_due == AV_NOPTS_VALUE)              /* no schedule yet (before the first PCR) */
        return;
    held = r->untrusted ? 0 : r->last_due - now;
    if (r->by_last && now - r->by_last >= 1500000) {
        r->by_cnt++;
        r->by_max = FFMAX(r->by_max, now - r->by_last);
    }
    r->by_last = now;
    if (!r->by_win) {
        r->by_win   = now;
        r->held_min = r->held_max = held;
    }
    r->held_min = FFMIN(r->held_min, held);
    r->held_max = FFMAX(r->held_max, held);
    if (now - r->by_win >= 60000000) {
        if (r->by_cnt > 0 && r->untrusted)
            av_log(NULL, AV_LOG_INFO, "[PTV-BURSTY] in%d %d stall%s >=1.5s in the last 60s (worst %.1fs) at the input — "
                   "not regulated (its PCR is no clock)\n", r->k, r->by_cnt, r->by_cnt == 1 ? "" : "s", r->by_max / 1e6);
        else if (r->by_cnt > 0)
            av_log(NULL, AV_LOG_INFO, "[PTV-BURSTY] in%d %d stall%s >=1.5s in the last 60s (worst %.1fs) at the input — "
                   "regulated: %.1f to %.1f s held (D %.1f s)%s\n", r->k, r->by_cnt, r->by_cnt == 1 ? "" : "s",
                   r->by_max / 1e6, FFMAX(r->held_min, 0) / 1e6, FFMAX(r->held_max, 0) / 1e6, r->delay / 1e6,
                   r->held_min < 0 ? ", the hold ran dry in the stall" : "");   /* T-486: was "-9.5-0.5 s held" */
        reg_advise(r);                              /* T-552: every window, quiet ones too (the ring ages) */
        r->by_win = now;
        r->by_cnt = 0;
        r->by_max = 0;
        r->held_min = r->held_max = held;
    }
}

/* the packet's 33-bit PCR base when it carries one on the regulated PID, else -1. 2.2 T-439: a PID that carries a PCR
 * after the regulated one has carried none for 1 s takes over (the provider moved the PCR with its video:
 * sync_vpidmove_30, 0x100 -> 0x1e1 — the schedule stopped and the input ran unregulated from the move on) */
/* 2.3.0-pre6 T-589: the last holes the regulator measured, as the wall-time window their missing content PLAYS in
 * (the release timeline: the hole's schedule, not its arrival). The output's cushion trigger asks whether a frame_q
 * starvation lay in one: lost content played at its moment, no late delivery a deeper cushion could absorb. */
static pthread_mutex_t hole_lock = PTHREAD_MUTEX_INITIALIZER;
#define HOLE_RING 64                                /* a new hole replaces the one that played out first: 64 holes >= 0.6 s
                                                     * apart outlive a hold of 35 s + the 3 s verdict */
static int64_t         hole_s[HOLE_RING], hole_e[HOLE_RING];

static void hole_note(int64_t s, int64_t e)
{
    int i, k = 0;
    pthread_mutex_lock(&hole_lock);
    for (i = 1; i < HOLE_RING; i++)
        if (hole_e[i] < hole_e[k])
            k = i;
    hole_s[k] = s;
    hole_e[k] = e;
    pthread_mutex_unlock(&hole_lock);
}

int ptv_reg_hole_overlaps(int64_t s, int64_t e)
{
    int i, hit = 0;
    pthread_mutex_lock(&hole_lock);
    for (i = 0; i < HOLE_RING; i++)                 /* the queue empties inside the window (after the pictures already
                                                     * decoded have played) and refills just after it closes. An episode
                                                     * starting up to 1 s after the window still belongs to it (paced
                                                     * backlog + decoded pictures can carry a short hole past its end):
                                                     * wrongly exempting a stall right after a hole only delays a GROW to
                                                     * the next episode, wrongly counting a hole adds delay for 6 h */
        if (hole_e[i] && s <= hole_e[i] + 1000000 && e >= hole_s[i])
            hit = 1;
    pthread_mutex_unlock(&hole_lock);
    return hit;
}

/* T-746: a packet of a scrambled stream, or the start of a PES (also one split after its first bytes) */
static int ts_media(const uint8_t *p)
{
    int o = 4 + (p[3] & 0x20 ? p[4] + 1 : 0);
    if ((p[1] & 0x1f) == 0x1f && p[2] == 0xff || !(p[3] & 0x10))
        return 0;
    return p[3] & 0xc0 || p[1] & 0x40 && (o > 185 || !p[o] && !p[o + 1] && p[o + 2] == 1);
}

static int64_t ts_pcr(Regulator *r, const uint8_t *p, int64_t now)
{
    int pid = ((p[1] & 0x1f) << 8) | p[2];
    if (!(p[3] & 0x20) || p[4] < 7 || !(p[5] & 0x10))
        return -1;
    if (r->pcr_pid < 0)
        r->pcr_pid = pid;
    if (pid != r->pcr_pid && r->last_pcr_wc && now - r->last_pcr_wc >= 1000000) {
        av_log(NULL, AV_LOG_INFO, "[PTV-REG] in%d PCR moved: pid 0x%x -> 0x%x (none on 0x%x for %.1f s)\n",
               r->k, r->pcr_pid, pid, r->pcr_pid, (now - r->last_pcr_wc) / 1e6);
        r->pcr_pid   = pid;
        r->pid_moved = 1;
    }
    if (pid != r->pcr_pid)
        return -1;
    return ((int64_t)p[6] << 25) | (p[7] << 17) | (p[8] << 9) | (p[9] << 1) | (p[10] >> 7);
}

/* 2.2.1 T-471 (owner 2026-11-15: a faster clock lock, the professional way = one PCR-locked recovery in front): the source
 * clock's rate against ours, measured on its PCR. Delivery only ever DELAYS a packet, so per 2 s bin the packet that came
 * earliest against its PCR (min of arrival - PCR) is the clock without the jitter; a least-squares line through the last
 * 16-60 s of those minima is the rate (+ = the source runs fast). It is a measurement of arrivals against the PCR alone —
 * the schedule does not enter it, so the servo cannot chase itself. Not a measure while the minima scatter (RMS > 40 ms:
 * burst delivery, a wandering PCR). The schedule takes it as its rate (feed-forward: the hold stays D instead of the
 * phase term's 30 s x offset), the house clock follows it at once ([PTV-CLOCK]); the old way measured video DTS in 3 s
 * windows (60 s to lock, 2 min pinned before following: a 1.9 % fast source held +2.2 s for minutes, t471f) */
static void fe_reset(Regulator *r)
{
    r->fe_on = r->fe_bin_has = r->fe_n = r->fe_head = 0;
    r->fe_y = 0;
}

static void fe_fit(Regulator *r)
{
    double sx = 0, so = 0, sxx = 0, sxo = 0, b, a, rss = 0, x0 = (double)r->fe_x[(r->fe_head - r->fe_n + REG_FE_NB) % REG_FE_NB];
    int i, n = r->fe_n;
    for (i = 0; i < n; i++) {
        int j = (r->fe_head - n + i + REG_FE_NB) % REG_FE_NB;
        double x = r->fe_x[j] - x0, o = r->fe_o[j];
        sx += x; so += o; sxx += x * x; sxo += x * o;
    }
    if (n < REG_FE_MIN || sxx * n - sx * sx <= 0)
        return;
    b = (n * sxo - sx * so) / (n * sxx - sx * sx);  /* d(arrival - PCR) / d(arrival) = 1 - the source's rate */
    a = (so - b * sx) / n;
    for (i = 0; i < n; i++) {
        int j = (r->fe_head - n + i + REG_FE_NB) % REG_FE_NB;
        double e = r->fe_o[j] - (a + b * (r->fe_x[j] - x0));
        rss += e * e;
    }
    r->fe_ok  = sqrt(rss / n) <= REG_FE_RMS;
    if (r->fe_ok)
        r->fe_ppm = av_clip64(llrint(-b * 1e6), -REG_SV_MAX, REG_SV_MAX);
    /* rc8 (rc7 review): the slope's standard error — the house arms a follow only when the rate clears its threshold
     * by 2 SE (a 30-40 ms scatter or one late bin read > 5000 ppm on 8 bins in 3-8 % of fits) */
    atomic_store_explicit(&r->fe_se_pub, n > 2 ? llrint(sqrt(rss / (n - 2)) / sqrt(sxx - sx * sx / n) * 1e6) : INT64_MAX / 4,
                          memory_order_relaxed);
    atomic_store_explicit(&r->fe_ppm_pub, r->fe_ppm, memory_order_relaxed);
    atomic_store_explicit(&r->fe_ok_pub, r->fe_ok, memory_order_relaxed);
    atomic_store_explicit(&r->fe_pub_wc, av_gettime_relative(), memory_order_relaxed);
}

/* one PCR packet on a continuous PCR (dus = its PCR step in us, 0 for the first) */
static void fe_feed(Regulator *r, int64_t dus, int64_t now)
{
    int64_t o;
    if (!r->fe_on) {
        r->fe_on = 1;
        r->fe_y  = 0;
    } else
        r->fe_y += dus;
    o = now - r->fe_y;
    if (!r->fe_bin_has || o < r->fe_bin_min) {
        if (!r->fe_bin_has)
            r->fe_bin_t = now;
        r->fe_bin_has = 1;
        r->fe_bin_min = o;
        r->fe_bin_x   = now;
    }
    if (now - r->fe_bin_t >= REG_FE_BIN) {
        r->fe_x[r->fe_head] = r->fe_bin_x;
        r->fe_o[r->fe_head] = r->fe_bin_min;
        r->fe_head = (r->fe_head + 1) % REG_FE_NB;
        r->fe_n    = FFMIN(r->fe_n + 1, REG_FE_NB);
        r->fe_bin_has = 0;
        fe_fit(r);
        r->sv_rho = getenv("PTV_TEST_REG_NOSERVO") ? 0 :
                    av_clip64(r->sv_p - (r->fe_ok ? r->fe_ppm : 0), -REG_SV_MAX, REG_SV_MAX);
    }
}

int ptv_regulate_seen(int k)
{
    Regulator *r = k >= 0 && k < PTV_MAX_INPUT ? regs[k] : NULL;
    return r && atomic_load_explicit(&r->seen, memory_order_relaxed);
}

/* 2.4.3 T-746: has picture, sound or any other PES arrived since `since`? 1 without a regulator: not known. Scrambled packets
 * count: their headers cannot be read. What else a source sends are its tables */
int ptv_regulate_media(int k, int64_t since)
{
    Regulator *r = k >= 0 && k < PTV_MAX_INPUT ? regs[k] : NULL;
    return !r || atomic_load_explicit(&r->media_wc, memory_order_relaxed) >= since;
}

int ptv_regulated(int k)
{
    return k >= 0 && k < PTV_MAX_INPUT && regs[k];   /* set before transcode() starts, freed after it returns */
}

int ptv_regulate_rate(int k, int64_t *ppm, int64_t *se)
{
    Regulator *r = k >= 0 && k < PTV_MAX_INPUT ? regs[k] : NULL;
    if (!r || !atomic_load_explicit(&r->fe_ok_pub, memory_order_relaxed) ||   /* rc8: a measure 30 s old is no measure */
        av_gettime_relative() - atomic_load_explicit(&r->fe_pub_wc, memory_order_relaxed) > 30000000)
        return 0;
    *ppm = atomic_load_explicit(&r->fe_ppm_pub, memory_order_relaxed);
    if (se)
        *se = atomic_load_explicit(&r->fe_se_pub, memory_order_relaxed);
    return 1;
}

/* 2.3 T-630 */
static void cc_reset(Regulator *r)                  /* a new PCR line / video PID / a reopen: the measure starts again */
{
    r->cc_n = r->cc_head = r->cc_cnt = r->cc_pa_has = r->cc_da_has = r->cc_qa_has = 0;
    r->cc_bin_t = 0;
    r->cc_pend  = 0;                                /* a decision on the old evidence is no decision */
    r->cc_charged = 0;                              /* a new window: its own phase */
    r->cc_doff  = 0;
}

static void cc_spread(Regulator *r, int64_t cus)
{
    int i;
    pthread_mutex_lock(&r->lock);
    for (i = 0; i < r->n; i++) {
        RegItem *it = &r->ring[(r->head + i) % r->cap];
        if (it->fx > r->cc_fed_fx)
            it->due += FFMIN(it->fx - r->cc_fed_fx, cus);
    }
    pthread_cond_signal(&r->cond);
    pthread_mutex_unlock(&r->lock);
}

static void cc_cr_clear(Regulator *r)
{
    r->cc_cr_n   = 0;
    r->cc_credit = 0;
}

static int cc_owed(Regulator *r, int64_t now)       /* a credit still owed (each episode's part 60 s after it) */
{
    int i, k = 0;
    r->cc_credit = 0;
    for (i = 0; i < r->cc_cr_n; i++)
        if (r->cc_cr[i] > 0 && now - r->cc_cr_wc[i] <= 60000000) {   /* past it: a new phase by now (the servo takes the
                                                     * rest) */
            r->cc_cr[k]    = r->cc_cr[i];
            r->cc_cr_wc[k] = r->cc_cr_wc[i];
            r->cc_credit  += r->cc_cr[k++];
        }
    r->cc_cr_n = k;
    return r->cc_credit > 0;
}

/* a continuation the pictures came back behind by us: owed, beside a credit still owed (a second episode replacing it
 * paid the first one's catch-up again from the hold, Codex round 12); each episode keeps its own deadline */
static void cc_owe(Regulator *r, int64_t us, int64_t now)
{
    cc_owed(r, now);
    if (r->cc_cr_n == REG_CC_CR) {                  /* the oldest two merge, on the older one's deadline (never owed
                                                     * past 60 s, Codex 12d) */
        int i;
        r->cc_cr[1]   += r->cc_cr[0];
        r->cc_cr_wc[1] = r->cc_cr_wc[0];
        for (i = 0; i < REG_CC_CR - 1; i++) {
            r->cc_cr[i]    = r->cc_cr[i + 1];
            r->cc_cr_wc[i] = r->cc_cr_wc[i + 1];
        }
        r->cc_cr_n--;
    }
    r->cc_cr[r->cc_cr_n]    = us;
    r->cc_cr_wc[r->cc_cr_n] = now;
    r->cc_cr_n++;
    r->cc_credit += us;
    r->cc_cu      = r->cc_cumax = 0;
}

/* T-630: what the late pictures' net catch-up beyond its best so far pays of their credit (us) — a content step of
 * step us over gap us of arrivals (arrival jitter nets out, spends nothing); a tracked real-time step counts with its
 * whole step, as any other (Codex round 11) */
static int64_t cc_spend(Regulator *r, int64_t step, int64_t gap, int64_t now)
{
    int64_t x = 0;
    if (cc_owed(r, now)) {
        r->cc_cu += step - gap;
        if (r->cc_cu > r->cc_cumax) {
            int64_t y;
            int i;
            x = y = FFMIN(r->cc_credit, r->cc_cu - r->cc_cumax);
            r->cc_cumax   = r->cc_cu;
            r->cc_credit -= x;
            for (i = 0; i < r->cc_cr_n && y > 0; i++) {   /* the earliest owed is paid first */
                int64_t z = FFMIN(r->cc_cr[i], y);
                r->cc_cr[i] -= z;
                y           -= z;
            }
        }
    }
    return x;
}

/* the switch re-times what is held (its content arrived while the PCR still paced it) by the new clock: each datagram at
 * now + H less how far its pictures' DTS lies before the current one — the content's own spacing (a stall the PCR had
 * already smoothed stays smoothed). The output's timeline took its delay while the PCR paced the pictures, so the new
 * schedule puts them as early against their DTS as the earliest of the window: H = the current hold less back (how far
 * the pictures now sit behind their earliest place against the PCR, i.e. the DTS - PCR below its window maximum). No
 * datagram leaves later than the PCR had it, none before now, none after the one behind it. The
 * hold drops by up to back, and that much held content leaves at once (earlier content: the output queues absorb it).
 * The 4 min ForwardOps replay: the switch at 80 s with 9 s held slipped the timeline 3 times on content that had
 * arrived before it. The schedule continues from H; the servo refills the rest of D at most 1 % slow (T-567). Returns
 * H. */
static int64_t cc_retime(Regulator *r, int64_t now, int64_t back)
{
    int64_t h = FFMAX(r->last_due - now - FFMAX(back, 0), 0), pdts = r->cc_dts_u, pdue = r->last_due;   /* (from the
                                                     * newest timestamp, not yet in the ring: a jump on the packet that
                                                     * switches, Codex round 12b) */
    int i, i0 = 0;
    pthread_mutex_lock(&r->lock);
    if (r->last_due == AV_NOPTS_VALUE)
        pdts = AV_NOPTS_VALUE;
    for (i = r->n - 1; i >= 0; i--) {               /* round 12 (Codex): only back to a forward DTS jump (its pictures
                                                     * a second or more further apart than their schedule): what is held
                                                     * before it keeps its schedule — re-timed against the DTS after the
                                                     * jump it left that much early at once, then a gap */
        RegItem *it = &r->ring[(r->head + i) % r->cap];
        if (it->dts == AV_NOPTS_VALUE)
            continue;
        if (pdts != AV_NOPTS_VALUE && av_rescale(pdts - it->dts, 1000000, 90000) > pdue - it->due + 1000000) {
            i0 = i + 1;
            break;
        }
        pdts = it->dts;
        pdue = it->due;
    }
    for (i = i0; i < r->n; i++) {
        RegItem *it = &r->ring[(r->head + i) % r->cap];
        if (it->dts != AV_NOPTS_VALUE)
            it->due = FFMIN(it->due, FFMAX(now + h - av_rescale(FFMAX(r->cc_dts_u - it->dts, 0), 1000000, 90000), now));
    }
    for (i = r->n - 2; i >= 0; i--) {               /* never after the one behind it (a DTS step back, no DTS) */
        RegItem *a = &r->ring[(r->head + i) % r->cap], *b = &r->ring[(r->head + i + 1) % r->cap];
        a->due = FFMIN(a->due, b->due);
    }
    if (r->n)                                       /* nor the schedule before what is still held: with nothing held after
                                                     * a jump (one on the switching packet) the next packets would queue
                                                     * behind it and leave at once (Codex round 12c) */
        h = FFMAX(h, r->ring[(r->head + r->n - 1) % r->cap].due - now);
    pthread_cond_signal(&r->cond);
    pthread_mutex_unlock(&r->lock);
    r->last_due = now + h;                          /* the jump continues the schedule from here */
    return h;
}

/* the spread of a window's per-bin values: 5th to 95th percentile (round 12 redesign, robust statistics instead of event
 * rules: a stall, a backlog drain or a hole spoils a few bins, which fall outside it — no stop is detected or classified;
 * at least the lowest and the highest bin are left out) */
static int64_t cc_spread_of(const int64_t *v, int n, int64_t *hi)
{
    int64_t a[REG_CC_NB], t;
    int i, j, k = FFMAX(n * 5 / 100, 1);           /* (at least one each end: one bin never decides) */
    for (i = 0; i < n; i++) {                       /* insertion sort: 60 values every 2 s */
        t = v[i];
        for (j = i; j > 0 && a[j - 1] > t; j--)
            a[j] = a[j - 1];
        a[j] = t;
    }
    if (hi)
        *hi = a[n - 1 - k];
    return a[n - 1 - k] - a[k];
}

/* a bin closes: kept if it saw both clocks; then judged — only on a fresh pair (a bin without the pictures or the PCR
 * moves no decision and interrupts the 10 min back to the PCR); a bin older than the window no longer counts. A decision
 * is applied at the next PCR (cc_apply), after the datagram being built has been queued.
 * Round 12 redesign (owner 2026-12-19: one design, as a professional encoder): WHETHER the PCR and the pictures wander
 * against each other is measured in the stream itself (the video DTS - the PCR, arrival-free: no stall, drain or jitter
 * can move it); WHICH clock wanders is judged against the arrivals by each bin's earliest packet (the servo's de-jitter
 * estimator: late packets never count). Each spread is the window's 5th-95th percentile */
static void cc_close(Regulator *r, int64_t now)
{
    int64_t P[REG_CC_NB], D[REG_CC_NB], Q[REG_CC_NB], pr, dr, qr, qhi, x0;
    int i, n, fresh = r->cc_pa_has && r->cc_da_has && r->cc_qa_has, gap = now - r->cc_bin_t > 2 * REG_FE_BIN;
    if (fresh) {
        r->cc_x[r->cc_head]   = r->cc_bin_t;
        r->cc_pab[r->cc_head] = r->cc_pa;
        r->cc_dab[r->cc_head] = r->cc_da;
        r->cc_qab[r->cc_head] = r->cc_qa;
        r->cc_head = (r->cc_head + 1) % REG_CC_NB;
        r->cc_n    = FFMIN(r->cc_n + 1, REG_CC_NB);
    }
    r->cc_pa_has = r->cc_da_has = r->cc_qa_has = 0;
    r->cc_bin_t  = now;
    while (r->cc_n && now - r->cc_x[(r->cc_head - r->cc_n + REG_CC_NB) % REG_CC_NB] > (REG_CC_NB + 5) * REG_FE_BIN)
        r->cc_n--;
    if (r->cc_off)
        return;
    n = r->cc_n;
    if (!fresh || gap || n < REG_CC_MIN) {          /* a bin without both measures, or a silence before it: the run */
        r->cc_cnt  = 0;                             /* starts again, and back on the PCR only after 10 min MEASURED */
        r->cc_good = now;
        r->cc_pend = 0;
        return;
    }
    x0 = r->cc_x[(r->cc_head - n + REG_CC_NB) % REG_CC_NB];
    for (i = 0; i < n; i++) {
        int j = (r->cc_head - n + i + REG_CC_NB) % REG_CC_NB;
        P[i] = r->cc_pab[j];
        D[i] = r->cc_dab[j];
        Q[i] = r->cc_qab[j];
    }
    pr = cc_spread_of(P, n, NULL);
    dr = cc_spread_of(D, n, NULL);
    qr = cc_spread_of(Q, n, &qhi);
    if (!r->cc_on) {
        r->cc_cnt = !r->untrusted && qr > REG_CC_IN && pr > dr ? r->cc_cnt + 1 : 0;
        if (r->cc_cnt >= REG_CC_RUN) {
            r->cc_pend    = 1;
            r->cc_pend_wc = now;
            r->cc_qhi     = qhi;
            r->cc_qbin    = r->cc_qab[(r->cc_head - 1 + REG_CC_NB) % REG_CC_NB];
            r->cc_lg[0]   = pr / 1e6;
            r->cc_lg[1]   = dr / 1e6;
            r->cc_lg[2]   = (now - x0) / 1e6;
        }
        return;
    }
    if (qr >= REG_CC_OUT && pr > dr)                /* still wandering, and the PCR the worse clock (round 12, Fable: a
                                                     * PCR keeping time as well as the pictures goes back to it after
                                                     * 10 min, however far the pictures swing) */
        r->cc_good = now;
    else if (now - r->cc_good >= REG_CC_BACK) {
        r->cc_pend    = -1;
        r->cc_pend_wc = now;
    }
}

static void cc_tick(Regulator *r, int64_t now)
{
    if (!r->cc_bin_t)
        r->cc_bin_t = now;
    else if (now - r->cc_bin_t >= REG_FE_BIN)
        cc_close(r, now);
}

/* every PCR on the regulated PID (its real value, whatever the schedule takes). A jump is classified before the bin
 * closes: the measure starts again without judging the bin the jump fell in */
static void cc_pcr(Regulator *r, int64_t pcr, int64_t now)
{
    int64_t o;
    if (r->cc_last_wc) {
        int64_t d = pcr - r->cc_last_pcr, dus;
        if (d < -(1LL << 32))
            d += 1LL << 33;
        else if (d > 1LL << 32)
            d -= 1LL << 33;
        dus = av_rescale(d, 1000000, 90000);
        if ((d < -9000 || d > 90000) &&             /* a jump (reg_schedule's rule), not a hole */
            !(d > 90000 && FFABS(now - r->cc_last_wc - dus) <= FFMAX(500000, dus / 4))) {
            cc_reset(r);
            if (r->stop_max >= 1000000 && r->stop_max < INT64_MAX / 4) {   /* across a stop: a splice there */
                r->cc_pjump    = 1;
                r->cc_pjump_wc = r->cc_resume_wc;   /* a timestamp seen from there on is the splice's own */
            }
        }
        r->cc_ph_cur = 0;
        if (r->cc_on && r->stop_max >= 1000000 && r->stop_max < INT64_MAX / 4 && d > 90000 &&
            FFABS(now - r->cc_last_wc - dus) <= FFMAX(500000, dus / 4) &&
            r->stop_max >= dus - FFMAX(500000, dus / 4)) {
            r->cc_ph_cur = dus;                     /* the PCR's hole rule (T-437) on its own step */
            r->cc_ph    += dus;
            if (r->cc_dts_has && r->cc_stop_pend < 1000000) {   /* the newest timestamp came AFTER this stop (no stop
                                                     * since it): its evidence covers this hole — counted in its
                                                     * snapshot (else a forced exit charges the hole a second
                                                     * time) */
                r->cc_obs_ph += dus;                /* (not yet fed: none after a stop is, before its PCR) */
            }
        }
        r->cc_pcr_u += d;
        r->cc_prev_pcr = r->cc_last_pcr;
    } else {
        r->cc_pcr_u    = pcr;
        r->cc_prev_pcr = pcr;
        r->cc_rl_has   = 0;                         /* a new PCR base: no relabel measured across it */
    }
    r->cc_last_pcr = pcr;
    r->cc_last_wc  = now;
    cc_tick(r, now);
    o = av_rescale(r->cc_pcr_u, 1000000, 90000) - now;
    if (!r->cc_pa_has || o > r->cc_pa) {           /* the bin's earliest packet (round 12 redesign) */
        r->cc_pa     = o;
        r->cc_pa_has = 1;
    }
}

/* a video PES start: its DTS (its PTS when it has none), unwrapped next to the PCR */
static void cc_pes(Regulator *r, const uint8_t *p, int64_t now)
{
    int pid = ((p[1] & 0x1f) << 8) | p[2], o = 4, f;
    int64_t t, q;
    if (!(p[1] & 0x40) || !(p[3] & 0x10))
        return;
    if (p[3] & 0x20)
        o += 1 + p[4];
    if (o + 14 > 188 || p[o] || p[o + 1] || p[o + 2] != 1 || (p[o + 3] & 0xf0) != 0xe0)
        return;
    if (pid != r->cc_vpid) {                        /* the first video PID; another once it has had none for 5 s */
        if (r->cc_vpid >= 0 && now - r->cc_dts_wc < 5000000)
            return;
        r->cc_vpid = pid;
        cc_reset(r);
        if (r->cc_on && r->cc_exit != 3)            /* another video: its timestamps are not the paced ones (an */
            r->cc_exit = 1;                         /* exit no reset cancels; a reopen's outage rule comes first) */
    }
    f = p[o + 7] & 0xc0;
    r->cc_pts_only = f == 0x80;                     /* a PTS for DTS: B-frames may reorder it (a back step of a few
                                                     * frames is no new line there) */
    if (f == 0xc0 && o + 19 <= 188 && p[o + 8] >= 10)
        o += 14;
    else if (f == 0x80 && p[o + 8] >= 5)
        o += 9;
    else                                            /* no timestamp, or not all of it in this packet */
        return;
    if (!(p[o] & 1) || !(p[o + 2] & 1) || !(p[o + 4] & 1))   /* the marker bits */
        return;
    t = ((int64_t)(p[o] >> 1 & 7) << 30) | (p[o + 1] << 22) | ((p[o + 2] >> 1) << 15) | (p[o + 3] << 7) | (p[o + 4] >> 1);
    if (!r->cc_last_wc)                             /* no PCR yet */
        return;
    t += (r->cc_pcr_u - t) / (1LL << 33) * (1LL << 33);
    while (t - r->cc_pcr_u > 1LL << 32)
        t -= 1LL << 33;
    while (r->cc_pcr_u - t > 1LL << 32)
        t += 1LL << 33;
    if (!r->cc_dts_has || t > r->cc_dts_u || t < r->cc_dts_u - (r->cc_pts_only || r->cc_dts_pts ? 90000 : 9000)) {   /* advancing
                                                     * (or a step back > 0.1 s = a new line: a DTS never reorders, Fable
                                                     * review; with a PTS standing in at either end > 1 s); a repeat is not taken */
        if (r->cc_dts_has && t < r->cc_dts_u)
            cc_reset(r);                            /* a new line: the measure starts again */
        r->cc_dts_u    = t;
        r->cc_dts_pts  = r->cc_pts_only;
        r->cc_dts_has  = 1;
        r->cc_dts_wc   = now;
        r->cc_obs_wc   = now;                       /* the hole evidence attaches to the timestamp seen after it */
        r->cc_obs_ph   = r->cc_ph;
        r->cc_obs_fx   = r->cc_fx;
        r->cc_obs_stop = FFMAX(r->cc_obs_stop, r->cc_stop_pend);
        r->cc_stop_pend = 0;
        r->cc_flow     = 0;
    } else                                          /* a repeat / a reordered smaller value: not a measure either */
        return;
    cc_tick(r, now);
    if (now - r->cc_last_wc <= 200000) {           /* DTS - PCR in the stream (both unwrapped next to each other), only
                                                     * against a PCR of the last 0.2 s (the spec: 0.1 s apart): the first
                                                     * pictures after a hole are not measured against the PCR before it
                                                     * (Codex, redesign review) */
        if (r->cc_rl_has && r->cc_pcr_u - r->cc_rl_pcr < 45000 && t - r->cc_rl_dts - (r->cc_pcr_u - r->cc_rl_pcr) > 90000)
            r->cc_doff += av_rescale(t - r->cc_rl_dts - (r->cc_pcr_u - r->cc_rl_pcr), 1000000, 90000);   /* since the
                                                     * last measured picture the DTS ran over 1 s ahead while the PCR
                                                     * ran under 0.5 s: a relabel — the DTS stepped, it did not wander;
                                                     * taken out of the measure, which goes on (a restart would delay a
                                                     * due switch by its 30 s, dj70). Also one hidden in an arrival stall
                                                     * (its PCR did not run either). A PCR that ran on (a video gap, a
                                                     * hole: both measured against fresh PCRs) is no relabel — and a
                                                     * relabel without a stall shows in the pictures' own arrival measure
                                                     * (Codex merged review, checks 1-4). Real sources move DTS - PCR at
                                                     * most 0.78 s picture to picture (Reelz, healthy PCR); wandering
                                                     * PCRs 0.42 s (NATiV), 0.28 s (ForwardOps) */
        r->cc_rl_dts = t;
        r->cc_rl_pcr = r->cc_pcr_u;
        r->cc_rl_has = 1;
        q = av_rescale(t - r->cc_pcr_u, 1000000, 90000) - r->cc_doff;
        r->cc_q_last = q;
        r->cc_q_dts  = t;
        if (!r->cc_qa_has || q < r->cc_qa) {
            r->cc_qa     = q;
            r->cc_qa_has = 1;
        }
    }
    q = av_rescale(t, 1000000, 90000) - r->cc_doff - now;
    if (!r->cc_da_has || q > r->cc_da) {           /* the bin's earliest picture (round 12 redesign) */
        r->cc_da     = q;
        r->cc_da_has = 1;
    }
}

/* at a PCR, the datagram being built already queued: the decision of the last bin close. In: the schedule takes the
 * pictures' own timestamps (the latest video DTS) in place of the PCR — a stall in the arrivals is then held through
 * by the hold as with a good PCR, a hole or a jump is classified as with the PCR. The switch is taken as a PCR jump
 * (the schedule continues from H, see cc_retime); the servo's window restarts and the PCR's rate measure is withdrawn
 * (T-471 then measures the arrivals against the pictures' timestamps, with its own quality check) */
static void cc_apply(Regulator *r, int64_t now)
{
    int64_t h0, h;
    int rebase = 0;
    if (r->cc_pend && now - r->cc_pend_wc > 10000000)
        r->cc_pend = r->cc_cnt = 0;                 /* a decision not applied for 10 s (stops, skipped bins): its
                                                     * evidence is old, judged again (Codex round 12f) */
    if (r->cc_on && !r->cc_exit && r->cc_flow > 5000000)
        r->cc_exit = 2;                             /* 5 s of FLOWING input without an advancing video timestamp (a
                                                     * transport hole is no such time: it is classified as a hole) */
    if (r->cc_on && r->cc_exit) {
        r->cc_on = 0;
        if (r->cc_exit == 1)
            av_log(NULL, AV_LOG_WARNING, "[PTV-REG] in%d its video moved to another PID — paced by the PCR again\n", r->k);
        else if (r->cc_exit == 3)
            av_log(NULL, AV_LOG_WARNING, "[PTV-REG] in%d its input reopened — paced by the PCR again\n", r->k);
        else
            av_log(NULL, AV_LOG_WARNING, "[PTV-REG] in%d no video timestamps for 5 s — paced by the PCR again\n", r->k);
        if (r->cc_exit == 3) {                      /* a reopen: from the last PCR before it, the PCR classifies the
                                                     * outage itself as in its own mode (its step as long as the stop =
                                                     * a hole, the hold kept; a new PCR line = its outage rule). Taken
                                                     * as a jump, an outage shorter than the hold ate it (round 12,
                                                     * Codex) */
            rebase = r->cc_reo_has ? 2 : 0;
            r->cc_reo_has = 0;
        } else
            rebase = 1;
        {
            int64_t st = r->cc_ph - r->cc_fed_ph - (rebase == 1 ? r->cc_ph_cur : 0);   /* holes after the fed
                                                     * timestamp's arrival: the PCR's own step across each said so; the
                                                     * newest PCR's is the re-based step's own (a reopen re-bases from
                                                     * the last PCR before it: every one is settled here, Codex 12d) */
            if (st > 0 && r->last_due != AV_NOPTS_VALUE) {
                r->acc     += av_rescale(st, 90000, 1000000);
                r->last_due = r->anchor_t + av_rescale(r->acc, 1000000, 90000);
                if (!r->untrusted)
                    hole_note(FFMAX(r->last_due, now) - st, FFMAX(r->last_due, now));
            }
        }
        r->cc_fed_ph = r->cc_ph;
    } else if (r->cc_pend && (r->stop_max >= 1000000 ||
               (r->cc_on && FFMAX(r->cc_stop_pend, r->cc_obs_stop) >= 1000000))) {
        return;                                     /* a transport stop not yet classified by the clock in use (the
                                                     * PCR's step, or the pictures' next timestamp): it classifies it
                                                     * first, the decision waits */
    } else if (r->cc_pend < 0 && r->cc_on) {
        r->cc_on = 0;
        r->cc_charged = 0;                          /* recovered: a later wander is a new phase */
        av_log(NULL, AV_LOG_WARNING, "[PTV-REG] in%d its PCR has followed its pictures (or kept time as well as "
               "they did) for %g min — paced by the PCR again\n", r->k, REG_CC_BACK / 6e7);
    } else if (r->cc_pend > 0 && !r->cc_on && !r->untrusted && r->cc_dts_has && now - r->cc_dts_wc < 1000000 &&
               r->last_due != AV_NOPTS_VALUE) {     /* a fresh timestamp to start from */
        h0 = FFMAX(r->last_due - now, 0);
        r->cc_on       = 1;
        r->cc_good     = now;
        r->cc_fed      = r->cc_dts_u;
        r->cc_fed_wc   = r->cc_obs_wc;
        r->cc_fed_ph   = r->cc_ph;
        r->cc_fed_fx   = r->cc_obs_fx;
        r->cc_obs_stop = 0;
        /* the cut: how far the pictures sit behind their earliest place against the PCR NOW — the window's 95th
         * percentile less the phase now (the last bin's lowest or the newest sample, the smaller cut: a trough
         * already recovered is not cut again); none when the newest picture has no sample (no PCR of the last
         * 0.2 s to measure it by) (Codex, redesign review) */
        r->cc_back = r->cc_q_dts == r->cc_dts_u ? FFMAX(r->cc_qhi - FFMAX(r->cc_qbin, r->cc_q_last), 0) : 0;
        if (r->cc_charged && now - r->cc_charged_wc >= REG_CC_NB * 2000000LL)
            r->cc_charged = 0;                      /* a cut older than the window is the window's no more (from the
                                                     * cut itself: exits do not extend it, Codex merged review) */
        if (r->cc_charged)
            r->cc_back = 0;                         /* the window's phase was cut at the last switch in */
        h = cc_retime(r, now, r->cc_back);
        if (h < h0) {                               /* (only a cut taken counts — the hold dropped: a switch that cut
                                                     * nothing, or whose cut the held tail undid, leaves the next one
                                                     * its own, Codex) */
            r->cc_charged    = 1;
            r->cc_charged_wc = now;
        }
        av_log(NULL, AV_LOG_WARNING, "[PTV-REG] in%d its PCR wanders against its pictures (PCR vs arrival %.1f s, "
               "pictures vs arrival %.1f s over %.0f s) — paced by the pictures' clock (held %.1f -> %.1f s)\n", r->k,
               r->cc_lg[0], r->cc_lg[1], r->cc_lg[2], h0 / 1e6, h / 1e6);
    } else {
        r->cc_pend = r->cc_exit = 0;
        return;
    }
    r->cc_pend = r->cc_exit = 0;
    r->cc_cnt  = 0;
    r->cc_cont = 0;
    cc_cr_clear(r);
    if (rebase) {                                   /* back on the PCR from the previous real PCR: this step is the
                                                     * PCR's own (a hole at the exit stays a hole, no hold lost) */
        r->last_pcr = rebase == 2 ? r->cc_reo_pcr : r->cc_prev_pcr;
        fe_reset(r);                                /* T-471: a new line on the PCR */
    } else
        r->cc_jump = 1;                             /* taken as a PCR jump: the schedule continues */
    r->cc_stop = 0;
    r->sv_win  = r->sv_rho = r->sv_p = r->sv_frac = 0;   /* the servo starts again on the new clock */
    r->tr_win  = r->tr_prev = 0;                    /* T-441's runaway evidence was on the other clock */
    r->tr_cnt  = 0;
    r->lt_win  = r->lt_cnt = r->lt_n = 0;           /* nor are the late packets counted on it (Codex merged review) */
    r->lt_worst = 0;
    if (r->untrusted)                               /* T-444: its 10 min start again on the clock now paced by */
        r->bad_wc = now;
    r->fe_ok   = 0;
    atomic_store_explicit(&r->fe_ok_pub, 0, memory_order_relaxed);
}

/* 2.2 T-441: the PCR is no clock to pace by: what is held leaves now, every later packet as it arrives (T-444: until
 * its PCR is a clock again for REG_RETRUST) */
static av_printf_format(3, 4) void reg_untrust(Regulator *r, int64_t now, const char *fmt, ...)
{
    char msg[128];
    va_list vl;
    int i;
    r->untrusted = 1;
    r->bad_wc    = now;
    fe_reset(r);                                    /* T-471: not regulated = no rate for the house clock */
    r->fe_ok = 0;
    atomic_store_explicit(&r->fe_ok_pub, 0, memory_order_relaxed);
    r->tr_cnt    = r->sp_cnt = 0;
    atomic_fetch_add_explicit(&reg_unreg, 1, memory_order_relaxed);
    va_start(vl, fmt);
    vsnprintf(msg, sizeof msg, fmt, vl);
    va_end(vl);
    av_log(NULL, AV_LOG_WARNING, "[PTV-REG] in%d %s — no clock to pace by: the input passes as it arrives (not "
           "regulated) until its PCR is a clock again for %g min\n", r->k, msg, r->retrust / 6e7);
    pthread_mutex_lock(&r->lock);
    for (i = 0; i < r->n; i++)
        r->ring[(r->head + i) % r->cap].due = 0;
    pthread_cond_signal(&r->cond);
    pthread_mutex_unlock(&r->lock);
}

/* 2.2 T-444: its PCR has been a clock for r->retrust: regulated again from the current packet on, due now; the servo
 * (wait 0 vs D) slows the schedule and builds the hold up to D */
static void reg_retrust(Regulator *r, int64_t now)
{
    r->untrusted = 0;
    r->anchor_t  = now;
    r->acc       = 0;
    r->last_due  = now;
    r->sv_win    = r->sv_rho = r->sv_frac = r->sv_p = 0;
    r->tr_win    = r->tr_prev = 0;
    r->tr_cnt    = r->sp_cnt = 0;
    r->sp_win    = now;
    r->lt_win    = 0;
    r->lt_cnt    = r->lt_n = 0;
    r->lt_worst  = 0;
    atomic_fetch_sub_explicit(&reg_unreg, 1, memory_order_relaxed);
    av_log(NULL, AV_LOG_WARNING, "[PTV-REG] in%d its PCR has been a clock for %g min — regulated again (the hold builds "
           "up to D %.1f s over ~1 min)\n", r->k, r->retrust / 6e7, r->delay / 1e6);
}

/* 2.2 T-439: per PCR packet, its wait (due - arrival). The earliest packet of each 10 s should wait D: the servo steers
 * the schedule's rate toward that. A packet that waits less than -100 ms arrived later than D and passes late (its
 * jitter is more than D covers): counted, said per 60 s */
static void reg_servo(Regulator *r, int64_t wait, int64_t now)
{
    if (!r->sv_win) {
        r->sv_win = now;
        r->sv_max = wait;
    }
    r->sv_max = FFMAX(r->sv_max, wait);
    if (now - r->sv_win >= REG_SV_WIN) {
        r->sv_p   = av_clip64(-(r->sv_max - r->delay) / REG_SV_TAU, -REG_SV_MAX, REG_SV_REFILL);   /* T-567 */
        r->sv_rho = av_clip64(r->sv_p - (r->fe_ok ? r->fe_ppm : 0), -REG_SV_MAX, REG_SV_MAX);   /* T-471 */
        if (getenv("PTV_TEST_REG_NOSERVO"))         /* TEST-ONLY (T-439): the pre-T-439 fixed schedule, for A/B */
            r->sv_rho = 0;
        if (g_diag)
            av_log(NULL, AV_LOG_INFO, "[PTV-REGDIAG] in%d earliest waited %.3f s (D %.3f) rho %+"PRId64"ppm held %d "
                   "clock %+"PRId64"ppm%s (%d bins)%s\n", r->k, r->sv_max / 1e6, r->delay / 1e6, r->sv_rho, r->n,
                   r->fe_ppm, r->fe_ok ? "" : "?", r->fe_n, r->cc_on ? " clock content" : "");
        r->sv_win = now;
        r->sv_max = wait;
    }
    /* T-441: the PCR runs ahead of the arrivals faster than the servo follows — per 2 s, the longest wait; three in a row
     * over D + max(1 s, D / 2), each longer than the last (Heartland: at ~6 s, ~3 s held; at 2 x 10 s it was 9 s held,
     * the output 3.4 s late for good) */
    if (!r->tr_win) {
        r->tr_win = now;
        r->tr_max = wait;
    }
    r->tr_max = FFMAX(r->tr_max, wait);
    if (now - r->tr_win >= 2000000) {
        int ahead = r->tr_max - r->delay > FFMAX(1000000, r->delay / 2);
        if (r->untrusted && ahead)                  /* T-444: still no clock */
            r->bad_wc = now;
        else if (!r->untrusted && ahead && r->tr_max > r->tr_prev)
            r->tr_cnt++;
        else
            r->tr_cnt = 0;
        r->tr_prev = r->tr_max;
        if (r->tr_cnt >= 3)
            reg_untrust(r, now, "its %s runs ahead of the arrivals (the earliest packet waits %.1f s, rising)",
                        r->cc_on ? "pictures' clock" : "PCR", r->tr_max / 1e6);   /* round 12: the clock paced by */
        r->tr_win = now;
        r->tr_max = wait;
    }
    if (r->untrusted)                               /* T-444: nothing is held: no packet is late */
        return;
    if (!r->lt_win)
        r->lt_win = now;
    r->lt_n++;
    if (wait < -100000) {
        r->lt_cnt++;
        r->lt_worst = FFMAX(r->lt_worst, -wait);
    }
    if (now - r->lt_win >= 60000000) {
        if (r->lt_cnt)
            av_log(NULL, AV_LOG_INFO, "[PTV-REG] in%d %d of %d PCR packets later than D in the last 60s (worst %.1f s "
                   "past due%s) — passed as they came (D %.1f s)\n", r->k, r->lt_cnt, r->lt_n, r->lt_worst / 1e6,
                   r->cc_on ? ", on the pictures' clock" : "", r->delay / 1e6);
        r->lt_win   = now;
        r->lt_cnt   = r->lt_n = 0;
        r->lt_worst = 0;
    }
}

static void reg_schedule(Regulator *r, int64_t pcr, int64_t now)
{
    int64_t stop;
    if (r->anchor_t != AV_NOPTS_VALUE && now - r->last_pcr_wc > 1000000 && r->stop_max < 1000000) {
        if (now - r->sp_win >= 60000000) {          /* T-441: the data flowed > 1 s with no PCR */
            r->sp_win = now;
            r->sp_cnt = 0;
        }
        if (r->untrusted)                           /* T-444: still no clock */
            r->bad_wc = now;
        else if (++r->sp_cnt >= 3)
            reg_untrust(r, now, "its PCR comes only every %.1f s (the spec: 0.1 s)", (now - r->last_pcr_wc) / 1e6);
    }
    stop        = r->stop_max;
    r->stop_max = 0;
    if (r->anchor_t == AV_NOPTS_VALUE) {
        r->anchor_t = now + r->delay;
        r->acc      = 0;
        fe_reset(r);
        if (!r->untrusted)
            fe_feed(r, 0, now);
    } else {
        int64_t d = pcr - r->last_pcr, gap = now - r->last_pcr_wc, dus, dt, dtus;
        int cc = r->cc_on && !r->cc_jump && r->cc_evid, track = 0, made = 0;
        if (cc) {                                   /* T-630: the step's evidence is the pictures' own: the arrival gap
                                                     * and the longest stop between the two timestamps' arrivals */
            gap  = r->cc_gap;
            stop = r->cc_stop;
        }
        if (d < -(1LL << 32))
            d += 1LL << 33;                         /* the 33-bit wrap */
        else if (d > 1LL << 32)
            d -= 1LL << 33;
        dus  = av_rescale(d, 1000000, 90000);
        dt   = cc ? r->cc_dt : d;                   /* the whole step the content's evidence covers */
        dtus = av_rescale(dt, 1000000, 90000);
        if (cc && !r->cc_direct && dt > 90000 && (FFABS(gap - dtus) <= FFMAX(500000, dtus / 4) ||
            (cc_owed(r, now) && !r->cc_pjump && stop >= 1000000 &&
             stop < INT64_MAX / 4 && dtus > gap && dtus - gap <= r->cc_credit + FFMAX(500000, dtus / 4)))) {
            /* (or a stop while late pictures catch up: the content beyond the arrivals is their catch-up, paid by
             * their credit below — not a jump that would spend the stop from the hold) */
            /* T-630: the content advanced as far as the arrivals did — real time, whether the transport stopped (a
             * hole), only the pictures did (a video-only gap: the continuation already fed is part of it) or both in
             * part: the schedule advances by the rest of the step (no hold lost; a continuation that ran ahead of the
             * pictures is taken back by 0.1 s at most: no burst); a stop of 1 s or more in it is a hole on the release
             * timeline */
            int64_t x = cc_spend(r, dtus, gap, now);   /* (a credit owed stays; what this step caught up of it pays
                                                     * its part — once: FFMAX evaluates its arguments twice) */
            int64_t dd = d - av_rescale(x, 90000, 1000000);
            track = 1;
            if (dd < -9000)                         /* the continuation ran further ahead of the pictures than is taken
                                                     * back: late, as behind a jump (round 12, Codex: a partial backlog
                                                     * within the tolerance) */
                cc_owe(r, av_rescale(-9000 - dd, 1000000, 90000), now);
            r->acc += FFMAX(dd, -9000);
            if (r->fe_on && !r->untrusted)
                fe_feed(r, dtus, now);              /* T-471: the content's whole advance (the continuation fed none) */
            if (!r->pid_moved && !r->untrusted && stop >= 1000000 && stop < INT64_MAX / 4) {
                int64_t hl = FFMIN(stop, dtus);
                int64_t rdue = FFMAX(r->anchor_t + av_rescale(r->acc, 1000000, 90000), now);
                hole_note(rdue - hl, rdue);
                if (stop >= dtus - FFMAX(500000, dtus / 4) && now - r->jump_log_wc >= 10000000) {
                    r->jump_log_wc = now;
                    av_log(NULL, AV_LOG_INFO, "[PTV-REG] in%d hole %.1f s (the source stopped as long as its pictures' "
                           "timestamps jumped) — kept on its schedule (%.1f s held)\n", r->k, dtus / 1e6,
                           (rdue - now) / 1e6);
                }
            }
        }
        if (r->cc_direct) {                         /* T-630: the continuation (flowing arrival time) */
            r->acc += d;
        } else if (track) {
            ;
        } else if (!cc && !r->cc_jump && d > 90000 && FFABS(gap - dus) <= FFMAX(500000, dus / 4)) {
            /* 2.2 T-437: the arrivals stopped as long as the PCR jumped — content lost in real time (an origin that skips
             * a segment: glo-3 SOFAST, a 5.1-5.6 s stop + the same PCR jump every ~30 s, 7 of 7 within 0.02 s). Kept on
             * its schedule: the hole plays at its moment and the hold stays D. Continuing the schedule here ate the hold at
             * every hole (a Stingray replay: held 8 -> 163 s, FIFO drops, 13 freezes vs 3 unregulated) */
            r->acc += d;
            /* T-589: its window on the release timeline, for the cushion trigger — only a hole the arrivals confirm
             * (they stopped about as long), on a trusted clock and not the first PCR after a PID move */
            if (!r->pid_moved && !r->untrusted && stop < INT64_MAX / 4 &&       /* not the reopen sentinel */
                stop >= dus - FFMAX(500000, dus / 4)) {
                int64_t rdue = FFMAX(r->anchor_t + av_rescale(r->acc, 1000000, 90000), now);   /* overdue = sent now */
                hole_note(rdue - dus, rdue);
            }
            if (r->fe_on && !r->untrusted)          /* T-471: the clock ran on through the hole */
                fe_feed(r, dus, now);
            if (!r->pid_moved && !r->untrusted && now - r->jump_log_wc >= 10000000) {   /* T-444: not the shadow's */
                r->jump_log_wc = now;
                av_log(NULL, AV_LOG_INFO, "[PTV-REG] in%d hole %.1f s (the source stopped as long as its %s jumped) — "
                       "kept on its schedule (%.1f s held)\n", r->k, dus / 1e6, "PCR", (r->anchor_t + av_rescale(r->acc,
                       1000000, 90000) - now) / 1e6);
            }
        } else if (r->cc_jump || d < -9000 || dt < -9000 || dt > 90000) {   /* a jump: continue the schedule (see the top);
                                                     * T-630: also the switch to / from the pictures' clock */
            /* 2.2 T-443: a step back of less than 0.1 s is the PCR's jitter, not a jump. WB Int / Port (cor-3,
             * fixture-media/cap-t443-3h) arrive at real time (arrival - PTS within 0.1 s) but their PCR wanders up to
             * +-1 s against both, in steps of -1.4 to -9.8 ms and +1.06 / +1.17 s, on a packet 0.5-1.9 s behind its
             * schedule. Taken as a jump there, the schedule restarted at that packet + D; the next packets then waited up
             * to 2.3 s, rising: a false T-441 'runs ahead', or ~1 s more delay. A jump keeps the schedule (see the top) */
            r->anchor_t = r->last_due >= now || stop < 1000000 ? r->last_due : now + r->delay;
            r->acc      = 0;
            /* T-630: pictures back behind the continuation (they were late, not lost): that much is paid — their
             * catch-up does not pay it again. Any other jump: a new line, nothing owed */
            if (cc && !r->cc_jump && d < -9000 && dt >= -9000 && (dt <= 90000 || dtus < gap)) {
                /* (round 12, Codex: a backlog only partly caught up — the content advanced > 1 s but less than the
                 * arrivals did — is as late; a second episode while a credit is owed adds to it: replaced, the first
                 * one's catch-up was paid again from the hold) */
                cc_owe(r, -dus, now);
                made = 1;
            } else if (!(cc && !r->cc_jump && dt > 90000 && cc_owed(r, now)))
                cc_cr_clear(r);                  /* (a splice forward keeps a credit owed — its deadline and its
                                                     * net catch-up: the pictures' lag behind their arrivals is the
                                                     * delivery's, not the content line's) */
            fe_reset(r);                            /* T-471: a new PCR line (the last measure stays published) */
            if (!r->untrusted)
                fe_feed(r, 0, now);
            if (!r->cc_jump && !made && !r->untrusted && now - r->jump_log_wc >= 10000000) {   /* T-630 */
                r->jump_log_wc = now;
                if (cc)
                    av_log(NULL, AV_LOG_INFO, "[PTV-REG] in%d pictures' timestamps jump %+.1f s — schedule continued "
                           "(%.1f s held)\n", r->k, dt / 90000.0, (r->anchor_t - now) / 1e6);
                else
                    av_log(NULL, AV_LOG_INFO, "[PTV-REG] in%d PCR jump %+.1f s — schedule continued (%.1f s held)\n",
                           r->k, d / 90000.0, (r->anchor_t - now) / 1e6);
            }
        } else {
            if (cc) {                               /* T-630: the late pictures' catch-up pays their credit */
                int64_t x = cc_spend(r, dtus, gap, now);   /* (the content's step since the fed timestamp, as the
                                                     * arrivals' gap is: a continuation before it is not catch-up,
                                                     * Codex 12d) */
                d   -= av_rescale(x, 90000, 1000000);
                dus -= x;
            }
            r->acc     += d;
            if (!r->untrusted)                      /* T-471 */
                r->fe_on ? fe_feed(r, dus, now) : fe_feed(r, 0, now);
            r->sv_frac += dus * r->sv_rho;          /* T-439: the servo's rate, applied as the PCR advances */
            r->anchor_t += r->sv_frac / 1000000;
            r->sv_frac  %= 1000000;
        }
    }
    r->last_pcr    = pcr;
    r->last_pcr_wc = now;
    r->pid_moved   = 0;
    r->cc_jump     = 0;
    if (r->cc_evid && r->cc_fed_wc >= r->cc_pjump_wc)
        r->cc_pjump = 0;                            /* the content step after the PCR's jump was taken (a timestamp
                                                     * seen before it, still pending, does not clear it) */
    r->cc_evid     = 0;
    r->cc_direct   = 0;
    r->last_due    = r->anchor_t + av_rescale(r->acc, 1000000, 90000);
    reg_servo(r, r->last_due - now, now);
    if (r->untrusted && now - r->bad_wc >= r->retrust)
        reg_retrust(r, now);
}

static void reg_push(Regulator *r, const uint8_t *data, int len, int64_t due, int64_t fx)
{
    RegItem *it;
    pthread_mutex_lock(&r->lock);
    if (r->n == r->cap && r->cap < r->cap_max) {    /* T-439: grow, in order from 0 */
        int nc = FFMIN(r->cap * 2, r->cap_max), i;
        RegItem *nr = av_malloc_array(nc, sizeof *nr);
        if (nr) {
            for (i = 0; i < r->n; i++)
                nr[i] = r->ring[(r->head + i) % r->cap];
            av_free(r->ring);
            r->ring = nr;
            r->cap  = nc;
            r->head = 0;
        }
    }
    if (r->n == r->cap) {                           /* more than D + 10 s held: the oldest go */
        r->head = (r->head + 1) % r->cap;
        r->n--;
        r->dropped++;
        if (av_gettime_relative() - r->drop_log_wc >= 10000000) {
            r->drop_log_wc = av_gettime_relative();
            av_log(NULL, AV_LOG_WARNING, "[PTV-REG] in%d more than %.0f s held — the oldest dropped (%"PRId64" so far)\n",
                   r->k, r->delay / 1e6 + 10, r->dropped);
        }
    }
    it = &r->ring[(r->head + r->n) % r->cap];
    it->due = due;
    it->fx  = fx;
    it->dts = r->cc_dts_has ? r->cc_dts_u : AV_NOPTS_VALUE;
    it->len = len;
    memcpy(it->data, data, len);
    r->n++;
    pthread_cond_signal(&r->cond);
    pthread_mutex_unlock(&r->lock);
}

static void *reg_reader(void *arg)
{
    Regulator *r = arg;
    AVIOInterruptCB icb = { reg_interrupt, NULL };
    uint8_t buf[65536], dg[REG_DGRAM];
    int have = 0, dl = 0;
    int64_t due = AV_NOPTS_VALUE;
    while (!atomic_load_explicit(&reg_stop, memory_order_relaxed)) {
        AVIOContext *pb = NULL;
        int ret = avio_open2(&pb, r->src_url, AVIO_FLAG_READ, &icb, NULL);
        if (ret < 0) {
            av_usleep(1000000);
            continue;
        }
        while (!atomic_load_explicit(&reg_stop, memory_order_relaxed)) {
            int n = avio_read_partial(pb, buf + have, sizeof(buf) - have), i = 0;
            int64_t now = av_gettime_relative();
            if (n <= 0)
                break;                              /* a read error / the source's timeout: reopen */
            atomic_store_explicit(&r->seen, 1, memory_order_relaxed);
            reg_bursty(r, now);
            if (r->rd_last) {                       /* T-441: the longest arrival stop since the last PCR */
                r->stop_max = FFMAX(r->stop_max, now - r->rd_last);
                r->cc_stop_pend = FFMAX(r->cc_stop_pend, now - r->rd_last);   /* T-630: the same, since the newest DTS */
                if (now - r->rd_last < 1000000) {
                    r->cc_flow += now - r->rd_last;
                    r->cc_fx   += now - r->rd_last;
                }
                if (r->cc_on && !r->cc_exit && r->cc_flow > 5000000)
                    r->cc_exit = 2;                 /* latched now: a timestamp in this read must not hide it */
                if (now - r->rd_last >= 1000000) {
                    r->cc_resume_wc = now;          /* T-630: the first arrival after a stop */
                }
            }
            r->rd_last = now;
            have += n;
            while (have - i >= 188) {
                const uint8_t *p = buf + i;
                int64_t pcr;
                if (p[0] != 0x47) {                 /* resync on the next sync byte */
                    i++;
                    continue;
                }
                if (ts_media(p))
                    atomic_store_explicit(&r->media_wc, now, memory_order_relaxed);
                if ((pcr = ts_pcr(r, p, now)) >= 0) {
                    if (dl) {                       /* a PCR'd packet starts a new datagram at its own time */
                        reg_push(r, dg, dl, due, r->cc_fx);
                        dl = 0;
                    }
                    cc_pcr(r, pcr, now);            /* T-630: the PCR's measure first (a jump before the PES judges) */
                }
                cc_pes(r, p, now);                  /* T-630: a video PES start in this packet */
                if (pcr >= 0) {
                    cc_apply(r, now);               /* T-630: the clock the schedule takes */
                    if (!r->cc_on)
                        reg_schedule(r, pcr, now);  /* T-444: also while untrusted — is it a clock again? */
                    else {                          /* T-630: every PCR still steps the schedule (the PCR's cadence
                                                     * rules, servo, retrust stay on the real PCR), by the newest DTS: a
                                                     * new one with the arrival gap / stop between the two timestamps'
                                                     * arrivals (a hole's or a reopen's evidence waits for the first
                                                     * timestamp seen after it), the same one = a step of 0 */
                        int64_t v = r->cc_dts_u, c;
                        r->cc_direct = 0;
                        if (!r->cc_jump && r->cc_dts_u != r->cc_fed) {
                            r->cc_gap      = r->cc_obs_wc - r->cc_fed_wc;
                            r->cc_stop     = r->cc_obs_stop;
                            r->cc_dt       = r->cc_dts_u - r->cc_fed;   /* unwrapped: no 33-bit arithmetic */
                            r->cc_evid     = 1;
                            r->cc_obs_stop = 0;
                            r->cc_fed      = r->cc_dts_u;
                            r->cc_fed_wc   = r->cc_obs_wc;
                            r->cc_fed_fx   = r->cc_obs_fx;
                            r->cc_fed_ph   = r->cc_obs_ph;   /* its evidence covers the holes before its arrival */
                            r->cc_cont     = 0;
                        } else if (!r->cc_jump && r->cc_flow >= 1000000 &&
                                   (c = av_rescale(FFMIN(r->cc_flow, 60000000), 90000, 1000000)) > r->cc_cont) {
                            /* the same timestamp while the input flowed 1 s (longer than an I-frame takes): a video-only
                             * gap. These pictures follow their arrivals (the PCR is the odd clock), so the schedule runs
                             * on with the input's flowing time since the timestamp, as it is (no classification: a
                             * stop in it is not flowing time and waits for the next timestamp, or the exit, to be
                             * classified); what arrived in the first second is spread by its arrival: no burst, no
                             * silence, up to the 5 s exit */
                            if (!r->cc_cont)
                                cc_spread(r, av_rescale(c, 1000000, 90000));
                            r->cc_direct = 1;
                            r->cc_cont   = c;
                        }
                        v += r->cc_cont;
                        reg_schedule(r, v & ((1LL << 33) - 1), now);
                    }
                    due = r->last_due;
                }
                if (r->untrusted)
                    due = now;                      /* T-441: as it arrives */
                if (due == AV_NOPTS_VALUE) {
                    due = now + r->delay;           /* before the first PCR: held by D */
                    r->first_wc = now;
                } else if (r->pcr_pid < 0 && r->first_wc && now - r->first_wc > 5000000) {
                    r->first_wc = 0;                /* no PCR to schedule by: passed through after D, said once */
                    av_log(NULL, AV_LOG_WARNING, "[PTV-REG] in%d no PCR in 5 s — passing the input through (delayed "
                           "%.1f s, not regulated)\n", r->k, r->delay / 1e6);
                }
                memcpy(dg + dl, p, 188);
                dl += 188;
                if (dl == REG_DGRAM) {
                    reg_push(r, dg, dl, due, r->cc_fx);
                    dl = 0;
                }
                i += 188;
            }
            memmove(buf, buf + i, have - i);
            have -= i;
        }
        avio_closep(&pb);
        have = 0;
        dl   = 0;                                   /* T-726: up to 6 packets from before the outage came out ahead of the
                                                     * returned source. A PES of a PID it has no more is a stream lavf cannot
                                                     * identify: it held picture and sound back for 5 MB (T-073) */
        r->by_last = 0;                             /* T-436: an outage is not a stall */
        r->rd_last  = 0;                            /* T-441: nor a sparse PCR */
        r->stop_max = INT64_MAX / 2;
        cc_reset(r);                                /* T-630: the measure starts again (its clock and video PID stay) */
        if (r->cc_on) {
            r->cc_exit    = 3;                      /* a new epoch: back on the PCR (its reopen rule) */
            if (r->cc_last_wc) {                    /* round 12 (Codex): the exit re-bases on the last PCR before it */
                r->cc_reo_has = 1;                  /* (a second timeout before any PCR keeps the first's) */
                r->cc_reo_pcr = r->cc_last_pcr;
            }
        }
        r->cc_last_wc   = 0;
        r->cc_dts_has   = 0;                        /* the first timestamp after it is taken whatever its value */
        r->cc_dts_wc    = av_gettime_relative();
        r->cc_stop_pend = INT64_MAX / 2;            /* the reopen sentinel, as stop_max: attached to that timestamp */
        r->cc_flow      = 0;
    }
    return NULL;
}

static void *reg_writer(void *arg)
{
    Regulator *r = arg;
    struct sockaddr_in to = { 0 };
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0)
        return NULL;
    to.sin_family      = AF_INET;
    to.sin_port        = htons(r->port);
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    while (!atomic_load_explicit(&reg_stop, memory_order_relaxed)) {
        RegItem it;
        int64_t wait;
        pthread_mutex_lock(&r->lock);
        if (!r->n) {
            struct timespec ts;
            int64_t t = av_gettime() + 50000;
            ts.tv_sec  = t / 1000000;
            ts.tv_nsec = (t % 1000000) * 1000;
            pthread_cond_timedwait(&r->cond, &r->lock, &ts);
            pthread_mutex_unlock(&r->lock);
            continue;
        }
        wait = r->ring[r->head].due - av_gettime_relative();
        if (wait > 0) {
            pthread_mutex_unlock(&r->lock);
            av_usleep(FFMIN(wait, 5000));
            continue;
        }
        it = r->ring[r->head];
        r->head = (r->head + 1) % r->cap;
        r->n--;
        pthread_mutex_unlock(&r->lock);
        sendto(fd, it.data, it.len, 0, (struct sockaddr *)&to, sizeof to);
    }
    close(fd);
    return NULL;
}

/* a free loopback UDP port (bound and released: the input binds it next) */
static int reg_port_once(void)
{
    struct sockaddr_in a = { 0 };
    socklen_t al = sizeof a;
    int fd = socket(AF_INET, SOCK_DGRAM, 0), port = -1;
    if (fd < 0)
        return -1;
    a.sin_family      = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (!bind(fd, (struct sockaddr *)&a, sizeof a) && !getsockname(fd, (struct sockaddr *)&a, &al))
        port = ntohs(a.sin_port);
    close(fd);
    return port;
}

/* 2.2.3 T-526: the mosaic starts every slot's regulator before any input binds its port, so the system may hand the
 * port just released for one slot to the next (gate 2026-11-22: in0 and in1 both on 58697 — in1 'Address already in
 * use' and never fed, in0 fed both sources). A port another regulator of this process holds is refused. */
static int reg_port(int k)
{
    int tries, j, port = -1;
    for (tries = 0; tries < 32; tries++) {
        int taken = 0;
        if ((port = reg_port_once()) < 0)
            return -1;
        for (j = 0; j < PTV_MAX_INPUT; j++)
            if (j != k && regs[j] && regs[j]->port == port)
                taken = 1;
        if (!taken)
            return port;
    }
    return -1;
}

char *ptv_regulate_start(const char *url, int64_t delay_us, int k)
{
    Regulator *r;
    const char *q;
    char *out, *opts, *tok, *save = NULL;
    AVBPrint bp;
    if (!url || strncmp(url, "udp://", 6) || k < 0 || k >= PTV_MAX_INPUT || delay_us <= 0)
        return NULL;
    if (!(r = av_mallocz(sizeof *r)))
        return NULL;
    r->k        = k;
    r->delay    = delay_us;
    r->pcr_pid  = -1;
    r->anchor_t = AV_NOPTS_VALUE;
    r->last_due = AV_NOPTS_VALUE;                   /* T-436: no schedule yet */
    r->cc_vpid  = -1;
    r->cc_off   = !!getenv("PTV_NO_REG_CONTENTCLOCK");   /* T-630: never switched (the 2.3.0-pre11 behaviour) */
    r->retrust  = getenv("PTV_TEST_REG_RETRUST") ? atoi(getenv("PTV_TEST_REG_RETRUST")) * 1000000LL : REG_RETRUST;
    r->cap_max  = (int)((delay_us / 1000000 + 10) * 2000);   /* D + 10 s at up to ~20 Mb/s */
    r->cap      = FFMIN(REG_CAP0, r->cap_max);      /* T-439: grows as it fills */
    r->port     = reg_port(k);
    r->src_url  = av_strdup(url);
    r->ring     = av_malloc_array(r->cap, sizeof *r->ring);
    if (r->port < 0 || !r->src_url || !r->ring)
        goto fail;
    /* the input reads the loopback port with the source's own options, less the ones that name the source's network */
    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    av_bprintf(&bp, "udp://127.0.0.1:%d", r->port);
    if ((q = strchr(url, '?')) && (opts = av_strdup(q + 1))) {
        char sep = '?';
        for (tok = av_strtok(opts, "&", &save); tok; tok = av_strtok(NULL, "&", &save)) {
            if (av_strstart(tok, "localaddr=", NULL) || av_strstart(tok, "reuse=", NULL) ||
                av_strstart(tok, "sources=", NULL) || av_strstart(tok, "block=", NULL))
                continue;
            av_bprintf(&bp, "%c%s", sep, tok);
            sep = '&';
        }
        av_free(opts);
    }
    if (av_bprint_finalize(&bp, &out) < 0)
        goto fail;
    pthread_mutex_init(&r->lock, NULL);
    pthread_cond_init(&r->cond, NULL);
    r->rd_ok = !pthread_create(&r->rd, NULL, reg_reader, r);
    r->wr_ok = !pthread_create(&r->wr, NULL, reg_writer, r);
    regs[k] = r;
    av_log(NULL, AV_LOG_INFO, "[PTV-REG] in%d regulated: %s → %s, released at PCR time + %.1f s\n",
           k, url, out, delay_us / 1e6);
    return out;
fail:
    av_free(r->src_url);
    av_free(r->ring);
    av_free(r);
    return NULL;
}

int ptv_regulate_on(int k)
{
    return k >= 0 && k < PTV_MAX_INPUT && regs[k];
}

int ptv_regulate_unregulated(void)
{
    return atomic_load_explicit(&reg_unreg, memory_order_relaxed);
}

void ptv_regulate_stop(void)
{
    int k;
    atomic_store_explicit(&reg_stop, 1, memory_order_relaxed);
    for (k = 0; k < PTV_MAX_INPUT; k++) {
        Regulator *r = regs[k];
        if (!r)
            continue;
        pthread_mutex_lock(&r->lock);
        pthread_cond_broadcast(&r->cond);
        pthread_mutex_unlock(&r->lock);
        if (r->rd_ok) pthread_join(r->rd, NULL);
        if (r->wr_ok) pthread_join(r->wr, NULL);
        pthread_mutex_destroy(&r->lock);
        pthread_cond_destroy(&r->cond);
        av_free(r->src_url);
        av_free(r->ring);
        av_freep(&regs[k]);
    }
}
