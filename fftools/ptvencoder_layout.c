/*
 * ptvencoder — the saved source layout (2.4.1, T-554 step 3).
 *
 *   -layout_dir <dir>    one small text file per input address in <dir>: what the source carries, as the encoder sees it.
 *
 * A start without the source needs to know what the outputs will carry; the file is that memory (ptv_layout_load).
 * Every input writes its own file, a mosaic one per cell:
 *
 *   ptvlayout 1
 *   input=239.111.9.6:12345 localaddr=10.0.0.5
 *   stream pid=0x100 prog=1 type=video codec=h264 lang=- disp=0 w=1920 h=1080 sar=1:1 fps=30000/1001 rfps=60000/1001 fo=1 best=1
 *   stream pid=0x101 prog=1 type=audio codec=aac lang=eng disp=0 ch=2 rate=48000
 *   stream pid=0x102 prog=1 type=data codec=scte_35 lang=- disp=0
 *   captions=2026-12-29
 *   end crc=0x1234abcd
 *
 * The streams stand in the order of the source's own PMT (a start-up look finds them in it; a stream born later sits
 * last in lavf's list), prog= names every programme that carries the PID, best=1 the picture a start without a -map picks. The
 * size of the channel's own picture is the decoder's: lavf has none for a PID born after the start and keeps the old one when
 * it changes. (A language that changes on a PID stays the old one in lavf until the source is opened again.)
 *
 * The demux thread takes a snapshot of its own format context once a second and only compares it; when it has stayed the
 * same for 60 s with the video flowing (no hole of about 10 s), a thread of its own does the file work: a slow disk never
 * touches the channel, and no stdio, whose locks an exit would wait for. No file yet, a damaged or an expired one:
 * written then. A file that says something else is replaced only after 10 minutes of the new layout, once per change (a write that failed is tried again hourly): an
 * ad break on other tracks must not become the channel's layout, and two channels that read one address and see it
 * differently (an estimated rate) do not take turns. The same content is written again once a day, so the file's date
 * says when the source was last seen; files older than 90 days go. A lock per directory, the new file renamed over the
 * old one; what this channel cannot know (a sound born after the start has no channel count here, captions nobody
 * decodes) is taken over from the file.
 *
 * The corrective restart (step 5): a run that started without a source built its outputs from the saved layout, or without
 * one from -standby. Once such an input has been live and steady for 60 s, its layout is saved at once and this program is
 * asked, as a second process that opens nothing (PTV_PLAN_ONLY=1), which outputs the same command gives from the saved
 * layouts. The same: this input is settled for the rest of the run. Different: exit 5, once, and the next start builds its
 * outputs from the file just saved (its restart= line, with a checksum of the command: another channel on this source does
 * not take it), whatever its first look at the source finds. A mosaic waits up to 3 minutes for its other late slots. No
 * restart while the file cannot be written, and none for an input that carries exactly what this run was built from: an
 * unchanged source can never restart a channel twice.
 */

#ifndef _GNU_SOURCE
# define _GNU_SOURCE                             /* glibc: O_NOFOLLOW, O_CLOEXEC, flock() */
#endif
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#include "ptvencoder.h"
#include "libavutil/avstring.h"
#include "libavutil/bprint.h"

#define LAYOUT_MAX      16384                    /* bytes of one file, the reader's limit */
#define LAYOUT_BODY     14000                    /* its stream lines */
#define LAYOUT_MARKS    1600                     /* its restart= lines: more channels than one source has */
#define LAYOUT_EXPIRE_S (90 * 86400LL)
#define LAYOUT_HOLE_US  10000000                 /* a longer hole in the video or the whole source starts the 60 s again */
#define LAYOUT_PRE      "ptv_"
#define LAYOUT_EXT      ".layout"
#define LAYOUT_HEAD     "ptvlayout 1\ninput="

#define LAYOUT_MARK_S   120                      /* a restart= line younger than this: start from the file */

const char *g_layout_dir;                        /* -layout_dir (NULL = off) */
int         g_plan_only;                         /* this process only says what the outputs would be */
static _Atomic int g_layout_state;                      /* the status line's layout=: 1 wait, 2 ok, 3 differs, 4 unsaved, 5 unknown */

typedef struct Layout {
    char     name[200], input[1024];             /* file name, the input= line's value; no name = this input has no file */
    char     cur[LAYOUT_BODY];                   /* the stream lines of the last look */
    int64_t  since_wc;                           /* cur unchanged since (0 = nothing seen) */
    int      posted;                             /* 0 nothing, 1 at 60 s, 2 at 10 min */
    int64_t  posted_wc;
    _Atomic int     gen;                         /* + 1 whenever cur or its continuity ends: an older job is void */
    _Atomic int64_t look_wc;                     /* the last look (packets arrive) */
    _Atomic int     cc_n;                        /* pictures with real EIA-608 data since the file last got that */
    _Atomic int64_t geom, sar;                   /* the last decoded picture: width << 32 | height; num << 32 | den (0 = none) */
    _Atomic int64_t geom_wc;                     /* ... when */
    _Atomic int     bind_n, dec_n;               /* the last decoder the demux thread asked for / the decode thread has opened */
    const void *bf, *bst;                        /* the bound video: its context and stream ... */
    int64_t    bind_wc;                          /* ... since: only pictures decoded 2 s later are its own (the queues) */
    AVRational fps, rfps;                        /* the bound video's last known rates (a PID born later has none) */
    _Atomic int     again;                       /* gen + 1 of the change whose write failed: the next post is one again */
    /* the job, under g_lk */
    char     job[LAYOUT_BODY];
    int      job_set, job_change, job_cc, job_gen;   /* waiting; may replace another layout; captions seen */
    int         cc_known;                        /* the saved layout has captions, seen in the last 90 days */
    unsigned    built, saved;                    /* checksum of the streams this run was built from (0 = no file) / the file has now */
    int         restarted;                       /* this start is this input's corrective restart */
    _Atomic int late;                            /* this run started without this input and its layout is not checked yet */
} Layout;

static Layout          g_l[PTV_MAX_INPUT];
static pthread_mutex_t g_lk = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_lc = PTHREAD_COND_INITIALIZER;
static int64_t         g_first_us = 60000000, g_change_us = 600000000, g_again_us = 3600000000LL, g_batch_us = 180000000;
/* the corrective restart; the writer thread's own after ptv_plan_arm() */
char                 **g_plan_argv;              /* this run's command (main) */
static char           *g_plan_held;              /* the inputs of its saved layouts, as g_plan_live */
static char           *g_plan_sig, *g_plan_live; /* what this run puts out, one line per fact; its inputs live at the start */
static unsigned        g_plan_late, g_plan_saved, g_plan_new, g_plan_odd;   /* inputs missing at the start; of them, those saved
                                                  * since; of those, the ones that carry something else than this run was built
                                                  * from; the same, but this run is already their corrective restart */
static int64_t         g_plan_diff_wc;           /* the outputs differ since (0 = no) */

/* one warning in the life of the process, whatever goes wrong first */
static void cannot(int k, const char *why)
{
    static _Atomic int said;
    if (!atomic_exchange_explicit(&said, 1, memory_order_relaxed))
        av_log(NULL, AV_LOG_WARNING, "[PTV-LAYOUT] in%d cannot save the source layout in %s: %s — the channel is not affected\n",
               k, g_layout_dir, why);
}

static int plain(int c)                          /* a character of a file name / a value */
{
    return av_isdigit(c) || (av_toupper(c) >= 'A' && av_toupper(c) <= 'Z') || (c && strchr(".,:-", c));
}

static unsigned text_crc(const char *s, size_t n)
{
    return av_crc(av_crc_get_table(AV_CRC_32_IEEE), 0, (const uint8_t *)s, n);
}

/* a whole small file, only a regular one and never through a link: its length, or the error */
static int file_read(const char *path, char *buf, int sz, struct stat *sb)
{
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC), n = 0, r, ret;
    if (fd < 0)
        return AVERROR(errno);
    if (fstat(fd, sb) < 0)
        ret = AVERROR(errno);
    else if (!S_ISREG(sb->st_mode))
        ret = AVERROR(EACCES);                   /* not ours: neither read nor replaced */
    else {
        while ((r = read(fd, buf + n, sz - 1 - n)) > 0 || (r < 0 && errno == EINTR))
            n += FFMAX(r, 0);
        ret = r < 0 ? AVERROR(errno) : n;
    }
    close(fd);
    buf[ret < 0 ? 0 : ret] = 0;
    return ret;
}

const char *ptv_layout_token(void)
{
    static const char *const n[] = { "", " layout=wait", " layout=ok", " layout=differs", " layout=unsaved", " layout=unknown" };
    return n[atomic_load_explicit(&g_layout_state, memory_order_relaxed)];
}

/* s in full under the name tmp; the caller renames it */
static int file_write(const char *tmp, const char *s, int n)
{
    int fd, r = 0, at = 0, ret = 0;
    if (unlink(tmp) < 0 && errno != ENOENT)      /* left by a process that died here (we hold the lock) */
        return AVERROR(errno);
    if ((fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644)) < 0)
        return AVERROR(errno);
    while (at < n && ((r = write(fd, s + at, n - at)) > 0 || (r < 0 && errno == EINTR)))
        at += FFMAX(r, 0);
    if (at < n)
        ret = r < 0 ? AVERROR(errno) : AVERROR(EIO);
    else if (fsync(fd) < 0)
        ret = AVERROR(errno);
    if (close(fd) < 0 && !ret)
        ret = AVERROR(errno);
    if (ret)
        unlink(tmp);
    return ret;
}

/* the source still has the layout of the job, and is there */
static int job_valid(const Layout *l, int gen)
{
    return atomic_load_explicit(&l->gen, memory_order_relaxed) == gen &&
           av_gettime_relative() - atomic_load_explicit(&l->look_wc, memory_order_relaxed) <= LAYOUT_HOLE_US;
}

/* the saved layout of this input, up to its "end" line: its length; AVERROR_INVALIDDATA = damaged, cut, another input's */
static int layout_read(const char *path, const char *input, char *buf, int sz, struct stat *sb)
{
    char want[sizeof(LAYOUT_HEAD) + sizeof(g_l[0].input) + 1], tail[32], *end;
    int n = file_read(path, buf, sz, sb);
    if (n < 0)
        return n;
    snprintf(want, sizeof want, LAYOUT_HEAD "%s\n", input);
    if (n >= sz - 1 || memchr(buf, 0, n) || strncmp(buf, want, strlen(want)) || !(end = strstr(buf, "\nend crc=")))
        return AVERROR_INVALIDDATA;
    end++;
    snprintf(tail, sizeof tail, "end crc=0x%08x\n", text_crc(buf, end - buf));
    if (strcmp(end, tail))
        return AVERROR_INVALIDDATA;
    *end = 0;
    return end - buf;
}

/* the value of " key=" in one line; 0 = not there, no plain number, out of 1..max */
static int line_num(const char *line, int len, const char *key, int max)
{
    const char *p = av_strnstr(line, key, len);
    int n = 0;
    if (!p)
        return 0;
    for (p += strlen(key); av_isdigit(*p) && n <= max; p++)
        n = n * 10 + *p - '0';
    return (*p == ' ' || *p == '\n' || !*p) && n <= max ? n : 0;
}

/* a date as strftime wrote it, to the end of its line */
static int is_day(const char *p)
{
    int i, m, d;
    for (i = 0; i < 10; i++)
        if (i == 4 || i == 7 ? p[i] != '-' : !av_isdigit(p[i]))
            return 0;
    m = atoi(p + 5);
    d = atoi(p + 8);
    return p[10] == '\n' && m >= 1 && m <= 12 && d >= 1 && d <= 31;
}

/* the sounds this run does not know (ch=0 / rate=0) take each missing value from the file's line of the same PID, type
 * and codec */
static int take_known(char *body, const char *old)
{
    AVBPrint b;
    const char *w, *o;
    int ret, len, on;
    av_bprint_init(&b, 1024, LAYOUT_BODY);
    for (w = body; *w; w += len + 1) {
        const char *ch, *codec;
        int nch, rate, cl;
        len = strcspn(w, "\n");
        ch  = av_strnstr(w, " ch=", len);
        nch = line_num(w, len, " ch=", 64);
        rate = line_num(w, len, " rate=", 768000);
        codec = av_strnstr(w, " type=audio codec=", len);
        if (ch && codec && (!nch || !rate)) {
            cl = strcspn(codec + 12, " ") + 12;                       /* " type=audio codec=xxx" */
            for (o = old; *o; o += on + (o[on] == '\n')) {
                const char *oc;
                on = strcspn(o, "\n");
                if (strncmp(o, w, strcspn(w + 7, " ") + 8) || !(oc = av_strnstr(o, " type=audio codec=", on)) ||
                    strncmp(oc, codec, cl + 1))
                    continue;
                if (!nch)  nch  = line_num(o, on, " ch=", 64);
                if (!rate) rate = line_num(o, on, " rate=", 768000);
                break;
            }
            av_bprintf(&b, "%.*s ch=%d rate=%d\n", (int)(ch - w), w, nch, rate);
        } else
            av_bprintf(&b, "%.*s\n", len, w);
    }
    ret = av_bprint_is_complete(&b) ? 0 : AVERROR(ENOSPC);
    if (!ret)
        av_strlcpy(body, b.str, LAYOUT_BODY);
    av_bprint_finalize(&b, NULL);
    return ret;
}

/* files nobody has refreshed for 90 days: only ours, by name and first line. Not while the clock looks wrong: a file from
 * the future, or more old files than young ones (a clock that jumped ages them all at once; the running channels have
 * theirs refreshed within a day, then the rest goes) */
static int layout_expire(const char *dir)
{
    DIR *d;
    struct dirent *e;
    int pass, young = 0, aged = 0, gone = 0;
    time_t now = time(NULL);
    for (pass = 0; pass < 2; pass++) {
        if (!(d = opendir(dir)))
            return gone;
        while ((e = readdir(d))) {
            char p[1400], h[sizeof LAYOUT_HEAD];
            struct stat sb;
            size_t n = strlen(e->d_name), x = strlen(LAYOUT_EXT);
            int fd, own;
            if (n <= x || strcmp(e->d_name + n - x, LAYOUT_EXT) || strncmp(e->d_name, LAYOUT_PRE, strlen(LAYOUT_PRE)) ||
                snprintf(p, sizeof p, "%s/%s", dir, e->d_name) >= (int)sizeof p ||
                (fd = open(p, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)) < 0)
                continue;
            own = !fstat(fd, &sb) && S_ISREG(sb.st_mode) && read(fd, h, sizeof h - 1) == sizeof h - 1 &&
                  !memcmp(h, LAYOUT_HEAD, sizeof h - 1);
            close(fd);
            if (!own)
                continue;
            if (!pass) {
                if (sb.st_mtime > now + 86400) { closedir(d); return 0; }
                if (now - sb.st_mtime > LAYOUT_EXPIRE_S) aged++; else young++;
            } else if (now - sb.st_mtime > LAYOUT_EXPIRE_S && !unlink(p))
                gone++;
        }
        closedir(d);
        if (!aged || aged > young)
            return 0;
    }
    return gone;
}

/* checksum of a file's stream lines, never 0 */
static unsigned body_crc(const char *s)
{
    const char *a = strstr(s, "\nstream "), *b = strstr(s, "\ncaptions=");
    unsigned c = a && b && b > a ? text_crc(a, b - a) : 0;
    return c ? c : 1;
}

/* checksum of this run's command */
static unsigned plan_id(void)
{
    unsigned c = 0;
    int i;
    for (i = 0; g_plan_argv && g_plan_argv[i]; i++)
        c = av_crc(av_crc_get_table(AV_CRC_32_IEEE), c, (const uint8_t *)g_plan_argv[i], strlen(g_plan_argv[i]) + 1);
    return c;
}

/* the restart= lines of a file that other channels on this source have not taken yet, into dst; own = this one's too (a start
 * reads it, *own = it is there) */
static int marks(const char *file, char *dst, int sz, int *own)
{
    const char *p = file;
    const time_t now = time(NULL);
    int n = 0;
    if (own)
        *own = 0;
    for (dst[0] = 0; (p = strstr(p, "\nrestart=")); ) {
        long long at = 0;
        unsigned id = 0;
        if (sscanf(++p, "restart=%lld %x", &at, &id) != 2 || now < at || now - at > LAYOUT_MARK_S)
            continue;
        if (id == plan_id()) {
            if (own)
                *own = 1;
        } else if (n < sz - 40)
            n += snprintf(dst + n, sz - n, "restart=%lld %08x\n", at, id);
    }
    return n;
}

/* one input's job, under the directory's lock. 0 = done or nothing to do; *saved: 1 = the file says what the
 * job says, 2 = and that is not what this run was built from */
static int layout_store(int k, char *body, int change, int cc, int gen, int *saved)
{
    static int expired;
    static char old[LAYOUT_MAX], new[LAYOUT_MAX];    /* the writer thread's own */
    Layout *l = &g_l[k];
    char path[1200], tmp[1200], lock[1200], day[16] = "-", keep[LAYOUT_MARKS] = "", *oc;
    const char *why = NULL;                      /* what the log says, once the lock is free */
    struct stat sb = { 0 };
    struct tm tm;
    time_t now;
    int fd, have, n, gone = 0, done = 0, in_file = 0, ret = 0;

    snprintf(path, sizeof path, "%s/%s", g_layout_dir, l->name);         /* the lengths: ptv_layout_input() */
    snprintf(tmp, sizeof tmp, "%s/.%s.tmp", g_layout_dir, l->name);
    snprintf(lock, sizeof lock, "%s/.ptv_layout.lock", g_layout_dir);
    if ((fd = open(lock, O_RDWR | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0644)) < 0)
        return AVERROR(errno);
    while ((ret = flock(fd, LOCK_EX)) < 0 && errno == EINTR) ;
    if (ret < 0) {
        ret = AVERROR(errno);
        goto out;
    }
    if (!job_valid(l, gen))
        goto out;                                /* the source changed or went while we waited; a steady one posts again */
    now = time(NULL);
    if (!expired++)
        gone = layout_expire(g_layout_dir);
    ret = layout_read(path, l->input, old, sizeof old, &sb);
    if (ret < 0 && ret != AVERROR(ENOENT) && ret != AVERROR_INVALIDDATA)
        goto out;                                /* unreadable is not missing */
    have = ret >= 0 && now - sb.st_mtime < LAYOUT_EXPIRE_S;
    ret = 0;
    if (have) {
        if ((ret = take_known(body, old)) < 0)
            goto out;
        if ((oc = strstr(old, "\ncaptions=")) && is_day(oc + 10))
            av_strlcpy(day, oc + 10, 11);        /* kept: "not seen" never deletes what another channel saw */
    }
    if (cc && gmtime_r(&now, &tm))
        strftime(day, sizeof day, "%Y-%m-%d", &tm);
    n = snprintf(new, sizeof new, LAYOUT_HEAD "%s\n%scaptions=%s\n", l->input, body, day);
    if (have && n < (int)sizeof new && body_crc(old) == body_crc(new) && marks(old, keep, sizeof keep, NULL))
        n += snprintf(new + n, sizeof new - n, "%s", keep);
    if (n >= (int)sizeof new - 32) {
        ret = AVERROR(ENOSPC);
        goto out;
    }
    if (!have)
        why = "saved";
    else if (!strcmp(old, new)) {
        if (now - sb.st_mtime < 86400 && now >= sb.st_mtime) {
            in_file = 1;
            goto out;
        }
    } else {                                     /* (the same: the daily refresh) */
        const char *a = strstr(old, "\ncaptions="), *b = strstr(new, "\ncaptions=");
        if (a && b && a - old == b - new && !strncmp(old, new, a - old))
            why = a[10] == '-' && b[10] != '-' ? "captions seen, saved" : NULL;
        else if (!change)
            goto out;                            /* another layout, not for long enough (or said once already) */
        else
            why = "changed, saved";
    }
    snprintf(new + n, sizeof new - n, "end crc=0x%08x\n", text_crc(new, n));
    if ((ret = file_write(tmp, new, strlen(new))) < 0)
        goto out;
    if (!job_valid(l, gen)) {                    /* the disk was slow */
        unlink(tmp);
        why = NULL;
    } else if (rename(tmp, path) < 0) {
        ret = AVERROR(errno);
        unlink(tmp);
    } else
        done = in_file = 1;
out:
    if (in_file)
        l->saved = body_crc(new);
    *saved = in_file ? 1 + (l->built != l->saved) : 0;
    if (cc && in_file)                           /* else the next post says it again */
        atomic_store_explicit(&l->cc_n, 0, memory_order_relaxed);
    close(fd);                                   /* releases the lock: a log nobody reads must not hold the others */
    if (gone)
        av_log(NULL, AV_LOG_INFO, "[PTV-LAYOUT] %d file(s) not seen for 90 days deleted in %s\n", gone, g_layout_dir);
    if (done && why)
        av_log(NULL, AV_LOG_INFO, "[PTV-LAYOUT] in%d source layout %s: %s/%s\n", k, why, g_layout_dir, l->name);
    return ret;
}

/* the file of input k gets this channel's restart= line: the next start is built from it. Not when another channel has written
 * another layout there since */
static int layout_mark(int k)
{
    static char buf[LAYOUT_MAX + LAYOUT_MARKS + 64];
    char keep[LAYOUT_MARKS];
    Layout *l = &g_l[k];
    char path[1200], tmp[1200], lock[1200], *p;
    struct stat sb = { 0 };
    int fd, n, ret;
    snprintf(path, sizeof path, "%s/%s", g_layout_dir, l->name);
    snprintf(tmp, sizeof tmp, "%s/.%s.tmp", g_layout_dir, l->name);
    snprintf(lock, sizeof lock, "%s/.ptv_layout.lock", g_layout_dir);
    if ((fd = open(lock, O_RDWR | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0644)) < 0)
        return AVERROR(errno);
    while ((ret = flock(fd, LOCK_EX)) < 0 && errno == EINTR) ;
    if (ret < 0)
        ret = AVERROR(errno);
    else if ((ret = n = layout_read(path, l->input, buf, LAYOUT_MAX, &sb)) >= 0) {
        marks(buf, keep, sizeof keep, NULL);
        if ((p = strstr(buf, "\nrestart=")))
            n = p + 1 - buf;
        buf[n] = 0;
        if (body_crc(buf) != l->saved) {
            close(fd);
            return AVERROR(EAGAIN);
        }
        n += snprintf(buf + n, sizeof buf - n, "%s", keep);
        n += snprintf(buf + n, sizeof buf - n, "restart=%lld %08x\n", (long long)time(NULL), plan_id());
        n += snprintf(buf + n, sizeof buf - n, "end crc=0x%08x\n", text_crc(buf, n));
        if (n >= LAYOUT_MAX - 1)
            ret = AVERROR(ENOSPC);
        else if ((ret = file_write(tmp, buf, n)) >= 0 && rename(tmp, path) < 0) {
            ret = AVERROR(errno);
            unlink(tmp);
        }
    }
    close(fd);
    return ret;
}

/* the same command as a process of its own that only says what its outputs would be, from the saved layouts; its text in
 * buf, or an error. held: these inputs with the rate this run was built with, not their file's */
static int plan_ask(char *buf, int sz, unsigned held)
{
    extern char **environ;
    static char plan[] = "PTV_PLAN_ONLY=1";
    char self[1024] = "/proc/self/exe", **env, live[1100];
    const char *h;
    posix_spawn_file_actions_t fa;
    int64_t t0 = av_gettime_relative();
    int fd[2], n = 0, ne = 0, r, st = 0, ret;
    pid_t pid;
#ifdef __APPLE__
    uint32_t ss = sizeof self;
    if (_NSGetExecutablePath(self, &ss) < 0)
        return AVERROR(ENAMETOOLONG);
#endif
    while (environ[ne])
        ne++;
    if (!(env = av_calloc(ne + 3, sizeof *env)))
        return AVERROR(ENOMEM);
    memcpy(env, environ, ne * sizeof *env);
    snprintf(live, sizeof live, "PTV_PLAN_LIVE=%s", g_plan_live);
    for (h = g_plan_held; held && *h; h += strcspn(h, ","), h += *h == ',')   /* these as this run was built */
        if (held >> atoi(h) & 1)
            av_strlcatf(live, sizeof live, "%s%.*s", live[14] ? "," : "", (int)strcspn(h, ","), h);
    env[ne]     = plan;
    env[ne + 1] = live;
    if (pipe(fd) < 0) {
        ret = AVERROR(errno);
        av_free(env);
        return ret;
    }
    fcntl(fd[0], F_SETFD, FD_CLOEXEC);
    fcntl(fd[1], F_SETFD, FD_CLOEXEC);
    if (!(ret = AVERROR(posix_spawn_file_actions_init(&fa)))) {
        if ((r = posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0)) ||
            (r = posix_spawn_file_actions_adddup2(&fa, fd[1], 1)) ||
            (r = posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0)) ||
            (r = posix_spawn(&pid, self, &fa, NULL, g_plan_argv, env)))
            ret = AVERROR(r);
        posix_spawn_file_actions_destroy(&fa);
    }
    av_free(env);
    close(fd[1]);
    if (ret < 0) {
        close(fd[0]);
        return ret;
    }
    for (;;) {                                   /* to its end, 30 s at most (a loaded box) */
        struct pollfd p = { .fd = fd[0], .events = POLLIN };
        int64_t left = 30000 - (av_gettime_relative() - t0) / 1000;
        if (left <= 0 || n >= sz - 1) {
            ret = left <= 0 ? AVERROR(ETIMEDOUT) : AVERROR(ENOSPC);
            break;
        }
        if ((r = poll(&p, 1, left)) < 0 && errno != EINTR) {
            ret = AVERROR(errno);
            break;
        }
        if (r <= 0)
            continue;
        if ((r = read(fd[0], buf + n, sz - 1 - n)) < 0 && errno == EINTR)
            continue;
        if (r < 0)
            ret = AVERROR(errno);
        if (r <= 0)
            break;
        n += r;
    }
    buf[n] = 0;
    close(fd[0]);
    if (ret < 0)
        kill(pid, SIGKILL);
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) ;
    if (ret >= 0 && (n < 8 || strncmp(buf, "plan 1\n", 7) || strcmp(buf + n - 4, "end\n")))
        ret = AVERROR_INVALIDDATA;               /* these outputs cannot be planned from the files */
    return ret;
}

/* the first line of a that b does not have, among those the inputs of mask can change; *len = its length (NULL = none) */
static const char *plan_diff(const char *a, const char *b, unsigned mask, int *len)
{
    const char *w, *o;
    int k;
    for (w = a; mask && *w; w += *len + (w[*len] == '\n')) {
        *len = strcspn(w, "\n");
        if (sscanf(w, "in%d ", &k) == 1 ? k < 0 || k >= PTV_MAX_INPUT || !(mask >> k & 1) :
            strncmp(w, "rate ", 5) && strncmp(w, "size ", 5) && strncmp(w, "graph ", 6))
            continue;
        for (o = b; *o && (strncmp(o, w, *len) || o[*len] != '\n'); o += strcspn(o, "\n"), o += *o == '\n') ;
        if (!*o)
            return w;
    }
    return NULL;
}

/* a late input was saved: would its layout give other outputs? */
static void plan_check(void)
{
    static char buf[32768], own[32768];
    const char *a, *b, *c = buf;
    int lc;
    const unsigned mask = g_plan_new | g_plan_odd;
    int la = 0, lb = 0, all = g_plan_saved == g_plan_late;
    int ret = mask ? plan_ask(buf, sizeof buf, 0) : 0;    /* (all as this run was built: nothing to ask) */
    if (ret < 0) {
        av_log(NULL, AV_LOG_WARNING, "[PTV-LAYOUT] cannot tell whether the outputs fit the source (%s): the run stays as it is\n",
               av_err2str(ret));
        atomic_store_explicit(&g_layout_state, 5, memory_order_relaxed);
        g_plan_diff_wc = 0;
        return;
    }
    a = mask ? plan_diff(g_plan_sig, buf, mask, &la) : NULL;
    b = mask ? plan_diff(buf, g_plan_sig, mask, &lb) : NULL;
    if (!a && !b) {
        av_log(NULL, AV_LOG_INFO, "[PTV-LAYOUT] the outputs are the ones the source gives%s\n", all ? "" : " (some inputs are still missing)");
        atomic_store_explicit(&g_layout_state, all ? 2 : 1, memory_order_relaxed);
        g_plan_diff_wc = 0;
        return;
    }
    if (g_plan_new && g_plan_odd && plan_ask(own, sizeof own, g_plan_odd) >= 0)   /* what the new ones alone change: a mosaic's */
        c = own;                                                                 /* rate comes from all of them */
    ret = plan_diff(g_plan_sig, c, g_plan_new, &lc) || plan_diff(c, g_plan_sig, g_plan_new, &lc);
    av_log(NULL, AV_LOG_WARNING, "[PTV-LAYOUT] the outputs are not the ones the source gives: now '%.*s', from the source '%.*s'%s\n",
           a ? la : 1, a ? a : "-", b ? lb : 1, b ? b : "-",
           !ret ? " — right after a corrective restart for it: the run stays as it is" :
           all ? "" : " — waiting up to 3 min for the other late inputs");
    atomic_store_explicit(&g_layout_state, 3, memory_order_relaxed);
    if (!ret) {                                  /* a source that looks different each time must not restart for ever */
        g_plan_diff_wc = 0;
        return;
    }
    if (!g_plan_diff_wc)
        g_plan_diff_wc = av_gettime_relative();
}

static void plan_restart(void)
{
    int k, ret;
    g_plan_diff_wc = 0;
    for (k = 0; k < PTV_MAX_INPUT; k++)
        if ((g_plan_new >> k & 1) && (ret = layout_mark(k)) < 0) {
            if (ret == AVERROR(EAGAIN))
                av_log(NULL, AV_LOG_WARNING, "[PTV-LAYOUT] in%d no corrective restart: another channel on this source sees it "
                       "differently and has saved that\n", k);
            else
                av_log(NULL, AV_LOG_ERROR, "[PTV-LAYOUT] in%d no corrective restart, its layout cannot be written: %s\n", k,
                       av_err2str(ret));
            atomic_store_explicit(&g_layout_state, ret == AVERROR(EAGAIN) ? 5 : 4, memory_order_relaxed);
            return;
        }
    av_log(NULL, AV_LOG_WARNING, "[PTV-LAYOUT] corrective restart: exiting 5, the next start builds its outputs from the saved layout\n");
    fflush(NULL);
    _exit(5);
}

/* before the threads start: this run lacks the inputs of late; sig = what it puts out, live = the inputs it has, held =
 * those of its saved layouts */
void ptv_plan_arm(unsigned late, const char *sig, const char *live, const char *held)
{
    int k;
    for (k = 0; k < PTV_MAX_INPUT; k++)
        if ((late >> k & 1) && g_layout_dir && g_l[k].name[0]) {
            g_plan_late |= 1U << k;
            atomic_store_explicit(&g_l[k].late, 1, memory_order_relaxed);
        }
    if (!g_plan_late)
        return;
    if (!(g_plan_sig = av_strdup(sig)) || !(g_plan_live = av_strdup(live)) || !(g_plan_held = av_strdup(held))) {
        for (k = 0; k < PTV_MAX_INPUT; k++)
            atomic_store_explicit(&g_l[k].late, 0, memory_order_relaxed);
        g_plan_late = 0;
        return;
    }
    atomic_store_explicit(&g_layout_state, 1, memory_order_relaxed);
}

static void *layout_thread(void *arg)
{
    static char body[LAYOUT_BODY];
    pthread_mutex_lock(&g_lk);
    for (;;) {
        int k, change, cc, gen, ret, saved = 0;
        for (k = 0; k < PTV_MAX_INPUT && !g_l[k].job_set; k++) ;
        if (k == PTV_MAX_INPUT) {
            if (g_plan_diff_wc) {
                struct timespec ts;
                if (g_plan_saved == g_plan_late || av_gettime_relative() - g_plan_diff_wc >= g_batch_us) {
                    pthread_mutex_unlock(&g_lk);
                    plan_restart();
                    pthread_mutex_lock(&g_lk);
                    continue;
                }
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_sec++;
                pthread_cond_timedwait(&g_lc, &g_lk, &ts);
            } else
                pthread_cond_wait(&g_lc, &g_lk);
            continue;
        }
        memcpy(body, g_l[k].job, sizeof body);
        change = g_l[k].job_change;
        cc     = g_l[k].job_cc;
        gen    = g_l[k].job_gen;
        g_l[k].job_set = g_l[k].job_change = g_l[k].job_cc = 0;
        pthread_mutex_unlock(&g_lk);
        ret = layout_store(k, body, change, cc, gen, &saved);
        if (ret < 0) {
            if (change)
                atomic_store_explicit(&g_l[k].again, gen + 1, memory_order_relaxed);
            cannot(k, av_err2str(ret));
            if (atomic_load_explicit(&g_l[k].late, memory_order_relaxed))
                atomic_store_explicit(&g_layout_state, 4, memory_order_relaxed);
        } else if (saved && atomic_exchange_explicit(&g_l[k].late, 0, memory_order_relaxed)) {
            g_plan_saved |= 1U << k;
            *(g_l[k].restarted ? &g_plan_odd : &g_plan_new) |= (unsigned)(saved == 2) << k;
            plan_check();
        }
        pthread_mutex_lock(&g_lk);
    }
    return NULL;
}

/* input k's address, before the regulator replaces it by its loopback one: the input= line and the file's name (the
 * address in words + a checksum of the whole line). Only what selects the packets, as it was written, never the rest of
 * the URL (one source written in two ways has two files) */
void ptv_layout_input(int k, const char *url)
{
    static int started;
    static const char *const q[] = { "localport", "local_port", "localaddr", "local_rtpport", "localrtpport",
                                     "sources", "block", "connect" };
    const char *ts = getenv("PTV_TEST_LAYOUT_S");    /* TEST-ONLY: seconds for a first file; a change takes 3 times that */
    const char *p;
    char proto[16] = "", host[1024] = "", *c;
    int port = -1, i;
    pthread_t th;
    AVBPrint b;
    Layout *l;
    if (!g_layout_dir || k < 0 || k >= PTV_MAX_INPUT || !ptv_url_passive(url))
        return;
    l = &g_l[k];
    av_url_split(proto, sizeof proto, NULL, 0, host, sizeof host, &port, NULL, 0, url);
    av_bprint_init(&b, 0, sizeof l->input);
    av_bprintf(&b, "%s:%d", host, port);
    if (strcmp(proto, "udp"))
        av_bprintf(&b, " proto=%s", proto);
    for (p = strchr(url, '?'); p; p = strchr(p, '&')) {
        int n = strcspn(++p, "=&");
        for (i = 0; i < FF_ARRAY_ELEMS(q) && (n != strlen(q[i]) || strncmp(p, q[i], n)); i++) ;
        if (i < FF_ARRAY_ELEMS(q) || memchr(p, '%', n) || memchr(p, '+', n))   /* (a name written in escapes counts too) */
            av_bprintf(&b, " %.*s", (int)strcspn(p, "&"), p);
    }
    i = av_bprint_is_complete(&b) && strlen(url) < sizeof host;
    av_strlcpy(l->input, b.str, sizeof l->input);
    av_bprint_finalize(&b, NULL);
    if (!i || strlen(g_layout_dir) > 900) {
        cannot(k, "the address or the directory is too long");
        return;
    }
    for (c = l->input; *c; c++)
        if (*c < ' ') *c = '_';
    for (c = host; *c; c++)
        if (!plain(*c) || *c == ':' || *c == ',') *c = '_';
    snprintf(l->name, sizeof l->name, LAYOUT_PRE "%.100s_%d_%08x" LAYOUT_EXT, host, port, text_crc(l->input, strlen(l->input)));
    if (ts && atoi(ts) > 0) {
        g_first_us  = atoi(ts) * 1000000LL;
        g_change_us = 3 * g_first_us;
        g_again_us  = 2 * g_first_us;
        g_batch_us  = 3 * g_first_us;
    }
    if (!started++ && !g_plan_only) {
        if ((i = pthread_create(&th, NULL, layout_thread, NULL))) {
            cannot(k, av_err2str(AVERROR(i)));
            g_layout_dir = NULL;
            return;
        }
        pthread_detach(th);
    }
}

/* decode thread: a picture of input k as decoded; cc = with real EIA-608 data */
void ptv_layout_frame(int k, const AVFrame *f, int cc)
{
    if (k < 0 || k >= PTV_MAX_INPUT)
        return;
    if (cc)
        atomic_fetch_add_explicit(&g_l[k].cc_n, 1, memory_order_relaxed);
    atomic_store_explicit(&g_l[k].sar, f->sample_aspect_ratio.num > 0 && f->sample_aspect_ratio.den > 0 ?
                          (int64_t)f->sample_aspect_ratio.num << 32 | f->sample_aspect_ratio.den : 0, memory_order_relaxed);
    atomic_store_explicit(&g_l[k].geom, (int64_t)f->width << 32 | f->height, memory_order_relaxed);
    atomic_store_explicit(&g_l[k].geom_wc, av_gettime_relative(), memory_order_release);
}

/* the video moves to another stream (demux thread, ahead of its first packet) / its decoder is there (decode thread): what
 * was decoded before belongs to the old one, however long the queue is */
int ptv_layout_bind(int k)
{
    if (k < 0 || k >= PTV_MAX_INPUT)
        return 0;
    g_l[k].bind_wc = av_gettime_relative();
    return atomic_fetch_add_explicit(&g_l[k].bind_n, 1, memory_order_relaxed) + 1;
}

void ptv_layout_decoder(int k, int n)
{
    if (k < 0 || k >= PTV_MAX_INPUT)
        return;
    atomic_store_explicit(&g_l[k].geom, 0, memory_order_relaxed);
    atomic_store_explicit(&g_l[k].dec_n, n, memory_order_release);
}

/* the size of the bound video's pictures as decoded, 0 = none of this very stream yet */
static int64_t own_geom(Layout *l)
{
    return atomic_load_explicit(&l->dec_n, memory_order_acquire) == atomic_load_explicit(&l->bind_n, memory_order_relaxed) &&
           atomic_load_explicit(&l->geom_wc, memory_order_acquire) > l->bind_wc + 2000000 ?
           atomic_load_explicit(&l->geom, memory_order_relaxed) : 0;
}

static int add_stream(AVBPrint *b, AVFormatContext *f, Layout *l, int si, int bound, int best)
{
    AVStream *st = f->streams[si];
    const AVCodecParameters *p = st->codecpar;
    const AVDictionaryEntry *lg = av_dict_get(st->metadata, "language", NULL, 0);
    const char *type = av_get_media_type_string(p->codec_type), *c;
    int i, j, n = 0;
    av_bprintf(b, "stream pid=0x%x prog=", st->id);
    for (i = 0; i < (int)f->nb_programs; i++)
        for (j = 0; j < (int)f->programs[i]->nb_stream_indexes; j++)
            if ((int)f->programs[i]->stream_index[j] == si) {
                av_bprintf(b, "%s%d", n++ ? "," : "", f->programs[i]->id);
                break;
            }
    av_bprintf(b, "%s type=%s codec=%s lang=", n ? "" : "-", type ? type : "unknown", avcodec_get_name(p->codec_id));
    for (c = lg && lg->value[0] ? lg->value : "-"; *c; c++)
        av_bprint_chars(b, plain(*c) ? *c : '_', 1);
    av_bprintf(b, " disp=%d", st->disposition);
    if (p->codec_type == AVMEDIA_TYPE_VIDEO) {
        AVRational sar = av_guess_sample_aspect_ratio(f, st, NULL), fps = st->avg_frame_rate, rfps = st->r_frame_rate;
        int64_t geom = si == bound ? own_geom(l) : 0;
        int64_t gsar = geom ? atomic_load_explicit(&l->sar, memory_order_relaxed) : 0;
        int w = geom ? geom >> 32 : p->width, h = geom ? (int)(geom & 0x7fffffff) : p->height;
        if (gsar)
            sar = (AVRational){ gsar >> 32, gsar & 0x7fffffff };
        if (si == bound) {                       /* a PID born after the start has no rate: the picture it took over from had */
            if (fps.num > 0 || rfps.num > 0)
                l->fps = fps, l->rfps = rfps;
            fps = l->fps; rfps = l->rfps;
        }
        av_bprintf(b, " w=%d h=%d sar=%d:%d fps=%d/%d rfps=%d/%d fo=%d best=%d", w, h, sar.num, sar.den,
                   fps.num, fps.den, rfps.num, rfps.den,
                   p->field_order, best);
    } else if (p->codec_type == AVMEDIA_TYPE_AUDIO)
        av_bprintf(b, " ch=%d rate=%d", p->ch_layout.nb_channels, p->sample_rate);
    else if (p->extradata_size > 0) {            /* subtitle pages, teletext page list */
        if (p->extradata_size > 1024)
            return AVERROR(ENOSPC);
        av_bprintf(b, " xd=");
        for (i = 0; i < p->extradata_size; i++)
            av_bprintf(b, "%02x", p->extradata[i]);
    }
    av_bprintf(b, "\n");
    return 0;
}

/* a picture a start can be planned on: decodable here and of a known size */
static int usable(AVFormatContext *f, Layout *l, int si, int bound)
{
    const AVCodecParameters *p = f->streams[si]->codecpar;
    return p->codec_type == AVMEDIA_TYPE_VIDEO && avcodec_find_decoder(p->codec_id) &&
           ((p->width > 0 && p->height > 0) || (si == bound && own_geom(l)));
}

/* every stream of the source: by programme in the order of its PMT, then those in no programme — all of them without a
 * PMT, else only PSI / SI PIDs (the EIT): any other is gone from the PMT */
static int layout_body(AVBPrint *b, AVFormatContext *f, Layout *l, int bound)
{
    const AVCodec *dec = NULL;
    int order[256], n = 0, best = -1, i, j, k, si, ret = 0;
    for (i = 0; i < (int)f->nb_programs; i++)
        for (j = 0; j < (int)f->programs[i]->nb_stream_indexes; j++) {
            si = f->programs[i]->stream_index[j];
            for (k = 0; k < n && order[k] != si; k++) ;
            if (k == n && n == FF_ARRAY_ELEMS(order))
                return AVERROR(ENOSPC);
            if (k == n)
                order[n++] = si;
        }
    for (si = 0; si < (int)f->nb_streams; si++) {
        if (f->nb_programs && f->streams[si]->id >= 0x20)
            continue;
        for (k = 0; k < n && order[k] != si; k++) ;
        if (k == n && n == FF_ARRAY_ELEMS(order))
            return AVERROR(ENOSPC);
        if (k == n)
            order[n++] = si;
    }
    si = av_find_best_stream(f, AVMEDIA_TYPE_VIDEO, -1, -1, &dec, 0);   /* as resolve_plan asks */
    for (k = 0; k < n; k++)
        if (order[k] == si && usable(f, l, si, bound))
            best = si;
    for (k = 0; k < n && best < 0; k++)          /* that one left the PMT, or nothing of it is known */
        if (usable(f, l, order[k], bound))
            best = order[k];
    if (best < 0)
        return AVERROR_STREAM_NOT_FOUND;         /* no picture to remember (its PID may still run on without a PMT entry) */
    for (k = 0; k < n; k++)
        if ((ret = add_stream(b, f, l, order[k], bound, order[k] == best)) < 0)
            return ret;
    return av_bprint_is_complete(b) ? 0 : AVERROR(ENOSPC);
}

/* the demux thread, about once a second while packets arrive; v_last_wc = the bound video's last packet */
void ptv_layout_look(int k, AVFormatContext *f, int vstream, int64_t v_last_wc, int64_t now)
{
    AVBPrint b;
    Layout *l;
    int stage, ret, hole;
    if (!g_layout_dir || k < 0 || k >= PTV_MAX_INPUT || !(l = &g_l[k])->name[0])
        return;
    hole = now - atomic_exchange_explicit(&l->look_wc, now, memory_order_relaxed) > LAYOUT_HOLE_US ||   /* the source was gone */
           now - v_last_wc > LAYOUT_HOLE_US;
    if (vstream >= 0 && vstream < (int)f->nb_streams && (hole || l->bf != f || l->bst != f->streams[vstream])) {
        if (l->bf != f)
            l->fps = l->rfps = (AVRational){ 0, 1 };
        l->bf      = f;
        l->bst     = f->streams[vstream];
        l->bind_wc = now;
    }
    if (hole || vstream < 0 || vstream >= (int)f->nb_streams ||
        (f->streams[vstream]->codecpar->width <= 0 && !own_geom(l))) {
        /* no picture (or one of unknown size): not a layout to remember */
        if (l->since_wc)
            atomic_fetch_add_explicit(&l->gen, 1, memory_order_relaxed);
        l->since_wc = 0;
        return;
    }
    av_bprint_init(&b, 1024, LAYOUT_BODY);
    if ((ret = layout_body(&b, f, l, vstream)) < 0 && ret != AVERROR_STREAM_NOT_FOUND)
        cannot(k, "too many streams or stream data");
    if (ret < 0 || !l->since_wc || strcmp(b.str, l->cur)) {
        atomic_fetch_add_explicit(&l->gen, 1, memory_order_relaxed);
        av_strlcpy(l->cur, b.str, sizeof l->cur);
        l->since_wc = ret < 0 ? 0 : now;
        l->posted   = 0;
    }
    av_bprint_finalize(&b, NULL);
    if (!l->since_wc || now - v_last_wc > 2000000)   /* never from a picture that stands still */
        return;
    stage = now - l->since_wc >= g_change_us ? 2 : now - l->since_wc >= g_first_us ? 1 : 0;
    if (stage > l->posted || (stage && now - l->posted_wc >= g_again_us)) {
        int cc = atomic_load_explicit(&l->cc_n, memory_order_relaxed) >= 10;
        int gen = atomic_load_explicit(&l->gen, memory_order_relaxed);
        int change = (stage == 2 && (l->posted < 2 || atomic_exchange_explicit(&l->again, 0, memory_order_relaxed) == gen + 1)) ||
                     atomic_load_explicit(&l->late, memory_order_relaxed);
        pthread_mutex_lock(&g_lk);
        memcpy(l->job, l->cur, sizeof l->job);
        l->job_change = change || (l->job_set && l->job_change && l->job_gen == gen);   /* one still waiting stays a change */
        l->job_cc    |= cc;
        l->job_gen    = gen;
        l->job_set    = 1;
        pthread_cond_signal(&g_lc);
        pthread_mutex_unlock(&g_lk);
        l->posted    = stage;
        l->posted_wc = now;
    }
}

/* " key=value" of one line into v ("" = not there or too long) */
static void line_str(const char *line, int len, const char *key, char *v, int sz)
{
    const char *p = av_strnstr(line, key, len);
    int n = p ? strcspn(p += strlen(key), " \n") : 0;
    av_strlcpy(v, p && n < sz ? p : "", FFMIN(n, sz - 1) + 1);
}

/* one stream line as a stream of f; 0, or AVERROR_INVALIDDATA */
static int load_stream(AVFormatContext *f, const char *w, int len, int *best)
{
    char v[2100], prog[256], *p;
    enum AVMediaType type;
    const AVCodecDescriptor *cd;
    AVCodecParameters *c;
    AVStream *st;
    int i, num, den;
    line_str(w, len, " type=", v, sizeof v);
    for (type = AVMEDIA_TYPE_VIDEO; type < AVMEDIA_TYPE_NB && strcmp(av_get_media_type_string(type), v); type++) ;
    line_str(w, len, " codec=", v, sizeof v);
    cd = avcodec_descriptor_get_by_name(v);
    if (type == AVMEDIA_TYPE_NB || (cd && cd->type != type))
        return AVERROR_INVALIDDATA;
    if (!(st = avformat_new_stream(f, NULL)))
        return AVERROR(ENOMEM);
    st->time_base = (AVRational){ 1, 90000 };
    line_str(w, len, " pid=", v, sizeof v);
    st->id = strtol(v, NULL, 16);
    c = st->codecpar;
    c->codec_type = type;
    c->codec_id   = cd ? cd->id : AV_CODEC_ID_NONE;      /* none: a private stream lavf has no name for */
    line_str(w, len, " lang=", v, sizeof v);
    if (v[0] && strcmp(v, "-") && av_dict_set(&st->metadata, "language", v, 0) < 0)
        return AVERROR(ENOMEM);
    line_str(w, len, " disp=", v, sizeof v);
    st->disposition = atoi(v);
    if (type == AVMEDIA_TYPE_VIDEO) {
        c->width  = line_num(w, len, " w=", 16384);
        c->height = line_num(w, len, " h=", 16384);
        c->field_order = line_num(w, len, " fo=", AV_FIELD_BT);
        c->format = AV_PIX_FMT_YUV420P;
        line_str(w, len, " sar=", v, sizeof v);
        if (sscanf(v, "%d:%d", &num, &den) == 2 && num > 0 && den > 0)
            c->sample_aspect_ratio = st->sample_aspect_ratio = (AVRational){ num, den };
        line_str(w, len, " fps=", v, sizeof v);
        if (sscanf(v, "%d/%d", &num, &den) == 2 && num > 0 && den > 0)
            st->avg_frame_rate = (AVRational){ num, den };
        line_str(w, len, " rfps=", v, sizeof v);
        if (sscanf(v, "%d/%d", &num, &den) == 2 && num > 0 && den > 0)
            st->r_frame_rate = (AVRational){ num, den };
        if (line_num(w, len, " best=", 1))
            *best = st->index;
    } else if (type == AVMEDIA_TYPE_AUDIO) {
        c->sample_rate = line_num(w, len, " rate=", 768000);
        if ((num = line_num(w, len, " ch=", 64)))
            av_channel_layout_default(&c->ch_layout, num);
        if (num && c->sample_rate)
            c->format = AV_SAMPLE_FMT_FLTP;          /* (a -map 0:a:u asks for one) */
    } else {
        line_str(w, len, " xd=", v, sizeof v);
        num = strlen(v) / 2;
        if (num && !(c->extradata = av_mallocz(num + AV_INPUT_BUFFER_PADDING_SIZE)))
            return AVERROR(ENOMEM);
        c->extradata_size = num;
        for (i = 0; i < num; i++) {
            char x[3] = { v[2 * i], v[2 * i + 1], 0 };
            c->extradata[i] = strtol(x, NULL, 16);
        }
    }
    line_str(w, len, " prog=", prog, sizeof prog);
    for (p = prog; av_isdigit(*p); p += strspn(p, ",")) {
        num = strtol(p, &p, 10);
        if (!av_new_program(f, num))             /* (or the one already there) */
            return AVERROR(ENOMEM);
        av_program_add_stream_index(f, num, st->index);
    }
    return 0;
}

/* did input k's saved layout, as this start read it, have captions? (-cc_auto) */
int ptv_layout_captions(int k)
{
    return k >= 0 && k < PTV_MAX_INPUT && g_l[k].cc_known;
}

/* the caller does not build on the layout it loaded */
void ptv_layout_unused(int k)
{
    g_l[k].built = g_l[k].restarted = 0;
}

/* input k's saved layout as a format context that was never opened: it is only ever asked what the source carries (T-554
 * step 4). best = the picture a start without a -map picks. *restart = saved for this very start (the corrective restart).
 * NULL = no file, a damaged or an expired one */
AVFormatContext *ptv_layout_load(int k, int *best, int *restart)
{
    Layout *l;
    AVFormatContext *f = NULL;
    char path[1200], others[LAYOUT_MARKS], *buf, *w;
    struct stat sb = { 0 };
    time_t now = time(NULL);
    int n, len, ret = 0;
    *best = -1;
    *restart = 0;
    if (!g_layout_dir || k < 0 || k >= PTV_MAX_INPUT || !(l = &g_l[k])->name[0] || !(buf = av_malloc(LAYOUT_MAX)))
        return NULL;
    snprintf(path, sizeof path, "%s/%s", g_layout_dir, l->name);
    n = layout_read(path, l->input, buf, LAYOUT_MAX, &sb);
    if (n < 0 || now - sb.st_mtime > LAYOUT_EXPIRE_S) {
        if (n != AVERROR(ENOENT))
            av_log(NULL, AV_LOG_WARNING, "[PTV-LAYOUT] in%d the saved source layout is not used (%s): %s\n", k,
                   n < 0 ? av_err2str(n) : "older than 90 days", path);
        av_free(buf);
        return NULL;
    }
    marks(buf, others, sizeof others, restart);
    l->built     = body_crc(buf);
    l->restarted = *restart;
    if ((w = strstr(buf, "\ncaptions=")) && is_day(w + 10)) {
        char day[11];
        struct tm tm;
        const time_t old = now - LAYOUT_EXPIRE_S;
        if (gmtime_r(&old, &tm) && strftime(day, sizeof day, "%Y-%m-%d", &tm))
            l->cc_known = strncmp(w + 10, day, 10) >= 0;
    }
    if (!(f = avformat_alloc_context()))
        ret = AVERROR(ENOMEM);
    for (w = buf; !ret && *w; w += len + (w[len] == '\n')) {
        len = strcspn(w, "\n");
        if (av_strstart(w, "stream ", NULL))
            ret = load_stream(f, w, len, best);
    }
    if (!ret && *best < 0)
        ret = AVERROR_INVALIDDATA;
    if (ret < 0) {
        av_log(NULL, AV_LOG_WARNING, "[PTV-LAYOUT] in%d the saved source layout is not used (%s): %s\n", k, av_err2str(ret), path);
        avformat_free_context(f);
        f = NULL;
        l->cc_known = 0;
        ptv_layout_unused(k);
        *restart = 0;
    }
    av_free(buf);
    return f;
}
