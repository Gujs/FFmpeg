/*
 * ptvencoder — the saved source layout (2.4.1, T-554 step 3).
 *
 *   -layout_dir <dir>    one small text file per input address in <dir>: what the source carries, as the encoder sees it.
 *
 * A start without the source needs to know what the outputs will carry; the file is that memory (nothing reads it yet).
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
 * last in lavf's list), prog= names every programme that carries the PID, best=1 the picture a start without a -map picks.
 *
 * The demux thread takes a snapshot of its own format context once a second and only compares it; when it has stayed the
 * same for 60 s with the video flowing (no hole of 10 s), a thread of its own does the file work: a slow disk never
 * touches the channel, and no stdio, whose locks an exit would wait for. No file yet, a damaged or an expired one:
 * written then. A file that says something else is replaced only after 10 minutes of the new layout, once per change: an
 * ad break on other tracks must not become the channel's layout, and two channels that read one address and see it
 * differently (an estimated rate) do not take turns. The same content is written again once a day, so the file's date
 * says when the source was last seen; files older than 90 days go. A lock per directory, the new file renamed over the
 * old one; what this channel cannot know (a sound born after the start has no channel count here, captions nobody
 * decodes) is taken over from the file.
 */

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include "ptvencoder.h"
#include "libavutil/avstring.h"
#include "libavutil/bprint.h"

#define LAYOUT_MAX      16384                    /* bytes of one file, the reader's limit */
#define LAYOUT_BODY     14000                    /* its stream lines */
#define LAYOUT_EXPIRE_S (90 * 86400LL)
#define LAYOUT_HOLE_US  10000000                 /* a longer hole in the video or the whole source starts the 60 s again */
#define LAYOUT_PRE      "ptv_"
#define LAYOUT_EXT      ".layout"
#define LAYOUT_HEAD     "ptvlayout 1\ninput="

const char *g_layout_dir;                        /* -layout_dir (NULL = off) */

typedef struct Layout {
    char     name[200], input[1024];             /* file name, the input= line's value; no name = this input has no file */
    char     cur[LAYOUT_BODY];                   /* the stream lines of the last look */
    int64_t  since_wc;                           /* cur unchanged since (0 = nothing seen) */
    int      posted;                             /* 0 nothing, 1 at 60 s, 2 at 10 min */
    int64_t  posted_wc;
    _Atomic int     gen;                         /* + 1 whenever cur or its continuity ends: an older job is void */
    _Atomic int64_t look_wc;                     /* the last look (packets arrive) */
    _Atomic int     cc_n;                        /* pictures with real EIA-608 data since the last post */
    /* the job, under g_lk */
    char     job[LAYOUT_BODY];
    int      job_set, job_change, job_cc, job_gen;   /* waiting; may replace another layout; captions seen */
} Layout;

static Layout          g_l[PTV_MAX_INPUT];
static pthread_mutex_t g_lk = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_lc = PTHREAD_COND_INITIALIZER;
static int64_t         g_first_us = 60000000, g_change_us = 600000000, g_again_us = 3600000000LL;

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

static int file_write(const char *path, const char *tmp, const char *s, int n)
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
    if (!ret && rename(tmp, path) < 0)
        ret = AVERROR(errno);
    if (ret)
        unlink(tmp);
    return ret;
}

/* the saved layout of this input, up to its "end" line: its length; AVERROR_INVALIDDATA = damaged, cut, another input's */
static int layout_read(const char *path, const char *input, char *buf, int sz, struct stat *sb)
{
    char want[sizeof(LAYOUT_HEAD) + sizeof(g_l[0].input) + 1], tail[32], *end;
    int n = file_read(path, buf, sz, sb);
    if (n < 0)
        return n;
    snprintf(want, sizeof want, LAYOUT_HEAD "%s\n", input);
    if (strncmp(buf, want, strlen(want)) || !(end = strstr(buf, "\nend crc=")))
        return AVERROR_INVALIDDATA;
    end++;
    snprintf(tail, sizeof tail, "end crc=0x%08x\n", text_crc(buf, end - buf));
    if (strcmp(end, tail))
        return AVERROR_INVALIDDATA;
    *end = 0;
    return end - buf;
}

/* the value of " key=" in one line, as a number */
static int line_num(const char *line, int len, const char *key)
{
    const char *p = av_strnstr(line, key, len);
    return p ? atoi(p + strlen(key)) : 0;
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
        nch = line_num(w, len, " ch=");
        rate = line_num(w, len, " rate=");
        codec = av_strnstr(w, " type=audio codec=", len);
        if (ch && codec && (!nch || !rate)) {
            cl = strcspn(codec + 12, " ") + 12;                       /* " type=audio codec=xxx" */
            for (o = old; *o; o += on + (o[on] == '\n')) {
                const char *oc;
                on = strcspn(o, "\n");
                if (strncmp(o, w, strcspn(w + 7, " ") + 8) || !(oc = av_strnstr(o, " type=audio codec=", on)) ||
                    strncmp(oc, codec, cl + 1))
                    continue;
                if (!nch)  nch  = line_num(o, on, " ch=");
                if (!rate) rate = line_num(o, on, " rate=");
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
static void layout_expire(const char *dir)
{
    DIR *d;
    struct dirent *e;
    int pass, young = 0, aged = 0;
    time_t now = time(NULL);
    for (pass = 0; pass < 2; pass++) {
        if (!(d = opendir(dir)))
            return;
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
                if (sb.st_mtime > now + 86400) { closedir(d); return; }
                if (now - sb.st_mtime > LAYOUT_EXPIRE_S) aged++; else young++;
            } else if (now - sb.st_mtime > LAYOUT_EXPIRE_S && !unlink(p))
                av_log(NULL, AV_LOG_INFO, "[PTV-LAYOUT] %s not seen for 90 days — deleted\n", e->d_name);
        }
        closedir(d);
        if (!aged || aged > young)
            return;
    }
}

/* one input's job, under the directory's lock. 0 = done or nothing to do */
static int layout_store(int k, char *body, int change, int cc, int gen)
{
    static int expired;
    static char old[LAYOUT_MAX], new[LAYOUT_MAX];    /* the writer thread's own */
    Layout *l = &g_l[k];
    char path[1200], tmp[1200], lock[1200], day[16] = "-", *oc;
    const char *why;
    struct stat sb = { 0 };
    struct tm tm;
    time_t now;
    int fd, have, n, ret = 0;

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
    if (atomic_load_explicit(&l->gen, memory_order_relaxed) != gen ||
        av_gettime_relative() - atomic_load_explicit(&l->look_wc, memory_order_relaxed) > LAYOUT_HOLE_US)
        goto out;                                /* the source changed or went while we waited; a steady one posts again */
    now = time(NULL);
    if (!expired++)
        layout_expire(g_layout_dir);
    ret = layout_read(path, l->input, old, sizeof old, &sb);
    if (ret < 0 && ret != AVERROR(ENOENT) && ret != AVERROR_INVALIDDATA)
        goto out;                                /* unreadable is not missing */
    have = ret >= 0 && now - sb.st_mtime < LAYOUT_EXPIRE_S;
    ret = 0;
    if (have) {
        if ((ret = take_known(body, old)) < 0)
            goto out;
        if ((oc = strstr(old, "\ncaptions=")) && strlen(oc + 10) >= 11)
            av_strlcpy(day, oc + 10, 11);        /* kept: "not seen" never deletes what another channel saw */
    }
    if (cc && gmtime_r(&now, &tm))
        strftime(day, sizeof day, "%Y-%m-%d", &tm);
    n = snprintf(new, sizeof new, LAYOUT_HEAD "%s\n%scaptions=%s\n", l->input, body, day);
    if (n >= (int)sizeof new - 32) {
        ret = AVERROR(ENOSPC);
        goto out;
    }
    if (!have)
        why = "saved";
    else if (!strcmp(old, new)) {
        if (now - sb.st_mtime < 86400 && now >= sb.st_mtime)
            goto out;
        why = NULL;                              /* the daily refresh */
    } else {
        const char *a = strstr(old, "\ncaptions="), *b = strstr(new, "\ncaptions=");
        if (a && b && a - old == b - new && !strncmp(old, new, a - old))
            why = a[10] == '-' ? "captions seen, saved" : NULL;
        else if (!change)
            goto out;                            /* another layout, not for long enough (or said once already) */
        else
            why = "changed, saved";
    }
    snprintf(new + n, sizeof new - n, "end crc=0x%08x\n", text_crc(new, n));
    ret = file_write(path, tmp, new, strlen(new));
    if (!ret && why)
        av_log(NULL, AV_LOG_INFO, "[PTV-LAYOUT] in%d source layout %s: %s/%s\n", k, why, g_layout_dir, l->name);
out:
    close(fd);                                   /* releases the lock */
    return ret;
}

static void *layout_thread(void *arg)
{
    static char body[LAYOUT_BODY];
    int warned = 0;
    pthread_mutex_lock(&g_lk);
    for (;;) {
        int k, change, cc, gen, ret;
        for (k = 0; k < PTV_MAX_INPUT && !g_l[k].job_set; k++) ;
        if (k == PTV_MAX_INPUT) {
            pthread_cond_wait(&g_lc, &g_lk);
            continue;
        }
        memcpy(body, g_l[k].job, sizeof body);
        change = g_l[k].job_change;
        cc     = g_l[k].job_cc;
        gen    = g_l[k].job_gen;
        g_l[k].job_set = g_l[k].job_change = g_l[k].job_cc = 0;
        pthread_mutex_unlock(&g_lk);
        if ((ret = layout_store(k, body, change, cc, gen)) < 0 && !warned++)
            av_log(NULL, AV_LOG_WARNING, "[PTV-LAYOUT] in%d cannot save the source layout in %s: %s — the channel is not "
                   "affected\n", k, g_layout_dir, av_err2str(ret));
        pthread_mutex_lock(&g_lk);
    }
    return NULL;
}

/* input k's address, before the regulator replaces it by its loopback one: the input= line and the file's name (the
 * address in words + a checksum of the whole line). Only what selects the packets, never the rest of the URL */
void ptv_layout_input(int k, const char *url)
{
    static int started;
    static const char *const q[] = { "localport", "localaddr", "sources", "block" };
    const char *ts = getenv("PTV_TEST_LAYOUT_S");    /* TEST-ONLY: seconds for a first file; a change takes 3 times that */
    const char *query;
    char host[128] = "", *v, *c;
    int port = -1, i;
    size_t un, len;
    pthread_t th;
    Layout *l;
    if (!g_layout_dir || k < 0 || k >= PTV_MAX_INPUT || !ptv_url_passive(url))
        return;
    l = &g_l[k];
    un = strlen(url) + 1;
    if (!(v = av_malloc(un)))
        return;
    av_url_split(NULL, 0, NULL, 0, host, sizeof host, &port, NULL, 0, url);
    len = snprintf(l->input, sizeof l->input, "%s:%d", host, port);
    query = strchr(url, '?');
    for (i = 0; query && i < FF_ARRAY_ELEMS(q); i++)
        if (av_find_info_tag(v, un, q[i], query) && v[0]) {
            for (c = v; *c; c++)
                if (*c <= ' ') *c = '_';
            len = av_strlcatf(l->input, sizeof l->input, " %s=%s", q[i], v);
        }
    av_free(v);
    for (c = host; *c; c++)
        if (!plain(*c) || *c == ':' || *c == ',') *c = '_';
    snprintf(l->name, sizeof l->name, LAYOUT_PRE "%s_%d_%08x" LAYOUT_EXT, host, port, text_crc(l->input, strlen(l->input)));
    if (len >= sizeof l->input || strlen(g_layout_dir) > 900) {
        av_log(NULL, AV_LOG_WARNING, "[PTV-LAYOUT] in%d: the address or the directory is too long — no layout saved\n", k);
        l->name[0] = 0;
        return;
    }
    if (ts && atoi(ts) > 0) {
        g_first_us  = atoi(ts) * 1000000LL;
        g_change_us = 3 * g_first_us;
        g_again_us  = 2 * g_first_us;
    }
    if (!started++) {
        if (pthread_create(&th, NULL, layout_thread, NULL)) {
            g_layout_dir = NULL;
            return;
        }
        pthread_detach(th);
    }
}

void ptv_layout_cc(int k)                        /* decode thread: a picture with real EIA-608 data */
{
    if (k >= 0 && k < PTV_MAX_INPUT)
        atomic_fetch_add_explicit(&g_l[k].cc_n, 1, memory_order_relaxed);
}

static int add_stream(AVBPrint *b, AVFormatContext *f, int si, int best)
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
        AVRational sar = av_guess_sample_aspect_ratio(f, st, NULL);
        av_bprintf(b, " w=%d h=%d sar=%d:%d fps=%d/%d rfps=%d/%d fo=%d best=%d", p->width, p->height, sar.num, sar.den,
                   st->avg_frame_rate.num, st->avg_frame_rate.den, st->r_frame_rate.num, st->r_frame_rate.den,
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

/* every stream of the source: by programme in the order of its PMT, then those in no programme — all of them without a
 * PMT, else only PSI / SI PIDs (the EIT): any other is gone from the PMT */
static int layout_body(AVBPrint *b, AVFormatContext *f)
{
    int best = av_find_best_stream(f, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0), i, j, a, c, si, ret = 0;
    for (i = 0; i < (int)f->nb_programs; i++)
        for (j = 0; j < (int)f->programs[i]->nb_stream_indexes; j++) {
            int seen = 0;
            si = f->programs[i]->stream_index[j];
            for (a = 0; a <= i && !seen; a++)
                for (c = 0; c < (int)f->programs[a]->nb_stream_indexes && !(a == i && c == j) && !seen; c++)
                    seen = (int)f->programs[a]->stream_index[c] == si;
            if (!seen && (ret = add_stream(b, f, si, si == best)) < 0)
                return ret;
        }
    for (si = 0; si < (int)f->nb_streams; si++) {
        int in = 0;
        for (i = 0; i < (int)f->nb_programs && !in; i++)
            for (j = 0; j < (int)f->programs[i]->nb_stream_indexes && !in; j++)
                in = (int)f->programs[i]->stream_index[j] == si;
        if (!in && (!f->nb_programs || f->streams[si]->id < 0x20) && (ret = add_stream(b, f, si, si == best)) < 0)
            return ret;
    }
    return av_bprint_is_complete(b) ? 0 : AVERROR(ENOSPC);
}

/* the demux thread, about once a second while packets arrive; v_last_wc = the bound video's last packet */
void ptv_layout_look(int k, AVFormatContext *f, int vstream, int64_t v_last_wc, int64_t now)
{
    AVBPrint b;
    Layout *l;
    int stage, ok;
    if (!g_layout_dir || k < 0 || k >= PTV_MAX_INPUT || !(l = &g_l[k])->name[0])
        return;
    if (now - atomic_exchange_explicit(&l->look_wc, now, memory_order_relaxed) > LAYOUT_HOLE_US ||   /* the source was gone */
        now - v_last_wc > LAYOUT_HOLE_US || vstream < 0 || vstream >= (int)f->nb_streams ||
        f->streams[vstream]->codecpar->width <= 0) {   /* no picture (or one of unknown size): not a layout to remember */
        if (l->since_wc)
            atomic_fetch_add_explicit(&l->gen, 1, memory_order_relaxed);
        l->since_wc = 0;
        return;
    }
    av_bprint_init(&b, 1024, LAYOUT_BODY);
    ok = layout_body(&b, f) >= 0;
    if (!ok || !l->since_wc || strcmp(b.str, l->cur)) {
        atomic_fetch_add_explicit(&l->gen, 1, memory_order_relaxed);
        av_strlcpy(l->cur, b.str, sizeof l->cur);
        l->since_wc = ok ? now : 0;
        l->posted   = 0;
    }
    av_bprint_finalize(&b, NULL);
    if (!l->since_wc)
        return;
    stage = now - l->since_wc >= g_change_us ? 2 : now - l->since_wc >= g_first_us ? 1 : 0;
    if (stage > l->posted || (stage && now - l->posted_wc >= g_again_us)) {
        int cc = atomic_exchange_explicit(&l->cc_n, 0, memory_order_relaxed) >= 10;
        pthread_mutex_lock(&g_lk);
        memcpy(l->job, l->cur, sizeof l->job);
        l->job_change = stage == 2 && l->posted < 2;
        l->job_cc    |= cc;
        l->job_gen    = atomic_load_explicit(&l->gen, memory_order_relaxed);
        l->job_set    = 1;
        pthread_cond_signal(&g_lc);
        pthread_mutex_unlock(&g_lk);
        l->posted    = stage;
        l->posted_wc = now;
    }
}
