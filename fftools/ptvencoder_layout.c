/*
 * ptvencoder — the saved source layout (2.4.1, T-554 step 3).
 *
 *   -layout_dir <dir>    one small text file per input address in <dir>: what the source carries, as the encoder sees it.
 *
 * A start without the source needs to know what the outputs will carry; the file is that memory (nothing reads it yet).
 * Every input writes its own file, a mosaic one per cell:
 *
 *   ptvlayout 1
 *   input=239.111.9.6:12345 if=10.0.0.5
 *   stream pid=0x100 prog=1 type=video codec=h264 lang=- disp=0 w=1920 h=1080 sar=1:1 fps=30000/1001 rfps=60000/1001 fo=1
 *   stream pid=0x101 prog=1 type=audio codec=aac lang=eng disp=0 ch=2 rate=48000
 *   stream pid=0x102 prog=1 type=data codec=scte_35 lang=- disp=0
 *   captions=2026-12-29
 *   end crc=0x1234abcd
 *
 * The demux thread takes a snapshot of its own format context once a second and only compares it; when it has stayed the
 * same for 60 s with the video flowing, a thread of its own does the file work (a slow disk never touches the channel).
 * No file yet, a damaged or an expired one: written then. A file that says something else is replaced only after 10
 * minutes of the new layout: an ad break on other tracks must not become the channel's layout. The same content is
 * written again once a day, so the file's date says when the source was last seen; files older than 90 days go.
 * Several channels may read one address: a lock per directory, the new file renamed over the old one, and what this
 * channel cannot know (a sound born after the start has no channel count here, captions nobody decodes) is taken over
 * from the file.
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

#define LAYOUT_MAX      16384                    /* bytes of one file */
#define LAYOUT_EXPIRE_S (90 * 86400LL)
#define LAYOUT_EXT      ".layout"

const char *g_layout_dir;                        /* -layout_dir (NULL = off) */

typedef struct Layout {
    char     name[256], input[320];              /* file name, the input= line's value; empty = this input has no file */
    char     cur[LAYOUT_MAX];                    /* the stream lines of the last look */
    int64_t  since_wc;                           /* cur unchanged since (0 = nothing seen) */
    int      posted;                             /* 0 nothing, 1 at 60 s, 2 at 10 min */
    int64_t  posted_wc;
    _Atomic int cc_n;                            /* pictures with real EIA-608 data since the last post */
    /* the job, under g_lk */
    char     job[LAYOUT_MAX];
    int      job_set, job_old, job_cc;           /* waiting; the layout is 10 min old; captions seen */
} Layout;

static Layout          g_l[PTV_MAX_INPUT];
static pthread_mutex_t g_lk = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_lc = PTHREAD_COND_INITIALIZER;
static int64_t         g_first_us = 60000000, g_change_us = 600000000, g_again_us = 3600000000LL;

static void clean(char *s)                       /* one word: file name / value characters only */
{
    for (; *s; s++)
        if (!strchr("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,:_-", *s))
            *s = '_';
}

/* the file's lines up to "end", checked: 0 = a whole file of this version for this input */
static int layout_read(const char *path, const char *input, char *buf, size_t sz, struct stat *sb)
{
    char want[400], *end;
    FILE *f = fopen(path, "r");
    size_t n;
    unsigned crc;
    if (!f)
        return AVERROR(errno);
    n = fread(buf, 1, sz - 1, f);
    buf[n] = 0;
    if (fstat(fileno(f), sb) < 0)
        n = 0;
    fclose(f);
    snprintf(want, sizeof want, "ptvlayout 1\ninput=%s\n", input);
    if (strncmp(buf, want, strlen(want)) || !(end = strstr(buf, "\nend crc=")) || sscanf(end + 9, "0x%x", &crc) != 1 ||
        crc != av_crc(av_crc_get_table(AV_CRC_32_IEEE), 0, buf, end + 1 - buf))
        return AVERROR_INVALIDDATA;
    end[1] = 0;
    return 0;
}

/* a stream line whose sound this channel does not know (ch=0) = the file's line for the same PID and codec */
static void take_known(char *body, size_t sz, const char *old)
{
    char out[LAYOUT_MAX] = "", *sp = NULL, *w, *copy = av_strdup(body);
    if (!copy)
        return;
    for (w = av_strtok(copy, "\n", &sp); w; w = av_strtok(NULL, "\n", &sp)) {
        const char *use = w, *o;
        int len = strlen(w);
        if (strstr(w, " ch=0 ")) {
            char key[256];                       /* pid, prog, type, codec, lang, disp: everything up to ch= */
            av_strlcpy(key, w, FFMIN(sizeof key, strstr(w, " ch=0 ") + 5 - w));
            if ((o = strstr(old, key))) {
                use = o;
                len = strcspn(o, "\n");
            }
        }
        av_strlcatf(out, sizeof out, "%.*s\n", len, use);
    }
    av_free(copy);
    av_strlcpy(body, out, sz);
}

/* files nobody has refreshed for 90 days (only ours, by their extension). Not when the clock looks wrong: a file from the
 * future, or no file at all younger than that */
static void layout_expire(const char *dir)
{
    DIR *d;
    struct dirent *e;
    int pass, young = 0;
    time_t now = time(NULL);
    for (pass = 0; pass < 2; pass++) {
        if (!(d = opendir(dir)))
            return;
        while ((e = readdir(d))) {
            char p[1200];
            struct stat sb;
            size_t n = strlen(e->d_name), x = strlen(LAYOUT_EXT);
            if (n <= x || strcmp(e->d_name + n - x, LAYOUT_EXT))
                continue;
            snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
            if (lstat(p, &sb) < 0 || !S_ISREG(sb.st_mode))
                continue;
            if (!pass) {
                if (sb.st_mtime > now + 86400) { closedir(d); return; }
                young |= now - sb.st_mtime < LAYOUT_EXPIRE_S;
            } else if (now - sb.st_mtime > LAYOUT_EXPIRE_S && !unlink(p))
                av_log(NULL, AV_LOG_INFO, "[PTV-LAYOUT] %s not seen for 90 days — deleted\n", e->d_name);
        }
        closedir(d);
        if (!young)
            return;
    }
}

/* one input's job: read, decide, write. Under the directory's lock */
static void layout_store(int k, char *body, int is_old, int cc)
{
    static int warned, expired;
    const Layout *l = &g_l[k];
    char path[1200], tmp[1240], lock[1100], old[LAYOUT_MAX] = "", new[LAYOUT_MAX + 512], day[16] = "-", *oc;
    const char *why;
    struct stat sb = { 0 };
    struct tm tm;
    time_t now = time(NULL);
    int fd, have, n;
    FILE *f;

    snprintf(path, sizeof path, "%s/%s", g_layout_dir, l->name);
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    snprintf(lock, sizeof lock, "%s/.lock", g_layout_dir);
    if ((fd = open(lock, O_RDWR | O_CREAT | O_CLOEXEC, 0644)) < 0 || flock(fd, LOCK_EX) < 0)
        goto fail;
    if (!expired++)
        layout_expire(g_layout_dir);
    have = !layout_read(path, l->input, old, sizeof old, &sb) && now - sb.st_mtime < LAYOUT_EXPIRE_S;
    if (have) {
        take_known(body, LAYOUT_MAX, old);
        if ((oc = strstr(old, "\ncaptions=")) && strlen(oc + 10) >= 11)
            av_strlcpy(day, oc + 10, 11);        /* kept: "not seen" never deletes what another channel saw */
    }
    if (cc && gmtime_r(&now, &tm))
        strftime(day, sizeof day, "%Y-%m-%d", &tm);
    n = snprintf(new, sizeof new, "ptvlayout 1\ninput=%s\n%scaptions=%s\n", l->input, body, day);
    if (n >= (int)sizeof new)
        goto out;
    if (!have)
        why = "saved";
    else if (!strcmp(old, new)) {
        if (now - sb.st_mtime < 86400 && now >= sb.st_mtime)
            goto out;
        why = NULL;                              /* the daily refresh */
    } else {
        const char *a = strstr(old, "\ncaptions="), *b = strstr(new, "\ncaptions=");
        if (a && a - old == b - new && !strncmp(old, new, a - old))
            why = old[a - old + 10] == '-' ? "captions seen, saved" : NULL;
        else if (!is_old)
            goto out;                            /* another layout, not for long enough */
        else
            why = "changed, saved";
    }
    if (!(f = fopen(tmp, "w")))
        goto fail;
    fprintf(f, "%send crc=0x%08x\n", new, av_crc(av_crc_get_table(AV_CRC_32_IEEE), 0, new, n));
    if (fflush(f) || fsync(fileno(f)) || fclose(f) || rename(tmp, path) < 0)
        goto fail;
    if (why)
        av_log(NULL, AV_LOG_INFO, "[PTV-LAYOUT] in%d source layout %s: %s/%s\n", k, why, g_layout_dir, l->name);
    warned = 0;
    goto out;
fail:
    if (!warned++)
        av_log(NULL, AV_LOG_WARNING, "[PTV-LAYOUT] in%d cannot save the source layout in %s: %s — the channel is not "
               "affected\n", k, g_layout_dir, av_err2str(AVERROR(errno)));
out:
    if (fd >= 0)
        close(fd);                               /* releases the lock */
}

static void *layout_thread(void *arg)
{
    static char body[LAYOUT_MAX];
    pthread_mutex_lock(&g_lk);
    for (;;) {
        int k, is_old, cc;
        for (k = 0; k < PTV_MAX_INPUT && !g_l[k].job_set; k++) ;
        if (k == PTV_MAX_INPUT) {
            pthread_cond_wait(&g_lc, &g_lk);
            continue;
        }
        memcpy(body, g_l[k].job, sizeof body);
        is_old = g_l[k].job_old;
        cc     = g_l[k].job_cc;
        g_l[k].job_set = g_l[k].job_cc = 0;
        pthread_mutex_unlock(&g_lk);
        layout_store(k, body, is_old, cc);
        pthread_mutex_lock(&g_lk);
    }
    return NULL;
}

/* input k's address, before the regulator replaces it by its loopback one: the file's name and its input= line. Never
 * more of the URL than the address, the interface and the source filter (an SRT passphrase stays out of the file) */
void ptv_layout_input(int k, const char *url)
{
    static int started;
    static const struct { const char *opt, *tag; } q[] = { { "localaddr", "if" }, { "sources", "src" }, { "block", "not" } };
    char host[128] = "", v[128], *name;
    const char *query;
    int port = -1, i;
    pthread_t th;
    const char *ts = getenv("PTV_TEST_LAYOUT_S");    /* TEST-ONLY: seconds for a first file; a change takes 3 times that */
    if (!g_layout_dir || k < 0 || k >= PTV_MAX_INPUT || !ptv_url_passive(url))
        return;
    av_url_split(NULL, 0, NULL, 0, host, sizeof host, &port, NULL, 0, url);
    clean(host);
    snprintf(g_l[k].input, sizeof g_l[k].input, "%s:%d", host, port);
    snprintf(g_l[k].name, sizeof g_l[k].name, "%s_%d", host, port);
    query = strchr(url, '?');
    for (i = 0; query && i < FF_ARRAY_ELEMS(q); i++)
        if (av_find_info_tag(v, sizeof v, q[i].opt, query) && v[0]) {
            clean(v);
            av_strlcatf(g_l[k].input, sizeof g_l[k].input, " %s=%s", q[i].tag, v);
            av_strlcatf(g_l[k].name, sizeof g_l[k].name, "_%s-%s", q[i].tag, v);
        }
    if (strlen(g_l[k].name) + strlen(LAYOUT_EXT) >= sizeof g_l[k].name - 8) {   /* ".tmp" must fit NAME_MAX too */
        g_l[k].name[0] = 0;
        return;
    }
    for (name = g_l[k].name; *name; name++)
        if (*name == ':' || *name == ',') *name = '_';
    av_strlcat(g_l[k].name, LAYOUT_EXT, sizeof g_l[k].name);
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
    if (g_layout_dir && k >= 0 && k < PTV_MAX_INPUT)
        atomic_fetch_add_explicit(&g_l[k].cc_n, 1, memory_order_relaxed);
}

static void add_stream(AVBPrint *b, const AVFormatContext *f, int si)
{
    const AVStream *st = f->streams[si];
    const AVCodecParameters *p = st->codecpar;
    const AVDictionaryEntry *lg = av_dict_get(st->metadata, "language", NULL, 0);
    const char *type = av_get_media_type_string(p->codec_type);
    char lang[64];
    int prog = -1, i, j;
    for (i = 0; i < (int)f->nb_programs && prog < 0; i++)
        for (j = 0; j < (int)f->programs[i]->nb_stream_indexes; j++)
            if ((int)f->programs[i]->stream_index[j] == si)
                prog = f->programs[i]->id;
    if (prog < 0 && f->nb_programs && st->id >= 0x20)
        return;                                  /* gone from the PMT; a PSI / SI PID (EIT) is in no programme */
    av_strlcpy(lang, lg && lg->value[0] ? lg->value : "-", sizeof lang);
    clean(lang);
    av_bprintf(b, "stream pid=0x%x prog=%d type=%s codec=%s lang=%s disp=%d", st->id, prog, type ? type : "unknown",
               avcodec_get_name(p->codec_id), lang, st->disposition);
    if (p->codec_type == AVMEDIA_TYPE_VIDEO)
        av_bprintf(b, " w=%d h=%d sar=%d:%d fps=%d/%d rfps=%d/%d fo=%d", p->width, p->height, p->sample_aspect_ratio.num,
                   p->sample_aspect_ratio.den, st->avg_frame_rate.num, st->avg_frame_rate.den, st->r_frame_rate.num,
                   st->r_frame_rate.den, p->field_order);
    else if (p->codec_type == AVMEDIA_TYPE_AUDIO)
        av_bprintf(b, " ch=%d rate=%d", p->ch_layout.nb_channels, p->sample_rate);
    else if (p->extradata_size > 0 && p->extradata_size <= 256) {   /* subtitle pages, teletext page list */
        av_bprintf(b, " xd=");
        for (i = 0; i < p->extradata_size; i++)
            av_bprintf(b, "%02x", p->extradata[i]);
    }
    av_bprintf(b, "\n");
}

/* the demux thread, about once a second while packets arrive; flowing = the bound video delivers */
void ptv_layout_look(int k, const AVFormatContext *f, int vstream, int flowing, int64_t now)
{
    AVBPrint b;
    Layout *l;
    int i, stage;
    if (!g_layout_dir || k < 0 || k >= PTV_MAX_INPUT || !(l = &g_l[k])->name[0])
        return;
    if (!flowing || vstream < 0 || vstream >= (int)f->nb_streams || f->streams[vstream]->codecpar->width <= 0) {
        l->since_wc = 0;                         /* no picture (or one of unknown size): not a layout to remember */
        return;
    }
    av_bprint_init(&b, 1024, LAYOUT_MAX);
    for (i = 0; i < (int)f->nb_streams; i++)
        add_stream(&b, f, i);
    if (!av_bprint_is_complete(&b))
        l->since_wc = 0;
    else if (!l->since_wc || strcmp(b.str, l->cur)) {
        av_strlcpy(l->cur, b.str, sizeof l->cur);
        l->since_wc = now;
        l->posted = 0;
    }
    av_bprint_finalize(&b, NULL);
    if (!l->since_wc)
        return;
    stage = now - l->since_wc >= g_change_us ? 2 : now - l->since_wc >= g_first_us ? 1 : 0;
    if (stage > l->posted || (stage && now - l->posted_wc >= g_again_us)) {
        int cc = atomic_exchange_explicit(&l->cc_n, 0, memory_order_relaxed) >= 10;
        l->posted    = stage;
        l->posted_wc = now;
        pthread_mutex_lock(&g_lk);
        memcpy(l->job, l->cur, sizeof l->job);
        l->job_old = stage == 2;
        l->job_cc |= cc;
        l->job_set = 1;
        pthread_cond_signal(&g_lc);
        pthread_mutex_unlock(&g_lk);
    }
}
