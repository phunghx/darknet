// `darknet detector check`, `train` with a packed data cfg and `bench` through the command line (M2d2, .planmcp/spec-m2d2-model-train.md
// statements 20 to 26, and the one GPU row of statement 29). Run from the repository root through system() with -nogpu; the program is
// ./darknet (AY_DARKNET names another one: the mutant runs use it); the files are under obj/aytcli/. The parts that need another
// `self` for the validation child, or its own initial weights, call the library in a forked child.
//
//   20 check_ok       the pre-flight of a good list
//   21 check_refused  every refusal of the pre-flight, its line on stderr, nothing on stdout
//   22 train_refused  every refusal of the packed driver, nothing written under backup; the old driver unchanged
//   23 train_run      a run, its files, -steps and -resume, the resume after the end
//   24 guard          an image whose body is corrupt ends the process from a loader thread: status 1, not 0
//   25 validate       validation by a child `detector map`: the lines, the subset, AP and AP50, the best weights, failures
//   26 bench_cli      the lines of `detector bench`
//   29 gpu            cuda_mem_used_mib (a GPU build) or -1 (the CPU build)
//
// Oracles: the formats and messages are written here from the spec; the AP of a validation is the output of `darknet detector map` run by
// this program on the same weights and a subset written by hand; the parameter and FLOP counts are computed by hand below.
#include "darknet.h"
#include "ayolo_data.h"
#include "ayolo_train.h"
#include "map.h"

#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static int checks, fails;
static const char *cur = "";
static int finished;

static void bail(void)
{
    if (!finished) {
        printf("FAIL: the program exited before the end (a library call exited) in %s\n", cur);
        fflush(stdout);
        _exit(1);
    }
}

#define CHECK(cond, ...)                              \
    do {                                              \
        ++checks;                                     \
        if (!(cond)) {                                \
            ++fails;                                  \
            printf("FAIL %s: ", cur);                 \
            printf(__VA_ARGS__);                      \
            printf("\n");                             \
            fflush(stdout);                           \
        }                                             \
    } while (0)

#define D "obj/aytcli/"

static const char *bin(void)
{
    const char *e = getenv("AY_DARKNET");
    return e && e[0] ? e : "./darknet";
}

static char *slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    char *b;
    long n;
    if (len) *len = 0;
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    n = ftell(f);
    rewind(f);
    b = malloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) {
        free(b);
        fclose(f);
        return 0;
    }
    b[n] = 0;
    fclose(f);
    if (len) *len = (size_t)n;
    return b;
}

static char *text_of(const char *path)
{
    char *s = slurp(path, 0);
    return s ? s : strdup("");
}

static int exists(const char *path)
{
    struct stat sb;
    return stat(path, &sb) == 0;
}

static void putf(const char *path, const char *fmt, ...)
{
    FILE *f = fopen(path, "wb");
    va_list ap;
    if (!f) {
        printf("FAIL: cannot write %s\n", path);
        exit(2);
    }
    va_start(ap, fmt);
    vfprintf(f, fmt, ap);
    va_end(ap);
    fclose(f);
}

static int same_file(const char *a, const char *b)
{
    size_t na, nb;
    char *x = slurp(a, &na), *y = slurp(b, &nb);
    int r = x && y && na == nb && memcmp(x, y, na) == 0;
    free(x);
    free(y);
    return r;
}

static int sh(const char *fmt, ...)
{
    char cmd[4096];
    va_list ap;
    int st;
    va_start(ap, fmt);
    vsnprintf(cmd, sizeof cmd, fmt, ap);
    va_end(ap);
    st = system(cmd);
    if (st == -1 || !WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

// `<bin> detector <args> -nogpu`, stdout in D<tag>.out, stderr in D<tag>.err; the exit status
static int dn(const char *tag, const char *fmt, ...)
{
    char args[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(args, sizeof args, fmt, ap);
    va_end(ap);
    return sh("%s detector %s -nogpu > " D "%s.out 2> " D "%s.err < /dev/null", bin(), args, tag, tag);
}

static char *out_of(const char *tag)
{
    char p[256];
    snprintf(p, sizeof p, D "%s.out", tag);
    return text_of(p);
}

static char *err_of(const char *tag)
{
    char p[256];
    snprintf(p, sizeof p, D "%s.err", tag);
    return text_of(p);
}

static const char *tail(const char *s, size_t n) { return strlen(s) > n ? s + strlen(s) - n : s; }

// a line equal to `want` (without its LF) somewhere in s
static int has_line(const char *s, const char *want)
{
    size_t n = strlen(want);
    const char *p = s;
    while (p && *p) {
        const char *e = strchr(p, '\n');
        size_t len = e ? (size_t)(e - p) : strlen(p);
        if (len == n && !memcmp(p, want, n)) return 1;
        p = e ? e + 1 : 0;
    }
    return 0;
}

static int count_lines(const char *s)
{
    int n = 0;
    for (; *s; ++s) n += *s == '\n';
    return n;
}

static int dir_entries(const char *dir)
{
    return sh("test -z \"$(ls -A %s 2>/dev/null)\"", dir) == 0 ? 0 : 1;
}

// ---------------------------------------------------------------- fixtures
static void write_ppm(const char *path, int w, int h, uint32_t seed)
{
    FILE *f = fopen(path, "wb");
    int i, n = w * h * 3;
    if (!f) {
        printf("FAIL: cannot write %s\n", path);
        exit(2);
    }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (i = 0; i < n; ++i) {
        unsigned char b = (unsigned char)((seed * 31 + (uint32_t)i * 7 + (uint32_t)(i / (3 * w)) * 11) & 255);
        fwrite(&b, 1, 1, f);
    }
    fclose(f);
}

static const char *IMG[3] = {D "img/000000000001.ppm", D "img/000000000002.ppm", D "img/000000000003.ppm"};

// the tiny net of the training runs: 32 x 32, 3 classes (or `classes`), batch 4 in 2 subdivisions
static void write_net(const char *path, int size, int classes, int max_batches, const char *netextra, const char *detextra)
{
    FILE *f = fopen(path, "wb");
    int i;
    if (!f) {
        printf("FAIL: cannot write %s\n", path);
        exit(2);
    }
    fprintf(f, "[net]\n%sbatch=4\nsubdivisions=2\nwidth=%d\nheight=%d\nchannels=3\nmax_batches=%d\n", netextra, size, size, max_batches);
    if (!strstr(netextra, "adam")) fprintf(f, "adamw=1\n");
    if (!strstr(netextra, "learning_rate")) fprintf(f, "learning_rate=0.002\npolicy=cosine\nburn_in=1\nmin_lr=0.0002\n");
    if (!strstr(netextra, "ema=")) fprintf(f, "ema=0.9\n");
    fprintf(f, "B1=0.9\nB2=0.999\neps=0.00000001\ndecay=0.01\npower=1\n");
    for (i = 0; i < 3; ++i) fprintf(f, "\n[convolutional]\nbatch_normalize=1\nfilters=8\nsize=3\nstride=%d\npad=1\nactivation=silu\n", i < 2 ? 2 : 1);
    fprintf(f, "\n[convolutional]\nfilters=%d\nsize=1\nstride=1\npad=0\nactivation=linear\n", 4 + classes);
    fprintf(f, "\n[detect]\nclasses=%d\nmax=6\n%s", classes, detextra);
    fclose(f);
}

// a data cfg: extra first (the first occurrence of a key wins), then train, packed, classes, threads and backup = D bk_<tag> (emptied)
static void write_data(const char *tag, const char *extra, const char *skip)
{
    char dir[256], path[256];
    FILE *f;
    snprintf(dir, sizeof dir, D "bk_%s", tag);
    sh("rm -rf %s && mkdir -p %s", dir, dir);
    snprintf(path, sizeof path, D "%s.data", tag);
    f = fopen(path, "wb");
    if (!f) {
        printf("FAIL: cannot write %s\n", path);
        exit(2);
    }
    fputs(extra, f);
    if (!strstr(skip, "train")) fprintf(f, "train = " D "train.list\n");
    if (!strstr(skip, "packed")) fprintf(f, "packed = " D "p.ayl\n");
    if (!strstr(skip, "classes")) fprintf(f, "classes = 3\n");
    if (!strstr(skip, "threads")) fprintf(f, "threads = 2\n");
    if (!strstr(skip, "backup")) fprintf(f, "backup = %s\n", dir);
    fclose(f);
}

static void fixtures(void)
{
    mkdir("obj", 0777);
    sh("rm -rf " D);
    mkdir(D, 0777);
    mkdir(D "img", 0777);
    mkdir(D "img2", 0777);
    write_ppm(IMG[0], 40, 32, 1);
    write_ppm(IMG[1], 32, 48, 2);
    write_ppm(IMG[2], 48, 48, 3);
    write_ppm(D "img2/000000000001.ppm", 40, 32, 1);
    // five packed images, two of them (u1, u2) in no list
    putf(D "p.ayl", "AYL\t1\t1\t5\t3\t5\n"
                    "I\t000000000001.ppm\t40\t32\t1\nO\t0\t4\t4\t20\t20\t1\t4,4,20,4,20,20,4,20\n"
                    "I\t000000000002.ppm\t32\t48\t1\nO\t2\t2\t10\t30\t40\t1\t2,10,30,10,30,40,2,40\n"
                    "I\t000000000003.ppm\t48\t48\t1\nO\t1\t24\t24\t48\t48\t1\t24,24,48,24,48,48,24,48\n"
                    "I\tu1.ppm\t8\t8\t1\nO\t1\t0\t0\t8\t8\t1\t0,0,8,0,8,8\n"
                    "I\tu2.ppm\t8\t8\t1\nO\t1\t0\t0\t8\t8\t1\t0,0,8,0,8,8\n");
    putf(D "train.list", "%s\n%s\n%s\n", IMG[0], IMG[1], IMG[2]);
    write_net(D "tiny.cfg", 32, 3, 4, "", "");
}

// ================================================================ 20 check_ok
static void stmt20_check_ok(void)
{
    char *o, *e;
    int st;
    cur = "check_ok";
    putf(D "ok.data", "train = " D "train.list\npacked = " D "p.ayl\n");
    st = dn("ok", "check " D "ok.data");
    o = out_of("ok");
    e = err_of("ok");
    CHECK(st == 0, "exit %d: %s", st, e);
    CHECK(strcmp(o, "check: ok images=3 packed=5 unused=2\n") == 0, "stdout '%s'", o);
    CHECK(e[0] == 0, "stderr '%s'", e);
    free(o);
    free(e);
    // a list that names one path twice
    putf(D "rep.list", "%s\n%s\n%s\n%s\n", IMG[0], IMG[0], IMG[1], IMG[2]);
    putf(D "rep.data", "train = " D "rep.list\npacked = " D "p.ayl\nclasses = 3\n");
    st = dn("rep", "check " D "rep.data");
    o = out_of("rep");
    e = err_of("rep");
    CHECK(st == 0 && strcmp(o, "check: ok images=4 packed=5 unused=2\n") == 0 && e[0] == 0, "repeated path: exit %d, '%s' '%s'", st, o, e);
    free(o);
    free(e);
}

// ================================================================ 21 check_refused
static void check_case(const char *tag, const char *want, int nlines)
{
    char *o, *e;
    int st = dn(tag, "check " D "%s.data", tag);
    o = out_of(tag);
    e = err_of(tag);
    CHECK(st == 1, "%s: exit %d, want 1; stderr '%s'", tag, st, tail(e, 400));
    CHECK(o[0] == 0, "%s: stdout '%s'", tag, o);
    CHECK(has_line(e, want), "%s: stderr lacks the line '%s':\n%s", tag, want, tail(e, 600));
    if (nlines > 0) CHECK(count_lines(e) == nlines, "%s: %d stderr lines, want %d", tag, count_lines(e), nlines);
    free(o);
    free(e);
}

static void list_data(const char *tag, const char *list, const char *packed, const char *extra)
{
    char p[256], l[256];
    snprintf(l, sizeof l, D "%s.list", tag);
    putf(l, "%s", list);
    snprintf(p, sizeof p, D "%s.data", tag);
    putf(p, "train = %s\npacked = %s\n%s", l, packed, extra);
}

static void stmt21_check_refused(void)
{
    char buf[4096], want[1024];
    cur = "check_refused";
    // another size
    putf(D "size.ayl", "AYL\t1\t1\t1\t3\t1\nI\t000000000001.ppm\t64\t48\t1\nO\t0\t4\t4\t20\t20\t1\t4,4,20,4,20,20,4,20\n");
    snprintf(buf, sizeof buf, "%s\n", IMG[0]);
    list_data("size", buf, D "size.ayl", "");
    snprintf(want, sizeof want, "check: %s: is 40x32, the packed file says 64x48", IMG[0]);
    check_case("size", want, 0);
    list_data("missing", D "img/nothere.ppm\n", D "p.ayl", "");
    check_case("missing", "check: cannot open " D "img/nothere.ppm", 0);
    write_ppm(D "img/other.ppm", 8, 8, 4);
    list_data("notin", D "img/other.ppm\n", D "p.ayl", "");
    check_case("notin", "check: " D "img/other.ppm: is not in the packed file", 0);
    putf(D "img/x.jpg", "JUNK");
    putf(D "junk.ayl", "AYL\t1\t1\t1\t3\t1\nI\tx.jpg\t8\t8\t1\nO\t0\t0\t0\t8\t8\t1\t0,0,8,0,8,8\n");
    list_data("junk", D "img/x.jpg\n", D "junk.ayl", "");
    check_case("junk", "check: " D "img/x.jpg: cannot read the image header", 0);
    snprintf(buf, sizeof buf, "%s\n" D "img2/000000000001.ppm\n", IMG[0]);
    list_data("twice", buf, D "p.ayl", "");
    snprintf(want, sizeof want, "check: " D "img2/000000000001.ppm: basename also used by %s", IMG[0]);
    check_case("twice", want, 0);
    check_case("nodata", "check: cannot open " D "nodata.data", 0);
    putf(D "nolist.data", "train = " D "nothere.list\npacked = " D "p.ayl\n");
    check_case("nolist", "check: cannot open " D "nothere.list", 0);
    list_data("nopack", "x\n", D "nothere.ayl", "");
    check_case("nopack", "check: cannot open " D "nothere.ayl", 0);
    putf(D "notrain.data", "packed = " D "p.ayl\n");
    check_case("notrain", "check: " D "notrain.data has no key train", 0);
    putf(D "nopacked.data", "train = " D "train.list\n");
    check_case("nopacked", "check: " D "nopacked.data has no key packed", 0);
    // the packed reader's message, passed through
    putf(D "short.ayl", "AYL\t1\t1\t2\t3\t1\nI\ta.ppm\t8\t8\t1\nO\t0\t0\t0\t8\t8\t1\t0,0,8,0,8,8\n");
    list_data("short", "x\n", D "short.ayl", "");
    {
        ayolo_labels *L = 0;
        char msg[512] = "";
        CHECK(ayolo_labels_read(D "short.ayl", &L, msg, sizeof msg) != 0 && msg[0], "the truncated packed file is accepted by the reader");
        snprintf(want, sizeof want, "check: %s", msg);
        check_case("short", want, 0);
    }
    snprintf(buf, sizeof buf, "%s\n", IMG[0]);
    list_data("classes", buf, D "p.ayl", "classes = 4\n");
    check_case("classes", "check: classes: data 4, packed file 3", 0);
    list_data("empty", "", D "p.ayl", "");
    check_case("empty", "check: the list " D "empty.list holds no image", 0);
    // 25 bad images: 20 lines and the count
    {
        char *p = buf;
        int i;
        for (i = 0; i < 25; ++i) p += sprintf(p, D "img/bad%02d.ppm\n", i);
        list_data("many", buf, D "p.ayl", "");
        check_case("many", "check: 25 problems in 25 images", 21);
        {
            char *e = err_of("many");
            CHECK(has_line(e, "check: cannot open " D "img/bad00.ppm") && has_line(e, "check: cannot open " D "img/bad19.ppm") && !has_line(e, "check: cannot open " D "img/bad20.ppm"), "many: not the first 20 lines");
            free(e);
        }
    }
    // the positional count
    {
        const char *args[2] = {"check", "check " D "ok.data extra"};
        int k;
        for (k = 0; k < 2; ++k) {
            int st = dn("usage", "%s", args[k]);
            char *e = err_of("usage"), *o = out_of("usage");
            snprintf(want, sizeof want, "usage: %s detector check <data cfg>", bin());
            CHECK(st == 2 && has_line(e, want) && !o[0], "'%s': exit %d, stderr '%s'", args[k], st, tail(e, 300));
            free(e);
            free(o);
        }
    }
}

// ================================================================ 22 train_refused
// a refusal: status 1, a `train: ` line holding `word`, stdout empty, nothing under backup
static void refused(const char *tag, const char *net, const char *extra_args, const char *word)
{
    char *o, *e, *line, dir[256];
    int st, hit = 0;
    st = dn(tag, "train " D "%s.data %s %s", tag, net, extra_args);
    o = out_of(tag);
    e = err_of(tag);
    for (line = e; line && *line;) {
        char *end = strchr(line, '\n');
        if (!strncmp(line, "train: ", 7)) {
            if (end) *end = 0;
            hit = hit || strstr(line, word) != 0;
            if (end) *end = '\n';
        }
        line = end ? end + 1 : 0;
    }
    CHECK(st == 1, "%s: exit %d, want 1; stderr: %s", tag, st, tail(e, 400));
    CHECK(hit, "%s: no 'train: ' line with '%s': %s", tag, word, tail(e, 400));
    CHECK(o[0] == 0, "%s: stdout '%s'", tag, tail(o, 200));
    snprintf(dir, sizeof dir, D "bk_%s", tag);
    if (strncmp(tag, "state", 5)) CHECK(dir_entries(dir) == 0, "%s: something was written under backup", tag);
    free(o);
    free(e);
}

static void stmt22_train_refused(void)
{
    static const struct { const char *key; const char *hi; } KEYS[9] = {
        {"classes", "2147483647"}, {"seed", "2147483647"}, {"threads", "256"},      {"save_every", "2147483647"}, {"log_every", "2147483647"},
        {"close_mosaic", "4"},     {"val_every", "2147483647"}, {"valid_max", "2147483647"}, {"mask_maxdets", "2147483647"}};
    static const char *bad[4] = {"5x", "", "-1", "2147483648"};
    int k, j;
    cur = "train_refused";
    // every key missing
    write_data("notrain", "", "train");
    refused("notrain", D "tiny.cfg", "", "has no key train");
    write_data("noclasses", "", "classes");
    refused("noclasses", D "tiny.cfg", "", "has no key classes");
    write_data("nobackup", "", "backup");
    refused("nobackup", D "tiny.cfg", "", "has no key backup");
    // malformed and out of range
    for (k = 0; k < 9; ++k)
        for (j = 0; j < 4; ++j) {
            char tag[64], extra[128], word[128];
            snprintf(tag, sizeof tag, "k%d_%d", k, j);
            snprintf(extra, sizeof extra, "%s = %s\n", KEYS[k].key, bad[j]);
            write_data(tag, extra, strcmp(KEYS[k].key, "classes") ? (strcmp(KEYS[k].key, "threads") ? "" : "threads") : "classes");
            snprintf(word, sizeof word, "%s must be an integer from ", KEYS[k].key);
            refused(tag, D "tiny.cfg", "", word);
        }
    {
        static const char *range[5][2] = {{"threads = 0", "threads must be an integer from 1 to 256"},
                                          {"threads = 257", "threads must be an integer from 1 to 256"},
                                          {"log_every = 0", "log_every must be an integer from 1 to 2147483647"},
                                          {"classes = 0", "classes must be an integer from 1 to "},
                                          {"close_mosaic = 5", "close_mosaic must be an integer from 0 to 4"}};
        for (k = 0; k < 5; ++k) {
            char tag[64], extra[128];
            snprintf(tag, sizeof tag, "r%d", k);
            snprintf(extra, sizeof extra, "%s\n", range[k][0]);
            write_data(tag, extra, k < 2 ? "threads" : (k == 3 ? "classes" : ""));
            refused(tag, D "tiny.cfg", "", range[k][1]);
        }
    }
    write_data("iou", "iou_type = boxes\n", "");
    refused("iou", D "tiny.cfg", "", "iou_type boxes must be bbox or segm");
    write_data("mosaic", "mosaic = 2\n", "");
    refused("mosaic", D "tiny.cfg", "", "mosaic");
    // backup: a missing directory, a file, not writable
    write_data("bkmissing", "backup = " D "no/such/dir\n", "backup");
    refused("bkmissing", D "tiny.cfg", "", "is not a directory");
    putf(D "afile", "x\n");
    write_data("bkfile", "backup = " D "afile\n", "backup");
    refused("bkfile", D "tiny.cfg", "", "is not a directory");
    {
        const char *ro = D "readonly";
        mkdir(ro, 0555);
        chmod(ro, 0555);
        // root writes into a directory of mode 555: use a file system that refuses even root
        if (sh("touch %s/probe 2>/dev/null", ro) == 0) {
            sh("rm -f %s/probe", ro);
            ro = "/proc";
        }
        {
            char extra[256];
            snprintf(extra, sizeof extra, "backup = %s\n", ro);
            write_data("bkro", extra, "backup");
            refused("bkro", D "tiny.cfg", "", "is not writable");
        }
        chmod(D "readonly", 0755);
    }
    // state files
    write_data("state1", "", "");
    putf(D "bk_state1/tiny_last.state", "old\n");
    refused("state1", D "tiny.cfg", "", D "bk_state1/tiny_last.state exists: pass -resume to continue that run, or remove it");
    CHECK(sh("test \"$(cat " D "bk_state1/tiny_last.state)\" = old && test \"$(ls " D "bk_state1)\" = tiny_last.state") == 0, "state1: the backup changed");
    write_data("resnone", "", "");
    refused("resnone", D "tiny.cfg", "-resume", "-resume");
    putf(D "w.weights", "x");
    write_data("state2", "", "");
    putf(D "bk_state2/tiny_last.state", "old\n");
    refused("state2", D "tiny.cfg", D "w.weights -resume", "-resume");
    write_data("state3", "", "");
    putf(D "bk_state3/tiny_last.state", "old\n");
    refused("state3", D "tiny.cfg", "-resume -clear", "-clear");
    // nets
    write_net(D "sgd.cfg", 32, 3, 4, "adam=0\nadamw=0\nmomentum=0\n", "");
    write_data("sgd", "", "");
    refused("sgd", D "sgd.cfg", "", "adam");
    putf(D "conn.cfg", "[net]\nbatch=2\nwidth=32\nheight=32\nchannels=3\nadamw=1\nlearning_rate=0.001\npolicy=constant\nmax_batches=4\n\n"
                       "[convolutional]\nfilters=2\nsize=3\nstride=4\npad=1\nactivation=silu\n\n[connected]\noutput=448\nactivation=linear\n\n"
                       "[detect]\nclasses=3\nmax=6\n");
    {
        // a [connected] before the head: give it a picture again through a [route] to a conv of the right size
        putf(D "conn.cfg", "[net]\nbatch=2\nwidth=32\nheight=32\nchannels=3\nadamw=1\nlearning_rate=0.001\npolicy=constant\nmax_batches=4\n\n"
                           "[convolutional]\nfilters=2\nsize=3\nstride=4\npad=1\nactivation=silu\n\n[connected]\noutput=16\nactivation=linear\n\n"
                           "[route]\nlayers=0\n\n[convolutional]\nfilters=7\nsize=1\nstride=1\npad=0\nactivation=linear\n\n[detect]\nclasses=3\nmax=6\n");
    }
    write_data("conn", "", "");
    refused("conn", D "conn.cfg", "", "[convolutional]");
    write_net(D "rand.cfg", 32, 3, 4, "", "random=1\n");
    write_data("rand", "", "");
    refused("rand", D "rand.cfg", "", "random");
    putf(D "last.cfg", "[net]\nbatch=2\nwidth=32\nheight=32\nchannels=3\nadamw=1\nlearning_rate=0.001\npolicy=constant\nmax_batches=4\n\n"
                       "[convolutional]\nfilters=7\nsize=1\nstride=4\npad=0\nactivation=linear\n\n[detect]\nclasses=3\nmax=6\n\n"
                       "[convolutional]\nfilters=2\nsize=1\nstride=1\npad=0\nactivation=linear\n");
    write_data("last", "", "");
    refused("last", D "last.cfg", "", "[detect]");
    write_data("gpus", "", "");
    refused("gpus", D "tiny.cfg", "-gpus 0,1", "-gpus");
    write_data("stabc", "", "");
    refused("stabc", D "tiny.cfg", "-steps abc", "-steps");
    write_data("st0", "", "");
    refused("st0", D "tiny.cfg", "-steps 0", "-steps");
    write_data("nocfg", "", "");
    refused("nocfg", D "nothere.cfg", "", "cannot open " D "nothere.cfg");
    write_data("now", "", "");
    refused("now", D "tiny.cfg", D "nothere.weights", "cannot open " D "nothere.weights");
    write_data("cls", "classes = 4\n", "classes");
    refused("cls", D "tiny.cfg", "", "pre-flight failed");
    // validation keys
    putf(D "names.txt", "a\nb\nc\n");
    putf(D "gt.tsv", "MAPGT\t1\t2\t1\t0\n1\t40\t32\n2\t32\t48\n1\n");
    {
        char x[512];
        snprintf(x, sizeof x, "val_every = 5\ngt = " D "gt.tsv\nnames = " D "names.txt\n");
        write_data("novalid", x, "");
        refused("novalid", D "tiny.cfg", "", "has no key valid");
        snprintf(x, sizeof x, "val_every = 5\nvalid = " D "train.list\nnames = " D "names.txt\n");
        write_data("nogt", x, "");
        refused("nogt", D "tiny.cfg", "", "has no key gt");
        snprintf(x, sizeof x, "val_every = 5\nvalid = " D "train.list\ngt = " D "gt.tsv\n");
        write_data("nonames", x, "");
        refused("nonames", D "tiny.cfg", "", "has no key names");
        // image 3 of the list is not in the ground truth
        snprintf(x, sizeof x, "val_every = 5\nvalid = " D "train.list\ngt = " D "gt.tsv\nnames = " D "names.txt\n");
        write_data("noid", x, "");
        refused("noid", D "tiny.cfg", "", "image id 3 is not in the file");
    }
    // the pre-flight: a missing image
    putf(D "bad.list", "%s\n" D "img/gone.ppm\n", IMG[0]);
    write_data("pre", "train = " D "bad.list\n", "train");
    refused("pre", D "tiny.cfg", "", "pre-flight failed");
    {
        char *e = err_of("pre");
        CHECK(has_line(e, "check: cannot open " D "img/gone.ppm") && strstr(e, "check: 1 problems in 2 images") != 0, "pre: the check lines are missing: %s", tail(e, 400));
        free(e);
    }
    // OLD BEHAVIOUR: no packed key takes train_detector, which exits 0 from file_error on a missing list
    putf(D "old.data", "train = " D "nothere.list\nbackup = " D "\n");
    {
        // train_detector (unchanged) calls cuda_set_device(gpu_index) on a GPU build, so it cannot run with -nogpu there: use the GPU
#ifdef GPU
        int st = sh("%s detector train " D "old.data " D "tiny.cfg > " D "old.out 2> " D "old.err < /dev/null", bin());
#else
        int st = dn("old", "train " D "old.data " D "tiny.cfg");
#endif
        char *e = err_of("old");
        CHECK(st == 0 && strstr(e, "Couldn't open file: " D "nothere.list") != 0 && strstr(e, "train: ") == 0, "old behaviour: exit %d, stderr %s", st, tail(e, 300));
        free(e);
    }
}

// ================================================================ 23 train_run
static int log_line_ok(const char *line)
{
    size_t b, m;
    double ep, lo, bx, cl, mk, lr, mos, ips, wt;
    int mem, used = 0;
    char again[512];
    if (sscanf(line, "batch %zu/%zu epoch %lf loss %lf box %lf cls %lf mask %lf lr %lf mos %lf ips %lf wait %lf mem %d%n", &b, &m, &ep, &lo, &bx, &cl, &mk, &lr, &mos, &ips, &wt, &mem, &used) != 12 || line[used]) return 0;
    snprintf(again, sizeof again, "batch %zu/%zu epoch %.3f loss %.5f box %.5f cls %.5f mask %.5f lr %.6g mos %.2f ips %.1f wait %.3f mem %d", b, m, ep, lo, bx, cl, mk, lr, mos, ips, wt, mem);
    return strcmp(again, line) == 0;
}

static void check_log_lines(const char *what, const char *out, int want)
{
    char *s = strdup(out), *p, *e;
    int n = 0;
    for (p = s; *p; p = e + 1) {
        e = strchr(p, '\n');
        if (!e) break;
        *e = 0;
        if (strncmp(p, "batch ", 6)) continue;
        CHECK(log_line_ok(p), "%s: log line '%s'", what, p);
        ++n;
    }
    CHECK(n == want, "%s: %d log lines, want %d", what, n, want);
    free(s);
}

static void stmt23_train_run(void)
{
    static const char *files[6] = {"tiny_last.weights", "tiny_last.state", "tiny_2.weights", "tiny_4.weights", "tiny_final.weights", "tiny_log.csv"};
    char *o, *e, p[256], q[256];
    int st, i;
    cur = "train_run";
    write_data("run", "save_every = 2\nlog_every = 2\n", "");
    st = dn("run", "train " D "run.data " D "tiny.cfg");
    o = out_of("run");
    e = err_of("run");
    CHECK(st == 0, "exit %d: %s", st, tail(e, 600));
    for (i = 0; i < 6; ++i) {
        snprintf(p, sizeof p, D "bk_run/%s", files[i]);
        CHECK(exists(p), "no %s", p);
    }
    CHECK(same_file(D "bk_run/tiny_last.weights", D "bk_run/tiny_4.weights") && same_file(D "bk_run/tiny_last.weights", D "bk_run/tiny_final.weights"), "_last, _4 and _final differ");
    CHECK(strlen(o) > 27 && strcmp(tail(o, 27), "train: finished at batch 4\n") == 0, "stdout ends '%s'", tail(o, 60));
    CHECK(sh("ls " D "bk_run/*.tmp >/dev/null 2>&1") != 0, "a tmp file is left");
    CHECK(strstr(e, "process ended") == 0, "the guard spoke after a normal end: %s", tail(e, 200));
    check_log_lines("run", o, 2);
    free(o);
    free(e);
    // -steps 2, then -resume -steps 2: the same final files as the uninterrupted run
    write_data("two", "save_every = 2\nlog_every = 2\n", "");
    st = dn("two", "train " D "two.data " D "tiny.cfg -steps 2");
    o = out_of("two");
    CHECK(st == 0 && strcmp(tail(o, 35), "train: stopped at batch 2 (-steps)\n") == 0, "-steps 2: exit %d, stdout ends '%s'", st, tail(o, 60));
    CHECK(!exists(D "bk_two/tiny_final.weights"), "-steps wrote _final.weights");
    free(o);
    st = dn("two", "train " D "two.data " D "tiny.cfg -resume -steps 2");
    o = out_of("two");
    CHECK(st == 0 && strcmp(tail(o, 27), "train: finished at batch 4\n") == 0, "-resume -steps 2: exit %d, stdout ends '%s'", st, tail(o, 60));
    check_log_lines("resumed", o, 1);
    free(o);
    for (i = 0; i < 3; ++i) {
        const char *f = i == 0 ? "tiny_final.weights" : i == 1 ? "tiny_last.state" : "tiny_last.weights";
        snprintf(p, sizeof p, D "bk_run/%s", f);
        snprintf(q, sizeof q, D "bk_two/%s", f);
        CHECK(same_file(p, q), "%s differs between the interrupted and the uninterrupted run", f);
    }
    // after the end
    sh("cp -R " D "bk_two " D "bk_two.copy");
    st = dn("two", "train " D "two.data " D "tiny.cfg -resume");
    o = out_of("two");
    CHECK(st == 0 && has_line(o, "train: already at batch 4 of 4"), "resume after the end: exit %d, '%s'", st, tail(o, 100));
    CHECK(sh("diff -r " D "bk_two " D "bk_two.copy >/dev/null 2>&1") == 0, "the resume after the end wrote something");
    free(o);
}

// ================================================================ 24 guard
static void stmt24_guard(void)
{
    char *e;
    int st;
    struct stat sb;
    cur = "guard";
    {
        image im = make_image(48, 48, 3);
        int i;
        for (i = 0; i < 48 * 48 * 3; ++i) im.data[i] = (float)((i * 2654435761u >> 24) & 255) / 255.f;
        save_image_options(im, D "img/broken", PNG, 0);
        free_image(im);
    }
    CHECK(stat(D "img/broken.png", &sb) == 0 && sb.st_size > 1000, "no PNG to break");
    CHECK(truncate(D "img/broken.png", sb.st_size / 2) == 0, "cannot truncate the PNG");
    putf(D "broken.ayl", "AYL\t1\t1\t1\t3\t1\nI\tbroken.png\t48\t48\t1\nO\t0\t4\t4\t20\t20\t1\t4,4,20,4,20,20,4,20\n");
    putf(D "broken.list", D "img/broken.png\n");
    write_data("guard", "train = " D "broken.list\npacked = " D "broken.ayl\n", "train packed");
    st = dn("guard", "check " D "guard.data");
    CHECK(st == 0, "the header of the broken PNG does not pass the pre-flight (%d)", st);
    st = dn("guard", "train " D "guard.data " D "tiny.cfg");
    e = err_of("guard");
    CHECK(st == 1, "exit %d, want 1", st);
    CHECK(has_line(e, "train: the process ended at batch 0 before the run was done"), "stderr: %s", tail(e, 400));
    free(e);
    // 64 loader threads that all meet the corrupt image at once: every run ends with status 1 and says it once (one atexit handler is
    // not enough: a second thread's exit(0) can end the process while the first is still in the handler)
    putf(D "guard64.cfg", "[net]\nbatch=64\nsubdivisions=1\nwidth=32\nheight=32\nchannels=3\nadamw=1\nlearning_rate=0.001\npolicy=constant\nmax_batches=2\n\n"
                          "[convolutional]\nfilters=7\nsize=1\nstride=4\npad=0\nactivation=linear\n\n[detect]\nclasses=3\nmax=6\n");
    write_data("guard64", "threads = 64\ntrain = " D "broken.list\npacked = " D "broken.ayl\n", "train packed threads");
    {
        int k, wrong_status = 0, wrong_lines = 0, runs = 25;
        for (k = 0; k < runs; ++k) {
            const char *p;
            int n = 0;
            st = dn("guard64", "train " D "guard64.data " D "guard64.cfg");
            e = err_of("guard64");
            for (p = e; (p = strstr(p, "train: the process ended at batch 0 before the run was done")) != 0; ++p) ++n;
            wrong_status += st != 1;
            wrong_lines += n != 1;
            free(e);
            sh("rm -f " D "bk_guard64/*");
        }
        CHECK(wrong_status == 0, "64 threads: %d of %d runs did not exit 1", wrong_status, runs);
        CHECK(wrong_lines == 0, "64 threads: %d of %d runs did not print the line exactly once", wrong_lines, runs);
    }
}

// ================================================================ 25 validate
// 80 classes (detector map writes COCO category ids). The head is made constant: zero weights, class 0 logit +5, others -10, tw = th = ln 2,
// so every cell predicts an 8 x 8 box at its centre (4i + 2, 4j + 2) on the 32 x 32 net, score sigmoid(5) for class 0 only.
static void write_const_head(const char *cfg, const char *weights)
{
    int save = dup(2), fd = open("/dev/null", O_WRONLY), i;
    network *net;
    layer *h;
    fflush(stderr);
    dup2(fd, 2);
    close(fd);
    srand(1);
    net = parse_network_cfg((char *)cfg);
    h = &net->layers[3];
    for (i = 0; i < h->nweights; ++i) h->weights[i] = 0;
    for (i = 0; i < h->n; ++i) h->biases[i] = i < 2 ? 0 : i < 4 ? 0.6931472f : i == 4 ? 5.f : -10.f;
    save_weights(net, (char *)weights);
    fflush(stderr);
    dup2(save, 2);
    close(save);
    free_network(net);
}

typedef struct {
    int n;
    long batch[8];
    int ok[8];
    double ap[8], ap50[8], secs[8], best[8];
} vals_t;

// the val lines of a stdout and the CSV, parsed and re-formatted
static void read_vals(const char *what, const char *out, const char *csv, vals_t *v)
{
    char *s = strdup(out), *p, *e, *c = text_of(csv), *row;
    const char *head = "batch,epoch,ap,ap50,secs,best\n";
    memset(v, 0, sizeof *v);
    for (p = s; *p && v->n < 8; p = e + 1) {
        size_t b;
        double ap, ap50, secs, best;
        int used = 0;
        char again[512];
        e = strchr(p, '\n');
        if (!e) break;
        *e = 0;
        if (strncmp(p, "val batch ", 10)) continue;
        if (sscanf(p, "val batch %zu ap %lf ap50 %lf secs %lf best %lf%n", &b, &ap, &ap50, &secs, &best, &used) == 5 && !p[used]) {
            snprintf(again, sizeof again, "val batch %zu ap %.4f ap50 %.4f secs %.1f best %.4f", b, ap, ap50, secs, best);
            CHECK(strcmp(again, p) == 0, "%s: val line not in the format: '%s'", what, p);
            v->ok[v->n] = 1;
            v->ap[v->n] = ap;
            v->ap50[v->n] = ap50;
            v->secs[v->n] = secs;
            v->best[v->n] = best;
        } else {
            CHECK(sscanf(p, "val batch %zu FAILED: %n", &b, &used) == 1 && used > 0 && p[used], "%s: val line '%s'", what, p);
        }
        v->batch[v->n++] = (long)b;
    }
    free(s);
    CHECK(strncmp(c, head, strlen(head)) == 0, "%s: val CSV header: '%.40s'", what, c);
    row = strlen(c) >= strlen(head) ? c + strlen(head) : c;
    {
        int k = 0;
        for (p = row; *p; p = e + 1) {
            char *f[6];
            int nf = 0;
            char *q;
            e = strchr(p, '\n');
            if (!e) break;
            *e = 0;
            for (q = p; nf < 6; ++nf) {
                f[nf] = q;
                q = strchr(q, ',');
                if (!q) {
                    ++nf;
                    break;
                }
                *q++ = 0;
            }
            CHECK(nf == 6 && k < v->n && atol(f[0]) == v->batch[k], "%s: val CSV row %d (%d fields)", what, k, nf);
            if (nf == 6 && k < v->n) {
                if (v->ok[k])
                    CHECK(fabs(atof(f[2]) - v->ap[k]) < 5e-5 && fabs(atof(f[3]) - v->ap50[k]) < 5e-5 && fabs(atof(f[5]) - v->best[k]) < 5e-5, "%s: val CSV row %d values %s %s %s", what, k, f[2], f[3], f[5]);
                else
                    CHECK(f[2][0] == 0 && f[3][0] == 0, "%s: a failed validation has AP '%s' '%s'", what, f[2], f[3]);
                CHECK(fabs(atof(f[1]) - v->batch[k] * 4 / 3.0) < 5e-4, "%s: epoch %s", what, f[1]);
            }
            ++k;
        }
        CHECK(k == v->n, "%s: %d CSV rows for %d val lines", what, k, v->n);
    }
    free(c);
}

// the library driver with its own `self` in a fresh process (this program run again with --drive: a child forked after the parent touched
// CUDA could not use it); stdout and stderr to D<tag>.out / .err
static const char *self_path;
static int drive(const char *tag, const char *data, const char *cfg, const char *weights, const char *self)
{
    char o[256], e[256];
    pid_t pid;
    int st = 0;
    snprintf(o, sizeof o, D "%s.out", tag);
    snprintf(e, sizeof e, D "%s.err", tag);
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if (pid == 0) {
        struct rlimit rl = {0, 0};
        int fo, fe;
        finished = 1;
        setrlimit(RLIMIT_CORE, &rl);
        fo = open(o, O_WRONLY | O_CREAT | O_TRUNC, 0666);
        fe = open(e, O_WRONLY | O_CREAT | O_TRUNC, 0666);
        dup2(fo, 1);
        dup2(fe, 2);
        execl(self_path, self_path, "--drive", data, cfg, weights ? weights : "", self, (char *)0);
        _exit(125);
    }
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

// the AP and AP50 that `detector map` prints for a weights file on the first two images
static int map_oracle(const char *cfg, const char *weights, double *ap, double *ap50)
{
    char *o, *line2;
    int st;
    // the first two images of the validation list (valid_max 2)
    putf(D "oracle.list", D "v/000000000001.ppm\n" D "v/000000000002.ppm\n");
    putf(D "oracle.tsv", "MAPGT\t1\t2\t2\t2\n1\t32\t32\n2\t32\t32\n1\n2\n1\t1\t6.5\t6.0\t8.0\t8.0\t64.0\t0\n2\t1\t14.5\t14.0\t8.0\t8.0\t64.0\t0\n");
    mkdir(D "oracle", 0777);
    putf(D "oracle.data", "classes = 80\nnames = " D "names80.txt\nvalid = " D "oracle.list\ngt = " D "oracle.tsv\nresults = " D "oracle\n");
    st = dn("oracle", "map " D "oracle.data %s %s", cfg, weights);
    o = out_of("oracle");
    line2 = strchr(o, '\n');
    if (st != 0 || !line2 || !strrchr(o, '=')) {
        free(o);
        return -1;
    }
    *line2++ = 0;
    {
        char *l2end = strchr(line2, '\n');
        if (l2end) *l2end = 0;
    }
    *ap = atof(strrchr(o, '=') + 1);
    *ap50 = atof(strrchr(line2, '=') + 1);
    free(o);
    return 0;
}

static void stmt25_validate(void)
{
    char *o, *e, extra[1024];
    int st, i;
    vals_t v;
    cur = "validate";
    // three 32 x 32 images (ids 1, 2, 3), 80 classes; the ground truth holds a box near a predicted one for images 1 and 2 and one far from
    // every prediction for image 3, which valid_max 2 must leave out
    mkdir(D "v", 0777);
    {
        FILE *f = fopen(D "names80.txt", "wb");
        for (i = 0; i < 80; ++i) fprintf(f, "c%d\n", i);
        fclose(f);
    }
    {
        const char *old[3] = {IMG[0], IMG[1], IMG[2]};
        (void)old;
    }
    write_ppm(D "v/000000000001.ppm", 32, 32, 5);
    write_ppm(D "v/000000000002.ppm", 32, 32, 6);
    write_ppm(D "v/000000000003.ppm", 32, 32, 7);
    putf(D "v.list", D "v/000000000001.ppm\n" D "v/000000000002.ppm\n" D "v/000000000003.ppm\n");
    putf(D "v.ayl", "AYL\t1\t0\t3\t80\t3\nI\t000000000001.ppm\t32\t32\t1\nO\t0\t6\t6\t14\t14\t0\nI\t000000000002.ppm\t32\t32\t1\nO\t0\t14\t14\t22\t22\t0\n"
                    "I\t000000000003.ppm\t32\t32\t1\nO\t1\t2\t2\t30\t30\t0\n");
    putf(D "vgt.tsv", "MAPGT\t1\t3\t2\t3\n1\t32\t32\n2\t32\t32\n3\t32\t32\n1\n2\n1\t1\t6.5\t6.0\t8.0\t8.0\t64.0\t0\n2\t1\t14.5\t14.0\t8.0\t8.0\t64.0\t0\n"
                      "3\t1\t20.0\t3.0\t11.0\t3.0\t33.0\t0\n");
    // lr 0: the weights that matter never move, so the AP at batch 4 ties the AP at batch 2
    write_net(D "val.cfg", 32, 80, 4, "learning_rate=0\npolicy=constant\nmin_lr=0\n", "");
    write_const_head(D "val.cfg", D "val_init.weights");
    snprintf(extra, sizeof extra, "val_every = 2\nsave_every = 2\nlog_every = 2\nvalid = " D "v.list\ngt = " D "vgt.tsv\nnames = " D "names80.txt\nvalid_max = 2\n"
                                  "train = " D "v.list\npacked = " D "v.ayl\nclasses = 80\n");
    write_data("val", extra, "train packed classes");
    st = dn("val", "train " D "val.data " D "val.cfg " D "val_init.weights -clear");
    o = out_of("val");
    e = err_of("val");
    CHECK(st == 0, "exit %d: %s", st, tail(e, 800));
    read_vals("val", o, D "bk_val/val_val.csv", &v);
    CHECK(v.n == 2 && v.batch[0] == 2 && v.batch[1] == 4 && v.ok[0] && v.ok[1], "validations: %d (batches %ld %ld)", v.n, v.batch[0], v.batch[1]);
    {
        map_gt *g = 0;
        char err[256] = "";
        int ni = 0, nc = 0, na = 0;
        if (map_gt_read(D "bk_val/val_val.tsv", &g, err, sizeof err) == 0) {
            map_gt_counts(g, &ni, &nc, &na);
            map_gt_free(g);
        }
        CHECK(ni == 2 && nc == 2 && na == 2, "the validation ground truth holds %d images, %d categories, %d boxes (%s)", ni, nc, na, err);
    }
    if (v.n == 2 && v.ok[0] && v.ok[1]) {
        double ap = -9, ap50 = -9;
        CHECK(map_oracle(D "val.cfg", D "bk_val/val_2.weights", &ap, &ap50) == 0, "the oracle map failed");
        CHECK(ap > 0 && ap50 > ap, "the oracle AP %.3f and AP50 %.3f do not separate the two", ap, ap50);
        CHECK(fabs(v.ap[0] - ap) <= 5e-4 && fabs(v.ap50[0] - ap50) <= 5e-4, "batch 2: AP %.4f AP50 %.4f, detector map gives %.3f %.3f", v.ap[0], v.ap50[0], ap, ap50);
        CHECK(fabs(v.best[0] - v.ap[0]) < 5e-5 && fabs(v.best[1] - v.ap[0]) < 5e-5 && fabs(v.ap[1] - v.ap[0]) < 5e-5, "best %.4f %.4f, AP %.4f %.4f", v.best[0], v.best[1], v.ap[0], v.ap[1]);
        CHECK(v.secs[0] >= 0, "secs %g", v.secs[0]);
    }
    // the best weights are those of batch 2 (the first of a tie), not those of batch 4
    CHECK(same_file(D "bk_val/val_best.weights", D "bk_val/val_2.weights"), "_best.weights is not _2.weights");
    CHECK(!same_file(D "bk_val/val_2.weights", D "bk_val/val_4.weights"), "the weights of batches 2 and 4 are equal (the tie check is empty)");
    CHECK(!same_file(D "bk_val/val_best.weights", D "bk_val/val_4.weights"), "a tie replaced the best weights");
    CHECK(!exists(D "bk_val/val_val.tmp"), "the validation weights are left");
    free(o);
    free(e);
    // a resumed run keeps the best AP of its checkpoint: the tie at batch 4 does not replace the best weights of batch 2
    write_data("vres", extra, "train packed classes");
    st = dn("vres", "train " D "vres.data " D "val.cfg " D "val_init.weights -clear -steps 2");
    CHECK(st == 0, "resume validation, first part: exit %d", st);
    st = dn("vres", "train " D "vres.data " D "val.cfg -resume");
    o = out_of("vres");
    CHECK(st == 0, "resume validation, second part: exit %d", st);
    // the resumed process prints the validation of batch 4 only; the CSV keeps the row of batch 2
    CHECK(strstr(o, "val batch 4 ap ") != 0 && strstr(o, "val batch 2 ") == 0, "the resumed run's val lines: %s", tail(o, 300));
    {
        char *c = text_of(D "bk_vres/val_val.csv"), *p;
        int rows = 0;
        for (p = c; *p; ++p) rows += *p == '\n';
        CHECK(rows == 3 && strstr(c, "\n2,") && strstr(c, "\n4,"), "the validation CSV after the resume: %s", c);
        free(c);
    }
    CHECK(same_file(D "bk_vres/val_best.weights", D "bk_vres/val_2.weights") && !same_file(D "bk_vres/val_best.weights", D "bk_vres/val_4.weights"), "after the resume _best.weights is not the one of batch 2");
    free(o);
    // a validation that improves the best AP between two checkpoints is committed at once (review of M2d2): the fake child answers the
    // first validation (batch 3) with AP 0.9 and kills the training process during the second (batch 6); no checkpoint is due before batch 7
    {
        char kx[1024], *r;
        write_net(D "valk.cfg", 32, 80, 7, "learning_rate=0\npolicy=constant\nmin_lr=0\n", "");
        write_const_head(D "valk.cfg", D "valk_init.weights");
        putf(D "fake_map.sh", "#!/bin/sh\nn=$(cat " D "fake_count 2>/dev/null || echo 0)\nn=$((n+1))\necho $n > " D "fake_count\n"
                              "if [ $n -ge 2 ]; then kill -9 $PPID; sleep 5; exit 1; fi\n"
                              "echo ' Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.900'\n"
                              "echo ' Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.950'\n");
        chmod(D "fake_map.sh", 0755);
        unlink(D "fake_count");
        snprintf(kx, sizeof kx, "val_every = 3\nsave_every = 100\nlog_every = 100\n%s", extra);
        write_data("vkill", kx, "train packed classes");
        st = drive("vkill", D "vkill.data", D "valk.cfg", D "valk_init.weights", D "fake_map.sh");
        CHECK(st == -1, "the fake validation child did not kill the run (exit %d)", st);
        CHECK(exists(D "bk_vkill/valk_last.state") && exists(D "bk_vkill/valk_3.weights") && same_file(D "bk_vkill/valk_best.weights", D "bk_vkill/valk_3.weights"),
              "the better validation of batch 3 left no checkpoint of batch 3 behind (state %d, _3.weights %d)", exists(D "bk_vkill/valk_last.state"), exists(D "bk_vkill/valk_3.weights"));
        st = dn("vkill", "train " D "vkill.data " D "valk.cfg -resume");
        r = out_of("vkill");
        CHECK(st == 0, "resume after the kill: exit %d: %s", st, tail(r, 400));
        CHECK(strstr(r, "val batch 3 ") == 0 && strstr(r, "val batch 6 ap ") != 0 && strstr(r, "best 0.9000") != 0, "the resumed run does not keep the best AP 0.9: %s", tail(r, 400));
        CHECK(same_file(D "bk_vkill/valk_best.weights", D "bk_vkill/valk_3.weights"), "the resumed run replaced the best weights of batch 3");
        CHECK(!exists(D "bk_vkill/valk_6.weights"), "a validation that did not improve the AP wrote a checkpoint of batch 6");
        free(r);
    }
    // a child that fails: the run goes on to the end with status 0
    putf(D "exit3.sh", "#!/bin/sh\nexit 3\n");
    chmod(D "exit3.sh", 0755);
    {
        static const char *self[2] = {D "exit3.sh", D "nothing/here"};
        for (i = 0; i < 2; ++i) {
            char tag[32], data[64], csv[96], p[96];
            snprintf(tag, sizeof tag, "fail%d", i);
            write_data(tag, extra, "train packed classes");
            snprintf(data, sizeof data, D "%s.data", tag);
            st = drive(tag, data, D "val.cfg", D "val_init.weights", self[i]);
            o = out_of(tag);
            CHECK(st == 0, "self %s: exit %d", self[i], st);
            snprintf(csv, sizeof csv, D "bk_%s/val_val.csv", tag);
            read_vals(tag, o, csv, &v);
            CHECK(v.n == 2 && !v.ok[0] && !v.ok[1], "self %s: %d validations, ok %d %d", self[i], v.n, v.ok[0], v.ok[1]);
            CHECK(strstr(o, "val batch 2 FAILED: ") != 0 && has_line(o, "train: finished at batch 4"), "self %s: %s", self[i], tail(o, 300));
            snprintf(p, sizeof p, D "bk_%s/val_best.weights", tag);
            CHECK(!exists(p), "self %s: a failed validation wrote best weights", self[i]);
            free(o);
        }
    }
    // ema 0 validates the raw weights
    write_net(D "val0.cfg", 32, 80, 2, "learning_rate=0\npolicy=constant\nmin_lr=0\nema=0\n", "");
    write_const_head(D "val0.cfg", D "val0_init.weights");
    write_data("val0", extra, "train packed classes");
    st = dn("val0", "train " D "val0.data " D "val0.cfg " D "val0_init.weights -clear");
    o = out_of("val0");
    e = err_of("val0");
    CHECK(st == 0, "ema 0: exit %d: %s", st, tail(e, 800));
    read_vals("val0", o, D "bk_val0/val0_val.csv", &v);
    if (v.n == 1 && v.ok[0]) {
        double ap = -9, ap50 = -9;
        CHECK(map_oracle(D "val0.cfg", D "bk_val0/val0_2.weights", &ap, &ap50) == 0 && fabs(v.ap[0] - ap) <= 5e-4 && fabs(v.ap50[0] - ap50) <= 5e-4 && ap > 0, "ema 0: AP %.4f AP50 %.4f, map %.3f %.3f", v.ap[0], v.ap50[0], ap, ap50);
        CHECK(same_file(D "bk_val0/val0_best.weights", D "bk_val0/val0_2.weights"), "ema 0: the best weights");
    } else {
        CHECK(0, "ema 0: %d validations (ok %d)", v.n, v.ok[0]);
    }
    free(o);
    free(e);
}

// ================================================================ 26 bench_cli
// The tiny net at 160 x 160, 3 classes: convolutions 3->8 s2 (80x80), 8->8 s2 (40x40), 8->8 (40x40), 8->7 1x1 (40x40).
// parameters: (3*8*9 + 8 + 8) + (8*8*9 + 16) + (8*8*9 + 16) + (8*7 + 7) = 232 + 592 + 592 + 63 = 1479
// multiply-adds: 216*80*80 + 576*40*40 * 2 + 56*40*40 = 1382400 + 1843200 + 89600 = 3315200; GFLOPs 2 * 3315200 / 1e9 = 0.0066304
static int bench_lines(const char *out, double *ips, double *hours50, double *hours100, long *images, const char *cfg, const char *what)
{
    char *s = strdup(out), *line[12], *p;
    int n = 0, used;
    char want[512];
    double mean, mn, mx, wait, host, other;
    int threads, warm, steps;
    for (p = strtok(s, "\n"); p && n < 12; p = strtok(0, "\n")) line[n++] = p;
    CHECK(n == 9, "%s: %d lines, want 9:\n%s", what, n, out);
    if (n != 9) {
        free(s);
        return -1;
    }
    snprintf(want, sizeof want, "bench: net %s 160x160 batch 4 subdivisions 2 classes 3 plane 0 params 1479 gflops 0.007", cfg);
    CHECK(strcmp(line[0], want) == 0, "%s: line 1 '%s'", what, line[0]);
    used = 0;
    CHECK(sscanf(line[1], "bench: threads %d warmup %d steps %d gpu cpu%n", &threads, &warm, &steps, &used) == 3 && used > 0 && !line[1][used] && threads == 2 && warm == 1 && steps == 3, "%s: line 2 '%s'", what, line[1]);
    used = 0;
    CHECK(sscanf(line[2], "bench: images_per_s %lf%n", ips, &used) == 1 && !line[2][used] && *ips > 0, "%s: line 3 '%s'", what, line[2]);
    used = 0;
    CHECK(sscanf(line[3], "bench: step_s mean %lf min %lf max %lf%n", &mean, &mn, &mx, &used) == 3 && !line[3][used] && mn <= mean && mean <= mx, "%s: line 4 '%s'", what, line[3]);
    used = 0;
    CHECK(sscanf(line[4], "bench: wait_s mean %lf%n", &wait, &used) == 1 && !line[4][used] && wait >= 0, "%s: line 5 '%s'", what, line[4]);
    used = 0;
    CHECK(sscanf(line[5], "bench: host_loss_s mean %lf%n", &host, &used) == 1 && !line[5][used] && host >= 0 && host <= mean + 5e-4, "%s: line 6 '%s'", what, line[5]);
    used = 0;
    CHECK(sscanf(line[6], "bench: other_s mean %lf%n", &other, &used) == 1 && !line[6][used] && other >= -1e-3, "%s: line 7 '%s'", what, line[6]);
    // other = step - wait - host loss
    CHECK(fabs(other - (mean - wait - host)) <= 1.2e-3, "%s: other %.4f, step %.3f - wait %.4f - host %.4f", what, other, mean, wait, host);
    CHECK(strcmp(line[7], "bench: gpu_mem_mib -1") == 0, "%s: line 8 '%s'", what, line[7]);
    used = 0;
    CHECK(sscanf(line[8], "bench: projected_hours epochs 50 %lf epochs 100 %lf images %ld%n", hours50, hours100, images, &used) == 3 && !line[8][used], "%s: line 9 '%s'", what, line[8]);
    free(s);
    return 0;
}

static void stmt26_bench_cli(void)
{
    char *o, *e;
    int st;
    double ips = 0, h50 = 0, h100 = 0;
    long images = 0;
    cur = "bench_cli";
    write_net(D "bench.cfg", 160, 3, 100, "", "");
    write_data("bench", "", "");
    st = dn("bench", "bench " D "bench.data " D "bench.cfg 3 -warmup 1");
    o = out_of("bench");
    e = err_of("bench");
    CHECK(st == 0, "exit %d: %s", st, tail(e, 600));
    if (bench_lines(o, &ips, &h50, &h100, &images, D "bench.cfg", "bench") == 0 && ips > 0.05) {
        double lo50 = 118287.0 * 50 / (ips + 0.05) / 3600, hi50 = 118287.0 * 50 / (ips - 0.05) / 3600;
        double lo100 = 118287.0 * 100 / (ips + 0.05) / 3600, hi100 = 118287.0 * 100 / (ips - 0.05) / 3600;
        CHECK(images == 118287 && h50 >= lo50 - 0.051 && h50 <= hi50 + 0.051 && h100 >= lo100 - 0.051 && h100 <= hi100 + 0.051, "projected %.1f %.1f for %ld images at %.1f images/s", h50, h100, images, ips);
    }
    CHECK(dir_entries(D "bk_bench") == 0, "bench wrote under backup");
    free(o);
    free(e);
    // -epoch_images changes the count and the hours; without -warmup the warm-up is 2
    st = dn("bench", "bench " D "bench.data " D "bench.cfg 2 -epoch_images 1000");
    o = out_of("bench");
    CHECK(st == 0, "-epoch_images: exit %d", st);
    {
        char *p = strstr(o, "bench: projected_hours"), *q = strstr(o, "bench: images_per_s ");
        double i2 = q ? atof(q + 20) : 0;
        CHECK(strstr(o, "bench: threads 2 warmup 2 steps 2 gpu cpu\n") != 0, "default warmup: %s", o);
        CHECK(p && q && sscanf(p, "bench: projected_hours epochs 50 %lf epochs 100 %lf images %ld", &h50, &h100, &images) == 3 && images == 1000 && h100 <= 1000.0 * 100 / (i2 - 0.05) / 3600 + 0.051 &&
                  h100 >= 1000.0 * 100 / (i2 + 0.05) / 3600 - 0.051,
              "-epoch_images 1000: %s", o);
    }
    free(o);
    // a loader much slower than the step (large sources, one thread, mosaic): the wait is large, and step = wait + host loss + other
    {
        static const char *big[3] = {D "img/000000000011.ppm", D "img/000000000012.ppm", D "img/000000000013.ppm"};
        double mean = 0, mn = 0, mx = 0, wait = -1, host = -1, other = -9;
        int k;
        for (k = 0; k < 3; ++k) write_ppm(big[k], 1600, 1600, 31 + k);
        putf(D "big.list", "%s\n%s\n%s\n", big[0], big[1], big[2]);
        putf(D "big.ayl", "AYL\t1\t1\t3\t3\t3\nI\t000000000011.ppm\t1600\t1600\t1\nO\t0\t4\t4\t900\t900\t1\t4,4,900,4,900,900,4,900\n"
                          "I\t000000000012.ppm\t1600\t1600\t1\nO\t1\t40\t40\t1200\t1200\t1\t40,40,1200,40,1200,1200\n"
                          "I\t000000000013.ppm\t1600\t1600\t1\nO\t2\t400\t400\t1500\t1500\t1\t400,400,1500,400,1500,1500\n");
        putf(D "slow.data", "train = " D "big.list\npacked = " D "big.ayl\nclasses = 3\nthreads = 1\nmosaic = 1\n");
        st = dn("slow", "bench " D "slow.data " D "tiny.cfg 3 -warmup 1");
        o = out_of("slow");
        e = err_of("slow");
        CHECK(st == 0, "slow loader: exit %d: %s", st, tail(e, 300));
        {
            char *p = strstr(o, "bench: step_s mean "), *q = strstr(o, "bench: wait_s mean "), *r = strstr(o, "bench: host_loss_s mean "), *t = strstr(o, "bench: other_s mean ");
            CHECK(p && q && r && t && sscanf(p, "bench: step_s mean %lf min %lf max %lf", &mean, &mn, &mx) == 3, "slow loader: lines missing: %s", o);
            if (q) wait = atof(q + strlen("bench: wait_s mean "));
            if (r) host = atof(r + strlen("bench: host_loss_s mean "));
            if (t) other = atof(t + strlen("bench: other_s mean "));
        }
        CHECK(wait > 0.005 && wait <= mean + 5e-4, "slow loader: wait %.4f of a step of %.3f s (the row checks nothing without a wait)", wait, mean);
        CHECK(other >= -1e-3 && fabs(other - (mean - wait - host)) <= 1.2e-3, "slow loader: other %.4f, step %.3f - wait %.4f - host %.4f", other, mean, wait, host);
        free(o);
        free(e);
    }
    // the warm-up is not timed: a seed (found with the loader's own generator) for which the 4 samples of batch 1 are the huge image of a
    // list of two and the 12 samples of batches 2 to 4 are the tiny one: the first step takes the time of four decodes, the rest nothing
    {
        uint64_t seed;
        int ok = 0, k, found = 0;
        double t1 = -1, mean = -1;
        for (seed = 1; seed < 20000000 && !found; ++seed) {
            ok = 1;
            for (k = 0; k < 16 && ok; ++k) {
                uint64_t gen = ayolo_state(seed, (uint64_t)k);
                ok = ayolo_below(&gen, 2) == (k < 4 ? 0 : 1);
            }
            found = ok;
        }
        --seed;
        CHECK(found, "no seed for the warm-up row below 20000000");
        write_ppm(D "img/000000000021.ppm", 3000, 3000, 41);
        write_ppm(D "img/000000000022.ppm", 16, 16, 42);
        putf(D "warm.list", D "img/000000000021.ppm\n" D "img/000000000022.ppm\n");
        putf(D "warm.ayl", "AYL\t1\t1\t2\t3\t2\nI\t000000000021.ppm\t3000\t3000\t1\nO\t0\t100\t100\t2000\t2000\t1\t100,100,2000,100,2000,2000,100,2000\n"
                           "I\t000000000022.ppm\t16\t16\t1\nO\t1\t2\t2\t12\t12\t1\t2,2,12,2,12,12,2,12\n");
        putf(D "warm.data", "train = " D "warm.list\npacked = " D "warm.ayl\nclasses = 3\nthreads = 1\nmosaic = 0\nseed = %llu\n", (unsigned long long)seed);
        st = dn("warm0", "bench " D "warm.data " D "tiny.cfg 1 -warmup 0");
        o = out_of("warm0");
        {
            char *p = strstr(o, "bench: step_s mean ");
            if (p) t1 = atof(p + strlen("bench: step_s mean "));
        }
        CHECK(st == 0 && t1 > 0.02, "warm-up row: the slow batch took %.3f s (exit %d): %s", t1, st, tail(o, 200));
        free(o);
        st = dn("warm1", "bench " D "warm.data " D "tiny.cfg 3 -warmup 1");
        o = out_of("warm1");
        {
            char *p = strstr(o, "bench: step_s mean ");
            if (p) mean = atof(p + strlen("bench: step_s mean "));
        }
        CHECK(st == 0 && mean >= 0 && mean < t1 / 6, "warm-up row: the timed steps average %.4f s, the first (slow) batch took %.4f s: the warm-up is counted", mean, t1);
        free(o);
    }
    // the loader alone
    st = dn("bench", "bench " D "bench.data " D "bench.cfg 3 -loader 1,2");
    o = out_of("bench");
    e = err_of("bench");
    CHECK(st == 0, "-loader: exit %d: %s", st, tail(e, 400));
    {
        double a = -1, b = -1;
        char *p = strstr(o, "bench: loader threads 1 samples_per_s "), *q = strstr(o, "bench: loader threads 2 samples_per_s ");
        if (p) a = atof(p + strlen("bench: loader threads 1 samples_per_s "));
        if (q) b = atof(q + strlen("bench: loader threads 2 samples_per_s "));
        CHECK(p && q && a > 0 && b > 0 && p < q, "-loader 1,2: %s", o);
        CHECK(!strstr(o, "step_s") && !strstr(o, "images_per_s") && !strstr(o, "projected"), "-loader printed step lines: %s", o);
    }
    CHECK(dir_entries(D "bk_bench") == 0, "bench -loader wrote under backup");
    free(o);
    free(e);
    // refusals
    {
        static const struct { const char *args; int code; const char *word; } R[7] = {
            {"bench " D "bench.data " D "bench.cfg 0", 1, "steps"},
            {"bench " D "bench.data " D "bench.cfg abc", 1, "steps"},
            {"bench " D "bench.data " D "bench.cfg 3 -warmup -1", 1, "warmup"},
            {"bench " D "nopk.data " D "bench.cfg 3", 1, "has no key packed"},
            {"bench " D "bench.data " D "bench.cfg", 2, "usage"},
            {"bench " D "bench.data " D "bench.cfg 3 4", 2, "usage"},
            {"bench", 2, "usage"}};
        int k;
        char want[512];
        putf(D "nopk.data", "train = " D "train.list\nclasses = 3\n");
        snprintf(want, sizeof want, "usage: %s detector bench <data cfg> <net cfg> <steps> [-warmup W] [-loader T,T,...] [-epoch_images N]", bin());
        for (k = 0; k < 7; ++k) {
            st = dn("bench", "%s", R[k].args);
            e = err_of("bench");
            o = out_of("bench");
            CHECK(st == R[k].code && (R[k].code == 2 ? has_line(e, want) : (strstr(e, "bench: ") && strstr(e, R[k].word))) && !o[0], "'%s': exit %d, stderr %s, stdout %s", R[k].args, st, tail(e, 300), tail(o, 100));
            free(e);
            free(o);
        }
    }
}

// ================================================================ 29 gpu
static void stmt29_gpu(void)
{
    cur = "gpu";
#ifdef GPU
    cuda_set_device(0);
    CHECK(cuda_mem_used_mib() > 0, "cuda_mem_used_mib %g on a GPU build", cuda_mem_used_mib());
    gpu_index = -1;
#else
    CHECK(cuda_mem_used_mib() == -1, "cuda_mem_used_mib %g on the CPU build", cuda_mem_used_mib());
    printf("SKIP gpu (a build without GPU)\n");
#endif
}

int main(int argc, char **argv)
{
    if (argc == 6 && strcmp(argv[1], "--drive") == 0) {
        // --drive data cfg weights self: weights with -clear, from batch 0
        int rc;
        gpu_index = -1;
        rc = ayolo_train(argv[2], argv[3], argv[4][0] ? argv[4] : 0, -1, 0, argv[4][0] != 0, 0, argv[5]);
        fflush(stdout);
        fflush(stderr);
        return rc;
    }
    self_path = argv[0];
    atexit(bail);
    gpu_index = -1;
    fixtures();
    stmt20_check_ok();
    stmt21_check_refused();
    stmt22_train_refused();
    stmt23_train_run();
    stmt24_guard();
    stmt25_validate();
    stmt26_bench_cli();
    stmt29_gpu();
    finished = 1;
    if (fails) {
        printf("FAIL aytcli: %d of %d checks failed\n", fails, checks);
        return 1;
    }
    printf("PASS aytcli: %d checks\n", checks);
    return 0;
}
