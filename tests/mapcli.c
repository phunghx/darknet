// COCO box AP: the command line, `darknet detector mapjson` and `darknet detector map`, run through
// system() with the output in obj/. Run from the repository root; the program is ./darknet (the
// environment variable MAP_DARKNET names another one: the mutant runs use it).
//
//   38 mapjson on a golden pair: exit 0, stdout the 12 summary lines of the pycocotools golden byte for
//      byte, empty stderr (catnogt: the dropped-categories note); with `raw` 12 lines of %.17g
//   39 mapjson on a truncated TSV, a bad JSON, an unknown image id, a missing file: exit 1, nothing on
//      stdout, stderr names the path and an offset or the image id; with 0 or 1 argument: exit 2
//   40 map with a data file without `gt`, with `gt` naming a missing file, with a bad TSV, and a cfg that
//      does not exist: a non-zero exit with the gt message, before the cfg is read
//   43 `valid` on lists of 1 to 5 images (a net of 8 x 8 cells, random weights): exit 0 and a well-formed JSON;
//      `map` on 3 images: the same JSON bytes as `valid`, 12 lines on stdout, exit 0; `valid` with no output
//      directory: exit 1 and a message; `map` alone: its usage and exit 2
#include "map.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

static int mc_checks, mc_fails;

#define MC_CHECK(cond, ...)                \
    do {                                   \
        ++mc_checks;                       \
        if (!(cond)) {                     \
            ++mc_fails;                    \
            printf("  FAIL ");             \
            printf(__VA_ARGS__);           \
            printf("\n");                  \
        }                                  \
    } while (0)

static const char *mc_bin(void)
{
    const char *e = getenv("MAP_DARKNET");
    return e && e[0] ? e : "./darknet";
}

static char *mc_slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    char *b;
    long n;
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

static int mc_write(const char *path, const char *data, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite(data, 1, n, f);
    fclose(f);
    return 0;
}

// `darknet detector <args> <flags>` with stdout and stderr in files; the exit status, or -1
static int mc_run_flags(const char *args, const char *flags, const char *out, const char *err)
{
    char cmd[2048];
    int st;
    snprintf(cmd, sizeof cmd, "%s detector %s %s > %s 2> %s", mc_bin(), args, flags, out, err);
    st = system(cmd);
    if (st == -1 || !WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

// with -nogpu (main deletes it from argv but leaves argc, so a command line of 3 words has argc 4 and a NULL argv[3])
static int mc_run(const char *args, const char *out, const char *err)
{
    return mc_run_flags(args, "-nogpu", out, err);
}

// the 12 summary lines of a golden .exp, joined with newlines
static char *mc_summary(const char *set)
{
    char path[2200], *exp, *line, *save = 0, *out;
    size_t len;
    snprintf(path, sizeof path, "tests/golden/map_%s.exp", set);
    exp = mc_slurp(path, &len);
    if (!exp) return 0;
    out = calloc(len + 1, 1);
    for (line = strtok_r(exp, "\n", &save); line; line = strtok_r(0, "\n", &save)) {
        if (strncmp(line, "summary\t", 8) == 0) {
            strcat(out, line + 8);
            strcat(out, "\n");
        }
    }
    free(exp);
    return out;
}

// value i of the stats line of a golden .exp; 1 when found
static int mc_stat(const char *set, int i, double *v)
{
    char path[2200], *exp, *line, *save = 0, *tok, *s2 = 0;
    size_t len;
    int n = 0, found = 0;
    snprintf(path, sizeof path, "tests/golden/map_%s.exp", set);
    exp = mc_slurp(path, &len);
    if (!exp) return 0;
    for (line = strtok_r(exp, "\n", &save); line; line = strtok_r(0, "\n", &save)) {
        if (strncmp(line, "stats\t", 6) != 0) continue;
        strtok_r(line, "\t", &s2);
        while ((tok = strtok_r(0, "\t", &s2))) {
            if (n++ == i) {
                *v = strtod(tok, 0);
                found = 1;
            }
        }
    }
    free(exp);
    return found;
}

// Non-finite by exponent bits of a value read back from a volatile object: -Ofast on Apple clang assumes that a double
// that is later used in arithmetic is never NaN or infinite, and folds a test on the bits of that very value to "finite".
static int mc_finite(double x)
{
    volatile double v = x;
    double w = v;
    uint64_t b;
    memcpy(&b, &w, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

static void mc_ok_cases(void)
{
    static const char *sets[] = {"jitter", "catnogt", "emptydets", "nogt", "jsonstyle"};
    int k;
    for (k = 0; k < (int)(sizeof sets / sizeof sets[0]); ++k) {
        char args[512], *out, *err, *want;
        size_t on, en;
        int rc;
        snprintf(args, sizeof args, "mapjson tests/golden/map_%s.tsv tests/golden/map_%s.json", sets[k], sets[k]);
        rc = mc_run(args, "obj/mapcli_stdout.txt", "obj/mapcli_stderr.txt");
        out = mc_slurp("obj/mapcli_stdout.txt", &on);
        err = mc_slurp("obj/mapcli_stderr.txt", &en);
        want = mc_summary(sets[k]);
        MC_CHECK(rc == 0, "38 %s: exit %d", sets[k], rc);
        MC_CHECK(out && want && strcmp(out, want) == 0, "38 %s: stdout differs from the 12 summary lines\n--- got\n%s--- want\n%s", sets[k], out ? out : "(none)",
                 want ? want : "(none)");
        if (strcmp(sets[k], "catnogt") == 0) {
            MC_CHECK(err && strstr(err, "map: ") && strstr(err, " detections of categories outside the ground truth ignored\n"), "38 catnogt: stderr '%s'", err ? err : "(none)");
        } else {
            MC_CHECK(err && en == 0, "38 %s: stderr is not empty: '%s'", sets[k], err ? err : "(none)");
        }
        free(out);
        free(err);
        free(want);
        // raw: 12 lines of %.17g
        snprintf(args, sizeof args, "mapjson tests/golden/map_%s.tsv tests/golden/map_%s.json raw", sets[k], sets[k]);
        rc = mc_run(args, "obj/mapcli_stdout.txt", "obj/mapcli_stderr.txt");
        out = mc_slurp("obj/mapcli_stdout.txt", &on);
        MC_CHECK(rc == 0 && out, "38 %s raw: exit %d", sets[k], rc);
        if (out) {
            char *line, *save = 0;
            int n = 0;
            for (line = strtok_r(out, "\n", &save); line; line = strtok_r(0, "\n", &save)) {
                char *endp;
                double v = strtod(line, &endp), want_v = 0;
                int have = mc_stat(sets[k], n, &want_v);
                MC_CHECK(*endp == 0 && have && mc_finite(v) && mc_finite(want_v) && fabs(v - want_v) <= 1e-9, "38 %s raw: line %d '%s', pycocotools %.17g", sets[k], n,
                         line, want_v);
                ++n;
            }
            MC_CHECK(n == 12, "38 %s raw: %d lines", sets[k], n);
        }
        free(out);
    }
    // raw prints the digits of a double, not a rounded value: AP of jitter is not a 3-decimal number
    {
        char *out = 0;
        size_t n;
        mc_run("mapjson tests/golden/map_jitter.tsv tests/golden/map_jitter.json raw", "obj/mapcli_stdout.txt", "obj/mapcli_stderr.txt");
        out = mc_slurp("obj/mapcli_stdout.txt", &n);
        MC_CHECK(out && strlen(out) > 12 * 12, "38 raw: output too short to hold 17 digits per value: '%s'", out ? out : "(none)");
        free(out);
    }
}

static void mc_refused_case(const char *what, const char *args, int want_rc, const char *needle1, const char *needle2, int expect_offset)
{
    char *out, *err;
    size_t on, en;
    int rc = mc_run(args, "obj/mapcli_stdout.txt", "obj/mapcli_stderr.txt");
    out = mc_slurp("obj/mapcli_stdout.txt", &on);
    err = mc_slurp("obj/mapcli_stderr.txt", &en);
    MC_CHECK(rc == want_rc, "%s: exit %d, expected %d", what, rc, want_rc);
    MC_CHECK(out && on == 0, "%s: stdout is not empty: '%s'", what, out ? out : "(none)");
    MC_CHECK(err && en > 0, "%s: no message on stderr", what);
    if (needle1) MC_CHECK(err && strstr(err, needle1), "%s: stderr '%s' lacks '%s'", what, err ? err : "(none)", needle1);
    if (needle2) MC_CHECK(err && strstr(err, needle2), "%s: stderr '%s' lacks '%s'", what, err ? err : "(none)", needle2);
    if (expect_offset == 1) MC_CHECK(err && strstr(err, ": byte "), "%s: stderr '%s' has no byte offset", what, err ? err : "(none)");
    if (expect_offset == 0) MC_CHECK(err && !strstr(err, ": byte "), "%s: stderr '%s' should hold no byte offset", what, err ? err : "(none)");
    free(out);
    free(err);
}

static void mc_refusals(void)
{
    size_t n;
    char *tsv = mc_slurp("tests/golden/map_jitter.tsv", &n);
    if (!tsv) {
        MC_CHECK(0, "39: cannot read tests/golden/map_jitter.tsv");
        return;
    }
    // a truncated TSV: cut in the middle of a line
    mc_write("obj/mapcli_trunc.tsv", tsv, n / 2 + 3);
    mc_refused_case("39 truncated TSV", "mapjson obj/mapcli_trunc.tsv tests/golden/map_jitter.json", 1, "obj/mapcli_trunc.tsv", 0, 1);
    free(tsv);
    // a bad JSON
    mc_write("obj/mapcli_bad.json", "[{\"image_id\":1,\n", 16);
    mc_refused_case("39 bad JSON", "mapjson tests/golden/map_jitter.tsv obj/mapcli_bad.json", 1, "obj/mapcli_bad.json", 0, 1);
    // an unknown image id
    {
        static const char j[] = "[{\"image_id\":123456789,\"category_id\":1,\"bbox\":[1,2,3,4],\"score\":0.5}]";
        mc_write("obj/mapcli_unknown.json", j, sizeof j - 1);
        mc_refused_case("39 unknown image id", "mapjson tests/golden/map_jitter.tsv obj/mapcli_unknown.json", 1, "obj/mapcli_unknown.json", "123456789", -1);
    }
    // a missing file, each of the two
    mc_refused_case("39 missing TSV", "mapjson obj/mapcli_no_such.tsv tests/golden/map_jitter.json", 1, "obj/mapcli_no_such.tsv", 0, 0);
    mc_refused_case("39 missing JSON", "mapjson tests/golden/map_jitter.tsv obj/mapcli_no_such.json", 1, "obj/mapcli_no_such.json", 0, 0);
    // missing arguments: exit 2
    mc_refused_case("39 no argument", "mapjson", 2, "usage", 0, -1);
    mc_refused_case("39 one argument", "mapjson tests/golden/map_jitter.tsv", 2, "usage", 0, -1);
    mc_refused_case("39 a third argument that is not raw", "mapjson tests/golden/map_jitter.tsv tests/golden/map_jitter.json rawx", 2, "usage", 0, -1);
    remove("obj/mapcli_trunc.tsv");
    remove("obj/mapcli_bad.json");
    remove("obj/mapcli_unknown.json");
}

static void mc_map_cases(void)
{
    static const char nogt[] = "classes = 80\nvalid = obj/mapcli_none.txt\nnames = data/coco.names\neval = coco\n";
    static const char withgt[] = "classes = 80\nvalid = obj/mapcli_none.txt\nnames = data/coco.names\ngt = obj/mapcli_missing.tsv\n";
    static const char badtsv[] = "classes = 80\nvalid = obj/mapcli_none.txt\nnames = data/coco.names\ngt = obj/mapcli_bad.tsv\n";
    // a data file without gt; the cfg does not exist and must not be read first
    mc_write("obj/mapcli_nogt.data", nogt, sizeof nogt - 1);
    mc_refused_case("40 data file without gt", "map obj/mapcli_nogt.data obj/mapcli_no_such.cfg", 1, "gt key", 0, -1);
    {
        char *err = mc_slurp("obj/mapcli_stderr.txt", 0);
        MC_CHECK(err && !strstr(err, "mapcli_no_such.cfg"), "40 data file without gt: the cfg was read before the gt check: '%s'", err ? err : "(none)");
        free(err);
    }
    // gt naming a missing file
    mc_write("obj/mapcli_gtmissing.data", withgt, sizeof withgt - 1);
    mc_refused_case("40 gt names a missing file", "map obj/mapcli_gtmissing.data obj/mapcli_no_such.cfg", 1, "obj/mapcli_missing.tsv", 0, 0);
    {
        char *err = mc_slurp("obj/mapcli_stderr.txt", 0);
        MC_CHECK(err && !strstr(err, "mapcli_no_such.cfg"), "40 gt names a missing file: the cfg was read before the gt check: '%s'", err ? err : "(none)");
        free(err);
    }
    // gt naming a TSV that is not valid: the offset
    {
        static const char t[] = "MAPGT\t1\t1\t0\t0\nx";
        mc_write("obj/mapcli_bad.tsv", t, sizeof t - 1);
    }
    mc_write("obj/mapcli_gtbad.data", badtsv, sizeof badtsv - 1);
    mc_refused_case("40 gt names a bad TSV", "map obj/mapcli_gtbad.data obj/mapcli_no_such.cfg", 1, "obj/mapcli_bad.tsv", 0, 1);
    // a data file that does not exist
    mc_refused_case("40 missing data file", "map obj/mapcli_no_such.data obj/mapcli_no_such.cfg", 1, "obj/mapcli_no_such.data", 0, -1);
    remove("obj/mapcli_nogt.data");
    remove("obj/mapcli_gtmissing.data");
    remove("obj/mapcli_gtbad.data");
    remove("obj/mapcli_bad.tsv");
}


// ---------------------------------------------------------------- 43 as a test, and lists of fewer than 4 images
// A net of 8 x 8 cells with random weights (the default seed: the same detections on every run) on 32 x 32 pixels, 80 classes.
static const char mc_tiny_cfg[] =
    "[net]\nbatch=1\nwidth=32\nheight=32\nchannels=3\n\n"
    "[convolutional]\nfilters=85\nsize=1\nstride=4\npad=0\nactivation=linear\n\n"
    "[yolo]\nmask=0\nanchors=10,13\nclasses=80\nnum=1\njitter=.3\nignore_thresh=.7\ntruth_thresh=1\nrandom=0\n";

static int mc_copy(const char *from, const char *to)
{
    size_t n;
    char *b = mc_slurp(from, &n);
    int rc;
    if (!b) return -1;
    rc = mc_write(to, b, n);
    free(b);
    return rc;
}

// `valid` on a list of n images (n = 1..5) must write a well-formed JSON array of detections of the images listed, and exit 0: the
// loop used to read paths[0..3] whatever the length of the list (a crash for 1 and 2, a loader exit(0) and a truncated file for 3).
// For n = 3 the statement 43 smoke: `map` writes the same bytes as `valid`, prints 12 lines and exits 0.
static void mc_small_lists(void)
{
    static const char datafile[] = "classes = 80\nvalid = obj/mapcli_list.txt\nnames = data/coco.names\neval = coco\nresults = obj\ngt = obj/mapcli_gt.tsv\n";
    char path[256], list[1024], gt[2048];
    int k, n, len;
    for (k = 1; k <= 5; ++k) {
        snprintf(path, sizeof path, "obj/mapcli_img_%d.jpg", k);
        MC_CHECK(mc_copy("data/dog.jpg", path) == 0, "43: cannot copy data/dog.jpg to %s", path);
    }
    mc_write("obj/mapcli_tiny.cfg", mc_tiny_cfg, sizeof mc_tiny_cfg - 1);
    mc_write("obj/mapcli_small.data", datafile, sizeof datafile - 1);
    len = snprintf(gt, sizeof gt, "MAPGT\t1\t5\t1\t5\n");
    for (k = 1; k <= 5; ++k) len += snprintf(gt + len, sizeof gt - (size_t)len, "%d\t768\t576\n", k);
    len += snprintf(gt + len, sizeof gt - (size_t)len, "1\n");
    for (k = 1; k <= 5; ++k) len += snprintf(gt + len, sizeof gt - (size_t)len, "%d\t1\t100\t100\t300\t200\t60000\t0\n", k);
    mc_write("obj/mapcli_gt.tsv", gt, (size_t)len);
    for (n = 1; n <= 5; ++n) {
        char err[512], what[64];
        map_dets *d = 0;
        int rc, i, cnt, bad = 0;
        len = 0;
        for (k = 1; k <= n; ++k) len += snprintf(list + len, sizeof list - (size_t)len, "obj/mapcli_img_%d.jpg\n", k);
        mc_write("obj/mapcli_list.txt", list, (size_t)len);
        remove("obj/mapcli_valid.json");
        rc = mc_run("valid obj/mapcli_small.data obj/mapcli_tiny.cfg -out mapcli_valid", "obj/mapcli_stdout.txt", "obj/mapcli_stderr.txt");
        snprintf(what, sizeof what, "43 valid on %d image%s", n, n == 1 ? "" : "s");
        MC_CHECK(rc == 0, "%s: exit %d", what, rc);
        MC_CHECK(map_dets_read("obj/mapcli_valid.json", &d, err, sizeof err) == 0, "%s: the JSON is not well formed: %s", what, err);
        if (d) {
            cnt = map_dets_count(d);
            MC_CHECK(cnt > 0, "%s: no detection at all in the JSON (a random net gives many)", what);
            for (i = 0; i < cnt; ++i) {
                int img, cat;
                double bb[4], sc;
                map_dets_get(d, i, &img, &cat, bb, &sc);
                if (img < 1 || img > n) ++bad;
            }
            MC_CHECK(bad == 0, "%s: %d detections of an image that is not in the list", what, bad);
            map_dets_free(d);
        }
        if (n == 3) {
            char *vj, *mj, *out;
            size_t vn, mn, on;
            int lines = 0, p;
            vj = mc_slurp("obj/mapcli_valid.json", &vn);
            rc = mc_run("map obj/mapcli_small.data obj/mapcli_tiny.cfg -out mapcli_map", "obj/mapcli_stdout.txt", "obj/mapcli_stderr.txt");
            MC_CHECK(rc == 0, "43 map on 3 images: exit %d", rc);
            mj = mc_slurp("obj/mapcli_map.json", &mn);
            MC_CHECK(vj && mj && vn == mn && memcmp(vj, mj, vn) == 0, "43 map on 3 images: the JSON differs from the one of valid (%zu and %zu bytes)", vn, mn);
            out = mc_slurp("obj/mapcli_stdout.txt", &on);
            for (p = 0; out && p < (int)on; ++p) lines += out[p] == '\n';
            MC_CHECK(out && lines == 12 && strncmp(out, " Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = ", 70) == 0, "43 map on 3 images: stdout has %d lines: '%s'", lines,
                     out ? out : "(none)");
            free(vj);
            free(mj);
            free(out);
        }
    }
    // an output directory that does not exist: a message and a non-zero exit (the old code crashed; a first version exited 0)
    {
        static const char baddir[] = "classes = 80\nvalid = obj/mapcli_list.txt\nnames = data/coco.names\neval = coco\nresults = obj/mapcli_no_such_dir\n";
        mc_write("obj/mapcli_baddir.data", baddir, sizeof baddir - 1);
        mc_refused_case("43 valid with no output directory", "valid obj/mapcli_baddir.data obj/mapcli_tiny.cfg", 1, "Couldn't open file", "mapcli_no_such_dir", -1);
        remove("obj/mapcli_baddir.data");
    }
    // `map` alone: its usage and exit 2 (it used to print the usage of the other commands and exit 0). Without -nogpu: argc is 3,
    // the `argc < 4` test of run_detector; with -nogpu argc stays 4 and the later test for a missing cfg answers
    {
        char *out, *err;
        size_t on, en;
        int rc = mc_run_flags("map", "", "obj/mapcli_stdout.txt", "obj/mapcli_stderr.txt");
        out = mc_slurp("obj/mapcli_stdout.txt", &on);
        err = mc_slurp("obj/mapcli_stderr.txt", &en);
        MC_CHECK(rc == 2, "43 map without arguments: exit %d, expected 2", rc);
        MC_CHECK(out && on == 0, "43 map without arguments: stdout is not empty");
        MC_CHECK(err && strstr(err, "usage") && strstr(err, "map <data>"), "43 map without arguments: stderr '%s' is not the usage of map", err ? err : "(none)");
        free(out);
        free(err);
    }
    mc_refused_case("43 map with -nogpu and no argument", "map", 2, "usage", "map <data>", -1);
    for (k = 1; k <= 5; ++k) {
        snprintf(path, sizeof path, "obj/mapcli_img_%d.jpg", k);
        remove(path);
    }
    remove("obj/mapcli_tiny.cfg");
    remove("obj/mapcli_small.data");
    remove("obj/mapcli_list.txt");
    remove("obj/mapcli_gt.tsv");
    remove("obj/mapcli_valid.json");
    remove("obj/mapcli_map.json");
}

int main(void)
{
    FILE *f = fopen(mc_bin(), "rb");
    if (!f) {
        printf("mapcli: FAIL (%s does not exist: run make first)\n", mc_bin());
        return 1;
    }
    fclose(f);
    printf("mapjson\n");
    mc_ok_cases();
    printf("refusals\n");
    mc_refusals();
    printf("map\n");
    mc_map_cases();
    printf("small lists\n");
    mc_small_lists();
    remove("obj/mapcli_stdout.txt");
    remove("obj/mapcli_stderr.txt");
    if (mc_fails) {
        printf("mapcli: FAIL (%d of %d checks)\n", mc_fails, mc_checks);
        return 1;
    }
    printf("mapcli: PASS (%d checks)\n", mc_checks);
    return 0;
}
