// Mask AP: the command line, `darknet detector mapjson ... segm` and the `iou_type` key of `darknet detector map`, run through
// system() with the output in obj/. Run from the repository root; the program is ./darknet (the environment variable MAP_DARKNET
// names another one: the mutant runs use it). Statements 46-48 of .planmcp/spec-m2c1-segm-ap.md.
//
//   46 mapjson segm on each golden pair: exit 0, stdout the 12 summary lines of the pycocotools golden byte for byte, empty stderr
//      (catnogt: the dropped-categories note); `segm raw` and `raw segm` 12 lines of %.17g within 1e-9 of the stats; no word or `bbox`
//      is the box evaluation, equal to M2b's output byte for byte
//   47 refusals: a version 1 TSV with segm, a detection with a wrong size, a bad mask string, a bbox run on a file without bbox: exit 1,
//      nothing on stdout; `segm segm`, `bbox segm`, `mask`, `rawx` and a missing path: exit 2 with the usage
//   48 map with a data file that says iou_type = foo: exit 1 with the message, before the cfg or the TSV is read; iou_type = segm is accepted
//      (M2c2: the TSV is read next, as for bbox: tests/maskcli.c runs it)
#include "map.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

static int sc_checks, sc_fails;

#define SC_CHECK(cond, ...)                \
    do {                                   \
        ++sc_checks;                       \
        if (!(cond)) {                     \
            ++sc_fails;                    \
            printf("  FAIL ");             \
            printf(__VA_ARGS__);           \
            printf("\n");                  \
        }                                  \
    } while (0)

static const char *sc_bin(void)
{
    const char *e = getenv("MAP_DARKNET");
    return e && e[0] ? e : "./darknet";
}

static char *sc_slurp(const char *path, size_t *len)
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

static int sc_write(const char *path, const char *data, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite(data, 1, n, f);
    fclose(f);
    return 0;
}

// `darknet detector <args> <flags>` with stdout and stderr in files; the exit status, or -1
static int sc_run_flags(const char *args, const char *flags, const char *out, const char *err)
{
    char cmd[2048];
    int st;
    snprintf(cmd, sizeof cmd, "%s detector %s %s > %s 2> %s", sc_bin(), args, flags, out, err);
    st = system(cmd);
    if (st == -1 || !WIFEXITED(st)) return -1;
    return WEXITSTATUS(st);
}

static int sc_run(const char *args, const char *out, const char *err)
{
    return sc_run_flags(args, "-nogpu", out, err);
}

// the 12 summary lines of a golden .exp (prefix "segm" or "map"), joined with newlines
static char *sc_summary(const char *prefix, const char *set)
{
    char path[2200], *exp, *line, *save = 0, *out;
    size_t len;
    snprintf(path, sizeof path, "tests/golden/%s_%s.exp", prefix, set);
    exp = sc_slurp(path, &len);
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
static int sc_stat(const char *prefix, const char *set, int i, double *v)
{
    char path[2200], *exp, *line, *save = 0, *tok, *s2 = 0;
    size_t len;
    int n = 0, found = 0;
    snprintf(path, sizeof path, "tests/golden/%s_%s.exp", prefix, set);
    exp = sc_slurp(path, &len);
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
static int sc_finite(double x)
{
    volatile double v = x;
    double w = v;
    uint64_t b;
    memcpy(&b, &w, sizeof b);
    return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

// one golden pair of prefix ("segm" or "map") and set, with `words` after the two paths; the 12 summary lines byte for byte
static void sc_pair(const char *prefix, const char *set, const char *words)
{
    char args[1024], *out, *err, *want;
    size_t on, en;
    int rc;
    snprintf(args, sizeof args, "mapjson tests/golden/%s_%s.tsv tests/golden/%s_%s.json %s", prefix, set, prefix, set, words);
    rc = sc_run(args, "obj/segmcli_stdout.txt", "obj/segmcli_stderr.txt");
    out = sc_slurp("obj/segmcli_stdout.txt", &on);
    err = sc_slurp("obj/segmcli_stderr.txt", &en);
    want = sc_summary(prefix, set);
    SC_CHECK(rc == 0, "46 %s %s '%s': exit %d", prefix, set, words, rc);
    SC_CHECK(out && want && strcmp(out, want) == 0, "46 %s %s '%s': stdout differs from the 12 summary lines\n--- got\n%s--- want\n%s", prefix, set, words, out ? out : "(none)",
             want ? want : "(none)");
    if (strcmp(set, "catnogt") == 0) {
        SC_CHECK(err && strstr(err, "map: ") && strstr(err, " detections of categories outside the ground truth ignored\n"), "46 %s catnogt: stderr '%s'", prefix, err ? err : "(none)");
    } else {
        SC_CHECK(err && en == 0, "46 %s %s '%s': stderr is not empty: '%s'", prefix, set, words, err ? err : "(none)");
    }
    free(out);
    free(err);
    free(want);
}

// 12 lines of %.17g within 1e-9 of the stats of the golden
static void sc_raw(const char *prefix, const char *set, const char *words)
{
    char args[1024], *out;
    size_t on;
    int rc;
    snprintf(args, sizeof args, "mapjson tests/golden/%s_%s.tsv tests/golden/%s_%s.json %s", prefix, set, prefix, set, words);
    rc = sc_run(args, "obj/segmcli_stdout.txt", "obj/segmcli_stderr.txt");
    out = sc_slurp("obj/segmcli_stdout.txt", &on);
    SC_CHECK(rc == 0 && out, "46 %s %s '%s': exit %d", prefix, set, words, rc);
    if (out) {
        char *line, *save = 0;
        int n = 0;
        for (line = strtok_r(out, "\n", &save); line; line = strtok_r(0, "\n", &save)) {
            char *endp;
            double v = strtod(line, &endp), want_v = 0;
            int have = sc_stat(prefix, set, n, &want_v);
            SC_CHECK(*endp == 0 && have && sc_finite(v) && sc_finite(want_v) && fabs(v - want_v) <= 1e-9, "46 %s %s '%s': line %d '%s', pycocotools %.17g", prefix, set, words, n, line,
                     want_v);
            ++n;
        }
        SC_CHECK(n == 12, "46 %s %s '%s': %d lines", prefix, set, words, n);
    }
    free(out);
}

static void sc_ok_cases(void)
{
    static const char *sets[] = {"masks_small", "jitter", "bounds", "boundsbox", "ties", "maxdets", "crowds", "nogt", "emptydets", "catnogt", "polygons", "boxmode", "jsonstyle", "emptymask"};
    static const char *mapsets[] = {"rand_small", "jitter", "bounds", "exact_recall", "ties", "maxdets", "crowds", "nogt", "emptydets", "catnogt", "jsonstyle"};
    size_t k;
    for (k = 0; k < sizeof sets / sizeof sets[0]; ++k) {
        sc_pair("segm", sets[k], "segm");
        sc_raw("segm", sets[k], "segm raw");
    }
    // the order of the words does not matter
    sc_pair("segm", "jitter", "segm");
    sc_raw("segm", "jitter", "raw segm");
    // no word, or `bbox`: the box evaluation of M2b, byte for byte on the M2b pairs, `raw` included
    for (k = 0; k < sizeof mapsets / sizeof mapsets[0]; ++k) {
        sc_pair("map", mapsets[k], "");
        sc_pair("map", mapsets[k], "bbox");
        sc_raw("map", mapsets[k], "raw");
        sc_raw("map", mapsets[k], "bbox raw");
        sc_raw("map", mapsets[k], "raw bbox");
    }
    // the masks of a golden pair are not the boxes: segm and bbox give different numbers on the jitter set's own files
    {
        char *a, *b;
        size_t n;
        sc_run("mapjson tests/golden/segm_jitter.tsv tests/golden/segm_jitter_bbox.json", "obj/segmcli_stdout.txt", "obj/segmcli_stderr.txt");
        a = sc_slurp("obj/segmcli_stdout.txt", &n);
        b = sc_summary("segm", "jitter_bbox");
        SC_CHECK(a && b && strcmp(a, b) == 0, "46 the box view of the jitter set: stdout differs from segm_jitter_bbox.exp\n--- got\n%s--- want\n%s", a ? a : "(none)", b ? b : "(none)");
        free(a);
        free(b);
    }
    // raw prints the digits of a double, not a rounded value
    {
        char *out = 0;
        size_t n;
        sc_run("mapjson tests/golden/segm_jitter.tsv tests/golden/segm_jitter.json segm raw", "obj/segmcli_stdout.txt", "obj/segmcli_stderr.txt");
        out = sc_slurp("obj/segmcli_stdout.txt", &n);
        SC_CHECK(out && strlen(out) > 12 * 12, "46 raw: output too short to hold 17 digits per value: '%s'", out ? out : "(none)");
        free(out);
    }
}

static void sc_refused_case(const char *what, const char *args, int want_rc, const char *needle1, const char *needle2, int expect_offset)
{
    char *out, *err;
    size_t on, en;
    int rc = sc_run(args, "obj/segmcli_stdout.txt", "obj/segmcli_stderr.txt");
    out = sc_slurp("obj/segmcli_stdout.txt", &on);
    err = sc_slurp("obj/segmcli_stderr.txt", &en);
    SC_CHECK(rc == want_rc, "%s: exit %d, expected %d", what, rc, want_rc);
    SC_CHECK(out && on == 0, "%s: stdout is not empty: '%s'", what, out ? out : "(none)");
    SC_CHECK(err && en > 0, "%s: no message on stderr", what);
    if (needle1) SC_CHECK(err && strstr(err, needle1), "%s: stderr '%s' lacks '%s'", what, err ? err : "(none)", needle1);
    if (needle2) SC_CHECK(err && strstr(err, needle2), "%s: stderr '%s' lacks '%s'", what, err ? err : "(none)", needle2);
    if (expect_offset == 1) SC_CHECK(err && strstr(err, ": byte "), "%s: stderr '%s' has no byte offset", what, err ? err : "(none)");
    if (expect_offset == 0) SC_CHECK(err && !strstr(err, ": byte "), "%s: stderr '%s' should hold no byte offset", what, err ? err : "(none)");
    free(out);
    free(err);
}

static void sc_refusals(void)
{
    // a version 1 TSV with segm: exit 1, the message names the path and "version 1"
    sc_refused_case("47 v1 TSV with segm", "mapjson tests/golden/segm_jitter_v1.tsv tests/golden/segm_jitter.json segm", 1, "version 1", "coco2tsv.py --segm", -1);
    sc_refused_case("47 v1 TSV with segm: the path", "mapjson tests/golden/segm_jitter_v1.tsv tests/golden/segm_jitter.json segm", 1, "segm_jitter.json", 0, -1);
    // a detection with a wrong size: the image of the first detection is 100x100 in the TSV below, the mask is 50x200
    {
        static const char tsv[] = "MAPGT\t2\t1\t1\t1\n1\t100\t100\n1\n1\t1\t10\t10\t50\t50\t2500\t0\tP10.0,10.0,60.0,10.0,60.0,60.0,10.0,60.0\n";
        static const char ok[] = "[{\"image_id\":1,\"category_id\":1,\"score\":0.9,\"segmentation\":{\"size\":[100,100],\"counts\":[10000]}}]";
        static const char wrong[] = "[{\"image_id\":1,\"category_id\":1,\"score\":0.9,\"segmentation\":{\"size\":[50,200],\"counts\":[10000]}}]";
        static const char bad[] = "[{\"image_id\":1,\"category_id\":1,\"score\":0.9,\"segmentation\":{\"size\":[100,100],\"counts\":\"72/\"}}]";
        static const char nobbox[] = "[{\"image_id\":1,\"category_id\":1,\"score\":0.9,\"segmentation\":{\"size\":[100,100],\"counts\":[10000]}}]";
        sc_write("obj/segmcli_gt.tsv", tsv, sizeof tsv - 1);
        sc_write("obj/segmcli_wrong.json", wrong, sizeof wrong - 1);
        sc_write("obj/segmcli_bad.json", bad, sizeof bad - 1);
        sc_write("obj/segmcli_nobbox.json", nobbox, sizeof nobbox - 1);
        sc_write("obj/segmcli_ok.json", ok, sizeof ok - 1);
        sc_refused_case("47 a wrong size", "mapjson obj/segmcli_gt.tsv obj/segmcli_wrong.json segm", 1, "obj/segmcli_wrong.json", "50x200", 0);
        sc_refused_case("47 a bad mask string", "mapjson obj/segmcli_gt.tsv obj/segmcli_bad.json segm", 1, "obj/segmcli_bad.json", "outside 48..111", 1);
        // a box run on a file without bbox: the message of the box reader
        sc_refused_case("47 a bbox run on a segm file", "mapjson obj/segmcli_gt.tsv obj/segmcli_nobbox.json", 1, "obj/segmcli_nobbox.json", "missing key \"bbox\"", 1);
        sc_refused_case("47 a bbox run on a segm file, bbox word", "mapjson obj/segmcli_gt.tsv obj/segmcli_nobbox.json bbox", 1, "missing key \"bbox\"", 0, 1);
        // the same pair with the right size is evaluated: the mask [10000] is empty, AP 0
        {
            char *out;
            size_t on;
            int rc = sc_run("mapjson obj/segmcli_gt.tsv obj/segmcli_ok.json segm raw", "obj/segmcli_stdout.txt", "obj/segmcli_stderr.txt");
            out = sc_slurp("obj/segmcli_stdout.txt", &on);
            SC_CHECK(rc == 0 && out && strncmp(out, "0\n", 2) == 0, "47 an empty mask against a polygon: exit %d, AP '%s'", rc, out ? out : "(none)");
            free(out);
        }
    }
    // usage: exit 2, nothing on stdout
    sc_refused_case("47 segm segm", "mapjson tests/golden/segm_jitter.tsv tests/golden/segm_jitter.json segm segm", 2, "usage", "[bbox|segm]", -1);
    sc_refused_case("47 raw raw", "mapjson tests/golden/segm_jitter.tsv tests/golden/segm_jitter.json raw raw", 2, "usage", 0, -1);
    sc_refused_case("47 bbox segm", "mapjson tests/golden/segm_jitter.tsv tests/golden/segm_jitter.json bbox segm", 2, "usage", 0, -1);
    sc_refused_case("47 mask", "mapjson tests/golden/segm_jitter.tsv tests/golden/segm_jitter.json mask", 2, "usage", 0, -1);
    sc_refused_case("47 rawx", "mapjson tests/golden/segm_jitter.tsv tests/golden/segm_jitter.json segm rawx", 2, "usage", 0, -1);
    sc_refused_case("47 a missing path", "mapjson tests/golden/segm_jitter.tsv", 2, "usage", 0, -1);
    sc_refused_case("47 no path", "mapjson", 2, "usage", 0, -1);
    remove("obj/segmcli_gt.tsv");
    remove("obj/segmcli_wrong.json");
    remove("obj/segmcli_bad.json");
    remove("obj/segmcli_nobbox.json");
    remove("obj/segmcli_ok.json");
}

static void sc_map_cases(void)
{
    static const char segm[] = "classes = 80\nvalid = obj/segmcli_none.txt\nnames = data/coco.names\neval = coco\ngt = obj/segmcli_nothere.tsv\niou_type = segm\n";
    static const char foo[] = "classes = 80\nvalid = obj/segmcli_none.txt\nnames = data/coco.names\neval = coco\ngt = obj/segmcli_nothere.tsv\niou_type = foo\n";
    static const char bbox[] = "classes = 80\nvalid = obj/segmcli_none.txt\nnames = data/coco.names\neval = coco\ngt = obj/segmcli_nothere.tsv\niou_type = bbox\n";
    static const char none[] = "classes = 80\nvalid = obj/segmcli_none.txt\nnames = data/coco.names\neval = coco\ngt = obj/segmcli_nothere.tsv\n";
    // a data file with iou_type = segm: M2c2 writes masks, so the TSV (which does not exist) is read next, as for bbox, and the cfg (which does not exist) not yet
    sc_write("obj/segmcli_segm.data", segm, sizeof segm - 1);
    sc_refused_case("48 iou_type = segm", "map obj/segmcli_segm.data obj/segmcli_no_such.cfg", 1, "obj/segmcli_nothere.tsv", 0, 0);
    {
        char *err = sc_slurp("obj/segmcli_stderr.txt", 0);
        SC_CHECK(err && !strstr(err, "segmcli_no_such"), "48 iou_type = segm: the cfg was read before the TSV: '%s'", err ? err : "(none)");
        free(err);
    }
    // anything but bbox and segm: exit 1, the message, before the TSV (which does not exist) or the cfg (which does not exist)
    sc_write("obj/segmcli_foo.data", foo, sizeof foo - 1);
    sc_refused_case("48 iou_type = foo", "map obj/segmcli_foo.data obj/segmcli_no_such.cfg", 1, "map: iou_type foo must be bbox or segm", 0, -1);
    {
        char *err = sc_slurp("obj/segmcli_stderr.txt", 0);
        SC_CHECK(err && !strstr(err, "segmcli_nothere") && !strstr(err, "segmcli_no_such"), "48 iou_type = foo: the TSV or the cfg was read first: '%s'", err ? err : "(none)");
        free(err);
    }
    // iou_type = bbox and no key behave as before: the TSV is read next (and does not exist)
    sc_write("obj/segmcli_bbox.data", bbox, sizeof bbox - 1);
    sc_refused_case("48 iou_type = bbox", "map obj/segmcli_bbox.data obj/segmcli_no_such.cfg", 1, "obj/segmcli_nothere.tsv", 0, 0);
    sc_write("obj/segmcli_none.data", none, sizeof none - 1);
    sc_refused_case("48 no iou_type key", "map obj/segmcli_none.data obj/segmcli_no_such.cfg", 1, "obj/segmcli_nothere.tsv", 0, 0);
    remove("obj/segmcli_segm.data");
    remove("obj/segmcli_foo.data");
    remove("obj/segmcli_bbox.data");
    remove("obj/segmcli_none.data");
}

int main(void)
{
    FILE *f = fopen(sc_bin(), "rb");
    if (!f) {
        printf("segmcli: FAIL (%s does not exist: run make first)\n", sc_bin());
        return 1;
    }
    fclose(f);
    printf("mapjson\n");
    sc_ok_cases();
    printf("refusals\n");
    sc_refusals();
    printf("map\n");
    sc_map_cases();
    remove("obj/segmcli_stdout.txt");
    remove("obj/segmcli_stderr.txt");
    if (sc_fails) {
        printf("segmcli: FAIL (%d of %d checks)\n", sc_fails, sc_checks);
        return 1;
    }
    printf("segmcli: PASS (%d checks)\n", sc_checks);
    return 0;
}
