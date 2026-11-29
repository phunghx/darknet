// The training data pipeline on the real COCO val2017 (M2d1, .planmcp/spec-m2d1-train-data.md statements 35 to 38). tools/gen_ay_real.py makes
// $YOLO_DATA/coco/darknet_val/{val.ayl,convert.out,expected.txt}: the converter on instances_val2017.json with --segm, its nine counts, and pycocotools'
// answers (the image count, the images with annotations, getAnnIds(iscrowd=False), the crowd count, the sorted category ids, the degenerate
// non-crowd boxes counted from the JSON, and the annToRLE string of 3000 non-crowd objects). Without YOLO_DATA, or without expected.txt, the test is
// skipped (`make test` never needs the data; train2017 is never needed). With it:
//   35 real_convert  the C reader on val.ayl: NI 5000, NC 80, NO = pycocotools' non-crowd count minus the generator's degenerate count; convert.out
//                    agrees with the reader and with annotations = objects + dropped_crowd + dropped_degenerate_box; the category ids are the 80
//                    coco_ids[] of examples/detector.c, so the class k of every object is its rank
//   36 real_poly     for 3000 non-crowd objects the reader's class, and rle_from_poly of each part merged by rle_merge, then rle_to_string, equal
//                    pycocotools' annToRLE string EXACTLY (the same rle.c the evaluator uses); the box lies inside the image
//   37 real_dims     stbi_info of every val2017 image gives the packed width and height
//   38 real_loader   load_data (AYOLO_DATA, 4 threads, S = 640, mosaic .5, plane on, max 100) on 200 samples of the real list: X in [0,1], valid rows,
//                    plane values from 0 to the row count, each plane pixel near its row's box; throughput and the row histogram are printed (INFO)
#include "ayolo_data.h"
#include "rle.h"
#include "stb_image.h"

#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <unistd.h>

static int checks, fails, finished;
static const char *cur = "";

#define CHECK(cond, ...)                              \
    do {                                              \
        ++checks;                                     \
        if (!(cond)) {                                \
            ++fails;                                  \
            printf("FAIL %s: ", cur);                 \
            printf(__VA_ARGS__);                      \
            printf("\n");                             \
        }                                             \
    } while (0)

// load_image_stb exits with status 0 on a file it cannot read, which `make test` would take for a pass
static void bail(void)
{
    if (!finished) {
        printf("FAIL: the program exited before the end (a library call exited)\n");
        fflush(stdout);
        _exit(1);
    }
}

static int finite_f(float x)
{
    uint32_t b;
    memcpy(&b, &x, sizeof b);
    return (b & 0x7f800000U) != 0x7f800000U;
}

static char *slurp(const char *path, size_t *len)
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

static double now(void)
{
    struct timeval tv;
    gettimeofday(&tv, 0);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

// the sorted category ids of COCO: coco_ids[] of examples/detector.c, written out here again
static const int coco_ids[80] = {1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,17,18,19,20,21,22,23,24,25,27,28,31,32,33,34,35,36,37,38,39,40,41,42,43,44,46,47,48,49,50,
                                 51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,67,70,72,73,74,75,76,77,78,79,80,81,82,84,85,86,87,88,89,90};

typedef struct {
    char name[260];
    int ordinal, cls;
    char *counts;
} sample_t;

typedef struct {
    long images, with_ann, noncrowd, crowd, degenerate;
    int class_ids[100], nclass;
    sample_t *s;
    int ns;
} expected_t;

static int read_expected(const char *path, expected_t *e)
{
    size_t len;
    char *t = slurp(path, &len), *line, *save = 0;
    if (!t) return -1;
    memset(e, 0, sizeof *e);
    e->s = calloc(4000, sizeof(sample_t));
    for (line = strtok_r(t, "\n", &save); line; line = strtok_r(0, "\n", &save)) {
        if (strncmp(line, "images\t", 7) == 0) e->images = atol(line + 7);
        else if (strncmp(line, "images_with_annotations\t", 24) == 0) e->with_ann = atol(line + 24);
        else if (strncmp(line, "annotations_noncrowd\t", 21) == 0) e->noncrowd = atol(line + 21);
        else if (strncmp(line, "crowd\t", 6) == 0) e->crowd = atol(line + 6);
        else if (strncmp(line, "degenerate_noncrowd\t", 20) == 0) e->degenerate = atol(line + 20);
        else if (strncmp(line, "class_ids\t", 10) == 0) {
            char *p = line + 10, *end;
            while (*p && e->nclass < 100) {
                e->class_ids[e->nclass++] = (int)strtol(p, &end, 10);
                if (end == p) break;
                p = *end == ',' ? end + 1 : end;
            }
        } else if (strncmp(line, "S\t", 2) == 0 && e->ns < 4000) {
            char *f[4], *p = line + 2;
            int k;
            for (k = 0; k < 4; ++k) {
                f[k] = p;
                p = strchr(p, '\t');
                if (!p && k < 3) return -2;
                if (p) *p++ = 0;
            }
            snprintf(e->s[e->ns].name, sizeof e->s[e->ns].name, "%s", f[0]);
            e->s[e->ns].ordinal = atoi(f[1]);
            e->s[e->ns].cls = atoi(f[2]);
            e->s[e->ns].counts = strdup(f[3]);
            ++e->ns;
        }
    }
    free(t);
    return 0;
}

// ---------------------------------------------------------------- 35
static void st_convert(const char *dir, const expected_t *e, ayolo_labels *L)
{
    char path[1100], *out, *line, *save = 0;
    int ni, nc, no, segm, i, with = 0;
    long vals[9], n = 0;
    static const char *keys[9] = {"images=", "images_with_objects=", "annotations=", "objects=", "dropped_crowd=", "dropped_degenerate_box=",
                                  "dropped_polygon_parts=", "objects_without_polygon=", "classes="};
    cur = "real_convert";
    ayolo_labels_info(L, &ni, &nc, &no, &segm);
    CHECK(ni == 5000 && ni == e->images, "images: the reader has %d, pycocotools %ld", ni, e->images);
    CHECK(nc == 80, "classes: %d", nc);
    CHECK(segm == 1, "segm: %d", segm);
    CHECK(no == e->noncrowd - e->degenerate, "objects: the reader has %d, pycocotools' non-crowd count %ld minus the degenerate %ld is %ld", no, e->noncrowd, e->degenerate,
          e->noncrowd - e->degenerate);
    CHECK(e->nclass == 80, "expected.txt holds %d category ids", e->nclass);
    for (i = 0; i < 80 && i < e->nclass; ++i) CHECK(e->class_ids[i] == coco_ids[i], "category id %d is %d, coco_ids[%d] is %d", i, e->class_ids[i], i, coco_ids[i]);
    for (i = 0; i < ni; ++i) {   // the images with objects (an image that has only crowd annotations has none)
        const char *name;
        int w, h, first, nobj;
        ayolo_labels_image(L, i, &name, &w, &h, &first, &nobj);
        if (nobj > 0) ++with;
    }
    CHECK(with <= e->with_ann, "images with objects: the reader has %d, more than pycocotools' %ld with annotations", with, e->with_ann);
    snprintf(path, sizeof path, "%s/convert.out", dir);
    out = slurp(path, 0);
    CHECK(out != 0, "cannot read %s", path);
    if (!out) return;
    for (line = strtok_r(out, "\n", &save); line && n < 9; line = strtok_r(0, "\n", &save), ++n) {
        size_t kl = strlen(keys[n]);
        if (strncmp(line, keys[n], kl) != 0) {
            CHECK(0, "convert.out line %ld is \"%s\", want one starting with %s", n + 1, line, keys[n]);
            vals[n] = -1;
        } else vals[n] = atol(line + kl);
    }
    CHECK(n == 9, "convert.out holds %ld lines, want 9", n);
    if (n == 9) {
        CHECK(vals[0] == ni && vals[3] == no && vals[8] == nc, "convert.out disagrees with the reader: images %ld/%d objects %ld/%d classes %ld/%d", vals[0], ni, vals[3], no, vals[8], nc);
        CHECK(vals[2] == vals[3] + vals[4] + vals[5], "annotations %ld != objects %ld + dropped_crowd %ld + dropped_degenerate_box %ld", vals[2], vals[3], vals[4], vals[5]);
        CHECK(vals[2] == e->noncrowd + e->crowd, "annotations %ld != pycocotools' %ld + %ld", vals[2], e->noncrowd, e->crowd);
        CHECK(vals[4] == e->crowd, "dropped_crowd %ld != pycocotools' crowd count %ld", vals[4], e->crowd);
        CHECK(vals[5] == e->degenerate, "dropped_degenerate_box %ld != the generator's count %ld", vals[5], e->degenerate);
        CHECK(vals[1] == with, "images_with_objects %ld != the reader's %d", vals[1], with);
    }
    free(out);
}

// ---------------------------------------------------------------- 36
static void st_poly(const expected_t *e, ayolo_labels *L)
{
    int i, bad = 0, box_bad = 0, cls_bad = 0, missing = 0, refused = 0, compared = 0;
    cur = "real_poly";
    CHECK(e->ns == 3000, "expected.txt holds %d sampled objects, want 3000", e->ns);
    for (i = 0; i < e->ns; ++i) {
        const sample_t *s = &e->s[i];
        int idx = ayolo_labels_find(L, s->name), w, h, first, nobj, cls, np, q;
        const char *name;
        double box[4];
        rle_t parts[64], merged;
        int nparts = 0, ok = 1;
        char *str;
        if (idx < 0) {
            ++missing;
            continue;
        }
        ayolo_labels_image(L, idx, &name, &w, &h, &first, &nobj);
        if (s->ordinal < 0 || s->ordinal >= nobj) {
            ++missing;
            continue;
        }
        ayolo_labels_object(L, first + s->ordinal, &cls, box, &np);
        if (cls != s->cls) ++cls_bad;
        if (!(box[0] >= 0 && box[0] < box[2] && box[2] <= w && box[1] >= 0 && box[1] < box[3] && box[3] <= h)) ++box_bad;
        if (np < 1 || np > 64) {
            ++refused;
            continue;
        }
        for (q = 0; q < np && ok; ++q) {
            const double *xy;
            int k;
            const char *why = "";
            ayolo_labels_poly(L, first + s->ordinal, q, &xy, &k);
            if (rle_from_poly(&parts[nparts], xy, (size_t)k, (uint32_t)h, (uint32_t)w, &why)) ok = 0;
            else ++nparts;
        }
        if (!ok || rle_merge(&merged, parts, (size_t)nparts)) {
            ++refused;
            for (q = 0; q < nparts; ++q) rle_free(&parts[q]);
            continue;
        }
        str = rle_to_string(merged.cnts, merged.m);
        ++compared;
        if (!str || strcmp(str, s->counts) != 0) ++bad;
        free(str);
        rle_free(&merged);
        for (q = 0; q < nparts; ++q) rle_free(&parts[q]);
    }
    CHECK(missing == 0, "%d sampled objects are not in the table (name or ordinal)", missing);
    CHECK(cls_bad == 0, "%d sampled objects have another class than pycocotools' category rank", cls_bad);
    CHECK(box_bad == 0, "%d sampled boxes are not inside their image", box_bad);
    CHECK(refused == 0, "%d sampled objects could not be rasterised", refused);
    CHECK(compared == e->ns && bad == 0, "%d of %d rasterisations differ from pycocotools' annToRLE string", bad, compared);
}

// ---------------------------------------------------------------- 37
static void st_dims(const char *root, ayolo_labels *L)
{
    int ni, nc, no, segm, i, bad = 0, unreadable = 0;
    cur = "real_dims";
    ayolo_labels_info(L, &ni, &nc, &no, &segm);
    for (i = 0; i < ni; ++i) {
        const char *name;
        int w, h, first, nobj, iw = 0, ih = 0, ic = 0;
        char path[1100];
        ayolo_labels_image(L, i, &name, &w, &h, &first, &nobj);
        snprintf(path, sizeof path, "%s/coco/val2017/%s", root, name);
        if (!stbi_info(path, &iw, &ih, &ic)) ++unreadable;
        else if (iw != w || ih != h) ++bad;
    }
    CHECK(unreadable == 0, "%d of %d images cannot be read by stbi_info", unreadable, ni);
    CHECK(bad == 0, "%d of %d images have another size than the packed file says", bad, ni);
}

// ---------------------------------------------------------------- 38
static data load_batch(ayolo_labels *L, char **paths, int m, int n, int threads, unsigned long long seed, float mosaic)
{
    load_args a;
    data d;
    pthread_t th;
    memset(&a, 0, sizeof a);
    memset(&d, 0, sizeof d);
    a.threads = threads;
    a.paths = paths;
    a.n = n;
    a.m = m;
    a.w = a.h = 640;
    a.num_boxes = 100;
    a.classes = 80;
    a.type = AYOLO_DATA;
    a.d = &d;
    a.ay_labels = (struct ayolo_labels *)L;
    a.ay = ayolo_params_default();
    a.ay.mosaic = mosaic;
    a.ay_seed = seed;
    a.ay_plane = 1;
    th = load_data(a);
    pthread_join(th, 0);
    return d;
}

static void st_loader(const char *root, ayolo_labels *L)
{
    int ni, nc, no, segm, i, m, batch;
    char **paths;
    long hist[6] = {0, 0, 0, 0, 0, 0};
    long bad_x = 0, bad_row = 0, bad_plane = 0, bad_near = 0, nrows_total = 0, nplane_px = 0;
    double t0, dt;
    cur = "real_loader";
    ayolo_labels_info(L, &ni, &nc, &no, &segm);
    m = ni;
    paths = calloc((size_t)m, sizeof(char *));
    for (i = 0; i < m; ++i) {
        const char *name;
        int w, h, first, nobj;
        ayolo_labels_image(L, i, &name, &w, &h, &first, &nobj);
        paths[i] = malloc(strlen(root) + strlen(name) + 32);
        sprintf(paths[i], "%s/coco/val2017/%s", root, name);
    }
    for (batch = 0; batch < 25; ++batch) {   // 200 samples
        data d = load_batch(L, paths, m, 8, 4, 1000 + (unsigned long long)batch, 0.5f);
        int r, k;
        CHECK(d.X.rows == 8 && d.y.rows == 8 && d.X.cols == 3 * 640 * 640 && d.y.cols == 500 + 160 * 160, "batch %d: X %dx%d y %dx%d", batch, d.X.rows, d.X.cols, d.y.rows, d.y.cols);
        if (d.X.rows != 8 || d.y.cols != 500 + 160 * 160) {
            free_data(d);
            break;
        }
        for (r = 0; r < 8; ++r) {
            const float *y = d.y.vals[r], *plane = y + 500;
            int nrows = 0, gap = 0;
            for (k = 0; k < d.X.cols; ++k)
                if (!finite_f(d.X.vals[r][k]) || d.X.vals[r][k] < 0 || d.X.vals[r][k] > 1) ++bad_x;
            for (k = 0; k < 100; ++k) {
                const float *row = y + 5 * k;
                if (row[0] == 0) {
                    gap = 1;
                    if (row[1] != 0 || row[2] != 0 || row[3] != 0 || row[4] != 0) ++bad_row;
                    continue;
                }
                if (gap) ++bad_row;
                ++nrows;
                if (!(row[0] >= 1.0f / 640 && row[2] > 2.0f / 640 && row[3] > 2.0f / 640 && row[1] > 0 && row[4] >= 0 && row[4] < 80 && row[4] == (float)(int)row[4] &&
                      row[0] - row[2] / 2 >= -1e-5f && row[0] + row[2] / 2 <= 1 + 1e-5f && row[1] - row[3] / 2 >= -1e-5f && row[1] + row[3] / 2 <= 1 + 1e-5f))
                    ++bad_row;
            }
            nrows_total += nrows;
            hist[nrows == 0 ? 0 : nrows <= 5 ? 1 : nrows <= 10 ? 2 : nrows <= 20 ? 3 : nrows <= 40 ? 4 : 5]++;
            for (k = 0; k < 160 * 160; ++k) {
                float v = plane[k];
                int j = (int)v, px = k % 160, py = k / 160;
                if (!(v >= 0 && v <= (float)nrows && v == (float)j)) {
                    ++bad_plane;
                    continue;
                }
                if (j > 0) {   // the pixel centre (4 px + 2, 4 py + 2) lies within 4 net pixels of the box of row j - 1
                    const float *row = y + 5 * (j - 1);
                    double x1 = (row[0] - row[2] / 2.0) * 640, x2 = (row[0] + row[2] / 2.0) * 640, y1 = (row[1] - row[3] / 2.0) * 640, y2 = (row[1] + row[3] / 2.0) * 640;
                    double cx = 4.0 * px + 2, cy = 4.0 * py + 2;
                    ++nplane_px;
                    if (cx < x1 - 4 || cx > x2 + 4 || cy < y1 - 4 || cy > y2 + 4) ++bad_near;
                }
            }
        }
        free_data(d);
    }
    CHECK(bad_x == 0, "%ld X values are outside [0,1] or not finite", bad_x);
    CHECK(bad_row == 0, "%ld invalid rows or row floats", bad_row);
    CHECK(bad_plane == 0, "%ld plane values are not integers from 0 to the row count", bad_plane);
    CHECK(bad_near == 0, "%ld of %ld plane pixels lie more than 4 net pixels from their row's box", bad_near, nplane_px);
    CHECK(nplane_px > 1000, "only %ld plane pixels in 200 samples: the masks are empty", nplane_px);
    printf("INFO real_loader: 200 samples, %ld rows (mean %.1f per sample); rows per sample 0: %ld, 1-5: %ld, 6-10: %ld, 11-20: %ld, 21-40: %ld, 41-100: %ld\n", nrows_total,
           nrows_total / 200.0, hist[0], hist[1], hist[2], hist[3], hist[4], hist[5]);
    {   // throughput of one thread, with decode: letterbox (mosaic 0) and mosaic (1)
        float mos[2] = {0.0f, 1.0f};
        int t;
        for (t = 0; t < 2; ++t) {
            data d;
            t0 = now();
            d = load_batch(L, paths, m, 24, 1, 5000, mos[t]);
            dt = now() - t0;
            printf("INFO real_loader: %s, S = 640, plane on, 1 thread, with decode: %.1f samples/s per thread\n", t ? "mosaic" : "letterbox", d.X.rows / dt);
            free_data(d);
        }
    }
    for (i = 0; i < m; ++i) free(paths[i]);
    free(paths);
}

int main(void)
{
    const char *root = getenv("YOLO_DATA");
    char dir[1024], path[1100], err[512];
    expected_t e;
    ayolo_labels *L = 0;
    atexit(bail);
    if (!root || !root[0]) {
        printf("SKIP ayreal (YOLO_DATA is not set)\n");
        finished = 1;
        return 0;
    }
    snprintf(dir, sizeof dir, "%s/coco/darknet_val", root);
    snprintf(path, sizeof path, "%s/expected.txt", dir);
    if (read_expected(path, &e) != 0) {
        printf("SKIP ayreal (%s does not exist: run tools/gen_ay_real.py)\n", path);
        finished = 1;
        return 0;
    }
    snprintf(path, sizeof path, "%s/val.ayl", dir);
    if (ayolo_labels_read(path, &L, err, sizeof err)) {
        printf("FAIL: cannot read %s: %s\n", path, err);
        finished = 1;
        return 1;
    }
    st_convert(dir, &e, L);
    st_poly(&e, L);
    st_dims(root, L);
    st_loader(root, L);
    ayolo_labels_free(L);
    finished = 1;
    if (fails) {
        printf("ayreal: FAILED %d of %d checks\n", fails, checks);
        return 1;
    }
    printf("ayreal: PASS (%d checks)\n", checks);
    return 0;
}
