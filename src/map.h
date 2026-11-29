// COCO box AP in C: a port of pycocotools 2.0.11 COCOeval (iouType 'bbox'),
// a reader for the ground truth in a TSV file (tools/coco2tsv.py writes it from an
// instances_*.json) and a reader for the detections JSON (what `darknet detector
// valid` writes with eval=coco, or what pycocotools' loadRes takes).
//
// The rules copied from cocoeval.py, and where this port differs from it, are in
// .planmcp/spec-m2b-map.md. Doubles everywhere. src/map.c is compiled with
// -fno-fast-math -ffp-contract=off (see the Makefile): a recip-multiply or an
// FMA would move a match or a searchsorted result.
//
// Ground-truth file, MAPGT version 1: ASCII, LF line ends, TAB between fields.
//   MAPGT <TAB> 1 <TAB> NI <TAB> NC <TAB> NA
//   NI lines   image_id width height
//   NC lines   category_id
//   NA lines   image_id category_id x y w h area iscrowd      (JSON file order)
// Integers are 0 or [1-9][0-9]* below 2^31, reals the Python repr grammar.
// Every reader returns 0, or -1 with `err` set to "<name>: byte <offset>: <reason>"
// (the 0-based offset of the offending byte, field or object start; a missing line
// or field is reported at the end of the data) or, for a file-level refusal
// (cannot open, size cap), "<name>: <reason>" with no offset. Nothing leaks on -1.
#ifndef MAP_H
#define MAP_H

#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAP_BBOX 0   // the only iou_type; M2c adds the mask case

typedef struct map_gt map_gt;       // opaque: images, categories, annotation columns
typedef struct map_dets map_dets;   // opaque: detection columns

typedef struct {
    int iou_type;                // MAP_BBOX
    int n_iou;                   // 1..16
    double iou_thrs[16];
    int n_rec;                   // 1..128
    double rec_thrs[128];
    int n_max;                   // 1..8, ascending
    int max_dets[8];
    int n_area;                  // 1..8
    double area_lo[8], area_hi[8];   // both bounds inclusive
    char area_lbl[8][8];
} map_params;

// pycocotools' defaults: iouThrs, recThrs, maxDets 1 10 100, areaRng all small medium large.
void map_params_default(map_params *p);

typedef struct {
    int T, R, K, A, M;
    double *precision;   // [T][R][K][A][M], -1 where no ground truth
    double *recall;      // [T][K][A][M]
    double stats[12];    // map_summarize; -1 until then
    int n_dropped;       // detections of categories outside the ground truth
} map_result;

#define MAP_P(r, t, ri, k, a, m) \
    ((r)->precision[(((((size_t)(t) * (size_t)(r)->R + (size_t)(ri)) * (size_t)(r)->K + (size_t)(k)) * (size_t)(r)->A + (size_t)(a)) * (size_t)(r)->M + (size_t)(m))])
#define MAP_R(r, t, k, a, m) \
    ((r)->recall[((((size_t)(t) * (size_t)(r)->K + (size_t)(k)) * (size_t)(r)->A + (size_t)(a)) * (size_t)(r)->M + (size_t)(m))])

// Limits the readers enforce; writable so that a test can reach them with a small file.
extern size_t map_limit_file;   // bytes of a file, 1 << 30
extern int map_limit_dets;      // detections in one file, 1 << 24

// ---- readers. The parsers read only buf[0..len) and need no NUL byte.
int map_gt_parse(const char *name, const char *buf, size_t len, map_gt **out, char *err, size_t errlen);
int map_gt_read(const char *path, map_gt **out, char *err, size_t errlen);
void map_gt_free(map_gt *g);
void map_gt_counts(const map_gt *g, int *ni, int *nc, int *na);
// annotation i in file order: image id, category id, box x y w h, area field, iscrowd
void map_gt_ann(const map_gt *g, int i, int *img, int *cat, double bbox[4], double *area, int *crowd);

int map_dets_parse(const char *name, const char *buf, size_t len, map_dets **out, char *err, size_t errlen);
int map_dets_read(const char *path, map_dets **out, char *err, size_t errlen);
void map_dets_free(map_dets *d);
int map_dets_count(const map_dets *d);
void map_dets_get(const map_dets *d, int i, int *img, int *cat, double bbox[4], double *score);

// ---- evaluation
// COCOeval.evaluate + accumulate. Refuses (-1, err set): a detection whose image id is not in the
// ground truth (the message holds the id and the 0-based detection number), iou_type != MAP_BBOX,
// a count of 0 or over its capacity, max_dets not ascending. Detections of categories that are
// not in the ground truth are dropped and counted in n_dropped.
int map_evaluate(const map_gt *g, const map_dets *d, const map_params *p, map_result *r, char *err, size_t errlen);
void map_result_free(map_result *r);
// COCOeval.summarize into r->stats; -1 unless the result has 4 area ranges and 3 maxDets.
int map_summarize(const map_params *p, map_result *r);
// The 12 text lines of summarize, in pycocotools' layout.
void map_print_summary(FILE *out, const map_params *p, const double stats[12]);

// Stable merge sort of the indices 0..n-1, highest score first, ties in index order.
void map_sort_desc(const double *score, int n, int *idx);

// Read the detections at dets_path, evaluate with the default parameters and write the 12 lines
// (raw: 12 lines of %.17g) to out. A note on stderr when detections were dropped.
int map_run(const map_gt *g, const char *dets_path, int raw, FILE *out, char *err, size_t errlen);

// The COCO image id of an image path: the digits after the last '_' of the base name (the part after
// the last '/'), else the whole base name; atoi semantics.
int coco_image_id_from_path(const char *path);

#ifdef __cplusplus
}
#endif

#endif
