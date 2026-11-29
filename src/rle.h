// COCO run-length masks in C: a port of the parts of pycocotools' maskApi.c (2.0.11) that mask AP needs.
//
// A mask is an RLE {h, w, m, cnts[]}: h rows, w columns, column-major (the pixel of row y and column x is
// index x*h+y), counts alternate 0-runs and 1-runs and start with a 0-run (which may be 0). A mask of a
// 6 x 8 image whose pixels are all 0 is [48]; all 1 is [0, 48].
//
// The formulas are written out in .planmcp/spec-m2c1-segm-ap.md (section 2) and were checked against
// pycocotools' compiled _mask.abi3.so (there is no maskApi.c on disk). src/rle.c is compiled with
// -fno-fast-math -ffp-contract=off (Makefile) and calls fma() at the three sites where the wheel's compiler
// contracted a multiply and an add: the oracle is the arm64 wheel. With plain (unfused) arithmetic 2 of the 36 781 ground-truth
// masks of val2017 differ from the wheel's (annotation ids 26399 and 26883) and no AP number of the semi-synthetic set changes; a
// pycocotools built without fused multiply-add may therefore differ from this code on those two masks (not checked: no x86-64 wheel).
//
// Functions return 0, or -1 with a static reason in *why where they take one. Nothing leaks on -1.
// An rle_t that is a view over a borrowed pool is never passed to rle_free.
#ifndef RLE_H
#define RLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RLE_MAX_PIXELS 2147483647ULL   // h * w of any image that carries a mask
#define RLE_MAX_COORD 1048576.0        // |coordinate| of a polygon: 2^20, so (int)(5*v+.5) is defined
#define RLE_MAX_WALK 16777216ULL       // points of the walk along one polygon: 2^24

typedef struct {
    uint32_t h, w;
    size_t m;
    uint32_t *cnts;
} rle_t;

void rle_free(rle_t *r);

// mask: h*w bytes of 0 and 1, column-major (a byte other than 0 and 1 is outside the contract). h or w 0 is refused.
int rle_encode(rle_t *r, const uint8_t *mask, uint32_t h, uint32_t w);
// mask: h*w bytes. Refused when the counts do not add up to h*w.
int rle_decode(const rle_t *r, uint8_t *mask);

// sum of the counts at odd index
uint64_t rle_area(const uint32_t *cnts, size_t m);
// maskApi rleToBbox: x, y, w, h of the mask (zeros for an empty one)
void rle_bbox(uint32_t h, const uint32_t *cnts, size_t m, double bb[4]);

// union of n masks (rleMerge): n = 1 copies; n = 0 or a size mismatch is refused
int rle_merge(rle_t *out, const rle_t *rs, size_t n);

// rleFrPoly: the polygon xy[0..2k) (k points; a polygon of n numbers uses k = n div 2) on an h x w image.
// Refused: k = 0, h or w 0, h*w over RLE_MAX_PIXELS, a coordinate that is not finite or beyond RLE_MAX_COORD,
// a walk over RLE_MAX_WALK points.
int rle_from_poly(rle_t *r, const double *xy, size_t k, uint32_t h, uint32_t w, const char **why);
// rleFrBbox: the polygon (xs,ys) (xs,ye) (xe,ye) (xe,ys), xe = xs + bb[2], ye = ys + bb[3]
int rle_from_bbox(rle_t *r, const double bb[4], uint32_t h, uint32_t w, const char **why);

// the compressed counts string (malloc, NUL terminated); NULL when out of memory
char *rle_to_string(const uint32_t *cnts, size_t m);
// Syntax only (no sum test): chars 48..111, at most 7 groups per value, every value in [0, 2^32). On -1, *off is
// the index of the offending char (of the first char of a bad value) and *why a static reason.
int rle_from_string(rle_t *r, const char *s, size_t n, uint32_t h, uint32_t w, size_t *off, const char **why);

// A mask read from a file must pass this before rle_iou sees it: m >= 1, no zero count at index >= 1, the counts add
// up to h*w, h and w >= 1, h*w <= RLE_MAX_PIXELS.
int rle_check(const rle_t *r, const char **why);

// maskApi rleIou for one pair, pycocotools semantics (a size mismatch gives -1 when the boxes overlap, else 0).
// Both masks must have passed rle_check (a pair of lists that do not add up to the same total never returns in
// pycocotools; here the walk stops).
double rle_iou(const rle_t *d, const rle_t *g, int crowd);
// the same with the bounding boxes given (rle_bbox of each mask): the evaluator's entry
double rle_iou_bb(const rle_t *d, const double dbb[4], const rle_t *g, const double gbb[4], int crowd);
// out[i*ng+j] for dt i and gt j; crowd may be NULL
void rle_iou_matrix(const rle_t *d, size_t nd, const rle_t *g, size_t ng, const uint8_t *crowd, double *out);

#ifdef __cplusplus
}
#endif

#endif
