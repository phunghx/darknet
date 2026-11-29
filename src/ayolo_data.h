#ifndef AYOLO_DATA_H
#define AYOLO_DATA_H

#include "darknet.h"

#include <stddef.h>
#include <stdint.h>

// COCO training data (.planmcp/spec-m2d1-train-data.md): the packed label file (tools/coco2darknet.py writes it), a pure seeded
// sampler (letterbox or YOLOv8-style mosaic, one random affine, flip, HSV, box filter, instance plane) and the AYOLO_DATA loader.
//
// Geometry is double and continuous: pixel (i,j) covers [i,i+1) x [j,j+1) with centre (i+.5, j+.5), for pixels, boxes and
// polygons alike. W x H = net_w x net_h is the output; Wp x Hp = W/4 x H/4 the plane. A "tile" is one source image placed in
// the sample, the "canvas" the coordinate system the tiles are placed in (2S x 2S for a mosaic, W x H for a letterbox).
//
// This file is compiled without fast-math (Makefile): finiteness tests and divisions are exact. No writable global state.

typedef struct ayolo_labels ayolo_labels;

// ---------------------------------------------------------------- the packed label file
// Reader messages are "<name>: line <n>: <reason>" (spec D14); every function returns 0, or -1 with err set.
int ayolo_labels_parse(const char *name, const char *buf, size_t len, ayolo_labels **L, char *err, size_t errlen);
int ayolo_labels_read(const char *path, ayolo_labels **L, char *err, size_t errlen);
void ayolo_labels_free(ayolo_labels *L);
// the file-order index of the image called base (no '/'), or -1
int ayolo_labels_find(const ayolo_labels *L, const char *base);
void ayolo_labels_info(const ayolo_labels *L, int *ni, int *nc, int *no, int *segm);
// image i: its name (owned by L), size, the index of its first object and its object count
void ayolo_labels_image(const ayolo_labels *L, int i, const char **name, int *w, int *h, int *first, int *nobj);
// object o (0 <= o < no): class, box x1 y1 x2 y2 in original pixels, polygon count
void ayolo_labels_object(const ayolo_labels *L, int o, int *cls, double box[4], int *npoly);
// polygon q of object o: k points, xy[2k] (owned by L)
void ayolo_labels_poly(const ayolo_labels *L, int o, int q, const double **xy, int *k);
// FNV-1a 64 over the names, sizes, classes, boxes and coordinates (bit patterns)
uint64_t ayolo_labels_hash(const ayolo_labels *L);

// ---------------------------------------------------------------- the generator (splitmix64, spec D15)
uint64_t ayolo_next(uint64_t *st);                 // st += 0x9E3779B97F4A7C15; the finaliser of st
double ayolo_u01(uint64_t *st);                    // (next >> 11) * 2^-53
int ayolo_below(uint64_t *st, int n);              // min(floor(u01 * n), n - 1), n >= 1
uint64_t ayolo_state(uint64_t seed, uint64_t j);   // the finaliser of seed + (j+1)*gamma: the j-th output of the generator seeded with `seed`

// ---------------------------------------------------------------- parameters (spec D20)
int ayolo_params_check(const ayolo_params *P, char *err, size_t n);
// the keys mosaic, scale, translate, flip_lr, hsv_h, hsv_s, hsv_v, area_thr of a data file; absent keys keep the defaults
int ayolo_params_read(list *options, ayolo_params *P, char *err, size_t n);

// ---------------------------------------------------------------- the sampler (spec D23)
typedef struct ayolo_source {
    int n;                                                                          // positions 0..n-1
    int (*entry)(void *ctx, int p, char *err, size_t n);                            // the packed image of position p, or -1
    int (*load)(void *ctx, int p, image *out, char *err, size_t n);                 // an owned 3-channel image (the sampler frees it)
    void *ctx;
} ayolo_source;

// the context of the source over a list of paths: a path is mapped by its basename
typedef struct ayolo_paths {
    const ayolo_labels *L;
    char **paths;
    int m;
} ayolo_paths;
void ayolo_source_paths(ayolo_source *s, ayolo_paths *store, const ayolo_labels *L, char **paths, int m);

typedef struct ayolo_stats {
    int objects, outside, filtered, cut, kept, mosaic;
} ayolo_stats;

// One sample from the 13 uniforms u[0..12] (each in [0,1)): x 3*W*H floats (CHW RGB in [0,1], every pixel written), rows 5*max
// floats (x y w h class, all written, 0 ends the list), plane Hp*Wp floats or NULL. p0 = the position of the main image.
int ayolo_sample_u(const ayolo_labels *L, const ayolo_source *src, int p0, int W, int H, const ayolo_params *P, const double *u,
                   int max, float *x, float *rows, float *plane, ayolo_stats *stats, char *err, size_t errlen);
// the same with the 13 draws taken from *rng (exactly 13, whatever the branch)
int ayolo_sample(const ayolo_labels *L, const ayolo_source *src, int p0, int W, int H, const ayolo_params *P, uint64_t *rng,
                 int max, float *x, float *rows, float *plane, ayolo_stats *stats, char *err, size_t errlen);

data load_data_ayolo(load_args a);

#endif
