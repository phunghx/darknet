#ifndef AYOLO_TRAIN_H
#define AYOLO_TRAIN_H

#include "darknet.h"
#include "ayolo_data.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

// Training driver for [detect] nets on the AYOLO_DATA loader (.planmcp/spec-m2d2-model-train.md): `darknet detector train` with a data
// cfg that holds `packed`, `check`, `bench`. Library-level pieces are public for the tests.
//
// This file is compiled without fast-math (Makefile): finiteness tests on the loss, the schedule echo and the log numbers are exact.
// Messages that a function returns in `err` carry no "train: " prefix; the driver prints `train: <message>` on stderr.
// Every int function returns 0, or -1 (or 1 for the drivers) with the reason; none of them calls exit() except through the library's
// own error() / file_error().

// ---------------------------------------------------------------- test seam (spec D25)
// NULL in production. Called at "loss" (arg = double[4]: loss, box, cls, mask, writable: after the step, before the finiteness test) and at
// "commit" (arg = the tmp path of a checkpoint file: after it was written, before the size check). batch = the step.
extern void (*ayt_hook)(const char *point, size_t batch, void *arg);

// ---------------------------------------------------------------- small pieces
// a strict decimal integer: digits only (no sign, no space, no suffix), lo <= value <= hi; 0, or -1 with *out untouched
int ayt_parse_int(const char *s, long lo, long hi, long *out);
// mosaic of batch b (1-based): 0 when close > 0 and b > max_batches - close, else m
double ayt_mosaic_for_batch(double m, size_t b, size_t max_batches, long close);
// trainable parameters (convolutions: weights + biases + scales) and 2 x convolution multiply-adds / 1e9
double ayt_net_params(network *net);
double ayt_net_gflops(network *net);
// the keys of ayolo_params_read, with area_thr .01 when there is a plane and the key is absent (else .1)
int ayt_params_read(list *options, int plane, ayolo_params *P, char *err, size_t n);

// ---------------------------------------------------------------- the run (data cfg keys + net)
typedef struct ayt_run {
    // data cfg
    int classes, seed, threads, save_every, log_every, close_mosaic, val_every, valid_max, mask_maxdets, segm;
    ayolo_params params;
    // net
    int w, h, imgs, max_batches, num_boxes, plane, plane_first;
    // set by the driver after ayt_run_init
    struct ayolo_labels *labels;
    char **paths;
    int m;
} ayt_run;

// the data cfg keys of spec D18 other than train, packed, backup, valid, gt and names, and what follows from the net; 0 or -1
int ayt_run_init(ayt_run *r, network *net, list *options, char *err, size_t n);
// the load_args of batch b (1-based): AYOLO_DATA, ay_first = (b-1) * imgs
load_args ayt_batch_args(const ayt_run *r, size_t batch);

// ---------------------------------------------------------------- the state file (spec D24)
typedef struct ayt_meta {
    uint32_t flags;      // bit 0: EMA present, bit 1: moments present (set by save from the net, read by load)
    uint64_t batch, seen, t, seed;
    uint32_t imgs, ntensors;
    double avg_loss, best_ap;
    uint64_t best_batch;
} ayt_meta;
// size in bytes of the state file of this net
long ayt_state_size(network *net);
// writes path (not atomically: the driver writes a tmp and commits it). batch, seed, avg_loss, best_ap and best_batch come from m;
// flags, seen, t, imgs and ntensors from the net
int ayt_state_save(network *net, const char *path, const ayt_meta *m, char *err, size_t n);
// m->seed is the seed the data cfg says (input); m is filled from the file. Overwrites weights, moments, shadow, *seen, *t; on -1 the
// net is untouched. Reasons: "<path>: cannot open | bad magic | byte order | truncated | checksum mismatch | tensor count N, the net has M
// (another cfg?) | tensor K has A values, the net has B | the state has no EMA but the net sets ema (and the reverse) | ... | batch size
// imgs A, the net has B | seen S is not batch * imgs | seed S, the data cfg says T".
int ayt_state_load(network *net, const char *path, ayt_meta *m, char *err, size_t n);
// stat(tmp) must be `expected` bytes; then fsync and rename onto `final`. Else err = "<final>: wrote N bytes, expected M", tmp removed
int ayt_commit(const char *tmp, const char *final, long expected, char *err, size_t n);
// the ground-truth TSV restricted to the images ids[0..nids): file order, header counts rewritten, nothing written on -1; out NULL: only the checks
int ayt_subset_gt(const char *gt, const int *ids, int nids, const char *out, char *err, size_t n);

// ---------------------------------------------------------------- the commands
// `darknet detector check`: 0, or 1 with the problem lines on errf; on success one line on out
int ayolo_check(const char *datacfg, FILE *out, FILE *errf);
// `darknet detector train` with a packed data cfg. steps 0 = to max_batches, else at most that many more batches. 0, or 1 after
// printing `train: <message>` on stderr. self = argv[0] (the validation child is `self detector map ...`)
int ayolo_train(const char *datacfg, const char *cfg, const char *weights, int gpu, int resume, int clear, long steps, const char *self);
// `darknet detector bench`: loader = "T,T,..." or NULL. 0, or 1 after printing `bench: <message>` on stderr
int ayolo_bench(const char *datacfg, const char *cfg, long steps, long warmup, const char *loader, long epoch_images, int gpu, FILE *out);

#endif
