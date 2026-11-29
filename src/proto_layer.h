#ifndef PROTO_LAYER_H
#define PROTO_LAYER_H

#include "darknet.h"
#include "layer.h"
#include "network.h"
#include "rle.h"

#include <stdint.h>

// Instance masks, YOLOv8-seg style (see .planmcp/spec-m2c2-proto-masks.md).
//
// A [detect] head with mask=NM has 4 + classes + NM input planes; the last NM are raw coefficients a_k.
// A [proto] layer holds the NM prototype planes P_k at 1/4 of the net input (Wp = net.w/4, Hp = net.h/4).
// The mask logit of a cell is z(p) = sum_k a_k P_k(p) at every prototype pixel p.
//
// [proto] is an identity copy of its input that owns the prototype delta and the block of net->truth that
// holds the ground-truth plane: Hp*Wp floats per image, row-major py*Wp + px, 0 = background, j + 1 = the
// object of truth row j (the later row wins where objects overlap). It reads truth through truth_block
// like a loss layer, so layout_truth sizes the block from its `truths`.

#define MASK_STRIDE 4    // the prototype plane is the net input / MASK_STRIDE
#define MASK_MAX 64      // the largest NM

layer make_proto_layer(int batch, int w, int h, int nm);
void forward_proto_layer(const layer l, network net);
void backward_proto_layer(const layer l, network net);
void resize_proto_layer(layer *l, int w, int h);

#ifdef GPU
void forward_proto_layer_gpu(const layer l, network net);
void backward_proto_layer_gpu(const layer l, network net);
#endif

// The prototype plane of a net input of net_w x net_h: 0 and *wp, *hp set when both are positive multiples of
// MASK_STRIDE, else -1 (wp, hp untouched).
int mask_plane_size(int net_w, int net_h, int *wp, int *hp);

// One ground-truth object for mask_plane_build: polygons (npoly of them; polygon q has k[q] points, its
// coordinates x0, y0, x1, y1, ... in pixels of the net input), or, when `rle` is not NULL, an RLE of any size
// that is sampled at the plane (the polygons are then ignored). npoly 0 and no rle: an empty object.
typedef struct {
    int npoly;
    const double *const *xy;
    const int *k;
    const rle_t *rle;
} mask_obj;

// Fills plane (Hp*Wp floats, see above) from the n objects, object j writing j + 1. A polygon is scaled by
// 1/MASK_STRIDE and rasterised at Hp x Wp with rle_from_poly, the polygons of one object are merged; an RLE
// object is sampled nearest at the centre of each plane pixel (source pixel floor((px + .5) * sw / Wp)).
// Returns 0, or -1 with a static reason in *why (when not NULL) and the plane untouched or partly written:
// a size that mask_plane_size refuses, NULL plane or obj, n < 0 or n > 2^24 - 2 (the indices must stay exact
// floats), a polygon rle_from_poly refuses (a point count of 0, a coordinate that is not finite, ...), an RLE
// that does not pass rle_check.
int mask_plane_build(float *plane, int net_w, int net_h, const mask_obj *obj, int n, const char **why);

// The mask loss of image b of a [detect] head with masks, from its positives: cell[i] (index j*W + i of the
// head's grid) and the truth row row[i] (the position in the head's block, from 0) of positive i < npos.
// norm = max(T, 1) of the head and image. Returns the image's term
//     mask_gain / norm * sum_i L_i,   L_i = mean over the crop of the box of BCE(z, plane == row + 1)
// and ADDS minus its gradient into head.delta (the coefficient planes of image b) and into the delta of the
// [proto] layer net.layers[head.proto_layer] (image b). Pixels whose logit is not finite add nothing. Nothing
// is added for a positive whose crop holds no pixel centre.
double detect_mask_loss(const layer head, network net, int b, int npos, const int *cell, const int *row, double norm);

// The mask of one detection on the original w x h image, from its NM coefficients and the prototype planes
// proto (nm planes of hp x wp), for a net input netw x neth that held the image letterboxed. bb = the
// detection's box in pixels of the original image (get_network_boxes with relative 0). out: w*h bytes of 0
// and 1, column-major (index x*h + y, as rle_encode). Returns 0, or -1 for a size that cannot be mapped.
int mask_decode(uint8_t *out, int w, int h, const float *proto, int nm, int hp, int wp, const float *coef, box bb, int netw, int neth);

// Masks of the detections of the last forward pass (batch item 0) of a net with mask heads. For every i < n
// with want[i], counts[i] = the compressed RLE counts string (malloc) of its mask on the w x h image, else NULL.
// One detection at a time: nothing but one mask is ever decoded. Returns how many were computed, -1 when the
// net has no mask head or an argument is unusable. On a GPU net the prototype planes are pulled first.
int detect_masks(network *net, const detection *dets, int n, int w, int h, const unsigned char *want, char **counts);

// a malloc'd copy of a counts string with every backslash doubled: the JSON escape of the writer
char *mask_counts_escape(const char *counts);

#endif
