// Updates a net 5 times from hash-filled weights and saves the weights file, so
// two builds of the library can be compared with cmp.
//
//   dump_weights <cfg> <gpu -1|0> <extra [net] keys, "-" for none> <out weights file> [real]
//
// It uses nothing but darknet.h, so the same source builds against any
// revision. The extra keys (for example "adam=1") are inserted after the [net]
// line of a copy of the cfg, obj/dump_weights.tmp.cfg; they come first, so they
// win over the same key further down.
//
// The weights come from a CPU net and are loaded into a GPU net, so both start
// from the same bytes. A step on the CPU sets one input and the loss delta
// (target - output) from the hash, runs forward and backward, and updates. A GPU
// step (unless "real" is given) and a step of a net with a recurrent layer
// (the CPU forward of [lstm] in training mode dereferences a delta it never
// allocated) put hash values into the update buffers of every learned tensor
// instead, and update: the GPU backward (cuDNN batch norm, convolution) is not
// deterministic, two runs of one build differ.
//
// [batchnorm] and [deconvolutional] have no parameter list here: their update
// changed on purpose, and their rows are not compared.
#include "darknet.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DW_TMP "obj/dump_weights.tmp.cfg"
#define DW_INIT "obj/dump_weights.init.tmp"
#define DW_STEPS 5

static uint32_t dw_hash(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

// a[i] in [centre - amp, centre + amp)
static void dw_fill(float *a, size_t n, uint32_t seed, float centre, float amp)
{
    size_t i;
    for (i = 0; i < n; ++i) {
        uint32_t h = dw_hash(seed + (uint32_t)i * 0x9e3779b9U);
        a[i] = centre + amp * ((float)(h >> 8) * (1.0f / 8388608.0f) - 1.0f);
    }
}

typedef struct {
    float *p, *g, *gg;   // value, update buffer, update buffer on the device
    size_t n;
    int kind;   // 0 weights, 1 biases, 2 scales, 3 rolling mean, 4 rolling variance
} dw_t;

#ifdef GPU
#define DW_GPU(x) (x)
#else
#define DW_GPU(x) ((float *)0)
#endif

static dw_t dw_w(const layer *l, size_t n)
{
    dw_t t = {l->weights, l->weight_updates, DW_GPU(l->weight_updates_gpu), n, 0};
    return t;
}

static dw_t dw_b(const layer *l, size_t n)
{
    dw_t t = {l->biases, l->bias_updates, DW_GPU(l->bias_updates_gpu), n, 1};
    return t;
}

static dw_t dw_s(const layer *l, size_t n)
{
    dw_t t = {l->scales, l->scale_updates, DW_GPU(l->scale_updates_gpu), n, 2};
    return t;
}

static dw_t dw_stat(float *p, size_t n, int kind)
{
    dw_t t = {p, 0, 0, n, kind};
    return t;
}

static int dw_connected(const layer *l, dw_t *t, int k)
{
    size_t n = (size_t)l->outputs;
    t[k++] = dw_b(l, n);
    t[k++] = dw_w(l, (size_t)l->outputs * l->inputs);
    if (l->batch_normalize) {
        t[k++] = dw_s(l, n);
        t[k++] = dw_stat(l->rolling_mean, n, 3);
        t[k++] = dw_stat(l->rolling_variance, n, 4);
    }
    return k;
}

static int dw_tensors(const layer *l, dw_t *t)
{
    int k = 0;
    if (l->type == CONVOLUTIONAL) {
        size_t n = (size_t)l->n;
        t[k++] = dw_b(l, n);
        if (l->batch_normalize) {
            t[k++] = dw_s(l, n);
            t[k++] = dw_stat(l->rolling_mean, n, 3);
            t[k++] = dw_stat(l->rolling_variance, n, 4);
        }
        t[k++] = dw_w(l, (size_t)l->nweights);
    } else if (l->type == CONNECTED) {
        k = dw_connected(l, t, k);
    } else if (l->type == LAYERNORM) {
        t[k++] = dw_b(l, (size_t)l->c);
        t[k++] = dw_s(l, (size_t)l->c);
    } else if (l->type == RNN) {
        k = dw_connected(l->input_layer, t, k);
        k = dw_connected(l->self_layer, t, k);
        k = dw_connected(l->output_layer, t, k);
    } else if (l->type == GRU) {
        k = dw_connected(l->wz, t, k);
        k = dw_connected(l->wr, t, k);
        k = dw_connected(l->wh, t, k);
        k = dw_connected(l->uz, t, k);
        k = dw_connected(l->ur, t, k);
        k = dw_connected(l->uh, t, k);
    } else if (l->type == LSTM) {
        k = dw_connected(l->wi, t, k);
        k = dw_connected(l->wf, t, k);
        k = dw_connected(l->wo, t, k);
        k = dw_connected(l->wg, t, k);
        k = dw_connected(l->ui, t, k);
        k = dw_connected(l->uf, t, k);
        k = dw_connected(l->uo, t, k);
        k = dw_connected(l->ug, t, k);
    }
    return k;
}

static void dw_params(network *net)
{
    int i, k;
    for (i = 0; i < net->n; ++i) {
        dw_t t[64];
        int nt = dw_tensors(&net->layers[i], t);
        for (k = 0; k < nt; ++k) {
            uint32_t s = dw_hash(0xd00du + (uint32_t)(i * 64 + k));
            if (t[k].kind == 0) dw_fill(t[k].p, t[k].n, s, 0, 0.3f);
            else if (t[k].kind == 1) dw_fill(t[k].p, t[k].n, s, 0, 0.1f);
            else if (t[k].kind == 2) dw_fill(t[k].p, t[k].n, s, 0.75f, 0.25f);
            else if (t[k].kind == 3) dw_fill(t[k].p, t[k].n, s, 0, 0.3f);
            else dw_fill(t[k].p, t[k].n, s, 1.0f, 0.5f);
        }
    }
}

static network *dw_parse(const char *cfg, const char *keys, int gpu)
{
    FILE *in = fopen(cfg, "r"), *out;
    char line[4096];
    network *net;
    int done = 0;
    if (!in) {
        fprintf(stderr, "cannot read %s\n", cfg);
        exit(2);
    }
    out = fopen(DW_TMP, "w");
    if (!out) {
        fprintf(stderr, "cannot write %s (run from the repo root)\n", DW_TMP);
        exit(2);
    }
    while (fgets(line, sizeof line, in)) {
        fputs(line, out);
        if (!done && !strncmp(line, "[net]", 5)) {
            if (strcmp(keys, "-")) fprintf(out, "%s\n", keys);
            done = 1;
        }
    }
    fclose(in);
    fclose(out);
#ifdef GPU
    if (gpu >= 0) cuda_set_device(gpu);
#endif
    gpu_index = gpu;
    net = parse_network_cfg(DW_TMP);
    gpu_index = gpu;
    *net->seen = 0;
    remove(DW_TMP);
    return net;
}

int main(int argc, char **argv)
{
    network *cpu, *net;
    layer *last;
    size_t nin, nout, j;
    float *target, *delta;
    int step, gpu, i, recurrent = 0, hashed = 0;
    if (argc != 5 && argc != 6) {
        fprintf(stderr, "usage: %s <cfg> <gpu -1|0> <extra [net] keys or -> <out> [real]\n", argv[0]);
        return 2;
    }
    gpu = atoi(argv[2]);
    cpu = dw_parse(argv[1], argv[3], -1);
    dw_params(cpu);
    if (gpu >= 0) {
        save_weights(cpu, DW_INIT);
        free_network(cpu);
        net = dw_parse(argv[1], argv[3], gpu);
        load_weights(net, DW_INIT);
        gpu_index = gpu;
        remove(DW_INIT);
    } else {
        net = cpu;
    }
    last = &net->layers[net->n - 1];
    nin = (size_t)net->inputs * net->batch;
    nout = (size_t)net->outputs * net->batch;
    target = malloc(nout * sizeof(float));
    delta = malloc(nout * sizeof(float));
    for (i = 0; i < net->n; ++i) {
        LAYER_TYPE ty = net->layers[i].type;
        if (ty == RNN || ty == GRU || ty == LSTM || ty == CRNN) recurrent = 1;
    }
    if (recurrent || (gpu >= 0 && argc != 6)) hashed = 1;
    for (step = 0; step < DW_STEPS; ++step) {
        if (hashed) {
            for (i = 0; i < net->n; ++i) {
                dw_t t[64];
                int nt = dw_tensors(&net->layers[i], t), k;
                for (k = 0; k < nt; ++k) {
                    if (!t[k].g) continue;
                    dw_fill(t[k].g, t[k].n, dw_hash(0x3000u + (uint32_t)(step * 4096 + i * 64 + k)), 0, 0.16f);
#ifdef GPU
                    if (gpu >= 0) cuda_push_array(t[k].gg, t[k].g, t[k].n);
#endif
                }
            }
        } else {
            dw_fill(net->input, nin, dw_hash(0x1000u + (uint32_t)step), 0, 1.0f);
            dw_fill(target, nout, dw_hash(0x2000u + (uint32_t)step), 0, 0.5f);
            net->train = 1;
            forward_network(net);
            for (j = 0; j < nout; ++j) delta[j] = target[j] - last->output[j];
            memcpy(last->delta, delta, nout * sizeof(float));
#ifdef GPU
            if (gpu >= 0) cuda_push_array(last->delta_gpu, delta, nout);
#endif
            backward_network(net);
        }
        update_network(net);
    }
    save_weights(net, argv[4]);
    free(target);
    free(delta);
    free_network(net);
    return 0;
}
