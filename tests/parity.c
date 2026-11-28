// CPU-vs-GPU parity, in one binary: every PARITY row is loaded twice, once at
// gpu_index -1 and once at gpu_index 0, with identical weights (copied through
// save_weights / load_weights on obj/<name>.parity.tmp) and identical inputs.
//
// For train = 0 and train = 1 it compares each layer's output and delta (the
// GPU side pulled with cuda_pull_array). For train = 1 it also runs backward,
// then compares the input delta (net->delta on the CPU, net->delta_gpu on the
// GPU) and, after one update_network, the weights both nets save: the
// increment (weights after - weights before) of every saved tensor.
//
// A row flagged H_FWD_ONLY (harness.h: [region], whose CPU backward is an
// upstream no-op) stops after the forward comparison: per-layer output and the
// delta that forward builds, for train = 0 and train = 1; no backward, no input
// delta, no update_network.
//
// An L2 row gets the same last-layer delta (target - CPU output) on both
// sides, so the backward passes start from one gradient; XENT and OWN rows
// build their delta in forward and are compared as they are.
//
// Tolerance per array: max|a - b| / max(max|b|, 1e-6) <= 1e-4. fp32 sums of
// ~2000 terms differ by about 5e-6 between CPU and GPU, cuDNN runs with
// CUDNN_FMA_MATH (no TF32), so 1e-4 leaves margin without hiding a wrong kernel.
//
// A build without GPU prints SKIP and exits 0.
#include "harness.h"

#ifndef GPU

int main(void)
{
    printf("SKIP: built without GPU\n");
    return 0;
}

#else

typedef struct {
    const h_row *row;
    int train;
    int fails;
    double worst;
    char where[96];
} pc_stat;

static float *pc_pull(float *gpu, size_t n)
{
    float *h = malloc(n * sizeof(float) + 1);
    cuda_pull_array(gpu, h, n);
    return h;
}

// Compares one array; prints a line only when it is outside the tolerance.
static void pc_cmp(pc_stat *s, const char *what, int layer, const float *gpu, const float *cpu, size_t n)
{
    double e = h_rel(gpu, cpu, n);
    if (e > s->worst) {
        s->worst = e;
        snprintf(s->where, sizeof s->where, "layer %d %s", layer, what);
    }
    if (!(e <= H_PARITY_TOL)) {
        printf("  FAIL %s train=%d layer %d %s: rel err %.3e (tol %.0e), max|cpu| %.3e, max|gpu| %.3e\n", s->row->name, s->train,
               layer, what, e, H_PARITY_TOL, h_maxabs(cpu, n), h_maxabs(gpu, n));
        ++s->fails;
    }
}

static void pc_layers(pc_stat *s, network *cpu, network *gpu, int deltas_too)
{
    int i;
    for (i = 0; i < cpu->n; ++i) {
        layer *c = &cpu->layers[i], *g = &gpu->layers[i];
        size_t n = (size_t)c->outputs * c->batch;
        float *go = pc_pull(g->output_gpu, n);
        pc_cmp(s, "output", i, go, c->output, n);
        free(go);
        if (deltas_too) {
            float *gd = pc_pull(g->delta_gpu, n);
            pc_cmp(s, "delta", i, gd, c->delta, n);
            free(gd);
        }
    }
}

static int pc_row(const h_row *r)
{
    char init[256], after_c[256], after_g[256];
    network *cpu, *gpu;
    float *target = 0, *zeros, *w0, *wc, *wg;
    size_t nin, nout, total0 = 0, total1 = 0, total2 = 0;
    int mode, i, k, fails = 0, trainable = 0;
    pc_stat s;

    snprintf(init, sizeof init, "obj/%s.parity.tmp", r->name);
    snprintf(after_c, sizeof after_c, "obj/%s.parity.cpu.tmp", r->name);
    snprintf(after_g, sizeof after_g, "obj/%s.parity.gpu.tmp", r->name);

    cpu = h_load(r, -1);
    h_save(cpu, init);
    gpu = h_load(r, 0);
    h_load_weights(gpu, init);

    nin = (size_t)cpu->inputs * cpu->batch;
    nout = (size_t)h_last(cpu)->outputs * h_last(cpu)->batch;
    h_set_input(cpu, r);
    h_set_truth(cpu, r);
    memcpy(gpu->input, cpu->input, nin * sizeof(float));
    memcpy(gpu->truth, cpu->truth, (size_t)cpu->truths * cpu->batch * sizeof(float));
    if (r->loss == H_L2) target = h_make_target(r, 0);

    cpu->delta = calloc(nin, sizeof(float));
    zeros = calloc(nin > nout ? nin : nout, sizeof(float));
    gpu->delta_gpu = cuda_make_array(zeros, nin);

    w0 = h_read_weights(cpu, init, &total0);
    if (!w0) {
        printf("  FAIL %s: cannot read %s\n", r->name, init);
        return 0;
    }
    for (i = 0; i < cpu->n; ++i) {
        h_tensor t[H_MAXT];
        int nt = h_tensors(&cpu->layers[i], t);
        for (k = 0; k < nt; ++k) trainable += t[k].g != 0;
    }

    for (mode = 0; mode < 2; ++mode) {
        memset(&s, 0, sizeof s);
        s.row = r;
        s.train = mode;
        cpu->train = gpu->train = mode;

        forward_network(cpu);
        forward_network(gpu);

        if (mode == 1 && r->loss == H_L2) {
            layer *c = h_last(cpu), *g = h_last(gpu);
            float *d = malloc(nout * sizeof(float));
            for (k = 0; k < (int)nout; ++k) d[k] = target[k] - c->output[k];
            memcpy(c->delta, d, nout * sizeof(float));
            cuda_push_array(g->delta_gpu, d, nout);
            free(d);
        }
        pc_layers(&s, cpu, gpu, 1);

        if (r->loss == H_OWN) {
            layer *c = h_last(cpu), *g = h_last(gpu);
            float *gd = pc_pull(g->delta_gpu, nout);
            int mc = h_matched(c, cpu->batch, c->delta), mg = h_matched(g, gpu->batch, gd);
            free(gd);
            if (mode == 1 && (mc != cpu->batch || mg != gpu->batch)) {
                printf("  FAIL %s: the synthetic truth is matched in %d (cpu) and %d (gpu) of %d images\n", r->name, mc, mg, cpu->batch);
                ++s.fails;
            }
        }

        if (mode == 1 && !(r->flags & H_FWD_ONLY)) {
            float *gi;
            memset(cpu->delta, 0, nin * sizeof(float));
            cuda_push_array(gpu->delta_gpu, zeros, nin);
            backward_network(cpu);
            backward_network(gpu);
            pc_layers(&s, cpu, gpu, 1);
            gi = pc_pull(gpu->delta_gpu, nin);
            pc_cmp(&s, "input delta", -1, gi, cpu->delta, nin);
            if (h_maxabs(cpu->delta, nin) < 1e-8) {
                printf("  FAIL %s: the CPU input delta is zero, nothing was compared\n", r->name);
                ++s.fails;
            }
            free(gi);

            update_network(cpu);
            update_network(gpu);
            h_save(cpu, after_c);
            h_save(gpu, after_g);
            wc = h_read_weights(cpu, after_c, &total1);
            wg = h_read_weights(gpu, after_g, &total2);
            if (!wc || !wg || total1 != total0 || total2 != total0) {
                printf("  FAIL %s: the saved weights have another size than the initial ones\n", r->name);
                ++s.fails;
            } else {
                size_t off = 0, q;
                float *ic = malloc(total0 * sizeof(float)), *ig = malloc(total0 * sizeof(float));
                double moved = 0;
                for (q = 0; q < total0; ++q) {
                    ic[q] = wc[q] - w0[q];
                    ig[q] = wg[q] - w0[q];
                }
                for (i = 0; i < cpu->n; ++i) {
                    h_tensor t[H_MAXT];
                    int nt = h_tensors(&cpu->layers[i], t);
                    for (k = 0; k < nt; ++k) {
                        char what[64];
                        snprintf(what, sizeof what, "%s update", t[k].name);
                        pc_cmp(&s, what, i, ig + off, ic + off, t[k].n);
                        off += t[k].n;
                    }
                }
                moved = h_maxabs(ic, total0);
                if (trainable && moved < 1e-6) {
                    printf("  FAIL %s: update_network changed no weight, nothing was compared\n", r->name);
                    ++s.fails;
                }
                free(ic);
                free(ig);
            }
            free(wc);
            free(wg);
            remove(after_c);
            remove(after_g);
        }
        printf("  %s train=%d: worst rel err %.2e (%s) %s%s\n", r->name, mode, s.worst, s.where[0] ? s.where : "-", s.fails ? "FAIL" : "ok",
               (r->flags & H_FWD_ONLY) ? " [forward only]" : "");
        fails += s.fails;
    }

    remove(init);
    free(w0);
    free(zeros);
    free(target);
    free(cpu->delta);
    cpu->delta = 0;
    cuda_free(gpu->delta_gpu);
    gpu->delta_gpu = 0;
    free_network(cpu);
    free_network(gpu);
    return fails == 0;
}

int main(void)
{
    int r, rows = 0, bad = 0;
    for (r = 0; r < H_NROWS; ++r) {
        if (!(h_rows[r].flags & H_PARITY)) continue;
        ++rows;
        if (!pc_row(&h_rows[r])) ++bad;
    }
    if (bad) {
        printf("parity: FAIL (%d of %d rows)\n", bad, rows);
        return 1;
    }
    printf("parity: PASS (%d rows)\n", rows);
    return 0;
}

#endif
