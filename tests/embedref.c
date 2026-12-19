// tests/embedref.c -- [embedding]: spec .planmcp/spec-m3a-sequence-core.md
// statements 1-7 (parse, value, bad ids, sparse gradient, update, save/load,
// GPU).
//
// The oracle of statement 4 is the central difference of L = sum delta*out
// (double), derived in the comment at em_sparse_grad below; every hand number
// carries its derivation, written from spec section 1 before any library code.
// No expected number is copied from an implementation's output. Floats are
// tested without isfinite (h_finite/h_finited, bit pattern; the tests run
// -Ofast). Refusals run in children forked before any CUDA call; the test nets
// run CPU (gpu_index = -1), the GPU row is #ifdef GPU and SKIPs otherwise.
#include "m3a.h"
#include "embedding_layer.h"

#include <string.h>

#define EM_TMP  "obj/embedref.tmp.cfg"
#define EM_WTMP "obj/embedref.tmp.weights"

// ---------------------------------------------------------------- statement 1: parse

// [net] inputs=3 + [embedding] embed=2 vocab=4 seq=3: inputs 3, outputs 6,
// out (1, 3, 2), nweights 8, nbiases 0, ignore -1, get_layer_string embedding,
// init finite and |w| < 0.2 (D14: 0.02 * rand_normal, so |w| >= 0.2 needs a
// 10-sigma draw), seed-reproducible under srand.
static void em_parse(void)
{
    M3A_CHECK(PROTO == 32 && EMBED == 33 && ATTENTION == 34 && XENT == 35,
              "parse", "layer type numbers changed: PROTO %d EMBED %d ATTENTION %d XENT %d",
              PROTO, EMBED, ATTENTION, XENT);

    const char *body = "[net]\nbatch=1\ninputs=3\n\n[embedding]\nembed=2\nvocab=4\nseq=3\n";
    FILE *f = fopen(EM_TMP, "w");
    fputs(body, f);
    fclose(f);
    srand(1234);
    network *net = parse_network_cfg(EM_TMP);
    srand(1234);
    network *net2 = parse_network_cfg(EM_TMP);

    layer l = net->layers[0];
    M3A_CHECK(l.type == EMBED, "parse", "type is %d, expected EMBED", l.type);
    M3A_CHECK(l.inputs == 3, "parse", "inputs %d, expected 3", l.inputs);
    M3A_CHECK(l.outputs == 6, "parse", "outputs %d, expected 6", l.outputs);
    M3A_CHECK(l.out_h == 1 && l.out_w == 3 && l.out_c == 2, "parse",
              "out shape (%d, %d, %d), expected (1, 3, 2)", l.out_h, l.out_w, l.out_c);
    M3A_CHECK(l.nweights == 8, "parse", "nweights %d, expected 8", l.nweights);
    M3A_CHECK(l.nbiases == 0, "parse", "nbiases %d, expected 0", l.nbiases);
    M3A_CHECK(l.ignore == -1, "parse", "ignore %d, expected -1 (the default)", l.ignore);
    M3A_CHECK(strcmp(get_layer_string(l.type), "embedding") == 0, "parse",
              "get_layer_string is \"%s\", expected \"embedding\"", get_layer_string(l.type));

    int i, finite = 1, bounded = 1;
    for(i = 0; i < l.nweights; ++i){
        if(!h_finite(l.weights[i])) finite = 0;
        if(fabsf(l.weights[i]) >= 0.2f) bounded = 0;
    }
    M3A_CHECK(finite, "parse", "init weights are not all finite");
    M3A_CHECK(bounded, "parse", "an init weight reaches 0.2 (D14: 0.02 * rand_normal)");
    M3A_CHECK(memcmp(net->layers[0].weights, net2->layers[0].weights, (size_t)l.nweights * sizeof(float)) == 0,
              "parse", "two parses under srand(1234) differ (D14 init is not seed-reproducible)");

    // refusals, one child each: embed/vocab/seq missing, 0, negative, non-integer
    const char *keys[3] = {"embed", "vocab", "seq"};
    const char *good[3] = {"2", "4", "3"};
    const char *bad[4] = {"", "0", "-2", "abc"};   // "" = the key is left out
    int k, v;
    for(k = 0; k < 3; ++k){
        for(v = 0; v < 4; ++v){
            char sec[256], *p = sec;
            int kk;
            sec[0] = 0;
            for(kk = 0; kk < 3; ++kk){
                if(kk == k){
                    if(bad[v][0]) p += snprintf(p, sizeof sec - (size_t)(p - sec), "%s=%s\n", keys[kk], bad[v]);
                }else{
                    p += snprintf(p, sizeof sec - (size_t)(p - sec), "%s=%s\n", keys[kk], good[kk]);
                }
            }
            char cfg[512];
            snprintf(cfg, sizeof cfg, "[net]\nbatch=1\ninputs=3\n\n[embedding]\n%s", sec);
            char want[128];
            snprintf(want, sizeof want, "[embedding]: %s must be a positive integer", keys[k]);
            M3A_CHECK(m3a_refused(EM_TMP, cfg, want, m3a_child_parse), "parse",
                      "the child did not refuse %s=%s", keys[k], bad[v][0] ? bad[v] : "(missing)");
        }
    }
    // seq 2 with inputs 3
    M3A_CHECK(m3a_refused(EM_TMP, "[net]\nbatch=1\ninputs=3\n\n[embedding]\nembed=2\nvocab=4\nseq=2\n",
                          "[embedding]: seq 2 does not match the net input row 3", m3a_child_parse),
              "parse", "seq 2 with inputs 3 was not refused");

    remove(EM_TMP);
    free_network(net);
    free_network(net2);
}

// ---------------------------------------------------------------- statement 2: value

// Hand case, written from spec section 1 ("out[b,e,t] = W[id*E + e]"; the
// ignored position gives the exact zero vector).
//   vocab 4, embed 2, seq 3, batch 2, ignore -1.
//   W (4 rows of 2, row-major, row = token ID):
//     id 0: ( 0.5, -0.25)      id 1: ( 1.25,  0.75)
//     id 2: (-0.5,   2.0 )     id 3: ( 0.125, -1.5 )
//   IDs: sample 0 = (1, -1, 3), sample 1 = (2, 0, 1); -1 is the ignore ID.
//   Expected, element (b, e, t) at b*6 + e*3 + t:
//     (0,0,e) = (1.25, 0.75)   (0,1,e) = (0, 0) exact zero (ignored)
//     (0,2,e) = (0.125, -1.5)  (1,0,e) = (-0.5, 2.0)
//     (1,1,e) = (0.5, -0.25)   (1,2,e) = (1.25, 0.75)
// All hand values are exact binary floats, so the gather must reproduce them
// bit-exactly.
static const float em_hand_w[8] = {0.5f, -0.25f, 1.25f, 0.75f, -0.5f, 2.0f, 0.125f, -1.5f};

static void em_value(void)
{
    const char *body = "[net]\nbatch=2\ninputs=3\n\n[embedding]\nembed=2\nvocab=4\nseq=3\n";
    FILE *f = fopen(EM_TMP, "w");
    fputs(body, f);
    fclose(f);
    network *net = parse_network_cfg(EM_TMP);
    layer l = net->layers[0];
    memcpy(l.weights, em_hand_w, sizeof em_hand_w);

    float ids[6] = {1.0f, -1.0f, 3.0f,   2.0f, 0.0f, 1.0f};
    float *out = m3a_buf((size_t)2 * 6);
    network n = *net;
    n.input = ids;
    n.index = 0;
    l.forward(l, n);
    memcpy(out, l.output, (size_t)12 * sizeof(float));

    // the expected value of every non-ignored (b, t), from the table above
    const int exp_id[2][3] = {{1, -1, 3}, {2, 0, 1}};
    int b, t, e, ok = 1, zero_at_ignore = 1, zeros = 0;
    for(b = 0; b < 2; ++b){
        for(t = 0; t < 3; ++t){
            int id = exp_id[b][t];
            for(e = 0; e < 2; ++e){
                float got = out[(size_t)b * 6 + (size_t)e * 3 + t];
                if(got == 0.0f) ++zeros;
                if(id == -1){
                    // the ignored position: the exact zero vector, bit pattern
                    uint32_t bits;
                    memcpy(&bits, &got, sizeof bits);
                    if(bits != 0) zero_at_ignore = 0;
                }else{
                    float want = em_hand_w[(size_t)id * 2 + e];
                    if(got != want) ok = 0;   // exact: every value is a binary float
                }
            }
        }
    }
    M3A_CHECK(ok, "value", "a gathered entry differs from W[id*2 + e] (hand table)");
    M3A_CHECK(zero_at_ignore, "value", "the ignored position is not the exact zero vector (bit pattern)");
    M3A_CHECK(zeros == 2, "value", "%d zero entries, expected exactly 2 (the ignored position; W has no zero)", zeros);

    // sample 1's slice equals a batch-1 run
    free_network(net);
    f = fopen(EM_TMP, "w");
    fputs("[net]\nbatch=1\ninputs=3\n\n[embedding]\nembed=2\nvocab=4\nseq=3\n", f);
    fclose(f);
    net = parse_network_cfg(EM_TMP);
    l = net->layers[0];
    memcpy(l.weights, em_hand_w, sizeof em_hand_w);
    float ids1[3] = {2.0f, 0.0f, 1.0f};
    n = *net;
    n.input = ids1;
    n.index = 0;
    l.forward(l, n);
    ok = 1;
    for(e = 0; e < 2; ++e)
        for(t = 0; t < 3; ++t)
            if(l.output[(size_t)e * 3 + t] != out[(size_t)6 + (size_t)e * 3 + t]) ok = 0;
    M3A_CHECK(ok, "value", "the batch-1 run of sample 1 differs from its slice of the batch-2 run");

    remove(EM_TMP);
    free(out);
    free_network(net);
}

// ---------------------------------------------------------------- statement 3: bad_id

// The child sets net->input[1] (sample 0, position 1) to the value and runs the
// forward: it must die on error("bad token id: ...") for the bad values and
// return for the accepted ones. The special values are built from bit patterns
// so no -Ofast constant folding can touch them.
static void em_child_id(const char *path, float v)
{
    network *net = parse_network_cfg((char *)path);
    net->input[1] = v;
    network n = *net;
    n.index = 0;
    layer l = net->layers[0];
    l.forward(l, n);
}
static void em_child_id4(const char *path){ em_child_id(path, 4.0f); }        // == vocab
static void em_child_idneg2(const char *path){ em_child_id(path, -2.0f); }    // outside, ignore is -1
static void em_child_id25(const char *path){ em_child_id(path, 2.5f); }       // not an integer
static void em_child_nan(const char *path){
    uint32_t bits = 0x7fc00001;
    float v;
    memcpy(&v, &bits, sizeof v);
    em_child_id(path, v);
}
static void em_child_inf(const char *path){
    uint32_t bits = 0x7f800000;
    float v;
    memcpy(&v, &bits, sizeof v);
    em_child_id(path, v);
}
static void em_child_ok0(const char *path){ em_child_id(path, 0.0f); }
static void em_child_ok3(const char *path){ em_child_id(path, 3.0f); }
static void em_child_okneg1(const char *path){ em_child_id(path, -1.0f); }    // == ignore

static void em_bad_id(void)
{
    const char *body = "[net]\nbatch=1\ninputs=3\n\n[embedding]\nembed=2\nvocab=4\nseq=3\n";
    M3A_CHECK(m3a_refused(EM_TMP, body, "bad token id", em_child_id4), "bad_id", "id 4 (== vocab) was not refused");
    M3A_CHECK(m3a_refused(EM_TMP, body, "bad token id", em_child_idneg2), "bad_id", "id -2 was not refused");
    M3A_CHECK(m3a_refused(EM_TMP, body, "bad token id", em_child_id25), "bad_id", "id 2.5 was not refused");
    M3A_CHECK(m3a_refused(EM_TMP, body, "bad token id", em_child_nan), "bad_id", "id nan was not refused");
    M3A_CHECK(m3a_refused(EM_TMP, body, "bad token id", em_child_inf), "bad_id", "id inf was not refused");
    // id 0, id 3 and id -1 (== ignore) parse and forward
    M3A_CHECK(m3a_accepted(EM_TMP, body, em_child_ok0), "bad_id", "id 0 did not forward");
    M3A_CHECK(m3a_accepted(EM_TMP, body, em_child_ok3), "bad_id", "id 3 did not forward");
    M3A_CHECK(m3a_accepted(EM_TMP, body, em_child_okneg1), "bad_id", "id -1 (ignore) did not forward");
}

// ---------------------------------------------------------------- statement 4: sparse_grad

// vocab 5, embed 3, seq 4, batch 2, ignore -1.
//   IDs: sample 0 = (1, 1, 3, 0), sample 1 = (3, -1, 0, 4).
//   Looked-up rows: 0, 1, 3, 4. Row 2 is never looked up.
//   delta pre-filled (h_fill, seed 7, amp 1): delta[b*12 + e*4 + t], the
//   (B, E, S) layout.
// The sparse gradient (spec section 1): weight_updates[id*3 + e] += the sum of
// the deltas of the (b, t) that looked this row up; every other entry stays
// exactly 0, bit pattern included. Hand sums:
//   row 0: (b0,t3) + (b1,t2);  row 1: (b0,t0) + (b0,t1)
//   row 3: (b0,t2) + (b1,t0);  row 4: (b1,t3)
// The FD oracle: L = sum over (b, e, t) of delta[b, e, t] * out[b, e, t] with
// delta fixed. dout[b, e, t]/dW[id, e] is 1 when id(b, t) == id and 0 else, so
// dL/dW[id, e] = the sum of the deltas of the positions that looked id up =
// weight_updates[id, e] exactly: the central difference of L must equal the
// analytic entry (no sign flip -- L is the harness loss, not the cost).
static void em_sparse_grad(void)
{
    const int B = 2, E = 3, S = 4, V = 5;
    const char *body = "[net]\nbatch=2\ninputs=4\n\n[embedding]\nembed=3\nvocab=5\nseq=4\n";
    FILE *f = fopen(EM_TMP, "w");
    fputs(body, f);
    fclose(f);
    network *net = parse_network_cfg(EM_TMP);
    layer l = net->layers[0];
    h_fill(l.weights, (size_t)V * E, 3, 0.3f);

    const int ids[2][4] = {{1, 1, 3, 0}, {3, -1, 0, 4}};
    float *input = m3a_buf((size_t)B * S);
    int b, t;
    for(b = 0; b < B; ++b)
        for(t = 0; t < S; ++t) input[(size_t)b * S + t] = (float)ids[b][t];

    // pre-filled delta, the (B, E, S) layout
    float *delta = m3a_buf((size_t)B * E * S);
    h_fill(delta, (size_t)B * E * S, 7, 1.0f);

    network n = *net;
    n.input = input;
    n.index = 0;
    l.forward(l, n);
    memcpy(l.delta, delta, (size_t)B * E * S * sizeof(float));
    l.backward(l, n);

    // the exact-zero rows: row 2 was never looked up
    int e, r, ok_zero = 1;
    for(e = 0; e < E; ++e){
        uint32_t bits;
        memcpy(&bits, &l.weight_updates[(size_t)2 * E + e], sizeof bits);
        if(bits != 0) ok_zero = 0;
    }
    M3A_CHECK(ok_zero, "sparse_grad", "row 2 (never looked up) is not exactly zero (bit pattern)");

    // the hand sums of the looked-up rows (row 4 is looked up once)
    struct { int row; int b[2]; int t[2]; } rows[4] = {
        {0, {0, 1}, {3, 2}},
        {1, {0, 0}, {0, 1}},
        {3, {0, 1}, {2, 0}},
        {4, {1, -1}, {3, -1}},
    };
    for(r = 0; r < 4; ++r){
        int ok = 1;
        for(e = 0; e < E; ++e){
            double want = 0;
            int j;
            for(j = 0; j < 2; ++j){
                if(rows[r].b[j] < 0) continue;
                want += (double)delta[(size_t)rows[r].b[j] * E * S + (size_t)e * S + rows[r].t[j]];
            }
            double got = (double)l.weight_updates[(size_t)rows[r].row * E + e];
            if(fabs(got - want) > 1e-5 * fmax(1.0, fabs(want))) ok = 0;
        }
        M3A_CHECK(ok, "sparse_grad", "row %d differs from the hand sum of its deltas", rows[r].row);
    }

    // the FD check, the gradcheck live rule: an element is live when
    // max(|a|, |n|) >= 1e-3 max|a|; at least 90% of the live elements must be
    // under 2e-2; the dead row 2 is not counted.
    float *wsave = m3a_buf((size_t)V * E);
    memcpy(wsave, l.weights, (size_t)V * E * sizeof(float));
    double max_a = 0;
    for(e = 0; e < V * E; ++e) max_a = fmax(max_a, fabs((double)l.weight_updates[e]));
    size_t live = 0, pass = 0;
    const double h = 1e-6;
    for(e = 0; e < V * E; ++e){
        double a = (double)l.weight_updates[e];
        double lp = 0, lm = 0;
        int bb, ee, tt;
        l.weights[e] = (float)(wsave[e] + h);
        l.forward(l, n);
        for(bb = 0; bb < B; ++bb)
            for(ee = 0; ee < E; ++ee)
                for(tt = 0; tt < S; ++tt)
                    lp += (double)delta[(size_t)bb * E * S + (size_t)ee * S + tt] * l.output[(size_t)bb * E * S + (size_t)ee * S + tt];
        l.weights[e] = (float)(wsave[e] - h);
        l.forward(l, n);
        for(bb = 0; bb < B; ++bb)
            for(ee = 0; ee < E; ++ee)
                for(tt = 0; tt < S; ++tt)
                    lm += (double)delta[(size_t)bb * E * S + (size_t)ee * S + tt] * l.output[(size_t)bb * E * S + (size_t)ee * S + tt];
        double nn = (lp - lm) / (2 * h);
        l.weights[e] = wsave[e];
        double den = fmax(fabs(a), fabs(nn));
        if(den >= 1e-3 * max_a){
            ++live;
            double err = fabs(a - nn) / fmax(den, 1e-3 * max_a);
            if(err < 2e-2) ++pass;
        }
    }
    M3A_CHECK(live == 0 || (double)pass / (double)live >= 0.9, "sparse_grad",
              "only %zu of %zu live entries are under 2e-2 against the FD of L = sum delta*out", pass, live);

    remove(EM_TMP);
    free(input);
    free(delta);
    free(wsave);
    free_network(net);
}

// ---------------------------------------------------------------- statement 5: update

// adamw net [embedding] -> [xent], one train_network step. With decay 0: every
// never-looked-up row bit-identical (adamw with g = 0 gives m = v = 0, so
// w = w*(1 - rate*decay) + rate*0/(0 + eps) = w exactly), every looked-up row
// moved. With decay > 0 all rows move (w *= 1 - rate*decay < 1). m/v are V*E
// floats (adam and adamw both allocate them).
static void em_update(float decay)
{
    const int V = 4, E = 2, S = 3;
    char body[320];
    snprintf(body, sizeof body,
             "[net]\nbatch=1\ninputs=3\nadamw=1\nlearning_rate=0.01\ndecay=%g\nsubdivisions=1\npolicy=constant\nmax_batches=10\n\n"
             "[embedding]\nembed=2\nvocab=4\nseq=3\n\n[xent]\n", (double)decay);
    FILE *f = fopen(EM_TMP, "w");
    fputs(body, f);
    fclose(f);
    srand(1234);
    network *net = parse_network_cfg(EM_TMP);

    // IDs (1, 2, 3): row 0 of the embedding is never looked up; the targets
    // must be < the xent's vocab, which is the embedding's out_c = 2
    data d = {0};
    d.X.rows = 1;
    d.X.cols = S;
    d.X.vals = (float **)malloc(sizeof(float *));
    d.X.vals[0] = m3a_buf((size_t)S);
    d.y.rows = 1;
    d.y.cols = S;
    d.y.vals = (float **)malloc(sizeof(float *));
    d.y.vals[0] = m3a_buf((size_t)S);
    float ids[3] = {1.0f, 2.0f, 3.0f}, tgts[3] = {0.0f, 1.0f, 0.0f};
    memcpy(d.X.vals[0], ids, sizeof ids);
    memcpy(d.y.vals[0], tgts, sizeof tgts);

    float *before = m3a_buf((size_t)V * E);
    memcpy(before, net->layers[0].weights, (size_t)V * E * sizeof(float));

    train_network(net, d);

    int row, e;
    for(row = 0; row < V; ++row){
        int diff = 0;
        for(e = 0; e < E; ++e){
            uint32_t b0, b1;
            memcpy(&b0, &before[(size_t)row * E + e], sizeof b0);
            memcpy(&b1, &net->layers[0].weights[(size_t)row * E + e], sizeof b1);
            if(b0 != b1) diff = 1;
        }
        if(row == 0){
            // never looked up: bit-identical when decay is 0, moved when decay > 0
            M3A_CHECK(decay > 0 ? diff : !diff, "update",
                      "row 0 (never looked up) is %s with decay %g", diff ? "moved" : "bit-identical", (double)decay);
        }else{
            M3A_CHECK(diff, "update", "looked-up row %d did not move", row);
        }
    }
    M3A_CHECK(net->layers[0].m != 0 && net->layers[0].v != 0, "update",
              "adamw did not allocate m/v (V*E floats each)");

    // the adam (not adamw) path also allocates m/v
    free_network(net);
    f = fopen(EM_TMP, "w");
    fputs("[net]\nbatch=1\ninputs=3\nadam=1\nlearning_rate=0.01\ndecay=0\nsubdivisions=1\npolicy=constant\nmax_batches=10\n\n[embedding]\nembed=2\nvocab=4\nseq=3\n\n[xent]\n", f);
    fclose(f);
    net = parse_network_cfg(EM_TMP);
    M3A_CHECK(net->layers[0].m != 0 && net->layers[0].v != 0, "update", "adam did not allocate m/v");

    remove(EM_TMP);
    free(before);
    free(d.X.vals[0]);
    free(d.X.vals);
    free(d.y.vals[0]);
    free(d.y.vals);
    free_network(net);
}

// ---------------------------------------------------------------- statement 6: save_load

// save_weights then load into a fresh net: weights bit-equal; the file size is
// the header (3 ints + size_t) plus the layer's tensors; layer_tensors lists one
// tensor, name weights, g = weight_updates. [xent] lists none.
static void em_save_load(void)
{
    const int V = 4, E = 2;
    const char *body = "[net]\nbatch=1\ninputs=3\n\n[embedding]\nembed=2\nvocab=4\nseq=3\n\n[xent]\n";
    FILE *f = fopen(EM_TMP, "w");
    fputs(body, f);
    fclose(f);
    srand(42);
    network *net = parse_network_cfg(EM_TMP);
    save_weights(net, EM_WTMP);

    // the file: header + V*E floats (xent has no tensor)
    FILE *wf = fopen(EM_WTMP, "rb");
    fseek(wf, 0, SEEK_END);
    long len = ftell(wf);
    fclose(wf);
    size_t want = 3 * sizeof(int) + sizeof(size_t) + (size_t)V * E * sizeof(float);
    M3A_CHECK((size_t)len == want, "save_load", "the weights file is %ld bytes, expected %zu (header + the tensors)", len, want);

    // a fresh net loads them bit-exactly
    f = fopen(EM_TMP, "w");
    fputs(body, f);
    fclose(f);
    network *net2 = parse_network_cfg(EM_TMP);
    // scramble, then load: the load must overwrite every entry
    int i;
    for(i = 0; i < V * E; ++i) net2->layers[0].weights[i] = 99.0f;
    load_weights(net2, EM_WTMP);
    M3A_CHECK(memcmp(net->layers[0].weights, net2->layers[0].weights, (size_t)V * E * sizeof(float)) == 0,
              "save_load", "the loaded weights are not bit-equal to the saved ones");

    // layer_tensors: one tensor, name weights, g = weight_updates
    layer_tensor t[LAYER_TENSOR_MAX];
    int nt = layer_tensors(&net->layers[0], t, LAYER_TENSOR_MAX);
    M3A_CHECK(nt == 1, "save_load", "layer_tensors lists %d tensors for [embedding], expected 1", nt);
    if(nt == 1){
        M3A_CHECK(strcmp(t[0].name, "weights") == 0, "save_load", "the tensor name is \"%s\", expected \"weights\"", t[0].name);
        M3A_CHECK(t[0].n == (size_t)V * E, "save_load", "the tensor size is %zu, expected %d", t[0].n, V * E);
        M3A_CHECK(t[0].p == net->layers[0].weights, "save_load", "p is not the layer's weights");
        M3A_CHECK(t[0].g == net->layers[0].weight_updates, "save_load", "g is not the layer's weight_updates");
    }
    nt = layer_tensors(&net->layers[1], t, LAYER_TENSOR_MAX);
    M3A_CHECK(nt == 0, "save_load", "layer_tensors lists %d tensors for [xent], expected 0", nt);

    remove(EM_TMP);
    remove(EM_WTMP);
    free_network(net);
    free_network(net2);
}

// ---------------------------------------------------------------- statement 7: gpu

#ifdef GPU
// an [embedding] -> [xent] net on a GPU build: the embedding's output_gpu equals
// the host gather bit-exactly; one train step gives *net->cost and every delta
// bit-equal to the CPU run (gather/pull only, no arithmetic -- D10).
static void em_gpu(void)
{
    const char *body = "[net]\nbatch=2\ninputs=3\n\n[embedding]\nembed=2\nvocab=4\nseq=3\n\n[xent]\n";
    FILE *f = fopen(EM_TMP, "w");
    fputs(body, f);
    fclose(f);

    // the CPU run: one train step over the two samples
    gpu_index = -1;
    srand(1234);
    network *cpu = parse_network_cfg(EM_TMP);
    float ids[6] = {1.0f, 2.0f, 3.0f,   0.0f, 3.0f, 1.0f};
    float tgts[6] = {0.0f, 1.0f, 0.0f,   1.0f, 0.0f, 1.0f};   // < the xent's vocab (= embed = 2)
    data d = {0};
    d.X.rows = 2;
    d.X.cols = 3;
    d.X.vals = (float **)malloc(2 * sizeof(float *));
    d.X.vals[0] = m3a_buf(3);
    d.X.vals[1] = m3a_buf(3);
    memcpy(d.X.vals[0], ids, 3 * sizeof(float));
    memcpy(d.X.vals[1], ids + 3, 3 * sizeof(float));
    d.y.rows = 2;
    d.y.cols = 3;
    d.y.vals = (float **)malloc(2 * sizeof(float *));
    d.y.vals[0] = m3a_buf(3);
    d.y.vals[1] = m3a_buf(3);
    memcpy(d.y.vals[0], tgts, 3 * sizeof(float));
    memcpy(d.y.vals[1], tgts + 3, 3 * sizeof(float));

    // one forward through the whole net with the same input on each side, then
    // compare the gathers: the embedding's output_gpu is bit-equal to the host
    // gather (D10: the gather runs on the host, the device receives it exactly)
    memcpy(cpu->input, ids, 6 * sizeof(float));
    memcpy(cpu->truth, tgts, 6 * sizeof(float));
    forward_network(cpu);
    float *emb_out_cpu = m3a_buf((size_t)12);
    memcpy(emb_out_cpu, cpu->layers[0].output, (size_t)12 * sizeof(float));

    // the GPU run: the same initial weights through the saved file
    save_weights(cpu, EM_WTMP);
    cuda_set_device(0);
    gpu_index = 0;
    srand(1234);
    network *gpu = parse_network_cfg(EM_TMP);
    load_weights(gpu, EM_WTMP);
    memcpy(gpu->input, ids, 6 * sizeof(float));
    memcpy(gpu->truth, tgts, 6 * sizeof(float));
    forward_network(gpu);
    float *emb_out_gpu = m3a_buf((size_t)12);
    cuda_pull_array(gpu->layers[0].output_gpu, emb_out_gpu, (size_t)12);
    M3A_CHECK(memcmp(emb_out_cpu, emb_out_gpu, (size_t)12 * sizeof(float)) == 0, "gpu",
              "the embedding's output_gpu is not bit-equal to the host gather (D10)");

    // one train step on each from the same state: cost and every delta bit-equal
    float *emb_upd_cpu = m3a_buf((size_t)8);
    // the xent's delta is batch*outputs = batch*vocab*seq floats; here vocab =
    // the embedding's out_c (= embed = 2) and seq = 3, so 2*2*3 = 12 (not the
    // embedding's vocab = 4)
    float *xent_d_cpu = m3a_buf((size_t)12);
    float *w_cpu = m3a_buf((size_t)8);
    train_network(cpu, d);
    float cost_cpu = *cpu->cost;
    memcpy(emb_upd_cpu, cpu->layers[0].weight_updates, (size_t)8 * sizeof(float));
    memcpy(xent_d_cpu, cpu->layers[1].delta, (size_t)12 * sizeof(float));
    memcpy(w_cpu, cpu->layers[0].weights, (size_t)8 * sizeof(float));
    train_network(gpu, d);
    M3A_CHECK(memcmp(&cost_cpu, gpu->cost, sizeof(float)) == 0, "gpu",
              "the GPU cost %g is not bit-equal to the CPU cost %g", (double)*gpu->cost, (double)cost_cpu);
    {
        float *emb_upd_gpu = m3a_buf((size_t)8);
        cuda_pull_array(gpu->layers[0].weight_updates_gpu, emb_upd_gpu, 8);
        M3A_CHECK(memcmp(emb_upd_cpu, emb_upd_gpu, (size_t)8 * sizeof(float)) == 0, "gpu",
                  "the embedding's weight_updates are not bit-equal after one train step");
        float *xent_d_gpu = m3a_buf((size_t)12);
        cuda_pull_array(gpu->layers[1].delta_gpu, xent_d_gpu, (size_t)12);
        M3A_CHECK(memcmp(xent_d_cpu, xent_d_gpu, (size_t)12 * sizeof(float)) == 0, "gpu",
                  "the xent delta is not bit-equal after one train step");
        float *w_gpu = m3a_buf((size_t)8);
        cuda_pull_array(gpu->layers[0].weights_gpu, w_gpu, 8);
        M3A_CHECK(memcmp(w_cpu, w_gpu, (size_t)8 * sizeof(float)) == 0, "gpu",
                  "the embedding weights are not bit-equal after one train step");
        free(emb_upd_gpu);
        free(xent_d_gpu);
        free(w_gpu);
    }

    remove(EM_TMP);
    remove(EM_WTMP);
    free(emb_out_cpu);
    free(emb_out_gpu);
    free(emb_upd_cpu);
    free(xent_d_cpu);
    free(w_cpu);
    free(d.X.vals[0]);
    free(d.X.vals[1]);
    free(d.X.vals);
    free(d.y.vals[0]);
    free(d.y.vals[1]);
    free(d.y.vals);
    free_network(cpu);
    free_network(gpu);
    gpu_index = -1;
}
#endif

int main(void)
{
    gpu_index = -1;   // the test nets run CPU; no CUDA call before the forks
    printf("parse\n");
    em_parse();
    printf("value and bad ids\n");
    em_value();
    em_bad_id();
    printf("sparse gradient and update\n");
    em_sparse_grad();
    em_update(0);
    em_update(0.5f);
    printf("save/load\n");
    em_save_load();
#ifdef GPU
    printf("gpu\n");
    em_gpu();
#else
    printf("gpu rows: SKIP (CPU build)\n");
#endif
    return m3a_end("embedref");
}