// M3b (.planmcp/spec-m3b-tokenizer-lm.md): the GPT-2 byte-level BPE tokenizer over the HuggingFace
// vocab.json / merges.txt files (ASCII-only encode), the flat token-file reader, the sequential batch
// packer, the LM layer walk and the greedy KV-cache generation core.
//
// Errors (spec D2): a fallible function returns -1 (or NULL) and writes one message, without a newline,
// into the caller's char err[TOK_ERR_LEN] (err may be NULL). Nothing here exits, aborts or prints.
// Output arrays are exact-size mallocs (NULL when empty); nothing is allocated on failure, where the
// output pointer is set to NULL and the count to 0.
//
// Every exported name starts with tok_: examples/rnn.c defines global symbols of its own that are
// linked with libdarknet.a (spec F2).
#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stddef.h>
#include "darknet.h"

#define TOK_ERR_LEN 512

typedef struct tokenizer tokenizer;

// Load vocab.json (D3) and merges.txt (D4). NULL with a message on any refusal.
tokenizer *tok_load(const char *vocab, const char *merges, char *err);
void tok_free(tokenizer *t);
// n, the number of vocab entries (ids 0..n-1)
int tok_vocab_size(const tokenizer *t);
int tok_merge_count(const tokenizer *t);
// The id of the key of len bytes (it may hold NUL bytes); -1 if absent.
int tok_id_of(const tokenizer *t, const char *key, size_t len);
// The key bytes of id and their length; NULL outside [0, n).
const char *tok_key(const tokenizer *t, int id, size_t *len);

// The GPT-2 byte map (D5) and its inverse; both -1 outside.
int tok_byte_to_cp(int byte);
int tok_cp_to_byte(int cp);

// The length of the pre-token at s (D6); 0 iff len == 0.
size_t tok_pretoken(const unsigned char *s, size_t len);

// ASCII text -> ids (D6, D7) and ids -> bytes.
int tok_encode(const tokenizer *t, const unsigned char *text, size_t len, int **ids, size_t *n, char *err);
int tok_decode(const tokenizer *t, const int *ids, size_t n, unsigned char **text, size_t *len, char *err);

// A flat whitespace-separated id file (D8), every id range-checked against [0, vocab) (Dv4).
int tok_read_ids(const char *path, int vocab, int **ids, size_t *n, char *err);

// Fill `batch` rows of `seq` ids from cursor mod n (D9):
//   input[b*seq + t] = ids[(c+t) % n],  truth[b*truth_stride + truth_offset + t] = ids[(c+t+1) % n],
// then c = (c + seq) % n; *cursor ends at the next row's start. Nothing else is written.
int tok_pack(const int *ids, size_t n, size_t *cursor, int batch, int seq, float *input, float *truth,
             int truth_stride, int truth_offset, char *err);

// The LM layer walk (D10): exactly one [embedding] at layer 0, exactly one [xent] whose classes are the
// vocab and whose targets per row are the seq.
int tok_lm_layers(const network *net, int *emb, int *xent, char *err);

// Greedy generation through the KV cache (D11): out receives max_new ids.
int tok_generate(network *net, const int *prompt, size_t m, int max_new, int *out, char *err);

#endif
