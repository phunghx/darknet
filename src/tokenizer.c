// M3b (.planmcp/spec-m3b-tokenizer-lm.md): GPT-2 byte-level BPE over the HuggingFace vocab.json /
// merges.txt files, the flat token-file reader, the sequential batch packer, the LM layer walk and the
// greedy KV-cache generation core. See tokenizer.h for the contract.
//
// This file is compiled -fno-fast-math -ffp-contract=off (Makefile, spec D13; the M3a D11 precedent).
// Lookups use sorted arrays and binary search, never hashing (D7).
#include "tokenizer.h"

#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TOK_FILE_MAX   ((size_t)64*1024*1024)   // vocab.json and merges.txt (D3, D4)
#define TOK_KEY_MAX    1024                      // decoded key bytes (D3)
#define TOK_ENTRY_MAX  1048576                   // vocab entries (D3)

struct tokenizer {
    int n;                    // vocab entries; ids 0..n-1
    unsigned char *vbuf;      // the decoded keys
    size_t *voff, *vlen;      // key of id i: vbuf + voff[i], vlen[i] bytes
    int *vsort;               // the ids sorted by key bytes
    int nmerge;               // merges; rank = index
    unsigned char *mbuf;      // the pair keys "A B"
    size_t *moff, *mlen;      // key of merge r: mbuf + moff[r], mlen[r] bytes
    int *msort;               // the merge ranks sorted by key bytes
};

static void seterr(char *err, const char *fmt, ...)
{
    va_list ap;
    if(!err) return;
    va_start(ap, fmt);
    vsnprintf(err, TOK_ERR_LEN, fmt, ap);
    va_end(ap);
}

// ------------------------------------------------------------------ byte strings, sorting, search

static int bytes_cmp(const unsigned char *a, size_t la, const unsigned char *b, size_t lb)
{
    size_t m = la < lb ? la : lb;
    int c = m ? memcmp(a, b, m) : 0;
    if(c) return c;
    return la < lb ? -1 : (la > lb ? 1 : 0);
}

// Stable merge sort of the indices idx[0..n) by the byte strings buf + off[i], len[i]
static void sort_by_key(int *idx, int *tmp, int n, const unsigned char *buf, const size_t *off, const size_t *len)
{
    int w, i;
    int *src = idx, *dst = tmp;
    for(w = 1; w < n; w *= 2){
        for(i = 0; i < n; i += 2*w){
            int lo = i, mid = i + w < n ? i + w : n, hi = i + 2*w < n ? i + 2*w : n;
            int a = lo, b = mid, k = lo;
            while(a < mid && b < hi){
                if(bytes_cmp(buf + off[src[b]], len[src[b]], buf + off[src[a]], len[src[a]]) < 0) dst[k++] = src[b++];
                else dst[k++] = src[a++];
            }
            while(a < mid) dst[k++] = src[a++];
            while(b < hi) dst[k++] = src[b++];
        }
        int *t = src;
        src = dst;
        dst = t;
    }
    if(src != idx) memcpy(idx, src, (size_t)n*sizeof(int));
}

// The index in sorted[] whose key equals (key, len), or -1
static int search_key(const int *sorted, int n, const unsigned char *buf, const size_t *off, const size_t *len,
                      const unsigned char *key, size_t klen)
{
    int lo = 0, hi = n - 1;
    while(lo <= hi){
        int mid = lo + (hi - lo)/2;
        int c = bytes_cmp(buf + off[sorted[mid]], len[sorted[mid]], key, klen);
        if(c == 0) return sorted[mid];
        if(c < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

// The whole file, at most `limit` bytes (else "<what>: file larger than 64 MiB"); "cannot open <path>"
static int slurp_file(const char *path, size_t limit, const char *what, unsigned char **buf, size_t *len, char *err)
{
    FILE *f = fopen(path, "rb");
    unsigned char *b = 0;
    size_t cap = 0, n = 0, got;
    *buf = 0;
    *len = 0;
    if(!f){
        seterr(err, "cannot open %s", path);
        return -1;
    }
    for(;;){
        if(n == cap){
            size_t nc = cap ? 2*cap : 65536;
            unsigned char *nb;
            if(limit != SIZE_MAX && nc > limit + 1) nc = limit + 1;
            if(nc <= cap) nc = cap + 1;
            nb = realloc(b, nc);
            if(!nb){
                free(b);
                fclose(f);
                seterr(err, "%s: out of memory", what);
                return -1;
            }
            b = nb;
            cap = nc;
        }
        got = fread(b + n, 1, cap - n, f);
        n += got;
        if(limit != SIZE_MAX && n > limit){
            free(b);
            fclose(f);
            seterr(err, "%s: file larger than 64 MiB", what);
            return -1;
        }
        if(got == 0) break;
    }
    fclose(f);
    *buf = b;
    *len = n;
    return 0;
}

// ------------------------------------------------------------------ the byte map (D5)

// The bytes that map to themselves: 33-126, 161-172, 174-255 (written for any int: tok_cp_to_byte asks it
// about codepoints)
static int self_mapped(int x)
{
    return (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255);
}

int tok_byte_to_cp(int byte)
{
    int k;
    if(byte < 0 || byte > 255) return -1;
    if(self_mapped(byte)) return byte;
    // the k-th of the other 68 bytes, ascending: 0-32 are k 0-32, 127-160 are k 33-66, 173 is k 67
    if(byte <= 32) k = byte;
    else if(byte <= 160) k = 33 + (byte - 127);
    else k = 67;
    return 256 + k;
}

int tok_cp_to_byte(int cp)
{
    int k;
    if(self_mapped(cp)) return cp;
    if(cp < 256 || cp > 323) return -1;
    k = cp - 256;
    if(k <= 32) return k;
    if(k <= 66) return 127 + (k - 33);
    return 173;
}

static size_t put_utf8(unsigned int cp, unsigned char *out)
{
    if(cp < 0x80){
        out[0] = (unsigned char)cp;
        return 1;
    }
    if(cp < 0x800){
        out[0] = (unsigned char)(0xC0 | (cp >> 6));
        out[1] = (unsigned char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if(cp < 0x10000){
        out[0] = (unsigned char)(0xE0 | (cp >> 12));
        out[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (unsigned char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (unsigned char)(0xF0 | (cp >> 18));
    out[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (unsigned char)(0x80 | (cp & 0x3F));
    return 4;
}

// ------------------------------------------------------------------ vocab.json (D3)

typedef struct {
    const unsigned char *s;
    size_t len;
    unsigned char *kbuf;      // decoded keys, at most len bytes in all
    size_t klen;
    int n, cap;
    size_t *koff, *kl, *at;   // per entry: key offset, key length, byte offset of its opening quote
    int *id;
} jparse;

static int json_ws(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
static int json_valchar(unsigned char c)
{
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '+' || c == '.' || c == '-';
}
static int hexval(unsigned char c)
{
    if(c >= '0' && c <= '9') return c - '0';
    if(c >= 'a' && c <= 'f') return c - 'a' + 10;
    if(c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int jerr(char *err, const char *msg, size_t at)
{
    seterr(err, "vocab: byte %zu: %s", at, msg);
    return -1;
}

// The one-letter escapes and their bytes
static const char esc_letter[] = {'"', '\\', '/', 'b', 'f', 'n', 'r', 't'};
static const char esc_byte[] = {'"', '\\', '/', '\b', '\f', '\n', '\r', '\t'};

// The key string at *p (s[*p] == '"'), decoded and appended to kbuf; *p moves past the closing quote
static int json_key(jparse *j, size_t *p, char *err)
{
    const unsigned char *s = j->s;
    size_t len = j->len, q = *p + 1, start = j->klen, quote = *p;
    for(;;){
        unsigned char c;
        if(q >= len) return jerr(err, "unexpected end of file", len);
        c = s[q];
        if(c == '"'){
            ++q;
            break;
        }
        if(c == '\\'){
            size_t bs = q;
            int k, found = -1;
            if(q + 1 >= len) return jerr(err, "unexpected end of file", len);
            for(k = 0; k < 8; ++k) if(s[q + 1] == (unsigned char)esc_letter[k]) found = k;
            if(found >= 0){
                j->kbuf[j->klen++] = (unsigned char)esc_byte[found];
                q += 2;
            } else if(s[q + 1] == 'u'){
                unsigned int cp = 0;
                for(k = 0; k < 4; ++k){
                    int h;
                    if(q + 2 + k >= len) return jerr(err, "unexpected end of file", len);
                    h = hexval(s[q + 2 + k]);
                    if(h < 0) return jerr(err, "bad escape", bs);
                    cp = cp*16 + (unsigned int)h;
                }
                if(cp >= 0xD800 && cp <= 0xDFFF) return jerr(err, "bad escape", bs);
                j->klen += put_utf8(cp, j->kbuf + j->klen);
                q += 6;
            } else {
                return jerr(err, "bad escape", bs);
            }
        } else if(c < 0x20){
            return jerr(err, "control character in string", q);
        } else if(c < 0x80){
            j->kbuf[j->klen++] = c;
            ++q;
        } else {
            // RFC 3629: the lead byte decides the length and the range of the second byte
            size_t need, k;
            unsigned char lo = 0x80, hi = 0xBF;
            if(c >= 0xC2 && c <= 0xDF) need = 2;
            else if(c >= 0xE0 && c <= 0xEF){
                need = 3;
                if(c == 0xE0) lo = 0xA0;
                if(c == 0xED) hi = 0x9F;
            } else if(c >= 0xF0 && c <= 0xF4){
                need = 4;
                if(c == 0xF0) lo = 0x90;
                if(c == 0xF4) hi = 0x8F;
            } else return jerr(err, "invalid UTF-8", q);
            for(k = 1; k < need; ++k){
                if(q + k >= len) return jerr(err, "unexpected end of file", len);
                unsigned char d = s[q + k];
                if(k == 1 ? (d < lo || d > hi) : (d < 0x80 || d > 0xBF)) return jerr(err, "invalid UTF-8", q);
            }
            memcpy(j->kbuf + j->klen, s + q, need);
            j->klen += need;
            q += need;
        }
        if(j->klen - start > TOK_KEY_MAX) return jerr(err, "key longer than 1024 bytes", quote);
    }
    *p = q;
    return 0;
}

static int json_add(jparse *j, size_t koff, size_t kl, size_t at, int id, char *err)
{
    if(j->n == TOK_ENTRY_MAX){
        seterr(err, "vocab: more than %d entries", TOK_ENTRY_MAX);
        return -1;
    }
    if(j->n == j->cap){
        int nc = j->cap ? 2*j->cap : 1024;
        size_t *a = realloc(j->koff, (size_t)nc*sizeof(size_t));
        if(a) j->koff = a;
        size_t *b = realloc(j->kl, (size_t)nc*sizeof(size_t));
        if(b) j->kl = b;
        size_t *c = realloc(j->at, (size_t)nc*sizeof(size_t));
        if(c) j->at = c;
        int *d = realloc(j->id, (size_t)nc*sizeof(int));
        if(d) j->id = d;
        if(!a || !b || !c || !d){
            seterr(err, "vocab: out of memory");
            return -1;
        }
        j->cap = nc;
    }
    j->koff[j->n] = koff;
    j->kl[j->n] = kl;
    j->at[j->n] = at;
    j->id[j->n] = id;
    ++j->n;
    return 0;
}

// The syntax pass: one flat object of string keys and integer values
static int json_parse(jparse *j, char *err)
{
    const unsigned char *s = j->s;
    size_t len = j->len, p = 0;
#define SKIP() while(p < len && json_ws(s[p])) ++p
    SKIP();
    if(p >= len) return jerr(err, "unexpected end of file", p);
    if(s[p] != '{') return jerr(err, "expected '{'", p);
    ++p;
    SKIP();
    if(p >= len) return jerr(err, "unexpected end of file", p);
    if(s[p] == '}'){
        ++p;
    } else {
        for(;;){
            size_t at, koff, q, k;
            long v = 0;
            int ok;
            if(p >= len) return jerr(err, "unexpected end of file", p);
            if(s[p] != '"') return jerr(err, "syntax error", p);
            at = p;
            koff = j->klen;
            if(json_key(j, &p, err)) return -1;
            SKIP();
            if(p >= len) return jerr(err, "unexpected end of file", p);
            if(s[p] != ':') return jerr(err, "syntax error", p);
            ++p;
            SKIP();
            if(p >= len) return jerr(err, "unexpected end of file", p);
            if(s[p] == '{') return jerr(err, "nested object", p);
            if(s[p] == '[') return jerr(err, "array", p);
            // the value token: the maximal run of [0-9A-Za-z+.-]; it must match 0|[1-9][0-9]{0,8}
            for(q = p; q < len && json_valchar(s[q]); ++q);
            ok = q > p && q - p <= 9 && !(s[p] == '0' && q - p > 1);
            for(k = p; ok && k < q; ++k){
                if(s[k] < '0' || s[k] > '9') ok = 0;
                else v = 10*v + (s[k] - '0');
            }
            if(!ok) return jerr(err, "value is not a non-negative integer", p);
            if(json_add(j, koff, j->klen - koff, at, (int)v, err)) return -1;
            p = q;
            SKIP();
            if(p >= len) return jerr(err, "unexpected end of file", p);
            if(s[p] == ','){
                ++p;
                SKIP();
                continue;
            }
            if(s[p] == '}'){
                ++p;
                break;
            }
            return jerr(err, "syntax error", p);
        }
    }
    SKIP();
    if(p < len) return jerr(err, "syntax error", p);
#undef SKIP
    return 0;
}

static void json_free(jparse *j)
{
    free(j->kbuf);
    free(j->koff);
    free(j->kl);
    free(j->at);
    free(j->id);
}

// vocab.json into t (vbuf, voff, vlen, vsort, n)
static int load_vocab(tokenizer *t, const char *path, char *err)
{
    jparse j;
    unsigned char *file = 0;
    size_t flen = 0;
    int *order = 0, *tmp = 0, *seen = 0, i, rc = -1;
    memset(&j, 0, sizeof j);
    if(slurp_file(path, TOK_FILE_MAX, "vocab", &file, &flen, err)) return -1;
    j.s = file;
    j.len = flen;
    j.kbuf = malloc(flen + 1);   // a decoded key is never longer than its spelling
    if(!j.kbuf){
        seterr(err, "vocab: out of memory");
        goto done;
    }
    if(json_parse(&j, err)) goto done;
    if(j.n == 0){
        seterr(err, "vocab: no entries");
        goto done;
    }
    order = malloc((size_t)j.n*sizeof(int));
    tmp = malloc((size_t)j.n*sizeof(int));
    seen = calloc((size_t)j.n, sizeof(int));
    if(!order || !tmp || !seen){
        seterr(err, "vocab: out of memory");
        goto done;
    }
    for(i = 0; i < j.n; ++i) order[i] = i;
    sort_by_key(order, tmp, j.n, j.kbuf, j.koff, j.kl);
    // a duplicate key: the earliest second occurrence in the file (the sort is stable, so equal keys sit
    // in file order)
    {
        size_t first_dup = SIZE_MAX;
        for(i = 1; i < j.n; ++i){
            int a = order[i - 1], b = order[i];
            if(bytes_cmp(j.kbuf + j.koff[a], j.kl[a], j.kbuf + j.koff[b], j.kl[b]) == 0){
                int is_second = i < 2 || bytes_cmp(j.kbuf + j.koff[order[i - 2]], j.kl[order[i - 2]], j.kbuf + j.koff[a], j.kl[a]) != 0;
                if(is_second && j.at[b] < first_dup) first_dup = j.at[b];
            }
        }
        if(first_dup != SIZE_MAX){
            jerr(err, "duplicate key", first_dup);
            goto done;
        }
    }
    // the ids must be exactly 0..n-1: in file order, each below n and none twice
    for(i = 0; i < j.n; ++i){
        int id = j.id[i];
        if(id >= j.n){
            seterr(err, "vocab: id %d is not below the entry count %d", id, j.n);
            goto done;
        }
        if(seen[id]){
            seterr(err, "vocab: id %d is given twice", id);
            goto done;
        }
        seen[id] = 1;
    }
    t->n = j.n;
    t->voff = malloc((size_t)j.n*sizeof(size_t));
    t->vlen = malloc((size_t)j.n*sizeof(size_t));
    t->vsort = malloc((size_t)j.n*sizeof(int));
    if(!t->voff || !t->vlen || !t->vsort){
        seterr(err, "vocab: out of memory");
        goto done;
    }
    for(i = 0; i < j.n; ++i){
        t->voff[j.id[i]] = j.koff[i];
        t->vlen[j.id[i]] = j.kl[i];
    }
    for(i = 0; i < j.n; ++i) t->vsort[i] = j.id[order[i]];
    t->vbuf = j.kbuf;
    j.kbuf = 0;
    rc = 0;
done:
    json_free(&j);
    free(file);
    free(order);
    free(tmp);
    free(seen);
    return rc;
}

// ------------------------------------------------------------------ merges.txt (D4)

static int load_merges(tokenizer *t, const char *path, char *err)
{
    unsigned char *file = 0;
    size_t flen = 0, p = 0, total = 0;
    int line = 0, cap = 0, n = 0, i, rc = -1;
    int *lines = 0, *order = 0, *tmp = 0;
    if(slurp_file(path, TOK_FILE_MAX, "merges", &file, &flen, err)) return -1;
    t->mbuf = malloc(flen + 1);
    if(!t->mbuf){
        seterr(err, "merges: out of memory");
        goto done;
    }
    while(p < flen){
        size_t e = p, end, q, fs[2], fl[2];
        int nf = 0;
        while(e < flen && file[e] != '\n') ++e;
        end = e;
        if(end > p && file[end - 1] == '\r') --end;    // one trailing CR
        ++line;
        if(!(line == 1 && end - p >= 8 && memcmp(file + p, "#version", 8) == 0)){
            // fields: maximal runs of non-space bytes, exactly 2
            for(q = p; q < end; ){
                while(q < end && file[q] == ' ') ++q;
                if(q >= end) break;
                size_t f0 = q;
                while(q < end && file[q] != ' ') ++q;
                if(nf < 2){
                    fs[nf] = f0;
                    fl[nf] = q - f0;
                }
                ++nf;
            }
            if(nf != 2){
                seterr(err, "merges: line %d: expected 2 fields, got %d", line, nf);
                goto done;
            }
            if(n == cap){
                int nc = cap ? 2*cap : 1024;
                size_t *a = realloc(t->moff, (size_t)nc*sizeof(size_t));
                if(a) t->moff = a;
                size_t *b = realloc(t->mlen, (size_t)nc*sizeof(size_t));
                if(b) t->mlen = b;
                int *c = realloc(lines, (size_t)nc*sizeof(int));
                if(c) lines = c;
                if(!a || !b || !c){
                    seterr(err, "merges: out of memory");
                    goto done;
                }
                cap = nc;
            }
            t->moff[n] = total;
            memcpy(t->mbuf + total, file + fs[0], fl[0]);
            total += fl[0];
            t->mbuf[total++] = ' ';
            memcpy(t->mbuf + total, file + fs[1], fl[1]);
            total += fl[1];
            t->mlen[n] = fl[0] + 1 + fl[1];
            lines[n] = line;
            ++n;
        }
        p = e < flen ? e + 1 : e;    // a final LF adds no line
    }
    t->nmerge = n;
    t->msort = malloc((size_t)(n ? n : 1)*sizeof(int));
    order = t->msort;
    tmp = malloc((size_t)(n ? n : 1)*sizeof(int));
    if(!order || !tmp){
        seterr(err, "merges: out of memory");
        goto done;
    }
    for(i = 0; i < n; ++i) order[i] = i;
    sort_by_key(order, tmp, n, t->mbuf, t->moff, t->mlen);
    // a repeated pair: the earliest second occurrence (stable sort: equal pairs in line order)
    {
        int dup = -1, first = -1;
        for(i = 1; i < n; ++i){
            int a = order[i - 1], b = order[i];
            if(bytes_cmp(t->mbuf + t->moff[a], t->mlen[a], t->mbuf + t->moff[b], t->mlen[b]) == 0){
                int g = i - 1;
                while(g > 0 && bytes_cmp(t->mbuf + t->moff[order[g - 1]], t->mlen[order[g - 1]], t->mbuf + t->moff[a], t->mlen[a]) == 0) --g;
                if(g == i - 1 && (dup < 0 || lines[b] < dup)){
                    dup = lines[b];
                    first = lines[a];
                }
            }
        }
        if(dup >= 0){
            seterr(err, "merges: line %d: duplicate pair (first at line %d)", dup, first);
            goto done;
        }
    }
    rc = 0;
done:
    free(file);
    free(lines);
    free(tmp);
    return rc;
}

// ------------------------------------------------------------------ load, free, lookups

void tok_free(tokenizer *t)
{
    if(!t) return;
    free(t->vbuf);
    free(t->voff);
    free(t->vlen);
    free(t->vsort);
    free(t->mbuf);
    free(t->moff);
    free(t->mlen);
    free(t->msort);
    free(t);
}

tokenizer *tok_load(const char *vocab, const char *merges, char *err)
{
    tokenizer *t = calloc(1, sizeof(tokenizer));
    if(!t){
        seterr(err, "out of memory");
        return 0;
    }
    if(load_vocab(t, vocab, err) || load_merges(t, merges, err)){
        tok_free(t);
        return 0;
    }
    return t;
}

int tok_vocab_size(const tokenizer *t) { return t->n; }
int tok_merge_count(const tokenizer *t) { return t->nmerge; }

int tok_id_of(const tokenizer *t, const char *key, size_t len)
{
    return search_key(t->vsort, t->n, t->vbuf, t->voff, t->vlen, (const unsigned char *)key, len);
}

const char *tok_key(const tokenizer *t, int id, size_t *len)
{
    if(id < 0 || id >= t->n) return 0;
    if(len) *len = t->vlen[id];
    return (const char *)t->vbuf + t->voff[id];
}

// ------------------------------------------------------------------ the pre-tokeniser (D6)

static int is_space(unsigned char c) { return (c >= 0x09 && c <= 0x0D) || c == 0x20; }
static int is_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static int is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
static int is_other(unsigned char c) { return c < 0x80 && !is_space(c) && !is_letter(c) && !is_digit(c); }

static const char *const contraction[] = {"s", "t", "re", "ve", "m", "ll", "d"};

size_t tok_pretoken(const unsigned char *s, size_t len)
{
    int (*cls[3])(unsigned char) = {is_letter, is_digit, is_other};
    size_t i, j, k;
    if(len == 0) return 0;
    // the contractions 's 't 're 've 'm 'll 'd, case-sensitive
    if(s[0] == '\''){
        for(k = 0; k < sizeof contraction/sizeof contraction[0]; ++k){
            size_t l = strlen(contraction[k]);
            if(len >= 1 + l && memcmp(s + 1, contraction[k], l) == 0) return 1 + l;
        }
    }
    // an optional 0x20, then 1+ letters; 1+ digits; 1+ others
    for(k = 0; k < 3; ++k){
        i = (s[0] == ' ') ? 1 : 0;
        if(i < len && cls[k](s[i])){
            for(j = i; j < len && cls[k](s[j]); ++j);
            return j;
        }
    }
    // a whitespace run [0, j): whole at the end of the string; else minus its last byte if it has 2+;
    // else the single byte
    for(j = 0; j < len && is_space(s[j]); ++j);
    if(j == 0) return 1;           // a byte >= 0x80: one piece (encode refuses it before)
    if(j == len) return j;
    if(j >= 2) return j - 1;
    return 1;
}

// ------------------------------------------------------------------ BPE and encode (D7)

// The rank of the pair (a, b), or INT_MAX when it is no merge. scratch holds la + 1 + lb bytes.
static int pair_rank(const tokenizer *t, const unsigned char *a, size_t la, const unsigned char *b, size_t lb, unsigned char *scratch)
{
    memcpy(scratch, a, la);
    scratch[la] = ' ';
    memcpy(scratch + la + 1, b, lb);
    int r = search_key(t->msort, t->nmerge, t->mbuf, t->moff, t->mlen, scratch, la + 1 + lb);
    return r < 0 ? INT_MAX : r;
}

typedef struct {
    int *ids;
    size_t n, cap;
} idvec;

static int idvec_push(idvec *v, int id)
{
    if(v->n == v->cap){
        size_t nc = v->cap ? 2*v->cap : 1024;
        int *p = realloc(v->ids, nc*sizeof(int));
        if(!p) return -1;
        v->ids = p;
        v->cap = nc;
    }
    v->ids[v->n++] = id;
    return 0;
}

// One pre-token text[at .. at+plen): BPE over its byte-map symbols, then each piece's vocab id.
// The work arrays hold plen entries (and w 2*plen bytes, scratch 2*plen + 1).
typedef struct {
    unsigned char *w, *scratch;
    size_t *off, *len, *src;      // per symbol: offset and length in w, offset in the text
    size_t *noff, *nlen, *nsrc;
    int *rank, *nrank;
    unsigned char *changed;
    size_t cap;
} bpework;

static int bpe_pretoken(const tokenizer *t, bpework *k, const unsigned char *text, size_t at, size_t plen, idvec *out, char *err)
{
    size_t nsym = 0, i, j, wl = 0;
    for(i = 0; i < plen; ++i){
        k->off[nsym] = wl;
        k->len[nsym] = put_utf8((unsigned int)tok_byte_to_cp(text[at + i]), k->w + wl);
        k->src[nsym] = at + i;
        wl += k->len[nsym];
        ++nsym;
    }
    for(i = 0; i + 1 < nsym; ++i) k->rank[i] = pair_rank(t, k->w + k->off[i], k->len[i], k->w + k->off[i + 1], k->len[i + 1], k->scratch);
    while(nsym >= 2){
        int best = INT_MAX;
        for(i = 0; i + 1 < nsym; ++i) if(k->rank[i] < best) best = k->rank[i];
        if(best == INT_MAX) break;
        // merge every occurrence of the best pair, left to right, without overlap (a rank names one pair)
        size_t m = 0;
        for(i = 0; i < nsym; ){
            if(i + 1 < nsym && k->rank[i] == best){
                k->noff[m] = k->off[i];
                k->nlen[m] = k->len[i] + k->len[i + 1];
                k->nsrc[m] = k->src[i];
                k->changed[m] = 1;
                k->nrank[m] = INT_MAX;
                i += 2;
            } else {
                k->noff[m] = k->off[i];
                k->nlen[m] = k->len[i];
                k->nsrc[m] = k->src[i];
                k->changed[m] = 0;
                // the old rank of the pair starting here, valid while its right neighbour is unchanged
                k->nrank[m] = (i + 1 < nsym) ? k->rank[i] : INT_MAX;
                i += 1;
            }
            ++m;
        }
        for(j = 0; j + 1 < m; ++j){
            if(k->changed[j] || k->changed[j + 1])
                k->nrank[j] = pair_rank(t, k->w + k->noff[j], k->nlen[j], k->w + k->noff[j + 1], k->nlen[j + 1], k->scratch);
        }
        nsym = m;
        { size_t *x = k->off; k->off = k->noff; k->noff = x; }
        { size_t *x = k->len; k->len = k->nlen; k->nlen = x; }
        { size_t *x = k->src; k->src = k->nsrc; k->nsrc = x; }
        { int *x = k->rank; k->rank = k->nrank; k->nrank = x; }
    }
    for(i = 0; i < nsym; ++i){
        int id = search_key(t->vsort, t->n, t->vbuf, t->voff, t->vlen, k->w + k->off[i], k->len[i]);
        if(id < 0){
            seterr(err, "encode: piece \"%.*s\" at byte %zu is not in the vocab", (int)k->len[i], (const char *)k->w + k->off[i], k->src[i]);
            return -1;
        }
        if(idvec_push(out, id)){
            seterr(err, "encode: out of memory");
            return -1;
        }
    }
    return 0;
}

static void bpework_free(bpework *k)
{
    free(k->w);
    free(k->scratch);
    free(k->off);
    free(k->len);
    free(k->src);
    free(k->noff);
    free(k->nlen);
    free(k->nsrc);
    free(k->rank);
    free(k->nrank);
    free(k->changed);
    memset(k, 0, sizeof *k);
}

static int bpework_fit(bpework *k, size_t plen)
{
    if(plen <= k->cap) return 0;
    size_t c = plen < 64 ? 64 : plen;
    bpework_free(k);
    k->w = malloc(2*c);
    k->scratch = malloc(2*c + 1);
    k->off = malloc(c*sizeof(size_t));
    k->len = malloc(c*sizeof(size_t));
    k->src = malloc(c*sizeof(size_t));
    k->noff = malloc(c*sizeof(size_t));
    k->nlen = malloc(c*sizeof(size_t));
    k->nsrc = malloc(c*sizeof(size_t));
    k->rank = malloc(c*sizeof(int));
    k->nrank = malloc(c*sizeof(int));
    k->changed = malloc(c);
    if(!k->w || !k->scratch || !k->off || !k->len || !k->src || !k->noff || !k->nlen || !k->nsrc || !k->rank || !k->nrank || !k->changed){
        bpework_free(k);
        return -1;
    }
    k->cap = c;
    return 0;
}

int tok_encode(const tokenizer *t, const unsigned char *text, size_t len, int **ids, size_t *n, char *err)
{
    size_t i, p;
    idvec out = {0};
    bpework k;
    *ids = 0;
    *n = 0;
    memset(&k, 0, sizeof k);
    for(i = 0; i < len; ++i){
        if(text[i] >= 0x80){
            seterr(err, "encode: byte %zu is 0x%02X, not ASCII", i, text[i]);
            return -1;
        }
    }
    for(i = 0; i < len; i += p){
        p = tok_pretoken(text + i, len - i);
        if(bpework_fit(&k, p)){
            seterr(err, "encode: out of memory");
            goto fail;
        }
        if(bpe_pretoken(t, &k, text, i, p, &out, err)) goto fail;
    }
    bpework_free(&k);
    if(out.n){
        *ids = malloc(out.n*sizeof(int));
        if(!*ids){
            free(out.ids);
            seterr(err, "encode: out of memory");
            return -1;
        }
        memcpy(*ids, out.ids, out.n*sizeof(int));
        *n = out.n;
    }
    free(out.ids);
    return 0;
fail:
    bpework_free(&k);
    free(out.ids);
    return -1;
}

// ------------------------------------------------------------------ decode

// The next codepoint of a key (valid UTF-8: the reader checked it) at *p
static unsigned int next_cp(const unsigned char *s, size_t *p)
{
    unsigned char c = s[*p];
    unsigned int cp;
    size_t n, k;
    if(c < 0x80){
        ++*p;
        return c;
    }
    if(c < 0xE0){ n = 2; cp = c & 0x1F; }
    else if(c < 0xF0){ n = 3; cp = c & 0x0F; }
    else { n = 4; cp = c & 0x07; }
    for(k = 1; k < n; ++k) cp = (cp << 6) | (s[*p + k] & 0x3F);
    *p += n;
    return cp;
}

int tok_decode(const tokenizer *t, const int *ids, size_t n, unsigned char **text, size_t *len, char *err)
{
    size_t i, total = 0, k;
    *text = 0;
    *len = 0;
    for(i = 0; i < n; ++i){
        int id = ids[i];
        if(id < 0 || id >= t->n){
            seterr(err, "decode: id %d at position %zu is outside [0, %d)", id, i, t->n);
            return -1;
        }
        const unsigned char *key = t->vbuf + t->voff[id];
        size_t kl = t->vlen[id], p = 0;
        while(p < kl){
            unsigned int cp = next_cp(key, &p);
            if(tok_cp_to_byte((int)cp) < 0){
                seterr(err, "decode: id %d at position %zu: codepoint U+%04X is not in the byte map", id, i, cp);
                return -1;
            }
            ++total;
        }
    }
    if(total == 0) return 0;
    unsigned char *out = malloc(total);
    if(!out){
        seterr(err, "decode: out of memory");
        return -1;
    }
    for(i = 0, k = 0; i < n; ++i){
        const unsigned char *key = t->vbuf + t->voff[ids[i]];
        size_t kl = t->vlen[ids[i]], p = 0;
        while(p < kl) out[k++] = (unsigned char)tok_cp_to_byte((int)next_cp(key, &p));
    }
    *text = out;
    *len = total;
    return 0;
}

// ------------------------------------------------------------------ token files (D8) and packing (D9)

int tok_read_ids(const char *path, int vocab, int **ids, size_t *n, char *err)
{
    unsigned char *file = 0;
    size_t flen = 0, p = 0;
    idvec out = {0};
    *ids = 0;
    *n = 0;
    if(slurp_file(path, SIZE_MAX, "tokens", &file, &flen, err)) return -1;
    while(p < flen){
        size_t start, q;
        int neg, ok;
        long v = 0;
        while(p < flen && is_space(file[p])) ++p;
        if(p >= flen) break;
        start = p;
        while(p < flen && !is_space(file[p])) ++p;
        // -?[0-9]{1,9}
        neg = file[start] == '-';
        q = start + (size_t)neg;
        ok = p > q && p - q <= 9;
        for(; ok && q < p; ++q){
            if(!is_digit(file[q])) ok = 0;
            else v = 10*v + (file[q] - '0');
        }
        if(!ok){
            seterr(err, "tokens: byte %zu: not an integer", start);
            goto fail;
        }
        if(neg) v = -v;
        if(v < 0 || v >= vocab){
            seterr(err, "tokens: bad token id %ld at position %zu: outside [0, %d)", v, out.n, vocab);
            goto fail;
        }
        if(idvec_push(&out, (int)v)){
            seterr(err, "tokens: out of memory");
            goto fail;
        }
    }
    free(file);
    if(out.n){
        *ids = malloc(out.n*sizeof(int));
        if(!*ids){
            free(out.ids);
            seterr(err, "tokens: out of memory");
            return -1;
        }
        memcpy(*ids, out.ids, out.n*sizeof(int));
        *n = out.n;
    }
    free(out.ids);
    return 0;
fail:
    free(file);
    free(out.ids);
    return -1;
}

int tok_pack(const int *ids, size_t n, size_t *cursor, int batch, int seq, float *input, float *truth,
             int truth_stride, int truth_offset, char *err)
{
    size_t c;
    int b, t;
    if(n == 0){
        seterr(err, "tokens: the stream is empty");
        return -1;
    }
    c = *cursor % n;
    for(b = 0; b < batch; ++b){
        for(t = 0; t < seq; ++t){
            input[(size_t)b*seq + t] = (float)ids[(c + (size_t)t) % n];
            truth[(size_t)b*truth_stride + truth_offset + t] = (float)ids[(c + (size_t)t + 1) % n];
        }
        c = (c + (size_t)seq) % n;
    }
    *cursor = c;
    return 0;
}

// ------------------------------------------------------------------ the LM net (D10, D11)

int tok_lm_layers(const network *net, int *emb, int *xent, char *err)
{
    int i, ne = 0, nx = 0, x = -1;
    for(i = 0; i < net->n; ++i){
        if(net->layers[i].type == EMBED) ++ne;
        if(net->layers[i].type == XENT){
            ++nx;
            x = i;
        }
    }
    if(ne != 1){
        seterr(err, "the net has %d [embedding] layers, needs 1", ne);
        return -1;
    }
    if(net->layers[0].type != EMBED){
        seterr(err, "layer 0 is not [embedding]");
        return -1;
    }
    if(nx != 1){
        seterr(err, "the net has %d [xent] layers, needs 1", nx);
        return -1;
    }
    const layer *e = &net->layers[0], *xl = &net->layers[x];
    if(xl->out_c != e->vocab){
        seterr(err, "[xent] has %d classes, [embedding] vocab is %d", xl->out_c, e->vocab);
        return -1;
    }
    if(xl->truths != e->seq){
        seterr(err, "[xent] reads %d targets per row, [embedding] seq is %d", xl->truths, e->seq);
        return -1;
    }
    // tok_pack and lm_feed write net->input and net->truth through these strides: refuse any
    // layout whose rows do not fit the allocations (net->inputs*batch, net->truths*batch)
    if(net->inputs != e->seq){
        seterr(err, "the net input row is %d, [embedding] seq is %d", net->inputs, e->seq);
        return -1;
    }
    if(xl->truth_offset < 0 || xl->truth_offset + xl->truths > xl->truth_stride || xl->truth_stride > net->truths){
        seterr(err, "[xent] targets (offset %d, %d per row, stride %d) do not fit the truth row of %d",
               xl->truth_offset, xl->truths, xl->truth_stride, net->truths);
        return -1;
    }
    *emb = 0;
    *xent = x;
    return 0;
}

// The argmax of the [xent] output (one position, B = S = 1): the first maximum wins
static int lm_argmax(const layer *xl)
{
    int v, best = 0;
    for(v = 1; v < xl->out_c; ++v) if(xl->output[v] > xl->output[best]) best = v;
    return best;
}

static void lm_feed(network *net, const layer *xl, int id)
{
    net->input[0] = (float)id;
    net->truth[xl->truth_offset] = (float)xl->ignore;   // the target slot holds the ignore id
    forward_network(net);
}

int tok_generate(network *net, const int *prompt, size_t m, int max_new, int *out, char *err)
{
    int emb, xi, i, k;
    size_t j;
    if(tok_lm_layers(net, &emb, &xi, err)) return -1;
    if(net->inputs != 1){
        seterr(err, "generate: the cfg needs inputs=1, has %d", net->inputs);
        return -1;
    }
    if(net->batch != 1){
        seterr(err, "generate: the cfg needs batch=1, has %d", net->batch);
        return -1;
    }
    for(i = 0; i < net->n; ++i){
        if(net->layers[i].type == ATTENTION && !net->layers[i].cache){
            seterr(err, "generate: layer %d [attention] needs cache=1", i);
            return -1;
        }
    }
    if(m == 0){
        seterr(err, "generate: the prompt is empty");
        return -1;
    }
    if(max_new < 1){
        seterr(err, "generate: max_new must be at least 1");
        return -1;
    }
    int vocab = net->layers[emb].vocab;
    for(j = 0; j < m; ++j){
        if(prompt[j] < 0 || prompt[j] >= vocab){
            seterr(err, "generate: prompt id %d at position %zu is outside [0, %d)", prompt[j], j, vocab);
            return -1;
        }
    }
    const layer *xl = &net->layers[xi];
    reset_attention_cache(net);
    net->train = 0;
    for(j = 0; j < m; ++j) lm_feed(net, xl, prompt[j]);
    out[0] = lm_argmax(xl);
    for(k = 1; k < max_new; ++k){
        lm_feed(net, xl, out[k - 1]);
        out[k] = lm_argmax(xl);
    }
    return 0;
}
