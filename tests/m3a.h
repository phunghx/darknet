// Shared helpers for the M3a sequence-core tests (spec .planmcp/spec-m3a-
// sequence-core.md, section 3): the check macro, the exact-size buffer and the
// forked-child refusal runner. harness.h brings darknet.h, the bit-pattern
// finiteness helpers (h_finite/h_finited: the tests run -Ofast) and the
// deterministic fills.
//
// Everything here is stateless or a macro: each test file keeps its own
// counters through M3A_CHECK and prints the final PASS/FAIL line through
// m3a_end, so a test that uses a subset compiles warning-free with -Wall (the
// Makefile test rule).
#ifndef M3A_H
#define M3A_H

#include "harness.h"

#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

// The counters every M3a test keeps (used by M3A_CHECK and m3a_end)
static int m3a_bad = 0;
static int m3a_checks = 0;

// A failed check prints "FAIL <name>:" (spec section 3); the program prints
// PASS only without failure (m3a_end).
#define M3A_CHECK(cond, name, ...) do { \
    ++m3a_checks; \
    if(!(cond)){ \
        ++m3a_bad; \
        printf("FAIL %s: ", (name)); \
        printf(__VA_ARGS__); \
        printf("\n"); \
        fflush(stdout); \
    } \
} while(0)

// Exact-size float buffer (spec section 3: exact-size malloc for every parse,
// so ASan catches an over-read)
static inline float *m3a_buf(size_t n)
{
    float *p = (float *)malloc(n * sizeof(float));
    if(!p) error("m3a_buf: out of memory");
    return p;
}

// Refusals are checked in children forked before any CUDA call (spec section
// 3). The child runs fn(path); it must die on error() -- error() is perror +
// assert(0) + exit(-1), i.e. SIGABRT -- with `want` somewhere on stderr. The
// parent checks both. Returns 1 when the refusal happened as expected.
typedef void (*m3a_child_fn)(const char *path);

static inline int m3a_refused(const char *path, const char *body, const char *want, m3a_child_fn fn)
{
    static char buf[65536];
    int fd[2], status = 0, ok;
    size_t len = 0;
    ssize_t got;
    pid_t pid;
    FILE *f = fopen(path, "w");
    if(!f) return 0;
    fputs(body, f);
    fclose(f);
    if(pipe(fd) != 0) return 0;
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if(pid < 0) return 0;
    if(pid == 0){
        struct rlimit rl = {0, 0};
        setrlimit(RLIMIT_CORE, &rl);
        close(fd[0]);
        dup2(fd[1], 2);
        close(fd[1]);
        gpu_index = -1;
        fn(path);
        _exit(0);
    }
    close(fd[1]);
    while(len < sizeof buf - 1 && (got = read(fd[0], buf + len, sizeof buf - 1 - len)) > 0) len += (size_t)got;
    close(fd[0]);
    buf[len] = 0;
    waitpid(pid, &status, 0);
    remove(path);
    ok = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && strstr(buf, want) != 0;
    if(!ok){
        printf("FAIL refused-input: child not refused as expected (want \"%s\"), exit status %d\n", want, status);
        printf("  stderr tail: %.300s\n", buf + (len > 300 ? len - 300 : 0));
        fflush(stdout);
    }
    return ok;
}

// The accepted-input child: fn(path) must return (the layer forwards), the
// child exits 0. Returns 1 when the child exited 0.
static inline int m3a_accepted(const char *path, const char *body, m3a_child_fn fn)
{
    int fd[2], status = 0, ok;
    pid_t pid;
    FILE *f = fopen(path, "w");
    if(!f) return 0;
    fputs(body, f);
    fclose(f);
    if(pipe(fd) != 0) return 0;
    fflush(stdout);
    fflush(stderr);
    pid = fork();
    if(pid < 0) return 0;
    if(pid == 0){
        struct rlimit rl = {0, 0};
        setrlimit(RLIMIT_CORE, &rl);
        close(fd[0]);
        close(fd[1]);
        gpu_index = -1;
        fn(path);
        _exit(0);
    }
    close(fd[1]);
    waitpid(pid, &status, 0);
    remove(path);
    ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if(!ok){
        printf("FAIL accepted-input: child did not exit 0, exit status %d\n", status);
        fflush(stdout);
    }
    return ok;
}

// The parse-only children: parse_network_cfg must refuse (m3a_refused) or
// accept (m3a_accepted) the cfg in path.
static inline void m3a_child_parse(const char *path)
{
    parse_network_cfg((char *)path);
}

// The final line of an M3a test: PASS only without failure (spec section 3).
static inline int m3a_end(const char *name)
{
    if(m3a_bad){
        printf("%s: FAIL (%d of %d checks)\n", name, m3a_bad, m3a_checks);
        return 1;
    }
    printf("%s: PASS (%d checks)\n", name, m3a_checks);
    return 0;
}

#endif