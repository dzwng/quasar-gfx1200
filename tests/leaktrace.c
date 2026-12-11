// LD_PRELOAD heap tracer (Phase 6 leak hunt; not part of the build):
//   gcc -O2 -shared -fPIC -o build_dev/leaktrace.so tests/leaktrace.c -ldl
//   LD_PRELOAD=build_dev/leaktrace.so LEAKTRACE_OUT=/path/prefix quasar ...   ; kill -USR1 <pid> -> prefix.<n>.txt
// Tracks live heap blocks by allocation call stack (8 frames); a SIGUSR1 dump lists stacks by live bytes.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NPTR (1u << 23)
#define NSTK (1u << 16)
#define DEPTH 10

typedef struct { uintptr_t p; uint64_t sz; uint32_t st; } Ent;
typedef struct { uint64_t h; void* f[DEPTH]; int64_t bytes, count; } Stk;
static Ent* ptrs;
static Stk* stks;
static atomic_flag lk = ATOMIC_FLAG_INIT;
static __thread int in_hook;
static void* (*r_malloc)(size_t);
static void (*r_free)(void*);
static void* (*r_calloc)(size_t, size_t);
static void* (*r_realloc)(void*, size_t);
static int (*r_pm)(void**, size_t, size_t);
static void* (*r_aa)(size_t, size_t);
static void* (*r_memalign)(size_t, size_t);
static char boot[1 << 20];
static int resolving;
static size_t boot_n;
static int ready, dumps;

static void lock(void) { while (atomic_flag_test_and_set_explicit(&lk, memory_order_acquire)) {} }
static void unlock(void) { atomic_flag_clear_explicit(&lk, memory_order_release); }

static uint32_t stack_id(void** f, int n) {
  uint64_t h = 1469598103934665603ull;
  for (int i = 2; i < n; ++i) h = (h ^ (uintptr_t)f[i]) * 1099511628211ull;
  uint32_t i = (uint32_t)(h >> 7) & (NSTK - 1);
  for (;;) {
    if (stks[i].h == h) return i;
    if (stks[i].h == 0) {
      stks[i].h = h;
      for (int k = 2; k < n && k - 2 < DEPTH; ++k) stks[i].f[k - 2] = f[k];
      return i;
    }
    i = (i + 1) & (NSTK - 1);
  }
}
static void track(void* p, size_t sz) {
  if (!p || !ready || in_hook) return;
  in_hook = 1;
  void* f[DEPTH + 2];
  int n = backtrace(f, DEPTH + 2);
  lock();
  uint32_t st = stack_id(f, n);
  uint32_t i = (uint32_t)(((uintptr_t)p >> 4) * 2654435761u) & (NPTR - 1);
  while (ptrs[i].p && ptrs[i].p != 1) i = (i + 1) & (NPTR - 1);
  ptrs[i].p = (uintptr_t)p; ptrs[i].sz = sz; ptrs[i].st = st;
  stks[st].bytes += sz; stks[st].count++;
  unlock();
  in_hook = 0;
}
static void untrack(void* p) {
  if (!p || !ready) return;
  lock();
  uint32_t i = (uint32_t)(((uintptr_t)p >> 4) * 2654435761u) & (NPTR - 1);
  for (uint32_t probe = 0; probe < NPTR && ptrs[i].p; ++probe, i = (i + 1) & (NPTR - 1)) {
    if (ptrs[i].p == (uintptr_t)p) {
      stks[ptrs[i].st].bytes -= ptrs[i].sz; stks[ptrs[i].st].count--;
      ptrs[i].p = 1;  // tombstone
      break;
    }
  }
  unlock();
}
static void dump(int sig) {
  (void)sig;
  char path[512];
  const char* pre = getenv("LEAKTRACE_OUT");
  snprintf(path, sizeof path, "%s.%d.txt", pre ? pre : "/tmp/leaktrace", dumps++);
  in_hook = 1;
  FILE* f = fopen(path, "w");
  if (!f) { in_hook = 0; return; }
  lock();
  for (uint32_t i = 0; i < NSTK; ++i) {
    if (!stks[i].h || stks[i].bytes < 65536) continue;
    fprintf(f, "%lld %lld", (long long)stks[i].bytes, (long long)stks[i].count);
    for (int k = 0; k < DEPTH && stks[i].f[k]; ++k) fprintf(f, " %p", stks[i].f[k]);
    fprintf(f, "\n");
  }
  unlock();
  fclose(f);
  char mp[512];
  snprintf(mp, sizeof mp, "%s.maps", pre ? pre : "/tmp/leaktrace");
  FILE* m = fopen("/proc/self/maps", "r"); FILE* o = fopen(mp, "w");
  if (m && o) { char b[4096]; size_t n; while ((n = fread(b, 1, sizeof b, m)) > 0) fwrite(b, 1, n, o); }
  if (m) fclose(m);
  if (o) fclose(o);
  in_hook = 0;
}
static void ensure(void) {
  if (r_malloc || resolving) return;
  resolving = 1;
  r_calloc = dlsym(RTLD_NEXT, "calloc"); r_realloc = dlsym(RTLD_NEXT, "realloc");
  r_free = dlsym(RTLD_NEXT, "free");
  r_pm = dlsym(RTLD_NEXT, "posix_memalign"); r_aa = dlsym(RTLD_NEXT, "aligned_alloc");
  r_memalign = dlsym(RTLD_NEXT, "memalign");
  void* m = dlsym(RTLD_NEXT, "malloc");
  r_malloc = m;
  resolving = 0;
}
static void* bootalloc(size_t n) {
  if (boot_n + n + 16 > sizeof boot) abort();
  void* p = boot + boot_n; boot_n += (n + 15) & ~15ul; return p;
}
__attribute__((constructor)) static void init(void) {
  in_hook = 1;
  ensure();
  ptrs = (Ent*)r_calloc(NPTR, sizeof(Ent));
  stks = (Stk*)r_calloc(NSTK, sizeof(Stk));
  void* f[4]; backtrace(f, 4);  // load libgcc_s now
  signal(SIGUSR1, dump);
  ready = 1;
  in_hook = 0;
}
static int is_boot(void* p) { return (char*)p >= boot && (char*)p < boot + sizeof boot; }
void* malloc(size_t n) {
  if (resolving) return bootalloc(n);
  ensure();
  void* p = r_malloc(n); track(p, n); return p;
}
void free(void* p) {
  if (!p || is_boot(p)) return;
  ensure();
  untrack(p); r_free(p);
}
void* calloc(size_t a, size_t b) {
  if (resolving) { void* p = bootalloc(a * b); memset(p, 0, a * b); return p; }
  ensure();
  void* p = r_calloc(a, b); track(p, a * b); return p;
}
void* realloc(void* p, size_t n) {
  if (is_boot(p)) { void* q = malloc(n); memcpy(q, p, n); return q; }
  ensure();
  untrack(p);
  void* q = r_realloc(p, n); track(q, n); return q;
}
static void resolve(void) { ensure(); }
int posix_memalign(void** out, size_t al, size_t n) { resolve(); int r = r_pm(out, al, n); if (!r) track(*out, n); return r; }
void* aligned_alloc(size_t al, size_t n) { resolve(); void* p = r_aa(al, n); track(p, n); return p; }
void* memalign(size_t al, size_t n) { resolve(); void* p = r_memalign(al, n); track(p, n); return p; }
