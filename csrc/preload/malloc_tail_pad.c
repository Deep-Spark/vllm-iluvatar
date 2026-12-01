// SPDX-License-Identifier: Apache-2.0
/*
 * Temporary UMD workaround on Iluvatar ivcore11 (MR): append a 1 MiB local-HBM
 * tail guard to [64 KiB, 4 MiB] SmallPool cudaMalloc segments so partial-M SME
 * GEMM over-reads never cross into adjacent peer SHMEM VAs or unmapped holes.
 */

#define _GNU_SOURCE
#include <ctype.h>
#include <dlfcn.h>
#include <limits.h>
#include <link.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

typedef int (*cudaMalloc_fn)(void **, size_t);

enum {
    kPadBytes = 1048576, /* 1 MiB (>= 64 * 6144 * 2 B = 768 KiB) */
    kMinBytes = 65536,   /* 64 KiB */
    kMaxBytes = 4194304  /* 4 MiB: covers 2 MiB SmallPool segments */
};

static pthread_once_t init_once = PTHREAD_ONCE_INIT;
static const int local_dso_anchor = 0;
static cudaMalloc_fn real_cudaMalloc = NULL;
static cudaMalloc_fn real_ucm_cudaMalloc = NULL;
static int pad_enabled = 1;
static __thread int in_hook = 0;

struct ucm_lookup_ctx {
    const void *self_base;
    size_t skip;
    char path[PATH_MAX];
};

static void init_config(void) {
    const char *raw = getenv("VLLM_ILU_MALLOC_TAIL_PAD");
    if (raw == NULL) {
        return;
    }
    while (*raw && isspace((unsigned char)*raw)) {
        ++raw;
    }
    size_t len = strlen(raw);
    while (len > 0 && isspace((unsigned char)raw[len - 1])) {
        --len;
    }
    if ((len == 1 && raw[0] == '0') ||
        (len == 5 && strncasecmp(raw, "false", 5) == 0) ||
        (len == 2 && strncasecmp(raw, "no", 2) == 0) ||
        (len == 3 && strncasecmp(raw, "off", 3) == 0)) {
        pad_enabled = 0;
    }
}

static cudaMalloc_fn resolve_real_cudamalloc(void) {
    cudaMalloc_fn fn = __atomic_load_n(&real_cudaMalloc, __ATOMIC_ACQUIRE);
    if (fn != NULL) {
        return fn;
    }
    /* Resolve lazily on first call: libcudart is dlopen'd at `import torch`. */
    fn = (cudaMalloc_fn)dlvsym(RTLD_NEXT, "cudaMalloc", "CUDART");
    if (fn == NULL) {
        fn = (cudaMalloc_fn)dlsym(RTLD_NEXT, "cudaMalloc");
    }
    if (fn != NULL) {
        __atomic_store_n(&real_cudaMalloc, fn, __ATOMIC_RELEASE);
    }
    return fn;
}

static int find_ucm_cuda_cb(struct dl_phdr_info *info, size_t size,
                            void *data) {
    (void)size;
    struct ucm_lookup_ctx *ctx = (struct ucm_lookup_ctx *)data;
    if (info->dlpi_name == NULL || info->dlpi_name[0] == '\0') {
        return 0;
    }
    if ((const void *)(uintptr_t)info->dlpi_addr == ctx->self_base) {
        return 0;
    }
    const char *slash = strrchr(info->dlpi_name, '/');
    const char *base = (slash != NULL) ? (slash + 1) : info->dlpi_name;
    if (strncmp(base, "libucm_cuda.so", 14) != 0) {
        return 0;
    }
    size_t len = strnlen(info->dlpi_name, sizeof(ctx->path));
    if (len == sizeof(ctx->path)) {
        return 0;
    }
    if (ctx->skip != 0) {
        --ctx->skip;
        return 0;
    }
    memcpy(ctx->path, info->dlpi_name, len + 1);
    return 1;
}

/*
 * NIXL/UCX loads libucm_cuda.so after worker startup and patches caller GOT
 * slots (e.g. libtorch_cuda.so's cudaMalloc@CUDART) to ucm_override_cudaMalloc,
 * whose internal dlsym(self_handle, "cudaMalloc") jumps straight to libcudart
 * and would otherwise bypass LD_PRELOAD. Interposing ucm_cudaMalloc (called via
 * PLT from ucm_override_cudaMalloc) keeps post-UCX SmallPool segments guarded.
 */
static cudaMalloc_fn resolve_real_ucm_cudamalloc(void) {
    cudaMalloc_fn fn = __atomic_load_n(&real_ucm_cudaMalloc, __ATOMIC_ACQUIRE);
    if (fn != NULL) {
        return fn;
    }
    Dl_info self_info;
    if (dladdr(&local_dso_anchor, &self_info) == 0 ||
        self_info.dli_fbase == NULL) {
        return NULL;
    }
    void *cand = dlsym(RTLD_NEXT, "ucm_cudaMalloc");
    if (cand != NULL) {
        Dl_info cand_info;
        if (dladdr(cand, &cand_info) != 0 &&
            cand_info.dli_fbase != self_info.dli_fbase) {
            fn = (cudaMalloc_fn)cand;
        }
    }
    if (fn == NULL) {
        /* The phdr callback runs under the loader's write lock. Resolve the
         * copied path after iteration so we never nest unrelated loader locks. */
        struct ucm_lookup_ctx ctx = {.self_base = self_info.dli_fbase};
        for (size_t index = 0; fn == NULL; ++index) {
            ctx.skip = index;
            if (!dl_iterate_phdr(find_ucm_cuda_cb, &ctx)) {
                break;
            }
            void *handle = dlopen(ctx.path, RTLD_LAZY | RTLD_NOLOAD);
            if (handle != NULL) {
                void *sym = dlsym(handle, "ucm_cudaMalloc");
                Dl_info info;
                if (sym != NULL && dladdr(sym, &info) != 0 &&
                    info.dli_fbase != self_info.dli_fbase) {
                    fn = (cudaMalloc_fn)sym;
                }
                dlclose(handle);
            }
        }
    }
    if (fn != NULL) {
        __atomic_store_n(&real_ucm_cudaMalloc, fn, __ATOMIC_RELEASE);
    }
    return fn;
}

static int call_with_tail_pad(cudaMalloc_fn fn, void **devPtr, size_t size) {
    if (!fn) {
        return 1;
    }
    if (!in_hook && pad_enabled && size >= (size_t)kMinBytes &&
        size <= (size_t)kMaxBytes && size <= SIZE_MAX - (size_t)kPadBytes) {
        in_hook = 1;
        int ret = fn(devPtr, size + (size_t)kPadBytes);
        in_hook = 0;
        return ret;
    }
    return fn(devPtr, size);
}

int cudaMalloc(void **devPtr, size_t size) {
    pthread_once(&init_once, init_config);
    return call_with_tail_pad(resolve_real_cudamalloc(), devPtr, size);
}

int ucm_cudaMalloc(void **devPtr, size_t size) {
    pthread_once(&init_once, init_config);
    return call_with_tail_pad(resolve_real_ucm_cudamalloc(), devPtr, size);
}

int ilu_malloc_tail_pad_active(void) {
    pthread_once(&init_once, init_config);
    if (!pad_enabled) {
        return 0;
    }
    /*
     * Taking &cudaMalloc inside PIC code goes through the GOT and resolves to
     * whichever DSO won ELF symbol interposition. Compare dli_fbase against a
     * file-local symbol instead so an earlier LD_PRELOAD exporting cudaMalloc
     * or ucm_cudaMalloc never triggers a false positive.
     */
    void *vsym = dlvsym(RTLD_DEFAULT, "cudaMalloc", "CUDART");
    void *usym = dlsym(RTLD_DEFAULT, "cudaMalloc");
    void *ucm_sym = dlsym(RTLD_DEFAULT, "ucm_cudaMalloc");
    if (vsym == NULL || usym == NULL || ucm_sym == NULL) {
        return 0;
    }
    Dl_info vinfo;
    Dl_info uinfo;
    Dl_info ucm_info;
    Dl_info self_info;
    if (dladdr(vsym, &vinfo) == 0 || dladdr(usym, &uinfo) == 0 ||
        dladdr(ucm_sym, &ucm_info) == 0 ||
        dladdr(&local_dso_anchor, &self_info) == 0) {
        return 0;
    }
    return self_info.dli_fbase != NULL &&
           vinfo.dli_fbase == self_info.dli_fbase &&
           uinfo.dli_fbase == self_info.dli_fbase &&
           ucm_info.dli_fbase == self_info.dli_fbase;
}
