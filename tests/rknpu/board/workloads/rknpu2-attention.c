/* SPDX-License-Identifier: GPL-2.0-or-later */
/* FP16 KV prefill/decode through the public attention library API. */
#include "rk_npu_attention_f16.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>

static void check(int rc, const char *what)
{
    if (rc) {
        fprintf(stderr, "%s: %d\n", what, rc);
        exit(1);
    }
}

static int run(const char *directory, const char *mode)
{
    const int hq = 4, hk = !strcmp(mode, "mha") ? 4 : 2;
    const int D = hk == 4 ? 64 : 32;
    const int T = 5, PREFILL = 3;
    const int masked = !strcmp(mode, "mask");
    setenv("RK_NPU_ATTN_PIPELINE", "0", 1);
    rk_npu_ctx *ctx = rk_npu_open(NULL);
    if (!ctx) {
        perror("rk_npu_open");
        return 1;
    }
    rk_npu_iommu_domain *domain = rk_npu_iommu_domain_create(ctx, 0);
    if (!domain) {
        fprintf(stderr, "cannot create IOMMU domain\n");
        return 1;
    }
    rk_npu_attention_f16_config cfg;
    rk_npu_attention_f16_config_init(&cfg);
    cfg.flags = RK_NPU_ATTENTION_F16_STABLE_SOFTMAX;
    if (masked) {
        cfg.mask_mode = RK_NPU_ATTENTION_F16_BOOLEAN_MASK;
    }
    cfg.query_heads = hq;
    cfg.kv_heads = hk;
    cfg.head_dim = D;
    cfg.max_query_rows = 32;
    cfg.kv_tile = 128;
    cfg.initial_capacity = cfg.max_capacity = 128;
    cfg.core_mask = 1;
    cfg.softmax_scale = 0.125f;
    rk_npu_attention_f16_cache *cache;
    rk_npu_attention_f16_workspace *work;
    check(rk_npu_attention_f16_cache_create(domain, &cfg, &cache), "cache");
    check(rk_npu_attention_f16_prepare(domain, &cfg, &work), "prepare");
    _Float16 q[T * hq * D], k[T * hk * D], v[T * hk * D];
    for (int i = 0; i < T * hq * D; i++) {
        q[i] = (i * 7 % 17 - 8) / 16.0f;
    }
    for (int i = 0; i < T * hk * D; i++) {
        k[i] = (i * 3 % 13 - 6) / 16.0f;
        v[i] = (i * 5 % 19 - 9) / 16.0f;
    }
    unsigned errors = 0;
    for (int start = 0; start < T;) {
        int rows = start ? 1 : PREFILL;
        _Float16 qs[rows * hq * D], ks[rows * hk * D], vs[rows * hk * D];
        float out[rows * hq * D];
        for (int h = 0; h < hq; h++) {
            for (int r = 0; r < rows; r++) {
                memcpy(qs + (h * rows + r) * D,
                       q + ((start + r) * hq + h) * D, D * 2);
            }
        }
        for (int h = 0; h < hk; h++) {
            for (int r = 0; r < rows; r++) {
                memcpy(ks + (h * rows + r) * D,
                       k + ((start + r) * hk + h) * D, D * 2);
                memcpy(vs + (h * rows + r) * D,
                       v + ((start + r) * hk + h) * D, D * 2);
            }
        }
        uint8_t visible[rows * T];
        for (int r = 0; r < rows; r++) {
            for (int t = 0; t < T; t++) {
                visible[r * T + t] = t <= start + r && t != 1;
            }
        }
        rk_npu_attention_f16_boolean_mask mask;
        rk_npu_attention_f16_boolean_mask_init(
            &mask, visible, sizeof(visible), 1, rows, T);
        const rk_npu_attention_f16_boolean_mask *pmask = masked ? &mask : NULL;
        rk_npu_attention_f16_timings timing;
        if (!start) {
            check(rk_npu_attention_f16_cache_append(ctx, cache,
                (uint16_t *)ks, (uint16_t *)vs, rows), "append");
            check(rk_npu_attention_f16_run(ctx, work, cache, (uint16_t *)qs,
                rows, start, out, &timing, pmask), "run");
        } else {
            check(rk_npu_attention_f16_decode_step(ctx, work, cache,
                (uint16_t *)qs, (uint16_t *)ks, (uint16_t *)vs,
                out, &timing, pmask), "decode");
        }
        float maximum = 0;
        for (int h = 0; h < hq; h++) {
            int kh = h / (hq / hk);
            for (int r = 0; r < rows; r++) {
                float scores[T], sum = 0;
                for (int t = 0; t <= start + r; t++) {
                    float score = 0;
                    for (int d = 0; d < D; d++) {
                        score += (float)q[((start + r) * hq + h) * D + d] *
                                 (float)k[(t * hk + kh) * D + d] *
                                 cfg.softmax_scale;
                    }
                    scores[t] = masked && t == 1 ? 0 : expf(score);
                    sum += scores[t];
                }
                for (int d = 0; d < D; d++) {
                    float expected = 0;
                    for (int t = 0; t <= start + r; t++) {
                        expected += scores[t] / sum *
                                    (float)v[(t * hk + kh) * D + d];
                    }
                    float error = fabsf(expected - out[(h * rows + r) * D + d]);
                    maximum = fmaxf(maximum, error);
                    errors += !isfinite(error) || error > 0.01f;
                }
            }
        }
        printf("start=%d rows=%d tasks=%d max_error=%g errors=%u\n",
               start, rows, timing.tasks, maximum, errors);
        fflush(stdout);
        rk_npu_attention_f16_cache_info info;
        check(rk_npu_attention_f16_cache_get_info(cache, &info), "cache info");
        if (info.length != start + rows) {
            errors++;
        }
        start += rows;
    }
    check(rk_npu_attention_f16_cache_truncate(cache, 0), "truncate");
    rk_npu_attention_f16_cache_info info;
    check(rk_npu_attention_f16_cache_get_info(cache, &info), "empty cache");
    errors += info.length != 0;
    rk_npu_attention_f16_workspace_free(work);
    rk_npu_attention_f16_cache_free(cache);
    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    char path[4096];
    snprintf(path, sizeof(path), "%s/checks.json", directory);
    FILE *checks = fopen(path, "w");
    if (!checks) {
        perror(path);
        return 1;
    }
    fputs("{\"version\":1,\"sync_outputs\":true}\n", checks);
    fclose(checks);
    printf("ATTENTION %s %s\n", mode, errors ? "FAIL" : "PASS");
    return errors != 0;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (getpid() == 1) {
        static const char *modes[] = { "gqa", "mha", "mask" };
        int result = 0;

        mkdir("/proc", 0755);
        mkdir("/sys", 0755);
        mkdir("/dev", 0755);
        mkdir("/tmp", 0755);
        check(mount("proc", "/proc", "proc", 0, NULL), "mount proc");
        check(mount("sysfs", "/sys", "sysfs", 0, NULL), "mount sysfs");
        check(mount("devtmpfs", "/dev", "devtmpfs", 0, NULL), "mount dev");
        for (unsigned int i = 0; i < sizeof(modes) / sizeof(modes[0]); i++) {
            result |= run("/tmp", modes[i]);
        }
        printf("ATTENTION GUEST %s\n", result ? "FAIL" : "PASS");
        for (;;) {
            pause();
        }
    }
    if (argc != 3 || (strcmp(argv[2], "gqa") && strcmp(argv[2], "mha") &&
                      strcmp(argv[2], "mask"))) {
        fprintf(stderr, "usage: %s OUTPUT_DIRECTORY gqa|mha|mask\n", argv[0]);
        return 2;
    }
    return run(argv[1], argv[2]);
}
