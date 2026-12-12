/* SPDX-License-Identifier: GPL-2.0-or-later */
/* A small routed W4 SwiGLU layer using the public MoE library API. */
#include "rk_npu_moe_w8.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>

enum { H = 64, F = 64, EXPERTS = 3, TOP = 2, ROWS = 3 };

static void require(int success, const char *what)
{
    if (!success) {
        fprintf(stderr, "MOE FAIL: %s\n", what);
        exit(1);
    }
}

static void linear(const int8_t *weight, const float *input,
                   float *output, int k, int n)
{
    float maximum = 0;
    for (int i = 0; i < k; i++) {
        maximum = fmaxf(maximum, fabsf(input[i]));
    }
    float scale = maximum ? maximum / 127 : 1;
    for (int j = 0; j < n; j++) {
        int sum = 0;
        for (int i = 0; i < k; i++) {
            sum += (int)nearbyintf(input[i] / scale) * weight[i * n + j];
        }
        output[j] = sum * scale / 32;
    }
}

static void compare(const float *actual, const float *expected)
{
    float maximum = 0;
    for (int i = 0; i < ROWS * H; i++) {
        float error = fabsf(actual[i] - expected[i]);
        require(isfinite(error) && error <= 0.001f, "CPU comparison");
        maximum = fmaxf(maximum, error);
    }
    printf("MoE max_error=%g\n", maximum);
}

static int import_expert(rk_npu_moe_w8_weights *bank, const char *directory,
                         int expert, int slot, void *blob, size_t size)
{
    char path[4096];
    snprintf(path, sizeof(path), "%s/expert-%d.bin", directory, expert);
    FILE *file = fopen(path, "rb");
    if (!file) {
        return -1;
    }
    size_t bytes = fread(blob, 1, size, file);
    fclose(file);
    return rk_npu_moe_quant_import_expert(bank, slot, blob, bytes);
}

static void run(const char *directory, const char *mode)
{
    int8_t gate[EXPERTS][H * 2 * F], down[EXPERTS][F * H];
    float gs[2 * F], ds[H], input[ROWS * H], expected[ROWS * H] = {0};
    float output[ROWS * H], routes[ROWS * TOP];
    int32_t ids[ROWS * TOP];
    rk_npu_moe_w8_expert experts[EXPERTS];
    for (int i = 0; i < 2 * F; i++) {
        gs[i] = 1.0f / 32;
    }
    for (int i = 0; i < H; i++) {
        ds[i] = 1.0f / 32;
    }
    for (int e = 0; e < EXPERTS; e++) {
        for (int i = 0; i < H * 2 * F; i++) {
            gate[e][i] = (i * 7 + i / (2 * F) * 3 + e) % 9 - 4;
        }
        for (int i = 0; i < F * H; i++) {
            down[e][i] = (i * 7 + i / H * 3 + e + 5) % 9 - 4;
        }
        experts[e] = (rk_npu_moe_w8_expert) { gate[e], gs, down[e], ds };
    }
    for (int i = 0; i < ROWS * H; i++) {
        input[i] = (i * 11 % 31 - 15) / 16.0f;
    }
    for (int r = 0; r < ROWS; r++) {
        float scores[EXPERTS] = {0}, total = 0;
        int order[EXPERTS] = {0, 1, 2};
        for (int e = 0; e < EXPERTS; e++) {
            for (int j = 0; j < H; j++) {
                scores[e] += input[r * H + j] *
                             ((j * 3 + e * 5) % 11 - 5) / 32;
            }
        }
        for (int i = 0; i < EXPERTS; i++) {
            for (int j = i + 1; j < EXPERTS; j++) {
                if (scores[order[j]] > scores[order[i]]) {
                    int tmp = order[i];
                    order[i] = order[j];
                    order[j] = tmp;
                }
            }
        }
        for (int t = 0; t < TOP; t++) {
            ids[r * TOP + t] = order[t];
            routes[r * TOP + t] = expf(scores[order[t]] - scores[order[0]]);
            total += routes[r * TOP + t];
        }
        for (int t = 0; t < TOP; t++) {
            int e = ids[r * TOP + t];
            float gu[2 * F], middle[F], result[H];
            routes[r * TOP + t] /= total;
            printf("route row=%d expert=%d weight=%.9g\n",
                   r, e, routes[r * TOP + t]);
            linear(gate[e], input + r * H, gu, H, 2 * F);
            for (int i = 0; i < F; i++) {
                middle[i] = gu[i] / (1 + expf(-gu[i])) * gu[F + i];
            }
            linear(down[e], middle, result, F, H);
            for (int i = 0; i < H; i++) {
                expected[r * H + i] += routes[r * TOP + t] * result[i];
            }
        }
    }
    rk_npu_ctx *ctx = rk_npu_open(NULL);
    require(ctx != NULL, "open");
    rk_npu_iommu_domain *domain = rk_npu_iommu_domain_create(ctx, 0);
    require(domain != NULL, "domain");
    rk_npu_moe_w8_config cfg;
    rk_npu_moe_w8_config_init(&cfg, H, F, EXPERTS, 0, TOP, 32);
    cfg.npu_cores = cfg.cpu_threads = 1;
    rk_npu_moe_w8_weights *bank =
        rk_npu_moe_quant_weights_create(domain, &cfg.weights, experts);
    require(bank != NULL, "resident weights");
    if (!strcmp(mode, "streaming")) {
        size_t size = rk_npu_moe_quant_expert_blob_bytes(bank);
        void *blob = malloc(size);
        require(blob != NULL, "expert blob");
        for (int e = 0; e < EXPERTS; e++) {
            require(!rk_npu_moe_quant_export_expert(bank, e, blob, size),
                    "export expert");
            char path[4096];
            snprintf(path, sizeof(path), "%s/expert-%d.bin", directory, e);
            FILE *file = fopen(path, "wb");
            require(file != NULL, "expert file");
            require(fwrite(blob, 1, size, file) == size, "write expert");
            require(!fclose(file), "close expert");
        }
        rk_npu_moe_w8_weights_free(bank);
        cfg.weights.routed_experts = TOP;
        bank = rk_npu_moe_quant_slots_create(domain, &cfg.weights);
        require(bank != NULL, "streaming slots");
        require(import_expert(bank, directory, EXPERTS, 0, blob, size) != 0,
                "missing expert rejection");
        rk_npu_moe_w8_workspace *work =
            rk_npu_moe_quant_workspace_create(domain, &cfg);
        require(work != NULL, "workspace");
        for (int r = 0; r < ROWS; r++) {
            int32_t slots[TOP] = {0, 1};
            for (int t = 0; t < TOP; t++) {
                int e = ids[r * TOP + t];
                require(!import_expert(bank, directory, e, t, blob, size),
                        "load expert");
                printf("stream row=%d expert=%d slot=%d\n", r, e, t);
            }
            require(!rk_npu_moe_w8_run_f32(work, bank, 1, input + r * H,
                slots, routes + r * TOP, output + r * H, NULL), "stream run");
        }
        require(rk_npu_moe_quant_import_expert(bank, TOP, blob, size) != 0,
                "slot bounds");
        require(rk_npu_moe_quant_import_expert(bank, 0, blob, 32) != 0,
                "truncated expert");
        rk_npu_moe_w8_workspace_free(work);
        free(blob);
    } else {
        rk_npu_moe_w8_workspace *work =
            rk_npu_moe_quant_workspace_create(domain, &cfg);
        require(work != NULL, "workspace");
        require(!rk_npu_moe_w8_run_f32(work, bank, ROWS, input, ids,
                                      routes, output, NULL), "resident run");
        compare(output, expected);
        int saved = ids[0];
        ids[0] = EXPERTS;
        require(rk_npu_moe_w8_run_f32(work, bank, ROWS, input, ids,
                                     routes, output, NULL) != 0,
                "expert bounds");
        ids[0] = saved;
        require(!rk_npu_moe_w8_run_f32(work, bank, ROWS, input, ids,
                                      routes, output, NULL), "run after error");
        rk_npu_moe_w8_workspace_free(work);
    }
    compare(output, expected);
    rk_npu_moe_w8_weights_free(bank);
    rk_npu_iommu_domain_free(domain);
    rk_npu_close(ctx);
    char path[4096];
    snprintf(path, sizeof(path), "%s/checks.json", directory);
    FILE *checks = fopen(path, "w");
    require(checks != NULL, "checks file");
    fputs("{\"version\":1,\"sync_outputs\":true}\n", checks);
    require(!fclose(checks), "write checks");
    printf("MOE %s PASS\n", mode);
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (getpid() == 1) {
        mkdir("/proc", 0755);
        mkdir("/sys", 0755);
        mkdir("/dev", 0755);
        mkdir("/tmp", 0755);
        require(!mount("proc", "/proc", "proc", 0, NULL), "mount proc");
        require(!mount("sysfs", "/sys", "sysfs", 0, NULL), "mount sysfs");
        require(!mount("devtmpfs", "/dev", "devtmpfs", 0, NULL), "mount dev");
        run("/tmp", "resident");
        run("/tmp", "streaming");
        puts("MOE GUEST PASS");
        for (;;) {
            pause();
        }
    }
    if (argc != 3 || (strcmp(argv[2], "resident") &&
                      strcmp(argv[2], "streaming"))) {
        fprintf(stderr, "usage: %s OUTPUT_DIRECTORY resident|streaming\n",
                argv[0]);
        return 2;
    }
    run(argv[1], argv[2]);
    return 0;
}
