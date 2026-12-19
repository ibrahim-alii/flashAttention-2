#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <functional>
#ifdef _WIN32
  #include <direct.h>
#else
  #include <sys/stat.h>
#endif
#include "common.h"
#include "reference.h"
#include "attention.h"

#define SUITE_VERSION "v2"

#ifdef FA2_FP16_INPUTS
// Pack Q/K/V once for the FP16-input stages before timing attention.
__global__ void pack_fa2_inputs(const float* q, const float* k, const float* v,
                                __half* packed, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        packed[i] = __float2half_rn(q[i]);
        packed[n + i] = __float2half_rn(k[i]);
        packed[2 * n + i] = __float2half_rn(v[i]);
    }
}
#endif

struct DeviceBuffers {
    float *Q = nullptr, *K = nullptr, *V = nullptr, *O = nullptr;
    float *l = nullptr, *m = nullptr, *S = nullptr;
#ifdef FA2_FP16_INPUTS
    __half* packed = nullptr;

    void pack(size_t n) {
        pack_fa2_inputs<<<(n + 255) / 256, 256>>>(Q, K, V, packed, n);
        CUDA_CHECK(cudaGetLastError());
    }
#endif

    void alloc(const AttnShape& s, bool need_score, bool need_v1_state) {
        const size_t qkv = (size_t)s.qkv_elems() * sizeof(float);
        CUDA_CHECK(cudaMalloc(&Q, qkv)); CUDA_CHECK(cudaMalloc(&K, qkv));
        CUDA_CHECK(cudaMalloc(&V, qkv)); CUDA_CHECK(cudaMalloc(&O, qkv));
        if (need_v1_state) {
            const size_t lm = (size_t)s.lm_elems() * sizeof(float);
            CUDA_CHECK(cudaMalloc(&l, lm)); CUDA_CHECK(cudaMalloc(&m, lm));
        }
        if (need_score) CUDA_CHECK(cudaMalloc(&S, (size_t)s.score_elems() * sizeof(float)));
    }

    bool upload(const std::vector<float>& q, const std::vector<float>& k,
                const std::vector<float>& v, bool use_v2) {
#ifdef FA2_FP16_INPUTS
        if (use_v2) {
            for (const auto* tensor : {&q, &k, &v}) {
                for (float value : *tensor) {
                    if (!std::isfinite(value) || std::fabs(value) > 65504.0f) {
                        fprintf(stderr, "flash v2 fp16 inputs must be finite and within [-65504, 65504].\n");
                        return false;
                    }
                }
            }
        }
#endif
        const size_t bytes = q.size() * sizeof(float);
        CUDA_CHECK(cudaMemcpy(Q, q.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(K, k.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(V, v.data(), bytes, cudaMemcpyHostToDevice));
#ifdef FA2_FP16_INPUTS
        if (use_v2) {
            CUDA_CHECK(cudaMalloc(&packed, 3 * q.size() * sizeof(__half)));
            pack(q.size());
        }
#endif
        return true;
    }

    void free_all() {
#ifdef FA2_FP16_INPUTS
        if (packed) CUDA_CHECK(cudaFree(packed));
        packed = nullptr;
#endif
        if (Q) CUDA_CHECK(cudaFree(Q)); if (K) CUDA_CHECK(cudaFree(K));
        if (V) CUDA_CHECK(cudaFree(V)); if (O) CUDA_CHECK(cudaFree(O));
        if (l) CUDA_CHECK(cudaFree(l)); if (m) CUDA_CHECK(cudaFree(m));
        if (S) CUDA_CHECK(cudaFree(S));
        Q = K = V = O = l = m = S = nullptr;
    }
};

enum class Variant { all, naive, flash_v1, flash_v2 };

static const char* variant_name(Variant v) {
    switch (v) {
    case Variant::naive: return "naive";
    case Variant::flash_v1: return "flash_v1";
    case Variant::flash_v2: return "flash_v2";
    default: return "all";
    }
}

static bool parse_variant(const char* text, Variant* out) {
    if (!strcmp(text, "all")) *out = Variant::all;
    else if (!strcmp(text, "naive")) *out = Variant::naive;
    else if (!strcmp(text, "flash_v1")) *out = Variant::flash_v1;
    else if (!strcmp(text, "flash_v2")) *out = Variant::flash_v2;
    else return false;
    return true;
}

static bool enabled(Variant selected, Variant candidate) {
    return selected == Variant::all || selected == candidate;
}

static std::string read_command(const char* cmd, const char* fallback) {
#ifdef _WIN32
    FILE* f = _popen(cmd, "r");
#else
    FILE* f = popen(cmd, "r");
#endif
    if (!f) return fallback;
    char buffer[256] = {};
    const char* got = fgets(buffer, sizeof(buffer), f);
#ifdef _WIN32
    _pclose(f);
#else
    pclose(f);
#endif
    if (!got) return fallback;
    std::string value(buffer);
    while (!value.empty() && (value.back() == '\n' || value.back() == '\r')) value.pop_back();
    return value.empty() ? fallback : value;
}

struct RunEnv { std::string gpu, cuda, git_commit; };

static RunEnv probe_env(const cudaDeviceProp& prop) {
    RunEnv env;
    env.gpu = prop.name;
    int runtime = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    char version[32];
    snprintf(version, sizeof(version), "%d.%d", runtime / 1000, (runtime % 1000) / 10);
    env.cuda = version;
#ifdef _WIN32
    const char* redirect = "2>nul";
#else
    const char* redirect = "2>/dev/null";
#endif
    const std::string git_head = std::string("git rev-parse --short HEAD ") + redirect;
    const std::string git_status = std::string("git status --porcelain ") + redirect;
    env.git_commit = read_command(git_head.c_str(), "unknown");
    if (!read_command(git_status.c_str(), "").empty() && env.git_commit != "unknown")
        env.git_commit += "-dirty";
    return env;
}

static bool read_binary(const std::string& path, float* dst, size_t bytes) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    const bool ok = fread(dst, 1, bytes, f) == bytes && fgetc(f) == EOF;
    fclose(f);
    return ok;
}

static bool write_binary(const char* path, const float* src, size_t bytes) {
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    const bool ok = fwrite(src, 1, bytes, f) == bytes;
    fclose(f);
    return ok;
}

struct BenchVariant {
    Variant variant;
    std::function<void()> launch;
    TimeStats stats;
    double checksum = 0.0;
};

struct BenchOptions {
    int iters = 50;
    int warmup_iters = 20;
    Variant selected = Variant::all;
    const char* csv_path = nullptr;
    const char* label = "unlabeled";
    const char* input_dir = nullptr;
};

static bool run_one(Variant variant, DeviceBuffers& buf, const AttnShape& s) {
    if (variant == Variant::naive)
        launch_naive_attention(buf.Q, buf.K, buf.V, buf.O, buf.S, s);
    else if (variant == Variant::flash_v1)
        launch_flash_attention_v1(buf.Q, buf.K, buf.V, buf.O, buf.l, buf.m, s);
    else if (variant == Variant::flash_v2) {
        if (!flash_v2_supported(s.d)) return false;
#ifdef FA2_FP16_INPUTS
        const size_t n = static_cast<size_t>(s.qkv_elems());
        launch_flash_attention_v2(buf.packed, buf.packed + n, buf.packed + 2 * n, buf.O, s);
#else
        launch_flash_attention_v2(buf.Q, buf.K, buf.V, buf.O, s);
#endif
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool run_correctness(const AttnShape& s, Variant selected) {
    printf("  shape B=%d H=%d N=%d d=%d causal=%d\n", s.B, s.H, s.N, s.d, (int)s.causal);
    const long long n = s.qkv_elems();
    const size_t bytes = (size_t)n * sizeof(float);
    std::vector<float> q(n), k(n), v(n), reference(n), output(n);
    fill_random(q.data(), n, 1u); fill_random(k.data(), n, 2u); fill_random(v.data(), n, 3u);
    attention_reference(q.data(), k.data(), v.data(), reference.data(), s);
    const bool use_naive = enabled(selected, Variant::naive);
    const bool use_v1 = enabled(selected, Variant::flash_v1);
    DeviceBuffers buf;
    buf.alloc(s, use_naive, use_v1);
    if (!buf.upload(q, k, v, enabled(selected, Variant::flash_v2) && flash_v2_supported(s.d))) {
        buf.free_all();
        return false;
    }
#ifdef FA2_FP16_INPUTS
    std::vector<float> rounded_reference;
    if (buf.packed) {
        for (auto* tensor : {&q, &k, &v}) {
            for (float& value : *tensor) value = __half2float(__float2half_rn(value));
        }
        rounded_reference.resize(n);
        attention_reference(q.data(), k.data(), v.data(), rounded_reference.data(), s);
    }
#endif
    bool ok = true;
    const Variant variants[] = {Variant::naive, Variant::flash_v1, Variant::flash_v2};
    for (Variant variant : variants) {
        if (!enabled(selected, variant)) continue;
        if (variant == Variant::flash_v2 && !flash_v2_supported(s.d)) {
            printf("    flash_v2 skipped: d=%d is unsupported\n", s.d);
            continue;
        }
        run_one(variant, buf, s);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(output.data(), buf.O, bytes, cudaMemcpyDeviceToHost));
        const float* expected = reference.data();
#ifdef FA2_FP16_INPUTS
        if (variant == Variant::flash_v2) {
            expected = rounded_reference.data();
            printf("    fp16 input rounding vs original fp32: max_abs=%.3e\n",
                   compare(output.data(), reference.data(), n).max_abs);
        }
#endif
        double atol = 1e-4;
#ifdef FA2_TENSOR_CORES
        if (variant == Variant::flash_v2) atol = 5e-4;
#endif
        const MaxError error = compare(output.data(), expected, n, atol);
        printf("    %-8s vs cpu-ref : max_abs=%.3e max_rel=%.3e  %s\n",
               variant_name(variant), error.max_abs, error.max_rel, error.bad ? "FAIL" : "ok");
        ok &= error.bad == 0;
    }
    buf.free_all();
    return ok;
}

static void ensure_parent_dir(const char* path) {
    std::string text(path);
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '/' && text[i] != '\\') continue;
        const std::string dir = text.substr(0, i);
        if (dir.empty()) continue;
#ifdef _WIN32
        _mkdir(dir.c_str());
#else
        mkdir(dir.c_str(), 0755);
#endif
    }
}

#define CSV_HEADER "kernel,B,H,N,d,causal,dtype,warmup_iters,benchmark_iters," \
                   "median_ms,min_ms,p90_ms,gflops,max_abs_error,max_rel_error," \
                   "checksum,gpu,cuda_version,git_commit,label"

static bool csv_header_matches(const char* path, bool* exists) {
    FILE* f = fopen(path, "r");
    *exists = f != nullptr;
    if (!f) return true;
    char line[1024] = {};
    const char* got = fgets(line, sizeof(line), f);
    fclose(f);
    if (!got) return true;
    std::string header(line);
    while (!header.empty() && (header.back() == '\n' || header.back() == '\r')) header.pop_back();
    return header == CSV_HEADER;
}

static bool append_csv_row(const BenchOptions& opt, const RunEnv& env,
                           const AttnShape& s, const BenchVariant& variant) {
    if (!opt.csv_path) return true;
    bool exists = false;
    if (!csv_header_matches(opt.csv_path, &exists)) {
        fprintf(stderr, "error: %s has an older schema; move it aside and re-baseline\n", opt.csv_path);
        return false;
    }
    if (!exists) ensure_parent_dir(opt.csv_path);
    FILE* f = fopen(opt.csv_path, "a");
    if (!f) return false;
    if (!exists) fprintf(f, "%s\n", CSV_HEADER);
    const double gflops = s.flops() / 1e9 / (variant.stats.median_ms / 1000.0);
    const char* dtype = "fp32";
#if defined(FA2_TENSOR_CORES)
    if (variant.variant == Variant::flash_v2) dtype = "fp16_tensor_fp32_accum";
#elif defined(FA2_FP16_INPUTS)
    if (variant.variant == Variant::flash_v2) dtype = "fp16_inputs_fp32_math";
#endif
    fprintf(f, "%s,%d,%d,%d,%d,%d,%s,%d,%d,%.5f,%.5f,%.5f,%.2f,NA,NA,%.6e,\"%s\",%s,%s,%s\n",
            variant_name(variant.variant), s.B, s.H, s.N, s.d, (int)s.causal, dtype,
            opt.warmup_iters, opt.iters, variant.stats.median_ms, variant.stats.min_ms,
            variant.stats.p90_ms, gflops, variant.checksum, env.gpu.c_str(), env.cuda.c_str(),
            env.git_commit.c_str(), opt.label);
    fclose(f);
    return true;
}

static bool run_benchmark(const AttnShape& s, const BenchOptions& opt, const RunEnv& env) {
    const bool use_naive = enabled(opt.selected, Variant::naive);
    const bool use_v1 = enabled(opt.selected, Variant::flash_v1);
    const bool use_v2 = enabled(opt.selected, Variant::flash_v2) && flash_v2_supported(s.d);
    if (enabled(opt.selected, Variant::flash_v2) && !flash_v2_supported(s.d)) {
        fprintf(stderr, "flash_v2 does not support d=%d\n", s.d);
        return false;
    }
    const long long n = s.qkv_elems();
    const size_t bytes = (size_t)n * sizeof(float);
    std::vector<float> q(n), k(n), v(n), output(n);
    if (opt.input_dir) {
        const std::string root(opt.input_dir);
        if (!read_binary(root + "/Q.bin", q.data(), bytes) ||
            !read_binary(root + "/K.bin", k.data(), bytes) ||
            !read_binary(root + "/V.bin", v.data(), bytes)) {
            fprintf(stderr, "could not read benchmark Q.bin, K.bin, and V.bin from %s\n", opt.input_dir);
            return false;
        }
    } else {
        fill_random(q.data(), n, 11u); fill_random(k.data(), n, 22u); fill_random(v.data(), n, 33u);
    }
    DeviceBuffers buf;
    buf.alloc(s, use_naive, use_v1);
    if (!buf.upload(q, k, v, use_v2)) {
        buf.free_all();
        return false;
    }
    std::vector<BenchVariant> variants;
    if (use_naive) variants.push_back({Variant::naive, [&] { run_one(Variant::naive, buf, s); }});
    if (use_v1) variants.push_back({Variant::flash_v1, [&] { run_one(Variant::flash_v1, buf, s); }});
    if (use_v2) variants.push_back({Variant::flash_v2, [&] { run_one(Variant::flash_v2, buf, s); }});
    for (int warmup = 0; warmup < opt.warmup_iters; ++warmup) {
        for (size_t i = 0; i < variants.size(); ++i) variants[(warmup + i) % variants.size()].launch();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    std::vector<std::vector<float>> samples(variants.size());
    for (auto& values : samples) values.reserve(opt.iters);
    GpuTimer timer;
    for (int iteration = 0; iteration < opt.iters; ++iteration) {
        for (size_t i = 0; i < variants.size(); ++i) {
            const size_t index = (iteration + i) % variants.size();
            timer.start(); variants[index].launch(); samples[index].push_back(timer.stop());
        }
    }
    for (size_t i = 0; i < variants.size(); ++i) variants[i].stats = summarize(samples[i]);
    bool csv_ok = true;
    for (auto& variant : variants) {
        variant.launch(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(output.data(), buf.O, bytes, cudaMemcpyDeviceToHost));
        variant.checksum = checksum_of(output.data(), n);
        const double gflops = s.flops() / 1e9 / (variant.stats.median_ms / 1000.0);
        printf("  %-8s %8.3f ms  %8.2f GFLOP/s  (min %.3f p90 %.3f)\n",
               variant_name(variant.variant), variant.stats.median_ms, gflops,
               variant.stats.min_ms, variant.stats.p90_ms);
        csv_ok &= append_csv_row(opt, env, s, variant);
    }
#ifdef FA2_FP16_INPUTS
    if (use_v2) {
        for (int i = 0; i < opt.warmup_iters; ++i) buf.pack(n);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> conversion;
        conversion.reserve(opt.iters);
        for (int i = 0; i < opt.iters; ++i) {
            timer.start();
            buf.pack(n);
            conversion.push_back(timer.stop());
        }
        printf("  fp32 to fp16 qkv conversion: %.5f ms median (device only)\n", summarize(conversion).median_ms);
    }
#endif
    buf.free_all();
    return csv_ok;
}

struct SuiteEntry { AttnShape shape; int iters; int warmup; };
static const SuiteEntry kSuite[] = {
    {{4, 8,  512,  64, false}, 100, 30}, {{4, 8,  512,  64, true }, 100, 30},
    {{4, 8, 1024,  64, false},  50, 20},
    {{4, 8, 2048,  64, false},  20, 10}, {{4, 8, 4096,  64, false}, 10, 5},
    {{4, 8, 2048,  64, true },  20, 10}, {{4, 8, 1024, 128, false}, 20, 10},
};

static void usage(const char* prog) {
    printf("usage: %s [options]\n"
           "  --variant all|naive|flash_v1|flash_v2\n"
           "  --B N --H N --N N --d N [--causal]\n"
           "  --iters N --warmup N [--suite] [--check-only] [--no-check]\n"
           "  --csv PATH --label NAME\n"
           "  --input-dir DIR --output PATH --run-only\n", prog);
}

int main(int argc, char** argv) {
    AttnShape shape{4, 8, 1024, 64, false};
    BenchOptions options;
    bool check_only = false, skip_check = false, suite_mode = false, custom_shape = false, run_only = false;
    const char* input_dir = nullptr;
    const char* output_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--B") && i + 1 < argc) { shape.B = atoi(argv[++i]); custom_shape = true; }
        else if (!strcmp(argv[i], "--H") && i + 1 < argc) { shape.H = atoi(argv[++i]); custom_shape = true; }
        else if (!strcmp(argv[i], "--N") && i + 1 < argc) { shape.N = atoi(argv[++i]); custom_shape = true; }
        else if (!strcmp(argv[i], "--d") && i + 1 < argc) { shape.d = atoi(argv[++i]); custom_shape = true; }
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) options.iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) options.warmup_iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--variant") && i + 1 < argc) {
            if (!parse_variant(argv[++i], &options.selected)) { usage(argv[0]); return 1; }
        }
        else if (!strcmp(argv[i], "--causal")) { shape.causal = true; custom_shape = true; }
        else if (!strcmp(argv[i], "--check-only")) check_only = true;
        else if (!strcmp(argv[i], "--no-check")) skip_check = true;
        else if (!strcmp(argv[i], "--suite")) suite_mode = true;
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) options.csv_path = argv[++i];
        else if (!strcmp(argv[i], "--label") && i + 1 < argc) options.label = argv[++i];
        else if (!strcmp(argv[i], "--input-dir") && i + 1 < argc) input_dir = argv[++i];
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) output_path = argv[++i];
        else if (!strcmp(argv[i], "--run-only")) run_only = true;
        else { usage(argv[0]); return 1; }
    }
    if (shape.B < 1 || shape.H < 1 || shape.N < 1 || shape.d < 1 || options.iters < 1 || options.warmup_iters < 0) {
        fprintf(stderr, "all dimensions and --iters must be positive; --warmup must be non-negative\n");
        return 1;
    }
    if (input_dir && suite_mode) {
        fprintf(stderr, "--input-dir requires a single shape, not --suite\n");
        return 1;
    }
    options.input_dir = input_dir;
    if (run_only) {
        if (!input_dir || !output_path || options.selected == Variant::all) {
            fprintf(stderr, "--run-only requires --input-dir, --output, and one --variant\n"); return 1;
        }
        if (options.selected == Variant::flash_v2 && !flash_v2_supported(shape.d)) {
            fprintf(stderr, "flash_v2 does not support d=%d\n", shape.d); return 1;
        }
        const long long n = shape.qkv_elems();
        const size_t bytes = (size_t)n * sizeof(float);
        std::vector<float> q(n), k(n), v(n), output(n);
        const std::string root(input_dir);
        if (!read_binary(root + "/Q.bin", q.data(), bytes) || !read_binary(root + "/K.bin", k.data(), bytes) ||
            !read_binary(root + "/V.bin", v.data(), bytes)) {
            fprintf(stderr, "could not read Q.bin, K.bin, and V.bin from %s\n", input_dir); return 1;
        }
        DeviceBuffers buf;
        buf.alloc(shape, options.selected == Variant::naive, options.selected == Variant::flash_v1);
        if (!buf.upload(q, k, v, options.selected == Variant::flash_v2)) {
            buf.free_all();
            return 1;
        }
        if (!run_one(options.selected, buf, shape)) { buf.free_all(); return 1; }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(output.data(), buf.O, bytes, cudaMemcpyDeviceToHost));
        buf.free_all();
        return write_binary(output_path, output.data(), bytes) ? 0 : 1;
    }
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    const RunEnv env = probe_env(prop);
    printf("device: %s  sm_%d%d  CUDA %s  git %s\n", prop.name, prop.major, prop.minor,
           env.cuda.c_str(), env.git_commit.c_str());
    printf("fa2 stage: %s\n", FA2_STAGE);
    bool ok = true;
    if (!skip_check) {
        const TimeStats stats = summarize({10, 1, 9, 2, 8, 3, 7, 4, 6, 5});
        if (stats.min_ms != 1.0f || stats.median_ms != 5.5f || stats.p90_ms != 9.0f ||
            summarize({3}).p90_ms != 3.0f) {
            fprintf(stderr, "timing statistics self-check failed\n");
            return 1;
        }
        ok &= run_correctness({2, 3, 132, 64, false}, options.selected);
        ok &= run_correctness({2, 3, 132, 64, true}, options.selected);
        ok &= run_correctness({1, 2, 17, 32, true}, options.selected);
        ok &= run_correctness({1, 2, 96, 128, false}, options.selected);
        if (custom_shape && !suite_mode) {
            ok &= run_correctness({1, 1, shape.N, shape.d, shape.causal}, options.selected);
            if (shape.B != 1 || shape.H != 1)
                ok &= run_correctness({shape.B, shape.H, std::min(shape.N, 33), shape.d, shape.causal}, options.selected);
        }
    }
    if (!ok || check_only) return ok ? 0 : 1;
    if (suite_mode) {
        bool bench_ok = true;
        for (const SuiteEntry& entry : kSuite) {
            BenchOptions suite_options = options;
            suite_options.iters = entry.iters; suite_options.warmup_iters = entry.warmup;
            bench_ok &= run_benchmark(entry.shape, suite_options, env);
        }
        return bench_ok ? 0 : 1;
    }
    return run_benchmark(shape, options, env) ? 0 : 1;
}
