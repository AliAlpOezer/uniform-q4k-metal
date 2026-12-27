// Splash's eight-row Q4_K kernels against the ones of half_q4k.metal, on synthetic weights of one scale and one min a block:
// time with the table's preparation apart, error against an exact double-precision reference, and inputs too large for a half.
// build: clang++ -std=c++20 -O2 -fobjc-arc -I SPLASH_SOURCE/runtime kernel_test.mm -framework Metal -framework Foundation -o kernel_test
// run:   kernel_test splash.metallib overlay.metal [repetitions]
#include "metal/abi/QuantFormat.h"
#include "ops/UniformQ4K.hpp"
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
struct Params { uint32_t k, splits, stride, offset; };
static id<MTLDevice> dev; static id<MTLCommandQueue> queue; static id<MTLLibrary> stock, mine;
static id<MTLComputePipelineState> pipe(id<MTLLibrary> lib, const std::string &n) {
  NSError *e = nil; id<MTLFunction> f = [lib newFunctionWithName:@(n.c_str())];
  if (!f) { printf("no function %s\n", n.c_str()); exit(1); }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
  if (!p) { printf("pipeline %s: %s\n", n.c_str(), e.localizedDescription.UTF8String); exit(1); }
  return p;
}
static id<MTLBuffer> buf(size_t bytes) { return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]; }
static void prepare(id<MTLBuffer> in, id<MTLBuffer> table, id<MTLBuffer> sums, uint32_t k, bool half) {
  id<MTLCommandBuffer> c = [queue commandBuffer]; id<MTLComputeCommandEncoder> q = [c computeCommandEncoder];
  [q setComputePipelineState:half ? pipe(mine, "decode_linear_gguf_prepare_h") : pipe(stock, "decode_linear_gguf_prepare_f")];
  [q setBuffer:in offset:0 atIndex:0]; [q setBuffer:table offset:0 atIndex:1]; [q setBuffer:sums offset:0 atIndex:2]; [q setBytes:&k length:4 atIndex:3];
  [q dispatchThreadgroups:MTLSizeMake(k / (half ? 128 : 32), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; [q endEncoding]; [c commit]; [c waitUntilCompleted];
}
struct Weights { id<MTLBuffer> codes, meta; };
static Weights weights(uint32_t n, uint32_t k, uint32_t seed) {
  Weights w{buf(size_t(n) * k / 2), buf(size_t(n) * k / 256 * 16)}; std::mt19937_64 r(seed);
  auto *c = (uint64_t *)w.codes.contents; for (size_t i = 0; i < size_t(n) * k / 16; ++i) c[i] = r();
  auto *m = (uint32_t *)w.meta.contents; std::uniform_real_distribution<float> u(2e-5f, 9e-5f);
  for (size_t i = 0; i < size_t(n) * k / 256; ++i) {
    __fp16 d[2] = {(__fp16)u(r), (__fp16)u(r)}; memcpy(m + 4 * i, d, 4);
    const uint32_t s = 33 + r() % 31, l = 33 + r() % 31;  // one scale and one min code for all eight groups
    m[4 * i + 1] = (s | (s >> 4) << 6) * 0x01010101u; m[4 * i + 2] = (l | (l >> 4) << 6) * 0x01010101u;
    m[4 * i + 3] = ((s & 15) | (l & 15) << 4) * 0x01010101u;
  }
  return w;
}
int main(int argc, char **argv) { @autoreleasepool {
  dev = MTLCreateSystemDefaultDevice(); queue = [dev newCommandQueue]; NSError *e = nil;
  stock = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&e]; if (!stock) { printf("%s\n", e.description.UTF8String); return 1; }
  MTLCompileOptions *o = [MTLCompileOptions new]; o.languageVersion = MTLLanguageVersion4_0;
  NSDate *t0 = [NSDate date];
  mine = [dev newLibraryWithSource:[NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:nil] options:o error:&e];
  if (!mine) { printf("compile: %.3000s\n", e.localizedDescription.UTF8String); return 1; }
  printf("compiled at run time in %.1f s\n", -[t0 timeIntervalSinceNow]);
  const int reps = argc > 3 ? atoi(argv[3]) : 9;
  struct Shape { const char *name; uint32_t n, k; bool pair; } shapes[] = {{"ffn gate+up", 19968, 6656, true}, {"ffn down", 6656, 19968, false}, {"attention out", 6656, 4096, false}};
  for (auto s : shapes) {
    constexpr int kSets = 3; std::vector<Weights> a, b;
    for (int i = 0; i < kSets; ++i) { a.push_back(weights(s.n, s.k, 10 + i)); b.push_back(s.pair ? weights(s.n, s.k, 50 + i) : a.back()); }
    id<MTLBuffer> in = buf(8 * s.k * 2), table[2] = {buf(8 * s.k * 4), buf(8 * s.k * 2)}, sums[2] = {buf(s.k * 3 + 64), buf(s.k * 3 + 64)}, partials = buf(size_t(2) * 32 * 8 * s.n * 4), counters = buf(s.n);
    std::mt19937 r(1); std::normal_distribution<float> g(0, 1); auto *x = (uint16_t *)in.contents;
    for (uint32_t i = 0; i < 8 * s.k; ++i) { float f = g(r); uint32_t v; memcpy(&v, &f, 4); x[i] = v >> 16; }
    prepare(in, table[0], sums[0], s.k, false); prepare(in, table[1], sums[1], s.k, true);
    const char *kind = s.pair ? "gu" : "a";
    struct V { std::string name; id<MTLComputePipelineState> p; } vs[] = {{"stock", pipe(stock, std::string("gguf_decode_sgf_q4k_r8_") + kind)}, {"half", pipe(mine, std::string("gguf_decode_sgf_q4k_h8_") + kind)}};
    std::vector<id<MTLBuffer>> outs; for (int i = 0; i < 2; ++i) outs.push_back(buf(size_t(8) * s.n * 4));
    printf("%s  %u x %u\n", s.name, s.n, s.k);
    for (uint32_t splits : {1u, 2u, 4u, 8u}) {
      std::vector<double> ms[2];
      for (int rep = 0; rep < reps; ++rep) for (int v = 0; v < 2; ++v) {
        memset(counters.contents, 0, counters.length);
        id<MTLCommandBuffer> c = [queue commandBuffer]; id<MTLComputeCommandEncoder> q = [c computeCommandEncoder]; [q setComputePipelineState:vs[v].p];
        Params p{s.k, splits, s.n, 0}; const int passes = 2 * kSets;
        for (int i = 0; i < passes; ++i) {
          Weights &w = a[i % kSets], &u = b[i % kSets]; [q setBuffer:table[v] offset:0 atIndex:0]; [q setBuffer:sums[v] offset:0 atIndex:1]; [q setBuffer:w.codes offset:0 atIndex:2]; [q setBuffer:w.meta offset:0 atIndex:4];
          if (s.pair) { [q setBuffer:u.codes offset:0 atIndex:5]; [q setBuffer:u.meta offset:0 atIndex:7]; [q setBuffer:outs[v] offset:0 atIndex:8]; [q setBuffer:partials offset:0 atIndex:9]; [q setBuffer:counters offset:0 atIndex:10]; [q setBytes:&p length:16 atIndex:11]; }
          else { [q setBuffer:outs[v] offset:0 atIndex:5]; [q setBuffer:partials offset:0 atIndex:6]; [q setBuffer:counters offset:0 atIndex:7]; [q setBytes:&p length:16 atIndex:9]; }
          [q dispatchThreadgroups:MTLSizeMake(s.n / (s.pair && !v ? 32 : 64), splits, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [q endEncoding]; [c commit]; [c waitUntilCompleted]; if (c.error) { printf("%s\n", c.error.description.UTF8String); return 1; }
        ms[v].push_back((c.GPUEndTime - c.GPUStartTime) * 1000 / passes);
      }
      printf("  splits %u:", splits);
      for (int v = 0; v < 2; ++v) { std::sort(ms[v].begin(), ms[v].end()); printf("  %s %.3f ms", vs[v].name.c_str(), ms[v][reps / 2]); }
      printf("  | half/stock %.3f\n", ms[1][reps / 2] / ms[0][reps / 2]);
    }
    auto val = [&](id<MTLBuffer> q, size_t i) { uint32_t v = uint32_t(((uint16_t *)q.contents)[i]) << 16; float f; memcpy(&f, &v, 4); return f; };
    size_t same = 0, all = size_t(8) * s.n; double err = 0, mag = 0;
    for (size_t i = 0; i < all; ++i) { float y = val(outs[0], i), z = val(outs[1], i); same += y == z; err += double(y - z) * (y - z); mag += double(y) * y; }
    printf("  same bf16 result %.2f%%, relative rms difference %.1e\n", 100.0 * same / all, std::sqrt(err / mag));
  }

  // Accuracy, with the fp32 kernels. One-hot inputs read every weight's code back, which gives the exact weights.
  const uint32_t n = 640, k = 4096; Weights w = weights(n, k, 7); auto *m = (uint32_t *)w.meta.contents;
  // half per 32: the attention's table, with Splash's sums per 32 inputs.
  const char *names[3] = {"stock", "half, sums per 256", "half, sums per 32"};
  id<MTLComputePipelineState> ks[3] = {pipe(stock, "gguf_decode_sgf_q4k_r8_a_f32"), pipe(mine, "gguf_decode_sgf_q4k_h8_a_f32"), pipe(mine, "gguf_decode_sgf_q4k_h8g_a_f32")};
  id<MTLBuffer> in = buf(8 * k * 2), table[2] = {buf(8 * k * 4), buf(8 * k * 2)}, sums[2] = {buf(k * 4), buf(k * 4)}, partials = buf(64), counters = buf(n), out = buf(size_t(8) * n * 4);
  const auto run = [&](int v) {
    prepare(in, table[0], sums[0], k, false); prepare(in, table[1], sums[1], k, true);
    id<MTLCommandBuffer> c = [queue commandBuffer]; id<MTLComputeCommandEncoder> q = [c computeCommandEncoder]; Params p{k, 1, n, 0};
    [q setComputePipelineState:ks[v]]; [q setBuffer:table[v > 0] offset:0 atIndex:0]; [q setBuffer:sums[v == 1] offset:0 atIndex:1]; [q setBuffer:w.codes offset:0 atIndex:2]; [q setBuffer:w.meta offset:0 atIndex:4];
    [q setBuffer:out offset:0 atIndex:5]; [q setBuffer:partials offset:0 atIndex:6]; [q setBuffer:counters offset:0 atIndex:7]; [q setBytes:&p length:16 atIndex:9];
    [q dispatchThreadgroups:MTLSizeMake(n / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; [q endEncoding]; [c commit]; [c waitUntilCompleted];
    return (const float *)out.contents;
  };
  const auto header = [&](uint32_t col, uint32_t block) { return m + 4 * (size_t(col / QUANT_TILE_ROWS) * (k / 256) * QUANT_TILE_ROWS + col % QUANT_TILE_ROWS + block * QUANT_TILE_ROWS); };
  std::vector<double> W(size_t(n) * k); auto *x = (uint16_t *)in.contents; double off = 0;
  for (uint32_t i = 0; i < k; i += 8) {
    memset(x, 0, in.length); for (uint32_t r = 0; r < 8; ++r) x[r * k + i + r] = 0x3f80;
    const float *o1 = run(0);
    for (uint32_t r = 0; r < 8; ++r) for (uint32_t c = 0; c < n; ++c) {
      const uint32_t *h = header(c, (i + r) / 256); __fp16 d[2]; memcpy(d, h, 4);
      const double s = double(d[0]) * (h[1] & 63), l = double(d[1]) * (h[2] & 63), code = (o1[r * n + c] + l) / s;
      off = std::max(off, std::abs(code - std::round(code))); W[size_t(c) * k + i + r] = s * std::round(code) - l;
    }
  }
  printf("accuracy  %u x %u, codes read back within %.4f of an integer\n", n, k, off);
  std::mt19937 rng(3); std::normal_distribution<float> g(0, 1); const int sets = 40; bool good = true;
  // Usual activations, then ones of up to 1e9, past a half's 65504: those only the sums per 256 inputs have a factor for.
  for (const bool large : {false, true}) {
    double e2[3] = {}, worst[3] = {}, y2 = 0, peak = 0;
    for (int t = 0; t < sets; ++t) {
      for (uint32_t i = 0; i < 8 * k; ++i) { float f = g(rng) * std::exp(g(rng)) * (large ? std::exp2(float(i / 256 % 25)) : 1); peak = std::max(peak, double(std::abs(f))); uint32_t v; memcpy(&v, &f, 4); x[i] = v >> 16; }
      std::vector<double> y(size_t(8) * n);
      for (uint32_t r = 0; r < 8; ++r) { std::vector<double> xs(k); for (uint32_t i = 0; i < k; ++i) { uint32_t v = uint32_t(x[r * k + i]) << 16; float f; memcpy(&f, &v, 4); xs[i] = f; }
        for (uint32_t c = 0; c < n; ++c) { double a = 0; const double *wc = &W[size_t(c) * k]; for (uint32_t i = 0; i < k; ++i) a += wc[i] * xs[i]; y[r * n + c] = a; y2 += a * a; } }
      for (int v = 0; v < 3 - large; ++v) { const float *o1 = run(v); for (size_t i = 0; i < y.size(); ++i) { const double e = std::isfinite(o1[i]) ? o1[i] - y[i] : 1e30; e2[v] += e * e; worst[v] = std::max(worst[v], std::abs(e)); } }
    }
    const double scale = std::sqrt(y2 / (sets * 8.0 * n));
    printf("  inputs up to %.1e\n", peak);
    for (int v = 0; v < 3 - large; ++v) { printf("    %-18s rms error %.2e, largest %.2e of a typical result\n", names[v], std::sqrt(e2[v] / (sets * 8.0 * n)) / scale, worst[v] / scale); good &= worst[v] / scale < 1e-5; }
  }
  for (uint32_t i = 0; i < 8 * k; ++i) { float f = g(rng); uint32_t v; memcpy(&v, &f, 4); x[i] = v >> 16; }
  double scale = 0; { const float *o1 = run(0); for (uint32_t i = 0; i < 8 * n; ++i) scale += double(o1[i]) * o1[i]; scale = std::sqrt(scale / (8.0 * n)); }
  // One block with another scale in one group: the check must refuse the tensor, and the new kernel would be wrong on it.
  const bool before = splash::ops::oneScaleHeaders(w.meta.contents, w.meta.length); header(5, 3)[1] ^= 0x00001000u;
  const bool after = splash::ops::oneScaleHeaders(w.meta.contents, w.meta.length);
  std::vector<float> a(run(0), run(0) + 8 * n), b(run(1), run(1) + 8 * n); int wrong = 0; for (size_t i = 0; i < a.size(); ++i) wrong += std::abs(a[i] - b[i]) > 1e-4 * scale;
  printf("check     all blocks uniform: %s; one group changed: %s (the new kernel would give %d wrong results)\n", before ? "accepted" : "REFUSED", after ? "ACCEPTED" : "refused", wrong);
  return off > 0.01 || !before || after || !wrong || !good;
}}
