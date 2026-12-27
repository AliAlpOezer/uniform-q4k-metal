// The header check against ggml's definition of the codes: every uniform header, each with one group changed, and random ones.
// build: clang++ -std=c++20 -O2 -I SPLASH_SOURCE/runtime header_test.cpp -o header_test
#include "ops/UniformQ4K.hpp"
#include <cstdio>
#include <random>
struct Header { uint32_t scales, mins, upper; };
// ggml's packing (quantize_row_q4_K): groups 0 to 3 whole in a byte, groups 4 to 7 split over the top bits and the upper word.
static Header pack(const uint32_t (&s)[8], const uint32_t (&m)[8]) {
  Header h{};
  for (int g = 0; g < 4; ++g) {
    h.scales |= (s[g] | (s[g + 4] >> 4) << 6) << 8 * g;
    h.mins |= (m[g] | (m[g + 4] >> 4) << 6) << 8 * g;
    h.upper |= ((s[g + 4] & 15) | (m[g + 4] & 15) << 4) << 8 * g;
  }
  return h;
}
static uint32_t scale(Header h, int g) { return g < 4 ? h.scales >> 8 * g & 63 : (h.scales >> 8 * (g - 4) >> 2 & 48) | (h.upper >> 8 * (g - 4) & 15); }
static uint32_t low(Header h, int g) { return g < 4 ? h.mins >> 8 * g & 63 : (h.mins >> 8 * (g - 4) >> 2 & 48) | (h.upper >> 8 * (g - 4) >> 4 & 15); }
static bool same(Header h) {
  for (int g = 1; g < 8; ++g) if (scale(h, g) != scale(h, 0) || low(h, g) != low(h, 0)) return false;
  return true;
}
int main() {
  uint64_t tested = 0, wrong = 0;
  const auto test = [&](Header h) { ++tested; wrong += splash::ops::oneScaleHeader(h.scales, h.mins, h.upper) != same(h); };
  for (uint32_t s = 0; s < 64; ++s) for (uint32_t m = 0; m < 64; ++m) {
    uint32_t ss[8], ms[8]; for (int g = 0; g < 8; ++g) ss[g] = s, ms[g] = m;
    test(pack(ss, ms));
    for (int g = 0; g < 8; ++g) for (uint32_t v = 0; v < 64; ++v) { ss[g] = v; test(pack(ss, ms)); ss[g] = s; ms[g] = v; test(pack(ss, ms)); ms[g] = m; }
  }
  std::mt19937 r(1); for (int i = 0; i < 50000000; ++i) test({r(), r(), r()});
  std::printf("%llu headers, %llu wrong answers\n", (unsigned long long)tested, (unsigned long long)wrong);
  return wrong != 0;
}
