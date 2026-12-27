// Eight-row Q4_K kernels for Apple7/8 and tensors whose blocks hold one scale and one min code (uniform-q4k-metal).
// make_overlay.py puts this file behind Splash's own headers; names in its KERNEL lines are what the host may ask for.
//
// They read their inputs from a table of halves, which holds every bfloat of 2^-13 to 65504 exactly and is half the bytes
// of Splash's fp32 table. With Blocks the sums hold, from the start, one value per 256 inputs and then the power of two by
// which those inputs were divided to fit a half: 1 unless one of them reaches 2^15. The attention's writer sees 128 inputs
// at a time, so its table has Splash's sums per 32 inputs and no such factor: tools/bounds.py bounds its values.
namespace half_q4k {
using namespace gguf_sg;
typedef vec<half, 8> Inputs;
constant constexpr uint kColumns = 2, kRow = QUANT_TILE_ROWS;

template <bool Pair, bool Blocks, class Out>
__attribute__((always_inline)) inline void
rows(device const Inputs *table, device const float *sums, device uchar *w0, device uchar *m0, device uchar *w1,
     device uchar *m1, device Out *out, device coherent(device) float *partials, device atomic_uint *counters,
     const GgufDecodeParams p, uint2 tg, uint tid, uint sg, uint lane, threadgroup uint *arrival) {
  constexpr uint N = Pair ? 2 * kColumns : kColumns;
  device const float2 *block_sums = reinterpret_cast<device const float2 *>(sums);
  device const float2 *block_scales = block_sums + p.input_size / 256 * 4;
  device const float2 *group_sums = block_sums + table16_sums32_offset(p.input_size) / 2;
  const auto l = sgmatrix::lane_map(lane);
  const uint base = (tg.x * 4 + sg) * 8 * kColumns, c = l.fn / 2;
  const uint units = p.input_size / 256, splits = p.splits, stride = p.out_stride;
  const uint first = tg.y * units / splits, last = (tg.y + 1) * units / splits;
  uint code_at[N], meta_at[N];
  repeat<N>([&](uint t) {
    const uint column = base + l.fm + 8 * (Pair ? t / 2 : t), tile = column / kRow * units;
    code_at[t] = (tile * 8 * kRow + column % kRow) * 4 + c;
    meta_at[t] = tile * kRow + column % kRow;
  });
  float2 acc[N] = {};
  for (uint block = first; block < last; ++block) {
    // The block's scale and min, each times its one code.
    float2 dm[N], dot[N] = {}, total = 0.0f;
    repeat<N>([&](uint t) {
      const uint4 h = reinterpret_cast<device const uint4 *>(Pair && t % 2 ? m1 : m0)[meta_at[t] + block * kRow];
      dm[t] = float2(as_type<half2>(h.x)) * float2(0x1p48f, -0x1p24f);
      dm[t] *= float2(code_pair(h.y, 0)[0], code_pair(h.z, 0)[0]);
    });
    if (Blocks) total = block_sums[block * 4 + c];
#pragma clang loop unroll(disable)
    for (uint from = 0; from < 8; from += 2)
      repeat<2>([&](uint j) __attribute__((always_inline)) {
        const uint group = block * 8 + from + j;
        Inputs x = table[(group * 8 + l.fm) * 4 + c];
        uint w[N];
        repeat<N>([&](uint t) {
          w[t] = reinterpret_cast<device const uint *>(Pair && t % 2 ? w1 : w0)[code_at[t] + group * kRow * 4];
        });
        repeat<4>([&](uint f) __attribute__((always_inline)) {
          const half2 b = reinterpret_cast<thread const half2 *>(&x)[f];
          repeat<N>([&](uint t) { sgmatrix::mma_mixed(dot[t], nibble_subnormal(w[t], f), b); });
        });
        if (!Blocks) total += group_sums[group * 4 + c];
      });
    const float2 scale = Blocks ? block_scales[block * 4 + c] : 1.0f;
    repeat<N>([&](uint t) { acc[t] = fma(total, dm[t].y, fma(dot[t] * scale, dm[t].x, acc[t])); });
  }
  const uint column0 = p.out_offset + tg.x * 32 * kColumns;
  const auto store = [&](uint row, uint column, float v, float up) {
    device Out *o = out + ulong(row) * stride + column0 + column;
    if constexpr (Pair) *o = Out(float(bfloat(up)) * splash_silu(float(bfloat(v))));
    else *o = Out(v);
  };
  if (splits == 1) {
    repeat<2>([&](uint i) {
      repeat<kColumns>([&](uint t) {
        const uint column = (sg * kColumns + t) * 8 + l.fm;
        if constexpr (Pair) store(l.fn + i, column, acc[2 * t][i], acc[2 * t + 1][i]);
        else store(l.fn + i, column, acc[t][i], 0.0f);
      });
    });
    return;
  }
  const auto partial = [&](uint s, uint row, uint column, uint tensor) {
    return partials + ((tensor * splits + s) * 8 + row) * stride + column0 + column;
  };
  repeat<N>([&](uint t) {
    repeat<2>([&](uint i) {
      *partial(tg.y, l.fn + i, (sg * kColumns + (Pair ? t / 2 : t)) * 8 + l.fm, Pair ? t % 2 : 0) = acc[t][i];
    });
  });
  device atomic_uint *counter = counters + column0 / (32 * kColumns);
  if (!split_arrive_last(counter, splits, tid, arrival)) return;
  if constexpr (Pair) split_add<32 * kColumns, 8, GGUF_REGISTER_THREADS, 2>(splits, 8, tid, partial, store);
  else split_add<32 * kColumns, 8, GGUF_REGISTER_THREADS>(splits, 8, tid, partial, [&](uint row, uint column, float v) { store(row, column, v, 0.0f); });
  split_release(counter, tid);
}

// Four 64-input spans of row m, a lane holding inputs 2 lane and 2 lane + 1 of each, with the sum and scale of all 256.
inline void write_block(thread const vec<bfloat, 2> (&v)[4], device half *table, device float *sums, uint width, uint block, uint m, uint lane) {
#pragma clang fp reassociate(off)
  const uint2 l = klogical(2 * lane);
  float peak = 0.0f;
#pragma unroll
  for (uint j = 0; j < 4; ++j) peak = max(peak, max(abs(float(v[j].x)), abs(float(v[j].y))));
  peak = simd_max(peak);
  const float shrink = peak < 0x1p15f || !isfinite(peak) ? 1.0f : ldexp(1.0f, 14 - ilogb(peak));
  const float scale = (l.x & 1 ? 0.0625f : 1.0f) * shrink;
  const uint even = xt_offset(l.x, l.y, m), odd = xt_offset(l.x, l.y + 1, m);
  float2 halves[4];
#pragma unroll
  for (uint j = 0; j < 4; ++j) {
    const float a = float(v[j].x), b = float(v[j].y);
    device half *span = table + (block * 4 + j) * GGUF_TABLE16_SPAN_VALUES;
    span[even] = half(a * scale);
    span[odd] = half(b * scale);
    float s = a + b;
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    s += simd_shuffle_xor(s, 4u);
    s += simd_shuffle_xor(s, 8u);
    halves[j] = float2(simd_broadcast(s, 0), simd_broadcast(s, 16));
  }
  float total = 0.0f;
#pragma unroll
  for (uint j = 0; j < 4; ++j) { total += halves[j].x; total += halves[j].y; }
  if (lane == 0) {
    sums[block * 8 + m] = total;
    sums[width / 256 * 8 + block * 8 + m] = 1.0f / shrink;
  }
}

// Splash's rms_inverse_of_sums for as many simdgroups as the row has blocks of 256 inputs.
template <class Epsilon>
inline float inverse_rms(float sum, uint width, threadgroup float *reductions, uint tid, uint lane, uint sg) {
#pragma clang fp reassociate(off)
  sum = simd_sum(sum);
  if (lane == 0) reductions[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint i = 0; i < width / 256; ++i) total += reductions[i];
    reductions[0] = rsqrt(total / width + Epsilon::value);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return reductions[0];
}

struct Block {
  float2 v[4];
  template <class T> static Block load(device const T *row, uint first) {
    Block b;
#pragma unroll
    for (uint j = 0; j < 4; ++j) b.v[j] = float2(float(row[first + 64 * j]), float(row[first + 64 * j + 1]));
    return b;
  }
  float squares() const thread {
#pragma clang fp reassociate(off)
    float sum = 0.0f;
#pragma unroll
    for (uint j = 0; j < 4; ++j) sum += v[j].x * v[j].x + v[j].y * v[j].y;
    return sum;
  }
};

// v = x inverse weight, into the plain rows and the table.
inline void write_normed(thread const Block &x, float inverse, thread const Block &weight, device bfloat *row_out,
                         device half *table, device float *sums, uint width, uint first, uint row, uint lane, uint sg) {
#pragma clang fp reassociate(off)
  vec<bfloat, 2> v[4];
#pragma unroll
  for (uint j = 0; j < 4; ++j) {
    const float2 y = (x.v[j] * inverse) * weight.v[j];
    v[j] = vec<bfloat, 2>(bfloat(y.x), bfloat(y.y));
    row_out[first + 64 * j] = v[j].x;
    row_out[first + 64 * j + 1] = v[j].y;
  }
  write_block(v, table, sums, width, sg, row, lane);
}
} // namespace half_q4k

#define HALF_Q4K_THREADS uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
#define HALF_Q4K_PLAIN(Name, Blocks, Out) \
  kernel void Name(device const half_q4k::Inputs *table [[buffer(0)]], device const float *sums [[buffer(1)]], device uchar *w0 [[buffer(2)]], \
      device uchar *meta [[buffer(4)]], device Out *out [[buffer(5)]], device coherent(device) float *partials [[buffer(6)]], \
      device atomic_uint *counters [[buffer(7)]], constant GgufDecodeParams &p [[buffer(9)]], HALF_Q4K_THREADS) { \
    threadgroup uint arrival; \
    half_q4k::rows<false, Blocks>(table, sums, w0, meta, w0, meta, out, partials, counters, p, tg, tid, sg, lane, &arrival); \
  }
#define HALF_Q4K_GATE_UP(Name, Blocks) \
  kernel void Name(device const half_q4k::Inputs *table [[buffer(0)]], device const float *sums [[buffer(1)]], device uchar *g0 [[buffer(2)]], \
      device uchar *gm [[buffer(4)]], device uchar *u0 [[buffer(5)]], device uchar *um [[buffer(7)]], device bfloat *out [[buffer(8)]], \
      device coherent(device) float *partials [[buffer(9)]], device atomic_uint *counters [[buffer(10)]], \
      constant GgufDecodeParams &p [[buffer(11)]], HALF_Q4K_THREADS) { \
    threadgroup uint arrival; \
    half_q4k::rows<true, Blocks>(table, sums, g0, gm, u0, um, out, partials, counters, p, tg, tid, sg, lane, &arrival); \
  }
#define HALF_Q4K_FUSED(Name, Blocks) \
  kernel void Name(device const half_q4k::Inputs *table [[buffer(0)]], device const float *sums [[buffer(1)]], device uchar *w0a [[buffer(2)]], \
      device uchar *ma [[buffer(4)]], device uchar *w0b [[buffer(5)]], device uchar *mb [[buffer(7)]], device uchar *w0c [[buffer(8)]], \
      device uchar *mc [[buffer(10)]], device bfloat *out [[buffer(11)]], device coherent(device) float *partials [[buffer(12)]], \
      device atomic_uint *counters [[buffer(13)]], constant GgufDecodeFusedParams &p [[buffer(14)]], HALF_Q4K_THREADS) { \
    threadgroup uint arrival; \
    const uint t0 = p.cols[0] / GGUF_TILE_COLUMNS, t1 = t0 + p.cols[1] / GGUF_TILE_COLUMNS, s = tg.x < t0 ? 0 : tg.x < t1 ? 1 : 2; \
    device uchar *w0 = s == 0 ? w0a : s == 1 ? w0b : w0c, *meta = s == 0 ? ma : s == 1 ? mb : mc; \
    const GgufDecodeParams q{p.input_size, p.splits, p.out_stride, p.offset[s]}; \
    half_q4k::rows<false, Blocks>(table, sums, w0, meta, w0, meta, out, partials, counters, q, \
                                  uint2(tg.x - (s == 0 ? 0 : s == 1 ? t0 : t1), tg.y), tid, sg, lane, &arrival); \
  }
HALF_Q4K_PLAIN(gguf_decode_sgf_q4k_h8_a, true, bfloat)            // KERNEL
HALF_Q4K_PLAIN(gguf_decode_sgf_q4k_h8_a_f32, true, float)         // KERNEL
HALF_Q4K_GATE_UP(gguf_decode_sgf_q4k_h8_gu, true)                 // KERNEL
HALF_Q4K_FUSED(gguf_decode_sgf_q4k_h8_fused, true)                // KERNEL
HALF_Q4K_PLAIN(gguf_decode_sgf_q4k_h8g_a, false, bfloat)          // KERNEL
HALF_Q4K_PLAIN(gguf_decode_sgf_q4k_h8g_a_f32, false, float)       // KERNEL
HALF_Q4K_GATE_UP(gguf_decode_sgf_q4k_h8g_gu, false)               // KERNEL
HALF_Q4K_FUSED(gguf_decode_sgf_q4k_h8g_fused, false)              // KERNEL

// Plain rows into the table: a simdgroup a row's 256 inputs.
kernel void decode_linear_gguf_prepare_h( // KERNEL
    device const bfloat *input [[buffer(0)]], device half *table [[buffer(1)]], device float *sums [[buffer(2)]],
    constant uint &width [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint id = tg.x * 4 + sg, block = id / 8, row = id % 8;
  device const bfloat *x = input + ulong(row) * width + block * 256 + 2 * lane;
  vec<bfloat, 2> v[4];
  for (uint j = 0; j < 4; ++j) v[j] = vec<bfloat, 2>(x[64 * j], x[64 * j + 1]);
  half_q4k::write_block(v, table, sums, width, block, row, lane);
}

// The norms that write a table, a row a threadgroup and a simdgroup its 256 inputs, so that no value is read twice.
#define HALF_NORM_THREADS uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]
kernel void norm_rms_table16h_decode_f32_input_e5_f32( // KERNEL
    device const float *input [[buffer(0)]], device const float *weight [[buffer(1)]], device bfloat *output [[buffer(2)]],
    device half *table [[buffer(3)]], device float *sums [[buffer(4)]], constant uint &width [[buffer(5)]], HALF_NORM_THREADS) {
  using half_q4k::Block;
  threadgroup float reductions[32];
  const uint first = sg * 256 + 2 * lane;
  const Block x = Block::load(input + ulong(row) * width, first), w = Block::load(weight, first);
  const float inverse = half_q4k::inverse_rms<RmsEpsilonE5>(x.squares(), width, reductions, tid, lane, sg);
  half_q4k::write_normed(x, inverse, w, output + ulong(row) * width, table, sums, width, first, row, lane, sg);
}
kernel void norm_rms_residual_e8_rms_table16h_decode_e5_f32( // KERNEL
    device const bfloat *rows [[buffer(0)]], device const float *post [[buffer(1)]], device float *stream [[buffer(2)]],
    device const float *next [[buffer(3)]], device bfloat *output [[buffer(4)]], device half *table [[buffer(5)]],
    device float *sums [[buffer(6)]], constant uint &width [[buffer(7)]], HALF_NORM_THREADS) {
#pragma clang fp reassociate(off)
  using half_q4k::Block;
  threadgroup float reductions[64];
  device float *stream_row = stream + ulong(row) * width;
  const uint first = sg * 256 + 2 * lane;
  const Block x = Block::load(rows + ulong(row) * width, first), w = Block::load(post, first), n = Block::load(next, first);
  Block r = Block::load(stream_row, first);
  float inverse = half_q4k::inverse_rms<RmsEpsilonE8>(x.squares(), width, reductions, tid, lane, sg);
#pragma unroll
  for (uint j = 0; j < 4; ++j) {
    r.v[j] = r.v[j] + (x.v[j] * inverse) * w.v[j];
    stream_row[first + 64 * j] = r.v[j].x;
    stream_row[first + 64 * j + 1] = r.v[j].y;
  }
  inverse = half_q4k::inverse_rms<RmsEpsilonE5>(r.squares(), width, reductions + 32, tid, lane, sg);
  half_q4k::write_normed(r, inverse, n, output + ulong(row) * width, table, sums, width, first, row, lane, sg);
}
