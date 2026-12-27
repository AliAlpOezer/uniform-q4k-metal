"""Write overlay.metal: half_q4k.metal behind the Splash headers and kernels it builds on. Its first line names the kernels.
usage: make_overlay.py SPLASH_SOURCE OUT"""
import re, sys, pathlib
root = pathlib.Path(sys.argv[1])/'runtime'; seen = set()
def flat(p):
    out = []
    for l in p.read_text().split('\n'):
        m = re.match(r'\s*#\s*include\s+"([^"]+)"', l)
        if m:
            q = next((c for c in (root/m[1], p.parent/m[1]) if c.exists()), None)
            if q is None: raise SystemExit('missing ' + m[1])
            if q.resolve() not in seen: seen.add(q.resolve()); out.append(flat(q))
        elif l.strip() != '#pragma once': out.append(l)
    return '\n'.join(out)
def once(s, x, y):
    assert s.count(x) == 1, (s.count(x), x); return s.replace(x, y)
# Splash's fp32 register tile without its kernels, which take minutes to compile
s = flat(root/'metal/kernels/decode/linear_gguf_sgf.metal')
a = s.index('namespace gguf_sg {\n// fn(0)'); end = '} // namespace gguf_sg'; b = s.index(end, a) + len(end)
s = s[:s.index('#define GGUF_SGF_KERNEL(Name, F, L, EP, Out)')] + s[a:b]
s += '\n' + flat(root/'metal/kernels/common/rms_inverse.h')
# the attention's reduce with one more kind of table, and none of the attention's other kernels
p = flat(root/'metal/kernels/shared/paged_attention.metal')
p = once(p, 'constant constexpr uint SplashAttentionTable16F = 2;', '''constant constexpr uint SplashAttentionTable16F = 2;
constant constexpr uint SplashAttentionTable16H = 3;
// A span of a table of halves and its sums per 32 inputs.
inline void write_half_span(device half *table, device float *sums, uint width, uint span, uint row, uint lane, bfloat a, bfloat b) {
  const uint2 l = gguf_sg::klogical(2 * lane);
  const float scale = l.x & 1 ? 0.0625f : 1.0f;
  table[span * GGUF_TABLE16_SPAN_VALUES + gguf_sg::xt_offset(l.x, l.y, row)] = half(float(a) * scale);
  table[span * GGUF_TABLE16_SPAN_VALUES + gguf_sg::xt_offset(l.x, l.y + 1, row)] = half(float(b) * scale);
  float s = float(a) + float(b);
  s += simd_shuffle_xor(s, 1u);
  s += simd_shuffle_xor(s, 2u);
  s += simd_shuffle_xor(s, 4u);
  s += simd_shuffle_xor(s, 8u);
  if ((lane & 15) == 0) sums[table16_sums32_offset(width) + (span * 2 + lane / 16) * 8 + row] = s;
}''')
p = once(p, '      if constexpr (Table == SplashAttentionTable16F)', '''      if constexpr (Table == SplashAttentionTable16H)
        write_half_span(reinterpret_cast<device half *>(table) + output / 8 * Width * 8,
                        sums + output / 8 * table16_sums_per_tile(Width), Width, first / 64, output % 8, dimension % 32,
                        pairs[2 * dimension], pairs[2 * dimension + 1]);
      else if constexpr (Table == SplashAttentionTable16F)''')
for kind in ('PAGED', 'SGF'):
    p = once(p, f'SPLASH_ATTENTION_DENSE_GEOMETRIES({kind}_ATTENTION_SPLITS)', '')
p = re.sub(r'\n(PAGED|SGF)_ATTENTION_SPLIT\(attention_[^\n]*', '', p)
p = once(p, 'SPLASH_ATTENTION_DENSE_GEOMETRIES(PAGED_ATTENTION_REDUCES)', '''PAGED_ATTENTION_REDUCE_KERNEL(attention_reduce_kv2_g16_d128_table16h, 2, 16, 128, 0, SplashAttentionTable16H, true) // KERNEL
PAGED_ATTENTION_REDUCE_KERNEL(attention_reduce_kv2_g16_d128_w2047_table16h, 2, 16, 128, 2047, SplashAttentionTable16H, true) // KERNEL''')
s += '\n' + p + '\n' + (pathlib.Path(__file__).parent/'half_q4k.metal').read_text()
names = [re.search(r'\b(?:gguf|decode|norm|attention)_\w+', l)[0] for l in s.split('\n') if re.search(r'// KERNEL$', l)]
pathlib.Path(sys.argv[2]).write_text('// ' + ' '.join(names) + '\n' + s); print(len(names), 'kernels,', len(s), 'bytes')
