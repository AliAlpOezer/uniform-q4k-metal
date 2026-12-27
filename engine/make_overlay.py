"""Write overlay.metal: Splash's eight-row Q4_K kernel source with a variant for blocks of one scale and one min.
usage: make_overlay.py SPLASH_SOURCE OUT"""
import re, sys, pathlib
root = pathlib.Path(sys.argv[1])/'runtime'; seen = set()
def inc(p):
    out = []
    for l in p.read_text().split('\n'):
        m = re.match(r'\s*#\s*include\s+"([^"]+)"', l)
        if m:
            q = next((c for c in (root/m[1], p.parent/m[1]) if c.exists()), None)
            if q is None: raise SystemExit('missing ' + m[1])
            if q.resolve() not in seen: seen.add(q.resolve()); out.append(inc(q))
        elif l.strip() != '#pragma once': out.append(l)
    return '\n'.join(out)
s = inc(root/'metal/kernels/decode/linear_gguf_sgf.metal')
a = s.index('template <bool Pair, class Out>\n__attribute__((always_inline)) inline void\neight_rows('); b = s.index('} // namespace gguf_sg', a)
u = s[a:b].replace('eight_rows(', 'uniform_rows(')
def sub(x, y):
    global u
    assert u.count(x) == 1, (u.count(x), x); u = u.replace(x, y)
# one scale and one min a header: the dots of its eight groups add up unscaled, then take both once
sub('uint scale[N][2], low[N][2];', 'float2 dot[N] = {}, total = 0.0f;')
i = u.index('      scale[t][0] = h.y;'); j = u.index('    });', i)
u = u[:i] + '      dm[t] *= float2(code_pair(h.y, 0)[0], code_pair(h.z, 0)[0]);\n' + u[j:]
sub('        float2 dot[N] = {};\n', '')
i = u.index('        const float2 sum = s32[group * 4 + c];'); j = u.index('      });\n      const bool high', i)
u = u[:i] + '        total += s32[group * 4 + c];\n' + u[j:]
i = u.index('      const bool high'); j = u.index('    }\n  }\n  const uint column0', i)
u = u[:i] + '    }\n    repeat<N>([&](uint t) { acc[t] = fma(total, dm[t].y, fma(dot[t], dm[t].x, acc[t])); });\n  }\n  const uint column0' + u[j+len('    }\n  }\n  const uint column0'):]
s = s[:b] + u + s[b:]
# instances beside the stock ones
i = s.index('#define GGUF_SGF_EIGHT_ROWS(Name, Out)'); j = s.index('GGUF_SGF_EIGHT_ROWS(gguf_decode_sgf_q4k_r8_a, bfloat)')
k = s.index('#undef GGUF_SGF_EIGHT_ROWS_GATE_UP', j)
macros, inst = s[i:j], s[j:k]
s = s[:k] + (macros + inst).replace('EIGHT_ROWS', 'EIGHT_ROWS_U').replace('eight_rows<', 'uniform_rows<').replace('q4k_r8_', 'q4k_u8_') + s[k:]
# only the kernels under test: drop the per-format instances, which take minutes to compile
s = s.replace('QUANT_REGISTER_FORMATS(GGUF_SGF_FORMAT)', '').replace('QUANT_REGISTER_FORMATS(GGUF_SGF_FUSED)', '')
pathlib.Path(sys.argv[2]).write_text(s); print(len(s), 'bytes')
