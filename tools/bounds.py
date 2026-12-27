"""The largest value a Q4_K model's attention can hand to its output matrix, bounded from the weights: must stay below 65504,
the largest half. usage: bounds.py FILE

A value v = W (w * x / rms(x)) of a row x has |v_j| <= |W_j * w| sqrt(width) by Cauchy-Schwarz, as x / rms(x) has the length
sqrt(width). The attention averages values with weights that add up to 1, and its gate is below 1."""
import sys, struct, numpy as np
f = open(sys.argv[1], 'rb'); rd = lambda s: struct.unpack('<' + s, f.read(struct.calcsize('<' + s)))
def st(): return f.read(rd('Q')[0]).decode('utf8', 'replace')
S = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t == 8: return st()
    if t == 9:
        u, n = rd('IQ')
        if u in S: return np.frombuffer(f.read(n * struct.calcsize(S[u])), S[u])
        return [val(u) for _ in range(n)]
    return rd(S[t])[0]
assert f.read(4) == b'GGUF'; v, nt, nk = rd('IQQ'); kv = {}
for _ in range(nk): k = st(); kv[k] = val(rd('I')[0])
T = []
for _ in range(nt): n = st(); d = rd('I')[0]; dims = rd('Q'*d); t, o = rd('IQ'); T.append((n, dims, t, o))
al = kv.get('general.alignment', 32); base = (f.tell() + al - 1) // al * al
m = np.memmap(sys.argv[1], 'uint8', 'r'); byname = {n: (dims, t, base + o) for n, dims, t, o in T}
def load(n):
    dims, t, o = byname[n]; e = int(np.prod(dims))
    if t in (0, 1): return np.frombuffer(m[o:o + e * (4 - 2 * t)], ('<f4', '<f2')[t]).astype('f8').reshape(dims[::-1])
    assert t == 12, (n, t); b = np.asarray(m[o:o + e // 256 * 144]).reshape(-1, 144)
    d = np.frombuffer(b[:, :4].tobytes(), '<f2').astype('f8').reshape(-1, 2)
    s = np.concatenate([b[:, 4:8] & 63, (b[:, 4:8] >> 2 & 48) | (b[:, 12:16] & 15)], 1) * d[:, :1]
    l = np.concatenate([b[:, 8:12] & 63, (b[:, 8:12] >> 2 & 48) | (b[:, 12:16] >> 4)], 1) * d[:, 1:]
    q = b[:, 16:].reshape(-1, 4, 32); c = np.stack([q & 15, q >> 4], 2).reshape(-1, 8, 32)
    return (s[:, :, None] * c - l[:, :, None]).reshape(dims[::-1])
if len(sys.argv) > 2: print([(n, x[0], x[1]) for n, x in byname.items() if n.startswith('blk.0.') or not n.startswith('blk.')]); sys.exit()
worst = []
for i in range(sum(n.endswith('.attn_v.weight') for n in byname)):
    w = load(f'blk.{i}.attn_norm.weight').ravel(); v = load(f'blk.{i}.attn_v.weight')
    worst.append(np.sqrt(((v * w) ** 2).sum(1)).max() * np.sqrt(len(w)))
print(f'{len(worst)} layers, largest possible attention value {max(worst):.0f} (layer {int(np.argmax(worst))}), a half holds 65504: {"ok" if max(worst) < 65504 else "NOT SAFE"}')
sys.exit(max(worst) >= 65504)
