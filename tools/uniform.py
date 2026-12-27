
"""Does every Q4_K block of a GGUF hold one scale and one min code for its eight groups? usage: uniform.py FILE"""
import sys, struct, numpy as np
from collections import defaultdict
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
m = np.memmap(sys.argv[1], 'uint8', 'r'); cnt = defaultdict(lambda: [0, 0, 0]); bad = []
for n, dims, t, o in T:
    e = int(np.prod(dims)); c = cnt[t]; c[0] += 1; c[1] += e
    if t != 12: continue
    B = e // 256; b = m[base+o:base+o+B*144].reshape(B, 144)[:, 4:16]
    s = np.concatenate([b[:, :4] & 63, (b[:, :4] >> 2 & 48) | (b[:, 8:12] & 15)], 1); l = np.concatenate([b[:, 4:8] & 63, (b[:, 4:8] >> 2 & 48) | (b[:, 8:12] >> 4)], 1)
    x = int(((s != s[:, :1]).any(1) | (l != l[:, :1]).any(1)).sum()); c[2] += x
    if x: bad.append((n, x, B))
print({('Q4_K' if t == 12 else f'type {t}'): dict(tensors=c[0], weights=c[1], mixed_blocks=c[2]) for t, c in cnt.items()}); print('tensors with mixed blocks', bad[:5], len(bad))
