"""Round-trip tests for list_update_decoders.py. Run from the repository root: python -m experiments.test_list_update_decoders 360 540 16"""
import sys, time, numpy as np
from src import mtf_core as C
from src.list_update_decoders import timestamp_decode, transpose_decode, inverse_order
from src.entropy_coding import encode, decode

rng = np.random.default_rng(6111)
fail = 0
def check(name, enc, dec, s, a):
    global fail
    r = enc(s, a); back = dec(r, a)
    if not np.array_equal(back, s):
        fail += 1; print("FAIL", name, a, s[:20].tolist())

# 1) small random sequences, many alphabet sizes (incl. first-request cases)
for _ in range(2000):
    a = int(rng.integers(1, 40)); n = int(rng.integers(0, 200))
    s = rng.integers(0, a, n).astype(np.uint16)
    check("TS", C.timestamp_encode, timestamp_decode, s, a)
    check("TR", C.transpose_encode, transpose_decode, s, a)
# 2) run-heavy and full 16-bit alphabet
s = np.repeat(rng.integers(0, 65536, 200000), rng.integers(1, 8, 200000)).astype(np.uint16)
for name, e, d in (("TS", C.timestamp_encode, timestamp_decode), ("TR", C.transpose_encode, transpose_decode)):
    check(name + "-16bit-runs", e, d, s, 65536)
print("small/random/runs:", "all passed" if fail == 0 else f"{fail} failures")

# 3) full chain on a synthetic cube: linearise -> list update -> AC -> decode -> inverse LU -> inverse linearisation
H, W, Cn = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
y, x = np.mgrid[0:H, 0:W]
cube = np.clip((20000 + 15000*np.sin(x/97.0)*np.cos(y/61.0))[..., None]*rng.uniform(.3, 1.5, Cn)
               + rng.normal(0, 40, (H, W, Cn)), 0, 65535).astype(np.uint16)
order = C.hilbert3d_order(H, W, Cn)
lins = {"BSQ": (np.ascontiguousarray(cube.transpose(2, 0, 1)).reshape(-1), lambda q: q.reshape(Cn, H, W).transpose(1, 2, 0)),
        "BIP": (cube.reshape(-1).copy(), lambda q: q.reshape(H, W, Cn)),
        "3D Hilbert": (cube.reshape(-1)[order], lambda q: inverse_order(q, order, (H, W, Cn)))}
algs = {"Timestamp": (C.timestamp_encode, timestamp_decode), "Transpose": (C.transpose_encode, transpose_decode)}
for ln, (seq, inv) in lins.items():
    for an, (e, d) in algs.items():
        t = time.perf_counter(); r = e(seq, 65536); te = time.perf_counter() - t
        blob = encode(r)
        t = time.perf_counter(); rec = d(decode(blob), 65536); td = time.perf_counter() - t
        ok = np.array_equal(inv(rec), cube)
        fail += not ok
        print(f"{ln:10s} {an:9s} full-chain lossless={ok}  LU encode {te:.1f}s  LU decode {td:.1f}s")
sys.exit(1 if fail else 0)
