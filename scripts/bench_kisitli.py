"""Sentetik kısıtlı BR örneklerinde (5 durak, ağırlık, kırılganlık, yük taşıma) hız ölçümü."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kutuga.br import load_br  # noqa: E402
from kutuga.constraints import add_synthetic_constraints  # noqa: E402
from kutuga.decoder import decode  # noqa: E402

rng = np.random.default_rng(0)
for strict in (False, True):
    ts = []
    for c in range(1, 8):
        for i in range(1, 101, 10):
            inst = add_synthetic_constraints(load_br(c, i), seed=i)
            for _ in range(5):
                o, p = rng.permutation(inst.n), rng.integers(0, 6, inst.n)
                t0 = time.perf_counter()
                decode(inst, o, p, strict=strict, min_support=0.8)
                ts.append(time.perf_counter() - t0)
    print(f"{'katı' if strict else 'yumuşak'} kip, destek 0,8: ort {1000*np.mean(ts[5:]):.2f} ms, en kötü {1000*max(ts[5:]):.1f} ms")
