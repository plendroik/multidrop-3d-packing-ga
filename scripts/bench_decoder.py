"""Dekoder hız ve temel kalite ölçümü (BR1-BR7, 700 örnek).

Her örnekte: (a) hacme göre azalan sıralı tek çözümleme (GA'sız taban
çizgisi), (b) rastgele kromozomlarla ortalama çözümleme süresi.

Kullanım: python scripts/bench_decoder.py [--support 0.0] [--reps 20]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kutuga.br import load_br  # noqa: E402
from kutuga.decoder import decode  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--support", type=float, default=0.0)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    decode(load_br(1, 1), np.arange(112), np.zeros(112, int))  # derleme
    print(f"destek şartı: {args.support}")
    print("sınıf  kutu(ort)  hacim%(azalan hacim sırası)  süre ms (ort / en kötü)")
    all_t, all_u = [], []
    for c in range(1, 8):
        us, ts, ns = [], [], []
        for inst in load_br(c):
            order = np.argsort(-inst.dims.prod(1), kind="stable")
            us.append(decode(inst, order, np.zeros(inst.n, int), min_support=args.support).volume_util)
            ns.append(inst.n)
            for _ in range(args.reps):
                o, p = rng.permutation(inst.n), rng.integers(0, 6, inst.n)
                t0 = time.perf_counter()
                decode(inst, o, p, min_support=args.support)
                ts.append(time.perf_counter() - t0)
        all_t += ts
        all_u += us
        print(f"BR{c}   {np.mean(ns):8.1f}   {100 * np.mean(us):6.2f}"
              f"                      {1000 * np.mean(ts):6.2f} / {1000 * np.max(ts):6.2f}")
    print(f"TÜMÜ             {100 * np.mean(all_u):6.2f}                      "
          f"{1000 * np.mean(all_t):6.2f} / {1000 * np.max(all_t):6.2f}")


if __name__ == "__main__":
    main()
