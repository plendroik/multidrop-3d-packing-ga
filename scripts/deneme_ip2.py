"""İP 2 ön denemesi: Hedef 2 eşikleri ve dört yapılandırmanın ilk karşılaştırması.

A) Kısıtsız ayar kümesi (14 örnek), standart GA, 5.000 değerlendirme, destek şartı yok.
B) Sentetik kısıtlı ayar kümesi (14 örnek x 5 tohum), dört yapılandırma, destek 0,8.

Bu bir ön denemedir; asıl deney tasarımı (30 tekrar, test kümesi, istatistik) İP 4'te.
Kullanım: python scripts/deneme_ip2.py [--evals 5000] [--tekrar 5] [--isci 30]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kutuga.br import load_br  # noqa: E402
from kutuga.constraints import add_synthetic_constraints  # noqa: E402
from kutuga.ga import YAPILANDIRMALAR, GAConfig, run_ga  # noqa: E402
from kutuga.sets import AYAR  # noqa: E402


def is_(args):
    kume, cls, idx, ad, tohum, evals, ms = args
    inst = load_br(cls, idx)
    if kume == "B":
        inst = add_synthetic_constraints(inst, seed=idx)
    r = run_ga(inst, GAConfig.of(ad, max_evals=evals, seed=tohum, min_support=ms))
    return dict(kume=kume, ornek=f"BR{cls}-{idx}", ad=ad, tohum=tohum, hacim=r.volume_util,
                uygunluk=r.fitness, sure=r.seconds, en_iyi_deg=r.best_eval,
                yerlesmeyen=int((~r.final.placed).sum()), n=inst.n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", type=int, default=5000)
    ap.add_argument("--tekrar", type=int, default=5)
    ap.add_argument("--isci", type=int, default=30)
    a = ap.parse_args()
    isler = [("A", c, i, "standart", 0, a.evals, 0.0) for c, i in AYAR]
    isler += [("B", c, i, ad, t, a.evals, 0.8) for c, i in AYAR for ad in YAPILANDIRMALAR
              for t in range(a.tekrar)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.isci) as ex:
        sonuc = list(ex.map(is_, isler, chunksize=1))
    out = ROOT / "sonuclar"
    out.mkdir(exist_ok=True)
    (out / "deneme_ip2.json").write_text(json.dumps(sonuc, indent=1, ensure_ascii=False), encoding="utf-8")
    A = [s for s in sonuc if s["kume"] == "A"]
    print(f"toplam süre {time.perf_counter() - t0:.0f} s, {len(sonuc)} çalıştırma")
    print(f"A) kısıtsız ayar kümesi, standart GA: ort. hacim %{100 * np.mean([s['hacim'] for s in A]):.2f}"
          f" (en düşük %{100 * min(s['hacim'] for s in A):.2f}), ort. süre {np.mean([s['sure'] for s in A]):.1f} s"
          f" (en uzun {max(s['sure'] for s in A):.1f} s)")
    print("B) kısıtlı ayar kümesi (destek 0,8), nihai ihlalsiz plan:")
    for ad in YAPILANDIRMALAR:
        B = [s for s in sonuc if s["kume"] == "B" and s["ad"] == ad]
        h = np.array([s["hacim"] for s in B])
        uygun = np.mean([s["uygunluk"] >= 0 for s in B])
        print(f"   {ad:9s} ort. hacim %{100 * h.mean():.2f} ± {100 * h.std():.2f}   "
              f"en iyi çözüm ihlalsiz: %{100 * uygun:.0f}   ort. süre {np.mean([s['sure'] for s in B]):.1f} s")


if __name__ == "__main__":
    main()
