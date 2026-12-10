"""Ceza kipi ile katı kip değerlendirmesini ve sezgisel taban çizgilerini karşılaştırır.

Kısıtlı ayar kümesi (14 örnek, sentetik kısıt, destek 0,8), 5.000 değerlendirme.
Taban çizgileri (GA yok, tek çözümleme, katı kip):
  hacim: kutular büyükten küçüğe; durak: son inen önce, durak içinde büyükten küçüğe.
"""
from __future__ import annotations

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
from kutuga.decoder import decode  # noqa: E402
from kutuga.ga import GAConfig, run_ga  # noqa: E402
from kutuga.sets import AYAR  # noqa: E402

MS = 0.8


def inst_of(c, i):
    return add_synthetic_constraints(load_br(c, i), seed=i)


def is_(args):
    c, i, ad, kip, t, hs, kisitli = args
    inst = inst_of(c, i) if kisitli else load_br(c, i)
    ms = MS if kisitli else 0.0
    r = run_ga(inst, GAConfig.of(ad, seed=t, min_support=ms, eval_mode=kip, heur_seed=hs))
    return dict(ornek=f"BR{c}-{i}", ad=ad, kip=kip, tohum=t, hs=hs, kisitli=kisitli,
                hacim=r.volume_util, sure=r.seconds)


def main():
    taban = {"hacim": [], "durak": []}
    for c, i in AYAR:
        inst = inst_of(c, i)
        v = inst.dims.prod(1)
        z = np.zeros(inst.n, int)
        taban["hacim"].append(decode(inst, np.argsort(-v, kind="stable"), z, min_support=MS, strict=True).volume_util)
        o = np.lexsort((-v, -inst.stop))
        taban["durak"].append(decode(inst, o, z, min_support=MS, strict=True).volume_util)
    isler = [(c, i, ad, "kati", t, hs, True) for c, i in AYAR for ad in ("standart", "onerilen")
             for hs in (False, True) for t in range(3)]
    isler += [(c, i, "standart", "kati", 0, hs, False) for c, i in AYAR for hs in (False, True)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(30) as ex:
        sonuc = list(ex.map(is_, isler, chunksize=1))
    (ROOT / "sonuclar").mkdir(exist_ok=True)
    (ROOT / "sonuclar" / "deneme_tohum.json").write_text(json.dumps(sonuc, indent=1), encoding="utf-8")
    print(f"süre {time.perf_counter() - t0:.0f} s")
    for k, v in taban.items():
        print(f"taban çizgisi ({k} sıralı, GA yok): %{100 * np.mean(v):.2f}")
    for hs in (False, True):
        h = [s["hacim"] for s in sonuc if not s["kisitli"] and s["hs"] == hs]
        print(f"kısıtsız, standart GA, sezgisel tohum={hs}: %{100 * np.mean(h):.2f}")
    for ad in ("standart", "onerilen"):
        for hs in (False, True):
            h = [s["hacim"] for s in sonuc if s["kisitli"] and s["ad"] == ad and s["hs"] == hs]
            print(f"kısıtlı, {ad:9s} katı kip, sezgisel tohum={hs}: %{100 * np.mean(h):.2f} ± {100 * np.std(h):.2f}")


if __name__ == "__main__":
    main()
