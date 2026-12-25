"""Bileşen ablasyonu: önerilen GA'nın hangi parçası ne katkı veriyor?

Kısıtlı ayar kümesi (14 örnek, sentetik kısıt, destek 0,8), katı kip, sezgisel
tohum açık, 5.000 değerlendirme, 5 tekrar.
Kullanım: python scripts/ablasyon.py [tekrar] [ilk|durak_ox|butce|one_al] [değerlendirme] Her satır standart GA'ya tek bir
bileşen ekler (ya da önerilen GA'dan çıkarır).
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
from kutuga.ga import YAPILANDIRMALAR, GAConfig, run_ga  # noqa: E402
from kutuga.sets import AYAR, DOGRULAMA  # noqa: E402

VARYANTLAR = {
    "standart": dict(),
    "+durak ox": dict(crossover="durak_ox"),
    "+durak ox +tohum": dict(crossover="durak_ox", seed_frac=0.2),
    "+durak ox +iki hamle": dict(crossover="durak_ox", stop_moves=True),
    "durak ox +tohum +hamleler": dict(crossover="durak_ox", seed_frac=0.2, stop_moves=True),
}
KUME = sys.argv[2] if len(sys.argv) > 2 else "durak_ox"
EVALS = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
if KUME == "butce":
    VARYANTLAR = {
        "standart": dict(),
        "+iki hamle": dict(stop_moves=True),
        "durak (tohum+hamleler)": dict(seed_frac=0.2, stop_moves=True),
        "onerilen": dict(p_tournament=0.7, seed_frac=0.2, stop_moves=True),
    }
if KUME == "dekoder":
    VARYANTLAR = {
        "standart": dict(),
        "dekoder grup": dict(stop_group=True),
        "dekoder grup +durak ici": dict(stop_group=True, stop_moves=True, moves=("takas", "durak_ici")),
        "dekoder grup +hibrit": dict(stop_group=True, p_tournament=0.7),
    }
if KUME == "bolge":
    VARYANTLAR = {
        "standart": dict(),
        "bolge 1.0": dict(zone_scale=1.0),
        "bolge 0.8": dict(zone_scale=0.8),
        "bolge 1.0 +hibrit": dict(zone_scale=1.0, p_tournament=0.7),
        "bolge 1.0 +durak ici": dict(zone_scale=1.0, stop_moves=True, moves=("takas", "durak_ici")),
    }
if KUME == "bolge_gen":
    VARYANTLAR = {
        "standart": dict(),
        "bolge 1.0": dict(zone_scale=1.0),
        "bolge geni": dict(zone_scale=1.0, zone_gene=True),
        "bolge geni +hibrit": dict(zone_scale=1.0, zone_gene=True, p_tournament=0.7),
    }
if KUME == "dogrulama":
    VARYANTLAR = {ad: dict(YAPILANDIRMALAR[ad]) for ad in ("standart", "onerilen", "bolge")}
ORNEKLER = DOGRULAMA if KUME == "dogrulama" else AYAR
if KUME == "one_al":
    VARYANTLAR = {
        "standart": dict(),
        "+one al": dict(stop_moves=True, moves=("takas", "one_al")),
        "+one al +durak ici": dict(stop_moves=True, moves=("takas", "one_al", "durak_ici")),
        "+one al +tohum": dict(stop_moves=True, moves=("takas", "one_al"), seed_frac=0.2),
        "+one al +hibrit": dict(stop_moves=True, moves=("takas", "one_al"), p_tournament=0.7),
    }
if KUME == "ilk":
    VARYANTLAR = {
        "standart": dict(),
        "+hibrit secilim": dict(p_tournament=0.7),
        "+durak tohumu": dict(seed_frac=0.2),
        "+durak ici takas": dict(stop_moves=True, moves=("takas", "durak_ici")),
        "+blok tasima": dict(stop_moves=True, moves=("takas", "blok")),
        "+iki hamle": dict(stop_moves=True),
        "durak (tohum+hamleler)": dict(seed_frac=0.2, stop_moves=True),
        "onerilen": dict(p_tournament=0.7, seed_frac=0.2, stop_moves=True),
    }


def is_(args):
    c, i, ad, t = args
    inst = add_synthetic_constraints(load_br(c, i), seed=i)
    r = run_ga(inst, GAConfig.of("standart", seed=t, min_support=0.8, max_evals=EVALS,
                                 **VARYANTLAR[ad]))
    return dict(ornek=f"BR{c}-{i}", ad=ad, tohum=t, hacim=r.volume_util, en_iyi_deg=r.best_eval)


def main():
    tekrar = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    isler = [(c, i, ad, t) for c, i in ORNEKLER for ad in VARYANTLAR for t in range(tekrar)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(30) as ex:
        sonuc = list(ex.map(is_, isler, chunksize=1))
    (ROOT / "sonuclar").mkdir(exist_ok=True)
    ad_dosya = f"ablasyon_{KUME}_{EVALS}.json"
    (ROOT / "sonuclar" / ad_dosya).write_text(json.dumps(sonuc, indent=1), encoding="utf-8")
    print(f"süre {time.perf_counter() - t0:.0f} s, {len(sonuc)} çalıştırma")
    # örnek bazında tekrar ortalaması, standarda göre eşleştirilmiş fark
    ornekler = sorted({s["ornek"] for s in sonuc})
    ort = {ad: np.array([np.mean([s["hacim"] for s in sonuc if s["ad"] == ad and s["ornek"] == o])
                         for o in ornekler]) for ad in VARYANTLAR}
    from scipy.stats import wilcoxon
    print(f"{'varyant':24s} ort.hacim   fark(puan)  kazanan/14  Wilcoxon p")
    for ad in VARYANTLAR:
        d = ort[ad] - ort["standart"]
        p = wilcoxon(d).pvalue if ad != "standart" and np.any(d != 0) else float("nan")
        print(f"{ad:24s} %{100 * ort[ad].mean():6.2f}   {100 * d.mean():+6.2f}     {int((d > 0).sum()):2d}         {p:.3f}")


if __name__ == "__main__":
    main()
