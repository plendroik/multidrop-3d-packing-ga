"""BR örneklerine tekrarlanabilir biçimde pratik kısıt bilgisi ekler.

BR örneklerinde yalnızca boyut ve dikey yönelim izni vardır. Önerinin İP 4 (ii)
aşaması için her kutuya sabit bir tohumla ağırlık, kırılganlık, taşıma
kapasitesi ve teslimat durağı atanır. Varsayılan değerler:

* durak: 1..n_stops arasında düzgün dağılımlı tam sayı (varsayılan 5 durak),
* ağırlık: hacim (m³, boyutlar cm kabul edilir) x yoğunluk, yoğunluk
  U(100, 400) kg/m³,
* kırılganlık: her kutu p_fragile (varsayılan 0,10) olasılıkla kırılgan,
* taşıma kapasitesi: kendi ağırlığının U(1, 4) katı,
* kasa ağırlık sınırı: toplam kutu ağırlığının weight_frac katı (varsayılan 0,9).

Aynı tip kutular aynı ağırlık, kırılganlık ve kapasiteyi paylaşır (aynı ürün);
durak her kutu için ayrı çekilir (aynı ürün farklı müşterilere gidebilir).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .instance import Instance


def add_synthetic_constraints(inst: Instance, seed: int, *, n_stops: int = 5,
                              p_fragile: float = 0.10,
                              density: tuple[float, float] = (100.0, 400.0),
                              cap_ratio: tuple[float, float] = (1.0, 4.0),
                              weight_frac: float = 0.9) -> Instance:
    rng = np.random.default_rng(seed)
    types, inv = np.unique(inst.type_id, return_inverse=True)
    nt = len(types)
    dens = rng.uniform(*density, nt)
    frag = rng.random(nt) < p_fragile
    ratio = rng.uniform(*cap_ratio, nt)
    vol_m3 = inst.dims.prod(axis=1) / 1e6
    weight = vol_m3 * dens[inv]
    stop = rng.integers(1, n_stops + 1, inst.n)
    return replace(
        inst,
        name=f"{inst.name}-k{seed}",
        weight=weight,
        fragile=frag[inv],
        load_cap=ratio[inv] * weight,
        stop=stop,
        max_weight=weight_frac * float(weight.sum()),
    )
