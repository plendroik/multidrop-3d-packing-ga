"""Dekoderden bağımsız, düz Python ile yazılmış yerleşim kontrolcüsü.

Bilerek yavaş ve basit tutuldu: dekoderin hızlı koduyla aynı hatayı
paylaşmaması için her kuralı tanımından yeniden hesaplar.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .instance import ORIENTATIONS, Instance

TOL = 1e-6


def _ov(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


@dataclass
class Report:
    out_of_bounds: list[int] = field(default_factory=list)
    bad_orientation: list[int] = field(default_factory=list)
    overlaps: list[tuple[int, int]] = field(default_factory=list)
    unsupported: list[int] = field(default_factory=list)
    on_fragile: set[int] = field(default_factory=set)
    blocked: set[int] = field(default_factory=set)
    overloaded: set[int] = field(default_factory=set)
    load: dict = field(default_factory=dict)
    total_weight: float = 0.0
    weight_excess: float = 0.0
    volume_util: float = 0.0

    @property
    def geometric_ok(self) -> bool:
        return not (self.out_of_bounds or self.bad_orientation or self.overlaps or self.unsupported)


def check(inst: Instance, placed, pos, size, orient, *, min_support: float = 0.0) -> Report:
    """Yerleşimi tüm kurallara göre baştan denetler."""
    L, W, H = inst.container
    idx = [int(i) for i in np.flatnonzero(placed)]
    r = Report()
    allowed = inst.allowed_orientations()
    for i in idx:
        x, y, z = pos[i]
        a, b, c = size[i]
        o = int(orient[i])
        if x < -TOL or y < -TOL or z < -TOL or x + a > L + TOL or y + b > W + TOL or z + c > H + TOL:
            r.out_of_bounds.append(i)
        expect = inst.dims[i][ORIENTATIONS[o]]
        if not (0 <= o < 6 and allowed[i, o] and np.allclose(expect, (a, b, c))):
            r.bad_orientation.append(i)
    for u in range(len(idx)):
        i = idx[u]
        for v in range(u + 1, len(idx)):
            j = idx[v]
            if all(_ov(pos[i][d], pos[i][d] + size[i][d], pos[j][d], pos[j][d] + size[j][d]) > TOL
                   for d in range(3)):
                r.overlaps.append((i, j))
    for i in idx:
        x, y, z = pos[i]
        a, b, c = size[i]
        if z <= TOL:
            continue
        area = 0.0
        for j in idx:
            if j == i or abs(pos[j][2] + size[j][2] - z) > TOL:
                continue
            ov = _ov(x, x + a, pos[j][0], pos[j][0] + size[j][0]) * _ov(y, y + b, pos[j][1], pos[j][1] + size[j][1])
            if ov > TOL:
                area += ov
                if inst.fragile[j]:
                    r.on_fragile.add(i)
        if min_support > 0 and area < min_support * a * b - TOL:
            r.unsupported.append(i)
    # teslimat sırası: i, daha sonra inecek bir j'nin altında ya da arkasında kalamaz
    for i in idx:
        for j in idx:
            if inst.stop[j] <= inst.stop[i]:
                continue
            oxy = (_ov(pos[i][0], pos[i][0] + size[i][0], pos[j][0], pos[j][0] + size[j][0]) > TOL
                   and _ov(pos[i][1], pos[i][1] + size[i][1], pos[j][1], pos[j][1] + size[j][1]) > TOL)
            oyz = (_ov(pos[i][1], pos[i][1] + size[i][1], pos[j][1], pos[j][1] + size[j][1]) > TOL
                   and _ov(pos[i][2], pos[i][2] + size[i][2], pos[j][2], pos[j][2] + size[j][2]) > TOL)
            above = oxy and pos[j][2] >= pos[i][2] + size[i][2] - TOL
            front = oyz and pos[j][0] >= pos[i][0] + size[i][0] - TOL
            if above or front:
                r.blocked.add(i)
    # yük taşıma: yukarıdan aşağı, her kutu (ağırlık + üstündeki yük) değerini
    # altındaki kutulara temas alanı oranında aktarır
    load = {i: 0.0 for i in idx}
    for i in sorted(idx, key=lambda q: -pos[q][2]):
        z = pos[i][2]
        if z <= TOL:
            continue
        sup = []
        for j in idx:
            if j != i and abs(pos[j][2] + size[j][2] - z) <= TOL:
                ov = (_ov(pos[i][0], pos[i][0] + size[i][0], pos[j][0], pos[j][0] + size[j][0])
                      * _ov(pos[i][1], pos[i][1] + size[i][1], pos[j][1], pos[j][1] + size[j][1]))
                if ov > TOL:
                    sup.append((j, ov))
        tot = sum(a for _, a in sup)
        for j, a in sup:
            load[j] += (inst.weight[i] + load[i]) * a / tot
    r.load = load
    r.overloaded = {i for i in idx if load[i] > inst.load_cap[i] + 1e-6 * max(1.0, load[i])}
    r.total_weight = float(inst.weight[idx].sum()) if idx else 0.0
    r.weight_excess = max(0.0, r.total_weight - inst.max_weight)
    r.volume_util = float(sum(np.prod(size[i]) for i in idx)) / inst.container_volume
    return r
