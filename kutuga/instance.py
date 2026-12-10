"""Problem örneği: konteyner ve tek tek açılmış kutular (dizi biçiminde)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# 6 eksen hizalı yönelim. Her satır (i, j, k): yönlendirilmiş boyutlar
# (d[i], d[j], d[k]) = (x, y, z) uzunlukları. z dikey eksendir.
ORIENTATIONS = np.array(
    [(0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 0, 1), (1, 2, 0), (2, 1, 0)],
    dtype=np.int64,
)


@dataclass
class Instance:
    """Bir paketleme örneği.

    Koordinatlar: x kasanın derinliği (0 = ön duvar/kabin tarafı, L = kapı),
    y genişlik, z yükseklik. Teslimat durağı küçük olan kutu önce iner.
    """

    name: str
    container: np.ndarray  # (3,) L, W, H
    dims: np.ndarray  # (n, 3) özgün boyutlar
    vert_ok: np.ndarray  # (n, 3) bool: o boyut dikey (z) olabilir mi
    weight: np.ndarray = field(default=None)  # (n,)
    fragile: np.ndarray = field(default=None)  # (n,) bool
    stop: np.ndarray = field(default=None)  # (n,) int, 1 = ilk inen
    type_id: np.ndarray = field(default=None)  # (n,) kutu tipi
    load_cap: np.ndarray = field(default=None)  # (n,) üstüne binebilecek en fazla ağırlık
    max_weight: float = np.inf

    def __post_init__(self) -> None:
        n = len(self.dims)
        self.container = np.asarray(self.container, dtype=np.float64)
        self.dims = np.asarray(self.dims, dtype=np.float64).reshape(n, 3)
        self.vert_ok = np.asarray(self.vert_ok, dtype=np.bool_).reshape(n, 3)
        if self.weight is None:
            self.weight = np.zeros(n)
        if self.fragile is None:
            self.fragile = np.zeros(n, dtype=np.bool_)
        if self.stop is None:
            self.stop = np.ones(n, dtype=np.int64)
        if self.load_cap is None:
            self.load_cap = np.full(n, np.inf)
        if self.type_id is None:
            self.type_id = np.arange(n, dtype=np.int64)
        self.weight = np.asarray(self.weight, dtype=np.float64)
        self.fragile = np.asarray(self.fragile, dtype=np.bool_)
        self.stop = np.asarray(self.stop, dtype=np.int64)
        self.type_id = np.asarray(self.type_id, dtype=np.int64)
        self.load_cap = np.asarray(self.load_cap, dtype=np.float64)
        if (self.dims <= 0).any():
            raise ValueError(f"{self.name}: kutu boyutları pozitif olmalı")
        if not self.vert_ok.any(axis=1).all():
            raise ValueError(f"{self.name}: her kutunun en az bir dikey yönelimi olmalı")

    @property
    def n(self) -> int:
        return len(self.dims)

    @property
    def container_volume(self) -> float:
        return float(np.prod(self.container))

    @property
    def box_volume(self) -> float:
        return float(np.prod(self.dims, axis=1).sum())

    def allowed_orientations(self) -> np.ndarray:
        """(n, 6) bool: kutu i için yönelim o izinli mi (dikey boyut kuralına göre)."""
        return self.vert_ok[:, ORIENTATIONS[:, 2]]
