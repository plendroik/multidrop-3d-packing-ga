"""OR-Library BR1-BR7 (Bischoff ve Ratcliff, 1995) dosyalarını okur.

Dosya biçimi: ilk satır örnek sayısı; her örnek için
  "no tohum", "L W H", "tip sayısı", ardından her tip için
  "tip d1 f1 d2 f2 d3 f3 adet" (f=1: o boyut dikey olabilir).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .instance import Instance

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "br"


def read_br_file(path: str | Path) -> list[Instance]:
    path = Path(path)
    tok = path.read_text().split()
    pos = 0

    def nxt() -> int:
        nonlocal pos
        v = int(tok[pos])
        pos += 1
        return v

    cls = path.stem.replace("thpack", "BR")
    out = []
    for _ in range(nxt()):
        no, _seed = nxt(), nxt()
        container = [nxt(), nxt(), nxt()]
        dims, vert, types = [], [], []
        for _t in range(nxt()):
            t = nxt()
            d1, f1, d2, f2, d3, f3, q = (nxt() for _ in range(7))
            for _k in range(q):
                dims.append((d1, d2, d3))
                vert.append((f1, f2, f3))
                types.append(t)
        out.append(Instance(f"{cls}-{no}", np.array(container), np.array(dims),
                            np.array(vert, dtype=bool), type_id=np.array(types)))
    return out


def load_br(cls: int, index: int | None = None) -> Instance | list[Instance]:
    """BR sınıfı (1-7) için tüm örnekleri ya da 1 tabanlı index'teki örneği döndürür."""
    insts = read_br_file(DATA_DIR / f"thpack{cls}.txt")
    return insts if index is None else insts[index - 1]
