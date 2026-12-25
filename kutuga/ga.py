"""Genetik algoritma (İP 2).

Dört yapılandırma aynı motoru paylaşır; yalnızca seçilim ve operatörler değişir:

* standart: ön çalışmadaki GA'nın operatörleri. Turnuva seçilimi (k = 3),
  OX1 çaprazlama, takas ve yönelim mutasyonu, elitizm.
* hibrit: standart + hibrit seçilim. Her ebeveyn p olasılıkla turnuva, 1 - p
  olasılıkla sıra tabanlı rulet ile seçilir.
* durak: standart + durak duyarlı operatörler. Popülasyonun bir bölümü
  teslimat sırasının tersine göre tohumlanır; sıra mutasyonunda durak içi
  takas ve durak bloğu taşıma hamleleri de kullanılır.
* onerilen: hibrit seçilim + durak duyarlı operatörler.

Kromozom: gen = (kutu, yönelim) demeti. Sıra bir permütasyondur (order);
yönelim kutuya bağlıdır (ori_box[kutu]) ve çaprazlamada kutusuyla birlikte
taşınır.

Mutasyon yoğunluğu yapılandırmalar arasında eşittir: her çocukta mut_rate
olasılıkla bir sıra hamlesi ve mut_rate olasılıkla bir yönelim hamlesi
uygulanır. Standart GA'da sıra hamlesi her zaman takastır; durak duyarlı
yapılandırmalarda takas, durak içi takas ve durak bloğu taşıma arasından
eşit olasılıkla seçilir. Böylece fark, toplam mutasyon miktarından değil
hamlenin türünden gelir.

Değerlendirme kipi iki türlüdür. "kati" (varsayılan): dekoder katı kipte
çalışır, ihlal yaratacak kutuyu yerleştirmez; her çözüm ihlalsizdir ve
uygunluk doğrudan nihai planın hacmidir. "ceza" (önerideki ilk tanım): dekoder
yumuşak kipte çalışır, uygunluk = hacim kullanımı - ceza. Ön denemede ceza kipi
5 duraklı kısıtlı örneklerde hiç ihlalsiz çözüm bulamadı (ayar kümesi, %34-41
hacim); katı kip %51-58 verdi. Bu yüzden varsayılan katı kiptir.

Sezgisel tohumlama (varsayılan açık, dört yapılandırmada da aynı): başlangıç
popülasyonunun son bireyleri hacme göre azalan sıra ve (duraklı örnekte) durak +
hacim sırasıdır. Rastgele başlayan GA, kısıtsız ayar kümesinde hacim sıralı
sezgiselin gerisinde kaldı (%80,7'ye karşı %84,5); tohumlu GA %88,2 verdi.

Ceza kipinde uygunluk = hacim kullanımı - ceza. İhlal içeren her çözüm, ihlalsiz her
çözümden düşük puan alır: ceza = 1 + (ihlalli kutu sayısı / n) + (ağırlık
aşımı / toplam ağırlık). Nihai plan, en iyi kromozomun katı kipte
çözümlenmesiyle elde edilir; katı kip ihlal yaratacak kutuyu yerleştirmez.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .decoder import Placement, decode
from .instance import Instance

YAPILANDIRMALAR = {
    "standart": dict(p_tournament=1.0, seed_frac=0.0, stop_moves=False),
    "hibrit": dict(p_tournament=0.7, seed_frac=0.0, stop_moves=False),
    "durak": dict(p_tournament=1.0, seed_frac=0.2, stop_moves=True),
    "onerilen": dict(p_tournament=0.7, seed_frac=0.2, stop_moves=True),
    # İP 2 ablasyonundan sonra eklendi: durak bilgisi operatörlerde değil dekoderde
    # (durak bölgesi yerleşim kuralı), operatörler standart GA ile aynı
    "bolge": dict(p_tournament=1.0, seed_frac=0.0, stop_moves=False, zone_scale=1.0),
}


@dataclass
class GAConfig:
    pop_size: int = 50
    max_evals: int = 5000
    elite: int = 2
    tournament_k: int = 3
    cx_rate: float = 0.85
    mut_rate: float = 0.15
    p_tournament: float = 1.0  # 1 = yalnız turnuva (standart)
    seed_frac: float = 0.0  # durak duyarlı tohumlanan birey oranı
    stop_moves: bool = False  # durak içi takas ve durak bloğu taşıma
    moves: tuple = ("takas", "durak_ici", "blok")  # stop_moves açıkken seçilecek sıra hamleleri
    zone_scale: float = 0.0  # > 0: dekoder durak bölgeleriyle yerleştirir (durak kuralı dekoderde)
    zone_gene: bool = False  # bölge ölçeği bireyde gen olarak taşınır ve evrimleşir
    zone_range: tuple = (0.5, 1.3)  # gen değer aralığı
    zone_sigma: float = 0.1  # gen mutasyonunun standart sapması
    stop_group: bool = False  # dekoder kutuları durağa göre gruplar (durak kuralı dekoderde)
    crossover: str = "ox1"  # "ox1" ya da "durak_ox" (durak dizilişini koruyan)
    min_support: float = 0.0
    heur_seed: bool = True  # başlangıca sezgisel sıralı bireyler (tüm yapılandırmalara eşit)
    eval_mode: str = "kati"  # "kati": katı kip, uygunluk = hacim; "ceza": yumuşak kip + ceza
    seed: int = 0

    @classmethod
    def of(cls, name: str, **kw) -> "GAConfig":
        return cls(**{**YAPILANDIRMALAR[name], **kw})


@dataclass
class GAResult:
    order: np.ndarray
    ori_box: np.ndarray
    fitness: float
    final: Placement  # en iyi kromozomun katı kipte çözümü (ihlalsiz plan)
    evals: int
    seconds: float
    best_eval: int  # en iyi çözümün bulunduğu değerlendirme
    history: list[tuple[int, float]] = field(default_factory=list)  # (değerlendirme, en iyi uygunluk)
    zone_scale: float = 0.0  # en iyi çözümün bölge ölçeği

    @property
    def volume_util(self) -> float:
        return self.final.volume_util


def fitness_of(inst: Instance, pl: Placement) -> float:
    viol = int((pl.blocked | pl.on_fragile | pl.overloaded).sum())
    if viol == 0 and pl.weight_excess <= 0.0:
        return pl.volume_util
    tw = float(inst.weight.sum()) or 1.0
    return pl.volume_util - 1.0 - viol / inst.n - pl.weight_excess / tw


# --------------------------------------------------------------- operatörler

def ox1(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sıralı çaprazlama (OX1, Davis). Çocuk sırası ve her kutunun p1'den gelip
    gelmediğini gösteren maske (kutu indeksine göre) döner."""
    n = len(p1)
    a, b = np.sort(rng.choice(n, 2, replace=False))
    b += 1
    child = np.empty(n, dtype=np.int64)
    child[a:b] = p1[a:b]
    from_p1 = np.zeros(n, dtype=bool)
    from_p1[p1[a:b]] = True
    rot = np.roll(p2, -b)
    rest = rot[~from_p1[rot]]
    child[(b + np.arange(n - (b - a))) % n] = rest
    return child, from_p1


def stop_ox(p1: np.ndarray, p2: np.ndarray, stop: np.ndarray,
            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Durak duyarlı sıralı çaprazlama.

    Çocuğun her konumundaki durak etiketi p1'den gelir (durak dizilişi korunur).
    Her durağın konumlarına o durağın kutuları, p1 ve p2'deki alt sıraları
    üzerinde OX1 uygulanarak yerleştirilir. Tek kutulu duraklar p1'den aynen
    alınır. Maske, kutunun yönelimini p1'den alıp almayacağını gösterir."""
    n = len(p1)
    child = np.empty(n, dtype=np.int64)
    from_p1 = np.zeros(n, dtype=bool)
    lab = stop[p1]
    for s_ in np.unique(lab):
        pos = np.flatnonzero(lab == s_)
        a1 = p1[pos]
        if len(a1) < 2:
            child[pos] = a1
            from_p1[a1] = True
            continue
        a2 = p2[stop[p2] == s_]
        local = np.empty(n, dtype=np.int64)
        local[a1] = np.arange(len(a1))
        c, f = ox1(np.arange(len(a1)), local[a2], rng)
        child[pos] = a1[c]
        from_p1[a1[f]] = True
    return child, from_p1


def swap(order: np.ndarray, rng: np.random.Generator) -> None:
    i, j = rng.choice(len(order), 2, replace=False)
    order[i], order[j] = order[j], order[i]


def intra_stop_swap(order: np.ndarray, stop: np.ndarray, rng: np.random.Generator) -> None:
    """Aynı durağa ait iki kutunun yerini değiştirir (durak dizilişi bozulmaz)."""
    i = int(rng.integers(len(order)))
    same = np.flatnonzero(stop[order] == stop[order[i]])
    if len(same) < 2:
        return
    j = int(rng.choice(same[same != i]))
    order[i], order[j] = order[j], order[i]


def stop_block_move(order: np.ndarray, stop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rastgele bir genin içinde bulunduğu, aynı durağa ait en uzun ardışık
    grubu kesip başka bir konuma taşır."""
    n = len(order)
    i = int(rng.integers(n))
    s = stop[order[i]]
    a = i
    while a > 0 and stop[order[a - 1]] == s:
        a -= 1
    b = i + 1
    while b < n and stop[order[b]] == s:
        b += 1
    block = order[a:b]
    rest = np.concatenate([order[:a], order[b:]])
    k = int(rng.integers(len(rest) + 1))
    return np.concatenate([rest[:k], block, rest[k:]])


def move_unplaced_forward(order: np.ndarray, unplaced: np.ndarray, stop: np.ndarray,
                          use_stop: bool, rng: np.random.Generator) -> np.ndarray:
    """Ebeveynde yerleşemeyen bir kutuyu daha öne taşır.

    Duraklı örnekte hedef konum, aynı durağın kutularının bulunduğu konumlardan
    kutunun şimdiki konumundan önce gelenler arasından seçilir; böylece durak
    dizilişi korunur. Durak yoksa hedef, önceki konumlardan rastgele biridir.
    Yerleşmeyen kutu yoksa sıra değişmez."""
    cand = np.flatnonzero(unplaced[order])
    if len(cand) == 0:
        return order
    i = int(rng.choice(cand))
    if use_stop:
        same = np.flatnonzero(stop[order[:i]] == stop[order[i]])
    else:
        same = np.arange(i)
    if len(same) == 0:
        return order
    k = int(rng.choice(same))
    b = order[i]
    rest = np.delete(order, i)
    return np.insert(rest, k, b)


def stop_seeded_order(stop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Son inecek kutular başta; aynı durağın kutuları kendi içinde rastgele."""
    perm = rng.permutation(len(stop))
    return perm[np.argsort(-stop[perm], kind="stable")]


def random_orientations(allowed: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Her kutu için izinli yönelimlerden rastgele biri."""
    r = rng.random(allowed.shape) * allowed
    return r.argmax(axis=1)


def select(fit_sorted_idx: np.ndarray, fit: np.ndarray, cfg: GAConfig,
           rank_p: np.ndarray, rng: np.random.Generator) -> int:
    """Hibrit seçilim: p olasılıkla turnuva, aksi halde sıra tabanlı rulet."""
    if rng.random() < cfg.p_tournament:
        cand = rng.integers(len(fit), size=cfg.tournament_k)
        return int(cand[np.argmax(fit[cand])])
    return int(fit_sorted_idx[rng.choice(len(fit), p=rank_p)])


# --------------------------------------------------------------------- motor

def run_ga(inst: Instance, cfg: GAConfig) -> GAResult:
    rng = np.random.default_rng(cfg.seed)
    t0 = time.perf_counter()
    n, N = inst.n, cfg.pop_size
    allowed = inst.allowed_orientations()
    has_stops = len(np.unique(inst.stop)) > 1
    use_stop = cfg.stop_moves and has_stops
    evals = 0
    strict_eval = cfg.eval_mode == "kati"

    use_gene = cfg.zone_gene and has_stops
    lo, hi = cfg.zone_range

    def evaluate(order, ori_box, zsc):
        nonlocal evals
        evals += 1
        pl = decode(inst, order, ori_box[order], min_support=cfg.min_support,
                    strict=strict_eval, allowed=allowed, stop_group=cfg.stop_group,
                    zone_scale=zsc)
        return fitness_of(inst, pl), ~pl.placed

    n_seed = int(round(cfg.seed_frac * N)) if has_stops else 0
    orders = [stop_seeded_order(inst.stop, rng) if i < n_seed else rng.permutation(n)
              for i in range(N)]
    oris = [random_orientations(allowed, rng) for _ in range(N)]
    zscs = [float(rng.uniform(lo, hi)) if use_gene else cfg.zone_scale for _ in range(N)]
    if cfg.heur_seed:
        # son bireylerin yerine: hacme göre azalan sıra; duraklı örnekte ayrıca
        # durak (son inen önce) + durak içinde hacme göre azalan sıra
        vol = inst.dims.prod(axis=1)
        heur = [np.argsort(-vol, kind="stable")]
        if has_stops:
            heur.append(np.lexsort((-vol, -inst.stop)))
        for h, o in enumerate(heur):
            orders[N - 1 - h] = o.astype(np.int64)
            oris[N - 1 - h] = allowed.argmax(axis=1)
            if use_gene:
                zscs[N - 1 - h] = cfg.zone_scale if cfg.zone_scale > 0 else 1.0
    ev = [evaluate(o, r, z) for o, r, z in zip(orders, oris, zscs)]
    fit = np.array([e[0] for e in ev])
    unpl = [e[1] for e in ev]
    # sıra tabanlı rulet: en iyi N, en kötü 1 ağırlık
    rank_w = np.arange(N, 0, -1, dtype=float)
    rank_p = rank_w / rank_w.sum()

    best_i = int(np.argmax(fit))
    best = (orders[best_i].copy(), oris[best_i].copy(), float(fit[best_i]), zscs[best_i])
    best_eval = int(best_i) + 1
    history = [(evals, best[2])]

    while evals < cfg.max_evals:
        srt = np.argsort(-fit, kind="stable")
        new_orders = [orders[i].copy() for i in srt[:cfg.elite]]
        new_oris = [oris[i].copy() for i in srt[:cfg.elite]]
        new_fit = [fit[i] for i in srt[:cfg.elite]]
        new_unpl = [unpl[i] for i in srt[:cfg.elite]]
        new_zscs = [zscs[i] for i in srt[:cfg.elite]]
        while len(new_orders) < N and evals < cfg.max_evals:
            i1 = select(srt, fit, cfg, rank_p, rng)
            i2 = select(srt, fit, cfg, rank_p, rng)
            if rng.random() < cfg.cx_rate:
                if cfg.crossover == "durak_ox" and has_stops:
                    child, from_p1 = stop_ox(orders[i1], orders[i2], inst.stop, rng)
                else:
                    child, from_p1 = ox1(orders[i1], orders[i2], rng)
                cori = np.where(from_p1, oris[i1], oris[i2])
                # rastgele sayıyı yalnız gen açıkken çek: gen kapalı yapılandırmaların
                # rastgele akışı (ve önceki sonuçlar) değişmesin
                czs = zscs[i2] if use_gene and rng.random() < 0.5 else zscs[i1]
            else:
                child, cori = orders[i1].copy(), oris[i1].copy()
                czs = zscs[i1]
            if use_gene and rng.random() < cfg.mut_rate:
                czs = float(np.clip(czs + rng.normal(0.0, cfg.zone_sigma), lo, hi))
            if rng.random() < cfg.mut_rate:
                move = cfg.moves[int(rng.integers(len(cfg.moves)))] if use_stop else "takas"
                if move == "takas":
                    swap(child, rng)
                elif move == "durak_ici":
                    intra_stop_swap(child, inst.stop, rng)
                elif move == "one_al":
                    child = move_unplaced_forward(child, unpl[i1], inst.stop, has_stops, rng)
                else:
                    child = stop_block_move(child, inst.stop, rng)
            if rng.random() < cfg.mut_rate:
                b = int(rng.integers(n))
                opts = np.flatnonzero(allowed[b])
                cori[b] = int(rng.choice(opts))
            f, u = evaluate(child, cori, czs)
            new_zscs.append(czs)
            new_orders.append(child)
            new_oris.append(cori)
            new_fit.append(f)
            new_unpl.append(u)
            if f > best[2] + 1e-12:
                best = (child.copy(), cori.copy(), f, czs)
                best_eval = evals
                history.append((evals, f))
        orders, oris, fit, unpl = new_orders, new_oris, np.array(new_fit), new_unpl
        zscs = new_zscs

    final = decode(inst, best[0], best[1][best[0]], min_support=cfg.min_support,
                   strict=True, allowed=allowed, stop_group=cfg.stop_group,
                   zone_scale=best[3])
    return GAResult(best[0], best[1], best[2], final, evals,
                    time.perf_counter() - t0, best_eval, history, best[3])
