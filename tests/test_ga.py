import numpy as np
import pytest

from kutuga.br import load_br
from kutuga.constraints import add_synthetic_constraints
from kutuga.ga import (GAConfig, YAPILANDIRMALAR, intra_stop_swap, ox1, random_orientations,
                       move_unplaced_forward, run_ga, stop_block_move, stop_ox,
                       stop_seeded_order)
from kutuga.validate import check


def _perm(x, n):
    return sorted(x.tolist()) == list(range(n))


@pytest.mark.parametrize("seed", range(30))
def test_ox1_permutasyon_ve_kesit(seed):
    rng = np.random.default_rng(seed)
    n = 3 + seed
    p1, p2 = rng.permutation(n), rng.permutation(n)
    child, from_p1 = ox1(p1, p2, rng)
    assert _perm(child, n)
    # p1'den gelen kutular, p1'deki konumlarında durur
    pos1 = np.flatnonzero(from_p1[p1])
    assert (child[pos1] == p1[pos1]).all()
    # p2'den gelenler p2'deki göreli sıralarını korur
    rest = [g for g in child if not from_p1[g]]
    p2_rest = [g for g in p2 if not from_p1[g]]
    assert sorted(rest) == sorted(p2_rest)
    k = len(rest)
    if k:
        # dairesel kaydırma dışında aynı sıra
        assert any(rest == p2_rest[s:] + p2_rest[:s] for s in range(k))


def test_ox1_klasik_ornek():
    # Davis OX1: kesit p1[3:6] korunur, kalan p2'den kesitin bitişinden başlayarak dolar
    class FixedRng:
        def choice(self, n, k, replace):
            return np.array([3, 5])
    p1 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8])
    p2 = np.array([8, 2, 6, 7, 1, 5, 4, 0, 3])
    child, _ = ox1(p1, p2, FixedRng())
    # p2 kesit sonrasından (konum 6): 4,0,3,8,2,6,7,1,5 -> kesittekiler (3,4,5) atlanır: 0,8,2,6,7,1
    # bunlar konum 6,7,8,0,1,2'ye yazılır
    assert child.tolist() == [6, 7, 1, 3, 4, 5, 0, 8, 2]


@pytest.mark.parametrize("seed", range(20))
def test_durak_ici_takas_durak_dizilisini_bozmaz(seed):
    rng = np.random.default_rng(seed)
    stop = rng.integers(1, 6, 40)
    order = rng.permutation(40)
    before = stop[order].copy()
    intra_stop_swap(order, stop, rng)
    assert _perm(order, 40)
    assert (stop[order] == before).all()


@pytest.mark.parametrize("seed", range(20))
def test_durak_blogu_tasima(seed):
    rng = np.random.default_rng(seed)
    stop = rng.integers(1, 4, 30)
    order = stop_seeded_order(stop, rng)
    new = stop_block_move(order, stop, rng)
    assert _perm(new, 30)
    # tohumlanmış bireyde her durak tek bloktur. Taşınan blok bütün kalır; eklendiği
    # yerdeki en fazla bir başka blok ikiye bölünür.
    seq = stop[new]
    bitisik = sum(1 for s_ in np.unique(stop)
                  if np.ptp(np.flatnonzero(seq == s_)) + 1 == (seq == s_).sum())
    assert bitisik >= len(np.unique(stop)) - 1


def test_durak_tohumlama():
    rng = np.random.default_rng(0)
    stop = rng.integers(1, 6, 50)
    order = stop_seeded_order(stop, rng)
    assert _perm(order, 50)
    assert (np.diff(stop[order]) <= 0).all()


def test_rastgele_yonelim_izinli():
    inst = load_br(1, 1)
    allowed = inst.allowed_orientations()
    ori = random_orientations(allowed, np.random.default_rng(0))
    assert allowed[np.arange(inst.n), ori].all()


@pytest.mark.parametrize("name", list(YAPILANDIRMALAR))
def test_ga_calisir_ve_nihai_plan_ihlalsiz(name):
    inst = add_synthetic_constraints(load_br(2, 5), seed=1)
    res = run_ga(inst, GAConfig.of(name, max_evals=300, seed=3, min_support=0.8))
    assert res.evals == 300
    f = res.final
    r = check(inst, f.placed, f.pos, f.size, f.orient, min_support=0.8)
    assert r.geometric_ok
    assert not r.blocked and not r.on_fragile and not r.overloaded and r.weight_excess == 0
    assert 0 < res.volume_util <= 1


def test_ga_tohumla_tekrarlanabilir():
    inst = load_br(3, 7)
    a = run_ga(inst, GAConfig.of("onerilen", max_evals=200, seed=11))
    b = run_ga(inst, GAConfig.of("onerilen", max_evals=200, seed=11))
    assert a.fitness == b.fitness and (a.order == b.order).all()


def test_ga_taban_cizgisini_gecer():
    # kısıtsız BR örneğinde GA, rastgele başlangıç popülasyonunun en iyisinden iyi olmalı
    inst = load_br(1, 2)
    res = run_ga(inst, GAConfig.of("standart", max_evals=1000, seed=0, heur_seed=False))
    assert res.history[-1][1] > res.history[0][1]


def test_sezgisel_tohum_taban_cizgisinin_altina_dusmez():
    import numpy as np
    from kutuga.decoder import decode
    inst = add_synthetic_constraints(load_br(4, 99), seed=99)
    vol = inst.dims.prod(axis=1)
    greedy = decode(inst, np.lexsort((-vol, -inst.stop)), np.zeros(inst.n, int),
                    strict=True).volume_util
    res = run_ga(inst, GAConfig.of("onerilen", max_evals=200, seed=0))
    assert res.volume_util >= greedy - 1e-12


@pytest.mark.parametrize("seed", range(30))
def test_durak_ox_durak_dizilisini_korur(seed):
    rng = np.random.default_rng(seed)
    n = 5 + seed
    stop = rng.integers(1, 4, n)
    p1, p2 = rng.permutation(n), rng.permutation(n)
    child, from_p1 = stop_ox(p1, p2, stop, rng)
    assert _perm(child, n)
    assert (stop[child] == stop[p1]).all()
    # her durağın içinde: p1'den gelenler p1'deki konumlarında
    for s_ in np.unique(stop):
        pos = np.flatnonzero(stop[p1] == s_)
        keep = from_p1[p1[pos]]
        assert (child[pos][keep] == p1[pos][keep]).all()


def test_durak_ox_ile_ga_calisir():
    inst = add_synthetic_constraints(load_br(2, 99), seed=99)
    res = run_ga(inst, GAConfig.of("onerilen", max_evals=200, seed=1, crossover="durak_ox",
                                   min_support=0.8))
    f = res.final
    r = check(inst, f.placed, f.pos, f.size, f.orient, min_support=0.8)
    assert r.geometric_ok and not r.blocked and not r.overloaded and not r.on_fragile


@pytest.mark.parametrize("seed", range(20))
def test_one_alma(seed):
    rng = np.random.default_rng(seed)
    n = 30
    stop = rng.integers(1, 4, n)
    order = stop_seeded_order(stop, rng)
    unplaced = rng.random(n) < 0.3
    new = move_unplaced_forward(order, unplaced, stop, True, rng)
    assert _perm(new, n)
    assert (stop[new] == stop[order]).all()  # durak dizilişi korunur
    moved = [b for b in range(n) if np.flatnonzero(new == b)[0] < np.flatnonzero(order == b)[0]]
    assert len(moved) <= 1 and all(unplaced[b] for b in moved)


def test_one_alma_yerlesmeyen_yoksa_degismez():
    rng = np.random.default_rng(0)
    order = rng.permutation(10)
    assert (move_unplaced_forward(order, np.zeros(10, bool), np.ones(10, int), True, rng) == order).all()


def test_one_alma_ile_ga_calisir():
    inst = add_synthetic_constraints(load_br(5, 99), seed=99)
    res = run_ga(inst, GAConfig.of("standart", max_evals=300, seed=2, min_support=0.8,
                                   stop_moves=True, moves=("takas", "one_al")))
    f = res.final
    r = check(inst, f.placed, f.pos, f.size, f.orient, min_support=0.8)
    assert r.geometric_ok and not r.blocked and not r.overloaded and not r.on_fragile


@pytest.mark.parametrize("gen", [False, True])
def test_bolge_kurali_ile_ga_ihlalsiz(gen):
    inst = add_synthetic_constraints(load_br(3, 99), seed=99)
    res = run_ga(inst, GAConfig.of("standart", max_evals=300, seed=4, min_support=0.8,
                                   zone_scale=1.0, zone_gene=gen))
    f = res.final
    r = check(inst, f.placed, f.pos, f.size, f.orient, min_support=0.8)
    assert r.geometric_ok and not r.blocked and not r.overloaded and not r.on_fragile
    assert 0.5 <= res.zone_scale <= 1.3
    assert abs(f.volume_util - res.fitness) < 1e-9  # nihai plan, en iyinin kendi ölçeğiyle
