import numpy as np
import pytest

from kutuga.br import load_br
from kutuga.constraints import add_synthetic_constraints
from kutuga.decoder import decode
from kutuga.instance import Instance
from kutuga.validate import check


def _random_constraints(inst: Instance, rng, n_stops=5, p_fragile=0.2):
    return add_synthetic_constraints(inst, int(rng.integers(1 << 30)), n_stops=n_stops,
                                     p_fragile=p_fragile)


def test_br_okuma():
    for c in range(1, 8):
        insts = load_br(c)
        assert len(insts) == 100
    i = load_br(1, 1)
    assert tuple(i.container) == (587, 233, 220)
    assert i.n == 112


@pytest.mark.parametrize("cls", range(1, 8))
def test_rastgele_kromozomlar_geometrik_gecerli(cls):
    rng = np.random.default_rng(cls)
    for idx in (1, 37, 100):
        inst = load_br(cls, idx)
        for _ in range(5):
            pl = decode(inst, rng.permutation(inst.n), rng.integers(0, 6, inst.n))
            r = check(inst, pl.placed, pl.pos, pl.size, pl.orient)
            assert r.geometric_ok, (inst.name, r)
            assert abs(r.volume_util - pl.volume_util) < 1e-9


@pytest.mark.parametrize("seed", range(20))
def test_yumusak_kip_ihlal_olcumu_kontrolcuyle_ayni(seed):
    rng = np.random.default_rng(100 + seed)
    inst = _random_constraints(load_br(1 + seed % 7, 1 + seed), rng)
    pl = decode(inst, rng.permutation(inst.n), rng.integers(0, 6, inst.n))
    r = check(inst, pl.placed, pl.pos, pl.size, pl.orient)
    assert r.geometric_ok
    assert set(np.flatnonzero(pl.blocked)) == r.blocked
    assert set(np.flatnonzero(pl.on_fragile)) == r.on_fragile
    assert set(np.flatnonzero(pl.overloaded)) == r.overloaded
    for i in np.flatnonzero(pl.placed):
        assert pl.load[i] == pytest.approx(r.load[i], rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("seed", range(20))
def test_kati_kip_ihlalsiz(seed):
    rng = np.random.default_rng(200 + seed)
    inst = _random_constraints(load_br(1 + seed % 7, 50 + seed), rng)
    inst.max_weight = 0.7 * inst.weight.sum()
    pl = decode(inst, rng.permutation(inst.n), rng.integers(0, 6, inst.n), strict=True)
    r = check(inst, pl.placed, pl.pos, pl.size, pl.orient)
    assert r.geometric_ok
    assert not r.blocked and not r.on_fragile and not r.overloaded
    assert r.weight_excess == 0.0
    assert pl.n_placed > 0


@pytest.mark.parametrize("ms", [0.5, 0.8, 1.0])
def test_destek_orani(ms):
    rng = np.random.default_rng(7)
    for cls in (1, 4, 7):
        inst = load_br(cls, 3)
        pl = decode(inst, rng.permutation(inst.n), rng.integers(0, 6, inst.n), min_support=ms)
        r = check(inst, pl.placed, pl.pos, pl.size, pl.orient, min_support=ms)
        assert r.geometric_ok, r.unsupported


# --- elle hazırlanmış küçük senaryolar: beklenen sonuç önceden biliniyor ---

def _inst(container, dims, **kw):
    n = len(dims)
    return Instance("elle", np.array(container), np.array(dims), np.ones((n, 3), bool), **kw)


def test_iki_kutu_yan_yana_tam_dolu():
    inst = _inst((20, 10, 10), [(10, 10, 10), (10, 10, 10)])
    pl = decode(inst, [0, 1], [0, 0])
    assert pl.n_placed == 2 and pl.volume_util == pytest.approx(1.0)
    assert tuple(pl.pos[0]) == (0, 0, 0) and tuple(pl.pos[1]) == (10, 0, 0)


def test_sigmayan_kutu_yerlesmez():
    inst = _inst((10, 10, 10), [(10, 10, 10), (5, 5, 5)])
    pl = decode(inst, [0, 1], [0, 0])
    assert pl.placed.tolist() == [True, False]


def test_yonelim_gerekiyorsa_dondurur():
    # 10x20x5'lik kasa, 20x10x5 kutu ancak döndürülürse sığar
    inst = _inst((10, 20, 5), [(20, 10, 5)])
    pl = decode(inst, [0], [0])
    assert pl.placed[0] and tuple(pl.size[0]) == (10, 20, 5)


def test_dikey_yasagi_uyulur():
    # yalnızca 3. boyut dikey olabilir: 5 birim yükseklik zorunlu
    inst = Instance("elle", np.array((30, 30, 30)), np.array([(10, 20, 5)]),
                    np.array([(False, False, True)]))
    for pref in range(6):
        pl = decode(inst, [0], [pref])
        assert pl.size[0][2] == 5


def test_sonra_inen_kutu_ustteyse_alttaki_bloke():
    # ilk kutu (durak 1) zemine, ikinci (durak 2) onun üstüne gider -> 0 bloke
    inst = _inst((10, 10, 20), [(10, 10, 10), (10, 10, 10)], stop=np.array([1, 2]))
    pl = decode(inst, [0, 1], [0, 0])
    assert tuple(pl.pos[1]) == (0, 0, 10)
    assert pl.blocked.tolist() == [True, False]


def test_once_inen_kutu_ustteyse_ihlal_yok():
    inst = _inst((10, 10, 20), [(10, 10, 10), (10, 10, 10)], stop=np.array([2, 1]))
    pl = decode(inst, [0, 1], [0, 0])
    assert not pl.blocked.any()


def test_sonra_inen_kutu_kapi_tarafindaysa_arkadaki_bloke():
    # x ekseni kapıya doğru artar; ikinci kutu ilkinin önüne (kapı tarafına) gelir
    inst = _inst((20, 10, 10), [(10, 10, 10), (10, 10, 10)], stop=np.array([1, 2]))
    pl = decode(inst, [0, 1], [0, 0])
    assert tuple(pl.pos[1]) == (10, 0, 0)
    assert pl.blocked.tolist() == [True, False]


def test_kati_kip_bloke_yerlesimi_reddeder():
    # tek sıra kasa: durak 1 kutusu önce konursa durak 2 kutusu ancak önüne gelebilir -> katı kipte yerleşmez
    inst = _inst((20, 10, 10), [(10, 10, 10), (10, 10, 10)], stop=np.array([1, 2]))
    pl = decode(inst, [0, 1], [0, 0], strict=True)
    assert pl.placed.tolist() == [True, False]
    # doğru sıra (son inen önce yüklenir) iki kutuyu da ihlalsiz yerleştirir
    pl = decode(inst, [1, 0], [0, 0], strict=True)
    assert pl.placed.all() and not pl.blocked.any()


def test_kirilgan_ustune_basilmaz():
    inst = _inst((10, 10, 20), [(10, 10, 10), (10, 10, 10)], fragile=np.array([True, False]))
    soft = decode(inst, [0, 1], [0, 0])
    assert soft.on_fragile.tolist() == [False, True]
    strict = decode(inst, [0, 1], [0, 0], strict=True)
    assert strict.placed.tolist() == [True, False]


def test_agirlik_kapasitesi():
    inst = _inst((30, 10, 10), [(10, 10, 10)] * 3, weight=np.array([5.0, 5.0, 5.0]), max_weight=12.0)
    soft = decode(inst, [0, 1, 2], [0, 0, 0])
    assert soft.n_placed == 3 and soft.weight_excess == pytest.approx(3.0)
    strict = decode(inst, [0, 1, 2], [0, 0, 0], strict=True)
    assert strict.n_placed == 2 and strict.weight_excess == 0.0


def test_destek_yetersizse_havada_kalmaz():
    # 10x10 tabanlı kutunun üstüne 20x10 kutu: destek oranı %50
    inst = Instance("elle", np.array((20, 10, 20)), np.array([(10, 10, 10), (20, 10, 5)]),
                    np.array([(True, True, True), (False, False, True)]))
    serbest = decode(inst, [0, 1], [0, 0], min_support=0.0)
    assert serbest.placed[1] and tuple(serbest.pos[1]) == (0, 0, 10)
    destekli = decode(inst, [0, 1], [0, 0], min_support=0.8)
    assert destekli.placed.tolist() == [True, False]
