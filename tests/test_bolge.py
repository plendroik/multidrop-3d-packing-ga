"""Durak bölgesi yerleşim kuralı (durak bilgisi dekoderde)."""
import numpy as np
import pytest

from kutuga.br import load_br
from kutuga.constraints import add_synthetic_constraints
from kutuga.decoder import decode, zone_starts
from kutuga.instance import Instance
from kutuga.validate import check


def _kup(kasa, durak):
    n = len(durak)
    return Instance("bolge", np.array(kasa), np.array([(10, 10, 10)] * n),
                    np.ones((n, 3), bool), weight=np.zeros(n), fragile=np.zeros(n, bool),
                    stop=np.array(durak), load_cap=np.full(n, np.inf), max_weight=np.inf)


def test_bolge_baslangiclari():
    inst = _kup((40, 10, 10), [1, 1, 2, 2])
    assert np.allclose(zone_starts(inst, 1.0), [20, 20, 0, 0])
    assert np.allclose(zone_starts(inst, 0.5), [10, 10, 0, 0])
    assert not zone_starts(inst, 0.0).any()
    assert not zone_starts(_kup((40, 10, 10), [3, 3, 3]), 1.0).any()


def test_ilk_inen_once_yuklense_de_kapiya_yakin_konur():
    inst = _kup((40, 10, 10), [1, 1, 2, 2])
    order = np.arange(4)
    p = decode(inst, order, np.zeros(4, int), strict=True, zone_scale=1.0)
    assert p.placed.all()
    assert [tuple(p.pos[b]) for b in range(4)] == [(20, 0, 0), (30, 0, 0), (0, 0, 0), (10, 0, 0)]
    # bölge olmadan ilk inen kutular kabine gider, sonrakiler sığmaz
    q = decode(inst, order, np.zeros(4, int), strict=True)
    assert q.placed.sum() == 2


def test_bolge_tasarsa_kati_kip_ihlal_uretmez():
    # durak 1 bölgesi x=20'de başlar, 3 kutusu var ama bölgeye 2'si sığar;
    # üçüncüsü kabin tarafına düşer. Katı kip, durak 2 kutularını bunun önüne
    # koymaz; plan eksik ama ihlalsiz olur.
    inst = _kup((40, 10, 10), [1, 1, 1, 2, 2])
    p = decode(inst, np.arange(5), np.zeros(5, int), strict=True, zone_scale=1.0)
    r = check(inst, p.placed, p.pos, p.size, p.orient)
    assert r.geometric_ok and not r.blocked
    assert p.placed[:2].all() and p.placed.sum() == 3


@pytest.mark.parametrize("c", range(1, 8))
@pytest.mark.parametrize("olcek", [0.6, 1.0])
def test_bolge_kati_kipte_ihlalsiz(c, olcek):
    inst = add_synthetic_constraints(load_br(c, 3), seed=c)
    rng = np.random.default_rng(c)
    order = rng.permutation(inst.n)
    pref = inst.allowed_orientations().argmax(axis=1)[order]
    p = decode(inst, order, pref, min_support=0.8, strict=True, zone_scale=olcek)
    r = check(inst, p.placed, p.pos, p.size, p.orient, min_support=0.8)
    assert r.geometric_ok and not r.blocked and not r.on_fragile and not r.overloaded
    assert r.total_weight <= inst.max_weight + 1e-6
