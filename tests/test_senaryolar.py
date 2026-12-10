"""Elle hazırlanmış senaryolar (Hedef 1).

Her senaryoda beklenen yerleşim ve ihlaller elle hesaplandı. Test, dekoderin
hem yerleşimi hem ihlal ölçümünü bu beklentiyle karşılaştırır; ardından aynı
yerleşimi bağımsız kontrolcüyle de denetler. test_decoder.py içindeki 10 elle
senaryo ile birlikte toplam 50 senaryo eder.

Dekoderin kuralı: kutular verilen sırayla, (x, z, y) sözlük sırasına göre ilk
uygun uç noktaya konur; önce tercih edilen yönelim, sonra diğer izinli
yönelimler (artan indeksle) denenir. Böylece kasa kabin tarafından başlayarak
sütun sütun doldurulur.
"""
import numpy as np
import pytest

from kutuga.decoder import decode
from kutuga.instance import Instance
from kutuga.validate import check

K10 = (10, 10, 10)
YALNIZ_H = (False, False, True)  # yalnız 3. boyut dikey olabilir

SENARYOLAR = [
    # --- geometri ---
    dict(ad="sıra: üç küp yan yana", kasa=(30, 10, 10), kutular=[K10] * 3,
         poz={0: (0, 0, 0), 1: (10, 0, 0), 2: (20, 0, 0)}, doluluk=1.0),
    dict(ad="sütun sütun doldurma", kasa=(20, 10, 20), kutular=[K10] * 4,
         poz={0: (0, 0, 0), 1: (0, 0, 10), 2: (10, 0, 0), 3: (10, 0, 10)}),
    dict(ad="hiçbir yönelimde sığmayan kutu", kasa=(10, 10, 10), kutular=[(11, 5, 5)],
         poz={0: None}),
    dict(ad="her boyutu yükseklikten büyük kutu", kasa=(20, 20, 5), kutular=[(10, 10, 20)],
         poz={0: None}),
    dict(ad="tercih edilen yönelim 0", kasa=(30, 30, 30), kutular=[(10, 20, 5)], pref=[0],
         poz={0: (0, 0, 0)}, boyut={0: (10, 20, 5)}),
    dict(ad="tercih edilen yönelim 3", kasa=(30, 30, 30), kutular=[(10, 20, 5)], pref=[3],
         poz={0: (0, 0, 0)}, boyut={0: (5, 10, 20)}),
    dict(ad="tercih sığmazsa sıradaki yönelim", kasa=(10, 30, 30), kutular=[(20, 10, 5)], pref=[0],
         poz={0: (0, 0, 0)}, boyut={0: (10, 20, 5)}),
    dict(ad="dikey izni yalnız 1. boyutta", kasa=(30, 30, 30), kutular=[(20, 10, 5)],
         dikey=[(True, False, False)], pref=[0], poz={0: (0, 0, 0)}, boyut={0: (10, 5, 20)}),
    dict(ad="2x2x2 tam doluluk", kasa=(20, 20, 20), kutular=[K10] * 8,
         poz_kume={(x, y, z) for x in (0, 10) for y in (0, 10) for z in (0, 10)}, doluluk=1.0),
    dict(ad="tek katta y yönünde ikinci kutu", kasa=(10, 20, 10), kutular=[K10] * 2,
         poz={0: (0, 0, 0), 1: (0, 10, 0)}),
    dict(ad="boşluğu tam dolduran küçük kutu", kasa=(20, 10, 10), kutular=[(15, 10, 10), (5, 10, 10)],
         dikey=[YALNIZ_H] * 2, poz={0: (0, 0, 0), 1: (15, 0, 0)}, doluluk=1.0),
    dict(ad="boşluğa sığmayan kutu", kasa=(20, 10, 10), kutular=[(15, 10, 10), (6, 10, 10)],
         dikey=[YALNIZ_H] * 2, poz={0: (0, 0, 0), 1: None}),
    dict(ad="%50 destek, eşik 0,5", kasa=(20, 10, 20), kutular=[K10, (20, 10, 5)],
         dikey=[(True,) * 3, YALNIZ_H], ms=0.5, poz={0: (0, 0, 0), 1: (0, 0, 10)}),
    dict(ad="iki kutunun birlikte tam desteği", kasa=(20, 10, 15), kutular=[K10, K10, (20, 10, 5)],
         dikey=[(True,) * 3, (True,) * 3, YALNIZ_H], ms=1.0,
         poz={0: (0, 0, 0), 1: (10, 0, 0), 2: (0, 0, 10)}),
    dict(ad="doluluk oranı; z, y'den önce gelir", kasa=(20, 20, 20), kutular=[K10] * 2,
         doluluk=0.25, poz={0: (0, 0, 0), 1: (0, 10, 0)}),
    # --- teslimat sırası ---
    dict(ad="aynı durak üst üste", kasa=(10, 10, 20), kutular=[K10] * 2, durak=[1, 1],
         poz={0: (0, 0, 0), 1: (0, 0, 10)}),
    dict(ad="doğru sıralı sütun", kasa=(10, 10, 30), kutular=[K10] * 3, durak=[3, 2, 1],
         poz={0: (0, 0, 0), 1: (0, 0, 10), 2: (0, 0, 20)}),
    dict(ad="ters sıralı sütun", kasa=(10, 10, 30), kutular=[K10] * 3, durak=[1, 2, 3],
         poz={0: (0, 0, 0), 1: (0, 0, 10), 2: (0, 0, 20)}, bloke={0, 1}),
    dict(ad="ters sıralı sıra (kapıya doğru)", kasa=(30, 10, 10), kutular=[K10] * 3, durak=[1, 2, 3],
         poz={0: (0, 0, 0), 1: (10, 0, 0), 2: (20, 0, 0)}, bloke={0, 1}),
    dict(ad="doğru sıralı sıra", kasa=(30, 10, 10), kutular=[K10] * 3, durak=[3, 2, 1],
         poz={0: (0, 0, 0), 1: (10, 0, 0), 2: (20, 0, 0)}),
    dict(ad="yan yana kutular birbirini bloke etmez", kasa=(10, 20, 10), kutular=[K10] * 2,
         durak=[1, 2], poz={0: (0, 0, 0), 1: (0, 10, 0)}),
    dict(ad="katı kip başka uç noktaya kaçar", kasa=(20, 20, 10), kutular=[K10] * 3,
         durak=[1, 2, 2], kati=True, poz={0: (0, 0, 0), 1: (0, 10, 0), 2: (10, 10, 0)}),
    dict(ad="katı kip, son inen önce yüklenir", kasa=(30, 10, 10), kutular=[K10] * 3,
         durak=[1, 2, 3], sira=[2, 1, 0], kati=True,
         poz={2: (0, 0, 0), 1: (10, 0, 0), 0: (20, 0, 0)}),
    dict(ad="karışık durak sırası", kasa=(30, 10, 10), kutular=[K10] * 3, durak=[2, 1, 3],
         poz={0: (0, 0, 0), 1: (10, 0, 0), 2: (20, 0, 0)}, bloke={0, 1}),
    dict(ad="katı kip, önce inen alttaysa üste kutu konmaz", kasa=(10, 10, 20), kutular=[K10] * 2,
         durak=[2, 1], sira=[1, 0], kati=True, poz={1: (0, 0, 0), 0: None}),
    # --- kırılganlık ---
    dict(ad="kırılgan kutu üstte", kasa=(10, 10, 20), kutular=[K10] * 2, kirilgan=[False, True],
         poz={0: (0, 0, 0), 1: (0, 0, 10)}),
    dict(ad="ortadaki kutu kırılgan", kasa=(10, 10, 30), kutular=[K10] * 3,
         kirilgan=[False, True, False], poz={0: (0, 0, 0), 1: (0, 0, 10), 2: (0, 0, 20)},
         kirilgan_ustu={2}),
    dict(ad="katı kip kırılganın yanına koyar", kasa=(20, 10, 20), kutular=[K10] * 2,
         kirilgan=[True, False], kati=True, poz={0: (0, 0, 0), 1: (10, 0, 0)}),
    # --- toplam ağırlık ---
    dict(ad="ağırlık sınıra tam eşit", kasa=(20, 10, 10), kutular=[K10] * 2, agirlik=[5, 5],
         max_agirlik=10, poz={0: (0, 0, 0), 1: (10, 0, 0)}),
    dict(ad="katı kip ağır kutuyu atlar, hafifi alır", kasa=(30, 10, 10), kutular=[K10] * 3,
         agirlik=[8, 5, 2], max_agirlik=10, kati=True, poz={0: (0, 0, 0), 1: None, 2: (10, 0, 0)}),
    dict(ad="yumuşak kip ağırlık aşımı", kasa=(20, 10, 10), kutular=[K10] * 2, agirlik=[8, 5],
         max_agirlik=10, poz={0: (0, 0, 0), 1: (10, 0, 0)}, asim=3.0),
    # --- yük taşıma ---
    dict(ad="alttaki kutu aşırı yüklü", kasa=(10, 10, 30), kutular=[K10] * 3, agirlik=[10, 10, 10],
         kapasite=[15, np.inf, np.inf], poz={0: (0, 0, 0), 1: (0, 0, 10), 2: (0, 0, 20)},
         asiri={0}, yuk={0: 20, 1: 10, 2: 0}),
    dict(ad="yük kapasiteye tam eşit", kasa=(10, 10, 30), kutular=[K10] * 3, agirlik=[10, 10, 10],
         kapasite=[20, np.inf, np.inf], poz={0: (0, 0, 0), 1: (0, 0, 10), 2: (0, 0, 20)}),
    dict(ad="katı kip aşırı yükü reddeder", kasa=(10, 10, 30), kutular=[K10] * 3,
         agirlik=[10, 10, 10], kapasite=[15, np.inf, np.inf], kati=True,
         poz={0: (0, 0, 0), 1: (0, 0, 10), 2: None}),
    dict(ad="yük temas alanına göre bölünür", kasa=(20, 10, 15), kutular=[K10, K10, (20, 10, 5)],
         dikey=[(True,) * 3, (True,) * 3, YALNIZ_H], agirlik=[1, 1, 10], kapasite=[4, 6, np.inf],
         poz={0: (0, 0, 0), 1: (10, 0, 0), 2: (0, 0, 10)}, asiri={0}, yuk={0: 5, 1: 5}),
    dict(ad="yük zincirleme iner", kasa=(10, 10, 30), kutular=[K10] * 3, agirlik=[1, 2, 4],
         kapasite=[100, 100, 100], poz={0: (0, 0, 0), 1: (0, 0, 10), 2: (0, 0, 20)},
         yuk={0: 6, 1: 4, 2: 0}),
    dict(ad="ağırlıksız kutu yük bindirmez", kasa=(10, 10, 20), kutular=[K10] * 2, agirlik=[10, 0],
         kapasite=[0, np.inf], poz={0: (0, 0, 0), 1: (0, 0, 10)}, yuk={0: 0}),
    dict(ad="iki sütunda yükler", kasa=(20, 10, 20), kutular=[K10] * 4, agirlik=[1, 1, 1, 1],
         kapasite=[10, 10, 10, 10], poz={0: (0, 0, 0), 1: (0, 0, 10), 2: (10, 0, 0), 3: (10, 0, 10)},
         yuk={0: 1, 1: 0, 2: 1, 3: 0}),
    # --- birleşik ---
    dict(ad="kırılgan ve bloke birlikte", kasa=(10, 10, 20), kutular=[K10] * 2, durak=[1, 2],
         kirilgan=[True, False], poz={0: (0, 0, 0), 1: (0, 0, 10)}, bloke={0}, kirilgan_ustu={1}),
    dict(ad="katı kipte kırılgan ve bloke", kasa=(10, 10, 20), kutular=[K10] * 2, durak=[1, 2],
         kirilgan=[True, False], kati=True, poz={0: (0, 0, 0), 1: None}),
]


def _kur(s):
    n = len(s["kutular"])
    return Instance(
        s["ad"], np.array(s["kasa"]), np.array(s["kutular"]),
        np.array(s.get("dikey", [(True, True, True)] * n)),
        weight=np.array(s.get("agirlik", [0.0] * n), dtype=float),
        fragile=np.array(s.get("kirilgan", [False] * n)),
        stop=np.array(s.get("durak", [1] * n)),
        load_cap=np.array(s.get("kapasite", [np.inf] * n), dtype=float),
        max_weight=s.get("max_agirlik", np.inf),
    )


def test_senaryo_sayisi():
    assert len(SENARYOLAR) == 40


@pytest.mark.parametrize("s", SENARYOLAR, ids=[s["ad"] for s in SENARYOLAR])
def test_senaryo(s):
    inst = _kur(s)
    n = inst.n
    order = s.get("sira", list(range(n)))
    pref = s.get("pref", [0] * n)
    ms = s.get("ms", 0.0)
    pl = decode(inst, order, pref, strict=s.get("kati", False), min_support=ms)

    for i, beklenen in s.get("poz", {}).items():
        if beklenen is None:
            assert not pl.placed[i], f"kutu {i} yerleşmemeliydi"
        else:
            assert pl.placed[i], f"kutu {i} yerleşmeliydi"
            assert tuple(pl.pos[i]) == beklenen, f"kutu {i}"
    if "poz_kume" in s:
        assert pl.placed.all()
        assert {tuple(p) for p in pl.pos} == s["poz_kume"]
    for i, b in s.get("boyut", {}).items():
        assert tuple(pl.size[i]) == b
    if "doluluk" in s:
        assert pl.volume_util == pytest.approx(s["doluluk"])

    bloke = s.get("bloke", set())
    kir = s.get("kirilgan_ustu", set())
    asiri = s.get("asiri", set())
    assert set(np.flatnonzero(pl.blocked)) == bloke
    assert set(np.flatnonzero(pl.on_fragile)) == kir
    assert set(np.flatnonzero(pl.overloaded)) == asiri
    assert pl.weight_excess == pytest.approx(s.get("asim", 0.0))
    for i, y in s.get("yuk", {}).items():
        assert pl.load[i] == pytest.approx(y)

    r = check(inst, pl.placed, pl.pos, pl.size, pl.orient, min_support=ms)
    assert r.geometric_ok
    assert r.blocked == bloke and r.on_fragile == kir and r.overloaded == asiri
    for i, y in s.get("yuk", {}).items():
        assert r.load[i] == pytest.approx(y)
