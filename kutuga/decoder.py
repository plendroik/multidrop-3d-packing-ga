"""Uç nokta (extreme point) tabanlı 3B yerleştirme dekoderi.

Kromozom = (yerleştirme sırası, her sıra konumu için tercih edilen yönelim).
Dekoder kutuları sırayla ele alır ve her birini, sözlük sırasına göre
(x, z, y) en küçük uygun uç noktaya yerleştirir: önce ön duvara (kabin
tarafı) yakın, sonra alçak, sonra sol. Uç noktalar Crainic vd. (2008)'deki
gibi yeni kutunun üç köşesinden -x, -y, -z yönlerine izdüşürülerek üretilir.

Kısıtlar
--------
* Sert (her zaman): kasa sınırları, çakışmama, isteğe bağlı en az destek oranı.
* Ölçülen (yumuşak kip) / reddedilen (katı kip):
    - kırılganlık: kırılgan kutunun üst yüzüne başka kutu basamaz,
    - teslimat sırası: bir kutunun üstünde (xy izdüşümü kesişen ve daha
      yüksekte) ya da önünde (yz izdüşümü kesişen ve kapıya daha yakın)
      daha sonraki bir durakta inecek kutu bulunamaz (Junqueira vd., 2012a),
    - toplam ağırlık kapasitesi,
    - yük taşıma: bir kutunun üstüne binen toplam ağırlık, o kutunun taşıma
      kapasitesini aşamaz. Her kutu kendi ağırlığını ve üstündeki yükü,
      altındaki kutulara temas alanı oranında aktarır; yük zemine kadar
      zincirleme iner.

Yumuşak kipte ihlaller sayılır ve uygunluk fonksiyonunda cezalandırılır;
katı kipte ihlal yaratacak yerleşim seçilmez, hiçbir uygun yer yoksa kutu
yerleşmeyenler listesine düşer.

Yük taşıma etkinken (en az bir kutunun kapasitesi sonluysa) bir kutu, daha
önce yerleşmiş bir kutunun alt yüzüne üstten temas edecek biçimde araya
sokulamaz. Gerçek yüklemede kutular aşağıdan yukarı dizilir; bu kural ayrıca
yük yollarının yerleşimden sonra değişmemesini sağlar.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .instance import ORIENTATIONS, Instance

TOL = 1e-6
ORI = ORIENTATIONS  # numba bunu derleme anında sabit olarak dondurur


@dataclass
class Placement:
    """Dekoder çıktısı. Diziler kutu indeksine göredir (sıra değil)."""

    placed: np.ndarray  # (n,) bool
    pos: np.ndarray  # (n, 3) sol-alt-arka köşe
    size: np.ndarray  # (n, 3) yönlendirilmiş boyutlar
    orient: np.ndarray  # (n,) yönelim indeksi, -1 = yerleşmedi
    blocked: np.ndarray  # (n,) bool: teslimat sırası ihlali olan kutu
    on_fragile: np.ndarray  # (n,) bool: kırılgan kutunun üstüne basan kutu
    overloaded: np.ndarray  # (n,) bool: taşıma kapasitesi aşılan kutu
    load: np.ndarray  # (n,) kutunun üstüne binen toplam ağırlık
    weight_excess: float
    volume_util: float

    @property
    def n_placed(self) -> int:
        return int(self.placed.sum())

    @property
    def n_blocked(self) -> int:
        return int(self.blocked.sum())

    @property
    def n_fragile_viol(self) -> int:
        return int(self.on_fragile.sum())

    @property
    def n_overloaded(self) -> int:
        return int(self.overloaded.sum())


@njit(cache=True)
def _overlap_1d(a0, a1, b0, b1):
    """[a0,a1) ile [b0,b1) kesişim uzunluğu (çok küçükse 0)."""
    v = min(a1, b1) - max(a0, b0)
    return v if v > TOL else 0.0


@njit(cache=True)
def _ep_less(ax, ay, az, bx, by, bz, mode):
    """Uç nokta önceliği: mode 0 = (x, z, y), mode 1 = (z, x, y) sözlük sırası."""
    if mode == 1:
        if az < bz - TOL:
            return True
        if az > bz + TOL:
            return False
        if ax < bx - TOL:
            return True
        if ax > bx + TOL:
            return False
        return ay < by - TOL
    if ax < bx - TOL:
        return True
    if ax > bx + TOL:
        return False
    if az < bz - TOL:
        return True
    if az > bz + TOL:
        return False
    return ay < by - TOL


@njit(cache=True)
def _inside_any(X, Y, Z, k, px, py, pz, sx, sy, sz):
    """Nokta, yerleşmiş bir kutunun yarı açık hacmi içinde mi?
    (İçindeyse oraya konacak her kutu o kutuyla çakışır.)"""
    for j in range(k):
        if (px[j] - TOL <= X < px[j] + sx[j] - TOL
                and py[j] - TOL <= Y < py[j] + sy[j] - TOL
                and pz[j] - TOL <= Z < pz[j] + sz[j] - TOL):
            return True
    return False


@njit(cache=True)
def _project(X, Y, Z, axis, k, px, py, pz, sx, sy, sz):
    """Noktayı -axis yönünde ilk engele (kutu yüzü ya da duvar) kadar kaydırır."""
    best = 0.0
    for j in range(k):
        if axis == 0:
            if (py[j] - TOL <= Y < py[j] + sy[j] - TOL and pz[j] - TOL <= Z < pz[j] + sz[j] - TOL):
                f = px[j] + sx[j]
                if f <= X + TOL and f > best:
                    best = f
        elif axis == 1:
            if (px[j] - TOL <= X < px[j] + sx[j] - TOL and pz[j] - TOL <= Z < pz[j] + sz[j] - TOL):
                f = py[j] + sy[j]
                if f <= Y + TOL and f > best:
                    best = f
        else:
            if (px[j] - TOL <= X < px[j] + sx[j] - TOL and py[j] - TOL <= Y < py[j] + sy[j] - TOL):
                f = pz[j] + sz[j]
                if f <= Z + TOL and f > best:
                    best = f
    return best


@njit(cache=True)
def _decode_core(order, orient_pref, dims, allowed, weight, fragile, stop, load_cap,
                 L, W, H, max_weight, min_support, strict, ep_mode, zs):
    n = dims.shape[0]
    use_load = False
    for i in range(n):
        if load_cap[i] < np.inf:
            use_load = True
            break
    # yerleşmiş kutular, yerleştirme sırasına göre "yuva" (slot) indeksli
    px = np.empty(n)
    py = np.empty(n)
    pz = np.empty(n)
    sx = np.empty(n)
    sy = np.empty(n)
    sz = np.empty(n)
    pid = np.empty(n, dtype=np.int64)
    ld = np.zeros(n)  # yuvanın üstüne binen yük
    k = 0
    # yük yolları: yuva s'nin destekçileri sup_t[sup_ptr[s]:sup_ptr[s+1]], payları sup_f
    sup_ptr = np.zeros(n + 1, dtype=np.int64)
    nsup = n * n if use_load else 1
    sup_t = np.empty(nsup, dtype=np.int64)
    sup_f = np.empty(nsup)
    zord = np.empty(n, dtype=np.int64)  # yuvalar, alt z'ye göre azalan
    delta = np.zeros(n)
    cs_t = np.empty(n, dtype=np.int64)  # aday yerleşimin destekçileri
    cs_a = np.empty(n)
    # çıktılar (kutu indeksine göre)
    placed = np.zeros(n, dtype=np.bool_)
    pos = np.zeros((n, 3))
    size = np.zeros((n, 3))
    orient = -np.ones(n, dtype=np.int64)
    blocked = np.zeros(n, dtype=np.bool_)
    on_fragile = np.zeros(n, dtype=np.bool_)
    overloaded = np.zeros(n, dtype=np.bool_)
    total_w = 0.0
    weight_excess = 0.0
    # uç noktalar, (x, z, y) sırasına göre sıralı tutulur
    cap = 6 * n + 8
    ex = np.empty(cap)
    ey = np.empty(cap)
    ez = np.empty(cap)
    ex[0] = 0.0
    ey[0] = 0.0
    ez[0] = 0.0
    ne = 1
    # durak bölgeleri: her bölgenin başlangıcına (zs, 0, 0) uç noktası
    use_zone = False
    for i in range(n):
        if zs[i] > TOL:
            use_zone = True
            X = zs[i]
            dup = False
            ins = ne
            for e in range(ne):
                if abs(ex[e] - X) <= TOL and ey[e] <= TOL and ez[e] <= TOL:
                    dup = True
                    break
                if ins == ne and _ep_less(X, 0.0, 0.0, ex[e], ey[e], ez[e], ep_mode):
                    ins = e
            if dup or X >= L - TOL:
                continue
            for e in range(ne, ins, -1):
                ex[e] = ex[e - 1]
                ey[e] = ey[e - 1]
                ez[e] = ez[e - 1]
            ex[ins] = X
            ey[ins] = 0.0
            ez[ins] = 0.0
            ne += 1
    ori_try = np.empty(6, dtype=np.int64)
    new_blk = np.empty(n, dtype=np.int64)
    new_frg = np.empty(n, dtype=np.int64)

    for t in range(n):
        b = order[t]
        wb = weight[b]
        if strict and total_w + wb > max_weight + TOL:
            continue
        # denenecek yönelimler: önce tercih edilen, sonra diğer izinliler
        no = 0
        p = orient_pref[t]
        if allowed[b, p]:
            ori_try[no] = p
            no += 1
        for o in range(6):
            if o != p and allowed[b, o]:
                ori_try[no] = o
                no += 1

        found = False
        bx = by = bz = 0.0
        ba = bb = bc = 0.0
        bo = -1
        b_selfblk = False
        b_onfrag = False
        b_nblk = 0
        b_nfrg = 0
        b_ncs = 0
        b_area = 1.0
        zb = zs[b]
        for pe in range(ne * (2 if use_zone else 1)):
            # bölge kipinde önce kutunun bölgesindeki (x >= zs) uç noktalar, sonra diğerleri
            e = pe % ne
            if use_zone:
                if (pe < ne) != (ex[e] >= zb - TOL):
                    continue
            X = ex[e]
            Y = ey[e]
            Z = ez[e]
            for oi in range(no):
                o = ori_try[oi]
                a = dims[b, ORI[o, 0]]
                bw = dims[b, ORI[o, 1]]
                c = dims[b, ORI[o, 2]]
                if X + a > L + TOL or Y + bw > W + TOL or Z + c > H + TOL:
                    continue
                ok = True
                for j in range(k):
                    if (_overlap_1d(X, X + a, px[j], px[j] + sx[j]) > 0.0
                            and _overlap_1d(Y, Y + bw, py[j], py[j] + sy[j]) > 0.0
                            and _overlap_1d(Z, Z + c, pz[j], pz[j] + sz[j]) > 0.0):
                        ok = False
                        break
                if not ok:
                    continue
                # alttaki temas yüzeyleri: destek, kırılganlık, yük yolu
                onfrag = False
                ncs = 0
                area = 0.0
                if Z > TOL:
                    for j in range(k):
                        if abs(pz[j] + sz[j] - Z) <= TOL:
                            ov = (_overlap_1d(X, X + a, px[j], px[j] + sx[j])
                                  * _overlap_1d(Y, Y + bw, py[j], py[j] + sy[j]))
                            if ov > 0.0:
                                area += ov
                                cs_t[ncs] = j
                                cs_a[ncs] = ov
                                ncs += 1
                                if fragile[pid[j]]:
                                    onfrag = True
                    if min_support > 0.0 and area < min_support * a * bw - TOL:
                        continue
                # üstteki temas yüzeyleri: daha önce yerleşmiş kutunun altına girme
                nf = 0
                under = False
                for j in range(k if (use_load or fragile[b]) else 0):
                    if (abs(pz[j] - (Z + c)) <= TOL
                            and _overlap_1d(X, X + a, px[j], px[j] + sx[j]) > 0.0
                            and _overlap_1d(Y, Y + bw, py[j], py[j] + sy[j]) > 0.0):
                        under = True
                        if fragile[b]:
                            new_frg[nf] = pid[j]
                            nf += 1
                if use_load and under:
                    continue
                if strict and (onfrag or nf > 0):
                    continue
                # teslimat sırası: üst/alt (xy) ve ön/arka (yz) ilişkileri
                selfblk = False
                nb = 0
                sb = stop[b]
                for j in range(k):
                    q = pid[j]
                    sq = stop[q]
                    if sq == sb:
                        continue
                    oxy = (_overlap_1d(X, X + a, px[j], px[j] + sx[j]) > 0.0
                           and _overlap_1d(Y, Y + bw, py[j], py[j] + sy[j]) > 0.0)
                    oyz = (_overlap_1d(Y, Y + bw, py[j], py[j] + sy[j]) > 0.0
                           and _overlap_1d(Z, Z + c, pz[j], pz[j] + sz[j]) > 0.0)
                    if sb > sq:
                        # yeni kutu daha sonra iniyor: j'nin üstünde ya da önündeyse j bloke
                        if ((oxy and Z >= pz[j] + sz[j] - TOL)
                                or (oyz and X >= px[j] + sx[j] - TOL)):
                            if not blocked[q]:
                                new_blk[nb] = q
                                nb += 1
                    else:
                        # j daha sonra iniyor: j yeni kutunun üstünde ya da önündeyse yeni kutu bloke
                        if ((oxy and pz[j] >= Z + c - TOL)
                                or (oyz and px[j] >= X + a - TOL)):
                            selfblk = True
                if strict and (selfblk or nb > 0):
                    continue
                # yük taşıma: yeni ağırlığı yük yolları boyunca aşağı dağıt
                if use_load and ncs > 0 and wb > 0.0:
                    for i in range(ncs):
                        delta[cs_t[i]] += wb * cs_a[i] / area
                    for zi in range(k):
                        s = zord[zi]
                        if delta[s] > 0.0:
                            for r in range(sup_ptr[s], sup_ptr[s + 1]):
                                delta[sup_t[r]] += delta[s] * sup_f[r]
                    if strict:
                        over = False
                        for s in range(k):
                            if delta[s] > 0.0 and ld[s] + delta[s] > load_cap[pid[s]] + TOL:
                                over = True
                                break
                        if over:
                            for s in range(k):
                                delta[s] = 0.0
                            continue
                found = True
                bx = X
                by = Y
                bz = Z
                ba = a
                bb = bw
                bc = c
                bo = o
                b_selfblk = selfblk
                b_onfrag = onfrag
                b_nblk = nb
                b_nfrg = nf
                b_ncs = ncs
                b_area = area
                break
            if found:
                break

        if not found:
            continue

        # yerleştir
        px[k] = bx
        py[k] = by
        pz[k] = bz
        sx[k] = ba
        sy[k] = bb
        sz[k] = bc
        pid[k] = b
        placed[b] = True
        pos[b, 0] = bx
        pos[b, 1] = by
        pos[b, 2] = bz
        size[b, 0] = ba
        size[b, 1] = bb
        size[b, 2] = bc
        orient[b] = bo
        on_fragile[b] = b_onfrag
        for i in range(b_nfrg):
            on_fragile[new_frg[i]] = True
        if b_selfblk:
            blocked[b] = True
        for i in range(b_nblk):
            blocked[new_blk[i]] = True
        total_w += wb
        if total_w > max_weight + TOL:
            weight_excess = total_w - max_weight
        if use_load:
            for s in range(k):
                if delta[s] > 0.0:
                    ld[s] += delta[s]
                    delta[s] = 0.0
                    if ld[s] > load_cap[pid[s]] + TOL:
                        overloaded[pid[s]] = True
            # yeni yuvanın yük yolu
            base = sup_ptr[k]
            for i in range(b_ncs):
                sup_t[base + i] = cs_t[i]
                sup_f[base + i] = cs_a[i] / b_area
            sup_ptr[k + 1] = base + b_ncs
            # zord'a alt z'ye göre azalan sırada ekle
            ins = k
            for zi in range(k):
                if pz[zord[zi]] < bz:
                    ins = zi
                    break
            for zi in range(k, ins, -1):
                zord[zi] = zord[zi - 1]
            zord[ins] = k
        k += 1

        # yeni kutunun hacmine düşen uç noktaları sil
        m = 0
        for e in range(ne):
            if not (bx - TOL <= ex[e] < bx + ba - TOL
                    and by - TOL <= ey[e] < by + bb - TOL
                    and bz - TOL <= ez[e] < bz + bc - TOL):
                ex[m] = ex[e]
                ey[m] = ey[e]
                ez[m] = ez[e]
                m += 1
        ne = m

        # 6 yeni uç nokta: üç köşe x iki izdüşüm
        for r in range(6):
            if r == 0:
                X, Y, Z = bx + ba, by, bz
                Y = _project(X, Y, Z, 1, k, px, py, pz, sx, sy, sz)
            elif r == 1:
                X, Y, Z = bx + ba, by, bz
                Z = _project(X, Y, Z, 2, k, px, py, pz, sx, sy, sz)
            elif r == 2:
                X, Y, Z = bx, by + bb, bz
                X = _project(X, Y, Z, 0, k, px, py, pz, sx, sy, sz)
            elif r == 3:
                X, Y, Z = bx, by + bb, bz
                Z = _project(X, Y, Z, 2, k, px, py, pz, sx, sy, sz)
            elif r == 4:
                X, Y, Z = bx, by, bz + bc
                X = _project(X, Y, Z, 0, k, px, py, pz, sx, sy, sz)
            else:
                X, Y, Z = bx, by, bz + bc
                Y = _project(X, Y, Z, 1, k, px, py, pz, sx, sy, sz)
            if X >= L - TOL or Y >= W - TOL or Z >= H - TOL:
                continue
            if _inside_any(X, Y, Z, k, px, py, pz, sx, sy, sz):
                continue
            dup = False
            ins = ne
            for e in range(ne):
                if (abs(ex[e] - X) <= TOL and abs(ey[e] - Y) <= TOL and abs(ez[e] - Z) <= TOL):
                    dup = True
                    break
                if ins == ne and _ep_less(X, Y, Z, ex[e], ey[e], ez[e], ep_mode):
                    ins = e
            if dup or ne >= cap:
                continue
            for e in range(ne, ins, -1):
                ex[e] = ex[e - 1]
                ey[e] = ey[e - 1]
                ez[e] = ez[e - 1]
            ex[ins] = X
            ey[ins] = Y
            ez[ins] = Z
            ne += 1

    load = np.zeros(n)
    for s in range(k):
        load[pid[s]] = ld[s]
    return placed, pos, size, orient, blocked, on_fragile, overloaded, load, weight_excess


def zone_starts(inst: Instance, scale: float) -> np.ndarray:
    """Her kutu için durak bölgesinin x başlangıcı (scale = 0: bölge yok).

    Durak s'nin bölgesi, s'den sonra inen durakların toplam kutu hacminin
    konteyner kesitine (W x H) bölümünün scale katından başlar: son inen durak
    kabin duvarında (x = 0), ilk inen kapıya en yakın bölgededir."""
    n = inst.n
    if scale <= 0.0 or len(np.unique(inst.stop)) < 2:
        return np.zeros(n)
    _, W, H = (float(v) for v in inst.container)
    vol = inst.dims.prod(axis=1)
    later = np.array([vol[inst.stop > s].sum() for s in inst.stop])
    return scale * later / (W * H)


def decode(inst: Instance, order: np.ndarray, orient_pref: np.ndarray, *,
           min_support: float = 0.0, strict: bool = False,
           allowed: np.ndarray | None = None, stop_group: bool = False,
           ep_rule: str = "xzy", zone_scale: float = 0.0) -> Placement:
    """Bir kromozomu çözümler.

    order: kutu indekslerinin permütasyonu; orient_pref: her sıra konumu için
    tercih edilen yönelim (0-5). min_support: z > 0 kutular için alt yüzün en
    az ne kadarının desteklenmesi gerektiği (0 = destek şartı yok).

    stop_group: kutular önce durağa göre gruplanır (son inen önce yüklenir),
    kromozom yalnızca grup içi sırayı belirler. Durak bilgisi böylece GA
    operatörlerinden dekoderin yerleştirme kuralına taşınır.
    """
    order = np.asarray(order, dtype=np.int64)
    orient_pref = np.asarray(orient_pref, dtype=np.int64)
    if stop_group:
        g = np.argsort(-inst.stop[order], kind="stable")
        order, orient_pref = order[g], orient_pref[g]
    if allowed is None:
        allowed = inst.allowed_orientations()
    zs = zone_starts(inst, zone_scale)
    L, W, H = (float(v) for v in inst.container)
    placed, pos, size, orient, blocked, on_fragile, overloaded, load, wex = _decode_core(
        np.asarray(order, dtype=np.int64), np.asarray(orient_pref, dtype=np.int64),
        inst.dims, allowed, inst.weight, inst.fragile, inst.stop, inst.load_cap,
        L, W, H, float(inst.max_weight), float(min_support), bool(strict),
        {"xzy": 0, "zxy": 1}[ep_rule], zs)
    vol = float((size[placed].prod(axis=1)).sum()) / inst.container_volume
    return Placement(placed, pos, size, orient, blocked, on_fragile, overloaded, load,
                     float(wex), vol)
