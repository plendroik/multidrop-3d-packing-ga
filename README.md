# multidrop-3d-packing-ga

Teslimat sırası, ağırlık ve kırılganlık kısıtlı 3B kutu paketleme için genetik
algoritma motoru (Python paketi: `kutuga`). TÜBİTAK 2209-A önerisinin ve bitirme projesinin kodu.
Taban çizgisi olarak kullanılan TEKNOFEST prototipi ayrı depoda:
[teknofest-linehaul-3Dpacking-kutulama](https://github.com/plendroik/teknofest-linehaul-3Dpacking-kutulama).

## Durum

İP 1 (dekoder) başladı. Hazır olanlar:

- `kutuga/br.py`: OR-Library BR1-BR7 okuyucu (700 örnek, `data/br/`).
- `kutuga/decoder.py`: Numba ile derlenen uç nokta dekoderi. Kromozom (sıra +
  tercih edilen yönelim) alır, kutuları (x, z, y) sırasına göre en küçük uygun
  uç noktaya koyar. Çakışma, kasa sınırı ve isteğe bağlı destek oranı sert
  kısıttır. Teslimat sırası, kırılganlık ve ağırlık yumuşak kipte ölçülür, katı
  kipte ihlal yaratan yerleşim reddedilir.
- `kutuga/validate.py`: dekoderden bağımsız, düz Python kontrolcü. Testler
  dekoder çıktısını bununla karşılaştırır.

## Çalıştırma

```bash
python -m pytest -q                     # testler
python scripts/bench_decoder.py         # 700 BR örneğinde hız ve taban çizgisi
python scripts/bench_decoder.py --support 1.0
```

Gereken paketler: `numpy`, `numba`, `pytest`. İlk çalıştırmada Numba derlemesi
birkaç saniye sürer, sonra önbellekten yüklenir.

## İlk ölçümler (2026-12-10, 32 çekirdekli makine, tek çekirdek)

| | Değer |
|---|---|
| Ortalama çözümleme süresi, 700 BR örneği (ort. 136 kutu) | 2,6 ms |
| En kötü çözümleme süresi (BR1, 476 kutu) | 89 ms |
| Prototip motoru, aynı örnekler (106-112 kutu) | yaklaşık 1.000 ms |
| Hacme göre azalan sıra, GA yok, destek şartı yok | %81,6 ortalama hacim |
| Aynısı, tam destek şartıyla (min_support = 1,0) | %78,5 ortalama hacim |

Önerideki Hedef 1 eşiği "150 kutuda ortalama 50 ms" idi.

## Teslimat sırası kuralı

x ekseni kapıya doğru artar. Bir kutunun üstünde (xy izdüşümü kesişen ve daha
yüksekte) ya da önünde (yz izdüşümü kesişen ve kapıya daha yakın) daha sonraki
bir durakta inecek kutu varsa o kutu bloke sayılır (Junqueira vd., 2012a).
İhlal ölçüsü bloke kutu sayısıdır.

## Henüz olmayanlar

- Destek yüzeyine binen ağırlık (yük taşıma) kısıtı.
- Hedef 1'in istediği 50 elle hazırlanmış senaryonun tamamı (şu an 10 tane).
- GA operatörleri (İP 2), rota katmanı (İP 3).

## Lisans

MIT.
