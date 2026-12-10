# multidrop-3d-packing-ga

Teslimat sırası, ağırlık ve kırılganlık kısıtlı 3B kutu paketleme için genetik
algoritma motoru (Python paketi: `kutuga`). TÜBİTAK 2209-A önerisinin ve bitirme projesinin kodu.
Taban çizgisi olarak kullanılan TEKNOFEST prototipi ayrı depoda:
[teknofest-linehaul-3Dpacking-kutulama](https://github.com/plendroik/teknofest-linehaul-3Dpacking-kutulama).

## Durum

İP 1 (dekoder) tamam:

- `kutuga/br.py`: OR-Library BR1-BR7 okuyucu (700 örnek, `data/br/`).
- `kutuga/constraints.py`: BR örneklerine sabit tohumla ağırlık, kırılganlık,
  taşıma kapasitesi ve 5 duraklı teslimat sırası ekler (İP 4 ii).
- `kutuga/decoder.py`: Numba ile derlenen uç nokta dekoderi. Kromozom (sıra +
  tercih edilen yönelim) alır, kutuları (x, z, y) sırasına göre en küçük uygun
  uç noktaya koyar. Çakışma, kasa sınırı ve isteğe bağlı destek oranı sert
  kısıttır. Teslimat sırası, kırılganlık, toplam ağırlık ve yük taşıma yumuşak
  kipte ölçülür, katı kipte ihlal yaratan yerleşim reddedilir.
- `kutuga/validate.py`: dekoderden bağımsız, düz Python kontrolcü.
- Testler: 50 elle hazırlanmış senaryo (beklenen yerleşim ve ihlaller elle
  hesaplandı) ve dekoderi kontrolcüyle karşılaştıran rastgele testler.

## Çalıştırma

```bash
python -m pytest -q                     # testler
python scripts/bench_decoder.py         # 700 BR örneğinde hız ve taban çizgisi
python scripts/bench_decoder.py --support 1.0
python scripts/bench_kisitli.py         # sentetik kısıtlı örneklerde hız
```

Gereken paketler: `numpy`, `numba`, `pytest`. İlk çalıştırmada Numba derlemesi
birkaç saniye sürer, sonra önbellekten yüklenir.

## Ölçümler (32 çekirdekli makine, tek çekirdek)

| | Değer |
|---|---|
| Ortalama çözümleme süresi, 700 BR örneği (ort. 136 kutu) | 2,6-3,5 ms (makinenin yüküne göre) |
| En kötü çözümleme süresi (BR1, 476 kutu) | 90-130 ms |
| Sentetik kısıtlı örnekler, destek 0,8, yumuşak / katı kip | 3,3 / 3,0 ms |
| Prototip motoru, aynı örnekler (106-112 kutu) | yaklaşık 1.000 ms |
| Hacme göre azalan sıra, GA yok, destek şartı yok | %81,6 ortalama hacim |
| Aynısı, tam destek şartıyla (min_support = 1,0) | %78,5 ortalama hacim |

Önerideki Hedef 1 eşiği "150 kutuda ortalama 50 ms" idi.

## Yük taşıma modeli

Her kutu kendi ağırlığını ve üstündeki yükü, altındaki kutulara temas alanı
oranında aktarır; yük zemine kadar zincirleme iner. Bir kutunun üstüne binen
yük taşıma kapasitesini aşarsa ihlal sayılır. Yük kısıtı açıkken bir kutu,
daha önce yerleşmiş bir kutunun alt yüzüne temas edecek biçimde araya
sokulamaz (gerçek yükleme aşağıdan yukarı yapılır).

## Teslimat sırası kuralı

x ekseni kapıya doğru artar. Bir kutunun üstünde (xy izdüşümü kesişen ve daha
yüksekte) ya da önünde (yz izdüşümü kesişen ve kapıya daha yakın) daha sonraki
bir durakta inecek kutu varsa o kutu bloke sayılır (Junqueira vd., 2012a).
İhlal ölçüsü bloke kutu sayısıdır.

## Sıradaki

- İP 2: standart GA (karşılaştırma tabanı), hibrit seçilim, durak duyarlı operatörler.
- İP 3: rota katmanı.

## Lisans

MIT.
