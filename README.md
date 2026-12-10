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

## İP 2: GA ve ön deneme

`kutuga/ga.py` dört yapılandırmayı tek motorda çalıştırır: standart (turnuva,
OX1, takas ve yönelim mutasyonu, elitizm), hibrit (p = 0,7 turnuva, kalanı sıra
tabanlı rulet; p değeri İP 4'te ayarlanacak), durak (durak tohumlaması, durak
içi takas, durak bloğu taşıma) ve onerilen (ikisi birlikte). Gen = (kutu,
yönelim); yönelim çaprazlamada kutusuyla taşınır.

Ön deneme (ayar kümesi: her sınıftan 99 ve 100 numaralı örnekler, 14 örnek;
5.000 değerlendirme; kısıtlı örneklerde 5 durak ve destek 0,8; 3 tekrar):

| | Standart | Önerilen |
|---|---|---|
| Kısıtsız, rastgele başlangıç | %80,7 | |
| Kısıtsız, sezgisel tohumlu | %88,2 | |
| Kısıtlı, ceza kipi | %34,1 | %40,6 |
| Kısıtlı, katı kip | %51,2 | %58,1 |
| Kısıtlı, katı kip + sezgisel tohum | %61,1 | %60,8 |

GA'sız taban çizgileri: kısıtsız hacim sıralı %84,5; kısıtlı durak + hacim
sıralı %47,1. Bir çalıştırma ortalama 40-50 saniye sürer.

Bu sonuçlara göre varsayılanlar: katı kip değerlendirme ve dört yapılandırmada
da sezgisel tohumlama. Bu ayarda önerilen GA'nın standart GA'ya üstünlüğü
görülmedi; durak duyarlı operatörler yeniden tasarlanacak. Çalıştırma:
`python scripts/deneme_ip2.py`, `python scripts/deneme_kip.py`.

## Sıradaki

- İP 2: durak duyarlı operatörlerin yeniden tasarımı (güçlü taban çizgisini geçecek biçimde).
- İP 3: rota katmanı.

## Lisans

MIT.
