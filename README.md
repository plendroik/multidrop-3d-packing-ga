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

## İP 2: ablasyon (2026-12-11)

Kısıtlı ayar kümesi (14 örnek, 5 durak, destek 0,8), katı kip, sezgisel tohum
açık, 5 tekrar. Fark: örnek başına tekrar ortalamasının standart GA'dan farkı
(puan); p: eşleştirilmiş Wilcoxon işaretli sıralar testi (14 örnek).

| Varyant | Bütçe | Ort. hacim | Fark | p |
|---|---|---|---|---|
| standart | 5.000 | %61,12 | | |
| + hibrit seçilim (p = 0,7) | 5.000 | %60,67 | -0,45 | 0,15 |
| + durak tohumu | 5.000 | %61,10 | -0,01 | 0,43 |
| + durak içi takas | 5.000 | %60,36 | -0,76 | 0,19 |
| + blok taşıma | 5.000 | %60,87 | -0,25 | 0,58 |
| + iki durak hamlesi | 5.000 | %61,42 | +0,30 | 0,10 |
| durak (tohum + hamleler) | 5.000 | %61,42 | +0,30 | 0,43 |
| önerilen | 5.000 | %60,53 | -0,59 | 0,33 |
| + durak duyarlı çaprazlama | 5.000 | %60,19 | -0,92 | 0,30 |
| + durak duyarlı çaprazlama + tohum + hamleler | 5.000 | %60,88 | -0,24 | 1,00 |
| + öne alma | 5.000 | %61,24 | +0,12 | 0,58 |
| + öne alma + durak içi takas | 5.000 | %61,34 | +0,22 | 0,63 |
| standart | 20.000 | %62,75 | | |
| durak (tohum + hamleler) | 20.000 | %63,20 | +0,45 | 0,39 |
| önerilen | 20.000 | %62,21 | -0,54 | 0,39 |

Hiçbir bileşen, sezgisel tohumlu standart GA'ya göre anlamlı fark yaratmadı.
Tohum olmadan önerilen GA yaklaşık 7 puan öndeydi (%51,2'ye karşı %58,1); bu
kazanç, durak sırasına göre dizilmiş başlangıç bireyinden geliyor. Katı kipte
dekoder, sonraki durağın kutuları önce verildiğinde teslimat sırası yapısını
kendisi kuruyor; bundan sonra GA'nın işi geometrik sıkıştırma ve durak bilgisi
buna katkı vermiyor. En iyi çözümlerin %59'u son 1.000 değerlendirmede
bulunduğu için 20.000 değerlendirme de denendi; sonuç değişmedi.

Ek operatörler (`crossover="durak_ox"`, `moves` içinde `"one_al"`) kodda
seçenek olarak duruyor. Önerilen yapılandırma öneride tanımlandığı gibi
bırakıldı. H1'in kararı İP 4'te test kümesi ve 30 tekrarla verilecek; ön
denemelere göre H1 bu biçimiyle büyük olasılıkla desteklenmeyecek.

Çalıştırma: `python scripts/ablasyon.py 5 ilk|durak_ox|one_al 5000`,
`python scripts/ablasyon.py 5 butce 20000`.

## Sıradaki

- H1 için yön kararı: durak bilgisini dekoderin yerleşim kuralına taşımak ya da tohumlama ile operatörlerin katkısını ayrı ayrı raporlamak (danışmanla).
- İP 3: rota katmanı ve LMRRC verisi.
- İP 4: test kümesinde 30 tekrarlı deneyler (5.000 değerlendirmeyle yaklaşık 4 saat).

## Lisans

MIT.
