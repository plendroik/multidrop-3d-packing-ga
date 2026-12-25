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

## İP 2: durak bilgisini dekodere taşıma (2026-12-25)

Ablasyon, durak duyarlı operatörlerin katkı vermediğini gösterdi. Hacim
kaybının nereden geldiğini ayırmak için greedy çözüm (GA'sız) ölçüldü:

| Greedy, kısıtlı ayar kümesi | Hacim |
|---|---|
| Durak sırasıyla yükleme, LIFO denetimi açık | %47,1 |
| Durak sırasıyla yükleme, LIFO denetimi kapalı | %49,0 |
| Hacim sırasıyla yükleme, LIFO denetimi kapalı | %61,8 |

LIFO denetiminin kendisi yaklaşık 2 puan götürüyor; asıl kayıp (yaklaşık 13
puan) kutuları durak sırasıyla yüklemekten geliyor: erken inen durağın büyük
kutuları sona kalıyor ve boş alan o noktada parçalanmış oluyor. Kalan
kısıtların greedy maliyeti: destek 0,8 için 17,5; yük taşıma 9,5; kırılganlık
4,6 puan; ağırlık sınırı etkisiz.

Denenen iki dekoder kuralı:

- Durak gruplama (`stop_group=True`): dekoder kutuları durağa göre gruplar,
  kromozom yalnız grup içi sırayı belirler (Bortfeldt 2012 ve Männel ve
  Bortfeldt 2016'daki yaklaşım). Yukarıdaki teşhisle uyumlu olarak kötüleştirdi:
  standart GA'ya göre -2,9 puan, p = 0,017.
- Durak bölgesi (`zone_scale`): her durağa bir x bölgesi ayrılır. Durak s'nin
  bölgesi, s'den sonra inen durakların toplam kutu hacminin konteyner kesitine
  (W x H) bölümünün `zone_scale` katından başlar; her bölge başına (x, 0, 0)
  uç noktası eklenir. Kutu önce kendi bölgesindeki (x >= bölge başı) uç
  noktalarda, sonra diğerlerinde denenir. Yükleme sırası serbest kalır,
  teslimat sırasını yerleşim kuralı sağlar; ihlal denetimi değişmez. Greedy
  kazancı 2 durakta 9,2; 5 durakta 9,3; 10 durakta 3,4 puan. Çözümleme 1,4
  ms'den 1,8 ms'ye çıkar.

GA ablasyonu (ayar kümesi, 5 tekrar, 5.000 değerlendirme):

| Varyant | Ort. hacim | Fark | Kazanan/14 | p |
|---|---|---|---|---|
| standart | %61,12 | | | |
| dekoder grup | %58,19 | -2,93 | 2 | 0,017 |
| bölge, ölçek 0,8 | %65,03 | +3,92 | 13 | < 0,001 |
| bölge, ölçek 1,0 | %66,26 | +5,15 | 13 | < 0,001 |
| bölge 1,0 + hibrit seçilim | %66,24 | +5,12 | 13 | < 0,001 |
| bölge 1,0 + durak içi takas | %66,28 | +5,16 | 14 | < 0,001 |

Ölçeği bireyde gen olarak evrimleştirmek (`zone_gene=True`, aralık 0,5-1,3)
sabit 1,0'a göre fark vermedi (+0,42 puan, p = 0,81); sabit ölçek seçildi.
Yeni yapılandırma `bolge`: standart GA operatörleri + bölge kuralı (ölçek 1,0).
Öneride tanımlanan dört yapılandırma değiştirilmedi.

Doğrulama kümesi (her sınıftan 97 ve 98 numaralı örnekler; tasarım kararlarında
kullanılmadı), 5 tekrar:

| Yapılandırma | Ort. hacim | Fark | Kazanan/14 | p |
|---|---|---|---|---|
| standart | %55,62 | | | |
| onerilen (öneride tanımlanan) | %56,44 | +0,82 | 8 | 0,43 |
| bolge | %57,86 | +2,24 | 9 | 0,042 |

Kazanç ayar kümesindekinden küçük; ölçek seçimi kısmen ayar kümesine uymuş.
İP 4'te H1, test kümesinde (70 örnek, 30 tekrar) iki biçimiyle de sınanacak:
öneride tanımlanan operatör tabanlı `onerilen` ve dekoder tabanlı `bolge`.

Çalıştırma: `python scripts/ablasyon.py 5 dekoder|bolge|bolge_gen|dogrulama 5000`.

## Sıradaki

- Uyarlamalı durak bölgesi: bölge başlangıcını sabit tahmin yerine yerleşen
  hacme göre güncellemek. Hedef, bölge kuralının standart GA'nın gerisinde
  kaldığı doğrulama örnekleri (14'te 5; ör. BR3-98, BR5-98). Tek deneme;
  doğrulamada kazandırmazsa mevcut hâli raporlanır.
- Literatürle kıyas: yayımlanmış çok duraklı ya da 3B yüklemeli örnek seti
  (ör. Junqueira vd. 2012, 3L-CVRP örnekleri) bulunursa GA orada da
  çalıştırılır. Sentetik kısıtlı sonuçlar başka çalışmalarla kıyaslanamıyor.
- Doğrulama kümesi her ayarda biraz daha kirleniyor; GA'ya az dokunulacak,
  test kümesine İP 4'e kadar hiç dokunulmayacak.
- İP 3: rota katmanı ve LMRRC verisi.
- İP 4: test kümesinde 30 tekrarlı deneyler (5.000 değerlendirmeyle yaklaşık 4 saat).

## Lisans

MIT.
