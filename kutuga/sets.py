"""Önerideki örnek kümeleri (İP 4).

Test kümesi: her BR sınıfından ilk 10 örnek (toplam 70).
Ayar kümesi: her sınıftan test kümesine girmeyen 2 örnek (99 ve 100; toplam 14).
Doğrulama kümesi: tasarım kararlarını ayar kümesi dışında sınamak için her
sınıftan 97 ve 98 numaralı örnekler (toplam 14); test kümesine dokunulmaz.
"""
TEST = [(c, i) for c in range(1, 8) for i in range(1, 11)]
AYAR = [(c, i) for c in range(1, 8) for i in (99, 100)]
DOGRULAMA = [(c, i) for c in range(1, 8) for i in (97, 98)]
