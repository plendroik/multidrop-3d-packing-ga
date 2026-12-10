"""Önerideki örnek kümeleri (İP 4).

Test kümesi: her BR sınıfından ilk 10 örnek (toplam 70).
Ayar kümesi: her sınıftan test kümesine girmeyen 2 örnek (99 ve 100; toplam 14).
"""
TEST = [(c, i) for c in range(1, 8) for i in range(1, 11)]
AYAR = [(c, i) for c in range(1, 8) for i in (99, 100)]
