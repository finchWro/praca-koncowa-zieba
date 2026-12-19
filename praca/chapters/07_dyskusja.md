# 5. Dyskusja i ograniczenia

<!-- Wymagania formalne: 2–4 strony.
Elementy obowiązkowe (§3, §7, §10.2):
- Interpretacja wyników w kategoriach dziedziny problemu (językiem biznesowym / naukowym).
- Odniesienie do literatury i istniejących rozwiązań.
- Jawna lista ograniczeń pracy.
- Wyraźne wskazanie, czego na podstawie tych danych i modeli jednoznacznie stwierdzić NIE można (unikanie fałszywych wniosków przyczynowo-skutkowych!).
-->

## 5.1. Interpretacja dziedzinowa

[Omówienie uzyskanych rezultatów w kontekście praktycznym i biznesowym...]

## 5.2. Odniesienie do literatury

[Porównanie z wynikami raportowanymi w innych publikacjach lub na podobnych zbiorach danych...]

W kontekście replikacji wyników PB1 należy odnotować istotną rozbieżność pomiędzy opisem architektury w tekście publikacji [@alkhateeb2018deep] a oficjalnym kodem referencyjnym udostępnionym przez zespół autorów [@dlcb_python_github]:
- W treści artykułu opisano sieć gęstą złożoną z **4 warstw ukrytych po 512 neuronów**.
- W oficjalnym skrypcie `Coordinated_Beamforming.py` [@dlcb_python_github] przed pętlą `for h in range(4)` dodawana jest dodatkowa warstwa `Dense`, co daje **5 warstw ukrytych**; ponadto liczba neuronów ustawiana jest dynamicznie jako `In_train.shape[1]` (256 przy użyciu samej części rzeczywistej `Re(r)`).

Replikacja PB1 w niniejszej pracy odwzorowuje oficjalną implementację źródłową [@dlcb_python_github] przy jednoczesnym wyeliminowaniu wycieku danych (wydzielony zbiór odłożony 20%, walidacja `EarlyStopping` oraz skalowanie wyłącznie na zbiorze roboczym/treningowym). Porównanie wpływu samej liczby warstw i pełnej reprezentacji zespolonej (`Re + Im`) stanowi naturalny element eksperymentów PB2.

## 5.3. Ograniczenia pracy

W procesie badawczym zidentyfikowano następujące istotne ograniczenia:
1. **Ograniczenia próby i danych:** [np. reprezentatywność, błędy pomiarowe, zakres czasowy...]
2. **Kwestie przyczynowo-skutkowe:** Zastosowane modele ujawniają korelacje statystyczne, a nie bezpośrednie związki przyczynowo-skutkowe.
3. **Założenia upraszczające:** [np. uproszczenia przy ekstrakcji cech...]

\newpage
