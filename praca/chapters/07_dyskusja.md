# 5. Dyskusja i ograniczenia

<!-- Wymagania formalne: 2–4 strony.
Elementy obowiązkowe (§3, §7, §10.2):
- Interpretacja wyników w kategoriach dziedziny problemu (językiem biznesowym / naukowym).
- Odniesienie do literatury i istniejących rozwiązań.
- Jawna lista ograniczeń pracy.
- Wyraźne wskazanie, czego na podstawie tych danych i modeli jednoznacznie stwierdzić NIE można (unikanie fałszywych wniosków przyczynowo-skutkowych!).
-->

## 5.1. Interpretacja dziedzinowa

Analiza grupowego *Permutation Feature Importance* (PFI) dla modelu `DLCB-2d` (Rysunek 9 w rozdziale 4) potwierdza, że sieć neuronowa realizuje rzeczywistą koordynację między stacjami bazowymi, a nie cztery niezależne mapowania lokalne. Kluczową rolę w predykcji skoordynowanej odgrywają stacje `BS3` i `BS4`. Z analizy eksploracyjnej (`01_eda.ipynb`, tabela `01_eda_rozklad_wiazek.csv`) wiadomo, że ich położenie względem siatki użytkowników skutkuje większą różnorodnością optymalnych wiązek (`46` i `43` aktywne wiązki, entropia odpowiednio `4,79` i `4,73` bita; udział Top-5 na poziomie `30,6%` i `31,3%`), dzięki czemu wnoszą one najwięcej informacji różnicującej położenie UE. W konsekwencji zaburzenie sygnału `BS4` powoduje najwyższy spadek jakości nie tylko dla niej samej ($\Delta r@1 = 0{,}436$), lecz przede wszystkim dla `BS3` ($0{,}761$) i `BS6` ($0{,}522$), a analogicznie zaburzenie `BS3` najsilniej obniża wynik `BS4` ($0{,}733$) i `BS5` ($0{,}464$). Z kolei bardziej oddalone stacje `BS5` i `BS6` korzystają z mniejszej liczby wiązek (`25` i `26` aktywnych; ponad `51%` obserwacji skupia się w Top-5, entropia ok. `3,85` bita), przez co słabiej rozróżniają użytkowników i mają mniejszy wpływ krzyżowy na decyzje pozostałych stacji ($\Delta r@1 = 0{,}085\text{–}0{,}179$), choć nadal wnoszą istotny wkład własny (`0,203` i `0,225`).

W wymiarze częstotliwościowym i sygnałowym wyniki PFI wskazują, że model równomiernie wykorzystuje informację z pełnego okna `64` wybranych podnośnych OFDM (wszystkie osiem pasm po 8 podnośnych daje istotny spadek $\Delta r@1 = 0{,}121\text{–}0{,}201$) oraz w niemal identycznym stopniu polega na części rzeczywistej `Re(r)` (`0,517`) i urojonej `Im(r)` (`0,515`). Oznacza to, że z punktu widzenia potencjalnego wdrożenia w systemie rzeczywistym kluczowa jest stabilna dostępność i spójność sygnałów pilotowych z dominujących stacji kotwiczących (`BS3` i `BS4`) — ich czasowa blokada lub utrata połączenia może wyraźnie obniżyć skuteczność doboru wiązki również na sąsiednich stacjach.

Z punktu widzenia wdrożenia w warstwie fizycznej 5G NR (PB3) wyniki tabel 12 i 13 pokazują, dlaczego architektury ze współdzielonym korpusem (`DLCB-4` i `DLCB-4s`) są szczególnie istotne dla systemów fal milimetrowych. Przy odstępie podnośnych $\Delta f = 120\text{ kHz}$ (pasmo 60 GHz) długość pojedynczego slotu radiowego wynosi zaledwie $0{,}125\text{ ms}$, co wymaga minimalizacji narzutu wywołań sieci neuronowej. Pojedynczy graf `DLCB-4s` mieści się w tym budżecie zarówno na CPU w ONNX Runtime ($0{,}061\text{ ms}$, p95: $0{,}075\text{ ms}$), jak i na docelowym GPU **NVIDIA L4** w ONNX Runtime CUDA ($0{,}099\text{ ms}$) oraz TensorRT FP32 ($0{,}123\text{ ms}$), podczas gdy cztery niezależne sieci `DLCB-1` i `DLCB-2d` przekraczają budżet slotu ($0{,}484\text{–}0{,}940\text{ ms}$ nawet na L4). Ponadto przy bardzo małych sieciach (1,44–3,68 MFLOPs/UE) kluczową przewagę daje redukcja liczby wywołań kerneli (`1` graf zamiast `4`), a nie sama kwantyzacja wag do FP16 na zewnątrz potoku CUDA.

## 5.2. Odniesienie do literatury

[Porównanie z wynikami raportowanymi w innych publikacjach lub na podobnych zbiorach danych...]

W kontekście replikacji wyników PB1 należy odnotować istotną rozbieżność pomiędzy opisem architektury w tekście publikacji [@alkhateeb2018deep] a oficjalnym kodem referencyjnym udostępnionym przez zespół autorów [@dlcb_python_github]:
- W treści artykułu opisano sieć gęstą złożoną z **4 warstw ukrytych po 512 neuronów**.
- W oficjalnym skrypcie `Coordinated_Beamforming.py` [@dlcb_python_github] przed pętlą `for h in range(4)` dodawana jest dodatkowa warstwa `Dense`, co daje **5 warstw ukrytych**; ponadto liczba neuronów ustawiana jest dynamicznie jako `In_train.shape[1]` (256 przy użyciu samej części rzeczywistej `Re(r)`).

Replikacja PB1 w niniejszej pracy odwzorowuje oficjalną implementację źródłową [@dlcb_python_github] przy jednoczesnym wyeliminowaniu wycieku danych (wydzielony zbiór odłożony 20%, walidacja `EarlyStopping` oraz skalowanie wyłącznie na zbiorze roboczym/treningowym). Porównanie wpływu samej liczby warstw i pełnej reprezentacji zespolonej (`Re + Im`) stanowi naturalny element eksperymentów PB2.

## 5.3. Ograniczenia pracy

W procesie badawczym zidentyfikowano następujące istotne ograniczenia:
1. **Ograniczenia próby, danych i statyczności środowiska:** badanie opiera się na syntetycznych danych ray-tracingowych dla jednego statycznego scenariusza miejskiego DeepMIMO `o1_60` (60 GHz) [@Alkhateeb2019]. W rzeczywistych sieciach fal milimetrowych geometria otoczenia podlega zmianom (pojazdy, roślinność, tymczasowe przeszkody), co prowadzi do dryftu rozkładu kanału i wymaga okresowego douczania (*fine-tuning*) lub zarządzania cyklem życia modelu (LCM, ang. *Life Cycle Management*) zgodnie z zaleceniami 3GPP TR 38.843 [@3gpp_tr38843; @alkhateeb2018deep]. Odporność modeli na niestacjonarność środowiska nie była przedmiotem niniejszego eksperymentu i stanowi istotny kierunek dalszych prac.
2. **Kwestie przyczynowo-skutkowe:** Zastosowane modele ujawniają korelacje statystyczne, a nie bezpośrednie związki przyczynowo-skutkowe.
3. **Założenia upraszczające:** [np. uproszczenia przy ekstrakcji cech...]
4. **Ograniczenia sprzętowe weryfikacji PB3 (pełny stos NVIDIA AI Aerial):** chociaż warstwa inferencyjna została zweryfikowana empirycznie zarówno na CPU (ONNX Runtime), jak i na rzeczywistym akceleratorze GPU **NVIDIA L4** (ONNX Runtime CUDA oraz **NVIDIA TensorRT FP32/FP16** w Google Colab), z uwagi na brak dostępu do dedykowanego klastra AI-RAN nie przeprowadzono integracji *end-to-end* wewnątrz pełnego stosu **NVIDIA AI Aerial** (`cuPHY` / `pyAerial` z CUDA Graphs i obsługą warstwy fizycznej czasu rzeczywistego). Przedstawione w tabeli 13 czasy dla `batch_size = 1` zawierają więc narzut wywołania z poziomu Pythona i transferów *host–device*; docelowa latencja samego kernela wewnątrz potoku `cuPHY` może być dodatkowo niższa.

\newpage
