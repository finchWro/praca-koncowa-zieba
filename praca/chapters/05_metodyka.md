# 3. Metodyka

<!-- Wymagania formalne: 4–6 stron.
Elementy obowiązkowe (§3, §4, §6):
- Obowiązkowy schemat blokowy / diagram całego procesu analitycznego.
- Czyszczenie i przygotowanie danych (zamknięte w Pipeline).
- Strategia podziału danych: trening / walidacja / test PRZED jakimkolwiek przetwarzaniem.
  * Uwaga na wycieki danych (data leakage)!
  * Dla szeregów czasowych: ściśle chronologiczny split (TimeSeriesSplit).
  * Dla powtarzających się jednostek: GroupKFold.
- Zestawienie metryk oceny z merytorycznym uzasadnieniem ich doboru (np. F1, ROC-AUC, PR-AUC).
- Zapewnienie pełnej reprodukowalności (stały random_seed / parametry w config.yaml).
-->

## 3.1. Schemat procesu analitycznego

Schemat blokowy na kolejnej stronie (Rysunek 5) przedstawia pełny przebieg procesu badawczo-analitycznego (źródło w formacie Mermaid: `praca/chapters/05_metodyka.mmd`). Potok podzielono na siedem logicznych etapów, oddzielając zewnętrzne wygenerowanie danych symulacyjnych od właściwych eksperymentów autora:

- **Etap 0 (zewnętrzny — DeepMIMO v4):** trójwymiarowy model kanionu miejskiego, symulacja ray-tracingu oraz gotowy scenariusz `o1_60` pobrany z `deepmimo.net`.
- **Etap 1 (`00_pozyskanie_danych.ipynb`):** synteza kanałów OFDM i macierzy DLCB oraz jednorazowy, stały podział początkowy `80/20` na zbiór roboczy i odłożony zbiór testowy.
- **Etap 2 (`01_eda.ipynb`, `02_przygotowanie_danych.ipynb`):** analiza eksploracyjna, ocena jakości danych oraz wybór reprezentacji i filtracja cech — wyłącznie na zbiorze roboczym.
- **Etap 3 (podział walidacyjny i skalowanie):** wydzielenie podzbioru treningowego i walidacyjnego oraz dopasowanie parametrów skalowania (`fit`) wyłącznie na zbiorze treningowym, a następnie ich zastosowanie (`transform`) do zbioru walidacyjnego i odłożonego.
- **Etap 4 (`03_modelowanie.ipynb`):** budowa punktów odniesienia (*baseline*), replikacja modelu referencyjnego PB1 oraz trening modeli kandydujących PB2.
- **Etap 5 (`04_wyniki_i_wykresy.ipynb`):** jednorazowa ewaluacja końcowa na odłożonym zbiorze testowym w zestawieniu wspólnych metryk, tabel i wykresów.
- **Etap 6 (weryfikacja wdrożeniowa PB3):** eksport reprezentatywnych modeli (`DLCB-1`, `DLCB-2d`, `DLCB-4`, `DLCB-4s`) do standardu ONNX (ang. *Open Neural Network Exchange*), audyt zgodności operatorów i równoważności numerycznej, pomiar czasu inferencji na CPU (ang. *Central Processing Unit*; Keras vs ONNX Runtime) oraz na akceleratorze GPU **NVIDIA L4** w środowisku Google Colab (Keras GPU vs ONNX Runtime CUDA — ang. *Compute Unified Device Architecture* — vs **NVIDIA TensorRT** w precyzji pojedynczej FP32 i połówkowej FP16), a także analiza wymagań sprzętowych platformy NVIDIA AI Aerial.

\newpage

![Rysunek 5. Schemat blokowy procesu badawczo-analitycznego obejmujący etap zewnętrzny DeepMIMO v4 (0), potok eksperymentalny autora (1–5) oraz weryfikację wdrożeniową PB3 (6).](../outputs/figures/flowchart.png){height=20.5cm}

## 3.2. Podział danych i strategia walidacji

Zgodnie z literaturą [@chollet2025deep, rozdz. 5] dane dzielone są na trzy rozłączne role: **zbiór treningowy**, **zbiór walidacyjny** oraz **zbiór testowy**. Aby wyeliminować wyciek danych (*data leakage*), podział realizowany jest dwuetapowo:

1. **Podział początkowy (`00_pozyskanie_danych.ipynb`):** wykonany jednorazowo przed EDA, skalowaniem i modelowaniem. Centralne parametry reprodukowalności (`ziarno_losowe = 42`, `udzial_testowy = 0.2`) zapisano w `config.yaml`, a indeksy podziału utrwalono w `data/processed/podzial_indeksy.npz`.
   - **Zbiór testowy (w notebookach: *odłożony*):** stałe $20\%$ ($10\,896$ obserwacji UE) — niewidoczny na etapie analizy eksploracyjnej, doboru cech i strojenia modeli; używany wyłącznie do jednorazowej ewaluacji końcowej.
   - **Zbiór roboczy:** $80\%$ ($43\,585$ obserwacji UE) — jedyny zbiór wykorzystywany w EDA, przygotowaniu danych oraz podczas treningu i walidacji.

2. **Walidacja wewnętrzna (na zbiorze roboczym):** wydziela **zbiór treningowy** (uczenie parametrów modelu) i **zbiór walidacyjny** (dobór hiperparametrów, porównywanie kandydatów oraz sterowanie wczesnym zatrzymaniem treningu — `EarlyStopping`, tj. przerwaniem uczenia, gdy strata walidacyjna `val_loss` przestaje się poprawiać przez określoną liczbę epok). Jej konkretna postać zależy od rodziny modelu:
   - dla sieci neuronowych (Keras) — wydzielony podzbiór walidacyjny monitorujący funkcję straty (`val_loss`),
   - dla modeli klasycznych (`scikit-learn`) — 5-krotna warstwowa walidacja krzyżowa (`StratifiedKFold`, po odfiltrowaniu rzadkich klas o liczności poniżej 5 wyłącznie w zbiorze treningowym danej stacji bazowej) oraz wspólna ocena porównawcza na podzbiorze walidacyjnym.

**Uwaga o charakterze podziału losowego:** losowe przypisanie obserwacji z gęstej siatki UE (krok $20\text{ cm}$) oznacza, że sąsiednie punkty mogą trafiać jednocześnie do zbioru treningowego i testowego. Taki podział mierzy zdolność interpolacyjną modelu w obrębie analizowanej ulicy i jest wymagany dla zachowania zgodności z publikacją referencyjną (PB1). Ocena uogólniania na nowe, przestrzennie odseparowane obszary wymagałaby podziału blokowego lub grupowego.

## 3.3. Przygotowanie danych i zapobieganie wyciekowi informacji

Na etapie przygotowania danych obowiązują trzy ogólne zasady:

- **Wykluczenie zmiennych powodujących wyciek:** metadane przestrzenne (`pos_x`, `pos_y`, `pos_z`, `row_idx`, `col_idx`) oraz docelowa macierz `rate_norm` nie mogą wchodzić do zbioru cech wejściowych `X`.
- **Brak zbędnego czyszczenia:** decyzje o imputacji, deduplikacji i obsłudze wartości odstających wynikają bezpośrednio z audytu jakości danych w `01_eda.ipynb` (szczegóły w rozdziale 2).
- **Dopasowanie transformacji wyłącznie po podziale:** każda operacja ucząca się parametrów z danych (np. skalowanie, ew. selekcja cech lub kodowanie) musi być wyznaczana wyłącznie na zbiorze treningowym danego podziału:
  - w potokach sieci neuronowych (Keras) realizuje to funkcja `przeskaluj_po_podziale()` (parametr `maks_amplituda` liczony wyłącznie na `X_trening`),
  - w modelach klasycznych transformacje i estymator zamykane są w jednym obiekcie `sklearn.pipeline.Pipeline`.

W funkcji `przeskaluj_po_podziale()` wykonywana jest normalizacja danych wejściowych, aby modele mogły uczyć się stabilnie [@chollet2025deep, rozdz. 4, 6]. Dane wejściowe dla każdego użytkownika stanowią wektor liczb zespolonych reprezentujących zaszumiony sygnał pilotowy w dziedzinie częstotliwości (4 stacje bazowe × 64 podnośne OFDM), gdzie każda próbka jednocześnie koduje informację o amplitudzie oraz fazie kanału radiowego. Maksymalna amplituda (`maks_amplituda`) wyliczana jest z modułu liczb zespolonych wyłącznie na zbiorze treningowym danego podziału, a następnie przez tę samą stałą dzielone są część rzeczywista i urojona w zbiorze treningowym, walidacyjnym oraz testowym. Dzielenie przez wspólną stałą sprowadza amplitudę w zbiorze treningowym do przedziału $[0;\; 1]$ (składowe rzeczywistą i urojoną do $[-1;\; 1]$), zachowując jednocześnie fazę sygnału oraz względne różnice mocy między próbkami i stacjami bazowymi. Na podstawie tak znormalizowanego wektora budowane są cechy wejściowe — sama część rzeczywista `Re(r)` (256 cech, zgodnie z PB1) albo pełna reprezentacja zespolona `Re(r) + Im(r)` (512 cech w PB2) — natomiast zmienną celu stanowi wektor `rate_norm` (dla modeli regresyjnych) lub indeks wiązki optymalnej `argmax(rate_norm)` (dla modeli klasyfikacyjnych).

Z teoretycznego punktu widzenia współczynnik skalujący `maks_amplituda` stanowi parametr dopasowywany do danych — element całego estymatora — dlatego musi być wyznaczany wyłącznie na zbiorze treningowym danego podziału. Takie postępowanie zapobiega wyciekowi informacji (*data leakage*), gwarantuje spójność skali między zbiorem treningowym, walidacyjnym i testowym oraz odwzorowuje warunki pracy modelu w czasie inferencji, gdy przyszłe obserwacje nie są znane [@chollet2025deep, rozdz. 4, 6].

## 3.4. Ramy eksperymentów, punkty odniesienia i modele

Badanie podzielono na cztery spójne poziomy, odpowiadające pytaniom badawczym PB1–PB3:

1. **Punkty odniesienia (*baseline*):** proste punkty kontrolne nadające kontekst jakości każdego modelu [@chollet2025deep, rozdz. 5]:
   - *Genie-aided Coordinated Beamforming* — wyidealizowana górna granica (dobór optymalnej wiązki bez narzutu treningowego),
   - *Baseline Coordinated Beamforming* — wyczerpujące przeszukiwanie książki kodowej DFT z uwzględnieniem narzutu czasowego,
   - klasyfikator większościowy — dolny próg odniesienia (naiwny model ignorujący cechy wejściowe i stale wybierający wiązkę najczęstszą dla danej BS w zbiorze treningowym).

2. **Model referencyjny PB1 (replikacja):** odwzorowanie oficjalnej implementacji DLCB (`Coordinated_Beamforming.py` [@dlcb_python_github]) w module `src/skoordynowany_beamforming.py`. Kluczowe parametry tej konfiguracji zestawiono w Tabeli 7.

   Tabela 7. Konfiguracja modelu referencyjnego PB1 (replikacja implementacji DLCB).

   | Element konfiguracji PB1 | Wartość |
   | :--- | :--- |
   | Architektura | 4 niezależne sieci wielowarstwowe MLP (ang. *Multi-Layer Perceptron*; `MLP_BS_1`–`MLP_BS_4`, Keras `Sequential`) |
   | Reprezentacja wejścia | `Re(r)` (256 cech, `float32`) |
   | Warstwy ukryte | 5 × `Dense(256)`, aktywacja `ReLU`, `he_normal`, `Dropout(0.05)` |
   | Warstwa wyjściowa | `Dense(512, activation='relu')` |
   | Trening | `mean_squared_error`, optymalizator `Adam`, `batch_size = 100` |
   | Wczesne zatrzymanie | `EarlyStopping(monitor='val_loss', patience=5)` [@chollet2025deep, rozdz. 7] |
   | Podział wewnętrzny | Pojedynczy podział losowy `80/20` (zbiór roboczy → trening / walidacja dla `EarlyStopping`) |

3. **Modele kandydujące PB2:** modyfikacje architektury i reprezentacji wejścia (pełna informacja zespolona `Re(r)+Im(r)`, klasyfikacja optymalnej wiązki, wspólna architektura wielowyjściowa, sieci konwolucyjne 1D-CNN oraz wybrane modele klasyczne z redukcją wymiarów `PCA` w `sklearn.pipeline.Pipeline`), zestawione w Tabeli 8. Wariant `DLCB-4` zastępuje 4 niezależne sieci jedną wspólną siecią MLP (wspólny korpus `5×256` ze wspólnym wyjściem `Dense(2048)`), co pozwala współdzielić reprezentację kanału między stacjami bazowymi, zmniejsza liczbę wag w warstwach ukrytych niemal 4-krotnie i sprzyja skróceniu czasu inferencji w ramach PB3 (NVIDIA AI Aerial). Z kolei wariant `DLCB-5` wykorzystuje warstwy konwolucyjne 1D-CNN wzdłuż osi częstotliwości (64 sąsiednie podnośne OFDM), nawiązując do wariantu CNN analizowanego w publikacji bazowej [@alkhateeb2018deep]. Dla modeli klasycznych włączenie redukcji wymiarów `PCA` wewnątrz `Pipeline` (dopasowywanej wyłącznie na foldzie treningowym) ogranicza współliniowość podnośnych OFDM i przyspiesza trening. Szczegółowa konfiguracja hiperparametrów każdego wariantu jest udokumentowana w `03_modelowanie.ipynb`.

   Tabela 8. Modele kandydujące PB2 wraz z rolą i uzasadnieniem wyboru.

   | Model | Rola i uzasadnienie | Architektura | Wejście | Zadanie | Walidacja |
   | :--- | :--- | :--- | :--- | :--- | :--- |
   | DLCB-1 | Referencja PB1 — replikacja kodu [@dlcb_python_github] | 4 × MLP (ukryte: 5×256, wyj.: `Dense(512)`) | `Re(r)` (256) | Regresja | Pojedyncza |
   | DLCB-2a | Izolacja wpływu `Im(r)` przy pojemności z PB1 | 4 × MLP (ukryte: 5×256, wyj.: `Dense(512)`) | `Re+Im` (512) | Regresja | Pojedyncza |
   | DLCB-2b | Architektura z artykułu [@alkhateeb2018deep] ($2 N_{\mathrm{BS}} K_{\mathrm{DL}} = 512$) | 4 × MLP (ukryte: 5×512, wyj.: `Dense(512)`) | `Re+Im` (512) | Regresja | Pojedyncza |
   | DLCB-2c | Płytszy wariant `DLCB-2a` — test redukcji głębokości i rozmiaru | 4 × MLP (ukryte: 2×256, wyj.: `Dense(512)`) | `Re+Im` (512) | Regresja | Pojedyncza |
   | DLCB-2d | Pośredni wariant `DLCB-2a` — kompromis pojemność vs prostota | 4 × MLP (ukryte: 3×256, wyj.: `Dense(512)`) | `Re+Im` (512) | Regresja | Pojedyncza |
   | DLCB-3 | Test klasyfikacji (entropia krzyżowa) vs regresja `rate_norm` | 4 × MLP (ukryte: 5×256, wyj.: `Dense(512, softmax)`) | `Re+Im` (512) | Klasyfikacja (`beam_idx_n`) | Pojedyncza |
   | DLCB-4 | Wspólna reprezentacja dla 4 BS (~4× mniej wag, szybsza inferencja PB3) | 1 × MLP (wspólny korpus: 5×256 + wyj. `2048`) | `Re+Im` (512) | Regresja | Pojedyncza |
   | DLCB-4s | Płytszy wariant `DLCB-4` — minimalny kandydat wdrożeniowy PB3 | 1 × MLP (wspólny korpus: 2×256 + wyj. `2048`) | `Re+Im` (512) | Regresja | Pojedyncza |
   | DLCB-5 | Lokalna korelacja podnośnych OFDM (wariant CNN z [@alkhateeb2018deep]) | 4 × (1D-CNN + `Dense`) | Tensor `(64, 8)` | Regresja | Pojedyncza |
   | Regresja logistyczna | Liniowy punkt odniesienia z redukcją korelacji (`PCA`) | 4 × `Pipeline` (Scaler, PCA, LogReg) | `Re+Im` (512) | Klasyfikacja (`beam_idx_n`) | Warstwowa CV |
   | SVM | Klasyczny model nieliniowy (jądro RBF) z `PCA` | 4 × `Pipeline` (Scaler, PCA, SVC) | `Re+Im` (512) | Klasyfikacja (`beam_idx_n`) | Warstwowa CV |
   | Random Forest | Zespół drzew decyzyjnych — nieliniowy, ocena istotności cech | 4 × `Pipeline` (Random Forest) | `Re+Im` (512) | Klasyfikacja (`beam_idx_n`) | Warstwowa CV |

   *Środowisko obliczeniowe etapu modelowania:* trening i ewaluacja wszystkich sieci neuronowych (`03_modelowanie.ipynb`, `04_wyniki_i_wykresy.ipynb`) wykonywane są na akceleratorze **GPU NVIDIA L4** w środowisku Google Colab (z mechanizmem `EarlyStopping`, cierpliwość 5 epok), natomiast klasyczne modele `scikit-learn` (`LogReg_PCA`, `SVM_PCA`, `RandomForest`), niekorzystające z GPU, uruchamiane są na CPU tej samej instancji. Porównanie między architekturą **CPU a GPU** przeprowadzane jest celowo wyłącznie na etapie **inferencji** (PB3), ponieważ to czas predykcji w trybie pojedynczego użytkownika podlega rygorowi czasu rzeczywistego w warstwie fizycznej 5G NR — równemu długości jednego slotu $0{,}125\text{ ms}$ dla numerologii $\mu = 3$ ($\Delta f = 120\text{ kHz}$, 14 symboli OFDM na slot) zgodnie ze specyfikacją 3GPP TS 38.211 [@3gpp_ts38211].

4. **Weryfikacja wdrożeniowa PB3:** ze względu na brak dostępu do fizycznego klastra z pełnym stosem NVIDIA AI Aerial (`cuPHY`, ang. *CUDA Physical Layer*, oraz `pyAerial`) weryfikację przeprowadzono w dwóch uzupełniających się częściach — **weryfikacji empirycznej** (eksport ONNX, testy zgodności oraz pomiary czasu inferencji na CPU i GPU NVIDIA L4) oraz **analizie wymagań sprzętowych** platformy NVIDIA AI Aerial — dla czterech reprezentatywnych modeli: `DLCB-1` (referencja PB1), `DLCB-2d` (lider jakości PB2) oraz `DLCB-4` i `DLCB-4s` (kandydaci wdrożeniowi ze współdzielonym korpusem). Zrealizowano ścieżkę konwersji `Keras (.keras) → ONNX (opset 17)`, stanowiącą oficjalny format pośredni dla kompilatora NVIDIA TensorRT w ramach warstwy inferencyjnej `pyAerial` / NVIDIA AI Aerial [@cohenarazi2025aerial], przy użyciu następujących kryteriów:
   - *Zgodność architektoniczna i operatorowa:* sprawdzenie integralności grafu (`onnx.checker.check_model`) oraz weryfikacja, czy 100% wygenerowanych węzłów należy do zestawu operatorów natywnie wspieranych przez silnik TensorRT bez konieczności modyfikacji architektury lub pisania własnych kerneli (ang. *custom plugins*).
   - *Równoważność numeryczna:* porównanie wyjść modeli Keras i ONNX Runtime na całym odłożonym zbiorze testowym ($N = 10\,896$ UE) pod kątem maksymalnej różnicy bezwzględnej ($\max|\Delta \hat{y}|$), średniego błędu bezwzględnego (`MAE`) oraz zachowania metryk `rate_norm` Top-1 i trafności Top-1.
   - *Porównanie czasu inferencji (CPU oraz GPU NVIDIA L4):* pomiar mediany oraz 95. percentyla (p95) latencji po fazie rozgrzania (*warm-up*) w dwóch reżimach — czasu rzeczywistego (`batch_size = 1` UE, 200 powtórzeń) oraz wsadowym (`batch_size = 1 000` UE, 20–50 powtórzeń):
     - lokalnie na CPU `Intel Core i5-8365U` (8 wątków, 23 GB RAM): Keras (TensorFlow, `@tf.function`) vs ONNX Runtime (`CPUExecutionProvider`, C++),
     - w Google Colab na GPU **NVIDIA L4** (23 034 MiB pamięci VRAM, ang. *Video Random Access Memory*, sterownik `580.82.07`, notatnik `05_pb3_colab_tensorrt.ipynb`): Keras (GPU) vs ONNX Runtime (`CUDAExecutionProvider`) vs **NVIDIA TensorRT** (`TensorrtExecutionProvider`, precyzja **FP32** oraz **FP16**).
   - *Wymagania obliczeniowe i pamięciowe:* wyznaczenie liczby operacji zmiennoprzecinkowych (FLOPs na 1 UE), rozmiaru wag w pamięci dla precyzji FP32 oraz FP16, rozmiaru plików `.keras` vs `.onnx` oraz porównanie tych wymagań z architekturą docelową NVIDIA AI Aerial.

## 3.5. Metryki ewaluacji

Aby uczciwie porównywać modele należące do różnych rodzin (regresyjne sieci neuronowe, klasyfikatory, punkty odniesienia), rozdzielono **funkcję straty** optymalizowaną podczas treningu od **wspólnych metryk końcowych**:

- **Funkcje straty (wewnętrzne dla modelu):** np. `MSE` (regresja `rate_norm` w PB1) lub `log_loss` / entropia krzyżowa (warianty klasyfikacyjne PB2). Ponieważ mają różne skale i interpretacje, **nie porównuje się ich bezpośrednio między rodzinami modeli**.
- **Wspólne metryki ewaluacji końcowej:**
  1. **Efektywność spektralna netto [bit/s/Hz]:** główna miara dziedzinowa (z uwzględnieniem narzutu treningowego) pozwalająca porównać modele z *Genie-aided* oraz wyczerpującym przeszukiwaniem DFT (PB1, PB2). Zgodnie z metodyką [@alkhateeb2018deep] wyznaczana jest jako:
     $$R_{\mathrm{eff}}^{(k)} = \left(1 - \frac{M_{\mathrm{tr}} \cdot T_{\mathrm{tr}}}{T_c}\right) \cdot \overline{r}_{\mathrm{norm}}^{(k)} \cdot R_{\mathrm{genie}},$$
     gdzie $R_{\mathrm{genie}}$ oznacza wyidealizowaną efektywność spektralną bez narzutu treningowego (*Genie-aided*), $\overline{r}_{\mathrm{norm}}^{(k)}$ jest średnią znormalizowaną efektywnością spektralną w schemacie Top-$k$, $T_{\mathrm{tr}} = 10\,\mu\text{s}$ to czas treningu pojedynczej wiązki, $T_c \approx 14{,}45\text{ ms}$ to czas koherencji wiązki (dla ruchu terminala z prędkością $50\text{ mph} \approx 80\text{ km/h}$), natomiast $M_{\mathrm{tr}}$ określa liczbę testowanych wiązek: $M_{\mathrm{tr}} = 512$ dla wyczerpującego przeszukiwania `DFT (512)` (narzut 35,4%) oraz $M_{\mathrm{tr}} = k \in \{1, 3, 5\}$ dla modeli uczenia głębokiego w schematach Top-1, Top-3 i Top-5 (narzut 0,07%–0,35%).
  2. **Znormalizowana efektywność spektralna wybranej wiązki (`rate_norm`):** mierzy, jak blisko wiązki optymalnej ($1{,}0$) znajduje się predykcja — kluczowa, ponieważ wybór sąsiedniej wiązki o podobnym zysku jest znacznie mniej kosztowny niż wybór wiązki losowej.
  3. **Trafność Top-1 / Top-3 / Top-5 [%]:** intuicyjna miara poprawności klasyfikacji na tle klasyfikatora większościowego (przy silnym niezbalansowaniu klas: 25–46 aktywnych wiązek na BS).
  4. **Czas treningu, czas krótkiego douczania (5 epok), czas inferencji oraz wymagania sprzętowe:** miary operacyjne niezbędne do oceny kompromisu jakość–złożoność (PB2), wykonalności wdrożeniowej w NVIDIA AI Aerial (PB3) oraz kosztu okresowej aktualizacji wag (*fine-tuning*) przy zmianach geometrii otoczenia radiowego zgodnie z koncepcją zarządzania cyklem życia modelu (LCM, ang. *Life Cycle Management*) w raporcie 3GPP TR 38.843 [@3gpp_tr38843; @alkhateeb2018deep]. Pomiar 5-epokowego douczania wykonywany jest na sklonowanej kopii wytrenowanego modelu bez modyfikowania najlepszych wag zapisanych po `EarlyStopping`.

## 3.6. Zapewnienie powtarzalności eksperymentów

Pełną reprodukowalność wyników badawczych zapewniono przez połączenie kontroli parametrów, deterministycznego podziału danych oraz spójnego środowiska uruchomieniowego:

- **Centralna konfiguracja i stały podział:** kluczowe parametry eksperymentu (`ziarno_losowe = 42`, `udzial_testowy = 0.2`) zdefiniowano w jednym pliku `config.yaml`, a indeksy podziału początkowego na zbiór roboczy i odłożony utrwalono w `data/processed/podzial_indeksy.npz`, dzięki czemu wszystkie modele są oceniane na dokładnie tych samych próbkach testowych.
- **Inicjalizacja generatorów losowych:** w całym potoku eksperymentalnym (podział danych, generowanie szumu kanałowego, inicjalizacja wag i kolejność wsadów) stosowane jest jedno ziarno losowe z `config.yaml` (`numpy`, `random`, `scikit-learn` oraz `keras.utils.set_random_seed()`). W przypadku obliczeń równoległych na GPU mogą występować minimalne różnice numeryczne wynikające z kolejności operacji zmiennoprzecinkowych, które nie wpływają na wnioski porównawcze.
- **Kontrola środowiska i kolejności wykonania:** wersje zależności Pythona utrwalono w `requirements.txt` (w tym `onnx` i `onnxruntime` dla PB3), a kolejne etapy przetwarzania zorganizowano w numerowane notebooki (`00_pozyskanie_danych.ipynb` → `05_pb3_colab_tensorrt.ipynb`) oraz samodzielne moduły weryfikacyjne w `src/` (`src/analiza_pfi.py` oraz `src/weryfikacja_pb3.py`). Uruchomienie notebooków i modułów w zadanej kolejności odtwarza wszystkie tabele i wykresy prezentowane w pracy.

\newpage
