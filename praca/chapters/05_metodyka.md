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

Poniższy diagram przedstawia kompletny proces przetwarzania danych, modelowania i walidacji:

<!-- Możesz wstawić wygenerowany diagram z outputs/figures/flowchart.png -->
![Rysunek 1. Schemat blokowy procesu badawczo-analitycznego.](../outputs/figures/flowchart.png)

## 3.2. Podział danych i strategia walidacji

W celu uniknięcia wycieku danych (*data leakage*), podział na zbiór roboczy i odłożony testowy został wykonany jako pierwszy krok przed etapem EDA, skalowania i modelowania (`00_pozyskanie_danych.ipynb`, funkcja `podziel_roboczy_odlozony()` w `src/wczytywanie_danych.py`):
- **Zbiór odłożony (testowy):** stałe $20\%$ ($10\,896$ obserwacji UE) — nieoglądany podczas EDA i niewidoczny dla `EarlyStopping`; używany wyłącznie do końcowej predykcji dla wszystkich punktów krzywej uczenia.
- **Zbiór roboczy:** $80\%$ ($43\,585$ obserwacji UE) — wykorzystywany w `01_eda.ipynb`, do wyznaczenia podziału `trening`/`walidacja` ($80/20$ dla `EarlyStopping`) w `src/skoordynowany_beamforming.py` oraz do skalowania wejścia (parametr `maks_amplituda` obliczany wyłącznie na `X_trening` w funkcji `przeskaluj_po_podziale()`).
- **Powtarzalność:** centralne ziarno losowe (`ziarno_losowe = 42`) i udział testowy (`udzial_testowy = 0.2`) zapisane w `config.yaml`; indeksy podziału utrwalone w `data/processed/podzial_indeksy.npz`.

## 3.3. Przygotowanie danych i pipeline

Wszystkie transformacje (skalowanie, imputacja braków, kodowanie zmiennych kategorycznych) zostały zaimplementowane w ramach obiektów `Pipeline` biblioteki `scikit-learn`...

## 3.4. Dobór modeli i punkt odniesienia (Baseline)

- **Punkty odniesienia (baseline):** wyidealizowany dobór wiązki bez narzutu treningowego (*Genie-aided Coordinated Beamforming*) oraz klasyczne wyczerpujące przeszukiwanie książki kodowej DFT z uwzględnieniem narzutu czasowego (*Baseline Coordinated Beamforming*).
- **Model referencyjny PB1 (MLP):** cztery niezależne sieci wielowarstwowe (`MLP_BS_1`–`MLP_BS_4`, Keras `Sequential`) odwzorowujące oficjalną implementację referencyjną `Coordinated_Beamforming.py` [@dlcb_python_github]: wejście `Re(r)` (256 cech), **5 warstw ukrytych `Dense(256)`** (1 warstwa wejściowa przed pętlą oraz 4 warstwy w pętli `for h in range(num_hidden_layers)` z `num_hidden_layers = 4`) z aktywacją `ReLU`, inicjalizacją `he_normal` i regularyzacją `Dropout(0,05)`, warstwa wyjściowa `Dense(512, activation='relu')`, funkcja straty `mean_squared_error`, optymalizator `Adam`, `batch_size = 100` oraz `EarlyStopping(monitor='val_loss', patience=5)`.
- **Modele kandydujące PB2:** [np. warianty z 4 warstwami po 512 neuronów, pełnym wejściem zespolonym `Re + Im` (512 cech), połączeniami rezydualnymi lub klasyfikacją Softmax].

## 3.5. Metryki ewaluacji

Uzasadnienie doboru metryk:
1. **[Metryka 1, np. PR-AUC / ROC-AUC]:** [Uzasadnienie merytoryczne i biznesowe]
2. **[Metryka 2, np. F1-score / Balanced Accuracy]:** [Uzasadnienie merytoryczne]
3. **[Metryka 3, np. Brier Score / Log-Loss]:** [Uzasadnienie oceny prawdopodobieństw]

\newpage
