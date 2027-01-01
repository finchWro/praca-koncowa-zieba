# Streszczenie {.unlisted .unnumbered}

<!-- Wymagania formalne: 150–250 słów.
Elementy obowiązkowe:
1. Problem: Jaki problem badawczy/biznesowy jest rozwiązywany?
2. Dane: Krótki opis użytego zbioru danych (źródło, wielkość).
3. Metoda: Jakie metody uczenia maszynowego / analizy zastosowano?
4. Główny wynik liczbowy: Konkretna wartość kluczowej metryki (np. F1-score, RMSE, AUC-ROC).
5. Kluczowy wniosek: Jeden najważniejszy wniosek merytoryczny.
-->


W sieciach 5G i 6G wykorzystujących Massive MIMO w pasmach fal milimetrowych wyczerpujące przeszukiwanie książki kodowej wiązek generuje znaczny narzut treningowy, obniżając efektywność spektralną netto. Celem pracy jest implementacja, optymalizacja i ocena wdrożeniowa modeli uczenia głębokiego do skoordynowanej predykcji wiązki w dziedzinie przestrzennej na podstawie pojedynczego dookólnego sygnału pilotowego.

Badania przeprowadzono na zbiorze DeepMIMO v4 dla scenariusza `o1_60` (60 GHz, 54 481 pozycji terminali, 4 skoordynowane stacje bazowe, macierze 256 anten, książka kodowa 512 wiązek DFT), podzielonym przed przetwarzaniem w proporcji 80/20 na zbiór roboczy i testowy. Zreplikowano architekturę referencyjną DLCB (`DLCB-1`) oraz porównano warianty z pełną reprezentacją zespoloną, zmienną głębokością sieci MLP, współdzielonym korpusem, warstwami 1D-CNN i klasycznymi modelami uczenia maszynowego, a następnie zweryfikowano eksport ONNX/TensorRT pod kątem platformy NVIDIA AI Aerial.

Na zbiorze testowym `DLCB-1` osiągnął efektywność spektralną netto 5,264 bit/s/Hz (93,7% granicy *Genie-aided* równej 5,616 bit/s/Hz), przewyższając metodę bazową DFT (3,626 bit/s/Hz) o 45,2%. Najwyższą jakość Top-1 uzyskał wariant `DLCB-2d` (5,295 bit/s/Hz; trafność Top-1: 71,68%, Top-3: 94,50%). Kompaktowy model ze współdzielonym korpusem `DLCB-4s` (0,72 mln parametrów) zachował niemal identyczną efektywność (5,263 bit/s/Hz) przy 100% zgodności z TensorRT i medianie inferencji 0,099 ms (ONNX Runtime CUDA) oraz 0,123 ms (TensorRT FP32) na GPU NVIDIA L4 — poniżej budżetu slotu 5G NR (0,125 ms). Kompaktowe sieci ze współdzielonym korpusem łączą zatem niemal optymalną efektywność spektralną z rygorem czasu rzeczywistego warstwy fizycznej 5G/6G.

**Słowa kluczowe:** 5G/6G, Massive MIMO, predykcja wiązki, uczenie głębokie, efektywność spektralna, DeepMIMO, NVIDIA AI Aerial

\newpage
