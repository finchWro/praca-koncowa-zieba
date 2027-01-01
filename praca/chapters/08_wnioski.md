# 6. Wnioski

<!-- Wymagania formalne: 1–2 strony.
Elementy obowiązkowe (§3, §7):
- Bezpośrednie i konkretne odpowiedzi na pytania badawcze postawione we Wstępie (PB1, PB2, PB3).
- Syntetyczne podsumowanie realizacji celu pracy.
- Rekomendacje aplikacyjne oraz kierunki dalszych prac.
-->

## 6.1. Odpowiedzi na pytania badawcze

W nawiązaniu do pytań postawionych we Wstępie sformułowano następujące odpowiedzi:
1. **Odpowiedź na PB1:** [Uzasadniona danymi odpowiedź na pierwsze pytanie]
2. **Odpowiedź na PB2:** [Uzasadniona danymi odpowiedź na drugie pytanie]
3. **Odpowiedź na PB3:** **Tak — wybrane modele PB1 i PB2 można bez żadnych zmian w architekturze wyeksportować i uruchomić w stosie inferencyjnym NVIDIA AI Aerial (ONNX → TensorRT).** Wszystkie cztery reprezentanty (`DLCB-1`, `DLCB-2d`, `DLCB-4`, `DLCB-4s`) składają się wyłącznie z natywnie wspieranych operatorów `Gemm` i `Relu` (100% pokrycia w TensorRT) i zachowują pełną równoważność numeryczną względem Keras ($\max|\Delta \hat{y}| \le 5{,}07 \times 10^{-7}$, $\Delta r@1 = 0{,}000000$). W trybie czasu rzeczywistego (`batch_size = 1` UE) przejście z Keras do natywnych silników wykonawczych skraca medianę latencji **7,54–11,13× na CPU** (ONNX Runtime) oraz **2,7–6,6× na GPU NVIDIA L4** (ORT CUDA / TensorRT), dzięki czemu współdzielony model **`DLCB-4s`** osiąga **`0,061 ms` na CPU**, **`0,099 ms` w ORT CUDA** i **`0,123 ms` w TensorRT FP32** — mieszcząc się w budżecie slotu 5G NR 60 GHz (`0,125 ms`). W trybie wsadowym (`1 000 UE`) GPU NVIDIA L4 przyspiesza inferencję **2,8–14,5× względem CPU**, schodząc do **2,34–2,43 ms / 1 000 UE** dla `DLCB-4` i `DLCB-4s`, a ponadto pozwala na 5-epokowe douczenie `DLCB-4s` w zaledwie **4,3 s** (tabela 10). Pamięć samych wag w FP16 (1,38–3,51 MB) stanowi poniżej 0,02% VRAM karty NVIDIA L4 (23 034 MiB). Do pełnego potwierdzenia pozostaje jedynie integracja *end-to-end* wewnątrz produkcyjnego stosu `cuPHY` / `pyAerial` (NVIDIA AI Aerial).

## 6.2. Podsumowanie i kierunki dalszych badań

[Główne wnioski końcowe oraz propozycje rozwoju projektu, np. nowe źródła danych, zaawansowane architektury, wdrożenie produkcyjne]

W kontekście wdrożenia produkcyjnego PB3 rekomendowanym kierunkiem dalszych prac jest integracja zweryfikowanych w TensorRT modeli `DLCB-4_wspolny.onnx` i `DLCB-4s_wspolny.onnx` bezpośrednio z potokiem warstwy fizycznej `pyAerial` / `cuPHY` (z wykorzystaniem natywnych buforów FP16 i CUDA Graphs w Sionna Research Kit / NVIDIA AI Aerial [@cohenarazi2025aerial; @cammerer2025sionna]).

\newpage
