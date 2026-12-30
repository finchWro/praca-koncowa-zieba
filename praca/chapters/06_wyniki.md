# 4. Wyniki

<!-- Wymagania formalne: 5–8 stron.
Elementy obowiązkowe (§3, §4, §7):
- Tabela porównawcza wyników punktu odniesienia (baseline) i modeli właściwych na zbiorze walidacyjnym i testowym.
- Minimum 3 merytoryczne wykresy (np. krzywe ROC/PR, macierz pomyłek, krzywe uczenia, residual plots).
- Analiza istotności cech (feature importance odporna na współliniowość, np. permutation importance lub SHAP).
- Analiza błędów modelu: systematyczne zbadanie przypadków, w których model zawodzi (false positives / false negatives).
-->

## 4.1. Porównanie modeli z punktem odniesienia

Tabela 9. Zbiorcze zestawienie metryk punktów odniesienia oraz modeli sieci neuronowych na odłożonym zbiorze testowym ($N = 10\,896$ UE; źródło: `outputs/tables/04_wyniki_test_final.csv`). Skróty: *Param.* — liczba parametrów [mln]; *ms/1k* — czas inferencji [ms/1 000 UE]; *r@k* — `rate_norm` Top-k; *Top-k* — trafność [%]; *Ef.@k* — efektywność spektralna netto Top-k [bit/s/Hz].

| Model | Rodzina | Param. [mln] | ms/1k | r@1 | r@3 | r@5 | Top-1 | Top-3 | Top-5 | Ef.@1 | Ef.@3 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Genie-aided | Baseline | 0 | — | 1,000 | 1,000 | 1,000 | 100,00 | 100,00 | 100,00 | 5,616 | 5,616 |
| DFT (512) | Baseline | 0 | — | 1,000 | 1,000 | 1,000 | 100,00 | 100,00 | 100,00 | 3,626 | 3,626 |
| Większościowy | Baseline | 4 szt. | — | 0,271 | 0,435 | 0,566 | 9,11 | 25,91 | 41,66 | 1,520 | 2,437 |
| DLCB-1 | MLP 4×BS (PB1) | 1,84 | 89,0 | 0,940 | 0,988 | 0,994 | 70,59 | 94,31 | 97,43 | 5,276 | 5,535 |
| DLCB-2a | MLP 4×BS (PB2) | 2,10 | 89,3 | 0,943 | 0,987 | 0,993 | 71,62 | 94,40 | 97,25 | 5,291 | 5,530 |
| DLCB-2b | MLP 4×BS (PB2) | 6,30 | 136,1 | 0,940 | 0,986 | 0,994 | 71,14 | 94,21 | 97,44 | 5,275 | 5,528 |
| DLCB-2c | MLP 4×BS (PB2) | 1,31 | 72,6 | 0,938 | 0,984 | 0,991 | 70,58 | 93,82 | 96,91 | 5,264 | 5,517 |
| **DLCB-2d** | **MLP 4×BS (PB2)** | **1,58** | **77,8** | **0,944** | **0,988** | **0,994** | **71,90** | **94,50** | **97,43** | **5,298** | **5,535** |
| DLCB-3 | MLP klas. 4×BS | 2,10 | 110,5 | 0,916 | **0,989** | **0,998** | 64,71 | 93,92 | **98,31** | 5,138 | **5,545** |
| DLCB-4 | MLP 1×wsp. (PB2) | 0,92 | 38,5 | 0,940 | 0,988 | 0,996 | 70,23 | 94,20 | 97,75 | 5,274 | 5,537 |
| DLCB-4s | MLP 1×wsp. (PB2) | 0,72 | **34,8** | 0,938 | 0,986 | 0,993 | 70,40 | 93,89 | 97,12 | 5,266 | 5,523 |
| DLCB-5 | 1D-CNN 4×BS | **0,65** | 153,5 | 0,910 | 0,985 | 0,992 | 62,72 | 93,26 | 96,88 | 5,109 | 5,517 |

Wyniki zestawione w tabeli 9 potwierdzają wysoką skuteczność wszystkich badanych sieci neuronowych względem punktów odniesienia. Wyczerpujące przeszukiwanie książki kodowej `DFT (512)` wyznacza wprawdzie wiązkę optymalną (Top-1 = 100,00%, `r@1` = 1,000), jednak narzut czasowy treningu 512 wiązek obniża jego efektywność spektralną netto do 3,626 bit/s/Hz (strata 35,4% względem górnej granicy *Genie-aided* wynoszącej 5,616 bit/s/Hz). Replikowany model referencyjny `DLCB-1` (PB1) osiąga 5,276 bit/s/Hz w Top-1 (93,9% granicy *Genie-aided*), przewyższając metodę bazową `DFT (512)` o 1,650 bit/s/Hz (+45,5%) i spełniając kryterium spójności z wynikami publikacji referencyjnej (PB1; szczegółowe porównanie przedstawiono w rozdziale 5). Wśród architektur badanych w ramach PB2 najlepszą jakość w ujęciu Top-1 uzyskuje wariant `DLCB-2d` (5,298 bit/s/Hz, `r@1` = 0,944, Top-1 = 71,90%), w ujęciu Top-3 i Top-5 prowadzi wariant klasyfikacyjny `DLCB-3` (5,545 bit/s/Hz, `r@5` = 0,998, Top-5 = 98,31%), natomiast sieci ze współdzielonym korpusem (`DLCB-4` i `DLCB-4s`) zachowują niemal identyczną efektywność (5,274 i 5,266 bit/s/Hz) przy ponad dwukrotnie krótszym czasie inferencji i ponad dwukrotnie mniejszej liczbie parametrów.

W celu pełnego udokumentowania etapu selekcji modeli (zgodnie z zasadą niewykorzystywania zbioru testowego do doboru modeli) w tabeli 10 zestawiono również wyniki uzyskane na **zbiorze walidacyjnym** w notatniku `03_modelowanie.ipynb` — obejmujące zarówno punkty odniesienia i sieci neuronowe, jak i klasyczne algorytmy uczenia maszynowego (`scikit-learn`).

Tabela 10. Porównanie wszystkich kandydatów (w tym modeli klasycznych `scikit-learn`) na zbiorze walidacyjnym (źródło: `outputs/tables/03_modelowanie_porownanie_walidacja.csv`). Skróty: *Param.* — liczba parametrów [mln]; *Tr.* — czas treningu [s]; *ms/1k* — czas inferencji [ms/1 000 UE]; *r@1* — `rate_norm` Top-1; *Top-k* — trafność [%].

| Model | Rodzina | Wejście | Zadanie | Param. [mln] | Tr. [s] | ms/1k | r@1 | Top-1 | Top-3 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Genie-aided | Baseline | — | — | 0 | — | — | 1,000 | 100,00 | 100,00 |
| Większościowy | Baseline | — | Klas. | 4 szt. | — | — | 0,270 | 8,77 | 25,98 |
| DLCB-1 | MLP 4×BS | `Re_256` | Regr. | 1,84 | — | 101,3 | 0,938 | 70,17 | 94,15 |
| DLCB-2a | MLP 4×BS | `ReIm_512` | Regr. | 2,10 | — | 104,5 | 0,941 | 71,47 | 94,29 |
| DLCB-2b | MLP 4×BS | `ReIm_512` | Regr. | 6,30 | — | 152,7 | 0,939 | 70,78 | 94,36 |
| DLCB-2c | MLP 4×BS | `ReIm_512` | Regr. | 1,31 | — | 80,4 | 0,936 | 70,44 | 93,89 |
| **DLCB-2d** | **MLP 4×BS** | `ReIm_512` | Regr. | **1,58** | — | **89,5** | **0,942** | **71,60** | **94,53** |
| DLCB-3 | MLP 4×BS | `ReIm_512` | Klas. | 2,10 | — | 112,6 | 0,913 | 64,35 | 94,16 |
| DLCB-4 | MLP 1×wsp. | `ReIm_512` | Regr. | 0,92 | — | 35,1 | 0,939 | 70,19 | 94,08 |
| DLCB-4s | MLP 1×wsp. | `ReIm_512` | Regr. | 0,72 | — | **30,2** | 0,937 | 70,61 | 93,83 |
| DLCB-5 | 1D-CNN 4×BS | `CNN1D` | Regr. | **0,65** | — | 148,5 | 0,907 | 62,39 | 93,09 |
| `LogReg_PCA` | `sklearn` | `ReIm_512` | Klas. | — | 100,2 | **10,7** | 0,294 | 9,60 | 26,21 |
| `SVM_PCA` | `sklearn` | `ReIm_512` | Klas. | — | 117,1 | 4 361,4 | 0,624 | 29,86 | 65,68 |
| `RandomForest` | `sklearn` | `ReIm_512` | Klas. | — | 813,2 | 66,8 | 0,579 | 27,49 | 61,45 |

**Uzasadnienie odrzucenia modeli klasycznych na etapie walidacji**

Klasyczne modele z biblioteki `scikit-learn` nie zostały przekazane do końcowej ewaluacji na odłożonym zbiorze testowym (tabela 9), ponieważ wyraźnie ustępowały wszystkim sieciom neuronowym pod względem jakości predykcji lub czasu inferencji:

- **`LogReg_PCA`** (model liniowy): uzyskał wynik niemal nieróżniący się od klasyfikatora większościowego (`rate_norm` Top-1 = 0,294 wobec 0,270, Top-1 = 9,60% wobec 8,77%), co potwierdza silnie nieliniowy charakter odwzorowania między próbkami kanału OFDM a optymalną wiązką DFT.
- **`RandomForest`** (zespół drzew decyzyjnych): poprawił wynik względem poziomu bazowego (`rate_norm` Top-1 = 0,579, Top-1 = 27,49%, Top-3 = 61,45%), jednak pozostawał o ponad **0,36** w `rate_norm` i **44 p.p.** w Top-1 za najlepszą siecią MLP (`DLCB-2d`), przy długim czasie treningu (813,2 s).
- **`SVM_PCA`**: okazał się najlepszym modelem klasycznym (`rate_norm` Top-1 = 0,624, Top-1 = 29,86%, Top-3 = 65,68%), ale wciąż osiągał wynik o ponad **0,31** w `rate_norm` i **41 p.p.** w Top-1 gorszy niż sieci neuronowe. Dodatkowo jego czas inferencji (4 361,4 ms / 1 000 UE) był niemal **50× dłuższy** niż `DLCB-2d` (89,5 ms) i **144× dłuższy** niż `DLCB-4s` (30,2 ms), co dyskwalifikuje go pod kątem wymagań wdrożeniowych PB3.

Z tego względu do jednorazowego testu końcowego na zbiorze odłożonym dopuszczono wyłącznie punkty odniesienia oraz rodzinę modeli głębokich (`DLCB-1`–`DLCB-5`).

## 4.2. Wizualizacja jakości predykcji

Szczegółową ocenę zachowania porównywanych modeli na odłożonym zbiorze testowym ($N = 10\,896$ UE) przedstawiono na rysunkach 6–8, wygenerowanych w notatniku `04_wyniki_i_wykresy.ipynb`.

![Rysunek 6. Porównanie trafności Top-1, Top-3 oraz Top-5 na odłożonym zbiorze testowym (20%, $N = 10\,896$ UE; źródło: opracowanie własne na podstawie `04_wyniki_i_wykresy.ipynb`).](../outputs/figures/04_porownanie_modeli_top_k.png)

Rysunek 6 zestawia trafność klasyfikacji Top-1, Top-3 i Top-5 sieci neuronowych względem klasyfikatora większościowego (9,11% / 25,91% / 41,66%). Każda z badanych sieci wyraźnie przewyższa ten punkt odniesienia — najlepsze modele osiągają ponad 71% trafności Top-1 oraz około 94% w Top-3 i 97–98% w Top-5. Wśród modeli regresyjnych najwyższą trafność Top-1 i Top-3 uzyskuje wariant `DLCB-2d` (71,90% i 94,50%), natomiast wariant klasyfikacyjny `DLCB-3` ustępuje mu w Top-1 (64,71%), lecz osiąga najwyższą trafność Top-5 (98,31%). Zauważalnie niższy wynik Top-1 notuje także architektura konwolucyjna `DLCB-5` (62,72%), przy zachowaniu zbliżonej trafności Top-3 (93,26%).

![Rysunek 7. Kompromis pomiędzy jakością predykcji (`rate_norm` Top-1) a czasem inferencji na 1 000 UE w kontekście wymagań wdrożeniowych PB3 (odłożony zbiór testowy, 20%; źródło: opracowanie własne na podstawie `04_wyniki_i_wykresy.ipynb`).](../outputs/figures/04_pareto_jakosc_latencja.png)

Rysunek 7 obrazuje kompromis między jakością (`rate_norm` Top-1) a czasem inferencji (na 1 000 UE). Najkorzystniej na froncie Pareto układają się modele `DLCB-2d` (najwyższa jakość 0,944 przy 77,8 ms) oraz modele ze współdzielonym korpusem `DLCB-4` (0,940 przy 38,5 ms) i `DLCB-4s` (0,938 przy 34,8 ms), które redukują czas inferencji ponad dwukrotnie względem niezależnych sieci `4×BS` kosztem zaledwie 0,004–0,006 w `rate_norm` Top-1. Model referencyjny `DLCB-1` (0,940 przy 89,0 ms) jest tym samym zdominowany w sensie Pareto zarówno przez `DLCB-2d`, jak i pod względem efektywności obliczeniowej przez `DLCB-4`. Z kolei `DLCB-2b` (136,1 ms), `DLCB-3` (110,5 ms) i `DLCB-5` (153,5 ms) są wyraźnie wolniejsze i nie przynoszą poprawy w Top-1.

![Rysunek 8. Kompromis pomiędzy jakością predykcji (`rate_norm` Top-1) a złożonością modelu wyrażoną liczbą parametrów [mln] (odłożony zbiór testowy, 20%; źródło: opracowanie własne na podstawie `04_wyniki_i_wykresy.ipynb`).](../outputs/figures/04_pareto_jakosc_parametry.png)

Analogiczny obraz przedstawia rysunek 8 w ujęciu liczby parametrów. Zwiększenie pojemności sieci w `DLCB-2b` do 6,30 mln parametrów (ok. 4× więcej niż w `DLCB-2d` liczącym 1,58 mln parametrów) nie przekłada się na wzrost jakości (0,940 wobec 0,944). Warianty współdzielone `DLCB-4` (0,92 mln) i `DLCB-4s` (0,72 mln) łączą mały rozmiar z jakością bardzo zbliżoną do modeli znacznie większych, co czyni je atrakcyjnymi kandydatami do wdrożenia w środowisku NVIDIA AI Aerial (PB3). Najmniejszy pod względem liczby parametrów `DLCB-5` (0,65 mln) osiąga jednak najniższą wartość `rate_norm` Top-1 (0,910), a zarazem najdłuższy czas inferencji.

## 4.3. Analiza ważności cech

W badaniu cech kanału radiowego wykorzystano podejście ablacyjne na poziomie grup cech wejściowych. Bezpośrednie porównanie modelu referencyjnego `DLCB-1` (tylko część rzeczywista `Re(r)`, 256 cech) z wariantem `DLCB-2a` (pełna reprezentacja zespolona `Re(r) + Im(r)`, 512 cech, przy identycznej pojemności warstw ukrytych `5×256`) wykazuje, że dołączenie składowej urojonej `Im(r)` poprawia jakość predykcji na zbiorze testowym:

- trafność **Top-1** wzrasta z 70,59% do 71,62% (+1,03 p.p.),
- znormalizowana przepływność **`rate_norm` Top-1** rośnie z 0,940 do 0,943 (+0,003),
- efektywność spektralna netto Top-1 wzrasta z 5,276 do 5,291 bit/s/Hz (+0,015 bit/s/Hz).

Wynik ten potwierdza, że informacja fazowa zawarta w składowej urojonej stanowi istotne uzupełnienie części rzeczywistej dla zadania skoordynowanego doboru wiązki.

Aby uzupełnić ablację o ocenę *post-hoc* odporną na współliniowość sąsiednich podnośnych OFDM, przeprowadzono **grupową analizę ważności cech metodą permutacyjnej ważności cech (ang. *Permutation Feature Importance*, PFI)** dla modelu lidera `DLCB-2d` na odłożonym zbiorze testowym ($N = 10\,896$ UE, 10 powtórzeń, stałe ziarno losowe z `config.yaml`; moduł `src/analiza_pfi.py`). Wszystkie cechy w danej grupie permutowano tym samym wektorem wierszy, co zachowuje wewnętrzną strukturę korelacji w obrębie grupy. Zestawienie wyników przedstawiono na rysunku 9 (szczegółowe tabele: `outputs/tables/04_pfi_macierz_bs.csv` oraz `outputs/tables/04_pfi_grupy_cech.csv`).

![Rysunek 9. Grupowa ważność cech (PFI) dla modelu `DLCB-2d` na odłożonym zbiorze testowym ($N = 10\,896$ UE, 10 powtórzeń): (A) macierz wpływu stacji bazowych `4×4`, (B) wpływ 8 pasm częstotliwościowych OFDM, (C) wkład części rzeczywistej `Re(r)`, urojonej `Im(r)` oraz pełnego sygnału `Re(r)+Im(r)` (źródło: opracowanie własne na podstawie `src/analiza_pfi.py`).](../outputs/figures/04_pfi_dlcb2d.png)

Z przeprowadzonej analizy wynikają trzy istotne wnioski:

1. **Rzeczywista koordynacja między stacjami bazowymi (Panel A):** permutacja cech kanału `BS4` powoduje największy spadek jakości nie tylko dla własnego modelu, lecz przede wszystkim dla modelu `BS3` ($\Delta r@1 = 0{,}753$, $\Delta\text{Top-1} = 71{,}93$ p.p.; dla własnego `BS4`: $0{,}433$) oraz `BS6` ($0{,}530$). Analogicznie permutacja `BS3` najsilniej obniża wynik modelu `BS4` ($\Delta r@1 = 0{,}738$, $\Delta\text{Top-1} = 72{,}03$ p.p.; dla własnego `BS3`: $0{,}410$) oraz `BS5` ($0{,}454$). Stacje `BS5` i `BS6` wnoszą mniejszy wpływ krzyżowy ($0{,}091\text{–}0{,}189$), ale zachowują istotne znaczenie własne ($0{,}200$ i $0{,}225$). Wynik ten stanowi bezpośrednie potwierdzenie, że sieć uczy się **skoordynowanej geometrii całego środowiska**, wykorzystując kanały dominujących stacji do rozróżniania wiązek sąsiednich BS.
2. **Udział wszystkich pasm częstotliwościowych OFDM (Panel B):** każde z 8 pasm (po 8 podnośnych we wszystkich 4 BS) wykazuje znaczący wpływ na jakość ($\Delta r@1$ od $0{,}121$ do $0{,}190$, $\Delta\text{Top-1}$ od $21{,}81$ do $27{,}29$ p.p.). Rozkład jest niemal symetryczny względem środka pasma: najwyższy wkład mają pasma środkowe 24–31 ($0{,}189$) i 32–39 ($0{,}190$), a nieco niższy pasma 8–15 ($0{,}121$) i 48–55 ($0{,}130$). Bardzo niskie odchylenia standardowe między powtórzeniami ($\pm 0{,}001\text{–}0{,}002$) potwierdzają stabilność tych obserwacji.
3. **Równoważny wkład części `Re(r)` i `Im(r)` (Panel C):** w wytrenowanym na pełnym sygnale modelu `DLCB-2d` permutacja samej składowej rzeczywistej (256 cech) i samej składowej urojonej (256 cech) powoduje niemal identyczny spadek jakości ($\Delta r@1 = 0{,}513 \pm 0{,}002$ wobec $0{,}516 \pm 0{,}002$; $\Delta\text{Top-1} = 53{,}97$ wobec $54{,}08$ p.p.), a jednoczesna permutacja obu składowych obniża `rate_norm` Top-1 o $0{,}732 \pm 0{,}001$ ($65{,}65$ p.p.). Potwierdza to, że model w równym stopniu korzysta z obu składowych sygnału zespolonego.

## 4.4. Analiza błędów

Systematyczną analizę błędów przeprowadzono dla najlepszego modelu w ujęciu Top-1, tj. `DLCB-2d`, na odłożonym zbiorze testowym obejmującym $N = 10\,896$ UE dla 4 stacji bazowych (łącznie $43\,584$ decyzji `UE × BS`). Rysunek 10 przedstawia rozkład błędu indeksu wiązki $\Delta \mathrm{idx} = \mathrm{idx}_{\mathrm{pred}} - \mathrm{idx}_{\mathrm{prawda}}$ oraz rzeczywistej znormalizowanej przepływności `rate_norm` dla błędnych predykcji Top-1.

![Rysunek 10. Analiza błędów modelu `DLCB-2d` na odłożonym zbiorze testowym: (po lewej) histogram błędu indeksu wiązki $\Delta\mathrm{idx}$ dla wszystkich $43\,584$ decyzji (w tym poprawnych $\Delta\mathrm{idx} = 0$, obcięty do $[-10, 10]$); (po prawej) rozkład rzeczywistego `rate_norm` dla błędnych decyzji Top-1 (źródło: opracowanie własne na podstawie `04_wyniki_i_wykresy.ipynb`).](../outputs/figures/04_analiza_bledow_wiazki.png)

Analiza rozkładu błędów prowadzi do trzech kluczowych obserwacji:

1. **Dominacja pomyłek w sąsiednich wiązkach:** przy trafności Top-1 równej 71,90% błędne decyzje dotyczą 28,10% przypadków `UE × BS`. Spośród wszystkich błędów aż **79,70%** stanowi przesunięcie o dokładnie jedną sąsiednią wiązkę ($\lvert \Delta \mathrm{idx} \rvert = 1$). Rozkład $\Delta \mathrm{idx}$ jest symetryczny wokół zera, co wskazuje na brak systematycznego przesunięcia kierunkowego modelu.
2. **Niski koszt jakościowy większości błędów:** mediana `rate_norm` dla *błędnych* decyzji Top-1 wynosi **0,8817**, a na prawym panelu rysunku 10 dominują obserwacje z przedziału 0,90–1,00. Oznacza to, że większość formalnych pomyłek klasyfikacyjnych wynika z wyboru sąsiedniej wiązki DFT o zbliżonym zysku energetycznym i nie powoduje istotnego spadku przepływności.
3. **Rzadkie błędy dalekiego zasięgu i rola predykcji Top-3:** jedynie niewielka część błędów znajduje się w ogonach rozkładu ($\lvert \Delta \mathrm{idx} \rvert \ge 10$ lub `rate_norm` < 0,20), co jest typowe dla trudnych warunków wielodrogowych lub obszarów przejściowych między dominującymi ścieżkami odbić. Zastosowanie schematu Top-3 (przekazanie trzech najlepszych kandydatów do krótkiego dostrojenia) niemal całkowicie eliminuje wpływ niepewności wokół wiązek sąsiednich — trafność rośnie z 71,90% do 94,50%, średnie `rate_norm` z 0,944 do 0,988, a efektywność spektralna netto z 5,298 do 5,535 bit/s/Hz (kosztem minimalnego dodatkowego narzutu na dostrojenie wiązki).

## 4.5. Weryfikacja wdrożeniowa i zgodność z NVIDIA AI Aerial (PB3)

W celu odpowiedzi na pytanie badawcze PB3 przeprowadzono weryfikację wdrożeniową dla czterech reprezentatywnych modeli: referencyjnego `DLCB-1` (PB1), lidera jakości `DLCB-2d` (PB2) oraz kandydatów wdrożeniowych ze współdzielonym korpusem `DLCB-4` i `DLCB-4s` (PB2). Ze względu na brak dostępu do fizycznego klastra z GPU NVIDIA i pełnym stosem NVIDIA AI Aerial weryfikacja obejmuje empiryczny eksport do standardu ONNX (format wejściowy dla TensorRT / `pyAerial`), audyt zgodności operatorów, test równoważności numerycznej oraz pomiar czasu inferencji (Keras vs ONNX Runtime na CPU `Intel Core i5-8365U`, 8 wątków, 23 GB RAM) zrealizowane w module `src/weryfikacja_pb3.py`.

Tabela 11. Zgodność architektoniczna, eksport ONNX/TensorRT oraz wymagania obliczeniowo-pamięciowe wybranych modeli (źródło: `outputs/tables/04_pb3_zgodnosc_onnx.csv`, odłożony zbiór testowy $N = 10\,896$ UE). Skróty: *Gr.* — liczba niezależnych grafów ONNX; *Węzły* — łączna liczba węzłów obliczeniowych; *MFLOPs* — miliony operacji zmiennoprzecinkowych na 1 UE; *FP32 / FP16* — pamięć samych wag [MB]; *.keras / .onnx* — rozmiar plików na dysku [MB].

| Model | Gr. | Węzły | Operatory ONNX | Zgodny z TRT | $\max\|\Delta \hat{y}\|$ | $\Delta r@1$ | MFLOPs / UE | FP32 [MB] | FP16 [MB] | `.keras` [MB] | `.onnx` [MB] |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DLCB-1 | 4 | 48 | `Gemm+Relu` | Tak (100%) | $6{,}26 \times 10^{-7}$ | 0,000000 | 3,677 | 7,03 | 3,51 | 21,28 | 7,03 |
| DLCB-2d | 4 | 32 | `Gemm+Relu` | Tak (100%) | $5{,}96 \times 10^{-7}$ | 0,000000 | 3,151 | 6,02 | 3,01 | 18,20 | 6,02 |
| DLCB-4 | 1 | 12 | `Gemm+Relu` | Tak (100%) | $5{,}96 \times 10^{-7}$ | 0,000000 | 1,838 | 3,51 | 1,76 | 10,59 | 3,51 |
| DLCB-4s | 1 | 6 | `Gemm+Relu` | Tak (100%) | $5{,}36 \times 10^{-7}$ | 0,000000 | 1,444 | 2,76 | 1,38 | 8,31 | 2,76 |

Wyniki w tabeli 11 potwierdzają pełną gotowość architektoniczną wszystkich analizowanych modeli do uruchomienia w potoku inferencyjnym NVIDIA AI Aerial (TensorRT / `pyAerial`) **bez jakichkolwiek zmian w architekturze**:

- **100% natywnej zgodności operatorowej:** wszystkie cztery modele składają się wyłącznie z warstw gęstych `Dense` z aktywacją `ReLU` (warstwy `Dropout` są operacjami tożsamościowymi podczas inferencji). Po eksporcie do ONNX (`opset 17`) grafy zawierają wyłącznie standardowe operatory `Gemm` i `Relu`, które są natywnie wspierane i łączone (*layer fusion*) przez silnik TensorRT.
- **Pełna równoważność numeryczna:** na całym zbiorze testowym ($N = 10\,896$ UE) maksymalna bezwzględna różnica predykcji $\max|\Delta \hat{y}|$ nie przekracza $6{,}26 \times 10^{-7}$ (`MAE` rzędu $10^{-13}\text{–}10^{-10}$), co wynika wyłącznie z precyzji arytmetyki `float32`. Różnice metryk `rate_norm` Top-1 oraz trafności Top-1 wynoszą dokładnie `0,000`.
- **Niewielkie wymagania pamięciowe i redukcja rozmiaru plików:** usunięcie stanu optymalizatora i metadanych treningowych podczas eksportu zmniejsza rozmiar plików na dysku dokładnie **3-krotnie** (np. z 21,28 do 7,03 MB dla `DLCB-1` i z 8,31 do 2,76 MB dla `DLCB-4s`). W precyzji FP16 (standardowej dla rdzeni Tensor w GPU NVIDIA) wagi modelu `DLCB-4s` zajmują zaledwie 1,38 MB, a pojedynczy przebieg inferencji wymaga 1,444 MFLOPs.

Tabela 12. Porównanie czasu inferencji między środowiskiem bazowym Keras (TensorFlow, `@tf.function`) a ONNX Runtime (C++, CPU) w trybie pojedynczego UE (`batch_size = 1`, 200 powtórzeń) oraz wsadowym (`batch_size = 1 000`, 20 powtórzeń; źródło: `outputs/tables/04_pb3_benchmark_inferencji.csv`).

| Model | Gr. | Keras b=1 med. [ms] | Keras b=1 p95 [ms] | ORT b=1 med. [ms] | ORT b=1 p95 [ms] | Przysp. b=1 | Keras b=1 000 [ms] | ORT b=1 000 [ms] | Przysp. b=1 000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DLCB-1 | 4 | 3,042 | 4,292 | 0,639 | 4,785 | 4,76× | 25,57 | 65,49 | 0,39× |
| DLCB-2d | 4 | 3,113 | 4,633 | 0,400 | 0,941 | 7,78× | 23,65 | 76,12 | 0,31× |
| DLCB-4 | 1 | 0,969 | 1,504 | **0,116** | 0,205 | 8,39× | 18,11 | **16,27** | **1,11×** |
| **DLCB-4s** | **1** | **0,806** | **1,319** | **0,081** | **0,118** | **9,96×** | **11,49** | 15,78 | 0,73× |

![Rysunek 11. Porównanie czasu inferencji między środowiskiem bazowym Keras (TensorFlow) a ONNX Runtime (C++, CPU) w trybie czasu rzeczywistego (`wsad = 1 UE`, skala logarytmiczna z zaznaczonym budżetem slotu 5G NR 60 GHz równym 0,125 ms) oraz w trybie wsadowym (`wsad = 1 000 UE`; źródło: opracowanie własne na podstawie `src/weryfikacja_pb3.py`).](../outputs/figures/04_pb3_porownanie_inferencji.png)

Zestawienie w tabeli 12 i na rysunku 11 uwidacznia trzy istotne właściwości wdrożeniowe:

1. **Redukcja narzutu wywołania w trybie czasu rzeczywistego (`wsad = 1 UE`):** przejście z warstwy wykonawczej Python/Keras do natywnego silnika C++ (ONNX Runtime) skraca medianę latencji od **4,76×** (`DLCB-1`: z 3,042 do 0,639 ms) do **9,96×** (`DLCB-4s`: z 0,806 do 0,081 ms). Dla obu architektur ze współdzielonym korpusem (`DLCB-4`: 0,116 ms; `DLCB-4s`: 0,081 ms) mediana czasu inferencji schodzi **poniżej długości pojedynczego slotu 5G NR w paśmie 60 GHz ($0{,}125\text{ ms}$ przy $\Delta f = 120\text{ kHz}$)** nawet na zwykłym procesorze CPU — a dla `DLCB-4s` również 95. percentyl (0,118 ms) mieści się w tym budżecie.
2. **Wyraźna przewaga pojedynczego grafu (`1×wsp.` vs `4×BS`):** w środowisku Keras oraz ONNX Runtime modele `DLCB-1` i `DLCB-2d` wymagają czterokrotnego wywołania osobnych grafów dla stacji `BS3`–`BS6`, przez co w trybie pojedynczego UE są **3,5–7,9× wolniejsze** niż `DLCB-4` i `DLCB-4s`. Redukcja liczby grafów z 4 do 1 ma kluczowe znaczenie także w docelowym potoku TensorRT / `pyAerial`, ponieważ minimalizuje narzut uruchamiania kerneli GPU (*kernel launch overhead*).
3. **Odmienne zachowanie w trybie wsadowym (`wsad = 1 000 UE`):** przy dużych wsadach narzut wywołania przestaje dominować i o wydajności decyduje wielowątkowość bibliotek algebry liniowej (`oneDNN`/`Eigen` w TensorFlow vs domyślna konfiguracja wątków ONNX Runtime). W tym trybie Keras osiąga krótszy czas niż ONNX Runtime dla modeli wielografowych (`DLCB-1`: 25,57 vs 65,49 ms; `DLCB-2d`: 23,65 vs 76,12 ms) i `DLCB-4s` (11,49 vs 15,78 ms), natomiast `DLCB-4` jest szybszy w ONNX Runtime (16,27 vs 18,11 ms).

Aby uzupełnić pomiary CPU o docelową klasę sprzętu dla wdrożeń *edge / AI-RAN*, identyczny zestaw wyeksportowanych plików `.onnx` uruchomiono w środowisku Google Colab na akceleratorze **NVIDIA L4** (23 034 MiB VRAM, sterownik `580.82.07`, notatnik `05_pb3_colab_tensorrt.ipynb`), porównując cztery ścieżki wykonawcze: **Keras (GPU)**, **ONNX Runtime CUDA**, **NVIDIA TensorRT FP32** oraz **NVIDIA TensorRT FP16**.

Tabela 13. Porównanie czasu inferencji na akceleratorze **GPU NVIDIA L4** (23 034 MiB VRAM) w trybie czasu rzeczywistego (`batch_size = 1`, 200 powtórzeń) oraz wsadowym (`batch_size = 1 000`, 50 powtórzeń; źródło: `outputs/tables/04_pb3_colab_gpu_benchmark.csv`). Wszystkie czasy wyrażono w milisekundach [ms].

| Model | Gr. | Keras b=1 | ORT CUDA b=1 | TRT FP32 b=1 | TRT FP16 b=1 | Keras b=1 000 | ORT CUDA b=1 000 | TRT FP32 b=1 000 | TRT FP16 b=1 000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DLCB-1 | 4 | 1,855 | 0,655 | 0,640 | 0,940 | 5,422 | 3,764 | 3,845 | 4,033 |
| DLCB-2d | 4 | 1,354 | 0,501 | 0,485 | 0,484 | 5,237 | 4,506 | 4,476 | 4,485 |
| DLCB-4 | 1 | 0,811 | 0,193 | 0,160 | 0,159 | 3,492 | 2,413 | 2,431 | **2,397** |
| **DLCB-4s** | **1** | **0,650** | **0,099** | **0,123** | 0,144 | **3,450** | **2,343** | **2,344** | 2,366 |

![Rysunek 12. Porównanie czasu inferencji modeli PB1/PB2 na akceleratorze GPU NVIDIA L4 (23 034 MiB VRAM): (A) tryb czasu rzeczywistego (`wsad = 1 UE`, skala logarytmiczna z linią budżetu slotu 5G NR 60 GHz równego 0,125 ms), (B) tryb wsadowy (`wsad = 1 000 UE`; źródło: opracowanie własne na podstawie `notebooks/05_pb3_colab_tensorrt.ipynb`).](../outputs/figures/04_pb3_colab_gpu_porownanie.png)

Pomiary na GPU NVIDIA L4 (tabela 13, rysunek 12) dostarczają trzech kluczowych wniosków wdrożeniowych:

1. **Wyraźne przyspieszenie ONNX Runtime CUDA i TensorRT względem Keras na tym samym GPU:** w trybie pojedynczego UE silniki CUDA / TensorRT są **2,7–6,6× szybsze** niż Keras (`DLCB-4s`: z 0,650 ms do **0,099 ms** w ORT CUDA i **0,123 ms** w TensorRT FP32; `DLCB-4`: z 0,811 ms do **0,159 ms** w TensorRT FP16). Oba najlepsze wyniki dla `DLCB-4s` mieszczą się w budżecie pojedynczego slotu 5G NR w paśmie 60 GHz ($0{,}125\text{ ms}$).
2. **Skokowa przewaga GPU w przetwarzaniu wsadowym (`1 000 UE`):** względem pomiarów na CPU (tabela 12) karta NVIDIA L4 skraca czas inferencji 1 000 użytkowników od **4,7×** (Keras `DLCB-1`: 25,57 → 5,42 ms) do nawet **17×** (ORT `DLCB-2d`: 76,12 → 4,51 ms; ORT `DLCB-1`: 65,49 → 3,76 ms). W tym trybie wszystkie modele współdzielone (`DLCB-4` i `DLCB-4s`) obsługują 1 000 UE w zaledwie **2,34–2,43 ms** (ok. **2,3–2,4 µs / UE**).
3. **Ograniczony zysk z FP16 przy bardzo małych sieciach:** w trybie `batch_size = 1` precyzja FP16 nie przewyższa jednoznacznie FP32 (`DLCB-1`: 0,940 vs 0,640 ms; `DLCB-4s`: 0,144 vs 0,123 ms). Ponieważ badane modele są bardzo małe (1,44–3,68 MFLOPs/UE), ich czas wykonania jest ograniczony głównie przez narzut uruchamiania kerneli oraz transfery i konwersje precyzji (`FP32 ↔ FP16`) na granicach grafu, a nie przez przepustowość obliczeniową rdzeni Tensor. W pełnym potoku `cuPHY` / `pyAerial` z natywnymi buforami FP16 i CUDA Graphs narzut ten jest eliminowany.

Podsumowując wymagania sprzętowe: samo środowisko eksperymentalne (CPU `Intel Core i5-8365U`, 23 GB RAM, brak CUDA) jest wystarczające do walidacji zgodności ONNX i wstępnego profilowania latencji, natomiast pełne uruchomienie platformy **NVIDIA AI Aerial** (`cuPHY`, `pyAerial`, cyfrowy bliźniak i przetwarzanie warstwy fizycznej w czasie rzeczywistym) wymaga dedykowanego serwera z układem GPU NVIDIA wyposażonym w rdzenie Tensor (np. L4, A100 lub platforma Grace Hopper), obsługą CUDA/TensorRT oraz pamięci VRAM na potrzeby całego stosu RAN [@cohenarazi2025aerial; @cammerer2025sionna]. Pamięć samych wag badanych modeli (1,38–3,51 MB w FP16) stanowi przy tym pomijalny ułamek zasobów takiego akceleratora (poniżej 0,02% z 23 034 MiB VRAM karty NVIDIA L4).

\newpage
