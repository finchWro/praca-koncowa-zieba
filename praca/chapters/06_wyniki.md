# 4. Wyniki

<!-- Wymagania formalne: 5–8 stron.
Elementy obowiązkowe (§3, §4, §7):
- Tabela porównawcza wyników punktu odniesienia (baseline) i modeli właściwych na zbiorze walidacyjnym i testowym.
- Minimum 3 merytoryczne wykresy (np. krzywe ROC/PR, macierz pomyłek, krzywe uczenia, residual plots).
- Analiza istotności cech (feature importance odporna na współliniowość, np. permutation importance lub SHAP).
- Analiza błędów modelu: systematyczne zbadanie przypadków, w których model zawodzi (false positives / false negatives).
-->

## 4.1. Porównanie modeli z punktem odniesienia

Tabela 9. Zbiorcze zestawienie metryk punktów odniesienia oraz modeli sieci neuronowych na odłożonym zbiorze testowym ($N = 10\,896$ UE, GPU NVIDIA L4; źródło: `outputs/tables/04_wyniki_test_final.csv`). Czas inferencji mierzono wysokopoziomową metodą `model.predict(batch_size=256)` bez fazy rozgrzewki (*warm-up*, z jednorazowym narzutem kompilacji grafu i pętli Keras) w celu względnego porównania architektur w PB2; docelowe profilowanie latencji po rozgrzewce przedstawiono w sekcji 4.5 (tabele 12–13). Wartości w trzech ostatnich kolumnach podano kolejno dla schematów **Top-1 / Top-3 / Top-5**. Pogrubieniem wyróżniono najlepsze wyniki wśród modeli sieci neuronowych.

| Model | Rodzina modeli | Liczba parametrów [mln] | Czas inferencji [ms / 1 000 UE] | Znormalizowana efektywność spektralna (Top-1 / Top-3 / Top-5) | Trafność klasyfikacji [%] (Top-1 / Top-3 / Top-5) | Efektywność spektralna netto [bit/s/Hz] (Top-1 / Top-3 / Top-5) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: |
| Genie-aided | Baseline | 0 | — | 1,000 / 1,000 / 1,000 | 100,00 / 100,00 / 100,00 | 5,616 / 5,616 / 5,616 |
| DFT (512) | Baseline | 0 | — | 1,000 / 1,000 / 1,000 | 100,00 / 100,00 / 100,00 | 3,626 / 3,626 / 3,626 |
| Większościowy | Baseline | < 0,001 (4 szt.) | — | 0,271 / 0,435 / 0,566 | 9,11 / 25,91 / 41,66 | 1,520 / 2,437 / 3,166 |
| DLCB-1 | MLP 4×BS (PB1) | 1,84 | 867,1 | 0,938 / 0,985 / 0,992 | 70,32 / 93,90 / 96,99 | 5,264 / 5,520 / 5,552 |
| DLCB-2a | MLP 4×BS (PB2) | 2,10 | 691,1 | 0,942 / 0,988 / 0,994 | 71,21 / 94,48 / 97,47 | 5,287 / 5,534 / 5,565 |
| DLCB-2b | MLP 4×BS (PB2) | 6,30 | 798,7 | 0,940 / 0,988 / 0,995 | 71,14 / **94,59** / 97,65 | 5,277 / 5,537 / 5,569 |
| DLCB-2c | MLP 4×BS (PB2) | 1,31 | 361,0 | 0,940 / 0,987 / 0,993 | 71,12 / 94,16 / 97,25 | 5,277 / 5,529 / 5,559 |
| **DLCB-2d** | **MLP 4×BS (PB2)** | 1,58 | 374,2 | **0,944** / 0,987 / 0,994 | **71,68** / 94,50 / 97,46 | **5,295** / 5,532 / 5,562 |
| DLCB-3 | MLP klas. 4×BS | 2,10 | 695,1 | 0,915 / **0,990** / **0,998** | 64,82 / 94,00 / **98,23** | 5,137 / **5,548** / **5,585** |
| DLCB-4 | MLP 1×wsp. (PB2) | 0,92 | 394,3 | 0,940 / 0,988 / 0,996 | 70,56 / 94,22 / 97,65 | 5,278 / 5,536 / 5,572 |
| DLCB-4s | MLP 1×wsp. (PB2) | 0,72 | **97,3** | 0,938 / 0,985 / 0,993 | 70,29 / 93,79 / 97,08 | 5,263 / 5,520 / 5,555 |
| DLCB-5 | 1D-CNN 4×BS | **0,65** | 693,7 | 0,918 / 0,984 / 0,991 | 64,36 / 93,14 / 96,72 | 5,153 / 5,514 / 5,548 |

Wyniki zestawione w tabeli 9 potwierdzają wysoką skuteczność wszystkich badanych sieci neuronowych względem punktów odniesienia. Wyczerpujące przeszukiwanie książki kodowej `DFT (512)` wyznacza wprawdzie wiązkę optymalną (Top-1 = 100,00%, `rate_norm` Top-1 = 1,000), jednak narzut czasowy treningu 512 wiązek obniża jego efektywność spektralną netto do 3,626 bit/s/Hz (strata 35,4% względem górnej granicy *Genie-aided* wynoszącej 5,616 bit/s/Hz). Replikowany model referencyjny `DLCB-1` (PB1) osiąga 5,264 bit/s/Hz w Top-1 (93,7% granicy *Genie-aided*), przewyższając metodę bazową `DFT (512)` o 1,638 bit/s/Hz (+45,2%) i spełniając kryterium spójności z wynikami publikacji referencyjnej (PB1; szczegółowe porównanie przedstawiono w rozdziale 5). Wśród architektur badanych w ramach PB2 najlepszą jakość w ujęciu Top-1 uzyskuje wariant `DLCB-2d` (5,295 bit/s/Hz, `rate_norm` Top-1 = 0,944, Top-1 = 71,68%), w ujęciu Top-3 i Top-5 prowadzi wariant klasyfikacyjny `DLCB-3` (odpowiednio 5,548 i 5,585 bit/s/Hz, `rate_norm` Top-5 = 0,998, Top-5 = 98,23%), natomiast sieci ze współdzielonym korpusem (`DLCB-4` i `DLCB-4s`) zachowują niemal identyczną efektywność (5,278 i 5,263 bit/s/Hz) przy ponad dwukrotnie mniejszej liczbie parametrów oraz znacznie krótszym czasie inferencji (`DLCB-4s`: 97,3 ms/1 000 UE w Keras na GPU, czyli 3,8× szybciej niż `DLCB-2d` i 8,9× szybciej niż `DLCB-1`).

W celu pełnego udokumentowania etapu selekcji modeli (zgodnie z zasadą niewykorzystywania zbioru testowego do doboru modeli) w tabeli 10 zestawiono również wyniki uzyskane na **zbiorze walidacyjnym** w notatniku `03_modelowanie.ipynb` — obejmujące punkty odniesienia, sieci neuronowe (wraz z pełnym czasem treningu oraz 5-epokowego douczania *fine-tuning* na GPU NVIDIA L4) oraz klasyczne algorytmy uczenia maszynowego (`scikit-learn` na CPU tej samej instancji Colab).

Tabela 10. Porównanie wszystkich kandydatów (w tym modeli klasycznych `scikit-learn`) na zbiorze walidacyjnym (źródło: `outputs/tables/03_modelowanie_porownanie_walidacja.csv`). Sieci neuronowe (`DLCB-1`–`DLCB-5`) trenowano i oceniano na GPU **NVIDIA L4** w Google Colab (czas inferencji z `model.predict` w Keras bez rozgrzewki), natomiast modele `scikit-learn` (niekorzystające z GPU) na CPU tej samej instancji. Wartości w ostatniej kolumnie podano dla **Top-1 / Top-3**. Pogrubieniem wyróżniono najlepsze wyniki wśród sieci neuronowych.

| Model | Rodzina modeli | Wejście | Zadanie | Liczba parametrów [mln] | Czas treningu [s] | Czas douczania (5 epok) [s] | Czas inferencji [ms / 1 000 UE] | Znormalizowana efektywność spektralna (Top-1) | Trafność klasyfikacji [%] (Top-1 / Top-3) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Genie-aided | Baseline | — | — | 0 | — | — | — | 1,000 | 100,00 / 100,00 |
| Większościowy | Baseline | — | Klas. | < 0,001 (4 szt.) | — | — | — | 0,270 | 8,77 / 25,98 |
| DLCB-1 | MLP 4×BS | `Re_256` | Regr. | 1,84 | 211,1 | 15,7 | 940,3 | 0,937 | 70,21 / 93,85 |
| DLCB-2a | MLP 4×BS | `ReIm_512` | Regr. | 2,10 | 207,2 | 16,4 | 882,9 | 0,940 | 70,94 / 94,40 |
| DLCB-2b | MLP 4×BS | `ReIm_512` | Regr. | 6,30 | 189,1 | 16,6 | 825,9 | 0,939 | 71,05 / **94,72** |
| DLCB-2c | MLP 4×BS | `ReIm_512` | Regr. | 1,31 | 191,3 | 15,2 | 469,7 | 0,937 | 70,56 / 94,05 |
| **DLCB-2d** | **MLP 4×BS** | `ReIm_512` | Regr. | 1,58 | 192,4 | 15,5 | 489,6 | **0,941** | **71,35** / 94,40 |
| DLCB-3 | MLP 4×BS | `ReIm_512` | Klas. | 2,10 | 113,5 | 15,6 | 763,6 | 0,914 | 64,73 / 94,07 |
| DLCB-4 | MLP 1×wsp. | `ReIm_512` | Regr. | 0,92 | 73,5 | 4,7 | 400,3 | 0,938 | 69,99 / 94,16 |
| DLCB-4s | MLP 1×wsp. | `ReIm_512` | Regr. | 0,72 | **55,9** | **4,3** | **119,8** | 0,936 | 70,53 / 93,84 |
| DLCB-5 | 1D-CNN 4×BS | `CNN1D` | Regr. | **0,65** | 229,5 | 17,7 | 648,8 | 0,915 | 63,92 / 93,13 |
| `LogReg_PCA` | `sklearn` | `ReIm_512` | Klas. | — | 76,9 | — | 21,4 | 0,294 | 9,60 / 26,21 |
| `SVM_PCA` | `sklearn` | `ReIm_512` | Klas. | — | 95,2 | — | 5 792,7 | 0,624 | 29,86 / 65,68 |
| `RandomForest` | `sklearn` | `ReIm_512` | Klas. | — | 534,0 | — | 33,8 | 0,578 | 27,45 / 61,49 |

**Uzasadnienie odrzucenia modeli klasycznych na etapie walidacji**

Klasyczne modele z biblioteki `scikit-learn` nie zostały przekazane do końcowej ewaluacji na odłożonym zbiorze testowym (tabela 9), ponieważ wyraźnie ustępowały wszystkim sieciom neuronowym pod względem jakości predykcji lub czasu inferencji:

- **`LogReg_PCA`** (model liniowy, czas treningu na CPU: 76,9 s): uzyskał wynik niemal nieróżniący się od klasyfikatora większościowego (`rate_norm` Top-1 = 0,294 wobec 0,270, Top-1 = 9,60% wobec 8,77%), co potwierdza silnie nieliniowy charakter odwzorowania między próbkami kanału OFDM a optymalną wiązką DFT.
- **`RandomForest`** (zespół drzew decyzyjnych, czas treningu na CPU: 534,0 s): poprawił wynik względem poziomu bazowego (`rate_norm` Top-1 = 0,578, Top-1 = 27,45%, Top-3 = 61,49%), jednak pozostawał o ponad **0,36** w `rate_norm` i **43 punktów procentowych (p.p.)** w Top-1 za najlepszą siecią MLP (`DLCB-2d`), przy długim czasie treningu (niemal 10× dłuższym niż `DLCB-4s` na GPU).
- **`SVM_PCA`** (czas treningu na CPU: 95,2 s): okazał się najlepszym modelem klasycznym (`rate_norm` Top-1 = 0,624, Top-1 = 29,86%, Top-3 = 65,68%), ale wciąż osiągał wynik o ponad **0,31** w `rate_norm` i **41 p.p.** w Top-1 gorszy niż sieci neuronowe. Dodatkowo jego czas inferencji (5 792,7 ms / 1 000 UE) był niemal **12× dłuższy** niż `DLCB-2d` (489,6 ms) i **48× dłuższy** niż `DLCB-4s` (119,8 ms), co dyskwalifikuje go pod kątem wymagań wdrożeniowych PB3.

Tabela 10 ujawnia ponadto wyraźną przewagę architektur ze współdzielonym korpusem (`DLCB-4` i `DLCB-4s`) na etapie treningu oraz okresowego douczania (*fine-tuning*, LCM wg [@3gpp_tr38843; @alkhateeb2018deep]): pełny trening `DLCB-4s` na NVIDIA L4 trwa zaledwie **55,9 s** (3,4× szybciej niż `DLCB-2d` i 3,8× szybciej niż `DLCB-1`), a 5-epokowe douczenie zaledwie **4,3 s** (3,6–3,7× szybciej niż modele `4×BS`).

Z tego względu do jednorazowego testu końcowego na zbiorze odłożonym dopuszczono wyłącznie punkty odniesienia oraz rodzinę modeli głębokich (`DLCB-1`–`DLCB-5`).

## 4.2. Wizualizacja jakości predykcji

Szczegółową ocenę zachowania porównywanych modeli na odłożonym zbiorze testowym ($N = 10\,896$ UE) przedstawiono na rysunkach 6–8, wygenerowanych w notatniku `04_wyniki_i_wykresy.ipynb`.

![Rysunek 6. Porównanie trafności Top-1, Top-3 oraz Top-5 na odłożonym zbiorze testowym (20%, $N = 10\,896$ UE; źródło: opracowanie własne na podstawie `04_wyniki_i_wykresy.ipynb`).](../outputs/figures/04_porownanie_modeli_top_k.png)

Rysunek 6 zestawia trafność klasyfikacji Top-1, Top-3 i Top-5 sieci neuronowych względem klasyfikatora większościowego (9,11% / 25,91% / 41,66%). Każda z badanych sieci wyraźnie przewyższa ten punkt odniesienia — najlepsze modele osiągają ponad 71% trafności Top-1 oraz około 94% w Top-3 i 97–98% w Top-5. Wśród modeli regresyjnych najwyższą trafność Top-1 uzyskuje wariant `DLCB-2d` (71,68%; Top-3: 94,50%, tuż za `DLCB-2b` z 94,59%), natomiast wariant klasyfikacyjny `DLCB-3` ustępuje mu w Top-1 (64,82%), lecz osiąga najwyższą trafność Top-5 (98,23%). Zauważalnie niższy wynik Top-1 notuje także architektura konwolucyjna `DLCB-5` (64,36%), przy zachowaniu zbliżonej trafności Top-3 (93,14%).

![Rysunek 7. Kompromis pomiędzy jakością predykcji (`rate_norm` Top-1) a czasem inferencji na 1 000 UE w kontekście wymagań wdrożeniowych PB3 (odłożony zbiór testowy, 20%; źródło: opracowanie własne na podstawie `04_wyniki_i_wykresy.ipynb`).](../outputs/figures/04_pareto_jakosc_latencja.png)

Rysunek 7 obrazuje kompromis między jakością (`rate_norm` Top-1) a czasem inferencji (na 1 000 UE w Keras na GPU NVIDIA L4). Najkorzystniej na froncie Pareto układają się modele `DLCB-2d` (najwyższa jakość 0,944 przy 374,2 ms), `DLCB-2c` (0,940 przy 361,0 ms) oraz `DLCB-4s` (0,938 przy zaledwie 97,3 ms), który redukuje czas inferencji niemal czterokrotnie względem niezależnych sieci `4×BS` kosztem zaledwie 0,006 w `rate_norm` Top-1. Model referencyjny `DLCB-1` (0,938 przy 867,1 ms) jest tym samym zdominowany w sensie Pareto zarówno przez `DLCB-2d`, jak i pod względem efektywności obliczeniowej przez `DLCB-4` i `DLCB-4s`. Z kolei `DLCB-2b` (798,7 ms), `DLCB-3` (695,1 ms) i `DLCB-5` (693,7 ms) są wyraźnie wolniejsze i nie przynoszą poprawy w Top-1.

![Rysunek 8. Kompromis pomiędzy jakością predykcji (`rate_norm` Top-1) a złożonością modelu wyrażoną liczbą parametrów [mln] (odłożony zbiór testowy, 20%; źródło: opracowanie własne na podstawie `04_wyniki_i_wykresy.ipynb`).](../outputs/figures/04_pareto_jakosc_parametry.png)

Analogiczny obraz przedstawia rysunek 8 w ujęciu liczby parametrów. Zwiększenie pojemności sieci w `DLCB-2b` do 6,30 mln parametrów (ok. 4× więcej niż w `DLCB-2d` liczącym 1,58 mln parametrów) nie przekłada się na wzrost jakości (0,940 wobec 0,944). Warianty współdzielone `DLCB-4` (0,92 mln) i `DLCB-4s` (0,72 mln) łączą mały rozmiar z jakością bardzo zbliżoną do modeli znacznie większych, co czyni je atrakcyjnymi kandydatami do wdrożenia w środowisku NVIDIA AI Aerial (PB3). Najmniejszy pod względem liczby parametrów `DLCB-5` (0,65 mln) osiąga jednak wyraźnie niższą wartość `rate_norm` Top-1 (0,918), a zarazem długi czas inferencji.

## 4.3. Analiza ważności cech

W badaniu cech kanału radiowego wykorzystano podejście ablacyjne na poziomie grup cech wejściowych. Bezpośrednie porównanie modelu referencyjnego `DLCB-1` (tylko część rzeczywista `Re(r)`, 256 cech) z wariantem `DLCB-2a` (pełna reprezentacja zespolona `Re(r) + Im(r)`, 512 cech, przy identycznej pojemności warstw ukrytych `5×256`) wykazuje, że dołączenie składowej urojonej `Im(r)` poprawia jakość predykcji na zbiorze testowym:

- trafność **Top-1** wzrasta z 70,32% do 71,21% (+0,89 p.p.),
- znormalizowana efektywność spektralna **`rate_norm` Top-1** rośnie z 0,938 do 0,942 (+0,004),
- efektywność spektralna netto Top-1 wzrasta z 5,264 do 5,287 bit/s/Hz (+0,023 bit/s/Hz).

Wynik ten potwierdza, że informacja fazowa zawarta w składowej urojonej stanowi istotne uzupełnienie części rzeczywistej dla zadania skoordynowanego doboru wiązki.

Aby uzupełnić ablację o ocenę *post-hoc* odporną na współliniowość sąsiednich podnośnych OFDM, przeprowadzono **grupową analizę ważności cech metodą permutacyjnej ważności cech (ang. *Permutation Feature Importance*, PFI)** dla modelu lidera `DLCB-2d` na odłożonym zbiorze testowym ($N = 10\,896$ UE, 10 powtórzeń, stałe ziarno losowe z `config.yaml`; moduł `src/analiza_pfi.py`). Wszystkie cechy w danej grupie permutowano tym samym wektorem wierszy, co zachowuje wewnętrzną strukturę korelacji w obrębie grupy. Zestawienie wyników przedstawiono na rysunku 9 (szczegółowe tabele: `outputs/tables/04_pfi_macierz_bs.csv` oraz `outputs/tables/04_pfi_grupy_cech.csv`).

![Rysunek 9. Grupowa ważność cech (PFI) dla modelu `DLCB-2d` na odłożonym zbiorze testowym ($N = 10\,896$ UE, 10 powtórzeń): (A) macierz wpływu stacji bazowych `4×4`, (B) wpływ 8 pasm częstotliwościowych OFDM, (C) wkład części rzeczywistej `Re(r)`, urojonej `Im(r)` oraz pełnego sygnału `Re(r)+Im(r)` (źródło: opracowanie własne na podstawie `src/analiza_pfi.py`).](../outputs/figures/04_pfi_dlcb2d.png)

Z przeprowadzonej analizy wynikają trzy istotne wnioski:

1. **Rzeczywista koordynacja między stacjami bazowymi (Panel A):** permutacja cech kanału `BS4` powoduje największy spadek jakości nie tylko dla własnego modelu, lecz przede wszystkim dla modelu `BS3` ($\Delta r@1 = 0{,}761$, $\Delta\text{Top-1} = 73{,}20$ p.p.; dla własnego `BS4`: $0{,}436$) oraz `BS6` ($0{,}522$). Analogicznie permutacja `BS3` najsilniej obniża wynik modelu `BS4` ($\Delta r@1 = 0{,}733$, $\Delta\text{Top-1} = 70{,}64$ p.p.; dla własnego `BS3`: $0{,}415$) oraz `BS5` ($0{,}464$). Stacje `BS5` i `BS6` wnoszą mniejszy wpływ krzyżowy (0,085–0,179), ale zachowują istotne znaczenie własne ($0{,}203$ i $0{,}225$). Wynik ten stanowi bezpośrednie potwierdzenie, że sieć uczy się **skoordynowanej geometrii całego środowiska**, wykorzystując kanały dominujących stacji do rozróżniania wiązek sąsiednich BS.
2. **Udział wszystkich pasm częstotliwościowych OFDM (Panel B):** każde z 8 pasm (po 8 podnośnych we wszystkich 4 BS) wykazuje znaczący wpływ na jakość ($\Delta r@1$ od $0{,}121$ do $0{,}201$, $\Delta\text{Top-1}$ od $21{,}62$ do $27{,}86$ p.p.). Rozkład jest niemal symetryczny względem środka pasma: najwyższy wkład mają pasma środkowe 24–31 ($0{,}201$) i 32–39 ($0{,}200$), a nieco niższy pasma 8–15 ($0{,}121$) i 48–55 ($0{,}125$). Bardzo niskie odchylenia standardowe między powtórzeniami (±0,001–0,002) potwierdzają stabilność tych obserwacji.
3. **Równoważny wkład części `Re(r)` i `Im(r)` (Panel C):** w wytrenowanym na pełnym sygnale modelu `DLCB-2d` permutacja samej składowej rzeczywistej (256 cech) i samej składowej urojonej (256 cech) powoduje niemal identyczny spadek jakości ($\Delta r@1 = 0{,}517 \pm 0{,}001$ wobec $0{,}515 \pm 0{,}002$; $\Delta\text{Top-1} = 53{,}89$ wobec $53{,}80$ p.p.), a jednoczesna permutacja obu składowych obniża `rate_norm` Top-1 o $0{,}731 \pm 0{,}001$ ($65{,}46$ p.p.). Potwierdza to, że model w równym stopniu korzysta z obu składowych sygnału zespolonego.

## 4.4. Analiza błędów

Systematyczną analizę błędów przeprowadzono dla najlepszego modelu w ujęciu Top-1, tj. `DLCB-2d`, na odłożonym zbiorze testowym obejmującym $N = 10\,896$ UE dla 4 stacji bazowych (łącznie $43\,584$ decyzji `UE × BS`). Rysunek 10 przedstawia rozkład błędu indeksu wiązki $\Delta \mathrm{idx} = \mathrm{idx}_{\mathrm{pred}} - \mathrm{idx}_{\mathrm{prawda}}$ oraz rzeczywistej znormalizowanej efektywności spektralnej `rate_norm` dla błędnych predykcji Top-1.

![Rysunek 10. Analiza błędów modelu `DLCB-2d` na odłożonym zbiorze testowym: (po lewej) histogram błędu indeksu wiązki $\Delta\mathrm{idx}$ dla wszystkich $43\,584$ decyzji (w tym poprawnych $\Delta\mathrm{idx} = 0$, obcięty do $[-10, 10]$); (po prawej) rozkład rzeczywistego `rate_norm` dla błędnych decyzji Top-1 (źródło: opracowanie własne na podstawie `04_wyniki_i_wykresy.ipynb`).](../outputs/figures/04_analiza_bledow_wiazki.png)

Analiza rozkładu błędów prowadzi do trzech kluczowych obserwacji:

1. **Dominacja pomyłek w sąsiednich wiązkach:** przy trafności Top-1 równej 71,68% błędne decyzje dotyczą 28,32% przypadków `UE × BS`. Spośród wszystkich błędów aż **80,29%** stanowi przesunięcie o dokładnie jedną sąsiednią wiązkę ($\lvert \Delta \mathrm{idx} \rvert = 1$). Rozkład $\Delta \mathrm{idx}$ jest symetryczny wokół zera, co wskazuje na brak systematycznego przesunięcia kierunkowego modelu.
2. **Niski koszt jakościowy większości błędów:** mediana `rate_norm` dla *błędnych* decyzji Top-1 wynosi **0,8811**, a na prawym panelu rysunku 10 dominują obserwacje z przedziału 0,90–1,00. Oznacza to, że większość formalnych pomyłek klasyfikacyjnych wynika z wyboru sąsiedniej wiązki DFT o zbliżonym zysku energetycznym i nie powoduje istotnego spadku efektywności spektralnej.
3. **Rzadkie błędy dalekiego zasięgu i rola predykcji Top-3:** jedynie niewielka część błędów znajduje się w ogonach rozkładu ($\lvert \Delta \mathrm{idx} \rvert \ge 10$ lub `rate_norm` < 0,20), co jest typowe dla trudnych warunków wielodrogowych lub obszarów przejściowych między dominującymi ścieżkami odbić. Zastosowanie schematu Top-3 (przekazanie trzech najlepszych kandydatów do krótkiego dostrojenia) niemal całkowicie eliminuje wpływ niepewności wokół wiązek sąsiednich — trafność rośnie z 71,68% do 94,50%, średnie `rate_norm` z 0,944 do 0,987, a efektywność spektralna netto z 5,295 do 5,532 bit/s/Hz (kosztem minimalnego dodatkowego narzutu na dostrojenie wiązki).

## 4.5. Weryfikacja wdrożeniowa i zgodność z NVIDIA AI Aerial (PB3)

W celu odpowiedzi na pytanie badawcze PB3 przeprowadzono weryfikację wdrożeniową dla czterech reprezentatywnych modeli: referencyjnego `DLCB-1` (PB1), lidera jakości `DLCB-2d` (PB2) oraz kandydatów wdrożeniowych ze współdzielonym korpusem `DLCB-4` i `DLCB-4s` (PB2). Ze względu na brak dostępu do fizycznego klastra z pełnym stosem NVIDIA AI Aerial (`cuPHY` / `pyAerial`) weryfikacja obejmuje empiryczny eksport do standardu ONNX (format pośredni dla TensorRT / `pyAerial`), audyt zgodności operatorów, test równoważności numerycznej oraz pomiary czasu inferencji w dwóch środowiskach: lokalnie na CPU `Intel Core i5-8365U` (8 wątków, 23 GB RAM; Keras vs ONNX Runtime w module `src/weryfikacja_pb3.py`) oraz na akceleratorze GPU **NVIDIA L4** w środowisku Google Colab (23 034 MiB VRAM; Keras GPU vs ONNX Runtime CUDA vs NVIDIA TensorRT FP32/FP16 w notatniku `05_pb3_colab_tensorrt.ipynb`).

Tabela 11. Zgodność architektoniczna, eksport ONNX/TensorRT oraz wymagania obliczeniowo-pamięciowe wybranych modeli (źródło: `outputs/tables/04_pb3_zgodnosc_onnx.csv`, odłożony zbiór testowy $N = 10\,896$ UE).

| Parametr weryfikacji PB3 | DLCB-1 | DLCB-2d | DLCB-4 | DLCB-4s |
| :--- | ---: | ---: | ---: | ---: |
| Liczba niezależnych grafów ONNX | 4 | 4 | 1 | 1 |
| Łączna liczba węzłów obliczeniowych | 48 | 32 | 12 | 6 |
| Operatory w grafie ONNX | `Gemm+Relu` | `Gemm+Relu` | `Gemm+Relu` | `Gemm+Relu` |
| Zgodność z silnikiem TensorRT | Tak (100%) | Tak (100%) | Tak (100%) | Tak (100%) |
| Maksymalna różnica predykcji $\max\|\Delta \hat{y}\|$ | $3{,}58 \times 10^{-7}$ | $4{,}32 \times 10^{-7}$ | $5{,}07 \times 10^{-7}$ | $4{,}77 \times 10^{-7}$ |
| Zmiana `rate_norm` Top-1 ($\Delta r@1$) | 0,000000 | 0,000000 | 0,000000 | 0,000000 |
| Liczba operacji [MFLOPs / UE] | 3,677 | 3,151 | 1,838 | 1,444 |
| Pamięć samych wag w precyzji FP32 [MiB] | 7,03 | 6,02 | 3,51 | 2,76 |
| Pamięć samych wag w precyzji FP16 [MiB] | 3,51 | 3,01 | 1,76 | 1,38 |
| Rozmiar pliku `.keras` na dysku [MiB] | 21,28 | 18,20 | 10,59 | 8,31 |
| Rozmiar pliku `.onnx` na dysku [MiB] | 7,03 | 6,02 | 3,51 | 2,76 |

Wyniki w tabeli 11 potwierdzają pełną gotowość architektoniczną wszystkich analizowanych modeli do uruchomienia w potoku inferencyjnym NVIDIA AI Aerial (TensorRT / `pyAerial`) **bez jakichkolwiek zmian w architekturze**:

- **100% natywnej zgodności operatorowej:** wszystkie cztery modele składają się wyłącznie z warstw gęstych `Dense` z aktywacją `ReLU` (warstwy `Dropout` są operacjami tożsamościowymi podczas inferencji). Po eksporcie do ONNX (`opset 17`) grafy zawierają wyłącznie standardowe operatory `Gemm` i `Relu`, które są natywnie wspierane i łączone (*layer fusion*) przez silnik TensorRT.
- **Pełna równoważność numeryczna:** na całym zbiorze testowym ($N = 10\,896$ UE) maksymalna bezwzględna różnica predykcji $\max|\Delta \hat{y}|$ nie przekracza $5{,}07 \times 10^{-7}$ (`MAE` rzędu $10^{-13}\text{--}10^{-10}$), co wynika wyłącznie z precyzji arytmetyki `float32`. Różnica `rate_norm` Top-1 wynosi dokładnie 0,000000 dla wszystkich czterech modeli (dla `DLCB-4s` pojedyncza graniczna próbka daje $\Delta\text{Top-1} = 0{,}0023$ p.p.).
- **Niewielkie wymagania pamięciowe i redukcja rozmiaru plików:** usunięcie stanu optymalizatora i metadanych treningowych podczas eksportu zmniejsza rozmiar plików na dysku dokładnie **3-krotnie** (np. z 21,28 do 7,03 MiB dla `DLCB-1` i z 8,31 do 2,76 MiB dla `DLCB-4s`). W precyzji FP16 (standardowej dla rdzeni Tensor w GPU NVIDIA) wagi modelu `DLCB-4s` zajmują zaledwie 1,38 MiB, a pojedynczy przebieg inferencji wymaga 1,444 MFLOPs.

Tabela 12. Porównanie czasu inferencji między środowiskiem bazowym Keras (TensorFlow, `@tf.function`) a ONNX Runtime (C++, CPU) w trybie pojedynczego użytkownika (wsad = 1 UE, ang. *batch size*, 200 powtórzeń) oraz wsadowym (wsad = 1 000 UE, 20 powtórzeń; źródło: `outputs/tables/04_pb3_benchmark_inferencji.csv`).

| Parametr pomiaru inferencji na CPU | DLCB-1 | DLCB-2d | DLCB-4 | DLCB-4s |
| :--- | ---: | ---: | ---: | ---: |
| Liczba niezależnych grafów ONNX | 4 | 4 | 1 | 1 |
| Keras — 1 UE, mediana [ms] | 2,930 | 2,576 | 0,754 | **0,682** |
| Keras — 1 UE, 95. percentyl [ms] | 3,898 | 3,697 | **1,327** | 1,398 |
| ONNX Runtime — 1 UE, mediana [ms] | 0,389 | 0,317 | 0,083 | **0,061** |
| ONNX Runtime — 1 UE, 95. percentyl [ms] | 1,167 | 0,741 | 0,142 | **0,075** |
| Przyspieszenie ONNX Runtime (1 UE) | 7,54× | 8,14× | 9,07× | **11,13×** |
| Keras — wsad 1 000 UE [ms] | 23,07 | 23,63 | 12,07 | **9,52** |
| ONNX Runtime — wsad 1 000 UE [ms] | 54,51 | 51,11 | 10,80 | **9,28** |
| Przyspieszenie ONNX Runtime (1 000 UE) | 0,42× | 0,46× | **1,12×** | 1,03× |

![Rysunek 11. Porównanie czasu inferencji między środowiskiem bazowym Keras (TensorFlow) a ONNX Runtime (C++, CPU) w trybie czasu rzeczywistego (`wsad = 1 UE`, skala logarytmiczna z zaznaczonym budżetem slotu 5G NR 60 GHz równym 0,125 ms) oraz w trybie wsadowym (`wsad = 1 000 UE`; źródło: opracowanie własne na podstawie `src/weryfikacja_pb3.py`).](../outputs/figures/04_pb3_porownanie_inferencji.png)

Zestawienie w tabeli 12 i na rysunku 11 uwidacznia trzy istotne właściwości wdrożeniowe:

1. **Redukcja narzutu wywołania w trybie czasu rzeczywistego (`wsad = 1 UE`):** przejście z warstwy wykonawczej Python/Keras do natywnego silnika C++ (ONNX Runtime) skraca medianę latencji od **7,54×** (`DLCB-1`: z 2,930 do 0,389 ms) do **11,13×** (`DLCB-4s`: z 0,682 do 0,061 ms). Dla obu architektur ze współdzielonym korpusem (`DLCB-4`: 0,083 ms; `DLCB-4s`: 0,061 ms) mediana czasu inferencji schodzi **poniżej długości pojedynczego slotu 5G NR w paśmie 60 GHz ($0{,}125\text{ ms}$ przy $\Delta f = 120\text{ kHz}$)** nawet na zwykłym procesorze CPU — a dla `DLCB-4s` również 95. percentyl (0,075 ms) mieści się z dużym zapasem w tym budżecie.
2. **Wyraźna przewaga pojedynczego grafu (`1×wsp.` vs `4×BS`):** w środowisku Keras oraz ONNX Runtime modele `DLCB-1` i `DLCB-2d` wymagają czterokrotnego wywołania osobnych grafów dla stacji `BS3`–`BS6`, przez co w trybie pojedynczego UE są **3,8–6,4× wolniejsze** niż `DLCB-4` i `DLCB-4s`. Redukcja liczby grafów z 4 do 1 ma kluczowe znaczenie także w docelowym potoku TensorRT / `pyAerial`, ponieważ minimalizuje narzut uruchamiania kerneli GPU (*kernel launch overhead*).
3. **Odmienne zachowanie w trybie wsadowym (`wsad = 1 000 UE`):** przy dużych wsadach narzut wywołania przestaje dominować i o wydajności decyduje wielowątkowość bibliotek algebry liniowej (`oneDNN`/`Eigen` w TensorFlow vs domyślna konfiguracja wątków ONNX Runtime). W tym trybie Keras osiąga krótszy czas niż ONNX Runtime dla modeli wielografowych (`DLCB-1`: 23,07 vs 54,51 ms; `DLCB-2d`: 23,63 vs 51,11 ms), natomiast dla pojedynczych grafów ONNX Runtime jest szybszy (`DLCB-4`: 10,80 vs 12,07 ms; `DLCB-4s`: 9,28 vs 9,52 ms).

Aby uzupełnić pomiary CPU o docelową klasę sprzętu dla wdrożeń *edge / AI-RAN*, identyczny zestaw wyeksportowanych plików `.onnx` uruchomiono w środowisku Google Colab na akceleratorze **NVIDIA L4** (23 034 MiB VRAM, sterownik `580.82.07`, notatnik `05_pb3_colab_tensorrt.ipynb`), porównując cztery ścieżki wykonawcze: **Keras (GPU)**, **ONNX Runtime CUDA**, **NVIDIA TensorRT FP32** oraz **NVIDIA TensorRT FP16**.

Tabela 13. Porównanie mediany czasu inferencji na akceleratorze **GPU NVIDIA L4** (23 034 MiB VRAM) po fazie rozgrzewki (*warm-up*) w trybie czasu rzeczywistego (wsad = 1 UE, 200 powtórzeń) oraz wsadowym (wsad = 1 000 UE, 50 powtórzeń; źródło: `outputs/tables/04_pb3_colab_gpu_benchmark.csv`). Wyraźnie krótsze czasy `Keras (GPU)` względem tabeli 9 wynikają z zastąpienia „zimnego” `model.predict()` bezpośrednim wywołaniem skompilowanego grafu `@tf.function` dla pełnego wsadu 1 000 UE. Wszystkie czasy wyrażono w milisekundach [ms].

| Parametr pomiaru inferencji na GPU NVIDIA L4 | DLCB-1 | DLCB-2d | DLCB-4 | DLCB-4s |
| :--- | ---: | ---: | ---: | ---: |
| Liczba niezależnych grafów ONNX | 4 | 4 | 1 | 1 |
| Keras (GPU) — 1 UE [ms] | 1,855 | 1,354 | 0,811 | **0,650** |
| ONNX Runtime CUDA — 1 UE [ms] | 0,655 | 0,501 | 0,193 | **0,099** |
| NVIDIA TensorRT FP32 — 1 UE [ms] | 0,640 | 0,485 | 0,160 | **0,123** |
| NVIDIA TensorRT FP16 — 1 UE [ms] | 0,940 | 0,484 | 0,159 | 0,144 |
| Keras (GPU) — wsad 1 000 UE [ms] | 5,422 | 5,237 | 3,492 | **3,450** |
| ONNX Runtime CUDA — wsad 1 000 UE [ms] | 3,764 | 4,506 | 2,413 | **2,343** |
| NVIDIA TensorRT FP32 — wsad 1 000 UE [ms] | 3,845 | 4,476 | 2,431 | **2,344** |
| NVIDIA TensorRT FP16 — wsad 1 000 UE [ms] | 4,033 | 4,485 | **2,397** | 2,366 |

![Rysunek 12. Porównanie czasu inferencji modeli PB1/PB2 na akceleratorze GPU NVIDIA L4 (23 034 MiB VRAM): (A) tryb czasu rzeczywistego (`wsad = 1 UE`, skala logarytmiczna z linią budżetu slotu 5G NR 60 GHz równego 0,125 ms), (B) tryb wsadowy (`wsad = 1 000 UE`; źródło: opracowanie własne na podstawie `notebooks/05_pb3_colab_tensorrt.ipynb`).](../outputs/figures/04_pb3_colab_gpu_porownanie.png)

Pomiary na GPU NVIDIA L4 (tabela 13, rysunek 12) dostarczają trzech kluczowych wniosków wdrożeniowych:

1. **Wyraźne przyspieszenie ONNX Runtime CUDA i TensorRT względem Keras na tym samym GPU:** w trybie pojedynczego UE silniki CUDA / TensorRT są **2,7–6,6× szybsze** niż Keras (`DLCB-4s`: z 0,650 ms do **0,099 ms** w ORT CUDA i **0,123 ms** w TensorRT FP32; `DLCB-4`: z 0,811 ms do **0,159 ms** w TensorRT FP16). Oba najlepsze wyniki dla `DLCB-4s` mieszczą się w budżecie pojedynczego slotu 5G NR w paśmie 60 GHz ($0{,}125\text{ ms}$).
2. **Skokowa przewaga GPU w przetwarzaniu wsadowym (`1 000 UE`):** względem pomiarów na CPU (tabela 12) karta NVIDIA L4 skraca czas inferencji 1 000 użytkowników od **2,8×** (Keras `DLCB-4s`: 9,52 → 3,45 ms) do nawet **14,5×** (ORT `DLCB-1`: 54,51 → 3,76 ms; ORT `DLCB-2d`: 51,11 → 4,51 ms). W tym trybie wszystkie modele współdzielone (`DLCB-4` i `DLCB-4s`) obsługują 1 000 UE w zaledwie **2,34–2,43 ms** (ok. **2,3–2,4 µs / UE**).
3. **Ograniczony zysk z FP16 przy bardzo małych sieciach:** w trybie wsad = 1 UE precyzja FP16 nie przewyższa jednoznacznie FP32 (`DLCB-1`: 0,940 vs 0,640 ms; `DLCB-4s`: 0,144 vs 0,123 ms). Ponieważ badane modele są bardzo małe (1,44–3,68 MFLOPs/UE), ich czas wykonania jest ograniczony głównie przez narzut uruchamiania kerneli oraz transfery i konwersje precyzji (`FP32 ↔ FP16`) na granicach grafu, a nie przez przepustowość obliczeniową rdzeni Tensor. W pełnym potoku `cuPHY` / `pyAerial` z natywnymi buforami FP16 i CUDA Graphs narzut ten jest eliminowany. Należy przy tym zaznaczyć, że test równoważności numerycznej z tabeli 11 przeprowadzono dla precyzji FP32 — dla badanych sieci `Dense+ReLU` o unormowanych wejściach wpływ konwersji do FP16 na wybór wiązki jest zazwyczaj pomijalny, jednak docelowe wdrożenie w FP16 powinno zostać uzupełnione o weryfikację dokładności na zbiorze testowym.

Podsumowując wymagania sprzętowe oraz cykl życia modelu (LCM wg 3GPP TR 38.843 [@3gpp_tr38843; @alkhateeb2018deep]): samo środowisko eksperymentalne (CPU `Intel Core i5-8365U`, 23 GB RAM, brak CUDA) jest wystarczające do walidacji zgodności ONNX i wstępnego profilowania latencji, natomiast pełne uruchomienie platformy **NVIDIA AI Aerial** (`cuPHY`, `pyAerial`, cyfrowy bliźniak, okresowe douczanie i przetwarzanie warstwy fizycznej w czasie rzeczywistym) wymaga dedykowanego serwera z układem GPU NVIDIA wyposażonym w rdzenie Tensor (np. L4, A100 lub platforma Grace Hopper), obsługą CUDA/TensorRT oraz pamięci VRAM na potrzeby całego stosu RAN [@cohenarazi2025aerial; @cammerer2025sionna]. Pamięć samych wag badanych modeli (1,38–3,51 MiB w FP16) stanowi przy tym pomijalny ułamek zasobów takiego akceleratora (poniżej 0,02% z 23 034 MiB VRAM karty NVIDIA L4), a 5-epokowe douczenie kandydata wdrożeniowego `DLCB-4s` na GPU NVIDIA L4 zajmuje zaledwie **4,3 s** (tabela 10).

\newpage
