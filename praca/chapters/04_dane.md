# 2. Charakterystyka zbioru danych

<!-- Wymagania formalne: 3–5 stron.
Elementy obowiązkowe (§3 i §10.1):
- Źródło danych z pełnym adresem URL, datą pobrania i licencją (np. CC-BY 4.0).
- Liczba obserwacji i zmiennych.
- Tabela zmiennych z opisem typów logicznych i interpretacją biznesową.
- Podstawowe statystyki opisowe
- Analiza braków danych i wartości odstających (outlierów).
- Znane ograniczenia i specyfika zbioru.
-->

## 2.1. Źródło i licencja danych

Dane wykorzystane w niniejszej pracy pochodzą z projektu DeepMIMO [@deepmimo_website].

- **Data pobrania danych:** 23 października 2026 r.
- **Licencja:** otwarta licencja akademicka / badawcza (Academic / Research Non-Commercial Use) z klauzulą obligatoryjnego cytowania publikacji źródłowej DeepMIMO [@Alkhateeb2019] oraz narzędzia ray-tracingowego Remcom Wireless InSite.
- **Adres źródłowy:** https://www.deepmimo.net/scenarios/v4/o1_60

### 2.1.1. Opis symulacji ray-tracingowej w Remcom Wireless InSite

Dane pochodzą z symulacji przeprowadzonej za pomocą oprogramowania do śledzenia promieni (ang. *ray tracing*) Remcom Wireless InSite, na podstawie trójwymiarowego modelu środowiskowego przedstawiającego skrzyżowanie ulic o geometrii kanionu miejskiego (ang. *urban canyon*). Scenę przygotowano w środowisku CAD (ang. *Computer-Aided Design*), a właściwości elektromagnetyczne budynków zdefiniowano zgodnie z zaleceniami ITU-R (ang. *International Telecommunication Union – Radiocommunication Sector*). W analizowanym środowisku rozmieszczono 18 stacji bazowych oraz 3 regularne siatki punktów odbiorczych (użytkowników) zlokalizowane wzdłuż ulic. Łącznie w całym scenariuszu zdefiniowano $1\,184\,923$ punkty pomiarowe rozmieszczone w odstępach co $20\text{ cm}$. Rozmieszczenie stacji bazowych oraz siatek użytkowników przedstawiono na rysunkach 1 i 2.

Tak przygotowany model sceny stanowi wejście do symulatora Remcom Wireless InSite. W trakcie symulacji, na podstawie przyjętych parametrów konfiguracyjnych, wyznaczane są trajektorie promieni (ang. *ray tracing*), co pozwala określić parametry kanału radiowego dla każdej pary stacja bazowa–użytkownik. W scenariuszu `o1_60` (środowisko zewnętrzne, ang. *outdoor*, pasmo $60\text{ GHz}$) zastosowano następującą konfigurację:

- **Silnik symulacyjny i model propagacyjny:** komercyjny pakiet *Remcom Wireless InSite* (wersja 3.3) z modelem śledzenia promieni **X3D Ray Model** (wykorzystującym pełną akcelerację wielowątkową i GPU do wyznaczania trajektorii promieni w przestrzeni trójwymiarowej).
- **Częstotliwość nośna:** $f_c = 60\text{ GHz}$ (długość fali $\lambda = 5\text{ mm}$), odpowiadająca pasmu fal milimetrowych (pasmo V, ang. *V-band*).
- **Próg czułości detekcji promieni (ang. *power threshold*):** $-250\text{ dBm}$, co gwarantuje rejestrację nawet bardzo słabych składowych wielodrogowości przed ich odcięciem.
- **Mechanika emisji promieni (ang. *ray casting*):**
  - **Metoda:** równomierne sferyczne omiatanie przestrzeni (ang. *uniform sweep*).
  - **Rozdzielczość kątowa emisji (ang. *ray spacing*):** $0{,}25^\circ$ w obu płaszczyznach (azymutalnej i elewacyjnej).
  - **Zakres kątowy:** pełna sfera – azymut $360^\circ$ oraz elewacja $180^\circ$.
  - **Liczba wyemitowanych promieni:** dokładnie $259\,200$ promieni dla każdej pozycji stacji bazowej (wartość odczytana z metadanych `rt_params.num_rays` scenariusza DeepMIMO v4 w pliku `o1_60.zip/params.json`, natomiast krok kątowy $0{,}25^\circ$ zapisano w surowej konfiguracji Wireless InSite w polu `raw_params...ray_spacing`; mniejsza liczba promieni względem prostego iloczynu siatki prostokątnej wynika ze sferycznego próbkowania równomiernego i efektywnego zakresu kątowego w silniku X3D).
- **Interakcje fal elektromagnetycznych ze środowiskiem:**
  - **Maksymalna liczba odbić lustrzanych (ang. *max reflections*):** 4 odbicia (od ścian budynków oraz podłoża).
  - **Dyfrakcje na krawędziach (ang. *wedge diffractions*):** 0 (w paśmie 60 GHz zjawisko dyfrakcji na krawędziach budynków wnosi znikomy wkład energetyczny ze względu na wysokie tłumienie dyfrakcyjne, dlatego zostało wyłączone).
  - **Transmisja przez przeszkody (ang. *transmissions*):** 0 (ściany budynków traktowane są jako nieprzenikliwe dla fal milimetrowych, co odzwierciedla rzeczywiste tłumienie penetracji zewnętrznych przegród budowlanych przekraczające 40–60 dB).
  - **Odbicia od podłoża (ang. *terrain reflections*):** uwzględnione.
  - **Rozpraszanie dyfuzyjne (ang. *diffuse scattering*):** wyłączone.
- **Właściwości materiałowe obiektów 3D:**
  - **Budynki (32 obiekty):** zamodelowane z wykorzystaniem materiału bibliotecznego `ITU Layered drywall 3.5 GHz` (płyta gipsowo-kartonowa wg zalecenia ITU-R P.2040 [@itur_p2040]: przenikalność względna $\varepsilon_r = 2{,}94$, przewodność $\sigma = 0{,}02815\text{ S/m}$, grubość $13\text{ mm}$); przy wyłączonej transmisji skrośnej parametry te wpływają na współczynnik odbicia promieni od elewacji.
  - **Nawierzchnia drogowa i teren (*newTerrain*):** model wilgotnej ziemi/asfaltu (ang. *Wet earth*: $\varepsilon_r = 25{,}0$, $\sigma = 0{,}02\text{ S/m}$).
- **Anteny referencyjne w fazie ray-tracingu:** anteny izotropowe (o zysku $0\text{ dBi}$) o polaryzacji pionowej, co umożliwia późniejszą elastyczną syntezę dowolnych macierzy antenowych Massive MIMO w narzędziu DeepMIMO.
- **Rejestrowane parametry wyjściowe dla każdej ścieżki wielodrogowości:**
  - Kąt nadejścia fali do odbiornika (AoA, ang. *Angle of Arrival*) w azymucie i elewacji,
  - Kąt odejścia fali z nadajnika (AoD, ang. *Angle of Departure*) w azymucie i elewacji,
  - Opóźnienie czasowe propagacji (ToA, ang. *Time of Arrival*),
  - Zespolona odpowiedź impulsowa kanału (CIR, ang. *Complex Impulse Response*) oraz tłumienie ścieżki (ang. *pathloss*).

To właśnie wynik ray-tracingu jest przedmiotem analizy w niniejszej pracy. Przykładową symulację propagacji wielodrogowej w przestrzeni trójwymiarowej przedstawiono na rysunku 3.

![Rysunek 1. Widok z góry (ang. *top view*) scenariusza `o1_60` z rozmieszczeniem stacji bazowych (BS) oraz siatek użytkowników (źródło: DeepMIMO [@deepmimo_website]).](../outputs/figures/the%20top%20view%20o1_60.png)

![Rysunek 2. Widok z lotu ptaka (ang. *bird’s-eye view*) modelu trójwymiarowego kanionu miejskiego w scenariuszu `o1_60` (źródło: DeepMIMO [@deepmimo_website]).](../outputs/figures/the%20bird-eye%20view%20o1_60.png)

![Rysunek 3. Wizualizacja przestrzenna mechanizmu ray-tracingu w trójwymiarowym kanionie miejskim (scenariusz `o1_60`): (A) perspektywa 3D z góry przedstawiająca geometrię budynków, maszty stacji bazowych ($z = 6\text{ m}$) i trajektorie promieni wielodrogowości wraz z rzutowaniem punktów odbić; (B) widok 3D wzdłuż kanionu z niskiej perspektywy eksponujący pionowe rozdzielenie ścieżki bezpośredniej LOS (ang. *Line-of-Sight*, widoczność bezpośrednia) od odbicia od nawierzchni jezdni oraz odbić elewacyjnych od ścian budynków.](../outputs/figures/ray_tracing_wizualizacja.png)

## 2.2. Opis cech i zmiennych

### 2.2.1. Przygotowanie danych wejściowych i wyjściowych dla uczenia maszynowego

Stacje bazowe umieszczone są na wysokości 6 metrów nad poziomem terenu. Konfiguracja macierzy antenowej stacji bazowej w łączu w dół (ang. *downlink*) charakteryzuje się następującymi parametrami:

- **Układ tablicy:** płaski panel $Y\text{--}Z$ o rozmiarze $32 \times 8$:
  - **Łączna liczba anten:** $32 \times 8 = \mathbf{256}$ elementów antenowych na każdą stację bazową.
- **Odstęp między elementami antenowymi:** $0{,}5\lambda$ (odstęp półfalowy, $2{,}5\text{ mm}$ przy częstotliwości $60\text{ GHz}$).
- **Typ elementu:** dipol półfalowy (ang. *halfwave-dipole*).

W łączu w górę (ang. *uplink*) stacja bazowa odbiera sygnał pilotowy za pomocą pojedynczego pionowego dipola półfalowego, charakteryzującego się dookólną charakterystyką promieniowania w płaszczyźnie azymutu (ang. *omnidirectional*).

Terminal użytkownika (ang. *User Equipment*, UE) wyposażono w pojedynczy dipol półfalowy umieszczony na wysokości $2\text{ m}$ nad poziomem terenu. W łączu w dół (*downlink*) układ pojedyncza stacja bazowa–terminal tworzy zatem konfigurację MISO (ang. *Multiple-Input Single-Output*, $256 \to 1$), natomiast w łączu w górę (*uplink*) cztery skoordynowane stacje bazowe odbierające pilota pojedynczymi dipolami tworzą układ rozproszonego SIMO (ang. *Single-Input Multiple-Output*, $1 \to 4$).

Dane wejściowe i wyjściowe do uczenia maszynowego przygotowano za pomocą biblioteki DeepMIMO na podstawie scenariusza ray-tracingowego `o1_60`. Szczegółowe zestawienie parametrów konfiguracyjnych podano w tabeli 1. 

Tabela 1. Zestawienie parametrów konfiguracyjnych generatora kanałów DeepMIMO.

| Grupa parametrów | Parametr | Wartość w symulacji | Jednostka / Typ | Opis merytoryczny i uzasadnienie |
| :--------------- | :----------------------- | :-------------------- | :--------------- | :----------------------------------------------- |
| **Scenariusz i stacje bazowe** | Scenariusz ray-tracingowy | `o1_60` | tekstowy | Model kanionu miejskiego (*outdoor*, 60 GHz) Remcom Wireless InSite. |
| | Aktywne stacje bazowe (`active_BS`) | BS 3, BS 4, BS 5, BS 6 | lista identyfikatorów | 4 skoordynowane stacje bazowe otaczające analizowany odcinek ulicy (w DeepMIMO v4: `tx_set_id = [4, 7, 3, 6]`). |
| | Liczba ścieżek wielodrogowości (`num_paths`) | 5 | całkowity | 5 najsilniejszych składowych propagacji wielodrogowej (w paśmie 60 GHz energia skupiona jest w składowej LOS i 4 pierwszych odbiciach). |
| **Siatka użytkowników (UE)** | Aktywny zbiór odbiorników (`rx_sets`) | Siatka `RX_1` (id: 0) | indeks zbioru | Główna siatka użytkowników biegnąca wzdłuż kanionu miejskiego. |
| | Zakres wierszy użytkowników | Od wiersza 1000 do 1300 | 1-based (w DeepMIMO v4: `0..300` w ramach wycinka) | 301 kolejnych wierszy wzdłuż osi $Y$ ($y \in [497\text{ m}, 557\text{ m}]$). |
| | Łączna liczba pozycji użytkowników | $301 \times 181 = \mathbf{54\,481}$ | całkowity | Liczba punktów odbiorczych (181 kolumn $\times$ 301 wierszy przy siatce o kroku 20 cm). |
| **Macierz antenowa BS** | Rozmiar i orientacja macierzy (`bs_antenna.shape`) | $32 \times 8$ (panel $Y\text{--}Z$) | $M_y \times M_z$ | Płaska macierz UPA (ang. *Uniform Planar Array*): 32 kolumny w poziomie (azymut) $\times$ 8 wierszy w pionie (elewacja), łącznie **256 elementów**. |
| | Odstęp międzyelementowy (`spacing`) | $0{,}5$ | $\lambda$ ($2{,}5\text{ mm}$) | Standardowy odstęp półfalowy eliminujący powstawanie listków dyfrakcyjnych (ang. *grating lobes*) w pełnym zakresie kątów skanowania (przestrzenny warunek Nyquista). |
| | Charakterystyka promieniowania elementu | `halfwave-dipole` | kategoryczny | Pionowy dipol półfalowy o zysku $2{,}15\text{ dBi}$. |
| **Antena terminala UE** | Rozmiar macierzy UE (`ue_antenna.shape`) | $1 \times 1$ | $M_y \times M_z$ | Pojedyncza antena odbiorcza (konfiguracja MISO). |
| | Charakterystyka promieniowania | `halfwave-dipole` | kategoryczny | Pojedynczy dipol półfalowy o dookólnej charakterystyce w azymucie. |
| **Modulacja wielotonowa OFDM** (ang. *Orthogonal Frequency-Division Multiplexing*) | Szerokość pasma systemu (`bandwidth`) | $500\text{ MHz}$ ($0{,}5\text{ GHz}$) | MHz / GHz | Szerokopasmowy kanał transmisyjny w paśmie fal milimetrowych (V-band). |
| | Całkowita liczba podnośnych (`subcarriers`) | 1024 | całkowity | Odstęp między podnośnymi: $\Delta f = \frac{500\text{ MHz}}{1024} \approx 488{,}28\text{ kHz}$. |
| | Wybrane podnośne pilotowe (`selected_subcarriers`) | Pierwsze 64 podnośne | wektor indeksów (`0..63`) | Rzeczywisty wycinek pasma estymacji pilotowej ($64 \times \Delta f = 31{,}25\text{ MHz}$). |
| | Krok próbkowania podnośnych (`subcarriers_sampling`) | 1 | całkowity | Brak podpróbkowania – wykorzystanie wszystkich pierwszych 64 podnośnych. |
| | Dziedzina częstotliwości (`freq_domain`) | `True` | logiczny | Generowanie zespolonych transmitancji kanałowych $H[k]$ dla każdej podnośnej OFDM. |
| | Filtr dolnoprzepustowy odbiornika (`rx_filter`) | `False` | logiczny | Wyłączenie filtru kształtującego pasmo w celu zachowania surowej odpowiedzi kanału. |
| | Zjawisko Dopplera (`doppler`) | `False` | logiczny | Pominięcie dynamicznego przesunięcia Dopplera (statyczne migawki kanału w punktach siatki). |
| **Książka kodowa i model szumu** | Książka kodowa kształtowania wiązki (Codebook) | Macierz DFT (ang. *Discrete Fourier Transform*) $256 \times 512$ | zespolona macierz | Dwukrotne nadpróbkowanie w płaszczyźnie azymutu (`oversampling_rate = [1, 2, 1]` dla osi $X, Y, Z$), dające $64 \times 8 = \mathbf{512}$ kierunków wiązek na stację bazową. |
| | Współczynnik szumów odbiornika (NF) | $5\text{ dB}$ | dB | Typowa wartość szumów własnych głowicy odbiorczej RF (ang. *Radio Frequency*) stacji bazowej w paśmie 60 GHz. |
| | Zysk przetwarzania estymacji (Processing Gain) | $10\text{ dB}$ | dB | Zysk z koherentnej korelacji sekwencji pilotowej podczas estymacji kanału w łączu w górę. |
| | Gęstość widmowa mocy szumu | $-204\text{ dBW/Hz}$ | dBW/Hz | Odpowiada $-174\text{ dBm/Hz}$ (szum termiczny w temperaturze pokojowej $T_0 = 290\text{ K}$). |

Wszystkie parametry warstwy fizycznej zestawione w tabeli 1 zostały przyjęte jako stałe i zgodne z konfiguracją referencyjną z pracy [@alkhateeb2018deep], co umożliwia rzetelną replikację wyników bazowych (pytanie badawcze PB1) oraz wyizolowanie wpływu architektury modelu na jakość predykcji i czas inferencji (pytanie badawcze PB2). Warto jednak podkreślić, że dobór podnośnych pilotowych (`selected_subcarriers` oraz `subcarriers_sampling`) ma charakter konfigurowalny i bezpośrednio determinuje zarówno szerokość obserwowanego pasma, jak i wymiar wektora wejściowego sieci ($2 \cdot N_{\mathrm{BS}} \cdot K_{\mathrm{DL}}$, gdzie $N_{\mathrm{BS}} = 4$ oznacza liczbę skoordynowanych stacji bazowych, a $K_{\mathrm{DL}} = 64$ liczbę wybranych podnośnych pilotowych). Analiza wpływu dalszej redukcji liczby podnośnych lub zastąpienia ciągłego wycinka ($31{,}25\text{ MHz}$) próbkowaniem grzebieniowym w całym paśmie $500\text{ MHz}$ stanowi istotny kierunek optymalizacji narzutu sygnalizacyjnego i potencjalny obszar dalszych badań.

### 2.2.2. Zestawienie cech i zmiennych w zbiorze danych

Wygenerowany zbiór danych zawiera $54\,481$ obserwacji (podzielonych jednorazowo w `00_pozyskanie_danych.ipynb` na zbiór roboczy $43\,585$ obserwacji — $80\%$ — oraz odłożony zbiór testowy $10\,896$ obserwacji — $20\%$), przy czym pojedyncza obserwacja odpowiada jednej pozycji terminala użytkownika (UE) na siatce pomiarowej `RX_1` (wiersze 1000–1300). W pliku `DLCB_input.mat` każdą obserwację zapisano jako wektor **256 zespolonych wartości sygnału pilotowego** (`complex128`) odebranego dookólnie przez cztery skoordynowane stacje bazowe (BS 3, BS 4, BS 5, BS 6) na pierwszych $K_{\text{DL}} = 64$ podnośnych OFDM. Po rozdzieleniu części rzeczywistej $\mathrm{Re}(r_{n,k})$ i urojonej $\mathrm{Im}(r_{n,k})$ pełna reprezentacja rzeczywista obejmuje:

$$M = 4 \text{ stacje BS} \times 64 \text{ podnośne} \times 2 \text{ składowe} = 512 \text{ składowych rzeczywistych.}$$

W modelu referencyjnym PB1 (`trenuj_modele_bs()` w `src/skoordynowany_beamforming.py`), zgodnie z oryginalną implementacją DLCB (ang. *Deep Learning Coordinated Beamforming*) [@alkhateeb2018deep], na wejście warstw gęstych przekazywana jest **wyłącznie część rzeczywista** $\mathrm{Re}(r_{n,k})$ (256 cech wejściowych, typ `float32`), natomiast pełna informacja zespolona (`Re` oraz `Im`, 512 cech) pozostaje dostępna w pliku `DLCB_input.mat` na potrzeby wariantów eksperymentalnych w ramach PB2.

W pliku `DLCB_output.mat` zapisano znormalizowane (osobno dla każdego użytkownika UE i każdej stacji bazowej BS) wartości osiągalnej efektywności spektralnej `rate_norm` z przedziału $[0{,}0;\; 1{,}0]$ (typ `float64`). Niech $\mathbf{f}_m \in \mathbb{C}^{256}$ oznacza $m$-ty wektor kształtowania wiązki z książki kodowej DFT ($m \in \{0, \dots, 511\}$), a $R_n(\mathbf{f}_m)$ odpowiadającą mu osiągalną efektywność spektralną dla stacji bazowej $n$. Znormalizowaną wartość wyznaczono przez podzielenie przez maksimum ze wszystkich 512 wiązek książki kodowej:

$$\text{rate\_norm}_{n,m} = \frac{R_n(\mathbf{f}_m)}{\max_{j \in \{0,\dots,511\}} R_n(\mathbf{f}_j)},$$

gdzie wartość $1{,}0$ odpowiada wiązce optymalnej. Indeks optymalnej wiązki $y_n^* = \arg\max_m R_n(\mathbf{f}_m) \in \{0, 1, \dots, 511\}$ wyznaczany jest bezpośrednio z tego wektora. Dodatkowo metadane przestrzenne (współrzędne użytkownika oraz indeksy siatki) dostępne są w zbiorze źródłowym DeepMIMO i **są jawnie wykluczone z wejścia modelu**. Zbiorcze zestawienie grup zmiennych przedstawiono w tabeli 2.

Tabela 2. Zestawienie grup zmiennych w zbiorze danych DeepMIMO (`o1_60`) oraz plikach `DLCB_input.mat` / `DLCB_output.mat`.

| Grupa zmiennych | Rola w modelu | Liczba zmiennych | Typ logiczny (techniczny) | Interpretacja dziedzinowa | Zakres / charakterystyka wartości |
| :---------------- | :---------------- | :----------: | :-------------- | :--------------------------------- | :------------------------ |
| $\mathrm{Re}(r_{n,k})$ | Cecha wejściowa ($\mathbf{X}$) — używana w PB1 | 256 | Ciągły (`complex128` → `float32`) | Część rzeczywista zaszumionego sygnału pilotowego odebranego dookólnie przez stację $n \in \{3, 4, 5, 6\}$ na podnośnej $k \in \{0, \dots, 63\}$. | Wartości rzeczywiste (składowa synfazowa I); skalowane po podziale względem $\max |r_{\text{trening}}|$. |
| $\mathrm{Im}(r_{n,k})$ | Cecha wejściowa ($\mathbf{X}$) — dostępna dla PB2 | 256 | Ciągły (`complex128` → `float32`) | Część urojona zaszumionego sygnału pilotowego odebranego dookólnie przez stację $n \in \{3, 4, 5, 6\}$ na podnośnej $k \in \{0, \dots, 63\}$. | Wartości rzeczywiste (składowa kwadraturowa Q); w PB1 pomijana zgodnie z implementacją referencyjną DLCB. |
| `rate_norm` (`DL_output`) | Zmienna celu / regresyjna ($\mathbf{y}$) | $4 \times 512$ | Ciągły (`float64`) | Znormalizowana efektywność spektralna dla każdej z 512 wiązek książki kodowej stacji $n$ (normowana per użytkownik i per BS). | Przedział $[0{,}0;\; 1{,}0]$; maksimum równe $1{,}0$ dla każdej pary (UE, BS). |
| `beam_idx_n` ($y_n^*$) | Etykieta pochodna (wyznaczana z `rate_norm`) | 4 (po 1 na BS) | Kategoryczny / dyskretny (`int64`) | Indeks optymalnej wiązki z książki kodowej DFT (512 kierunków) dla stacji $n$: $y_n^* = \arg\max_m \text{rate\_norm}_{n,m}$. | Liczby całkowite ze zbioru `0–511` (512 klas; w praktyce aktywnych jest 25–46 klas na BS). |
| `pos_x`, `pos_y`, `pos_z` | Metadane źródłowe DeepMIMO (wykluczone z $\mathbf{X}$) | 3 | Ciągły (`float32`) | Współrzędne kartezjańskie pozycji anteny terminala UE w scenie 3D [m]; używane wyłącznie do wizualizacji i ewentualnego podziału przestrzennego. | $x \in [242{,}4;\; 278{,}4]\text{ m}$, $y \in [497;\; 557]\text{ m}$, $z = 2\text{ m}$ (krok siatki $0{,}2\text{ m}$). |
| `row_idx`, `col_idx` | Metadane źródłowe DeepMIMO (wykluczone z $\mathbf{X}$) | 2 | Dyskretny (`int64`) | Identyfikatory wiersza i kolumny na regularnej siatce `RX_1`; służą do jednoznacznej identyfikacji pozycji na siatce pomiarowej. | Wiersze: `1000–1300` (301); kolumny: `0–180` (181). |

Wykluczenie zmiennych `pos_x`, `pos_y`, `pos_z`, `row_idx`, `col_idx` oraz macierzy `rate_norm` ze zbioru cech wejściowych $\mathbf{X}$ jest warunkiem koniecznym zapobiegania wyciekowi danych (ang. *data leakage*): w rzeczywistej pracy stacji bazowej dokładna lokalizacja terminala z precyzją centymetrową oraz pełna macierz kanału 256-antenowego nie są dostępne w momencie odbioru pojedynczego pilota w łączu w górę.

## 2.3. Statystyki opisowe i jakość danych

Statystyki opisowe wyznaczono na zbiorze roboczym ($N = 43\,585$ obserwacji UE). W tabeli 3 umieszczono statystyki opisowe cech wejściowych oraz zmiennej celu `rate_norm` dla stacji bazowych BS 3–6, w tym odsetek obserwacji leżących poza granicami wyznaczonymi z użyciem rozstępu międzykwartylowego IQR (ang. *Interquartile Range*).

Tabela 3. Statystyki opisowe cech wejściowych oraz zmiennej celu `rate_norm` dla stacji bazowych BS 3–6 (zbiór roboczy, $N = 43\,585$ UE; źródło: `outputs/tables/01_eda_profil_dlcb.csv`).

| Grupa zmiennych | Min | p01 | Q1 | Mediana | Q3 | p99 | Max | Średnia | Odch. std. | Poza IQR [%] |
| :------------------ | :------: | :------: | :------: | :---------: | :------: | :------: | :------: | :---------: | :--------: | :---------: |
| `BS3_Re_r` | −0,838 | −0,491 | −0,149 | 0,000 | 0,148 | 0,489 | 0,851 | 0,000 | 0,210 | 0,58 |
| `BS3_Im_r` | −0,847 | −0,490 | −0,149 | 0,000 | 0,148 | 0,489 | 0,837 | 0,000 | 0,210 | 0,58 |
| `BS3_amplituda` | 0,000 | 0,042 | 0,174 | 0,252 | 0,340 | 0,657 | 0,855 | 0,267 | 0,130 | 2,33 |
| `BS3_rate_norm` | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,109 | 1,000 | 0,008 | 0,066 | 17,32 |
| `BS4_Re_r` | −0,966 | −0,464 | −0,144 | 0,000 | 0,144 | 0,464 | 0,956 | 0,000 | 0,202 | 0,45 |
| `BS4_Im_r` | −0,957 | −0,465 | −0,144 | 0,000 | 0,144 | 0,464 | 0,987 | 0,000 | 0,202 | 0,45 |
| `BS4_amplituda` | 0,000 | 0,041 | 0,169 | 0,245 | 0,329 | 0,619 | 1,000 | 0,258 | 0,123 | 1,98 |
| `BS4_rate_norm` | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,089 | 1,000 | 0,007 | 0,063 | 17,29 |
| `BS5_Re_r` | −0,700 | −0,353 | −0,106 | 0,000 | 0,106 | 0,353 | 0,672 | 0,000 | 0,154 | 0,51 |
| `BS5_Im_r` | −0,680 | −0,353 | −0,106 | 0,000 | 0,106 | 0,353 | 0,673 | 0,000 | 0,154 | 0,51 |
| `BS5_amplituda` | 0,000 | 0,024 | 0,121 | 0,185 | 0,256 | 0,462 | 0,709 | 0,195 | 0,098 | 1,07 |
| `BS5_rate_norm` | 0,000 | 0,000 | 0,000 | 0,000 | 0,001 | 0,402 | 1,000 | 0,011 | 0,081 | 17,33 |
| `BS6_Re_r` | −0,607 | −0,335 | −0,104 | 0,000 | 0,104 | 0,335 | 0,598 | 0,000 | 0,148 | 0,35 |
| `BS6_Im_r` | −0,600 | −0,335 | −0,104 | 0,000 | 0,104 | 0,335 | 0,595 | 0,000 | 0,148 | 0,35 |
| `BS6_amplituda` | 0,000 | 0,023 | 0,118 | 0,181 | 0,248 | 0,431 | 0,635 | 0,188 | 0,092 | 0,75 |
| `BS6_rate_norm` | 0,000 | 0,000 | 0,000 | 0,000 | 0,001 | 0,344 | 1,000 | 0,011 | 0,077 | 17,00 |

Brak naruszeń reguł jakości potwierdzono w tabeli 4.

Tabela 4. Wyniki walidacji reguł jakości danych na zbiorze roboczym ($N = 43\,585$ UE; źródło: `outputs/tables/01_eda_reguly_jakosci.csv`).

| Reguła jakości | Naruszenia | Procent [%] | Status |
| :------------------------------------------------ | :------------: | :------------: | :--------: |
| `X`: wszystkie wartości skończone (brak `NaN`/`Inf`) | 0 | 0,000 | OK |
| `y`: wszystkie wartości skończone (brak `NaN`/`Inf`) | 0 | 0,000 | OK |
| `X`: amplituda $\lvert r \rvert$ w przedziale $[0;\; 1]$ | 0 | 0,000 | OK |
| `y`: wartości `rate_norm` w przedziale $[0;\; 1]$ | 0 | 0,000 | OK |
| `y`: brak wierszy całkowicie zerowych | 0 | 0,000 | OK |
| `y`: maksimum per UE i per BS równe $1{,}0$ | 0 | 0,000 | OK |
| `X`: brak zduplikowanych wektorów wejściowych | 0 | 0,000 | OK |
| BS 3: brak całkowicie zerowych kanałów (`X == 0`) | 0 | 0,000 | OK |
| BS 4: brak całkowicie zerowych kanałów (`X == 0`) | 0 | 0,000 | OK |
| BS 5: brak całkowicie zerowych kanałów (`X == 0`) | 0 | 0,000 | OK |
| BS 6: brak całkowicie zerowych kanałów (`X == 0`) | 0 | 0,000 | OK |

Rozkład zmiennej celu wskazuje na silne niezbalansowanie wiązek DFT (tabela 5). Dla stacji bazowych BS 3 i BS 4 aktywnych jest odpowiednio 46 (9,0%) i 43 (8,4%) z 512 wiązek, natomiast dla BS 5 i BS 6 odpowiednio 25 (4,9%) i 26 (5,1%). Stacje bazowe BS 5 i BS 6 znajdują się w większej odległości od obszaru zajmowanego przez użytkowników (siatka `RX_1`), przez co optymalne wiązki są tam bardziej skupione w wąskim wycinku kątowym.

Tabela 5. Rozkład aktywności i niezbalansowanie optymalnych wiązek DFT dla stacji bazowych BS 3–6 (zbiór roboczy, $N = 43\,585$ UE; źródło: `outputs/tables/01_eda_rozklad_wiazek.csv`).

| Stacja bazowa | Aktywne wiązki (z 512) | Najczęstsza wiązka (id / udział) | Udział top-5 [%] | Entropia [bit] | Mediana marginesu (top-1 − top-2) | `p10` marginesu (top-1 − top-2) |
| :----------- | :---------------: | :-----------------: | :-----------: | :-------------: | :-------------------: | :-------------------: |
| BS 3 | 46 / 512 (9,0%) | 309 (6,6%) | 30,6 | 4,79 | 0,2257 | 0,0321 |
| BS 4 | 43 / 512 (8,4%) | 308 (6,8%) | 31,3 | 4,73 | 0,2521 | 0,0404 |
| BS 5 | 25 / 512 (4,9%) | 265 (11,1%) | 51,8 | 3,86 | 0,1027 | 0,0145 |
| BS 6 | 26 / 512 (5,1%) | 265 (11,6%) | 52,5 | 3,84 | 0,1185 | 0,0181 |

Każdy model uczenia maszynowego powinien wyraźnie przewyższać prosty punkt odniesienia (*baseline*), którym jest stały wybór najczęstszej wiązki (klasy większościowej). W analizowanym zbiorze roboczym daje on trafność 6,6%–6,8% dla stacji BS 3 i BS 4 oraz 11,1%–11,6% dla BS 5 i BS 6 (wobec 0,2% przy wyborze losowym spośród 512 wiązek).

Na rysunku 4 widać, że suma wysokości słupków dla każdej stacji bazowej wynosi 100% użytkowników ze zbioru roboczego, a aktywne wiązki są silnie skupione. Dla stacji BS 3 i BS 4 występują dwa skupiska oddalone o ok. 64 indeksy (jedno dominujące w okolicach 308–309 oraz znacznie mniejsze wokół 240), co prawdopodobnie odpowiada różnym kątom elewacji (np. użytkownikom położonym bliżej i dalej masztu lub składowym odbitym). Dla bardziej oddalonych stacji BS 5 i BS 6 rozkład skupia się niemal całkowicie w jednym wąskim paśmie wokół wiązki 265 (z marginalnym drugim skupiskiem w okolicach indeksu 320).

![Rysunek 4. Rozkład optymalnych wiązek DFT dla stacji bazowych BS 3–6 na zbiorze roboczym (80%, $N = 43\,585$ UE; źródło: opracowanie własne na podstawie `01_eda.ipynb`).](../outputs/figures/01_eda_rozklad_wiazek_bs.png)

## 2.4. Braki danych i wartości odstające

Dane w zbiorze roboczym ($N = 43\,585$ UE) są w pełni kompletne i nie wymagają imputacji: zgodnie z tabelami 3 i 4 nie występują braki danych (`NaN`), wartości nieskończone (`±Inf`), całkowicie zerowe wektory `rate_norm`, całkowicie zablokowane kanały radiowe ani duplikaty wektorów wejściowych `X`.

Do identyfikacji wartości odstających wykorzystano jednowymiarową metodę rozstępu międzykwartylowego (regułę Tukeya: $[Q_1 - 1{,}5 \cdot \mathrm{IQR};\; Q_3 + 1{,}5 \cdot \mathrm{IQR}]$). Ponieważ amplituda `|r|` oraz `rate_norm` są nieujemne (dolna granica Tukeya leży poniżej zera), o klasyfikacji obserwacji jako odstającej decyduje wyłącznie górny próg $Q_3 + 1{,}5 \cdot \mathrm{IQR}$. Zestawienie rozstępu $\mathrm{IQR}$, górnych progów Tukeya oraz liczności i odsetka wartości przekraczających próg przedstawiono w tabeli 6 (uzupełniającej statystyki ogólne z tabeli 3).

Tabela 6. Parametry analizy wartości odstających wg reguły Tukeya dla amplitudy `|r|` oraz `rate_norm` na zbiorze roboczym ($N = 43\,585$ UE; źródło: `outputs/tables/01_eda_profil_dlcb.csv`).

| Grupa zmiennych | Rozstęp IQR ($Q_3 - Q_1$) | Górny próg Tukeya ($Q_3 + 1{,}5 \cdot \mathrm{IQR}$) | Liczba wartości poza progiem | Odsetek poza IQR [%] |
| :-------------------------- | :------------: | :------------: | :------------: | :-------------: |
| `BS3_amplituda` | 0,1663 | 0,5896 | 64 882 | 2,33 |
| `BS3_rate_norm` | 0,0004 | 0,0010 | 3 864 525 | 17,32 |
| `BS4_amplituda` | 0,1592 | 0,5674 | 55 299 | 1,98 |
| `BS4_rate_norm` | 0,0004 | 0,0010 | 3 858 790 | 17,29 |
| `BS5_amplituda` | 0,1348 | 0,4583 | 29 781 | 1,07 |
| `BS5_rate_norm` | 0,0007 | 0,0019 | 3 868 236 | 17,33 |
| `BS6_amplituda` | 0,1296 | 0,4424 | 20 877 | 0,75 |
| `BS6_rate_norm` | 0,0007 | 0,0018 | 3 794 280 | 17,00 |

Dla cech wejściowych odsetek obserwacji poza granicami Tukeya jest niewielki i wynosi 0,35%–0,58% dla składowych `Re(r)` oraz `Im(r)` (tabela 3) oraz 0,75%–2,33% dla amplitudy `|r|`. W przypadku zmiennej celu `rate_norm` reguła Tukeya oznacza jako odstające 17,00%–17,33% wartości. Wynika to jednak ze skrajnej prawoskośności rozkładu znormalizowanej efektywności spektralnej: ponieważ dla BS 3 i BS 4 kwartyle $Q_1$ i $Q_3$ wynoszą 0,000 (a dla BS 5 i BS 6 odpowiednio 0,000 i 0,001), rozstęp międzykwartylowy jest bliski zeru i niemal każda niezerowa odpowiedź wiązki przekracza górny próg. Wartości te nie są błędami pomiarowymi, lecz odpowiadają użytecznym kierunkom propagacji o najwyższej efektywności spektralnej, dlatego nie zostały usunięte ani poddane winsoryzacji.

## 2.5. Ograniczenia zbioru danych

Do zidentyfikowanych ograniczeń analizowanego zbioru danych należą:

- **Uproszczenie właściwości materiałowych fasad budynków:** W scenariuszu `o1_60` bryły budynków zamodelowano przy użyciu materiału bibliotecznego `ITU Layered drywall 3.5 GHz` o stałych elektrycznych właściwych dla płyty gipsowo-kartonowej w paśmie 3,5 GHz ($\varepsilon_r = 2{,}94$, $\sigma = 0{,}02815\text{ S/m}$), co stanowi uproszczenie względem rzeczywistych materiałów elewacyjnych (beton, szkło) w paśmie 60 GHz. Ze względu na zdefiniowany w symulacji brak transmisji skrośnej (`max_transmissions = 0`), parametry te wpływają wyłącznie na wartości współczynnika odbicia Fresnela od powierzchni budynków.
- **Syntetyczny i deterministyczny charakter danych:** Kanały radiowe wygenerowano w całości w symulatorze ray-tracingowym, a nie w rzeczywistej sieci pomiarowej. W konsekwencji zbiór nie odwzorowuje sprzętowych niedoskonałości toru RF (m.in. szumu fazowego oscylatorów, dryftu częstotliwościowego, niesymetrii charakterystyk anten oraz błędów kalibracji macierzy antenowej), co może prowadzić do bardziej optymistycznych wyników modelu niż w warunkach polowych.
- **Statyczność sceny i brak efektów dynamicznych:** Model `o1_60` obejmuje wyłącznie nieruchomą zabudowę i nawierzchnię terenu — nie zawiera pojazdów, pieszych ani roślinności, które w paśmie 60 GHz powodują nagłe blokowanie ścieżki bezpośredniej (ang. *blockage*). Ponadto w konfiguracji generatora wyłączono przesunięcie Dopplera (`doppler = False`), przez co obserwacje stanowią statyczne migawki kanału w punktach siatki.
- **Pominięcie dyfrakcji i rozpraszania dyfuzyjnego:** Ustawienie `max_diffractions = 0` oraz `max_scattering = 0` ogranicza propagację do ścieżki bezpośredniej i odbić lustrzanych (maksymalnie czwartego rzędu). W pobliżu granicy cienia geometrycznego oraz przy nierównych elewacjach budynków może to powodować zaniżenie liczby słabszych składowych wielodrogowości w warunkach bez widoczności bezpośredniej NLOS (ang. *Non-Line-of-Sight*).
- **Uproszczony model zakłóceń i wąski wycinek pasma pilotowego:** Model szumu obejmuje wyłącznie biały szum termiczny odbiornika (gęstość widmowa $-204\text{ dBW/Hz}$ z uwzględnieniem współczynnika szumów $5\text{ dB}$ i zysku przetwarzania $10\text{ dB}$), bez zakłóceń międzykomórkowych i współkanałowych. Dodatkowo obserwacja pilotowa ogranicza się do ciągłego wycinka pierwszych 64 z 1024 podnośnych OFDM ($31{,}25\text{ MHz}$ zamiast pełnych $500\text{ MHz}$).
- **Ograniczona różnorodność geometryczna i niezbalansowanie klas:** Wszystkie obserwacje pochodzą z jednego fragmentu kanionu miejskiego (`RX_1`, wiersze 1000–1300), co ogranicza bezpośrednie wnioskowanie o generalizacji modelu na inne topologie miejskie. Silne skupienie geometryczne powoduje również, że spośród 512 wiązek książki kodowej DFT aktywnych jest jedynie 25–46 klas na stację bazową (4,9%–9,0%).

\newpage
