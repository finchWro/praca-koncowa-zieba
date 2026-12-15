"""Skoordynowane formowanie wiązki z użyciem głębokiego uczenia (DeepMIMO v4 + Keras 3).

Skrypt implementuje pełny potok eksperymentalny metody Deep Learning Coordinated
Beamforming (DLCB) na podstawie artykułu:
    A. Alkhateeb, S. Alex, P. Varkey, Y. Li, Q. Qu, D. Tujkovic,
    "Deep Learning Coordinated Beamforming for Highly-Mobile Millimeter Wave Systems",
    IEEE Access, vol. 6, s. 37328-37348, 2018.

Główna idea eksperymentu:
    W tradycyjnych systemach fal milimetrowych (mmWave) dobór optymalnej wiązki
    ze skoordynowanej książki kodowej wymaga czasochłonnego przeszukiwania wszystkich
    wiązek (beam training), co wprowadza duży narzut czasowy przy dużej mobilności
    użytkowników. Proponowana metoda wykorzystuje zaszumioną sygnaturę kanału
    odebraną na pojedynczym elemencie antenowym (omni) jako wejście do wielowarstwowej
    sieci neuronowej (MLP). Każda stacja bazowa (BS) posiada własny model sieciowy,
    który bezpośrednio przewiduje wektor jakości/przepływności dla wszystkich wiązek
    z książki kodowej DFT, redukując narzut treningu wiązek do pojedynczej próbki.

Etapy realizowane przez skrypt:
    1. Konfiguracja i wczytanie danych ray-tracingu ze scenariusza DeepMIMO v4 (o1_60).
    2. Budowa dwuwymiarowej książki kodowej DFT (Codebook) oraz wyznaczenie mocy szumu.
    3. Zwektoryzowane generowanie zbioru uczącego (DLCB_input.mat, DLCB_output.mat).
    4. Trening oddzielnych modeli MLP w Keras 3 / TensorFlow 2 dla każdej stacji bazowej
       przy rosnących rozmiarach zbioru treningowego (krzywa uczenia).
    5. Ewaluacja osiągalnej przepływności (Achievable Rate) z uwzględnieniem narzutu
       czasowego treningu wiązek (overhead) przy zadanej prędkości terminala.
    6. Zapis wykresu porównawczego w katalogu outputs/figures/.
"""

import argparse
import gc
import glob
import os
from pprint import pprint
import re

# Katalog główny repozytorium wyznaczany względem położenia bieżącego pliku w src/
KATALOG_PROJEKTU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Konfiguracja pamięci podręcznej Matplotlib w katalogu projektu (.cache),
# aby uniknąć problemów z uprawnieniami w katalogu domowym.
os.environ.setdefault('MPLCONFIGDIR', os.path.join(KATALOG_PROJEKTU, '.cache'))

import deepmimo as dm
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat, savemat
from tqdm import tqdm

plt.rcParams['figure.figsize'] = [12, 8]


def utworz_ksiazke_kodowa(
    ksztalt_anteny: np.ndarray = np.array([1, 32, 8]),
    nadprobkowanie: np.ndarray = np.array([1, 2, 1]),
    kd: float = 0.5,
) -> np.ndarray:
    """Generuje książkę kodową (codebook) DFT dla tablicy antenowej ULA/UPA.

    Obsługuje zarówno zapis 3D ``[Mx, My, Mz]`` (konwencja DeepMIMO v2), jak i
    zapis 2D ``[My, Mz]`` (konwencja panelu płaskiego w płaszczyźnie y-z w DeepMIMO v4).
    Kolejność elementów w iloczynie Kroneckera odpowiada uporządkowaniu anten
    zwracanemu przez ``compute_channels()`` w DeepMIMO v4.

    Parametry:
        ksztalt_anteny: Liczba elementów antenowych wzdłuż osi (2D lub 3D).
        nadprobkowanie: Współczynnik nadpróbkowania kątowego dla każdej osi.
        kd: Znormalizowany odstęp między elementami tablicy (w jednostkach długości fali).

    Zwraca:
        Macierz zespolona ``F`` o kształcie ``(liczba_anten, liczba_wiazek)``,
        gdzie każda kolumna reprezentuje znormalizowany wektor sterujący wiązki.
    """
    ksztalt_anteny = np.asarray(ksztalt_anteny, dtype=int).ravel()
    if ksztalt_anteny.size == 2:
        # Panel płaski w DeepMIMO v4 leży w płaszczyźnie y-z (Mx = 1)
        ksztalt_anteny = np.array([1, ksztalt_anteny[0], ksztalt_anteny[1]], dtype=int)

    nadprobkowanie = np.asarray(nadprobkowanie, dtype=int).ravel()
    if nadprobkowanie.size == 2:
        nadprobkowanie = np.array([1, nadprobkowanie[0], nadprobkowanie[1]], dtype=int)

    kd_rad = 2.0 * np.pi * kd
    rozmiar_ksiazki = ksztalt_anteny * nadprobkowanie

    wektory_osiowe = []
    for dim in range(3):
        ind = np.arange(ksztalt_anteny[dim]).reshape((-1, 1))
        katy_wiazek = np.linspace(0, np.pi, rozmiar_ksiazki[dim], endpoint=False).reshape((1, -1))
        wektor = np.sqrt(1.0 / ksztalt_anteny[dim]) * np.exp(-1j * kd_rad * ind * np.cos(katy_wiazek))
        wektory_osiowe.append(wektor)

    # Pełna macierz książki kodowej 3D poprzez dwukrotny iloczyn Kroneckera
    F = np.kron(wektory_osiowe[2], np.kron(wektory_osiowe[1], wektory_osiowe[0]))
    return F


def mapuj_identyfikatory_bs(nazwa_scenariusza: str, numery_bs: list[int] | np.ndarray) -> list[int]:
    """Mapuje numery stacji bazowych (np. [3, 4, 5, 6]) na identyfikatory tx_set_id w DeepMIMO v4.

    W skonwertowanym scenariuszu ``o1_60`` zbiory nadawcze noszą nazwy ``TX_1``..``TX_18``,
    natomiast ich wewnętrzne identyfikatory ``id`` nie są uporządkowane rosnąco
    (np. ``TX_3 -> id=4``, ``TX_4 -> id=7``, ``TX_5 -> id=3``, ``TX_6 -> id=6``).
    """
    zbiory_txrx = dm.get_txrx_sets(nazwa_scenariusza)
    mapa_nazw = {s.name: s.id for s in zbiory_txrx if s.is_tx}

    rozwiazane_id = []
    for nr_bs in numery_bs:
        nazwa_tx = f'TX_{int(nr_bs)}'
        if nazwa_tx in mapa_nazw:
            rozwiazane_id.append(mapa_nazw[nazwa_tx])
        else:
            # Zabezpieczenie dla scenariuszy stosujących inne nazewnictwo nadajników
            rozwiazane_id.append(int(nr_bs))
    return rozwiazane_id


def zaladuj_keras():
    """Importuje moduły Keras w sposób zgodny z Keras 3 oraz TensorFlow 2 (tf.keras)."""
    try:
        import keras
        from keras import models
        from keras.layers import Dense, Dropout, Input
    except ImportError:
        try:
            from tensorflow import keras
            from tensorflow.keras import models
            from tensorflow.keras.layers import Dense, Dropout, Input
        except ImportError as exc:
            raise ModuleNotFoundError(
                "Brak zainstalowanego pakietu 'keras' lub 'tensorflow' w aktywnym środowisku. "
                "Zainstaluj zależności (np. pip install tensorflow) lub uruchom skrypt z flagą --skip-ml."
            ) from exc
    return keras, models, Dense, Dropout, Input


def trenuj_modele_bs(
    X_trening: np.ndarray,
    y_trening: np.ndarray,
    X_walidacja: np.ndarray,
    y_walidacja: np.ndarray,
    epoki: int,
    rozmiar_wsadu: int,
    wspolczynnik_dropout: float,
    liczba_warstw_ukrytych: int,
    liczba_neuronow: int,
    funkcja_straty: str,
    liczba_bs: int,
    liczba_wiazek: int,
) -> list:
    """Trenuje niezależny model sieci neuronowej (MLP) dla każdej stacji bazowej (BS).

    Każda stacja bazowa uczy się mapować wspólną sygnaturę kanałową (odebraną na
    pojedynczej antenie ze wszystkich BS) na znormalizowane przepływności własnych
    wiązek z książki kodowej.
    """
    keras, models, Dense, Dropout, Input = zaladuj_keras()

    # Warstwy Dense w Keras 3 wymagają wejścia rzeczywistego (float32).
    # Zgodnie z oryginalną implementacją DLCB wykorzystujemy część rzeczywistą
    # znormalizowanego wektora podnośnych.
    if np.iscomplexobj(X_trening):
        X_trening = np.real(X_trening).astype(np.float32)
    if np.iscomplexobj(X_walidacja):
        X_walidacja = np.real(X_walidacja).astype(np.float32)

    ksztalt_wejscia = tuple(X_trening.shape[1:])
    modele_bs = []

    for bs_idx in range(liczba_bs):
        poczatek_wyjscia = bs_idx * liczba_wiazek
        koniec_wyjscia = poczatek_wyjscia + liczba_wiazek

        model = models.Sequential(name=f'MLP_BS_{bs_idx + 1}')
        model.add(Input(shape=ksztalt_wejscia))
        model.add(Dense(liczba_neuronow, activation='relu', kernel_initializer='he_normal'))
        model.add(Dropout(wspolczynnik_dropout))

        for _ in range(liczba_warstw_ukrytych):
            model.add(Dense(liczba_neuronow, activation='relu', kernel_initializer='he_normal'))
            model.add(Dropout(wspolczynnik_dropout))

        model.add(
            Dense(
                liczba_wiazek,
                activation='relu',
                kernel_initializer='he_normal',
                name=f'wyjscie_bs_{bs_idx + 1}',
            )
        )
        model.compile(loss=funkcja_straty, optimizer='adam')

        # Wczesne zatrzymanie zapobiega przeuczeniu przy mniejszych rozmiarach zbioru
        wczesne_zatrzymanie = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            verbose=0,
            mode='auto',
        )

        model.fit(
            X_trening,
            y_trening[:, poczatek_wyjscia:koniec_wyjscia],
            batch_size=rozmiar_wsadu,
            epochs=epoki,
            verbose=2,
            validation_data=(X_walidacja, y_walidacja[:, poczatek_wyjscia:koniec_wyjscia]),
            callbacks=[wczesne_zatrzymanie],
        )
        modele_bs.append(model)

    return modele_bs


def parsuj_argumenty() -> argparse.Namespace:
    """Parsuje argumenty wiersza poleceń z domyślnymi ścieżkami projektu."""
    domyslny_folder_scenariuszy = os.environ.get(
        'DEEPMIMO_SCENARIOS_FOLDER',
        os.path.join(KATALOG_PROJEKTU, 'data', 'deepmimo_scenarios'),
    )
    domyslny_katalog_danych = os.path.join(KATALOG_PROJEKTU, 'data', 'processed', 'dlcb_dataset')
    domyslny_katalog_modeli = os.path.join(KATALOG_PROJEKTU, 'outputs', 'models', 'dlcb_wyniki')
    domyslny_wykres = os.path.join(
        KATALOG_PROJEKTU, 'outputs', 'figures', 'skoordynowany_beamforming_wyniki.png'
    )

    parser = argparse.ArgumentParser(
        description='Skoordynowany beamforming z uczeniem głębokim (DeepMIMO v4).'
    )
    parser.add_argument(
        '--scenario',
        type=str,
        default='o1_60',
        help='Nazwa scenariusza DeepMIMO v4 (domyślnie: o1_60).',
    )
    parser.add_argument(
        '--scenarios-folder',
        type=str,
        default=domyslny_folder_scenariuszy,
        help='Ścieżka do folderu ze scenariuszami DeepMIMO v4.',
    )
    parser.add_argument(
        '--user-row-first',
        type=int,
        default=1000,
        help='Pierwszy wiersz użytkowników (indeksowanie 1-based jak w artykule, domyślnie: 1000).',
    )
    parser.add_argument(
        '--user-row-last',
        type=int,
        default=1300,
        help='Ostatni wiersz użytkowników (włącznie, 1-based, domyślnie: 1300).',
    )
    parser.add_argument(
        '--batch-size-ue',
        type=int,
        default=2048,
        help='Rozmiar wsadu użytkowników dla zwektoryzowanych obliczeń kanałowych w NumPy.',
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=10,
        help='Maksymalna liczba epok treningu dla każdej stacji bazowej (domyślnie: 10).',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Ziarno generatora liczb losowych zapewniające reprodukowalność (domyślnie: 42).',
    )
    parser.add_argument(
        '--dataset-dir',
        type=str,
        default=domyslny_katalog_danych,
        help='Katalog zapisu wygenerowanych plików DLCB_input.mat i DLCB_output.mat.',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=domyslny_katalog_modeli,
        help='Katalog zapisu predykcji modeli DL_Result*.mat.',
    )
    parser.add_argument(
        '--figure-path',
        type=str,
        default=domyslny_wykres,
        help='Ścieżka zapisu wykresu wynikowego.',
    )
    parser.add_argument(
        '--skip-ml',
        action='store_true',
        help='Pomiń etap treningu Keras i zakończ po wygenerowaniu zbioru DLCB_dataset.',
    )
    parser.add_argument(
        '--reuse-dataset',
        action='store_true',
        help='Wczytaj istniejące pliki DLCB_input.mat i DLCB_output.mat zamiast generować je od nowa.',
    )
    parser.add_argument(
        '--eval-only',
        action='store_true',
        help='Pomiń generowanie danych oraz trening; oblicz metryki i wykres z plików DL_Result*.mat.',
    )
    return parser.parse_args()


def main():
    args = parsuj_argumenty()

    # %% 1. Konfiguracja scenariusza i wczytanie danych ray-tracingu (DeepMIMO v4)
    nazwa_scenariusza = args.scenario.lower()
    if os.path.exists(args.scenarios_folder):
        dm.config('scenarios_folder', args.scenarios_folder)

    # Aktywne 4 stacje bazowe wzdłuż kanionu ulicznego scenariusza O1_60
    aktywne_bs = np.array([3, 4, 5, 6])

    # Wybieramy pierwsze 64 podnośne z pełnego pasma OFDM (1024 podnośne, 500 MHz)
    wybrane_podnosne = np.arange(0, 64, 1)

    parametry_kanalu = dm.ChannelParameters(
        num_paths=5,
        freq_domain=True,
        doppler=False,
        bs_antenna={
            'shape': np.array([32, 8]),  # Panel 2D [My, Mz] (odpowiednik [1, 32, 8] w v2)
            'spacing': 0.5,
            'radiation_pattern': 'halfwave-dipole',
        },
        ue_antenna={
            'shape': np.array([1, 1]),  # Pojedyncza antena odbiorcza po stronie terminala (UE)
            'spacing': 0.5,
            'radiation_pattern': 'halfwave-dipole',
        },
        ofdm={
            'bandwidth': 0.5 * 1e9,  # 500 MHz wyrażone w Hz
            'subcarriers': 1024,
            'selected_subcarriers': wybrane_podnosne,
            'rx_filter': False,
        },
    )

    aktywne_tx_id = mapuj_identyfikatory_bs(nazwa_scenariusza, aktywne_bs)
    print(f'Scenariusz: {nazwa_scenariusza} | Folder: {dm.get_scenarios_dir()}')
    print(f'Aktywne BS {aktywne_bs.tolist()} -> tx_set_ids: {aktywne_tx_id}')
    pprint(
        parametry_kanalu.to_dict() if hasattr(parametry_kanalu, 'to_dict') else dict(parametry_kanalu),
        sort_dicts=False,
    )

    # Wczytanie danych ray-tracingu dla 4 stacji bazowych i pierwszej siatki użytkowników (rx_set_id=0)
    zbior_danych = dm.load(
        nazwa_scenariusza,
        max_paths=int(parametry_kanalu.num_paths),
        tx_sets=aktywne_tx_id,
        rx_sets=[0],
    )

    # Konwersja indeksowania wierszy z 1-based (konwencja artykułu) na 0-based (DeepMIMO v4)
    indeksy_wierszy = np.arange(args.user_row_first - 1, args.user_row_last)
    indeksy_ue = zbior_danych[0].get_idxs('row', row_idxs=indeksy_wierszy)
    zbior_danych = dm.MacroDataset(zbior_danych.trim(idxs=indeksy_ue))

    # %% 2. Parametry systemu, książka kodowa DFT i moc szumu termicznego
    ksztalt_anteny_bs = np.asarray(parametry_kanalu.bs_antenna['shape'])
    odstep_anteny_bs = float(parametry_kanalu.bs_antenna['spacing'])
    F = utworz_ksiazke_kodowa(
        ksztalt_anteny=ksztalt_anteny_bs,
        nadprobkowanie=np.array([1, 2, 1]),
        kd=odstep_anteny_bs,
    )

    liczba_ofdm = len(parametry_kanalu.ofdm['selected_subcarriers'])
    liczba_wiazek = F.shape[1]
    liczba_bs = len(zbior_danych)
    liczba_ue = zbior_danych[0].n_ue

    # Budżet szumu: -204 dBW/Hz (szum termiczny + stała), szerokość pasma podnośnej, NF i zysk estymacji
    nf_db = 5
    zysk_przetwarzania_db = 10
    pasmo_hz = float(parametry_kanalu.ofdm['bandwidth'])
    moc_szumu_db = (
        -204 + 10 * np.log10(pasmo_hz / parametry_kanalu.ofdm['subcarriers']) + nf_db - zysk_przetwarzania_db
    )
    moc_szumu = 10 ** (0.1 * moc_szumu_db)

    # %% 3. Generowanie wejść i wyjść modelu DL (zwektoryzowane mnożenie macierzowe w NumPy)
    os.makedirs(args.dataset_dir, exist_ok=True)
    sciezka_wejscia_mat = os.path.join(args.dataset_dir, 'DLCB_input.mat')
    sciezka_wyjscia_mat = os.path.join(args.dataset_dir, 'DLCB_output.mat')

    if args.eval_only:
        print('Flaga --eval-only aktywna: pomijanie generowania zbioru oraz treningu.')
    elif (
        args.reuse_dataset
        and os.path.exists(sciezka_wejscia_mat)
        and os.path.exists(sciezka_wyjscia_mat)
    ):
        print(f'Wczytywanie istniejącego zbioru danych z katalogu: {args.dataset_dir}')
    else:
        sygnatura_wejsciowa = np.zeros((liczba_bs, liczba_ue, liczba_ofdm), dtype=np.complex128)
        maks_przeplywnosci = np.zeros((liczba_bs, liczba_ue, liczba_wiazek), dtype=np.float64)

        F_c64 = np.ascontiguousarray(F, dtype=np.complex64)
        odchylenie_szumu = np.float32(np.sqrt(moc_szumu))
        odwrotnosc_ln2_ofdm = 1.0 / (np.log(2.0) * liczba_ofdm)
        rng = np.random.default_rng(args.seed)
        rozmiar_wsadu_ue = args.batch_size_ue

        for bs_idx in tqdm(
            range(liczba_bs),
            desc='Generowanie danych BS',
            position=0,
            leave=True,
        ):
            # Obliczamy macierz kanału tylko dla jednej stacji bazowej naraz (oszczędność RAM)
            ch_bs = zbior_danych[bs_idx].compute_channels(parametry_kanalu)[:, 0, :, :]

            for start in tqdm(
                range(0, liczba_ue, rozmiar_wsadu_ue),
                desc=f'Przetwarzanie UE (BS-{bs_idx + 1})',
                position=1,
                leave=False,
            ):
                koniec = min(start + rozmiar_wsadu_ue, liczba_ue)
                cur_b = koniec - start
                ch_wsad = ch_bs[start:koniec].astype(np.complex64, copy=True)

                # Zespolony szum gaussowski CN(0, moc_szumu)
                szum = odchylenie_szumu * (
                    rng.standard_normal(ch_wsad.shape, dtype=np.float32)
                    + 1j * rng.standard_normal(ch_wsad.shape, dtype=np.float32)
                )
                ch_zaszumiony = ch_wsad + szum

                # Sygnatura wejściowa: sygnał odebrany na pierwszej antenie (indeks 0)
                sygnatura_wejsciowa[bs_idx, start:koniec, :] = ch_zaszumiony[:, 0, :]

                # Szybkie wyznaczenie wzmocnienia wiązek poprzez 2D BLAS cgemm:
                # (cur_b * liczba_ofdm, liczba_anten) @ (liczba_anten, liczba_wiazek)
                ch_2d = np.ascontiguousarray(ch_zaszumiony.conj().transpose(0, 2, 1)).reshape(
                    cur_b * liczba_ofdm, -1
                )
                wzmocnienie_bf = (ch_2d @ F_c64).reshape(cur_b, liczba_ofdm, liczba_wiazek)
                moc_bf = (
                    wzmocnienie_bf.real.astype(np.float64) ** 2
                    + wzmocnienie_bf.imag.astype(np.float64) ** 2
                )
                # Użycie log1p w float64 zapobiega utracie precyzji dla małych wartości mocy (1 + x)
                maks_przeplywnosci[bs_idx, start:koniec, :] = (
                    np.sum(np.log1p(moc_bf), axis=1) * odwrotnosc_ln2_ofdm
                )

            # Zwolnienie pamięci po bieżącej stacji bazowej przed przejściem do kolejnej
            del ch_bs
            if 'channel' in zbior_danych[bs_idx]:
                del zbior_danych[bs_idx]['channel']
            zbior_danych[bs_idx].clear_all_caches()
            gc.collect()

        # Zmiana kształtu i globalna normalizacja wejścia do przedziału [-1, 1]
        sygnatura_wejsciowa = np.transpose(sygnatura_wejsciowa, axes=[1, 0, 2]).reshape((liczba_ue, -1))
        maks_amplituda = np.amax(np.abs(sygnatura_wejsciowa))
        if maks_amplituda > 0:
            sygnatura_wejsciowa /= maks_amplituda

        # Normalizacja wyjścia per użytkownik i per stacja bazowa (maksymalna wiązka = 1.0)
        wspolczynnik_norm = np.amax(maks_przeplywnosci, axis=2, keepdims=True)
        wspolczynnik_norm[wspolczynnik_norm == 0] = 1.0
        maks_przeplywnosci /= wspolczynnik_norm
        maks_przeplywnosci = np.transpose(maks_przeplywnosci, axes=[1, 0, 2]).reshape((liczba_ue, -1))

        savemat(sciezka_wejscia_mat, {'DL_input': sygnatura_wejsciowa})
        savemat(sciezka_wyjscia_mat, {'DL_output': maks_przeplywnosci})
        print(f'Zapisano zbiór wejściowy i wyjściowy w katalogu: {args.dataset_dir}')
        del sygnatura_wejsciowa, maks_przeplywnosci
        gc.collect()

    if args.skip_ml:
        print('Flaga --skip-ml aktywna: pomijanie etapu treningu sieci neuronowej.')
        return

    # %% 4. Uczenie maszynowe (Keras 3 / TensorFlow 2)
    if not args.eval_only:
        keras_mod, _, _, _, _ = zaladuj_keras()
        if hasattr(keras_mod, 'utils') and hasattr(keras_mod.utils, 'set_random_seed'):
            keras_mod.utils.set_random_seed(args.seed)

        plik_wejscia = loadmat(sciezka_wejscia_mat)
        plik_wyjscia = loadmat(sciezka_wyjscia_mat)
        X_calosc = plik_wejscia['DL_input']
        y_calosc = plik_wyjscia['DL_output']
        del plik_wejscia, plik_wyjscia

        liczba_uzytkownikow_tot = X_calosc.shape[0]

        # Kolejne ułamki zbioru używane do wyznaczenia krzywej uczenia.
        # Pierwsza wartość (0.001) pełni rolę punktu odniesienia dla 0 próbek (losowe wiązki).
        proporcje_dl = [
            0.001, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7
        ]

        os.makedirs(args.output_dir, exist_ok=True)

        for licznik, proporcja in enumerate(proporcje_dl, start=1):
            print(f'Trening dla proporcji zbioru: {proporcja}')
            rozmiar_dl = max(2, int(liczba_uzytkownikow_tot * proporcja))

            rng_podzial = np.random.default_rng(args.seed)
            liczba_trening = max(1, int(rozmiar_dl * 0.8))
            liczba_test = max(1, int(liczba_uzytkownikow_tot * 0.2))

            # Rozłączny podział na zbiór treningowy i testowy (bez wycieku danych)
            indeksy_trening = rng_podzial.choice(
                liczba_uzytkownikow_tot, size=liczba_trening, replace=False
            )
            pozostale_indeksy = np.array(
                sorted(set(range(liczba_uzytkownikow_tot)) - set(indeksy_trening))
            )
            liczba_test = min(liczba_test, len(pozostale_indeksy))
            indeksy_test = rng_podzial.choice(pozostale_indeksy, size=liczba_test, replace=False)

            X_trening = X_calosc[indeksy_trening]
            X_test = X_calosc[indeksy_test]
            y_trening = y_calosc[indeksy_trening]
            y_test = y_calosc[indeksy_test]

            # Hiperparametry sieci MLP zgodne z konfiguracją referencyjną DLCB
            modele_bs = trenuj_modele_bs(
                X_trening=X_trening,
                y_trening=y_trening,
                X_walidacja=X_test,
                y_walidacja=y_test,
                epoki=args.epochs,
                rozmiar_wsadu=100,
                wspolczynnik_dropout=0.05,
                liczba_warstw_ukrytych=4,
                liczba_neuronow=X_trening.shape[1],
                funkcja_straty='mean_squared_error',
                liczba_bs=liczba_bs,
                liczba_wiazek=liczba_wiazek,
            )

            # Predykcja na rozłącznym zbiorze testowym i zapis wyników do pliku .mat
            X_test_rzeczywiste = (
                np.real(X_test).astype(np.float32) if np.iscomplexobj(X_test) else X_test
            )
            wynik_dl = {}
            for bs_idx in range(liczba_bs):
                wiazki_pred = modele_bs[bs_idx].predict(
                    X_test_rzeczywiste, batch_size=256, verbose=0
                )
                wynik_dl[f'TX{bs_idx + 1}Pred_Beams'] = wiazki_pred
                wynik_dl[f'TX{bs_idx + 1}Opt_Beams'] = y_test[
                    :, bs_idx * liczba_wiazek : (bs_idx + 1) * liczba_wiazek
                ]

            wynik_dl['user_index'] = indeksy_test
            wynik_dl['num_train_samples'] = np.array([[liczba_trening]], dtype=np.int64)
            savemat(os.path.join(args.output_dir, f'DL_Result{licznik}.mat'), wynik_dl)

            del modele_bs, wynik_dl, X_trening, X_test, y_trening, y_test
            if hasattr(keras_mod, 'backend') and hasattr(keras_mod.backend, 'clear_session'):
                keras_mod.backend.clear_session()
            gc.collect()

        del X_calosc, y_calosc
        gc.collect()

    # %% 5. Ewaluacja przepływności i narzutu czasowego (overhead)
    lista_plikow = sorted(
        glob.glob(os.path.join(args.output_dir, 'DL_Result*.mat')),
        key=lambda x: int(re.findall(r'\d+', os.path.basename(x))[0]),
    )
    if not lista_plikow:
        raise FileNotFoundError(
            f'Nie odnaleziono plików wynikowych DL_Result*.mat w katalogu: {args.output_dir}'
        )
    liczba_plikow = len(lista_plikow)

    # Stosunek sygnału do szumu dla mocy nadawania 0 dBW i pełnego pasma
    pn_db = -204 + 10 * np.log10(pasmo_hz)
    snr = 10 ** (0.1 * (0 - pn_db))

    indeksy_ue_na_plik = []
    indeksy_pred_na_plik = []
    indeksy_opt_na_plik = []
    moc_efektywna_na_plik = []
    moc_optymalna_na_plik = []
    rozmiary_treningu_tys = np.zeros(liczba_plikow, dtype=np.float64)

    rng_losowe_wiazki = np.random.default_rng(args.seed)

    for nr_pliku, sciezka_pliku in enumerate(tqdm(lista_plikow, desc='Odczyt plików wynikowych')):
        matfile = loadmat(sciezka_pliku)
        u_idx = matfile['user_index'].flatten()
        n_eval_ue = len(u_idx)

        if nr_pliku == 0:
            rozmiary_treningu_tys[nr_pliku] = 0.0
        elif 'num_train_samples' in matfile:
            rozmiary_treningu_tys[nr_pliku] = float(matfile['num_train_samples'].squeeze()) / 1000.0
        else:
            rozmiary_treningu_tys[nr_pliku] = 2.5 * nr_pliku

        pred_b = np.zeros((liczba_bs, n_eval_ue), dtype=np.int64)
        opt_b = np.zeros((liczba_bs, n_eval_ue), dtype=np.int64)
        for bs_idx in range(liczba_bs):
            if nr_pliku == 0:
                # Punkt startowy (0 próbek treningowych): losowy wybór wiązki
                pred_b[bs_idx] = rng_losowe_wiazki.integers(liczba_wiazek, size=n_eval_ue)
            else:
                pred_b[bs_idx] = np.argmax(matfile[f'TX{bs_idx + 1}Pred_Beams'], axis=1)
            opt_b[bs_idx] = np.argmax(matfile[f'TX{bs_idx + 1}Opt_Beams'], axis=1)
        del matfile

        indeksy_ue_na_plik.append(u_idx)
        indeksy_pred_na_plik.append(pred_b)
        indeksy_opt_na_plik.append(opt_b)
        moc_efektywna_na_plik.append(np.zeros((n_eval_ue, liczba_ofdm), dtype=np.float64))
        moc_optymalna_na_plik.append(np.zeros((n_eval_ue, liczba_ofdm), dtype=np.float64))

    F_eval = np.ascontiguousarray(F, dtype=np.complex64)
    wsad_ewaluacji = 1024

    # Akumulacja mocy odebranego sygnału ze wszystkich skoordynowanych BS
    for bs_idx in tqdm(range(liczba_bs), desc='Obliczanie przepływności per BS'):
        ch_bs = zbior_danych[bs_idx].compute_channels(parametry_kanalu)[:, 0, :, :]
        for nr_pliku in range(liczba_plikow):
            u_idx = indeksy_ue_na_plik[nr_pliku]
            n_eval_ue = len(u_idx)
            pred_b_bs = indeksy_pred_na_plik[nr_pliku][bs_idx]
            opt_b_bs = indeksy_opt_na_plik[nr_pliku][bs_idx]

            for start in range(0, n_eval_ue, wsad_ewaluacji):
                koniec = min(start + wsad_ewaluacji, n_eval_ue)
                wycinek_ue = u_idx[start:koniec]

                ch_bs_ue = ch_bs[wycinek_ue]  # (cur_b, liczba_anten, liczba_ofdm)
                f_pred = F_eval[:, pred_b_bs[start:koniec]].T
                f_opt = F_eval[:, opt_b_bs[start:koniec]].T

                eff_ch_bs = np.einsum('uak,ua->uk', ch_bs_ue.conj(), f_pred)
                opt_ch_bs = np.einsum('uak,ua->uk', ch_bs_ue.conj(), f_opt)

                moc_efektywna_na_plik[nr_pliku][start:koniec] += (
                    eff_ch_bs.real.astype(np.float64) ** 2
                    + eff_ch_bs.imag.astype(np.float64) ** 2
                )
                moc_optymalna_na_plik[nr_pliku][start:koniec] += (
                    opt_ch_bs.real.astype(np.float64) ** 2
                    + opt_ch_bs.imag.astype(np.float64) ** 2
                )

        del ch_bs
        if 'channel' in zbior_danych[bs_idx]:
            del zbior_danych[bs_idx]['channel']
        zbior_danych[bs_idx].clear_all_caches()
        gc.collect()

    przeplywnosc_dl = np.zeros(liczba_plikow)
    przeplywnosc_opt = np.zeros(liczba_plikow)
    for nr_pliku in range(liczba_plikow):
        n_eval_ue = len(indeksy_ue_na_plik[nr_pliku])
        przeplywnosc_dl[nr_pliku] = float(
            np.sum(np.log2(1.0 + snr * moc_efektywna_na_plik[nr_pliku]))
        ) / (n_eval_ue * liczba_ofdm)
        przeplywnosc_opt[nr_pliku] = float(
            np.sum(np.log2(1.0 + snr * moc_optymalna_na_plik[nr_pliku]))
        ) / (n_eval_ue * liczba_ofdm)

    # Model czasu koherencji wiązki (Tc) i narzutu czasowego treningu dla ruchu 50 mph
    liczba_anten_poziom = (
        int(ksztalt_anteny_bs[0]) if ksztalt_anteny_bs.size == 2 else int(ksztalt_anteny_bs[1])
    )
    theta_user = (102.0 / liczba_anten_poziom) * np.pi / 180.0
    alpha = 60.0 * np.pi / 180.0
    odleglosc_ue = 10.0  # metry
    tc_stala = (odleglosc_ue * theta_user) / (2.0 * np.sin(alpha))
    czas_treningu_wiazki = 10 * 1e-6  # czas transmisji pojedynczej próbki treningowej [ms/s w skali Tc]

    predkosc_mph = 50.0
    predkosc_ms = predkosc_mph * 1000.0 * 1.6 / 3600.0
    tc = tc_stala / predkosc_ms

    narzut_klasyczny = 1.0 - (liczba_wiazek * czas_treningu_wiazki) / tc
    narzut_dl = 1.0 - czas_treningu_wiazki / tc

    # %% 6. Generowanie wykresu wynikowego z polskimi etykietami
    os.makedirs(os.path.dirname(os.path.abspath(args.figure_path)), exist_ok=True)

    fig, ax = plt.subplots()
    ax.plot(
        rozmiary_treningu_tys,
        przeplywnosc_opt,
        '--k',
        label='Skoordynowany beamforming z wiedzą idealną (Genie-aided)',
    )
    ax.plot(
        rozmiary_treningu_tys,
        przeplywnosc_dl * narzut_dl,
        '-bo',
        label='Skoordynowany beamforming z uczeniem głębokim (DLCB)',
    )
    ax.plot(
        rozmiary_treningu_tys,
        przeplywnosc_opt * narzut_klasyczny,
        '-rs',
        label='Klasyczny beamforming bazowy (Baseline z pełnym przeszukiwaniem)',
    )
    ax.set_ylim([0, 6])
    ax.minorticks_on()
    ax.grid(True, which='both', linestyle='--', alpha=0.5)
    ax.set_xlabel('Rozmiar zbioru treningowego (tys. próbek)')
    ax.set_ylabel('Osiągalna przepływność (bit/s/Hz)')
    ax.set_title('Porównanie osiągalnej przepływności w funkcji rozmiaru zbioru uczącego')
    ax.legend()
    plt.tight_layout()
    plt.savefig(args.figure_path, dpi=300)
    plt.close(fig)
    print(f'Zapisano wykres wynikowy w pliku: {args.figure_path}')


if __name__ == '__main__':
    main()
