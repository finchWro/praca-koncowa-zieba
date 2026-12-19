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

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat, savemat
from tqdm import tqdm

try:
    from src.generowanie_dlcb import (
        konfiguruj_i_wczytaj_scenariusz,
        mapuj_identyfikatory_bs,
        utworz_ksiazke_kodowa,
        wygeneruj_zbior_dlcb,
    )
    from src.wczytywanie_danych import (
        podziel_roboczy_odlozony,
        przeskaluj_po_podziale,
        wczytaj_podzial,
    )
except ImportError:
    from generowanie_dlcb import (
        konfiguruj_i_wczytaj_scenariusz,
        mapuj_identyfikatory_bs,
        utworz_ksiazke_kodowa,
        wygeneruj_zbior_dlcb,
    )
    from wczytywanie_danych import (
        podziel_roboczy_odlozony,
        przeskaluj_po_podziale,
        wczytaj_podzial,
    )

plt.rcParams['figure.figsize'] = [12, 8]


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

    # %% 1–3. Konfiguracja scenariusza, książka kodowa DFT i generowanie danych DLCB
    # Logika została wydzielona do modułu src/generowanie_dlcb.py (współdzielonego
    # z notebookiem notebooks/00_pozyskanie_danych.ipynb).
    kontekst = konfiguruj_i_wczytaj_scenariusz(
        scenario=args.scenario,
        scenarios_folder=args.scenarios_folder,
        user_row_first=args.user_row_first,
        user_row_last=args.user_row_last,
    )
    zbior_danych = kontekst['zbior_danych']
    parametry_kanalu = kontekst['parametry_kanalu']
    ksztalt_anteny_bs = kontekst['ksztalt_anteny_bs']
    F = kontekst['F']
    liczba_ofdm = kontekst['liczba_ofdm']
    liczba_wiazek = kontekst['liczba_wiazek']
    liczba_bs = kontekst['liczba_bs']
    liczba_ue = kontekst['liczba_ue']
    pasmo_hz = kontekst['pasmo_hz']
    moc_szumu = kontekst['moc_szumu']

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
        wygeneruj_zbior_dlcb(
            kontekst=kontekst,
            dataset_dir=args.dataset_dir,
            seed=args.seed,
            batch_size_ue=args.batch_size_ue,
        )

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

        # Stały podział na zbiór roboczy (80%) i odłożony testowy (20%).
        # Jeśli plik podziału nie istnieje (np. uruchomienie bez 00_pozyskanie_danych.ipynb),
        # tworzymy go jednorazowo tutaj.
        sciezka_podzialu = os.path.join(KATALOG_PROJEKTU, 'data', 'processed', 'podzial_indeksy.npz')
        if os.path.exists(sciezka_podzialu):
            indeksy_roboczy, indeksy_odlozony = wczytaj_podzial(sciezka_podzialu)
        else:
            indeksy_roboczy, indeksy_odlozony = podziel_roboczy_odlozony(
                liczba_probek=liczba_uzytkownikow_tot,
                udzial_testowy=0.2,
                ziarno=args.seed,
                sciezka_zapisu=sciezka_podzialu,
            )

        X_test_surowe = X_calosc[indeksy_odlozony]
        y_test = y_calosc[indeksy_odlozony]

        os.makedirs(args.output_dir, exist_ok=True)

        for licznik, proporcja in enumerate(proporcje_dl, start=1):
            print(f'Trening dla proporcji zbioru: {proporcja}')
            # Rozmiar podzbioru uczącego liczony w ramach dostępnego zbioru roboczego
            rozmiar_dl = max(2, int(liczba_uzytkownikow_tot * proporcja))
            rozmiar_dl = min(rozmiar_dl, len(indeksy_roboczy))

            rng_podzial = np.random.default_rng(args.seed)
            permutacja_rob = rng_podzial.permutation(indeksy_roboczy)
            podzbior_rob = permutacja_rob[:rozmiar_dl]

            liczba_trening = max(1, int(rozmiar_dl * 0.8))
            indeksy_trening = podzbior_rob[:liczba_trening]
            indeksy_walidacja = podzbior_rob[liczba_trening:]

            # Zbiór walidacyjny służy wyłącznie do EarlyStopping i pochodzi ze zbioru roboczego
            X_trening_surowe = X_calosc[indeksy_trening]
            X_walidacja_surowe = X_calosc[indeksy_walidacja]
            y_trening = y_calosc[indeksy_trening]
            y_walidacja = y_calosc[indeksy_walidacja]

            # Skalowanie wyznaczane WYŁĄCZNIE na zbiorze treningowym (brak wycieku skali)
            X_trening, X_walidacja, X_test, _ = przeskaluj_po_podziale(
                X_trening_surowe, X_walidacja_surowe, X_test_surowe
            )

            # Hiperparametry sieci MLP zgodne z konfiguracją referencyjną DLCB
            modele_bs = trenuj_modele_bs(
                X_trening=X_trening,
                y_trening=y_trening,
                X_walidacja=X_walidacja,
                y_walidacja=y_walidacja,
                epoki=args.epochs,
                rozmiar_wsadu=100,
                wspolczynnik_dropout=0.05,
                liczba_warstw_ukrytych=4,
                liczba_neuronow=X_trening.shape[1],
                funkcja_straty='mean_squared_error',
                liczba_bs=liczba_bs,
                liczba_wiazek=liczba_wiazek,
            )

            # Predykcja na stałym, nietkniętym zbiorze odłożonym i zapis wyników do pliku .mat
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

            wynik_dl['user_index'] = indeksy_odlozony
            wynik_dl['num_train_samples'] = np.array([[liczba_trening]], dtype=np.int64)
            savemat(os.path.join(args.output_dir, f'DL_Result{licznik}.mat'), wynik_dl)

            del modele_bs, wynik_dl, X_trening, X_walidacja, X_test, y_trening, y_walidacja
            del X_trening_surowe, X_walidacja_surowe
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
