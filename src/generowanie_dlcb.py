"""Moduł generowania danych kanałowych DLCB na podstawie DeepMIMO v4.

Wydzielone etapy 1–3 potoku eksperymentalnego:
1. Konfiguracja scenariusza ray-tracingu i wczytanie danych DeepMIMO v4.
2. Budowa dwuwymiarowej książki kodowej DFT oraz wyznaczenie budżetu szumu.
3. Zwektoryzowane generowanie ``DLCB_input.mat`` (bez globalnego skalowania
   przed podziałem danych) oraz ``DLCB_output.mat`` (normalizacja per UE i BS).
"""

from __future__ import annotations

import gc
import os
from pprint import pprint
from typing import Any

import numpy as np
from scipy.io import savemat
from tqdm import tqdm


def _zaladuj_deepmimo():
    """Importuje bibliotekę ``deepmimo`` tylko wtedy, gdy jest faktycznie potrzebna."""
    try:
        import deepmimo as dm
    except ImportError as exc:
        raise ModuleNotFoundError(
            "Brak zainstalowanego pakietu 'deepmimo' w aktywnym środowisku. "
            "Zainstaluj go lub użyj gotowych plików DLCB_input.mat i DLCB_output.mat."
        ) from exc
    return dm


def utworz_ksiazke_kodowa(
    ksztalt_anteny: np.ndarray = np.array([1, 32, 8]),
    nadprobkowanie: np.ndarray = np.array([1, 2, 1]),
    kd: float = 0.5,
) -> np.ndarray:
    """Generuje książkę kodową (codebook) DFT dla tablicy antenowej ULA/UPA.

    Obsługuje zarówno zapis 3D ``[Mx, My, Mz]`` (konwencja DeepMIMO v2), jak i
    zapis 2D ``[My, Mz]`` (konwencja panelu płaskiego w płaszczyźnie y-z w DeepMIMO v4).
    """
    ksztalt_anteny = np.asarray(ksztalt_anteny, dtype=int).ravel()
    if ksztalt_anteny.size == 2:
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

    return np.kron(wektory_osiowe[2], np.kron(wektory_osiowe[1], wektory_osiowe[0]))


def mapuj_identyfikatory_bs(nazwa_scenariusza: str, numery_bs: list[int] | np.ndarray) -> list[int]:
    """Mapuje numery stacji bazowych (np. [3, 4, 5, 6]) na identyfikatory tx_set_id w DeepMIMO v4."""
    dm = _zaladuj_deepmimo()
    zbiory_txrx = dm.get_txrx_sets(nazwa_scenariusza)
    mapa_nazw = {s.name: s.id for s in zbiory_txrx if s.is_tx}

    rozwiazane_id = []
    for nr_bs in numery_bs:
        nazwa_tx = f'TX_{int(nr_bs)}'
        if nazwa_tx in mapa_nazw:
            rozwiazane_id.append(mapa_nazw[nazwa_tx])
        else:
            rozwiazane_id.append(int(nr_bs))
    return rozwiazane_id


def konfiguruj_i_wczytaj_scenariusz(
    scenario: str = 'o1_60',
    scenarios_folder: str = 'data/deepmimo_scenarios',
    user_row_first: int = 1000,
    user_row_last: int = 1300,
    aktywne_bs: np.ndarray | list[int] = (3, 4, 5, 6),
    liczba_sciezek: int = 5,
    wypisz_podsumowanie: bool = True,
) -> dict[str, Any]:
    """Wczytuje scenariusz DeepMIMO v4, buduje książkę kodową DFT i budżet szumu."""
    dm = _zaladuj_deepmimo()
    nazwa_scenariusza = scenario.lower()
    if os.path.exists(scenarios_folder):
        dm.config('scenarios_folder', scenarios_folder)

    aktywne_bs_arr = np.asarray(aktywne_bs, dtype=int)
    wybrane_podnosne = np.arange(0, 64, 1)

    parametry_kanalu = dm.ChannelParameters(
        num_paths=liczba_sciezek,
        freq_domain=True,
        doppler=False,
        bs_antenna={
            'shape': np.array([32, 8]),
            'spacing': 0.5,
            'radiation_pattern': 'halfwave-dipole',
        },
        ue_antenna={
            'shape': np.array([1, 1]),
            'spacing': 0.5,
            'radiation_pattern': 'halfwave-dipole',
        },
        ofdm={
            'bandwidth': 0.5 * 1e9,
            'subcarriers': 1024,
            'selected_subcarriers': wybrane_podnosne,
            'rx_filter': False,
        },
    )

    aktywne_tx_id = mapuj_identyfikatory_bs(nazwa_scenariusza, aktywne_bs_arr)
    if wypisz_podsumowanie:
        print(f'Scenariusz: {nazwa_scenariusza} | Folder: {dm.get_scenarios_dir()}')
        print(f'Aktywne BS {aktywne_bs_arr.tolist()} -> tx_set_ids: {aktywne_tx_id}')
        pprint(
            parametry_kanalu.to_dict() if hasattr(parametry_kanalu, 'to_dict') else dict(parametry_kanalu),
            sort_dicts=False,
        )

    zbior_danych = dm.load(
        nazwa_scenariusza,
        max_paths=int(parametry_kanalu.num_paths),
        tx_sets=aktywne_tx_id,
        rx_sets=[0],
    )

    indeksy_wierszy = np.arange(user_row_first - 1, user_row_last)
    indeksy_ue = zbior_danych[0].get_idxs('row', row_idxs=indeksy_wierszy)
    zbior_danych = dm.MacroDataset(zbior_danych.trim(idxs=indeksy_ue))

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

    nf_db = 5
    zysk_przetwarzania_db = 10
    pasmo_hz = float(parametry_kanalu.ofdm['bandwidth'])
    moc_szumu_db = (
        -204 + 10 * np.log10(pasmo_hz / parametry_kanalu.ofdm['subcarriers']) + nf_db - zysk_przetwarzania_db
    )
    moc_szumu = 10 ** (0.1 * moc_szumu_db)

    return {
        'zbior_danych': zbior_danych,
        'parametry_kanalu': parametry_kanalu,
        'ksztalt_anteny_bs': ksztalt_anteny_bs,
        'F': F,
        'liczba_bs': liczba_bs,
        'liczba_ue': liczba_ue,
        'liczba_ofdm': liczba_ofdm,
        'liczba_wiazek': liczba_wiazek,
        'pasmo_hz': pasmo_hz,
        'moc_szumu': moc_szumu,
    }


def wygeneruj_zbior_dlcb(
    kontekst: dict[str, Any],
    dataset_dir: str,
    seed: int = 42,
    batch_size_ue: int = 2048,
) -> tuple[str, str]:
    """Generuje i zapisuje pliki ``DLCB_input.mat`` oraz ``DLCB_output.mat``.

    Wejście ``DL_input`` zapisywane jest bez globalnej normalizacji, aby
    skalowanie odbywało się wyłącznie po podziale na zbiorze treningowym
    (``przeskaluj_po_podziale``).
    """
    os.makedirs(dataset_dir, exist_ok=True)
    sciezka_wejscia_mat = os.path.join(dataset_dir, 'DLCB_input.mat')
    sciezka_wyjscia_mat = os.path.join(dataset_dir, 'DLCB_output.mat')

    zbior_danych = kontekst['zbior_danych']
    parametry_kanalu = kontekst['parametry_kanalu']
    F = kontekst['F']
    liczba_bs = kontekst['liczba_bs']
    liczba_ue = kontekst['liczba_ue']
    liczba_ofdm = kontekst['liczba_ofdm']
    liczba_wiazek = kontekst['liczba_wiazek']
    moc_szumu = kontekst['moc_szumu']

    sygnatura_wejsciowa = np.zeros((liczba_bs, liczba_ue, liczba_ofdm), dtype=np.complex128)
    maks_przeplywnosci = np.zeros((liczba_bs, liczba_ue, liczba_wiazek), dtype=np.float64)

    F_c64 = np.ascontiguousarray(F, dtype=np.complex64)
    odchylenie_szumu = np.float32(np.sqrt(moc_szumu))
    odwrotnosc_ln2_ofdm = 1.0 / (np.log(2.0) * liczba_ofdm)
    rng = np.random.default_rng(seed)

    for bs_idx in tqdm(
        range(liczba_bs),
        desc='Generowanie danych BS',
        position=0,
        leave=True,
    ):
        ch_bs = zbior_danych[bs_idx].compute_channels(parametry_kanalu)[:, 0, :, :]

        for start in tqdm(
            range(0, liczba_ue, batch_size_ue),
            desc=f'Przetwarzanie UE (BS-{bs_idx + 1})',
            position=1,
            leave=False,
        ):
            koniec = min(start + batch_size_ue, liczba_ue)
            cur_b = koniec - start
            ch_wsad = ch_bs[start:koniec].astype(np.complex64, copy=True)

            szum = odchylenie_szumu * (
                rng.standard_normal(ch_wsad.shape, dtype=np.float32)
                + 1j * rng.standard_normal(ch_wsad.shape, dtype=np.float32)
            )
            ch_zaszumiony = ch_wsad + szum
            sygnatura_wejsciowa[bs_idx, start:koniec, :] = ch_zaszumiony[:, 0, :]

            ch_2d = np.ascontiguousarray(ch_zaszumiony.conj().transpose(0, 2, 1)).reshape(
                cur_b * liczba_ofdm, -1
            )
            wzmocnienie_bf = (ch_2d @ F_c64).reshape(cur_b, liczba_ofdm, liczba_wiazek)
            moc_bf = (
                wzmocnienie_bf.real.astype(np.float64) ** 2
                + wzmocnienie_bf.imag.astype(np.float64) ** 2
            )
            maks_przeplywnosci[bs_idx, start:koniec, :] = (
                np.sum(np.log1p(moc_bf), axis=1) * odwrotnosc_ln2_ofdm
            )

        del ch_bs
        if 'channel' in zbior_danych[bs_idx]:
            del zbior_danych[bs_idx]['channel']
        zbior_danych[bs_idx].clear_all_caches()
        gc.collect()

    sygnatura_wejsciowa = np.transpose(sygnatura_wejsciowa, axes=[1, 0, 2]).reshape((liczba_ue, -1))

    # Normalizacja wyjścia per użytkownik i per stacja bazowa (maksymalna wiązka = 1,0)
    wspolczynnik_norm = np.amax(maks_przeplywnosci, axis=2, keepdims=True)
    wspolczynnik_norm[wspolczynnik_norm == 0] = 1.0
    maks_przeplywnosci /= wspolczynnik_norm
    maks_przeplywnosci = np.transpose(maks_przeplywnosci, axes=[1, 0, 2]).reshape((liczba_ue, -1))

    savemat(sciezka_wejscia_mat, {'DL_input': sygnatura_wejsciowa})
    savemat(sciezka_wyjscia_mat, {'DL_output': maks_przeplywnosci})
    print(f'Zapisano zbiór wejściowy i wyjściowy w katalogu: {dataset_dir}')
    del sygnatura_wejsciowa, maks_przeplywnosci
    gc.collect()

    return sciezka_wejscia_mat, sciezka_wyjscia_mat
