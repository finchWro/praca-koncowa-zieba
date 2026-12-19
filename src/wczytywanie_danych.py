"""Moduł odpowiedzialny za wczytywanie, podział i skalowanie po podziale danych."""

from pathlib import Path
import re

import numpy as np


def wczytaj_parametr_config(
    nazwa: str,
    domyslna: float | int,
    sciezka_config: Path | str = "config.yaml",
) -> float | int:
    """Odczytuje prosty parametr liczbowy z pliku ``config.yaml`` bez ``PyYAML``."""
    sciezka = Path(sciezka_config)
    if not sciezka.exists():
        return domyslna
    tresc = sciezka.read_text(encoding="utf-8")
    dopasowanie = re.search(rf"{re.escape(nazwa)}\s*:\s*([0-9.]+)", tresc)
    if not dopasowanie:
        return domyslna
    wartosc_txt = dopasowanie.group(1)
    return float(wartosc_txt) if "." in wartosc_txt else int(wartosc_txt)


def podziel_roboczy_odlozony(
    liczba_probek: int,
    udzial_testowy: float = 0.2,
    ziarno: int = 42,
    sciezka_zapisu: Path | str | None = "data/processed/podzial_indeksy.npz",
) -> tuple[np.ndarray, np.ndarray]:
    """Tworzy stały, rozłączny podział na zbiór roboczy i odłożony (testowy).

    Najpierw losuje indeksy zbioru odłożonego, a pozostałe przypisuje do
    zbioru roboczego. Dzięki temu wszystkie etapy (EDA, przygotowanie cech,
    walidacja i krzywa uczenia) korzystają z dokładnie tego samego testu.
    """
    if liczba_probek < 2:
        raise ValueError("Liczba próbek musi wynosić co najmniej 2.")
    if not (0.0 < udzial_testowy < 1.0):
        raise ValueError("udzial_testowy musi należeć do przedziału (0, 1).")

    # Wyznaczenie rozmiaru zbioru odłożonego (testowego).
    # Użycie max(1, ...) gwarantuje co najmniej jedną próbkę testową przy małych zbiorach,
    # a rzutowanie int() obcina część ułamkową (zaokrąglenie w dół).
    liczba_odlozony = max(1, int(liczba_probek * udzial_testowy))

    # Inicjalizacja lokalnego generatora liczb losowych ze stałym ziarnem
    # zapewnia pełną powtarzalność podziału między uruchomieniami.
    rng = np.random.default_rng(ziarno)

    # Losowa permutacja wszystkich indeksów [0, ..., liczba_probek - 1] bez powtórzeń
    # (czysty podział losowy — bez stratyfikacji i bez grupowania przestrzennego).
    permutacja = rng.permutation(liczba_probek)

    # Rozdzielenie permutacji na dwa rozłączne zbiory: pierwsze liczba_odlozony elementów
    # trafia do zbioru testowego, a pozostałe do roboczego. Sortowanie zachowuje
    # deterministyczną kolejność indeksów i ułatwia spójne odtwarzanie wycinków tablic.
    indeksy_odlozony = np.sort(permutacja[:liczba_odlozony])
    indeksy_roboczy = np.sort(permutacja[liczba_odlozony:])

    if sciezka_zapisu is not None:
        sciezka = Path(sciezka_zapisu)
        sciezka.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            sciezka,
            indeksy_roboczy=indeksy_roboczy,
            indeksy_odlozony=indeksy_odlozony,
            liczba_probek=np.array([liczba_probek], dtype=np.int64),
            udzial_testowy=np.array([udzial_testowy], dtype=np.float64),
            ziarno=np.array([ziarno], dtype=np.int64),
        )

    return indeksy_roboczy, indeksy_odlozony


def wczytaj_podzial(
    sciezka_pliku: Path | str = "data/processed/podzial_indeksy.npz",
) -> tuple[np.ndarray, np.ndarray]:
    """Wczytuje wcześniej zapisane indeksy zbioru roboczego i odłożonego."""
    sciezka = Path(sciezka_pliku)
    if not sciezka.exists():
        raise FileNotFoundError(
            f"Brak pliku z podziałem danych: {sciezka}. "
            "Uruchom najpierw notebooks/00_pozyskanie_danych.ipynb."
        )
    dane = np.load(sciezka)
    return dane["indeksy_roboczy"], dane["indeksy_odlozony"]


def przeskaluj_po_podziale(
    X_trening: np.ndarray,
    *pozostale: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Normalizuje tablice wejściowe względem maksimum amplitudy ze zbioru treningowego.

    Parametr ``maks_amplituda`` jest wyznaczany wyłącznie na ``X_trening``,
    co eliminuje wyciek skali ze zbioru walidacyjnego lub odłożonego.
    Działa poprawnie zarówno dla surowych danych zespolonych, jak i danych
    wcześniej przeskalowanych wspólną stałą dodatnią (stała skraca się).

    Zwraca:
        Krotkę ``(X_trening_norm, *pozostale_norm, maks_amplituda)``.
    """
    maks_amplituda = float(np.amax(np.abs(X_trening)))
    if maks_amplituda == 0.0:
        raise ValueError("Maksymalna amplituda w zbiorze treningowym wynosi 0.")

    wyniki = [X_trening / maks_amplituda]
    for tablica in pozostale:
        wyniki.append(tablica / maks_amplituda)
    wyniki.append(maks_amplituda)
    return tuple(wyniki)
