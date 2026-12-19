"""Moduł audytu, profilowania i walidacji zbioru danych DLCB (DeepMIMO v4).

Zawiera funkcje wielokrotnego użytku wzorowane na podejściu z notatnika
audytu danych (profil, reguły jakości, karta zbioru), dostosowane do
zespolonych macierzy kanałowych ``DLCB_input.mat`` oraz macierzy
efektywności spektralnych ``DLCB_output.mat``.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
import re
from typing import Any

import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy.io import loadmat


def wczytaj_ziarno_losowe(sciezka_config: Path | str = "config.yaml") -> int:
    """Odczytuje wartość ``ziarno_losowe`` z pliku ``config.yaml``.

    Działa także bez zainstalowanej biblioteki ``PyYAML`` dzięki prostemu
    parserowi wyrażeniem regularnym.
    """
    sciezka = Path(sciezka_config)
    if not sciezka.exists():
        return 42
    tresc = sciezka.read_text(encoding="utf-8")
    dopasowanie = re.search(r"ziarno_losowe\s*:\s*(\d+)", tresc)
    if dopasowanie:
        return int(dopasowanie.group(1))
    return 42


def formatuj_liczbe_pl(wartosc: float, miejsca: int = 2) -> str:
    """Formatuje liczbę zgodnie z polskim standardem (przecinek i spacja)."""
    if not np.isfinite(wartosc):
        return "brak"
    tekst = f"{wartosc:,.{miejsca}f}"
    return tekst.replace(",", " ").replace(".", ",")


def formatuj_os_pl(miejsca: int = 2) -> FuncFormatter:
    """Zwraca formater osi Matplotlib z polskim przecinkiem i spacją tysięcy."""
    def _fmt(wartosc: float, _pos: int) -> str:
        return formatuj_liczbe_pl(wartosc, miejsca=miejsca)
    return FuncFormatter(_fmt)


def wczytaj_zbior_dlcb(
    katalog_danych: Path | str = "data/processed/dlcb_dataset",
    liczba_bs: int = 4,
    liczba_podnosnych: int = 64,
    liczba_wiazek: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Wczytuje macierze ``DL_input`` i ``DL_output`` z plików ``.mat``.

    Zwraca:
        Krotka ``(X, y)`` o kształtach:
        - ``X``: ``(liczba_ue, liczba_bs, liczba_podnosnych)`` (liczby zespolone),
        - ``y``: ``(liczba_ue, liczba_bs, liczba_wiazek)`` (liczby rzeczywiste).
    """
    katalog = Path(katalog_danych)
    sciezka_x = katalog / "DLCB_input.mat"
    sciezka_y = katalog / "DLCB_output.mat"

    if not sciezka_x.exists():
        raise FileNotFoundError(f"Brak pliku wejściowego: {sciezka_x}")
    if not sciezka_y.exists():
        raise FileNotFoundError(f"Brak pliku wyjściowego: {sciezka_y}")

    x_surowe = loadmat(sciezka_x)["DL_input"]
    y_surowe = loadmat(sciezka_y)["DL_output"]

    if x_surowe.shape[1] != liczba_bs * liczba_podnosnych:
        raise ValueError(
            f"Nieoczekiwana liczba kolumn X: {x_surowe.shape[1]} "
            f"(oczekiwano {liczba_bs * liczba_podnosnych})."
        )
    if y_surowe.shape[1] != liczba_bs * liczba_wiazek:
        raise ValueError(
            f"Nieoczekiwana liczba kolumn y: {y_surowe.shape[1]} "
            f"(oczekiwano {liczba_bs * liczba_wiazek})."
        )

    liczba_ue = x_surowe.shape[0]
    X = x_surowe.reshape((liczba_ue, liczba_bs, liczba_podnosnych))
    y = y_surowe.reshape((liczba_ue, liczba_bs, liczba_wiazek))
    return X, y


def _statystyki_tablicy(nazwa: str, tablica: np.ndarray) -> dict[str, Any]:
    """Oblicza zwięzły profil statystyczny dla tablicy jednowymiarowej."""
    dane = np.asarray(tablica).ravel()
    liczba_elem = int(dane.size)
    liczba_nan = int(np.isnan(dane).sum())
    liczba_inf = int(np.isinf(dane).sum())
    maska_skonczone = np.isfinite(dane)
    skonczone = dane[maska_skonczone]
    liczba_zer = int(np.sum(skonczone == 0.0))

    if skonczone.size == 0:
        return {
            "grupa": nazwa,
            "typ": str(dane.dtype),
            "liczba_elementow": liczba_elem,
            "braki_nan": liczba_nan,
            "braki_inf": liczba_inf,
            "zera": liczba_zer,
            "braki_proc": 100.0,
            "min": np.nan,
            "p01": np.nan,
            "q1": np.nan,
            "mediana": np.nan,
            "q3": np.nan,
            "p99": np.nan,
            "max": np.nan,
            "srednia": np.nan,
            "odch_std": np.nan,
            "outliery_iqr_proc": np.nan,
        }

    p01, q1, mediana, q3, p99 = np.percentile(skonczone, [1, 25, 50, 75, 99])
    iqr = q3 - q1
    dolna_granica = q1 - 1.5 * iqr
    gorna_granica = q3 + 1.5 * iqr
    udzial_outlierow = 100.0 * np.mean(
        (skonczone < dolna_granica) | (skonczone > gorna_granica)
    )

    return {
        "grupa": nazwa,
        "typ": str(dane.dtype),
        "liczba_elementow": liczba_elem,
        "braki_nan": liczba_nan,
        "braki_inf": liczba_inf,
        "zera": liczba_zer,
        "braki_proc": 100.0 * (liczba_nan + liczba_inf) / liczba_elem,
        "min": float(np.min(skonczone)),
        "p01": float(p01),
        "q1": float(q1),
        "mediana": float(mediana),
        "q3": float(q3),
        "p99": float(p99),
        "max": float(np.max(skonczone)),
        "srednia": float(np.mean(skonczone)),
        "odch_std": float(np.std(skonczone)),
        "outliery_iqr_proc": float(udzial_outlierow),
    }


def profil_dlcb(
    X: np.ndarray,
    y: np.ndarray,
    numery_bs: tuple[int, ...] = (3, 4, 5, 6),
) -> list[dict[str, Any]]:
    """Buduje pogrupowany profil statystyczny dla wejścia ``X`` i wyjścia ``y``.

    Zamiast wypisywać oddzielny wiersz dla każdej z 256 podnośnych zespolonych
    i 2 048 wiązek, grupuje dane według stacji bazowej (BS) i znaczenia
    fizycznego: ``Re(r)``, ``Im(r)``, amplituda ``|r|`` oraz znormalizowana
    efektywność spektralna ``rate_norm``.
    """
    wiersze: list[dict[str, Any]] = []
    for idx, nr_bs in enumerate(numery_bs):
        xb = X[:, idx, :]
        yb = y[:, idx, :]
        wiersze.append(_statystyki_tablicy(f"BS{nr_bs}_Re_r", np.real(xb)))
        wiersze.append(_statystyki_tablicy(f"BS{nr_bs}_Im_r", np.imag(xb)))
        wiersze.append(_statystyki_tablicy(f"BS{nr_bs}_amplituda", np.abs(xb)))
        wiersze.append(_statystyki_tablicy(f"BS{nr_bs}_rate_norm", yb))
    return wiersze


def podsumuj_wiazki_dlcb(
    y: np.ndarray,
    numery_bs: tuple[int, ...] = (3, 4, 5, 6),
) -> list[dict[str, Any]]:
    """Analizuje rozkład optymalnych wiązek DFT oraz trudność klasyfikacji.

    Dla każdej stacji bazowej wyznacza liczbę aktywnych wiązek (spośród 512),
    udział najczęstszej wiązki (top-1) oraz pięciu najczęstszych (top-5),
    entropię Shannona i medianę marginesu ``top-1 - top-2``.
    """
    liczba_ue, _, liczba_wiazek = y.shape
    wiersze: list[dict[str, Any]] = []

    for idx, nr_bs in enumerate(numery_bs):
        yb = y[:, idx, :]
        optymalne = np.argmax(yb, axis=1)
        unikalne, zliczenia = np.unique(optymalne, return_counts=True)
        kolejnosc = np.argsort(zliczenia)[::-1]
        zliczenia_posort = zliczenia[kolejnosc]
        p = zliczenia_posort / liczba_ue

        # Entropia Shannona (bity) oraz entropia znormalizowana względem log2(512)
        entropia = float(-np.sum(p * np.log2(np.clip(p, 1e-12, 1.0))))
        entropia_norm = entropia / float(np.log2(liczba_wiazek))

        # Margines między najlepszą a drugą najlepszą wiązką (miara ostrości wyboru)
        dwa_najlepsze = np.partition(yb, -2, axis=1)[:, -2:]
        margines = dwa_najlepsze[:, 1] - dwa_najlepsze[:, 0]

        wiersze.append({
            "stacja_bs": f"BS {nr_bs}",
            "aktywne_wiazki": int(unikalne.size),
            "aktywne_wiazki_proc": 100.0 * unikalne.size / liczba_wiazek,
            "najczestsza_wiazka_id": int(unikalne[kolejnosc[0]]),
            "udzial_top1_proc": 100.0 * float(p[0]),
            "udzial_top5_proc": 100.0 * float(np.sum(p[:5])),
            "entropia_bity": entropia,
            "entropia_norm": entropia_norm,
            "margines_top1_top2_med": float(np.median(margines)),
            "margines_top1_top2_p10": float(np.percentile(margines, 10)),
        })
    return wiersze


def sprawdz_reguly_dlcb(
    X: np.ndarray,
    y: np.ndarray,
    numery_bs: tuple[int, ...] = (3, 4, 5, 6),
) -> list[dict[str, Any]]:
    """Sprawdza reguły poprawności i spójności danych DLCB.

    Odpowiednik ``sprawdz_reguly()`` z notatnika audytu danych, dopasowany do
    macierzy kanałowych i książki kodowej DFT.
    """
    liczba_ue = X.shape[0]
    x_2d = X.reshape((liczba_ue, -1))
    amp = np.abs(x_2d)

    # Sprawdzenie duplikatów sygnatur wejściowych po części rzeczywistej i urojonej
    x_rzeczywiste = np.hstack([np.real(x_2d), np.imag(x_2d)])
    _, unikalne_liczniki = np.unique(x_rzeczywiste, axis=0, return_counts=True)
    nadmiarowe_duplikaty = int(np.sum(unikalne_liczniki - 1))

    # Reguły na poziomie obserwacji (użytkownika UE)
    reguly_maski: list[tuple[str, int]] = [
        ("X: wszystkie wartości skończone (brak NaN/Inf)", int(np.sum(~np.all(np.isfinite(x_2d), axis=1)))),
        ("y: wszystkie wartości skończone (brak NaN/Inf)", int(np.sum(~np.all(np.isfinite(y.reshape(liczba_ue, -1)), axis=1)))),
        ("X: amplituda |r| w przedziale [0, 1]", int(np.sum(~np.all((amp >= 0.0) & (amp <= 1.0 + 1e-12), axis=1)))),
        ("y: wartości rate_norm w przedziale [0, 1]", int(np.sum(~np.all((y >= 0.0) & (y <= 1.0 + 1e-12), axis=(1, 2))))),
        ("y: brak wierszy całkowicie zerowych", int(np.sum(np.any(np.all(y == 0.0, axis=2), axis=1)))),
        ("y: maksimum per UE i per BS równe 1,0", int(np.sum(~np.all(np.isclose(np.max(y, axis=2), 1.0, atol=1e-9), axis=1)))),
        ("X: brak zduplikowanych wektorów wejściowych", nadmiarowe_duplikaty),
    ]

    for idx, nr_bs in enumerate(numery_bs):
        brak_sygnalu = int(np.sum(np.all(X[:, idx, :] == 0.0, axis=1)))
        reguly_maski.append(
            (f"BS {nr_bs}: brak całkowicie zerowych kanałów (X == 0)", brak_sygnalu)
        )

    raport = []
    for opis, naruszenia in reguly_maski:
        raport.append({
            "regula": opis,
            "naruszenia": naruszenia,
            "procent": 100.0 * naruszenia / liczba_ue,
            "status": "OK" if naruszenia == 0 else "UWAGA",
        })
    return raport


def zapisz_tabele_csv(wiersze: list[dict[str, Any]], sciezka_csv: Path | str) -> Path:
    """Zapisuje listę słowników jako plik CSV (UTF-8) w ``outputs/tables/``."""
    sciezka = Path(sciezka_csv)
    sciezka.parent.mkdir(parents=True, exist_ok=True)
    if not wiersze:
        raise ValueError("Brak danych do zapisania w pliku CSV.")
    kolumny = list(wiersze[0].keys())
    with sciezka.open("w", encoding="utf-8", newline="") as plik:
        pisarz = csv.DictWriter(plik, fieldnames=kolumny)
        pisarz.writeheader()
        pisarz.writerows(wiersze)
    return sciezka


def karta_zbioru_dlcb(
    X: np.ndarray,
    y: np.ndarray,
    raport_regul: list[dict[str, Any]],
    podsumowanie_wiazek: list[dict[str, Any]],
    sciezka_zapisu: Path | str | None = None,
) -> str:
    """Generuje szkielet karty zbioru danych w formacie Markdown."""
    liczba_ue, liczba_bs, liczba_podnosnych = X.shape
    liczba_wiazek = y.shape[2]
    nan_x = int(np.isnan(X).sum())
    inf_x = int(np.isinf(X).sum())
    nan_y = int(np.isnan(y).sum())
    inf_y = int(np.isinf(y).sum())
    liczba_problemow = sum(1 for r in raport_regul if r["naruszenia"] > 0)

    linie_wiazek = "\n".join(
        f"| {w['stacja_bs']} | {w['aktywne_wiazki']} / {liczba_wiazek} "
        f"({formatuj_liczbe_pl(w['aktywne_wiazki_proc'], 1)}%) | "
        f"{w['najczestsza_wiazka_id']} ({formatuj_liczbe_pl(w['udzial_top1_proc'], 1)}%) | "
        f"{formatuj_liczbe_pl(w['entropia_bity'], 2)} | "
        f"{formatuj_liczbe_pl(w['margines_top1_top2_med'], 4)} |"
        for w in podsumowanie_wiazek
    )

    tresc = f"""# Karta zbioru danych: DLCB (DeepMIMO v4, scenariusz `o1_60`)

| Pole | Wartość |
| :--- | :--- |
| Data wygenerowania raportu | {date.today().strftime('%d.%m.%Y')} |
| Źródło | DeepMIMO v4 (`o1_60`, Remcom Wireless InSite) |
| Liczba obserwacji (użytkowników UE) | {formatuj_liczbe_pl(liczba_ue, 0)} |
| Wymiar wejścia `X` | {liczba_bs} BS × {liczba_podnosnych} podnośnych ({liczba_bs * liczba_podnosnych} zespolonych = {2 * liczba_bs * liczba_podnosnych} składowych Re/Im) |
| Wymiar wyjścia `y` | {liczba_bs} BS × {liczba_wiazek} wiązek DFT ({liczba_bs * liczba_wiazek} wartości rzeczywistych) |
| Typ danych `X` / `y` | `{X.dtype}` / `{y.dtype}` |
| Braki `NaN` / `±Inf` w `X` | {nan_x} / {inf_x} |
| Braki `NaN` / `±Inf` w `y` | {nan_y} / {inf_y} |
| Reguły jakości z naruszeniami | {liczba_problemow} / {len(raport_regul)} |

## Podsumowanie aktywności wiązek DFT

| Stacja bazowa | Aktywne wiązki | Najczęstsza wiązka (udział) | Entropia [bit] | Mediana marginesu top-1 − top-2 |
| :--- | :---: | :---: | :---: | :---: |
{linie_wiazek}

## Kluczowe obserwacje do sekcji 2.3 i 2.4 pracy
- Brak wartości `NaN`, `±Inf` oraz całkowicie zablokowanych kanałów świadczy o pełnej kompletności wygenerowanej siatki użytkowników.
- Znaczna część książki kodowej DFT (512 wiązek) nie jest nigdy optymalna w analizowanym wycinku kanionu miejskiego — oznacza to silne niezbalansowanie klas w zadaniu klasyfikacji indeksu wiązki.
- Wyniki pochodzą z deterministycznego ray-tracingu, więc brak anomalii technicznych nie oznacza braku ograniczeń modelu propagacyjnego.
"""

    if sciezka_zapisu is not None:
        sciezka = Path(sciezka_zapisu)
        sciezka.parent.mkdir(parents=True, exist_ok=True)
        sciezka.write_text(tresc, encoding="utf-8")
    return tresc
