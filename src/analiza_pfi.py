"""Moduł realizujący grupową analizę ważności cech metodą Permutation Feature Importance (PFI)
dla modelu lidera DLCB-2d na odłożonym zbiorze testowym.

Analizowane grupowania (odporne na współliniowość wewnątrz grupy):
1. Stacje bazowe (macierz 4 BS wejściowe × 4 modele BS wyjściowe):
   wspólna permutacja 128 cech (64 Re + 64 Im) danej stacji bazowej.
2. Pasma częstotliwościowe OFDM (8 pasm × 8 podnośnych):
   wspólna permutacja Re+Im dla danego pasma we wszystkich 4 BS.
3. Składowe sygnału zespolonego: Re(r) (256 cech) względem Im(r) (256 cech).

Wyniki zapisywane są do:
- outputs/tables/04_pfi_macierz_bs.csv
- outputs/tables/04_pfi_grupy_cech.csv
- outputs/figures/04_pfi_dlcb2d.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

KATALOG_PROJEKTU = Path(__file__).resolve().parent.parent
if str(KATALOG_PROJEKTU) not in sys.path:
    sys.path.insert(0, str(KATALOG_PROJEKTU))

from src.audyt_danych import (  # noqa: E402
    formatuj_liczbe_pl,
    formatuj_os_pl,
    wczytaj_zbior_dlcb,
    wczytaj_ziarno_losowe,
    zapisz_tabele_csv,
)
from src.skoordynowany_beamforming import zaladuj_keras  # noqa: E402
from src.wczytywanie_danych import wczytaj_podzial  # noqa: E402

NUMERY_BS = (3, 4, 5, 6)
LICZBA_BS = 4
LICZBA_PODNOSNYCH = 64
LICZBA_WIAZEK = 512
LICZBA_PASM = 8
LICZBA_POWTORZEN = 10
ROZMIAR_WSADU = 1024


def oblicz_metryki_bs(scores: np.ndarray, y_bs: np.ndarray) -> tuple[float, float]:
    """Zwraca (rate_norm_top1, top1_proc) dla pojedynczej stacji bazowej."""
    idx_pred = np.argmax(scores, axis=-1)
    idx_prawda = np.argmax(y_bs, axis=-1)
    rate_top1 = float(np.mean(y_bs[np.arange(y_bs.shape[0]), idx_pred]))
    top1_proc = 100.0 * float(np.mean(idx_pred == idx_prawda))
    return rate_top1, top1_proc


def indeksy_bs(bs_idx: int) -> np.ndarray:
    """Indeksy 128 cech (64 Re + 64 Im) dla danej stacji bazowej w wektorze X_ReIm_512."""
    re_ind = np.arange(bs_idx * LICZBA_PODNOSNYCH, (bs_idx + 1) * LICZBA_PODNOSNYCH)
    im_ind = re_ind + LICZBA_BS * LICZBA_PODNOSNYCH
    return np.concatenate([re_ind, im_ind])


def indeksy_pasma(pasmo_idx: int, liczba_pasm: int = LICZBA_PASM) -> np.ndarray:
    """Indeksy cech Re+Im danego pasma częstotliwościowego we wszystkich 4 BS."""
    szer = LICZBA_PODNOSNYCH // liczba_pasm
    start = pasmo_idx * szer
    koniec = start + szer
    indeksy = []
    for bs_idx in range(LICZBA_BS):
        baza = bs_idx * LICZBA_PODNOSNYCH
        re_ind = np.arange(baza + start, baza + koniec)
        im_ind = re_ind + LICZBA_BS * LICZBA_PODNOSNYCH
        indeksy.extend([re_ind, im_ind])
    return np.concatenate(indeksy)


def ocen_grupe_permutacji(
    modele: list,
    X_bazowe: np.ndarray,
    y_test: np.ndarray,
    bazowe_metryki: list[tuple[float, float]],
    indeksy_kolumn: np.ndarray,
    liczba_powtorzen: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Oblicza spadki (Δ rate_norm, Δ Top-1 [p.p.]) dla wszystkich 4 modeli BS.

    Wszystkie kolumny w `indeksy_kolumn` są permutowane tym samym wektorem wierszy,
    co zachowuje wewnętrzną strukturę korelacji (współliniowość) wewnątrz grupy.
    """
    n_ue = X_bazowe.shape[0]
    spadki_rate = np.zeros((liczba_powtorzen, LICZBA_BS), dtype=np.float64)
    spadki_top1 = np.zeros((liczba_powtorzen, LICZBA_BS), dtype=np.float64)

    X_perm = X_bazowe.copy()
    for p in range(liczba_powtorzen):
        perm = rng.permutation(n_ue)
        X_perm[:, indeksy_kolumn] = X_bazowe[perm][:, indeksy_kolumn]
        for bs_wyj, model in enumerate(modele):
            pred = model.predict(X_perm, batch_size=ROZMIAR_WSADU, verbose=0)
            r1, t1 = oblicz_metryki_bs(pred, y_test[:, bs_wyj, :])
            r1_baz, t1_baz = bazowe_metryki[bs_wyj]
            spadki_rate[p, bs_wyj] = r1_baz - r1
            spadki_top1[p, bs_wyj] = t1_baz - t1

    # Przywrócenie oryginalnych kolumn
    X_perm[:, indeksy_kolumn] = X_bazowe[:, indeksy_kolumn]
    return spadki_rate, spadki_top1


def utworz_wykres_pfi(
    macierz_rate: np.ndarray,
    pasma_srednia: np.ndarray,
    pasma_odch: np.ndarray,
    skladowe_etykiety: list[str],
    skladowe_srednia: np.ndarray,
    skladowe_odch: np.ndarray,
    sciezka_wyjscia: Path,
) -> None:
    """Tworzy trzyczęściowy wykres grupowego PFI (300 DPI, język polski)."""
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 10,
    })

    fig, axes = plt.subplots(
        1, 3, figsize=(15.5, 4.9),
        gridspec_kw={"width_ratios": [1.18, 1.15, 0.9]},
    )

    # Panel A: Macierz wpływu 4 BS wejściowe × 4 BS wyjściowe
    ax0 = axes[0]
    im = ax0.imshow(macierz_rate, cmap="YlOrRd", aspect="auto")
    etykiety_bs = [f"BS{nr}" for nr in NUMERY_BS]
    ax0.set_xticks(range(LICZBA_BS))
    ax0.set_xticklabels(etykiety_bs)
    ax0.set_yticks(range(LICZBA_BS))
    ax0.set_yticklabels(etykiety_bs)
    ax0.set_xlabel("Model wyjściowy (decyzja o wiązce)")
    ax0.set_ylabel("Permutowana grupa wejściowa")
    ax0.set_title("A. Wpływ stacji bazowych (Δ rate_norm)")
    ax0.grid(False)

    maks_val = float(np.max(macierz_rate))
    for i in range(LICZBA_BS):
        for j in range(LICZBA_BS):
            wart = macierz_rate[i, j]
            kolor_tekstu = "white" if wart > 0.55 * maks_val else "#1a1a1a"
            ax0.text(
                j, i, formatuj_liczbe_pl(wart, 3),
                ha="center", va="center", color=kolor_tekstu,
                fontsize=9.5, fontweight="bold" if i == j else "normal",
            )
    cbar = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_major_formatter(formatuj_os_pl(2))
    cbar.set_label("Δ rate_norm Top-1")

    # Panel B: Pasma częstotliwościowe OFDM (8 pasm × 8 podnośnych)
    ax1 = axes[1]
    etykiety_pasm = [f"{i * 8}–{i * 8 + 7}" for i in range(LICZBA_PASM)]
    x_p = np.arange(LICZBA_PASM)
    ax1.bar(
        x_p, pasma_srednia, yerr=pasma_odch,
        color="#2a6f97", alpha=0.9, capsize=3,
        error_kw={"elinewidth": 1.1, "ecolor": "#1d3557"},
    )
    ax1.set_xticks(x_p)
    ax1.set_xticklabels(etykiety_pasm, rotation=30, ha="right")
    ax1.set_xlabel("Pasmo podnośnych OFDM (indeksy)")
    ax1.set_ylabel("Średni spadek Δ rate_norm Top-1")
    ax1.set_title("B. Wpływ pasm częstotliwościowych")
    ax1.yaxis.set_major_formatter(formatuj_os_pl(3))
    ax1.grid(axis="y", alpha=0.25)
    ax1.grid(axis="x", visible=False)
    for i, val in enumerate(pasma_srednia):
        ax1.text(
            i, val + pasma_odch[i] + max(pasma_srednia) * 0.03,
            formatuj_liczbe_pl(val, 3),
            ha="center", va="bottom", fontsize=7.5,
        )
    ax1.set_ylim(0, float(np.max(pasma_srednia + pasma_odch)) * 1.2)

    # Panel C: Składowe sygnału zespolonego Re(r) vs Im(r) vs Re+Im
    ax2 = axes[2]
    x_s = np.arange(len(skladowe_etykiety))
    kolory_s = ["#457b9d", "#e76f51", "#264653"]
    ax2.bar(
        x_s, skladowe_srednia, yerr=skladowe_odch,
        color=kolory_s[: len(skladowe_etykiety)], alpha=0.92, capsize=3, width=0.58,
        error_kw={"elinewidth": 1.1, "ecolor": "#1a1a1a"},
    )
    ax2.set_xticks(x_s)
    ax2.set_xticklabels(skladowe_etykiety)
    ax2.set_xlabel("Permutowana składowa wejścia")
    ax2.set_ylabel("Średni spadek Δ rate_norm Top-1")
    ax2.set_title("C. Wkład części Re(r) i Im(r)")
    ax2.yaxis.set_major_formatter(formatuj_os_pl(2))
    ax2.grid(axis="y", alpha=0.25)
    ax2.grid(axis="x", visible=False)
    for i, val in enumerate(skladowe_srednia):
        ax2.text(
            i, val + skladowe_odch[i] + max(skladowe_srednia) * 0.025,
            formatuj_liczbe_pl(val, 3),
            ha="center", va="bottom", fontsize=8.5,
        )
    ax2.set_ylim(0, float(np.max(skladowe_srednia + skladowe_odch)) * 1.18)

    fig.suptitle(
        f"Grupowa ważność cech (PFI) dla modelu DLCB-2d — zbiór odłożony (N = 10 896 UE, {LICZBA_POWTORZEN} powtórzeń)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(sciezka_wyjscia, dpi=300, bbox_inches="tight")
    plt.close(fig)


def uruchom_pfi() -> None:
    """Uruchamia pełną analizę grupowego PFI i zapisuje tabele oraz wykres."""
    t_start = time.perf_counter()
    keras, _, _, _, _ = zaladuj_keras()

    ziarno = wczytaj_ziarno_losowe(KATALOG_PROJEKTU / "config.yaml")
    rng = np.random.default_rng(ziarno)

    katalog_danych = KATALOG_PROJEKTU / "data" / "processed" / "dlcb_dataset"
    sciezka_podzialu = KATALOG_PROJEKTU / "data" / "processed" / "podzial_indeksy.npz"
    katalog_modeli = KATALOG_PROJEKTU / "outputs" / "models" / "dlcb_pb1_pb2"
    sciezka_metadane = katalog_modeli / "metadane_skali.json"
    katalog_tabel = KATALOG_PROJEKTU / "outputs" / "tables"
    katalog_wykresow = KATALOG_PROJEKTU / "outputs" / "figures"
    katalog_tabel.mkdir(parents=True, exist_ok=True)
    katalog_wykresow.mkdir(parents=True, exist_ok=True)

    metadane = json.loads(sciezka_metadane.read_text(encoding="utf-8"))
    maks_amplituda_tr = float(metadane["maks_amplituda_tr"])

    X_cale, y_cale = wczytaj_zbior_dlcb(
        katalog_danych=katalog_danych,
        liczba_bs=LICZBA_BS,
        liczba_podnosnych=LICZBA_PODNOSNYCH,
        liczba_wiazek=LICZBA_WIAZEK,
    )
    _, indeksy_odlozony = wczytaj_podzial(sciezka_podzialu)

    X_test_norm = X_cale[indeksy_odlozony] / maks_amplituda_tr
    y_test = y_cale[indeksy_odlozony].astype(np.float32)
    del X_cale, y_cale

    n_test = X_test_norm.shape[0]
    re = np.real(X_test_norm).astype(np.float32).reshape((n_test, -1))
    im = np.imag(X_test_norm).astype(np.float32).reshape((n_test, -1))
    X_test_reim = np.concatenate([re, im], axis=1)

    modele = [
        keras.models.load_model(katalog_modeli / f"DLCB-2d_BS{nr}.keras")
        for nr in NUMERY_BS
    ]

    # Metryki bazowe (bez permutacji)
    bazowe_metryki = []
    for bs_idx, model in enumerate(modele):
        pred = model.predict(X_test_reim, batch_size=ROZMIAR_WSADU, verbose=0)
        bazowe_metryki.append(oblicz_metryki_bs(pred, y_test[:, bs_idx, :]))

    baz_r1 = float(np.mean([m[0] for m in bazowe_metryki]))
    baz_t1 = float(np.mean([m[1] for m in bazowe_metryki]))
    print(f"Wynik bazowy DLCB-2d (N={n_test} UE): rate_norm@1={baz_r1:.4f}, Top-1={baz_t1:.2f}%")

    # 1) Macierz 4 BS wejściowe × 4 BS wyjściowe
    macierz_rate = np.zeros((LICZBA_BS, LICZBA_BS), dtype=np.float64)
    macierz_rate_std = np.zeros((LICZBA_BS, LICZBA_BS), dtype=np.float64)
    macierz_top1 = np.zeros((LICZBA_BS, LICZBA_BS), dtype=np.float64)
    macierz_top1_std = np.zeros((LICZBA_BS, LICZBA_BS), dtype=np.float64)

    wiersze_bs = []
    for bs_wej in range(LICZBA_BS):
        ind_kol = indeksy_bs(bs_wej)
        sr, st = ocen_grupe_permutacji(
            modele, X_test_reim, y_test, bazowe_metryki, ind_kol, LICZBA_POWTORZEN, rng
        )
        macierz_rate[bs_wej] = sr.mean(axis=0)
        macierz_rate_std[bs_wej] = sr.std(axis=0)
        macierz_top1[bs_wej] = st.mean(axis=0)
        macierz_top1_std[bs_wej] = st.std(axis=0)
        for bs_wyj in range(LICZBA_BS):
            wiersze_bs.append({
                "bs_wejściowa": f"BS{NUMERY_BS[bs_wej]}",
                "bs_wyjściowa": f"BS{NUMERY_BS[bs_wyj]}",
                "delta_rate_norm": round(float(macierz_rate[bs_wej, bs_wyj]), 5),
                "delta_rate_norm_std": round(float(macierz_rate_std[bs_wej, bs_wyj]), 5),
                "delta_top1_pp": round(float(macierz_top1[bs_wej, bs_wyj]), 3),
                "delta_top1_pp_std": round(float(macierz_top1_std[bs_wej, bs_wyj]), 3),
            })

    # 2) Pasma częstotliwościowe OFDM (8 pasm × 8 podnośnych)
    wiersze_grupy = []
    pasma_srednia = np.zeros(LICZBA_PASM, dtype=np.float64)
    pasma_odch = np.zeros(LICZBA_PASM, dtype=np.float64)

    for pasmo_idx in range(LICZBA_PASM):
        ind_kol = indeksy_pasma(pasmo_idx)
        sr, st = ocen_grupe_permutacji(
            modele, X_test_reim, y_test, bazowe_metryki, ind_kol, LICZBA_POWTORZEN, rng
        )
        # Średnia po 4 BS dla każdego powtórzenia -> następnie mean/std po powtórzeniach
        sr_po_powt = sr.mean(axis=1)
        st_po_powt = st.mean(axis=1)
        pasma_srednia[pasmo_idx] = sr_po_powt.mean()
        pasma_odch[pasmo_idx] = sr_po_powt.std()
        wiersze_grupy.append({
            "typ_grupy": "Pasmo OFDM",
            "grupa": f"Podnośne {pasmo_idx * 8}–{pasmo_idx * 8 + 7}",
            "liczba_cech": int(ind_kol.size),
            "delta_rate_norm": round(float(sr_po_powt.mean()), 5),
            "delta_rate_norm_std": round(float(sr_po_powt.std()), 5),
            "delta_top1_pp": round(float(st_po_powt.mean()), 3),
            "delta_top1_pp_std": round(float(st_po_powt.std()), 3),
        })

    # 3) Składowe sygnału zespolonego: Re(r), Im(r), Re(r)+Im(r)
    konfig_skladowych = [
        ("Re(r)", np.arange(0, LICZBA_BS * LICZBA_PODNOSNYCH)),
        ("Im(r)", np.arange(LICZBA_BS * LICZBA_PODNOSNYCH, 2 * LICZBA_BS * LICZBA_PODNOSNYCH)),
        ("Re(r)+Im(r)", np.arange(0, 2 * LICZBA_BS * LICZBA_PODNOSNYCH)),
    ]
    skladowe_etykiety = []
    skladowe_srednia = np.zeros(len(konfig_skladowych), dtype=np.float64)
    skladowe_odch = np.zeros(len(konfig_skladowych), dtype=np.float64)

    for idx, (nazwa, ind_kol) in enumerate(konfig_skladowych):
        sr, st = ocen_grupe_permutacji(
            modele, X_test_reim, y_test, bazowe_metryki, ind_kol, LICZBA_POWTORZEN, rng
        )
        sr_po_powt = sr.mean(axis=1)
        st_po_powt = st.mean(axis=1)
        skladowe_etykiety.append(nazwa)
        skladowe_srednia[idx] = sr_po_powt.mean()
        skladowe_odch[idx] = sr_po_powt.std()
        wiersze_grupy.append({
            "typ_grupy": "Składowa sygnału",
            "grupa": nazwa,
            "liczba_cech": int(ind_kol.size),
            "delta_rate_norm": round(float(sr_po_powt.mean()), 5),
            "delta_rate_norm_std": round(float(sr_po_powt.std()), 5),
            "delta_top1_pp": round(float(st_po_powt.mean()), 3),
            "delta_top1_pp_std": round(float(st_po_powt.std()), 3),
        })

    # Zapis tabel CSV
    sciezka_bs = katalog_tabel / "04_pfi_macierz_bs.csv"
    sciezka_grupy = katalog_tabel / "04_pfi_grupy_cech.csv"
    zapisz_tabele_csv(wiersze_bs, sciezka_bs)
    zapisz_tabele_csv(wiersze_grupy, sciezka_grupy)

    # Zapis wykresu PNG
    sciezka_wykresu = katalog_wykresow / "04_pfi_dlcb2d.png"
    utworz_wykres_pfi(
        macierz_rate=macierz_rate,
        pasma_srednia=pasma_srednia,
        pasma_odch=pasma_odch,
        skladowe_etykiety=skladowe_etykiety,
        skladowe_srednia=skladowe_srednia,
        skladowe_odch=skladowe_odch,
        sciezka_wyjscia=sciezka_wykresu,
    )

    czas = time.perf_counter() - t_start
    print(f"\nZakończono PFI w {czas:.1f} s.")
    print(f"Zapisano tabele: {sciezka_bs}, {sciezka_grupy}")
    print(f"Zapisano wykres: {sciezka_wykresu}\n")

    print("=== Macierz wpływu stacji bazowych (Δ rate_norm Top-1) ===")
    naglowek = "wej \\ wyj | " + " | ".join(f"BS{nr:>5d}" for nr in NUMERY_BS)
    print(naglowek)
    print("-" * len(naglowek))
    for i, nr in enumerate(NUMERY_BS):
        vals = " | ".join(f"{macierz_rate[i, j]:7.4f}" for j in range(LICZBA_BS))
        print(f"   BS{nr:<4d} | {vals}")

    print("\n=== Macierz wpływu stacji bazowych (Δ Top-1 [p.p.]) ===")
    print(naglowek)
    print("-" * len(naglowek))
    for i, nr in enumerate(NUMERY_BS):
        vals = " | ".join(f"{macierz_top1[i, j]:7.2f}" for j in range(LICZBA_BS))
        print(f"   BS{nr:<4d} | {vals}")

    print("\n=== Grupy cech (pasma OFDM oraz składowe Re/Im) ===")
    for w in wiersze_grupy:
        print(
            f"{w['typ_grupy']:<18s} | {w['grupa']:<16s} | n={w['liczba_cech']:3d} | "
            f"Δr@1={w['delta_rate_norm']:.5f} (±{w['delta_rate_norm_std']:.5f}) | "
            f"ΔTop-1={w['delta_top1_pp']:.3f} (±{w['delta_top1_pp_std']:.3f}) p.p."
        )


if __name__ == "__main__":
    uruchom_pfi()
