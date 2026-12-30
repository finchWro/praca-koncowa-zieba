"""Moduł weryfikacji wdrożeniowej PB3 (eksport ONNX, audyt zgodności z TensorRT
oraz benchmark inferencji Keras vs ONNX Runtime na CPU).

Analizowane modele reprezentatywne:
- DLCB-1  (referencja PB1, 4 niezależne sieci MLP, wejście Re(r), 256 cech),
- DLCB-2d (lider jakości PB2, 4 niezależne sieci MLP, wejście Re+Im, 512 cech),
- DLCB-4  (kandydat wdrożeniowy, 1 wspólna sieć MLP, 5×256, wyjście 2048),
- DLCB-4s (minimalny kandydat wdrożeniowy, 1 wspólna sieć MLP, 2×256, wyjście 2048).

Wyniki zapisywane są do:
- outputs/models/onnx/*.onnx
- outputs/tables/04_pb3_zgodnosc_onnx.csv
- outputs/tables/04_pb3_benchmark_inferencji.csv
- outputs/figures/04_pb3_porownanie_inferencji.png
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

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
LICZBA_WIAZEK = 512
OPSET_ONNX = 17
# Natywnie wspierane operatory NVIDIA TensorRT (podzbiór używany przez eksport)
OPERATORY_TENSORRT = {"Gemm", "Relu", "MatMul", "Add"}

LICZBA_ROZGRZEWKA_B1 = 20
LICZBA_POWTORZEN_B1 = 200
LICZBA_ROZGRZEWKA_B1000 = 5
LICZBA_POWTORZEN_B1000 = 20
ROZMIAR_WSADU_DUZY = 1000
BUDZET_SLOTU_60GHZ_MS = 0.125  # Δf = 120 kHz -> długość slotu 5G NR = 0,125 ms

KONFIGURACJA_MODELI = [
    {
        "nazwa": "DLCB-1",
        "opis": "MLP 4×BS (PB1)",
        "pliki": [f"DLCB-1_BS{nr}.keras" for nr in NUMERY_BS],
        "wejscie": "Re_256",
        "wspolny": False,
    },
    {
        "nazwa": "DLCB-2d",
        "opis": "MLP 4×BS (PB2)",
        "pliki": [f"DLCB-2d_BS{nr}.keras" for nr in NUMERY_BS],
        "wejscie": "ReIm_512",
        "wspolny": False,
    },
    {
        "nazwa": "DLCB-4",
        "opis": "MLP 1×wsp. (PB2)",
        "pliki": ["DLCB-4_wspolny.keras"],
        "wejscie": "ReIm_512",
        "wspolny": True,
    },
    {
        "nazwa": "DLCB-4s",
        "opis": "MLP 1×wsp. (PB2)",
        "pliki": ["DLCB-4s_wspolny.keras"],
        "wejscie": "ReIm_512",
        "wspolny": True,
    },
]


def eksportuj_sequential_do_onnx(model_keras, sciezka_onnx: Path, nazwa_grafu: str) -> dict:
    """Eksportuje sieć Keras Sequential (Dense + opcjonalny Dropout) do grafu ONNX.

    Używa standardowych operatorów `Gemm` (`transB=1`) i `Relu` (opset 17)
    z dynamiczną osią wsadu `batch`, dzięki czemu graf jest minimalny,
    deterministyczny i w 100% natywnie wspierany przez NVIDIA TensorRT.
    """
    wezly = []
    inicjalizatory = []
    flops_1ue = 0
    liczba_parametrow = 0

    dim_wej = int(model_keras.input_shape[-1])
    dim_wyj = int(model_keras.output_shape[-1])
    poprzedni_tensor = "input"
    licznik_dense = 0

    warstwy_dense = [w for w in model_keras.layers if w.__class__.__name__ == "Dense"]
    for w in model_keras.layers:
        typ = w.__class__.__name__
        if typ == "Dropout":
            # Dropout jest operacją tożsamościową podczas inferencji.
            continue
        if typ != "Dense":
            raise ValueError(f"Nieobsługiwana warstwa podczas eksportu ONNX: {typ}")

        cfg = w.get_config()
        aktywacja = cfg.get("activation")
        wagi, bias = w.get_weights()
        wagi = np.asarray(wagi, dtype=np.float32)  # kształt: (in, out)
        bias = np.asarray(bias, dtype=np.float32)  # kształt: (out,)
        wagi_t = np.ascontiguousarray(wagi.T)      # kształt dla Gemm transB=1: (out, in)

        liczba_parametrow += int(wagi.size + bias.size)
        flops_1ue += int(2 * wagi.shape[0] * wagi.shape[1])

        licznik_dense += 1
        nazwa_w = f"W_{licznik_dense}"
        nazwa_b = f"B_{licznik_dense}"
        inicjalizatory.append(numpy_helper.from_array(wagi_t, name=nazwa_w))
        inicjalizatory.append(numpy_helper.from_array(bias, name=nazwa_b))

        czy_ostatnia = licznik_dense == len(warstwy_dense)
        ma_relu = aktywacja == "relu"
        if aktywacja not in ("relu", "linear", None):
            raise ValueError(f"Nieobsługiwana aktywacja w warstwie Dense: {aktywacja}")

        wyjscie_gemm = "output" if (czy_ostatnia and not ma_relu) else f"gemm_{licznik_dense}"
        wezly.append(
            helper.make_node(
                "Gemm",
                inputs=[poprzedni_tensor, nazwa_w, nazwa_b],
                outputs=[wyjscie_gemm],
                name=f"Gemm_{licznik_dense}",
                alpha=1.0,
                beta=1.0,
                transB=1,
            )
        )
        poprzedni_tensor = wyjscie_gemm

        if ma_relu:
            wyjscie_relu = "output" if czy_ostatnia else f"relu_{licznik_dense}"
            wezly.append(
                helper.make_node(
                    "Relu",
                    inputs=[poprzedni_tensor],
                    outputs=[wyjscie_relu],
                    name=f"Relu_{licznik_dense}",
                )
            )
            poprzedni_tensor = wyjscie_relu
            flops_1ue += int(wagi.shape[1])

    wejscie_vi = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", dim_wej])
    wyjscie_vi = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", dim_wyj])

    graf = helper.make_graph(
        nodes=wezly,
        name=nazwa_grafu,
        inputs=[wejscie_vi],
        outputs=[wyjscie_vi],
        initializer=inicjalizatory,
    )
    model_onnx = helper.make_model(
        graf,
        producer_name="praca-koncowa-zieba-pb3",
        opset_imports=[helper.make_opsetid("", OPSET_ONNX)],
    )
    model_onnx.ir_version = 9
    onnx.checker.check_model(model_onnx)
    sciezka_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model_onnx, str(sciezka_onnx))

    operatory = sorted({n.op_type for n in model_onnx.graph.node})
    return {
        "liczba_parametrow": liczba_parametrow,
        "flops_1ue": flops_1ue,
        "operatory": operatory,
        "liczba_wezlow": len(model_onnx.graph.node),
    }


def oblicz_metryki_zestaw(pred_4bs: np.ndarray, y_test: np.ndarray) -> tuple[float, float]:
    """Oblicza średnie (rate_norm_top1, top1_proc) po 4 BS i wszystkich UE."""
    idx_pred = np.argmax(pred_4bs, axis=-1)
    idx_prawda = np.argmax(y_test, axis=-1)
    n_ue, n_bs, _ = y_test.shape
    wybrane_rate = np.take_along_axis(y_test, idx_pred[..., None], axis=-1).squeeze(-1)
    rate_top1 = float(np.mean(wybrane_rate))
    top1_proc = 100.0 * float(np.mean(idx_pred == idx_prawda))
    return rate_top1, top1_proc


def zmierz_keras(modele: list, X_probka: np.ndarray, rozgrzewka: int, powtorzenia: int) -> list[float]:
    """Mierzy czas inferencji Keras (wywołanie bezpośrednie `__call__` bez narzutu `predict`)."""
    import tensorflow as tf

    tensor_x = tf.constant(X_probka, dtype=tf.float32)

    @tf.function(reduce_retracing=True)
    def wywolaj(model, x):
        return model(x, training=False)

    for _ in range(rozgrzewka):
        for m in modele:
            _ = wywolaj(m, tensor_x).numpy()

    czasy_ms = []
    for _ in range(powtorzenia):
        t0 = time.perf_counter()
        for m in modele:
            _ = wywolaj(m, tensor_x).numpy()
        czasy_ms.append((time.perf_counter() - t0) * 1000.0)
    return czasy_ms


def zmierz_ort(sesje: list, X_probka: np.ndarray, rozgrzewka: int, powtorzenia: int) -> list[float]:
    """Mierzy czas inferencji ONNX Runtime (CPUExecutionProvider)."""
    wej = {"input": X_probka}
    for _ in range(rozgrzewka):
        for s in sesje:
            _ = s.run(None, wej)

    czasy_ms = []
    for _ in range(powtorzenia):
        t0 = time.perf_counter()
        for s in sesje:
            _ = s.run(None, wej)
        czasy_ms.append((time.perf_counter() - t0) * 1000.0)
    return czasy_ms


def narysuj_wykres_pb3(wiersze_bench: list[dict], sciezka_wykresu: Path) -> None:
    """Generuje dwupanelowy wykres porównawczy inferencji Keras vs ONNX Runtime."""
    nazwy = [w["model"] for w in wiersze_bench]
    x = np.arange(len(nazwy))
    szer = 0.36

    keras_b1 = [w["keras_b1_mediana_ms"] for w in wiersze_bench]
    ort_b1 = [w["ort_b1_mediana_ms"] for w in wiersze_bench]
    keras_b1000 = [w["keras_b1000_mediana_ms"] for w in wiersze_bench]
    ort_b1000 = [w["ort_b1000_mediana_ms"] for w in wiersze_bench]

    kolor_keras = "#1f4e79"
    kolor_ort = "#2a9d8f"
    kolor_linii = "#b42318"

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=200)

    # Panel A: pojedynczy UE (batch_size = 1), skala logarytmiczna
    b1_k = ax1.bar(x - szer / 2, keras_b1, szer, label="Keras (TensorFlow, CPU)", color=kolor_keras)
    b1_o = ax1.bar(x + szer / 2, ort_b1, szer, label="ONNX Runtime (C++, CPU)", color=kolor_ort)
    ax1.axhline(
        BUDZET_SLOTU_60GHZ_MS,
        color=kolor_linii,
        linestyle="--",
        linewidth=1.3,
        label="Slot 5G NR 60 GHz (0,125 ms)",
    )
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(nazwy)
    ax1.set_ylabel("Mediana latencji [ms/UE] (skala log.)")
    ax1.set_title("(A) Tryb czasu rzeczywistego (wsad = 1 UE)")
    ax1.grid(axis="y", which="both", linestyle=":", alpha=0.5)
    ax1.set_ylim(0.05, max(keras_b1) * 3.0)
    for slupki in (b1_k, b1_o):
        for s in slupki:
            wys = s.get_height()
            ax1.annotate(
                formatuj_liczbe_pl(wys, 2),
                xy=(s.get_x() + s.get_width() / 2, wys),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: wsad 1 000 UE
    b2_k = ax2.bar(x - szer / 2, keras_b1000, szer, label="Keras (TensorFlow, CPU)", color=kolor_keras)
    b2_o = ax2.bar(x + szer / 2, ort_b1000, szer, label="ONNX Runtime (C++, CPU)", color=kolor_ort)
    ax2.set_xticks(x)
    ax2.set_xticklabels(nazwy)
    ax2.set_ylabel("Mediana czasu inferencji [ms / 1 000 UE]")
    ax2.set_title("(B) Tryb wsadowy (wsad = 1 000 UE)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.set_ylim(0, max(max(keras_b1000), max(ort_b1000)) * 1.28)
    for slupki in (b2_k, b2_o):
        for s in slupki:
            wys = s.get_height()
            ax2.annotate(
                formatuj_liczbe_pl(wys, 1),
                xy=(s.get_x() + s.get_width() / 2, wys),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax2.legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Porównanie czasu inferencji Keras (TensorFlow) vs ONNX Runtime na CPU (PB3)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    sciezka_wykresu.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sciezka_wykresu, dpi=200, bbox_inches="tight")
    plt.close(fig)


def uruchom_weryfikacje_pb3() -> None:
    ziarno = wczytaj_ziarno_losowe()
    np.random.seed(ziarno)

    katalog_modeli = KATALOG_PROJEKTU / "outputs" / "models" / "dlcb_pb1_pb2"
    katalog_onnx = KATALOG_PROJEKTU / "outputs" / "models" / "onnx"
    katalog_tabel = KATALOG_PROJEKTU / "outputs" / "tables"
    katalog_wykresow = KATALOG_PROJEKTU / "outputs" / "figures"

    with open(katalog_modeli / "metadane_skali.json", encoding="utf-8") as plik:
        meta = json.load(plik)
    maks_amp = float(meta["maks_amplituda_tr"])

    print("Wczytywanie zbioru DLCB i podziału odłożonego...")
    X_cale, y_cale = wczytaj_zbior_dlcb()
    _, indeksy_odlozony = wczytaj_podzial()
    X_test_norm = X_cale[indeksy_odlozony] / maks_amp
    y_test = y_cale[indeksy_odlozony].astype(np.float32)
    del X_cale, y_cale

    n_test = X_test_norm.shape[0]
    re = np.real(X_test_norm).astype(np.float32).reshape((n_test, -1))
    im = np.imag(X_test_norm).astype(np.float32).reshape((n_test, -1))
    X_we = {
        "Re_256": re,
        "ReIm_512": np.concatenate([re, im], axis=1),
    }
    print(f"Zbiór odłożony: N = {n_test} UE, maks_amplituda_tr = {maks_amp:.6e}")

    keras, *_ = zaladuj_keras()
    opcje_ort = ort.SessionOptions()
    opcje_ort.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    wiersze_zgodnosc = []
    wiersze_bench = []

    for cfg in KONFIGURACJA_MODELI:
        nazwa = cfg["nazwa"]
        X_test = X_we[cfg["wejscie"]]
        print(f"\n=== Analiza modelu: {nazwa} ({cfg['opis']}) ===")

        modele_k = []
        sesje_o = []
        operatory_wszystkie: set[str] = set()
        suma_param = 0
        suma_flops = 0
        suma_rozmiar_keras = 0
        suma_rozmiar_onnx = 0
        liczba_wezlow_total = 0

        for plik_keras in cfg["pliki"]:
            sciezka_k = katalog_modeli / plik_keras
            nazwa_onnx = plik_keras.replace(".keras", ".onnx")
            sciezka_o = katalog_onnx / nazwa_onnx

            model_k = keras.models.load_model(sciezka_k, compile=False)
            info = eksportuj_sequential_do_onnx(model_k, sciezka_o, nazwa_grafu=nazwa_onnx[:-5])

            sesja = ort.InferenceSession(
                str(sciezka_o),
                sess_options=opcje_ort,
                providers=["CPUExecutionProvider"],
            )
            modele_k.append(model_k)
            sesje_o.append(sesja)

            operatory_wszystkie.update(info["operatory"])
            suma_param += info["liczba_parametrow"]
            suma_flops += info["flops_1ue"]
            liczba_wezlow_total += info["liczba_wezlow"]
            suma_rozmiar_keras += sciezka_k.stat().st_size
            suma_rozmiar_onnx += sciezka_o.stat().st_size

        # Weryfikacja równoważności numerycznej na pełnym zbiorze odłożonym (N = 10 896 UE)
        if cfg["wspolny"]:
            pred_k_all = modele_k[0].predict(X_test, batch_size=1024, verbose=0).reshape(
                (n_test, LICZBA_BS, LICZBA_WIAZEK)
            )
            pred_o_all = sesje_o[0].run(None, {"input": X_test})[0].reshape(
                (n_test, LICZBA_BS, LICZBA_WIAZEK)
            )
        else:
            pred_k_all = np.stack(
                [m.predict(X_test, batch_size=1024, verbose=0) for m in modele_k], axis=1
            )
            pred_o_all = np.stack(
                [s.run(None, {"input": X_test})[0] for s in sesje_o], axis=1
            )

        roznica = np.abs(pred_k_all - pred_o_all)
        max_abs_diff = float(np.max(roznica))
        mae = float(np.mean(roznica))

        r1_k, t1_k = oblicz_metryki_zestaw(pred_k_all, y_test)
        r1_o, t1_o = oblicz_metryki_zestaw(pred_o_all, y_test)
        delta_r1 = abs(r1_k - r1_o)
        delta_t1 = abs(t1_k - t1_o)

        zgodnosc_trt = operatory_wszystkie.issubset(OPERATORY_TENSORRT)
        wiersze_zgodnosc.append({
            "model": nazwa,
            "rodzina": cfg["opis"],
            "liczba_grafow": len(cfg["pliki"]),
            "liczba_parametrow": suma_param,
            "liczba_wezlow_onnx": liczba_wezlow_total,
            "operatory_onnx": "+".join(sorted(operatory_wszystkie)),
            "zgodny_tensorrt": "Tak (100%)" if zgodnosc_trt else "Nie",
            "max_abs_diff": f"{max_abs_diff:.2e}",
            "mae": f"{mae:.2e}",
            "delta_rate_norm_top1": round(delta_r1, 6),
            "delta_top1_pp": round(delta_t1, 4),
            "flops_1ue": suma_flops,
            "mflops_1ue": round(suma_flops / 1e6, 3),
            "pamiec_wag_fp32_mb": round(suma_param * 4 / (1024**2), 2),
            "pamiec_wag_fp16_mb": round(suma_param * 2 / (1024**2), 2),
            "rozmiar_keras_mb": round(suma_rozmiar_keras / (1024**2), 2),
            "rozmiar_onnx_mb": round(suma_rozmiar_onnx / (1024**2), 2),
        })

        # Benchmark czasu inferencji (CPU): batch_size = 1 oraz batch_size = 1000
        x_b1 = np.ascontiguousarray(X_test[:1])
        x_b1000 = np.ascontiguousarray(X_test[:ROZMIAR_WSADU_DUZY])

        t_k_b1 = zmierz_keras(modele_k, x_b1, LICZBA_ROZGRZEWKA_B1, LICZBA_POWTORZEN_B1)
        t_o_b1 = zmierz_ort(sesje_o, x_b1, LICZBA_ROZGRZEWKA_B1, LICZBA_POWTORZEN_B1)
        t_k_b1000 = zmierz_keras(modele_k, x_b1000, LICZBA_ROZGRZEWKA_B1000, LICZBA_POWTORZEN_B1000)
        t_o_b1000 = zmierz_ort(sesje_o, x_b1000, LICZBA_ROZGRZEWKA_B1000, LICZBA_POWTORZEN_B1000)

        med_k_b1 = float(np.median(t_k_b1))
        med_o_b1 = float(np.median(t_o_b1))
        p95_k_b1 = float(np.percentile(t_k_b1, 95))
        p95_o_b1 = float(np.percentile(t_o_b1, 95))
        med_k_b1000 = float(np.median(t_k_b1000))
        med_o_b1000 = float(np.median(t_o_b1000))

        wiersze_bench.append({
            "model": nazwa,
            "liczba_grafow": len(cfg["pliki"]),
            "keras_b1_mediana_ms": round(med_k_b1, 4),
            "keras_b1_p95_ms": round(p95_k_b1, 4),
            "ort_b1_mediana_ms": round(med_o_b1, 4),
            "ort_b1_p95_ms": round(p95_o_b1, 4),
            "przyspieszenie_b1": round(med_k_b1 / med_o_b1, 2),
            "keras_b1000_mediana_ms": round(med_k_b1000, 2),
            "ort_b1000_mediana_ms": round(med_o_b1000, 2),
            "przyspieszenie_b1000": round(med_k_b1000 / med_o_b1000, 2),
        })

        print(
            f"  ONNX OK | ops={sorted(operatory_wszystkie)} | max_diff={max_abs_diff:.2e} "
            f"| Δr@1={delta_r1:.6f} | ΔTop-1={delta_t1:.4f} p.p."
        )
        print(
            f"  b=1 UE: Keras={med_k_b1:.3f} ms vs ORT={med_o_b1:.3f} ms "
            f"({med_k_b1 / med_o_b1:.1f}×)"
        )
        print(
            f"  b=1000: Keras={med_k_b1000:.2f} ms vs ORT={med_o_b1000:.2f} ms "
            f"({med_k_b1000 / med_o_b1000:.2f}×)"
        )

    sciezka_zgodnosc = katalog_tabel / "04_pb3_zgodnosc_onnx.csv"
    sciezka_bench = katalog_tabel / "04_pb3_benchmark_inferencji.csv"
    sciezka_wykresu = katalog_wykresow / "04_pb3_porownanie_inferencji.png"

    zapisz_tabele_csv(wiersze_zgodnosc, sciezka_zgodnosc)
    zapisz_tabele_csv(wiersze_bench, sciezka_bench)
    narysuj_wykres_pb3(wiersze_bench, sciezka_wykresu)

    print(f"\nZapisano:\n  - {sciezka_zgodnosc}\n  - {sciezka_bench}\n  - {sciezka_wykresu}")


if __name__ == "__main__":
    uruchom_weryfikacje_pb3()
