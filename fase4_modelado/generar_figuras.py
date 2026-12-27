"""Figuras de la Fase 4 v1.1, solo a partir de las tablas agregadas de salidas/tablas (nunca de la carpeta de trabajo).

python generar_figuras.py            # escribe 6 figuras en salidas/figuras/*.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold"})
AZUL, NARANJO, AQUA = "#257de0", "#f47230", "#00b894"
TINTA, GRIS, GRILLA = "#1f1f1f", "#8a8a8a", "#ececec"
RAIZ = Path(__file__).resolve().parent
TAREAS = {"mortalidad": "Mortalidad", "estadia": "Estadía"}
NOMBRE = {
    "constante": "Solo el promedio",
    "logistica_simple": "Logística simple",
    "logistica_ampliada": "Logística ampliada",
    "poisson_simple": "Poisson simple",
    "poisson_ampliada": "Poisson ampliada",
    "lightgbm": "LightGBM",
}
COLOR = {
    "constante": GRIS,
    "logistica_simple": AQUA,
    "logistica_ampliada": AZUL,
    "poisson_simple": AQUA,
    "poisson_ampliada": AZUL,
    "lightgbm": NARANJO,
}
PERDIDA = {"mortalidad": ("log_loss", "log loss"), "estadia": ("devianza_poisson", "devianza de Poisson")}
ORDEN_EDAD = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89", "90+"]


def limpiar(ax, eje="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRIS)
    ax.tick_params(colors=TINTA, length=0)
    ax.grid(axis=eje, color=GRILLA, linewidth=0.8)
    ax.set_axisbelow(True)


def ganador(T: Path, tarea: str) -> str:
    e = pd.read_csv(T / f"eleccion_{tarea}.csv")
    return str(e.loc[e["paso"].astype(str) == "resultado", "valor"].iloc[0])


def guardar(fig, F: Path, nombre: str) -> None:
    fig.tight_layout()
    fig.savefig(F / nombre, dpi=200)
    plt.close(fig)


def comparacion(T: Path, F: Path) -> None:
    """Pérdida en 2023 (recalibrada fuera de muestra) con su intervalo por remuestreo de hospitales."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, tarea in zip(axs, TAREAS):
        clave, rotulo = PERDIDA[tarea]
        c = pd.read_csv(T / f"comparacion_2023_{tarea}.csv")
        ic = pd.read_csv(T / f"comparacion_2023_ic_hospitales_{tarea}.csv")
        ic = ic[ic["metrica"] == clave].set_index("candidato")
        filas = [("constante", float(c.loc[c["candidato"] == "constante", clave].iloc[0]), None)]
        for cand in [x for x in c["candidato"].unique() if x != "constante"]:
            r = c[(c["candidato"] == cand) & (c["metodo_elegido"] == True)]  # noqa: E712
            filas.append((cand, float(r[clave].iloc[0]), ic.loc[cand, ["ic95_inf", "ic95_sup"]].to_numpy(float)))
        g = ganador(T, tarea)
        for i, (cand, v, b) in enumerate(filas):
            ax.bar(i, v, width=0.55, color=COLOR.get(cand, AZUL), edgecolor="white", linewidth=2)
            if b is not None:
                ax.errorbar(i, v, yerr=[[max(0.0, v - b[0])], [max(0.0, b[1] - v)]], color=TINTA, capsize=4, linewidth=1)
            tope = v if b is None else max(v, b[1])
            ax.text(i, tope, f"{v:.4f}" + (" (elegido)" if cand == g else ""), ha="center", va="bottom", color=TINTA, fontsize=8)
        ax.set_xticks(range(len(filas)), [NOMBRE.get(f[0], f[0]) for f in filas])
        base = min(v for _, v, _ in filas)
        alto = max(max(v, b[1] if b is not None else v) for _, v, b in filas)
        ax.set_ylim(base * 0.9, alto * 1.05)
        ax.set_ylabel(f"{rotulo} en 2023 (menor es mejor)")
        ax.set_title(f"{TAREAS[tarea]}: pérdida fuera de muestra")
        limpiar(ax)
    fig.text(0.01, 0.01, "Barras: 2023 recalibrado por bloques de tiempo. Líneas: IC 95 % remuestreando hospitales completos. El eje no parte en 0.",
             fontsize=7, color=GRIS)
    guardar(fig, F, "comparacion_candidatos_2023.png")


def deciles(T: Path, F: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    for ax, tarea in zip(axs, TAREAS):
        d = pd.read_csv(T / f"calibracion_deciles_2023_{tarea}.csv")
        d = d[d["observado"].notna()].reset_index(drop=True)
        o, e = d["observado"] / d["n"], d["esperado"] / d["n"]
        lim = [0, max(o.max(), e.max()) * 1.08]
        ax.plot(lim, lim, color=GRIS, linewidth=1, linestyle="--")
        ax.plot(e, o, marker="o", markersize=6, color=AZUL, linewidth=2, markeredgecolor="white", markeredgewidth=1.5)
        for k in (0, len(d) - 1):
            ax.annotate(f"decil {int(d['decil'].iloc[k])}", (e.iloc[k], o.iloc[k]), textcoords="offset points", xytext=(6, -10), fontsize=7, color=TINTA)
        u = "probabilidad" if tarea == "mortalidad" else "días"
        g = ganador(T, tarea)
        ax.set_xlabel(f"esperado promedio ({u})")
        ax.set_ylabel(f"observado promedio ({u})")
        ax.set_title(f"{TAREAS[tarea]} ({NOMBRE.get(g, g)}): calibración por decil, 2023")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        limpiar(ax, "both")
    guardar(fig, F, "calibracion_deciles_2023.png")


def calibracion_edad(T: Path, F: Path) -> None:
    """O/E por tramo de edad e IC 95 % antes (cruda) y después de recalibrar fuera de muestra (con edad en mortalidad)."""
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax, tarea in zip(axs, TAREAS):
        df = pd.read_csv(T / f"subgrupos_2023_{tarea}.csv")
        sub = df[(df["rol"] == "principal") & (df["dimension"] == "edad") & df["oe"].notna()].copy()
        tramos = [t for t in ORDEN_EDAD if t in set(sub["grupo"].astype(str))]
        x = np.arange(len(tramos))
        ax.axhline(1.0, color=GRIS, linestyle="--", linewidth=1)
        series = [
            ("cruda", "Antes de recalibrar (cruda)", NARANJO, -0.14),
            ("antes_ajuste_nacional", "Recalibrada (con edad)" if tarea == "mortalidad" else "Recalibrada (curva media)", AZUL, 0.14),
        ]
        for mom, etq, col, dx in series:
            s = sub[sub["momento"] == mom].set_index("grupo").reindex(tramos)
            oe = s["oe"].to_numpy(float)
            lo = np.clip(oe - s["ic95_inf"].to_numpy(float), 0.0, None)
            hi = np.clip(s["ic95_sup"].to_numpy(float) - oe, 0.0, None)
            ax.errorbar(x + dx, oe, yerr=[lo, hi], fmt="o", color=col, markersize=6, markeredgecolor="white",
                        markeredgewidth=1.2, capsize=3, linewidth=1.2, label=etq)
        ax.set_xticks(x, tramos)
        ax.set_xlabel("tramo de edad (años)")
        ax.set_ylabel("O/E (IC 95 %)")
        g = ganador(T, tarea)
        ax.set_title(f"{TAREAS[tarea]} ({NOMBRE.get(g, g)}): O/E por edad, 2023")
        ax.legend(frameon=False, fontsize=7.5, loc="best")
        limpiar(ax)
    guardar(fig, F, "calibracion_edad_2023.png")


def sensibilidades(T: Path, F: Path, v2: float = 0.60) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True)
    for ax, tarea in zip(axs, TAREAS):
        s = pd.read_csv(T / f"sensibilidades_{tarea}.csv").iloc[::-1]
        y = np.arange(len(s))
        ax.axvline(v2, color=GRIS, linestyle="--", linewidth=1)
        ax.text(v2, -0.9, " V2: kappa 0,60", fontsize=7, color=GRIS)
        ax.plot(s["kappa"], y + 0.15, "o", color=AZUL, markersize=7, markeredgecolor="white", markeredgewidth=1.5, label="kappa de las zonas")
        ax.plot(s["rho"], y - 0.15, "D", color=NARANJO, markersize=6, markeredgecolor="white", markeredgewidth=1.5, label="Spearman del O/E")
        for yy, k in zip(y, s["kappa"]):
            if pd.isna(k):
                ax.text(0.01, yy + 0.15, "kappa no definido (una sola zona)", fontsize=6.5, color=GRIS, va="center")
        ax.set_yticks(y, s["variante"])
        ax.set_xlim(min(0.0, float(s["kappa"].min(skipna=True)) - 0.05 if s["kappa"].notna().any() else 0.0), 1.05)
        ax.set_ylim(-1.2, len(s) - 0.5)
        ax.set_title(f"{TAREAS[tarea]}: el indicador frente a cada sensibilidad")
        limpiar(ax, "x")
    axs[0].legend(loc="lower left", frameon=False, fontsize=8)
    guardar(fig, F, "sensibilidades_concordancia.png")


def oe_anio(T: Path, F: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, tarea in zip(axs, TAREAS):
        o = pd.read_csv(T / f"oe_nacional_anio_{tarea}.csv")
        crudo = o[~o["uso"].str.contains("recalibrada")]
        ax.axhline(1, color=GRIS, linewidth=1)
        ax.plot(crudo["anio"], crudo["oe_sin_recalibrar"], marker="o", color=AZUL, linewidth=2, markersize=7, markeredgecolor="white", label="modelo sin recalibrar")
        r = o[o["uso"].str.contains("recalibrada")]
        ax.plot(r["anio"], r["oe_sin_recalibrar"], "D", color=NARANJO, markersize=7, markeredgecolor="white", label="2023 recalibrado fuera de muestra")
        for _, f in crudo.iterrows():
            ax.text(f["anio"], f["oe_sin_recalibrar"], f" {f['oe_sin_recalibrar']:.3f}", fontsize=7, color=TINTA, va="bottom")
        ax.set_xticks(crudo["anio"])
        ax.set_title(f"{TAREAS[tarea]}: O/E nacional por año")
        limpiar(ax)
    axs[0].set_ylabel("observado / esperado")
    axs[1].legend(frameon=False, fontsize=7, loc="upper right")
    guardar(fig, F, "oe_nacional_anio.png")


def contribuciones(T: Path, F: Path, k: int = 12) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, tarea in zip(axs, TAREAS):
        g = ganador(T, tarea)
        c = pd.read_csv(T / f"contribuciones_{tarea}_{g}.csv").head(k).iloc[::-1]
        ax.barh(c["variable"], c["proporcion"] * 100, color=AZUL, height=0.6, edgecolor="white", linewidth=2)
        for i, v in enumerate(c["proporcion"] * 100):
            ax.text(v, i, f" {v:.1f} %", va="center", fontsize=7, color=TINTA)
        ax.set_xlabel("parte de la contribución total (%)")
        ax.set_title(f"{TAREAS[tarea]} ({NOMBRE.get(g, g)}): {k} variables que más pesan")
        limpiar(ax, "x")
    guardar(fig, F, "contribuciones.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Genera las 6 figuras agregadas de la Fase 4 v1.1.")
    ap.add_argument("--salidas", default=str(RAIZ / "salidas"))
    a = ap.parse_args(argv)
    T, F = Path(a.salidas) / "tablas", Path(a.salidas) / "figuras"
    F.mkdir(parents=True, exist_ok=True)
    for fn in (comparacion, deciles, calibracion_edad, sensibilidades, oe_anio, contribuciones):
        fn(T, F)
        print("figura:", fn.__name__, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
