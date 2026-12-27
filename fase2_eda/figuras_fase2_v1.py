"""Figuras del informe de la Fase 2 v1.0 (enfoque revisado) a partir de v1_distribucion.csv.

Uso, desde fase2_eda: python figuras_fase2_v1.py  (lee y escribe en salidas/fase2_v1/completo/)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

BASE = Path(__file__).resolve().parent / "salidas" / "fase2_v1" / "completo"


def main() -> None:
    d = pl.read_csv(BASE / "tablas" / "v1_distribucion.csv")
    out = BASE / "figuras"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

    s = d.filter((pl.col("indicador") == "Diagnósticos secundarios por egreso") & (pl.col("grupo") == "Todos los generales")).sort("anio")
    fig, ax = plt.subplots(figsize=(6.2, 3.0), dpi=200)
    x = s["anio"].to_list()
    ax.fill_between(x, s["p10"], s["p90"], color="#9DB7E0", alpha=0.6, label="Percentil 10 a 90 entre hospitales")
    ax.plot(x, s["mediana"], color="#1F3864", marker="o", lw=2, label="Mediana entre hospitales")
    ax.plot(x, s["minimo"], color="#7F7F7F", ls=":", lw=1, label="Mínimo y máximo")
    ax.plot(x, s["maximo"], color="#7F7F7F", ls=":", lw=1)
    ax.set_ylabel("Diagnósticos secundarios por egreso")
    ax.set_xticks(x)
    ax.set_ylim(0, 11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig1_codificacion.png")

    fig, ax = plt.subplots(figsize=(6.2, 3.0), dpi=200)
    for g, col, off in (("General de alta complejidad", "#1F3864", -0.12), ("General de mediana complejidad", "#C55A11", 0.12)):
        t = d.filter((pl.col("indicador") == "B2 traslado saliente") & (pl.col("grupo") == g)).sort("anio")
        xs = [a + off for a in t["anio"].to_list()]
        err = [[100 * (m - lo) for m, lo in zip(t["mediana"], t["p10"])], [100 * (h - m) for m, h in zip(t["mediana"], t["p90"])]]
        ax.errorbar(xs, [100 * v for v in t["mediana"]], yerr=err, fmt="o", color=col, capsize=3, lw=1.5,
                    label=g.replace("General de ", "").capitalize() + f" ({t['n_hospitales'][-1]} hospitales)")
    ax.set_ylabel("Traslado saliente (% de egresos)")
    ax.set_xticks(range(2019, 2024))
    ax.set_ylim(0, 19)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax.text(0.99, 0.02, "Punto: mediana; barra: percentiles 10 y 90", transform=ax.transAxes, ha="right", fontsize=7, color="#595959")
    fig.tight_layout()
    fig.savefig(out / "fig2_traslados.png")


if __name__ == "__main__":
    main()
