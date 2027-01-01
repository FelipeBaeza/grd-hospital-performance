"""Detalle descriptivo por tipo de combinación (2023), posterior al protocolo: no cambia criterios ni decide filtros. Solo imprime y guarda resúmenes."""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
import analizar_filtro as af
tarea, trabajo, capas, salida = sys.argv[1:5]
fuente = Path(af.__file__).read_text()
i = fuente.index("    ex = [medir(())]"); ns = dict(af.__dict__)
# mismas funciones del análisis registrado, hasta antes del recorrido de filtros
exec(compile(fuente[:i] + "    return medir, F, claves, idx, h, y, e, H, disp, ELIX\n", "af", "exec"), ns)
medir, F, claves, idx, h, y, e, H, disp, ELIX = ns["correr"](tarea, trabajo, capas, salida)
O0 = np.bincount(h, y, H); E0 = np.bincount(h, e, H); oe0 = O0 / E0
com = [k for k in claves if k[0] in ELIX]; otr = [k for k in claves if k[0] not in ELIX]
rng = np.random.default_rng(20261231); M = np.column_stack([F[k] for k in claves]); ic = np.array([k in com for k in claves])
def al_azar(nc, no, n=300):
    cand = np.flatnonzero((M[:, ic].sum(1) >= nc) & (M[:, ~ic].sum(1) >= no)); r = []
    for q in rng.choice(cand, n, replace=False):
        a = rng.choice(np.flatnonzero(M[q] & ic), nc, replace=False) if nc else []; b = rng.choice(np.flatnonzero(M[q] & ~ic), no, replace=False) if no else []
        r.append(tuple(claves[j] for j in sorted([*a, *b])))
    return r
tipos = {"1 comorbilidad": al_azar(1, 0), "2 comorbilidades": al_azar(2, 0), "3 comorbilidades": al_azar(3, 0), "1 otra": al_azar(0, 1), "2 otras": al_azar(0, 2),
         "1 comorbilidad + 1 otra": al_azar(1, 1), "1 comorbilidad + 2 otras": al_azar(1, 2), "2 comorbilidades + 1 otra": al_azar(2, 1)}
fil = []
for t, L in tipos.items():
    for c in L:
        r = medir(c); s = idx[min(c, key=lambda k: len(idx[k]))]
        for k in c: s = s[F[k][s]]
        n = np.bincount(h[s], minlength=H); O = np.bincount(h[s], y[s], H); E = np.bincount(h[s], e[s], H); g = n > 0
        se = np.sqrt(disp / E.sum()) * 1.96
        v = E > 0
        fil.append({"tipo": t, "n": r["n"], "oe": r["oe_conjunto"], "F1": r["F1"], "apto": r["apto"], "mostrables": r["mostrables"], "esp_mediano": np.median(E[g]),
                    "margen_azar": 1.96 * np.sqrt(disp / np.median(E[g])), "descalibrado_claro": bool(r["oe_conjunto"] - se > 1.10 or r["oe_conjunto"] + se < 0.90),
                    "cambio_mediano": np.median(np.abs(O[v] / E[v] - oe0[v]))})
d = pd.DataFrame(fil); q = d.groupby("tipo", sort=False).agg(egresos=("n", "median"), oe_p10=("oe", lambda x: x.quantile(.1)), oe_mediana=("oe", "median"), oe_p90=("oe", lambda x: x.quantile(.9)),
    pct_calibrado=("F1", "mean"), pct_descalibrado_claro=("descalibrado_claro", "mean"), esperado_hospital_mediano=("esp_mediano", "median"), margen_azar=("margen_azar", "median"),
    cambio_mediano_frente_al_oficial=("cambio_mediano", "median"), pct_apto=("apto", "mean")).reset_index()
q.round(3).to_csv(Path(salida) / f"detalle_tipos_{tarea}.csv", index=False)
print("##", tarea, "esperado mediano oficial", round(np.median(E0), 1), "margen", round(1.96 * np.sqrt(disp / np.median(E0)), 3)); print(q.round(2).to_string())
u = pd.DataFrame([{**medir((k,)), "k": k[0]} for k in com]); print("comorbilidades 1 a 1: O/E", u.oe_conjunto.min().round(2), u.oe_conjunto.max().round(2), "en rango", int(u.F1.sum()), "de", len(u)); print(u[~u.F1][["k", "oe_conjunto"]])
