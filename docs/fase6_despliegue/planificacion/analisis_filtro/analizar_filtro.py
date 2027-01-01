"""Estabilidad del O/E por hospital al filtrar pacientes (2023). Ver PROTOCOLO_filtro.md. Solo escribe resultados agregados por filtro."""
import sys, itertools, argparse
from pathlib import Path
import numpy as np, pandas as pd, polars as pl
from scipy.stats import norm, spearmanr
RAIZ = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(RAIZ / "fase4_modelado"))
from modelado.indicador import tau2, dispersion  # noqa: E402
ELIX = [f"ELIX_{i:02d}" for i in range(1, 32) if i not in (4, 22, 24, 25, 26)]
GENERALES = ["General de alta complejidad", "General de mediana complejidad"]


def correr(tarea, trabajo, capas, salida, n_nivel=600):
    col = "logistica" if tarea == "mortalidad" else "poisson"
    p = pl.read_parquet(Path(trabajo) / f"oof_2023_{tarea}.parquet", columns=["ID_EPISODIO", "COD_HOSPITAL", "y", f"esperado_{col}_ampliada"])
    m = pl.scan_parquet(Path(capas) / f"oro/matriz_{tarea}.parquet").filter(pl.col("ANIO_EGRESO") == 2023).select(
        ["ID_EPISODIO", "EDAD_ANIOS", "SEXO", "TIPO_INGRESO", "GRUPO_CLINICO", *ELIX]).collect()
    d = p.join(m, on="ID_EPISODIO", how="inner"); assert d.height == p.height
    g = pl.read_parquet(Path(capas) / "oro/hospital_anio.parquet", columns=["cod_hospital", "grupo_pares"]).unique("cod_hospital")
    d = d.join(g.with_columns(pl.col("cod_hospital").cast(pl.String)), left_on="COD_HOSPITAL", right_on="cod_hospital", how="left")
    disp = dispersion(tarea, d["y"].to_numpy(), d[f"esperado_{col}_ampliada"].to_numpy())
    d = d.filter(pl.col("grupo_pares").is_in(GENERALES))
    tot = d.group_by("COD_HOSPITAL").agg(n=pl.len(), e=pl.col(f"esperado_{col}_ampliada").sum()).filter((pl.col("n") >= 500) & (pl.col("e") >= 10))
    d = d.filter(pl.col("COD_HOSPITAL").is_in(tot["COD_HOSPITAL"].to_list())); H = tot.height; assert H == 62, H
    h = d["COD_HOSPITAL"].cast(pl.Categorical).to_physical().to_numpy(); _, h = np.unique(h, return_inverse=True)
    y = d["y"].to_numpy(); e = d[f"esperado_{col}_ampliada"].to_numpy(); ed = d["EDAD_ANIOS"].to_numpy()
    rng = np.random.default_rng(20261231); mitad = rng.integers(0, 2, len(y))
    F = {("edad", k): (ed >= a) & (ed <= b) for k, a, b in (("18-39", 18, 39), ("40-59", 40, 59), ("60-74", 60, 74), ("75+", 75, 200))}
    for v, c in (("sexo", "SEXO"), ("ingreso", "TIPO_INGRESO"), ("grupo", "GRUPO_CLINICO")):
        x = d[c].to_numpy()
        for k in np.unique(x):
            if (x == k).sum() >= 100 and "sin" not in k.lower(): F[(v, k)] = x == k
    for c in ELIX: F[(c, "sí")] = d[c].to_numpy() == 1
    claves = list(F); idx = {k: np.flatnonzero(F[k]) for k in claves}

    def medir(comb):
        if comb:
            s = idx[min(comb, key=lambda k: len(idx[k]))]
            for k in comb: s = s[F[k][s]]
        else: s = np.arange(len(y))
        n = np.bincount(h[s], minlength=H); O = np.bincount(h[s], y[s], H); E = np.bincount(h[s], e[s], H)
        r = {"condiciones": len(comb), "filtro": " + ".join(f"{a}={b}" for a, b in comb) or "sin filtro", "n": int(n.sum()),
             "obs": float(O.sum()), "oe_conjunto": O.sum() / E.sum() if E.sum() > 0 else np.nan}
        ok = (E >= 10) & (O >= 10) if tarea == "mortalidad" else n >= 100
        r["mostrables"] = int(ok.sum()); r["ocultas_1_9"] = int((((O > 0) & (O < 10)) if tarea == "mortalidad" else ((n > 0) & (n < 10))).sum())
        r["confiabilidad"] = r["rho_mitades"] = r["azar_20"] = np.nan
        if ok.sum() >= 5:
            Ec = E[ok] * O[ok].sum() / E[ok].sum(); t = tau2(O[ok], Ec, disp)
            r["confiabilidad"] = float(np.median(t / (t + disp / Ec))) if t > 0 else 0.0
            r["azar_20"] = float(np.mean(2 * norm.sf(0.20 / np.sqrt(disp / Ec))))
            a = s[mitad[s] == 0]; b = s[mitad[s] == 1]
            with np.errstate(all="ignore"):
                oa = (np.bincount(h[a], y[a], H) / np.bincount(h[a], e[a], H))[ok]; ob = (np.bincount(h[b], y[b], H) / np.bincount(h[b], e[b], H))[ok]
            r["rho_mitades"] = float(spearmanr(oa, ob).statistic)
        r["F1"] = bool(0.90 <= r["oe_conjunto"] <= 1.10); r["F2"] = r["mostrables"] >= 31; r["F3"] = bool(r["confiabilidad"] >= 0.70)
        r["apto"] = r["F1"] and r["F2"] and r["F3"]
        return r
    ex = [medir(())] + [medir((k,)) for k in claves] + [medir(c) for c in itertools.combinations(claves, 2) if c[0][0] != c[1][0]]
    ex = pd.DataFrame(ex)
    M = np.column_stack([F[k] for k in claves]); cuenta = M.sum(1); niv = []
    for k in range(1, 7):
        cand = np.flatnonzero(cuenta >= k)
        for i in rng.choice(cand, n_nivel, replace=False):
            niv.append(medir(tuple(claves[j] for j in np.sort(rng.choice(np.flatnonzero(M[i]), k, replace=False)))))
    niv = pd.DataFrame(niv)
    res = niv.groupby("condiciones").agg(combinaciones=("apto", "size"), pct_apto=("apto", "mean"), pct_F1=("F1", "mean"), pct_F2=("F2", "mean"), pct_F3=("F3", "mean"),
        mediana_egresos=("n", "median"), mediana_mostrables=("mostrables", "median"), mediana_confiabilidad=("confiabilidad", "median"),
        mediana_rho=("rho_mitades", "median"), mediana_azar_20=("azar_20", "median"), mediana_ocultas=("ocultas_1_9", "median")).reset_index()
    S = Path(salida); res.round(3).to_csv(S / f"resumen_niveles_{tarea}.csv", index=False)
    u = ex[ex.condiciones <= 1].copy(); u.loc[u.n < 10, ["n"]] = np.nan
    if tarea == "mortalidad": u.loc[(u.obs > 0) & (u.obs < 10), ["obs", "oe_conjunto"]] = np.nan
    u["n"] = (u["n"] / 10).round() * 10; u["obs"] = (u["obs"] / 10).round() * 10  # evita deducir casos por resta
    u.round(3).to_csv(S / f"filtros_de_una_condicion_{tarea}.csv", index=False)
    pa = ex[ex.condiciones == 2]
    print("\n##", tarea, "dispersion", round(disp, 2), "egresos", len(y)); print(res.round(2).to_string())
    print(u.drop(columns=["condiciones"]).round(2).to_string()); print("pares:", len(pa), "aptos", int(pa.apto.sum())); print(pa[pa.apto].filtro.tolist()[:60])


if __name__ == "__main__":
    a = argparse.ArgumentParser(); [a.add_argument(x) for x in ("tarea", "trabajo", "capas", "salida")]; z = a.parse_args(); correr(z.tarea, z.trabajo, z.capas, z.salida)
