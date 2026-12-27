"""Pruebas de factores fijos de pares, criterios en el borde, marca S2/S3 y privacidad/supresión de conteos."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[2]
for _sub in ("fase4_modelado", "fase5_evaluacion"):
    _ruta = str(RAIZ / _sub)
    if _ruta not in sys.path:
        sys.path.insert(0, _ruta)

from modelado import pares, privacidad  # noqa: E402
from revisado import pares_fijos, resultados  # noqa: E402


# -------------------------------------------------------------------------------------- factores fijos
def test_pares_fijos_no_recalcula_factores_con_datos_nuevos():
    """``embudo_pares_fijos`` debe multiplicar por los factores recibidos y nunca recalcularlos desde la tabla."""
    tabla = pd.DataFrame({
        "h": ["H1", "H2", "H3", "H4", "H5", "H6"],
        "n_egresos": [1000, 1200, 900, 800, 700, 600],
        "observado": [60.0, 72.0, 54.0, 50.0, 45.0, 35.0],
        "esperado": [50.0, 60.0, 45.0, 50.0, 45.0, 35.0],
        "grupo_pares": [
            "General de alta complejidad",
            "General de alta complejidad",
            "General de alta complejidad",
            "General de mediana complejidad",
            "General de mediana complejidad",
            "General de mediana complejidad",
        ],
        "elegible": [True] * 6,
        "zona3": ["dentro"] * 6,
    })
    cfg = {
        "grupos_embudo": ["General de alta complejidad", "General de mediana complejidad"],
        "winsor": 0.10,
        "z_alerta": 1.959964,
        "z_senal": 3.090232,
    }
    # En estos datos de 2024 el O/E real es 1.20 en alta y 1.00 en mediana,
    # pero los factores FIJOS de 2023 son 1.02 y 0.73.
    fijos = {"General de alta complejidad": 1.02, "General de mediana complejidad": 0.73}

    out_fijo, res_fijo = pares_fijos.embudo_pares_fijos(tabla, disp=1.0, cfg=cfg, factores=fijos, tarea="mortalidad")
    out_recalc, res_recalc = pares.embudo_pares(tabla, disp=1.0, cfg=cfg, tarea="mortalidad")

    # Los factores aplicados son EXACTAMENTE los fijos, no los recalculados (1.20 y 1.00)
    assert res_fijo["factores_aplicados"] == fijos
    assert res_recalc["factores_grupo"]["General de alta complejidad"] == pytest.approx(1.20)
    assert res_recalc["factores_grupo"]["General de mediana complejidad"] == pytest.approx(1.00)

    esperado_fijo = np.where(
        tabla["grupo_pares"] == "General de alta complejidad",
        tabla["esperado"] * 1.02,
        tabla["esperado"] * 0.73,
    )
    assert np.allclose(out_fijo["esperado"].to_numpy(), esperado_fijo, atol=1e-12)
    assert not np.allclose(out_fijo["esperado"].to_numpy(), out_recalc["esperado"].to_numpy())
    # El O/E antes del factor refleja los datos de 2024 (1.20 y 1.00)
    assert res_fijo["oe_grupos_antes_factor"]["General de alta complejidad"] == pytest.approx(1.20)
    assert res_fijo["oe_grupos_antes_factor"]["General de mediana complejidad"] == pytest.approx(1.00)


# -------------------------------------------------------------------------------------- criterios en el borde
def test_criterios_en_el_borde_exacto_cumplen():
    """Todos los límites de la sección 5 en su borde exacto deben marcar ``cumple == 'si'``."""
    grupos = ["General de alta complejidad", "General de mediana complejidad"]
    oe_g = pd.DataFrame({"grupo_pares": grupos, "oe": [0.90, 1.10]})
    concs = {
        "lightgbm": {"kappa": 0.60},
        "simple": {"kappa": 0.60, "marcados_base": 3, "siguen_marcados": 2, "fraccion_siguen_marcados": 2.0 / 3.0},
        "S2_con_nivel_cuidado": {"kappa": 0.60, "marcados_base": 6, "siguen_marcados": 4, "fraccion_siguen_marcados": 4.0 / 6.0},
        "S3_sin_condicionales": {"kappa": 0.60, "marcados_base": 0, "siguen_marcados": 0, "fraccion_siguen_marcados": float("nan")},
    }
    tramos = {
        "18-29": {"oe": 0.90, "ic95_inf": 0.80, "ic95_sup": 1.00},
        "30-39": {"oe": 1.10, "ic95_inf": 1.00, "ic95_sup": 1.25},
    }
    df = resultados.evaluar_criterios(
        tarea="mortalidad",
        anio=2024,
        oe_nacional_antes=0.90,
        pendiente_mortalidad=0.80,
        concordancias=concs,
        oe_grupos=oe_g,
        grupos_embudo=grupos,
        estabilidad_v3={"rho": 0.70},
        tramos_jovenes=tramos,
    )
    assert (df["cumple"] == "si").all(), df[df["cumple"] != "si"]

    # También probar bordes superiores exactos: O/E 1.10 y pendiente 1.20
    df_sup = resultados.evaluar_criterios(
        tarea="mortalidad",
        anio=2024,
        oe_nacional_antes=1.10,
        pendiente_mortalidad=1.20,
        concordancias=concs,
        oe_grupos=oe_g,
        grupos_embudo=grupos,
        estabilidad_v3={"rho": 0.70},
        tramos_jovenes=tramos,
    )
    assert (df_sup["cumple"] == "si").all(), df_sup[df_sup["cumple"] != "si"]


def test_criterios_justo_fuera_del_borde_fallan_con_texto_del_protocolo():
    """Justo fuera de cada límite debe marcar ``cumple == 'no'`` y emitir la declaración del protocolo."""
    grupos = ["General de alta complejidad", "General de mediana complejidad"]
    oe_g = pd.DataFrame({"grupo_pares": grupos, "oe": [0.8999, 1.1001]})
    concs = {
        "lightgbm": {"kappa": 0.5999},
        "simple": {"kappa": 0.5999, "marcados_base": 3, "siguen_marcados": 3, "fraccion_siguen_marcados": 1.0},
        "S2_con_nivel_cuidado": {"kappa": 0.80, "marcados_base": 3, "siguen_marcados": 1, "fraccion_siguen_marcados": 1.0 / 3.0},
        "S3_sin_condicionales": {"kappa": 0.80, "marcados_base": 5, "siguen_marcados": 3, "fraccion_siguen_marcados": 0.60},
    }
    tramos = {
        "18-29": {"oe": 1.20, "ic95_inf": 1.0001, "ic95_sup": 1.40},
        "30-39": {"oe": 0.80, "ic95_inf": 0.65, "ic95_sup": 0.9999},
    }
    df = resultados.evaluar_criterios(
        tarea="mortalidad",
        anio=2024,
        oe_nacional_antes=1.1001,
        pendiente_mortalidad=1.2001,
        concordancias=concs,
        oe_grupos=oe_g,
        grupos_embudo=grupos,
        estabilidad_v3={"rho": 0.6999},
        tramos_jovenes=tramos,
    )
    assert (df["cumple"] == "no").all(), df[df["cumple"] != "no"]

    por_crit = dict(zip(df["criterio"], df["declaracion"]))
    assert por_crit["O/E nacional antes del ajuste anual"] == "Se declara desfase; no se recalibra"
    assert por_crit["Pendiente de calibración (mortalidad)"] == "Se declara"
    assert por_crit["Concordancia con otro algoritmo (V1)"] == "Se declara"
    assert por_crit["Sensibilidades (V2)"] == "Se declara y se marcan los hospitales"
    assert por_crit["Estabilidad entre años (V3)"] == "Se declara"
    assert por_crit["O/E por grupo de hospitales (V4)"] == "Se declara y se informa la lectura por grupo"
    assert por_crit["Corrección de menores de 40 años"] == "Se declara que no se confirmó en 2024"


# -------------------------------------------------------------------------------------- marca S2 / S3
def test_marca_hospitales_que_cambian_con_s2_o_s3():
    """Marca exactamente los hospitales que cambian con S2, con S3 o con ambos, sin cambiar su zona principal."""
    base = pd.DataFrame({
        "h": ["H1", "H2", "H3", "H4"],
        "grupo_pares": ["General de alta complejidad"] * 4,
        "oe": [0.80, 1.00, 1.05, 1.30],
        "ic_inf": [0.70, 0.90, 0.95, 1.15],
        "ic_sup": [0.90, 1.10, 1.15, 1.45],
        "zona": ["alerta baja", "dentro de lo esperado", "dentro de lo esperado", "alerta alta"],
        "zona3": ["bajo", "dentro", "dentro", "sobre"],
    })
    s2 = base[["h", "oe", "zona", "zona3"]].copy()
    s2.loc[s2["h"] == "H1", "zona3"] = "dentro"  # cambia solo con S2
    s2.loc[s2["h"] == "H4", "zona3"] = "dentro"  # cambia con S2 y S3

    s3 = base[["h", "oe", "zona", "zona3"]].copy()
    s3.loc[s3["h"] == "H2", "zona3"] = "sobre"   # cambia solo con S3
    s3.loc[s3["h"] == "H4", "zona3"] = "dentro"  # cambia con S2 y S3

    marcas, res = resultados.marcar_dependencia_decision(base, s2, s3)
    assert res == {
        "establecimientos_elegibles": 4,
        "establecimientos_cambian_s2": 2,
        "establecimientos_cambian_s3": 2,
        "establecimientos_marcados": 3,
    }
    por_h = marcas.set_index("h")
    assert por_h.loc["H1", "marca_decision"] == resultados.MARCA_DECISION
    assert por_h.loc["H2", "marca_decision"] == resultados.MARCA_DECISION
    assert por_h.loc["H3", "marca_decision"] == ""
    assert por_h.loc["H4", "marca_decision"] == resultados.MARCA_DECISION
    # La situación principal permanece intacta
    assert por_h.loc["H1", "zona3"] == "bajo"
    assert por_h.loc["H4", "zona3"] == "sobre"
    assert "S2" in por_h.loc["H4", "motivo_marca"] and "S3" in por_h.loc["H4", "motivo_marca"]


# -------------------------------------------------------------------------------------- supresión de conteos y privacidad
def test_supresion_conteos_pequenos_y_escaner_privacidad(tmp_path: Path):
    """Conteos de 1 a 9 en deciles se suprimen (con complementaria y dependientes) y pasan el escáner."""
    rng = np.random.default_rng(11)
    n = 1000
    p = np.linspace(0.001, 0.25, n)
    y = np.zeros(n, dtype=float)
    # Decil 1 con exactamente 3 eventos (1..9), deciles altos con >= 15 eventos
    y[:3] = 1.0
    for d in range(1, 10):
        y[d * 100 : d * 100 + 15 + d] = 1.0

    t_dec = resultados.tabla_deciles_con_ic("mortalidad", y, p, minimo=10)
    # Decil 1 tenía 3 eventos -> debe estar suprimido, junto con complementaria (decil 2) y razones dependientes
    assert pd.isna(t_dec.loc[t_dec["decil"] == 1, "observado"].iloc[0])
    assert pd.isna(t_dec.loc[t_dec["decil"] == 1, "razon_oe"].iloc[0])
    assert pd.isna(t_dec.loc[t_dec["decil"] == 1, "ic95_inf"].iloc[0])
    assert t_dec["observado"].isna().sum() >= 2  # primaria + complementaria

    pub_dir = tmp_path / "salidas_ok"
    pub_dir.mkdir()
    t_dec.to_csv(pub_dir / "deciles.csv", index=False)
    resultados.verificar_privacidad_salidas(pub_dir, minimo=10)
    assert privacidad.escanear_carpeta(pub_dir, minimo=10) == []

    # Si se escribe una tabla con conteo 5 sin suprimir o con columna COD_HOSPITAL, verificar_privacidad_salidas falla
    pub_mal = tmp_path / "salidas_mal_conteo"
    pub_mal.mkdir()
    pd.DataFrame({"grupo": ["A"], "observado": [5], "esperado": [4.2]}).to_csv(pub_mal / "mala.csv", index=False)
    with pytest.raises(resultados.PrivacidadError):
        resultados.verificar_privacidad_salidas(pub_mal, minimo=10)

    pub_cod = tmp_path / "salidas_mal_cod"
    pub_cod.mkdir()
    pd.DataFrame({"COD_HOSPITAL": ["10100"], "oe": [1.05]}).to_csv(pub_cod / "cod.csv", index=False)
    with pytest.raises(resultados.PrivacidadError):
        resultados.verificar_privacidad_salidas(pub_cod, minimo=10)


# -------------------------------------------------------------------------------------- mapa anónimo completo y orden por O/E
def test_mapa_anonimo_ordenado_por_oe_no_por_volumen_y_agrega_solo_estadia(tmp_path: Path):
    """El mapa anónimo ordena por O/E de mortalidad ascendente (no por volumen de egresos), agrega con números
    nuevos los hospitales elegibles solo en estadía (por O/E de estadía ascendente) y ninguna tabla pública
    pierde filas."""
    ruta_mapa = tmp_path / "mapa_anonimo_2024.parquet"

    # En mortalidad el volumen (n_egresos) es exactamente OPUESTO al O/E ascendente
    tabla_mort = pd.DataFrame({
        "h": ["101", "102", "103"],
        "n_egresos": [5000, 3000, 1000],
        "oe": [1.25, 0.95, 0.70],
        "zona3": ["sobre", "dentro", "bajo"],
    })
    mapa_m = resultados.mapa_anonimo_establecimientos(tabla_mort, ruta_mapa)
    # Orden por O/E ascendente: 103 (0.70)->H01, 102 (0.95)->H02, 101 (1.25)->H03 (NO 101, 102, 103 por volumen)
    assert mapa_m["h"].tolist() == ["103", "102", "101"]
    assert mapa_m["establecimiento"].tolist() == ["H01", "H02", "H03"]

    # En estadía aparecen dos hospitales adicionales (104 y 105) que NO eran elegibles en mortalidad
    tabla_est = pd.DataFrame({
        "h": ["101", "102", "103", "104", "105"],
        "n_egresos": [4500, 2800, 900, 6000, 700],
        "oe": [1.10, 0.98, 0.85, 1.30, 0.80],
        "zona3": ["dentro", "dentro", "bajo", "sobre", "bajo"],
    })
    mapa_e = resultados.mapa_anonimo_establecimientos(tabla_est, ruta_mapa)

    # Los códigos de mortalidad se conservan y los nuevos se agregan por O/E de estadía ascendente: 105 (0.80)->H04, 104 (1.30)->H05
    assert mapa_e["h"].tolist() == ["103", "102", "101", "105", "104"]
    assert mapa_e["establecimiento"].tolist() == ["H01", "H02", "H03", "H04", "H05"]

    # La tabla pública de estadía conserva todas las filas, incluidos los elegibles solo en estadía
    pub_est = resultados.anonimizar_sin_perdida(tabla_est[["h", "oe", "zona3"]], mapa_e, "estadia")
    assert len(pub_est) == len(tabla_est) == 5
    assert pub_est["establecimiento"].tolist() == ["H01", "H02", "H03", "H04", "H05"]
    assert pub_est.loc[pub_est["establecimiento"] == "H04", "oe"].iloc[0] == pytest.approx(0.80)
    assert pub_est.loc[pub_est["establecimiento"] == "H05", "oe"].iloc[0] == pytest.approx(1.30)

    # Si falta un código en el mapa, anonimizar_sin_perdida falla en vez de perder filas en silencio
    tabla_con_extra = pd.DataFrame({"h": ["103", "999"], "oe": [0.85, 1.02]})
    with pytest.raises(RuntimeError, match="perdió 1 fila"):
        resultados.anonimizar_sin_perdida(tabla_con_extra, mapa_e, "prueba_perdida")


def test_hospital_elegible_solo_en_estadia_aparece_en_tabla_publica_generada(tmp_path: Path):
    """End-to-end de ``generar_resultados_tarea``: un hospital con < min_esperado en mortalidad pero elegible
    en estadía queda en ``situacion_establecimientos_anon_2024_estadia.csv`` con número nuevo."""
    from modelado import datos
    from modelado.config import cargar_reglas

    reglas = cargar_reglas()
    # Ajustar umbrales en copia en memoria para que el hospital H_SOLO_EST quede fuera de mortalidad (esp < 10)
    # y dentro de estadía (esp >= 10, n >= 60)
    reglas.indicador["min_egresos"] = 60
    reglas.indicador["min_esperado"] = 10

    rng = np.random.default_rng(42)
    hospitales = ["2001", "2002", "2003", "2004_SOLO_EST"]
    pares_h = pd.DataFrame({
        "COD_HOSPITAL": hospitales,
        "grupo_pares": [
            "General de alta complejidad",
            "General de alta complejidad",
            "General de mediana complejidad",
            "General de mediana complejidad",
        ],
    })
    filas = []
    for h_cod in hospitales:
        n_h = 80
        # 2004_SOLO_EST tiene probabilidad muy baja (esperado ~0.8 < 10 en mortalidad), los otros ~12 >= 10
        p_m = 0.01 if h_cod == "2004_SOLO_EST" else 0.16
        for i in range(n_h):
            filas.append({
                "ID_EPISODIO": f"{h_cod}-{i}",
                "COD_HOSPITAL": h_cod,
                "EDAD_ANIOS": int(rng.integers(25, 85)),
                "y_mort": int(rng.random() < p_m),
                "p_mort": p_m,
                "y_est": float(rng.poisson(6) + 1),
                "p_est": 6.5,
                **{c: 0 for c in datos.ELIX},
            })
    df_base = pd.DataFrame(filas)
    trabajo = tmp_path / "trabajo"
    salidas = tmp_path / "salidas"
    factores = {"General de alta complejidad": 1.0, "General de mediana complejidad": 1.0}

    # 1) Mortalidad: solo 3 hospitales elegibles (2004_SOLO_EST tiene esperado ~0.8 < 10)
    df_m = df_base.copy()
    df_m["y"] = df_m["y_mort"]
    p_m = df_m["p_mort"].to_numpy(float)
    e_m = p_m * (df_m["y"].sum() / p_m.sum())
    pred_m = {"modelo": "logistica_ampliada", "cruda": p_m, "antes": p_m, "despues": e_m}
    comps_m = {v: {"modelo": v, "cruda": p_m, "antes": p_m, "despues": e_m}
               for v in ("simple", "lightgbm", "S2_con_nivel_cuidado", "S3_sin_condicionales")}
    resultados.generar_resultados_tarea(
        tarea="mortalidad", anio=2024, modo="oficial", df=df_m,
        pred_principal=pred_m, pred_comparadores=comps_m, pred_sin_edad={"antes": p_m, "despues": e_m},
        pares_h=pares_h, factores_fijos_tarea=factores, reglas=reglas,
        trabajo=trabajo, dir_salidas=salidas, replicas_bootstrap=20,
    )
    sit_m = pd.read_csv(salidas / "tablas" / "situacion_establecimientos_anon_2024_mortalidad.csv")
    assert len(sit_m) == 3

    # 2) Estadía: los 4 hospitales son elegibles (2004_SOLO_EST tiene esperado ~520 >= 10)
    df_e = df_base.copy()
    df_e["y"] = df_e["y_est"]
    p_e = df_e["p_est"].to_numpy(float)
    e_e = p_e * (df_e["y"].sum() / p_e.sum())
    pred_e = {"modelo": "poisson_ampliada", "cruda": p_e, "antes": p_e, "despues": e_e}
    comps_e = {v: {"modelo": v, "cruda": p_e, "antes": p_e, "despues": e_e}
               for v in ("simple", "lightgbm", "S2_con_nivel_cuidado", "S3_sin_condicionales")}
    resultados.generar_resultados_tarea(
        tarea="estadia", anio=2024, modo="oficial", df=df_e,
        pred_principal=pred_e, pred_comparadores=comps_e, pred_sin_edad=None,
        pares_h=pares_h, factores_fijos_tarea=factores, reglas=reglas,
        trabajo=trabajo, dir_salidas=salidas, replicas_bootstrap=20,
    )
    sit_e = pd.read_csv(salidas / "tablas" / "situacion_establecimientos_anon_2024_estadia.csv")
    assert len(sit_e) == 4
    assert sit_e["establecimiento"].tolist() == ["H01", "H02", "H03", "H04"]
    mapa = pd.read_parquet(trabajo / "hospitales" / "mapa_anonimo_2024.parquet")
    assert mapa.loc[mapa["h"] == "2004_SOLO_EST", "establecimiento"].iloc[0] == "H04"


