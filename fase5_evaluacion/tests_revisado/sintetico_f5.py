"""Entorno sintético completo (en ``tmp_path``) para probar la Fase 5 v1.0 revisada sin tocar datos reales.

Jamás abre ``desenlace_2024.parquet``, jamás define ``FASE3_AUTORIZA_DESENLACE_2024`` ni toca la carpeta de
trabajo real ni crea ``fase5_evaluacion/revisado/constancia_profesor.txt``.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl

RAIZ = Path(__file__).resolve().parents[2]
for _sub in ("fase3_preparacion", "fase4_modelado", "fase5_evaluacion"):
    _ruta = str(RAIZ / _sub)
    if _ruta not in sys.path:
        sys.path.insert(0, _ruta)

from modelado import calibracion, candidatos, datos, indicador, orquestador, pares, sensibilidades  # noqa: E402
from modelado.config import cargar_reglas, sha256_archivo  # noqa: E402
from prep import oro as oro_f3  # noqa: E402
from revisado.bloqueos import generar_registro_codigo  # noqa: E402
from revisado.congelar_comparadores import congelar_comparadores  # noqa: E402
from revisado.recalibrador_sin_edad import CurvaRiesgo  # noqa: E402

ANIOS_BASE = (2019, 2020, 2021, 2022, 2023)
ANIOS_TODOS = (2019, 2020, 2021, 2022, 2023, 2024)


def _hacer_df_anios(n: int, anios: tuple[int, ...], n_hosp: int, semilla: int) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    hosp = [str(10100 + i) for i in range(n_hosp)]
    df = pd.DataFrame({
        "ID_EPISODIO": [f"E{semilla}-{i}" for i in range(n)],
        "ANIO_EGRESO": rng.choice(anios, n).astype("int32"),
        "COD_HOSPITAL": rng.choice(hosp, n),
        "EDAD_ANIOS": rng.integers(18, 92, n).astype("int32"),
        "SEXO": rng.choice(["MUJER", "HOMBRE"], n),
        "TIPO_INGRESO": rng.choice(["URGENCIA", "PROGRAMADO"], n),
        "TIPO_PROCEDENCIA": rng.choice(["A", "B", "C"], n),
        "PROCEDENCIA_AGR": rng.choice(["URGENCIA", "PROGRAMADO"], n),
        "CIE10_3C": rng.choice(["J18", "I50", "K35", "OTRO"], n),
        "GRUPO_CLINICO": rng.choice(["X", "IX", "XI"], n),
        "ES_FIN_SEMANA": rng.integers(0, 2, n).astype("int8"),
        "NIVEL_CUIDADO_INGRESO": rng.integers(0, 2, n).astype("int8"),
    })
    for c in datos.BINARIAS_FASE1:
        if c not in df:
            df[c] = (rng.random(n) < 0.12).astype("int8")

    efecto = dict(zip(hosp, rng.normal(0, 0.35, n_hosp)))
    lin = (
        -2.4
        + 0.035 * (df["EDAD_ANIOS"] - 55)
        + 1.0 * df["ELIX_01"]
        + 0.7 * df["NIVEL_CUIDADO_INGRESO"]
        + 0.5 * (df["TIPO_INGRESO"] == "URGENCIA").astype(float)
        + df["COD_HOSPITAL"].map(efecto)
    )
    riesgo = 1.0 / (1.0 + np.exp(-lin))
    df["MORTALIDAD_BINARIA"] = (rng.random(n) < riesgo).astype("int8")
    df["ESTANCIA_DIAS"] = rng.poisson(3 + 6 * riesgo + 1.5 * df["ELIX_02"]).astype("int32")
    df["SPLIT"] = np.where(
        df["ANIO_EGRESO"] <= 2022,
        "entrenamiento",
        np.where(df["ANIO_EGRESO"] == 2023, "calibracion", "prueba"),
    )
    return df


def _escribir_plata_y_desenlace_anio(
    plata_dir: Path,
    oro_dir: Path,
    df_a: pd.DataFrame,
    anio: int,
    es_hd_a: np.ndarray,
    rng: np.random.Generator,
    guardar_desenlace_en_plata: bool,
) -> pl.DataFrame:
    """Escribe ``plata_<anio>.parquet``, ``oro_predictores_<anio>.parquet`` y ``sensibilidad_<anio>.parquet``.
    Devuelve el DataFrame de desenlace (y lo escribe en ``plata/desenlace_<anio>.parquet`` solo si anio != 2024)."""
    n = len(df_a)
    inicio = dt.date(anio, 1, 1)
    fechas_ing = [inicio + dt.timedelta(days=int(x)) for x in rng.integers(0, 350, n)]
    estancias = df_a["ESTANCIA_DIAS"].to_numpy(dtype=np.int32)
    fechas_alta = [f + dt.timedelta(days=int(max(0, d))) for f, d in zip(fechas_ing, estancias)]
    fechas_nac = [dt.date(anio - int(e), 1, 15) for e in df_a["EDAD_ANIOS"].to_numpy()]

    plata = pl.DataFrame({
        "ID_EPISODIO": df_a["ID_EPISODIO"].tolist(),
        "ANIO_EGRESO": df_a["ANIO_EGRESO"].astype("int32").tolist(),
        "COD_HOSPITAL": df_a["COD_HOSPITAL"].astype(str).tolist(),
        "ID_PACIENTE_NUM": [f"PAC-{anio}-{i}" for i in range(n)],
        "MDC": ["04"] * n,
        "GRD_ESTADO": ["agrupable"] * n,
        "EDAD_ANIOS": df_a["EDAD_ANIOS"].astype("int32").tolist(),
        "TIPO_ACTIVIDAD": ["HOSPITALIZACIÓN"] * n,
        "DIAGNOSTICO1": ["J189"] * n,
        "FECHA_INGRESO": fechas_ing,
        "FECHA_NACIMIENTO": fechas_nac,
        "SEXO": df_a["SEXO"].astype(str).tolist(),
    })
    plata.write_parquet(plata_dir / f"plata_{anio}.parquet")

    mort = df_a["MORTALIDAD_BINARIA"].to_numpy(dtype=np.int8)
    roles = np.where(mort == 1, "EVENTO", "NO_EVENTO")
    etiquetas = np.where(mort == 1, "FALLECIDO", np.where(es_hd_a, oro_f3.HD, "DOMICILIO"))
    roles_est = np.where((mort == 0) & (~es_hd_a), "INCLUIDO", "EXCLUIDO")
    des = pl.DataFrame({
        "ID_EPISODIO": df_a["ID_EPISODIO"].tolist(),
        "ROL": roles.tolist(),
        "ROL_ESTANCIA": roles_est.tolist(),
        "ESTANCIA_DIAS": estancias.tolist(),
        "FECHAALTA": fechas_alta,
        "ETIQUETA_TIPOALTA": etiquetas.tolist(),
    })
    if guardar_desenlace_en_plata:
        des.write_parquet(plata_dir / f"desenlace_{anio}.parquet")

    cols_pred = [*datos.CLAVES, *datos.PREDICTORES_FASE1]
    oro_p = pl.from_pandas(df_a[cols_pred]).with_columns(
        [pl.col(c).cast(pl.String) for c in datos.CATEGORICAS]
        + [
            pl.lit(True if anio != 2024 else None, dtype=pl.Boolean).alias("EN_COHORTE_D"),
            pl.Series("EN_COHORTE_E", ((mort == 0) & (~es_hd_a) & (estancias >= 1)).tolist() if anio != 2024 else [None] * n, dtype=pl.Boolean),
            pl.lit(True if anio != 2024 else None, dtype=pl.Boolean).alias("EN_COHORTE_D_B"),
        ]
    )
    oro_p.write_parquet(oro_dir / f"oro_predictores_{anio}.parquet")

    sens = pl.DataFrame({
        "ID_EPISODIO": df_a["ID_EPISODIO"].tolist(),
        "NIVEL_CUIDADO_INGRESO": df_a["NIVEL_CUIDADO_INGRESO"].astype("int8").tolist(),
        "ES_CODIGO_DESENLACE": [0] * n,
        "U07_CUALQUIER": [0] * n,
    })
    sens.write_parquet(oro_dir / f"sensibilidad_{anio}.parquet")
    return des


def crear_entorno_sintetico(tmp_path: Path, n_total: int = 12_000, n_hosp: int = 12, semilla: int = 7) -> dict:
    """Crea capas Fase 3 (2019–2024), artefactos Fase 4 v1.1, comparadores congelados, recalibrador sin edad,
    ``registro_protocolo.json``, ``registro_codigo.json`` y ``constancia_profesor.txt`` (TODO en ``tmp_path``).

    El desenlace sintético de 2024 queda solo en memoria (devuelto en el dict bajo ``desenlace_2024``) para
    inyectarse vía monkeypatch de ``sellado.leer_desenlace`` sin crear nunca ``desenlace_2024.parquet``.
    """
    capas = tmp_path / "capas"
    oro_dir, plata_dir = capas / "oro", capas / "plata"
    oro_dir.mkdir(parents=True)
    plata_dir.mkdir(parents=True)

    trabajo4 = tmp_path / "trabajo4"
    (trabajo4 / "finales").mkdir(parents=True)
    (trabajo4 / "hospitales").mkdir(parents=True)
    modelos4 = tmp_path / "modelos4"
    congelados = tmp_path / "congelados"
    congelados.mkdir(parents=True)

    rng = np.random.default_rng(semilla)
    df_all = _hacer_df_anios(n_total, ANIOS_TODOS, n_hosp=n_hosp, semilla=semilla)
    # En datos reales TIPOALTA es único: hospitalización domiciliaria es siempre un egreso vivo
    es_hd_all = (df_all["MORTALIDAD_BINARIA"].to_numpy() == 0) & (rng.random(n_total) < 0.04)

    des_2024 = None
    sens_partes = []
    for a in ANIOS_TODOS:
        mask = (df_all["ANIO_EGRESO"] == a).to_numpy()
        df_a = df_all.loc[mask].reset_index(drop=True)
        hd_a = es_hd_all[mask]
        des_a = _escribir_plata_y_desenlace_anio(
            plata_dir, oro_dir, df_a, a, hd_a, rng, guardar_desenlace_en_plata=(a != 2024)
        )
        if a == 2024:
            des_2024 = des_a
        sens_partes.append(pl.read_parquet(oro_dir / f"sensibilidad_{a}.parquet"))

    pl.concat(sens_partes).write_parquet(oro_dir / "matriz_sensibilidad.parquet")

    # Matrices Oro 2019-2023 (sin 2024)
    m_1923 = (df_all["ANIO_EGRESO"] <= 2023).to_numpy()
    df_1923 = df_all.loc[m_1923].reset_index(drop=True)
    hd_1923 = es_hd_all[m_1923]
    cols_pred = [*datos.CLAVES, *datos.PREDICTORES_FASE1]

    # Mortalidad (cohorte D completa, incluyendo HD)
    pl.from_pandas(df_1923[cols_pred]).with_columns(
        [pl.col(c).cast(pl.String) for c in datos.CATEGORICAS]
    ).write_parquet(oro_dir / "matriz_mortalidad.parquet")
    pl.DataFrame({
        "ID_EPISODIO": df_1923["ID_EPISODIO"].tolist(),
        "MORTALIDAD_BINARIA": df_1923["MORTALIDAD_BINARIA"].astype("int8").tolist(),
        "ES_HOSP_DOMICILIARIA": hd_1923.astype("int8").tolist(),
    }).write_parquet(oro_dir / "desenlace_mortalidad.parquet")

    # Estadía (cohorte E: sobrevivientes sin HD con estancia >= 1, tope 53)
    e_mask = (df_1923["MORTALIDAD_BINARIA"].to_numpy() == 0) & (~hd_1923) & (df_1923["ESTANCIA_DIAS"].to_numpy() >= 1)
    df_e = df_1923.loc[e_mask].reset_index(drop=True)
    pl.from_pandas(df_e[cols_pred]).with_columns(
        [pl.col(c).cast(pl.String) for c in datos.CATEGORICAS]
    ).write_parquet(oro_dir / "matriz_estadia.parquet")
    pl.DataFrame({
        "ID_EPISODIO": df_e["ID_EPISODIO"].tolist(),
        "ESTANCIA_DIAS_TOPE": np.minimum(df_e["ESTANCIA_DIAS"].to_numpy(), 53).astype("int32").tolist(),
    }).write_parquet(oro_dir / "desenlace_estadia.parquet")

    # Grupos de pares (mitad alta, mitad mediana)
    hosp = sorted(df_all["COD_HOSPITAL"].unique().tolist())
    grupos = ["General de alta complejidad" if i % 2 == 0 else "General de mediana complejidad" for i in range(len(hosp))]
    pl.DataFrame({"anio": [2023] * len(hosp), "cod_hospital": hosp, "grupo_pares": grupos}).write_parquet(
        oro_dir / "hospital_anio.parquet"
    )

    # Reglas rápidas para tests
    from tests.sintetico import reglas_rapidas  # noqa: E402 (desde fase4_modelado)

    filas_info = {
        "mortalidad": len(df_1923),
        "mortalidad_principal": int((~hd_1923).sum()),
        "estadia": len(df_e),
    }
    ruta_reglas = reglas_rapidas(tmp_path / "cfg", filas_info)
    reglas = cargar_reglas(ruta_reglas)
    pares_h = datos.grupos_de_pares(capas)
    semilla_f4 = int(reglas.semilla["maestra"])
    n_hilos = int(reglas.modelos["n_hilos"])
    anio_cal = int(reglas.particion["anio_calibracion"])
    anios_f4 = [*reglas.particion["anios_entrenamiento"], anio_cal]
    variantes = sensibilidades.definir(reglas)

    lgb_params = {
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "num_leaves": 15,
        "min_child_samples": 20,
    }

    factores_tareas = {}
    for tarea in ("mortalidad", "estadia"):
        simple, ampliada = orquestador.tipos(tarea)
        metodo = str(reglas.recalibracion[tarea])
        clase_rec = calibracion.clase_metodo(tarea, metodo)
        df_t = datos.cargar_matriz(capas, tarea, incluir_hd=False)
        ent = np.isin(df_t["ANIO_EGRESO"].to_numpy(), reglas.particion["anios_entrenamiento"])
        cal = df_t["ANIO_EGRESO"].to_numpy() == anio_cal
        tr = df_t[ent]
        c = df_t[cal].reset_index(drop=True)
        y_c = c["y"].to_numpy(float)
        edad_c = c["EDAD_ANIOS"].to_numpy(float)
        anios_c = c["ANIO_EGRESO"].to_numpy()
        bloques = calibracion.bloques_temporales(
            datos.fechas_ingreso(capas, c["ID_EPISODIO"].to_numpy(), anio_cal),
            int(reglas.recalibracion["bloques"]),
        )

        # Elección fija en ampliada
        (trabajo4 / f"eleccion_{tarea}.json").write_text(
            json.dumps({"regla": {"estado": "elegido", "ganador": ampliada}}, indent=1),
            encoding="utf8",
        )

        # Entrenar simple, ampliada y lightgbm
        m_amp = candidatos.entrenar(ampliada, tarea, tr, orquestador._params_candidato(tarea, ampliada, reglas), semilla_f4, n_hilos=n_hilos)
        m_sim = candidatos.entrenar(simple, tarea, tr, orquestador._params_candidato(tarea, simple, reglas), semilla_f4, n_hilos=n_hilos)
        params_lgb_t = lgb_params if tarea == "mortalidad" else {**lgb_params, "objetivo": "poisson"}
        m_lgb = candidatos.entrenar("lightgbm", tarea, tr, params_lgb_t, semilla_f4, n_hilos=n_hilos, n_arboles=20)

        joblib.dump(m_amp, trabajo4 / "finales" / f"{tarea}_{ampliada}.joblib")
        joblib.dump(m_sim, trabajo4 / "finales" / f"{tarea}_{simple}.joblib")
        joblib.dump(m_lgb, trabajo4 / "finales" / f"{tarea}_lightgbm.joblib")

        # Principal congelado (modelo + recalibrador final 2023)
        p_amp = m_amp.predecir(c)
        rec_amp = calibracion.ajustar_final(tarea, metodo, p_amp, y_c, anios_c, anio_cal, edad=edad_c)
        (modelos4 / tarea).mkdir(parents=True, exist_ok=True)
        joblib.dump(m_amp, modelos4 / tarea / "modelo_completo.joblib")
        joblib.dump(rec_amp, modelos4 / tarea / "recalibrador.joblib")

        # Recalibrador sin edad congelado (solo mortalidad)
        if tarea == "mortalidad":
            rec_se = CurvaRiesgo().fit(p_amp, y_c, edad_c)
            joblib.dump(rec_se, congelados / "recalibrador_mortalidad_sin_edad.joblib")

        # OOF 2023 y tablas hospital de referencia (principal, simple, lightgbm, S2, S3)
        oof_amp = calibracion.fuera_de_muestra(p_amp, y_c, bloques, clase_rec, edad=edad_c)
        e_amp, _ = orquestador.esperado_indicador(y_c, oof_amp, reglas)
        t_amp, _ = indicador.tabla_hospital(c["COD_HOSPITAL"].astype(str).to_numpy(), y_c, e_amp, tarea, reglas.indicador, pares_h)
        t_amp.to_parquet(trabajo4 / "hospitales" / f"hospital_2023_{tarea}_{ampliada}.parquet", index=False)

        pd.DataFrame({
            "ID_EPISODIO": c["ID_EPISODIO"].to_numpy(),
            "COD_HOSPITAL": c["COD_HOSPITAL"].astype(str).to_numpy(),
            "y": y_c,
            "EDAD_ANIOS": edad_c,
            "bloque": bloques,
            f"pred_{ampliada}": p_amp,
            f"oof_{ampliada}": oof_amp,
            f"esperado_{ampliada}": e_amp,
        }).to_parquet(trabajo4 / f"oof_2023_{tarea}.parquet", index=False)

        for clave_c, mod_c in (("simple", m_sim), ("lightgbm", m_lgb)):
            p_c = mod_c.predecir(c)
            t_c, _, _, _, _ = orquestador._indicador_variante(tarea, c, p_c, metodo, capas, reglas, pares_h)
            t_c.to_parquet(trabajo4 / "hospitales" / f"hospital_2023_{tarea}_{clave_c}.parquet", index=False)

        for var_s in ("S2_con_nivel_cuidado", "S3_sin_condicionales"):
            v = variantes[var_s]
            df_v = sensibilidades.preparar(v, tarea, capas, df_t, anios_f4, incluir_hd_principal=False)
            ent_v = sensibilidades.mascara_entrenamiento(v, df_v, reglas)
            m_v = candidatos.entrenar(
                ampliada, tarea, df_v[ent_v], orquestador._params_candidato(tarea, ampliada, reglas), semilla_f4, n_hilos=n_hilos, cols=v.cols
            )
            c_v = df_v[df_v["ANIO_EGRESO"].to_numpy() == anio_cal].reset_index(drop=True)
            t_v, _, _, _, _ = orquestador._indicador_variante(tarea, c_v, m_v.predecir(c_v), metodo, capas, reglas, pares_h)
            t_v.to_parquet(trabajo4 / "hospitales" / f"hospital_2023_{tarea}_{var_s}.parquet", index=False)

        # Factores de pares 2023
        factores_tareas[tarea] = {
            "modelo": ampliada,
            "recalibrador": metodo,
            "factores": pares.factores_grupo_con_ic(t_amp, reglas.indicador["grupos_embudo"], replicas=40, semilla=20261213),
        }

    pares.escribir_factores_pares(modelos4 / "factores_pares.json", factores_tareas, reglas)

    # Congelar comparadores
    congelar_comparadores(capas, trabajo4, congelados, ruta_reglas=ruta_reglas, avisar=lambda *_: None)

    # Protocolo y registros sintéticos (todo dentro de tmp_path)
    proto_fake = tmp_path / "PROTOCOLO_sintetico.md"
    proto_fake.write_text("# Protocolo sintético de prueba\n", encoding="utf8")

    ruta_reg_proto = tmp_path / "registro_protocolo.json"
    reg_proto = {
        "fecha": "2026-12-23",
        "lee_2024": False,
        "sha256": {
            str(proto_fake.relative_to(tmp_path).as_posix()): sha256_archivo(proto_fake),
            str(ruta_reglas.relative_to(tmp_path).as_posix()): sha256_archivo(ruta_reglas),
            str((modelos4 / "factores_pares.json").relative_to(tmp_path).as_posix()): sha256_archivo(modelos4 / "factores_pares.json"),
            str((modelos4 / "mortalidad/modelo_completo.joblib").relative_to(tmp_path).as_posix()): sha256_archivo(modelos4 / "mortalidad/modelo_completo.joblib"),
            str((modelos4 / "mortalidad/recalibrador.joblib").relative_to(tmp_path).as_posix()): sha256_archivo(modelos4 / "mortalidad/recalibrador.joblib"),
            str((modelos4 / "estadia/modelo_completo.joblib").relative_to(tmp_path).as_posix()): sha256_archivo(modelos4 / "estadia/modelo_completo.joblib"),
            str((modelos4 / "estadia/recalibrador.joblib").relative_to(tmp_path).as_posix()): sha256_archivo(modelos4 / "estadia/recalibrador.joblib"),
            "recalibrador_mortalidad_sin_edad.joblib": sha256_archivo(congelados / "recalibrador_mortalidad_sin_edad.joblib"),
        },
    }
    ruta_reg_proto.write_text(json.dumps(reg_proto, indent=2), encoding="utf8")

    # Registro de código (sobre el árbol real de código de evaluación, pero guardado en tmp_path)
    ruta_reg_cod = tmp_path / "registro_codigo.json"
    generar_registro_codigo(RAIZ, ruta_reg_cod)

    # Constancia sintética en tmp_path (NUNCA en fase5_evaluacion/revisado/)
    ruta_const = tmp_path / "constancia_profesor.txt"
    ruta_const.write_text(
        "firmante: Profesor Guía (prueba sintética)\n"
        "fecha: 2026-12-23\n"
        "alcance: prueba sintética automatizada de bloqueos\n",
        encoding="utf8",
    )

    return {
        "tmp_path": tmp_path,
        "capas": capas,
        "trabajo4": trabajo4,
        "modelos4": modelos4,
        "congelados": congelados,
        "ruta_reglas": ruta_reglas,
        "ruta_registro_protocolo": ruta_reg_proto,
        "ruta_registro_codigo": ruta_reg_cod,
        "ruta_constancia": ruta_const,
        "desenlace_2024": des_2024,
    }
