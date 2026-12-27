# Ficha del modelo de estadia (Fase 4 v1.1)

**Qué predice.** Días de hospitalización esperados de un sobreviviente, recortados a 53 días (cohorte E).

**Algoritmo.** poisson_ampliada; árboles: no aplica.
**Hiperparámetros.** {"alpha": 0.0001, "combinaciones": [["GRUPO_CLINICO", "TIPO_INGRESO"], ["GRUPO_CLINICO", "TIPO_PROCEDENCIA"], ["EDAD_ANIOS", "TIPO_PROCEDENCIA"], ["EDAD_ANIOS", "GRUPO_CLINICO"], ["GRUPO_CLINICO", "PROCEDENCIA_AGR"], ["EDAD_ANIOS", "PROCEDENCIA_AGR"], ["EDAD_ANIOS", "ELIX_05"], ["ELIX_14", "GRUPO_CLINICO"], ["ELIX_05", "GRUPO_CLINICO"], ["TIPO_INGRESO", "TIPO_PROCEDENCIA"]], "frecuencia_minima": 200}

**Datos.** Entrenamiento con 2019–2022; elección y recalibración global con 2023 (método: curva_media).

**Reglas.** Huella SHA-256 de reglas_fase4.toml: `d41c757fb779ad70d37bcaa80de198ffb9c25047fd355224d4b3657992578c55`.

**Variables usadas (34).** SEXO, TIPO_INGRESO, TIPO_PROCEDENCIA, PROCEDENCIA_AGR, CIE10_3C, GRUPO_CLINICO, EDAD_ANIOS, ES_FIN_SEMANA, ELIX_01, ELIX_02, ELIX_03, ELIX_05, ELIX_06, ELIX_07, ELIX_08, ELIX_09, ELIX_10, ELIX_11, ELIX_12, ELIX_13, ELIX_14, ELIX_15, ELIX_16, ELIX_17, ELIX_18, ELIX_19, ELIX_20, ELIX_21, ELIX_23, ELIX_27, ELIX_28, ELIX_29, ELIX_30, ELIX_31

**Métricas en 2023, recalibradas fuera de muestra (5 bloques de tiempo).**
- n: 478591
- media_obs: 7.0489
- media_pred: 7.0423
- devianza_poisson: 4.7719
- rmse: 7.5773
- mae: 4.5296
- oe_global: 1.0009
- regla_de_eleccion: equivalentes en 2023; menor pérdida media 2021–2022 para poisson_ampliada (4.934174 frente a 5.025726)

**Límites conocidos.**
- El modelo ajusta por la mezcla de pacientes registrada en el egreso; no por la gravedad al ingreso (sin signos vitales ni laboratorio).
- Las comorbilidades se leen de diagnósticos secundarios del mismo egreso (26 categorías de Elixhauser sin las 5 sospechosas).
- En mortalidad principal se excluyen los egresos a hospitalización domiciliaria (desenlace no observado); en estadía ya estaban fuera desde la Fase 3.
- Recalibración global con 2023; el esperado de cada año se reescala para que el O/E nacional sea 1 (DF4-2).
- El año 2024 no se usó en esta fase. Ya tuvo una apertura previa en octubre de 2026: la Fase 5 lo informa como evaluación fuera de muestra con exposición previa, no como prueba ciega.
