# Fase 3: versiones

**La Fase 3 v1.0 (enfoque revisado, 5 de diciembre de 2026) es la única versión vigente de la Fase 3.** Todo lo que está en esta carpeta
corresponde a ella. Ningún informe, tabla o cifra de las versiones anteriores se usa en las fases siguientes.

## Por qué hay una sola versión

La revisión senior de la Fase 3 (5 de diciembre de 2026, hallazgo F3-01) encontró tres versiones conviviendo: el código v5 en la carpeta
`Tesis/fase3_preparacion`, el código v7 en `Tesis_actual/fase3_preparacion` y el informe v7.1, con cifras de cohortes distintas entre sí y
distintas de la Fase 2 v1.0. Además, la Fase 1 v1.1 y la Fase 2 v1.0 cambiaron la pregunta (mortalidad intrahospitalaria ajustada por
riesgo como indicador principal, estadía como medida de balance; desde el 26-12-2026 las dos son indicadores, sin cambios en los datos de esta
fase, que ya prepara ambas cohortes). Por eso la Fase 3 se rehízo como v1.0 en una sola línea, con la misma
numeración y las mismas reglas que la Fase 2 v1.0.

## Qué cambió en la v1.0

| Hallazgo | Cambio |
|---|---|
| F3-01 | Una sola versión: este código. Las anteriores pasan al historial (`docs/historial/fase3/`). |
| F3-02 | `NIVEL_CUIDADO_INGRESO` sale del modelo principal (R9/D3): 39 predictores. Queda solo en `matriz_sensibilidad.parquet` (S2). La puerta P4 falla si vuelve a una matriz. |
| F3-03 | Sin EX12: los entrantes enlazados quedan en la cohorte principal (opción A de D14). Nueva regla EX10: COVID-19 como diagnóstico principal (D15). La opción B de D14 es la sensibilidad S6 (`enlaces.py`). |
| F3-04 | Oro trae lo que piden la medida de balance y las sensibilidades: archivo de sensibilidades (S2, S4, S11, S12, C2, C3), cohorte y desenlace de la opción B (S6), marca de hospitalización domiciliaria (S7) y tabla hospital-año (B2 a C3, grupo de pares, primer año con GRD, volumen). |
| F3-05 | Vocabularios y tope de estadía se aprenden solo con los años de entrenamiento. Desde la configuración 3.1 (06-12-2026, decisión DF4-7) la partición es la original de la Fase 1 v1.1: entrenamiento 2019–2022, calibracion 2023, prueba 2024. Entre el 05 y el 06-12-2026 la v1.0 usó el diseño anidado (2019–2021); ninguna corrida oficial se hizo con él. |
| F3-06 | Los roles de TIPOALTA son los de la Fase 1 v1.1 (`docs/fase1_comprension_dominio/tipoalta_roles_v1.0.csv`; `config/tipoalta_roles.csv` es copia idéntica y una prueba lo comprueba). |
| F3-07 | Numeración de pasos de la Fase 2 v1.0: EX01 a EX10, con EX07b. |
| F3-10 | El catálogo marca el volumen mínimo con el criterio de la Fase 1 v1.1: 500 egresos en D (C en 2024). |
| F3-11 | Las filas repetidas (Q15) salen en EX09, antes de D. |
| — | Plata: el identificador centinela no se usa; diagnósticos informados sin centinelas; `N_DX_SEC_10`; `ROL_ESTANCIA` y `ES_DERIVACION` en el desenlace. |
| — | Puertas: P3 compara la cascada y la opción B con la Fase 2 v1.0 cifra por cifra; nueva P9 compara la tabla hospital-año con `v1_hospital_indicador.csv`. |

F3-08 (informe Word de la Fase 3 v1.0) se cerró el 27-12-2026. Pendiente que no depende del código: F3-09 (el sello de 2024 sigue siendo de procedimiento: se documenta como limitación).

## Estado de la corrida oficial (06-12-2026, configuración 3.1)

La corrida completa de la Fase 3 v1.0 (configuración 3.1) se ejecutó el 6 de diciembre de 2026 y pasó las 9 puertas (`salidas/tablas/tabla_verificacion.csv`):
- P1–P2: 5.808.535 filas leídas en Bronce y Plata (1 línea rechazada en 2022; 129 columnas en 6 archivos).
- P3: 98 de 98 cifras de cascada y 54 de 54 cifras de opción B coinciden exactamente con la Fase 2 v1.0; la cascada cuadra en todos los años.
- P4–P7: 39 predictores en Oro sin `NIVEL_CUIDADO_INGRESO`, 0 lecturas de 2024 en esta corrida, 0 hallazgos de privacidad, vocabularios y tope de 53 días aprendidos solo con 2019–2022.
- P8–P9: 83/83 pruebas en PASS (`pytest_resumen.json`), 56 de 56 archivos Parquet idénticos por SHA-256 en dos corridas completas (`determinismo.json`, pico de RAM 4,2 GB) y 4.470 de 4.470 celdas hospital-año idénticas a `v1_hospital_indicador.csv`.

## Medición del 27-12-2026: embarazo sin parto

EX03 saca el MDC 14, que contiene solo partos. Los abortos y las hospitalizaciones del embarazo o del posparto están en el MDC 13 y siguen en
las cohortes (217.614 egresos de D en 2019–2023). `medicion_embarazo_2023.py` los quita de 2023 y vuelve a clasificar los hospitales con las
predicciones guardadas de la Fase 4 v1.1: ninguno de los 62 cambia de situación, en mortalidad ni en estadía
(`salidas/tablas/medicion_embarazo_2023.csv`). No cambia la cohorte ni los modelos y no lee 2024.

## Cifras de aceptación (2019–2023, de la Fase 2 v1.0)

- Cohorte D: 2.472.702 egresos; cohorte E: 2.167.748; cohorte C: 2.692.569.
- Opción B de D14: 2.479.166 egresos y 113.608 fallecidos (opción A: 113.365).
- Están en `config/cifras_referencia_fase2_v1.csv` y `config/cifras_referencia_fase2_v1_traslados.csv`. La puerta P3 exige coincidencia exacta.

## Historial (no vigente)

| Versión | Dónde quedó | Estado |
|---|---|---|
| Código v5, umbrales 1.0–1.1 | historial de git de `Tesis/fase3_preparacion` | reemplazado por la v1.0 |
| Código v7, umbrales 2.0, informe v7.1 (cohorte con EX12: D 2.537.454) | `Tesis_actual/fase3_preparacion` y `docs/historial/fase3/` | reemplazado por la v1.0 |
| Enmienda 02 y variante de la segunda revisión (`run_cohortes_revision.py`, EX11, EX12) | `Tesis_actual` | reemplazado por la v1.0 |

## Corrección de la referencia de la Fase 2 (06-12-2026)

En la primera corrida de la Fase 2 v1.0, el paso EX08 de 2020 era 18.929 y el período 2019–2023 sumaba 108.209, pero en 2020 los pasos de D
no cuadraban: D (428.653) menos EX07, EX07b, EX08 y E dejaba 4 egresos sin paso (egresos vivos de D con estadía desconocida, porque la
condición de EX08 quedaba nula cuando faltaba la estadía). La Fase 3 v1.0 los contó en EX08 (18.933 y 108.213) y corrigió
`config/cifras_referencia_fase2_v1.csv` antes de la corrida oficial. **Corregido también en la Fase 2 v1.0 el 06-12-2026:** `fase2_eda/eda/fase2_v1.py` ya cuenta esos 4 egresos en EX08 y `fase2_eda/salidas/fase2_v1/completo/tablas/v1_cascada.csv` publica 18.933 en 2020 y 108.213 en 2019–2023; D, E y las demás cifras coinciden sin cambios.

## Archivos que quedaron de versiones anteriores

`config/cifras_referencia_cascada.csv` y `config/cifras_referencia_cola_estancia.csv` son cifras de la Fase 2 v8 (enfoque anterior). La v1.0
no las lee; la referencia vigente es `config/cifras_referencia_fase2_v1.csv`. Se pueden borrar sin efecto.
