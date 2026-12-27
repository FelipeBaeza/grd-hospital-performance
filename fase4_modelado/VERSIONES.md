# Fase 4: versiones

**La Fase 4 v1.1 (21 de diciembre de 2026) es la única versión vigente de la Fase 4.** La v1.0 completa quedó archivada en `archivo/fase4_v1.0/`. Todo el código activo de `fase4_modelado/` corresponde a la v1.1.

## Qué cambió de la v1.0 a la v1.1

Sustento: revisión del profesor guía del 16 de diciembre de 2026 (`docs/fase4_modelado/DECISIONES_revision_2026-12-16.md`) y rondas exploratorias 1 a 8 (`fase4_exploratorio/logistica_mejorada/`). Las decisiones de la v1.1 se registran en `config/reglas_fase4.toml` (versión 3.0) y son posteriores a ver 2023 (declarado explícitamente en las reglas).

| Tema | v1.0 (archivada en `archivo/fase4_v1.0/`) | v1.1 (vigente) |
|---|---|---|
| Predictores principales | 39 predictores de la Fase 1 v1.1 | 34 predictores (se excluyen las 5 comorbilidades sospechosas `ELIX_04`, `ELIX_22`, `ELIX_24`, `ELIX_25`, `ELIX_26`, que pasan a sensibilidad `con_sospechosas`) |
| Hospitalización domiciliaria (HD) | Incluida en mortalidad principal; excluida en estadía desde la Fase 3 | Excluida de mortalidad principal al entrenar y en 2023 (desenlace no observable); la versión que la incluye pasa a sensibilidad `hospitalizacion_domiciliaria` en ambas tareas (en estadía se agrega con tope de 53 días) |
| Candidatos principales | Logística/Poisson base vs LightGBM (Optuna + estabilidad 5 semillas) | `logistica_simple` vs `logistica_ampliada` (10 combinaciones) en mortalidad; `poisson_simple` vs `poisson_ampliada` (10 combinaciones) en estadía. Sin Optuna ni etapa de estabilidad; LightGBM pasa a sensibilidad con 34 predictores e hiperparámetros de `config/lightgbm_v10.json` |
| Regla de elección | Equivalencia + V4 del simple → pérdida en 2023 con IC bootstrap | Regla única: equivalencia en 2023 (kappa, Spearman, cambios de zona) → menor pérdida media fuera de muestra en 2021–2022; si no son equivalentes, estado `consultar` y detención automática. V4 se informa para ambas versiones y no decide |
| Recalibración (5 bloques OOF) | Platt/factor vs isotónica | `curva_riesgo_edad` en mortalidad (curva spline del logit más términos para 18–29 y 30–39 años) y `curva_media` en estadía (curva spline de `log(mu)`) |
| Factores de pares (E-pares) | Script separado v1.0 (`enmienda_pares.toml` v1.0) | Integrado con v1.1 (`enmienda_pares.toml` v1.1): incluye IC 95 % por remuestreo de hospitales y guarda `modelos/factores_pares.json` en el manifiesto para aplicarlos fijos en el año de prueba |
| Tablas y figuras del anexo | 7 figuras (con copia a `ml_pipeline/figures`) | Agrega `subgrupos_2023_{tarea}.csv`, `combinaciones_{tarea}.csv` y `hospitales_cambian_hd_{tarea}.csv`; 6 figuras (salen ajuste Optuna y estabilidad; entra O/E por edad antes y después de recalibrar) solo en `salidas/figuras/` |

## Resultados de la corrida oficial de la v1.1 (21-12-2026)

G1 a G8 en PASS; 90 pruebas pasan. Carpeta de trabajo: `~/tesis_trabajo/fase4_v1.1` (la de la v1.0 no se tocó). El O/E de los 62 hospitales coincide con las rondas 6 y 8 (diferencia menor que 1e-12).

| | Mortalidad | Estadía |
|---|---|---|
| Modelo principal | logística ampliada | Poisson ampliada |
| Simple frente a ampliada: kappa / cambios de zona | 0,88 / 1 | 1,00 / 0 |
| Pérdida media 2021–2022, simple → ampliada | 0,1374 → 0,1367 | 5,026 → 4,934 |
| Frente a LightGBM: kappa / cambios de zona | 0,90 / 1 | 0,94 / 1 |
| Versión con HD: kappa / cambios de zona | 0,69 / 4 | 0,82 / 3 |
| V3, Spearman del O/E entre 2022 y 2023 | 0,88 | 0,94 |
| Factor del grupo de alta complejidad (IC 95 %) | 1,021 (0,967–1,076) | 1,013 (0,983–1,042) |
| Factor del grupo de mediana complejidad (IC 95 %) | 0,731 (0,647–0,811) | 0,832 (0,729–0,937) |

Lo que no se cumple o hay que declarar:

- **V2 en mortalidad:** no la cumplen S2, con nivel de cuidado (kappa 0,42; 7 cambios), ni S3, sin tipo de ingreso ni procedencia (kappa 0,47; 4 cambios). En la v1.0, S2 tampoco la cumplía y S3 sí. En estadía se cumplen todas con el embudo nacional.
- **V4:** no la cumple el grupo de mediana complejidad en ninguna tarea.
- **Mitad de menor riesgo (mortalidad):** O/E 0,85 (0,75–0,97), con 229 muertes observadas y 268 esperadas.
- **Edad (estadía):** el O/E baja de 1,04 en 18–29 años a 0,94 en 90 y más. La recalibración de estadía no incluye la edad.
- **2023:** se usó para probar los modelos en las rondas 1 a 8, así que sus cifras no son una prueba independiente.
- **Semillas de LightGBM:** no se repitieron, porque LightGBM ya no puede ser el modelo principal.

**Revisión del profesor del 23-12-2026:** acepta la v1.1 sin reentrenar. Las decisiones, los límites fijos antes de 2024 y lo que falta agregar al informe de la Fase 5 están en `docs/fase4_modelado/DECISIONES_revision_2026-12-23.md`.

---

## Historial de la Fase 4 v1.0 (archivada en `archivo/fase4_v1.0/`)

La Fase 4 v1.0 (enfoque revisado, 7 de diciembre de 2026) fue la versión previa de la Fase 4. Se conserva su historial completo como registro de auditoría.

### Por qué existió la v1.0

La revisión senior de la Fase 4 (6 de diciembre de 2026) encontró tres versiones conviviendo: el código v5 en `Tesis/fase4_modelado`, el
código v6 y los scripts v7 (revisión del profesor y enmienda de calibración) en `Tesis_actual/fase4_modelado`, con cohortes distintas
(Fase 3 v5 y v7) y distintas de la Fase 3 v1.0. Además, la Fase 1 v1.1 cambió la pregunta (mortalidad ajustada por riesgo como indicador
principal, estadía como medida de balance) y el profesor guía hizo seis observaciones (17-11-2026). Por eso la Fase 4 se rehízo como v1.0,
sobre la Fase 3 v1.0, con el plan integrado que el autor aprobó el 6 de diciembre de 2026.

### Qué cambió en la v1.0 respecto de v5 / v6 / v7

| Tema | v5 / v6 / v7 | v1.0 |
|---|---|---|
| Datos | Fase 3 v5 o v7 | Fase 3 v1.0: 2.472.702 egresos (mortalidad) y 2.167.748 (estadía), 39 predictores (sin nivel de cuidado) |
| Partición | 2019–2022 / 2023 / 2024 | La misma (DF4-7). 2024 no se lee en esta fase |
| Candidatos | logística o Poisson, lineal, LightGBM, XGBoost | Un simple (logística o Poisson) y LightGBM (DF4-4) |
| Ajuste | maximizaba PR AUC; tasa desde 0,02 | Minimiza log loss o devianza de Poisson (obs. 2); tasa desde 0,005 y valor por pliegue (obs. 5) |
| Elección | PR AUC +0,01 con márgenes de calibración | DF4-1: si el indicador por hospital no cambia (kappa ≥ 0,80, Spearman ≥ 0,95, ≤ 2 cambios de zona) y el simple cumple V4, gana el simple; si no, menor pérdida con IC por hospitales (obs. 1 y 2) |
| Cifras de 2023 | recalibradas con el mismo 2023 (O/E = 1 por construcción) | Recalibradas fuera de muestra, 5 bloques de tiempo (obs. 3) |
| O/E por hospital | no se miraba en la Fase 4 | Embudo, concordancia, V3 y V4 ya en la Fase 4; reescalado anual del esperado (DF4-2) |
| Sensibilidades | ninguna en la Fase 4 | Sin comorbilidades, S1 a S7, S10 a S12 (obs. 4) |
| Semillas | una | Cinco (obs. 5) |
| Integridad | exactitud top-1 del hospital (poco informativa) | Bits por egreso sobre edad y sexo, con y sin condicionales |
| Exhaustividad, ampliación, auditoría | módulos propios | Salen (no los pide el plan v1.0) |

La observación 6 (2024 ya se abrió) no se resuelve en el código: el registro de accesos se conserva completo, G2 comprueba que esta fase
no lo toca, y la Fase 5 informa 2024 como evaluación con exposición previa.

### Enmienda E-pares en la v1.0 (08-12-2026)

- **Momento y gobernanza:** decidida **después de ver los resultados de 2023** y registrada **antes de abrir 2024**. No modificó `config/reglas_fase4.toml` (v2.0) ni ninguna tabla existente de `salidas/`.
- **Conservación del resultado original:** el resultado oficial con embudo nacional se conservó íntegro y se reportó al lado de la lectura por pares.
- **Motivo:** en 2023 el criterio V4 falló para el grupo *General de mediana complejidad* (O/E agregado `0,766` en mortalidad y `0,843` en estadía, fuera de `[0,90; 1,10]`). La evidencia del banco de pruebas exploratorio mostró que el reescalado del esperado por grupo de pares con embudo común (`M1_pares_reescalado`) elimina el sesgo de grupo, evita falsas alarmas si la brecha es artefacto de gravedad no medida, recupera sensibilidad en alta complejidad al reducir `tau2` (`0,0240 -> 0,0195` en mortalidad; `0,0101 -> 0,0083` en estadía), y domina a los embudos separados (`M2`) y a la clasificación puntual (`M3`/`M4`).
- **Ratificación de D7 (Fase 1 v1.1):** esta enmienda ratificó la decisión D7 de la Fase 1 v1.1, separando alta y mediana complejidad para la lectura del embudo mientras se informa explícitamente la brecha agregada entre ambos grupos.

### Correcciones posteriores a la corrida oficial de la v1.0 (13 y 14-12-2026)

- **Privacidad (G8):** se corrigió `modelado/privacidad.py` para detectar conteos de 1 a 9 escritos como decimal (`"2.0"`), en `observado` y reconstruibles por `razon_oe * esperado`, y se agregó `suprimir_tabla_conteos()`. En `calibracion_deciles_2023_mortalidad.csv` se ocultaron `observado` y `razon_oe` de los deciles 1 a 3 (2, 4 y 9 muertes).
- **Integridad (G3):** se regularizó el clasificador multiclase auxiliar con parada temprana interna (2022) y calibración de temperatura; en `integridad_identificacion_hospital.csv` (65 hospitales, 98.468 egresos de 2023) los 39 predictores pasaron a `+0,426` bits y sin condicionales a `+0,282` bits.
- **Registro de accesos de la Fase 3:** se agregó guarda de sesión en `conftest.py` de Fase 3 y Fase 4 para proteger `registro_accesos.csv` y se retiraron las 2 filas espurias creadas por un fixture de prueba de la Fase 3.
- **Verificación final v1.0 (14-12-2026):** G1 a G8 en PASS; 83 pruebas de la Fase 4 y 83 de la Fase 3 en verde.

### Versiones anteriores a la v1.0 (no vigentes)

- Código y salidas v5: archivados en `archivo/fase4_v5/`.
- Código v6 y scripts v7: en `Tesis_actual/fase4_modelado` (no se usan).
- Informes v5 y v6 y plan anterior: en `docs/fase4_modelado/` como referencia histórica.
