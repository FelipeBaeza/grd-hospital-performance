# Guía de la Fase 4 v1.1 (Modelado)

La Fase 4 v1.1 es la **única versión vigente** de la Fase 4. La v1.0 completa queda archivada en `archivo/fase4_v1.0/` (ver `VERSIONES.md`).

## Qué hace, en una frase

Entrena dos versiones paramétricas por tarea (`logistica_simple` y `logistica_ampliada` en mortalidad; `poisson_simple` y `poisson_ampliada` en estadía) con los 34 predictores sin comorbilidades sospechosas sobre 2019–2022, evalúa su equivalencia en el indicador hospitalario de 2023 recalibrado fuera de muestra, elige el modelo principal con la regla única registrada en `config/reglas_fase4.toml` (versión 3.0), corre sensibilidades (incluyendo LightGBM, hospitalización domiciliaria y las cinco comorbilidades sospechosas), calcula los factores de pares de 2023 y congela todo para la Fase 5. El desenlace de 2024 **no se lee** en esta fase.

## Antes de correr

1. La Fase 3 v1.0 debe estar corrida, con P1 a P9 en PASS (`../fase3_preparacion/salidas/tablas/tabla_verificacion.csv`).
2. `pip install -r requirements.txt` (ya no se usa Optuna ni XGBoost).
3. Elige una carpeta de trabajo **nueva y fuera** de `Tesis/` (por ejemplo `~/tesis_trabajo/fase4_v11`). Ahí quedan los modelos intermedios y las tablas por hospital con código DEIS. Si la carpeta ya contiene un `contrato.json` con otra huella de reglas, el programa se detiene sin escribir nada. El programa también rechaza una carpeta de trabajo dentro de `salidas/`.
4. `salidas/` y `modelos/` deben empezar vacías antes de la corrida oficial.

## Cómo correr (por tramos)

Cada etapa guarda cada ajuste y retoma lo que ya está hecho si se corta:

```
CAPAS=<carpeta --capas de la Fase 3>
TRABAJO=~/tesis_trabajo/fase4_v11

python run_fase4.py --capas "$CAPAS" --trabajo "$TRABAJO" --etapas contrato pliegues
python run_fase4.py --capas "$CAPAS" --trabajo "$TRABAJO" --etapas finales eleccion calibracion
python run_fase4.py --capas "$CAPAS" --trabajo "$TRABAJO" --etapas sensibilidades
python run_fase4.py --capas "$CAPAS" --trabajo "$TRABAJO" --etapas integridad congelar
python run_fase4.py --capas "$CAPAS" --trabajo "$TRABAJO" --etapas verificacion
python run_pares.py --capas "$CAPAS" --trabajo "$TRABAJO"
python generar_figuras.py
```

Para una sola tarea: `--tareas mortalidad`. Para algunas sensibilidades: `--variantes lightgbm hospitalizacion_domiciliaria`.
`FASE4_MUESTRA=0.05` corre con una fracción de filas para probar código; G7 falla si está definida, así que la corrida oficial va sin ella.

## Etapas

| Etapa | Qué hace |
|---|---|
| `contrato` | Comprueba Fase 3 en PASS, filas completas y de mortalidad principal (sin hospitalización domiciliaria), 34 predictores, huellas SHA-256 de entradas, reglas y registro de accesos. Se detiene si algo no coincide o si `--trabajo` pertenece a otra huella de reglas. |
| `pliegues` | Evalúa las versiones simple, ampliada y constante en los dos pliegues hacia adelante (2019–2020 → 2021 y 2019–2021 → 2022). Guarda cada ajuste y el modelo del pliegue 2 (reutilizado en V3). Escribe `combinaciones_{tarea}.csv` con los nombres clínicos. |
| `finales` | Entrena simple y ampliada con 2019–2022, genera las predicciones crudas de 2023 y las predicciones fuera de muestra de 2022 con los modelos del pliegue 2. |
| `eleccion` | Recalibra 2023 fuera de muestra en 5 bloques temporales (`curva_riesgo_edad` en mortalidad y `curva_media` en estadía), aplica el ajuste nacional, calcula el embudo, concordancia, V4 informativo para ambas versiones y la regla única v1.1. Si no son equivalentes, deja estado `consultar` y se detiene con un mensaje claro. |
| `calibracion` | Del modelo elegido: deciles, grupos de pares, O/E nacional por año (DF4-2), V3 (2022 → 2023) y coherencia clínica por edad y número de comorbilidades (de 26). |
| `sensibilidades` | Corre las variantes registradas (`simple`, `lightgbm` con hiperparámetros de `config/lightgbm_v10.json`, `hospitalizacion_domiciliaria`, `con_sospechosas`, `sin_comorbilidades`, `S2`–`S6`, `S11`, `S12`), escribe la tabla anónima `hospitales_cambian_hd_{tarea}.csv` (numeración estable `H01`...) y la tabla del anexo `subgrupos_2023_{tarea}.csv`. |
| `integridad` | Evalúa cuánta información sobre el hospital aportan los 34 predictores (con y sin condicionales) más allá de edad y sexo, y calcula las contribuciones por variable. |
| `congelar` | Verifica reproducibilidad exacta con un segundo entrenamiento y una recarga, ajusta el recalibrador final con todo 2023, genera `modelos/factores_pares.json` con IC 95 % por remuestreo de hospitales, fichas y `modelos/manifiesto.json` con huellas SHA-256. |
| `verificacion` | Ejecuta `pytest` y recalcula desde lo escrito las ocho puertas G1 a G8. |

## Lectura por pares (`run_pares.py`)

Aplica la Enmienda E-pares (`config/enmienda_pares.toml` v1.1) leyendo solo el trabajo de la v1.1: calcula los factores por grupo de pares con IC 95 % por remuestreo de hospitales, compara el embudo nacional con la lectura por pares en V1, V2, V3, V4 y robustez, escribe las tablas `salidas/tablas/pares_*.csv` y `pares_resumen.md`, y guarda `modelos/factores_pares.json` para aplicarlos fijos en el año de prueba.

## Puertas

G1 entrada íntegra (34 predictores y cohorte) · G2 2024 sin leer en la Fase 4 y registro de accesos intacto · G3 lista blanca e integridad (`34 predictores`) · G4 comparación justa (mismos pliegues y mismas filas para simple y ampliada) · G5 elección declarada (regla aplicada de nuevo desde lo escrito) · G6 calibración en 2023 fuera de muestra · G7 reproducibilidad · G8 congelamiento y privacidad (incluye `factores_pares.json` en el manifiesto y cero hallazgos de privacidad o identificadores en `salidas/`).

## Qué queda dónde

- `config/reglas_fase4.toml` (versión 3.0): reglas congeladas de la v1.1.
- `config/lightgbm_v10.json`: hiperparámetros y número de árboles de LightGBM heredados de la v1.0 para la sensibilidad.
- `config/enmienda_pares.toml` (versión 1.1): parámetros de la lectura por grupo de pares.
- `salidas/tablas/` y `salidas/figuras/`: solo agregados (sin códigos de hospital ni conteos 1–9 de personas).
- `modelos/`: artefactos congelados para la Fase 5 (`modelo_completo.joblib`, `recalibrador.joblib`, `ficha_modelo.md`, `factores_pares.json` y `manifiesto.json`).
- Carpeta de trabajo: todo lo que contiene filas por egreso o códigos DEIS.

## Año de prueba

Esta fase no lee el desenlace de 2024 (G2). La apertura previa de octubre de 2026 se conserva íntegra en el registro de accesos de la Fase 3 y se declara en la Fase 5 como evaluación fuera de muestra con exposición previa.
