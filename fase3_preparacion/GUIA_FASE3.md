# Fase 3 – Preparación de los datos (guía de la carpeta)

> **Fase 3 v1.0 (enfoque revisado, 5 de diciembre de 2026). Es la única versión vigente.** El código v5, el código v7, los umbrales
> 1.0 a 2.0 y el informe v7.1 son historial (ver `VERSIONES.md`). Nada de esas versiones se usa en las Fases 4 y 5.

Sigue a la Fase 1 v1.1 (`docs/fase1_comprension_dominio/Informe_Fase1_v1.1_enfoque_revisado.docx`) y a la Fase 2 v1.0
(`docs/fase2_comprension_datos/Informe_Fase2_v1.0_enfoque_revisado.docx`). La corrida completa de la configuración 3.1 se ejecutó el
6 de diciembre de 2026 con las 9 puertas (P1 a P9) en PASS (`salidas/tablas/tabla_verificacion.csv`). El informe es `docs/fase3_preparacion_datos/Informe_Fase3_v1.0_enfoque_revisado.docx`.

## Cómo ejecutar
Antes: haber corrido la Fase 2 v1.0 (`fase2_eda/run_fase2_v1.py`), porque la puerta P9 compara con su `v1_hospital_indicador.csv`.
```
pip install -r requirements.txt            # polars, pyarrow, numpy, matplotlib, pytest
python -m pytest                           # 83 pruebas con datos sintéticos
python run_fase3.py --data-root <carpeta con GRD_PUBLICO_<año>.txt> --capas <carpeta de trabajo>
python generar_figuras.py --capas <carpeta de trabajo>
```
Opciones: `--etapas bronce,plata,cohortes,oro,hospital,catalogo,verificacion`, `--anios 2019,2020`, `--sin-pytest`, `--sin-determinismo`.
Las capas (Bronce, Plata, cohortes, Oro, sellado) se escriben en `--capas`, nunca en esta carpeta: tienen datos por egreso.

## Etapas
| Etapa | Qué hace | Archivos (en `--capas`) |
|---|---|---|
| bronce | lee los archivos tal como vienen, sin perder filas | `bronce/` |
| plata | tipos, fechas, edad, roles de TIPOALTA de la Fase 1 v1.1, desenlace aparte; 2024 a `sellado/` | `plata/`, `sellado/` |
| cohortes | cohortes A a E (pasos EX01 a EX10 y EX07b, como la Fase 2 v1.0) y enlaces: opción B de D14, salientes, reingresos | `cohortes/cohorte_<año>`, `cohortes/enlaces_<año>` |
| oro | 39 predictores, matrices, desenlaces separados, sensibilidades | `oro/` |
| hospital | tabla hospital-año (grupo de pares, primer año con GRD, volumen, B2 a C3): **uso interno** | `oro/hospital_anio*.parquet` |
| catalogo | catálogo hospital-año publicable (conteos suprimidos o redondeados) | `salidas/tablas/catalogo_*` |
| verificacion | tablas de resumen, determinismo, pruebas y las 9 puertas | `salidas/tablas/tabla_verificacion.csv` |

## Cohorte (única)
EX01 GRD no agrupable · EX02 recién nacidos · EX03 todo el MDC 14 (solo partos; los abortos y el embarazo sin parto están en el MDC 13 y se mantienen, ver `medicion_embarazo_2023.py`) → **A** · EX04 menores o edad desconocida → **B** · EX05 no es
hospitalización → **C** · EX06 salientes y sin desenlace conocido (hospitalización domiciliaria = egreso vivo) · EX09 filas repetidas
(Q15) · EX10 COVID-19 principal (U07) → **D** · EX07 fallecidos · EX07b hospitalización domiciliaria · EX08 estadía 0 o desconocida → **E**.

Cifras de aceptación (2019–2023, deben coincidir con la Fase 2 v1.0; puerta P3): C 2.692.569, D 2.472.702, E 2.167.748; opción B de
D14: 2.479.166 egresos y 113.608 fallecidos.

## Lo que la Fase 4 recibe (carpeta `oro/`)
- `matriz_mortalidad.parquet` (cohorte D) y `matriz_estadia.parquet` (cohorte E): claves + 39 predictores (edad, sexo, fin de semana,
  tipo de ingreso, procedencia y procedencia agrupada, diagnóstico principal en 3 caracteres, capítulo y 31 Elixhauser).
  **Sin `NIVEL_CUIDADO_INGRESO`** (R9/D3).
- `desenlace_mortalidad.parquet` (con `ES_HOSP_DOMICILIARIA` para S7), `desenlace_estadia.parquet` (con el tope),
  `desenlace_mortalidad_opcion_b.parquet` (S6; las filas se toman de `oro_predictores_<año>` con `EN_COHORTE_D_B`).
- `matriz_sensibilidad.parquet`: nivel de cuidado (S2), DX4 y código de desenlace (S4, C2), U07 principal y en cualquier posición (S11),
  Elixhauser con 10 posiciones (S12), traslado entrante (C3).
- `linea_base_<año>.parquet`: conteos de comorbilidad y de diagnósticos (no son predictores).
- `hospital_anio.parquet` y `hospital_anio_indicadores.parquet`: uso interno (llevan el código del hospital).
- SPLIT (partición de la Fase 1 v1.1, DF4-7): entrenamiento 2019–2022, calibracion 2023, prueba 2024 (sellado; no es ciega: exposición previa declarada).

## Puertas (todas deben dar PASS)
P1 Bronce · P2 Plata · P3 Cascada igual a la Fase 2 v1.0 (cascada y opción B) · P4 Oro con 39 predictores y sin variables prohibidas ni de
sensibilidad · P5 Sellado de 2024 · P6 Privacidad de las salidas · P7 Sin fuga (vocabularios y tope aprendidos con 2019–2022) ·
P8 Reproducibilidad (pruebas y dos corridas idénticas) · P9 Tabla hospital-año igual a la Fase 2 v1.0.

## Reglas que el código hace cumplir
1. El desenlace de 2024 va a `sellado/`, no se agrega y solo se abre con `FASE3_AUTORIZA_DESENLACE_2024` (cada intento queda en `registro_accesos.csv`).
2. Vocabularios y tope de estadía (percentil 99) se aprenden solo con 2019–2022.
3. Las filas de cada capa cuadran con la anterior; ningún egreso se elimina sin un paso de la cascada.
4. Valores imposibles se anulan y se cuentan; nunca se imputan.
5. Salidas sin RUT, fechas completas ni celdas de 1 a 9 casos (supresión primaria y complementaria).
6. Severidad, peso y riesgo de mortalidad del GRD no pasan a Plata ni a Oro; el nivel de cuidado no entra al modelo principal.

## Otros
- `catalogo_deis.py` arma `config/tipo_establecimiento.csv` (grupo de pares y primer año con GRD) desde la Base de Establecimientos del DEIS.
- `prep/sello_cripto.py`: sello criptográfico para un año de prueba nuevo (F3-09: el sello de 2024 es de procedimiento).

## Estado de la corrida oficial (06-12-2026) y pendientes
- **Ejecutada (configuración 3.1, `salidas/tablas/tabla_verificacion.csv`):** P1 a P9 en PASS — 5.808.535 filas leídas en Bronce y Plata (1 línea rechazada en 2022); 98 de 98 cifras de cascada y 54 de 54 de opción B idénticas a la Fase 2 v1.0 (P3); 39 predictores en Oro sin `NIVEL_CUIDADO_INGRESO` (P4); 0 lecturas de 2024 en esta corrida (P5); 0 hallazgos de privacidad (P6); vocabularios y tope de 53 días aprendidos solo con 2019–2022 (P7); 83/83 pruebas y 56/56 archivos idénticos por SHA-256 en dos corridas completas con pico de 4,2 GB de RAM (P8); 4.470/4.470 celdas hospital-año idénticas a `v1_hospital_indicador.csv` (P9). *(Nota: `salidas/tablas/tiempos_etapas.csv` solo registra `oro`, `hospital` y `catalogo` porque esa ejecución reutilizó las tres capas previas ya presentes en `--capas`.)*
- **Pendiente:** recabar la ratificación formal del profesor guía de D3 a D9 y D14 a D16. La Fase 4 v1.0 ya se entrenó sobre estas capas el 07–08-12-2026.
