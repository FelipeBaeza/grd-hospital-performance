# Fase 1: versiones del informe y desviaciones

Este documento cumple la etapa 0.2 del plan de corrección (hallazgo H-03). Dice qué versión de la Fase 1 sirve
como pre-registro y cuál es una enmienda posterior. Después lista cada decisión que cambió, con su fecha y con si
el cambio se decidió antes o después de abrir 2024. Las horas son UTC.

## 1. Qué versión es qué

| Documento | Fecha verificable | Qué es | Por qué |
|---|---|---|---|
| Informe de seminario (`docs/00_propuesta_seminario/informe.pdf`) | 03-08-2026 | **Pre-registro de objetivos y criterios** | Fija los criterios de aceptación (PR AUC mayor que la logística, BSS > 0, pendiente 0,8–1,2, O/E 0,95–1,05), la partición temporal y las sensibilidades prometidas. Es anterior a todo uso de los datos de 2024 |
| Fase 1 del 27-09-2026 (`docs/historial/fase1/2026-09-27_github/`) | PDF del 26-09 a las 23:31; publicado en GitHub el 27-09 a las 20:33 | **Pre-registro verificable de la Fase 1** | GitHub fija la hora de publicación (commit `58d23a4`). Salió 25 minutos antes de que el prototipo se evaluara en 2024 (incidente I-01) |
| Fase 1 versión 2 (`docs/historial/fase1/Informe_Fase1_v2_original.pdf`) | Sin fecha verificable (PDF exportado de Google Docs) | **Versión de diseño anterior a la v3** | Por su contenido es anterior a la Fase 2 completa: usa estimaciones de la muestra de desarrollo y deja las decisiones para «la Fase 2» y el profesor guía. Es la base de la v3, la v4 y la v6. No sirve como prueba de fecha |
| Fase 1 v3 (`docs/historial/fase1/Informe_Fase1_v3_actualizado.docx`) | Se guardó por última vez el 19-10 a las 21:36, después de la apertura | **Versión de trabajo previa a la consolidación** | Su contenido refleja el diseño anterior a la apertura (por ejemplo, los traslados entrantes excluidos). Pero se escribió entre el 05-10 y el 19-10, después de I-01, y su fecha de guardado es posterior a la apertura. Sirve como referencia del diseño, no como prueba de fecha |
| Protocolo de la Fase 5 v1.0 (`fase5_evaluacion/config/protocolo_fase5.toml`) | 19-10-2026 12:16:38 (huella `5624bdae…`) | **Pre-registro de la evaluación** | Fija la regla de veredicto, el volumen mínimo, el embudo y la apertura única, 48 minutos antes de abrir 2024 |
| Fase 1 v4 (`docs/historial/fase1/Informe_Fase1_v4_consenso.docx`) | Archivo del 19-10 a las 22:53. Su texto cita resultados de la Fase 5 de 2024 | **Enmienda posterior a la apertura** | Adopta como decisiones del proyecto lo que ya se había ejecutado. En los traslados entrantes da como motivo que excluirlos «obligaría a… repetir el examen de 2024» |
| Fase 1 v5 (`docs/historial/fase1/Informe_Fase1_v5.docx`) | 21-10-2026 | Versión explicativa breve | Explica lo que se ejecutó, sin tomar decisiones nuevas. Reemplazada por la v6 |
| Fase 1 v6 (`docs/fase1_comprension_dominio/Informe_Fase1_v6.docx`; desde el 04-12-2026 también en `docs/historial/fase1/Informe_Fase1_v6.1_enfoque_anterior.docx` en su revisión 6.1 del 09-11-2026) | 25-10-2026 (v6.1: 09-11-2026) | **Último informe del enfoque anterior; vigente hasta el 04-12-2026** | Restaura la estructura y el texto de la versión 2 y corrige lo que ya no se aplica, con cifras del repositorio. No toma decisiones nuevas. Incorpora la revisión técnica del profesor guía (24-10-2026); las observaciones que la Fase 2 ya había resuelto se responden en el informe de la Fase 2 (v6, sección 9; desde el 26-10-2026, v7, sección 12). La tabla de cambios respecto de la versión 2 y la respuesta a cada observación del profesor estuvieron en los anexos A y B hasta el commit `6321de3`; se quitaron el 25-10-2026 a pedido del autor, igual que el aviso a FONASA de los valores con forma de RUT (decisión 11) |
| Fase 1 v1.1, enfoque revisado (`docs/fase1_comprension_dominio/Informe_Fase1_v1.1_enfoque_revisado.docx`) | 04-12-2026 | **Informe vigente (enfoque revisado)** | Enmienda de la v1.0 después de la revisión senior de la Fase 2 (sección 5) |
| Fase 1 v1.0, enfoque revisado (`docs/historial/fase1/Informe_Fase1_v1.0_enfoque_revisado.docx`) | 04-12-2026 | Primera versión del enfoque revisado; reemplazada por la v1.1 el mismo día | Reinicia la numeración por el cambio de enfoque (sección 4). Es un documento de diseño, posterior a las dos aperturas de 2024: no es pre-registro. Todo análisis nuevo que exige usa el diseño anidado |

**Por qué el pre-registro es la versión del 27-09 y no la v3.** El plan de corrección proponía restituir la v3. Al
revisar las fechas se ve que la v3 no puede probar que es anterior a la apertura. Además, se escribió después de
que un prototipo se evaluara en 2024 (I-01). La versión del 27-09 tiene una fecha que un tercero (GitHub) confirma
y es anterior a todo contacto con el desenlace de 2024.

**Por qué hay una v6.** La v5 resumía la Fase 1 en pocas páginas y perdió la estructura de la versión 2, que el autor
prefiere: las 129 columnas por categoría, las etapas del pipeline, la cohorte, los modelos, el indicador y el marco
legal, en lenguaje simple. La v6 recupera ese texto y lo corrige según lo ejecutado. Las correcciones de contenido
son las mismas desviaciones de la tabla siguiente; las demás son cifras medidas en lugar de estimadas, errores de
numeración y el estado legal de la Ley 21.719 al 25-10-2026.

## 2. Desviaciones: qué cambió, cuándo y con qué efecto

Tipo: **aclaración** (documenta algo ya decidido o ejecutado, sin cambiar el diseño) o **desviación** (se aparta de
lo pre-registrado).

| # | Tema | Pre-registro | v3 (versión de trabajo) | v4 y lo ejecutado | Cuándo se decidió el cambio | Tipo | Efecto en los resultados | Qué hace la enmienda 01 |
|---|---|---|---|---|---|---|---|---|
| 1 | **Traslados entrantes** (decisión 16) | Informe de seminario: excluidos | Se marcan pero «no entran a los modelos ni al O/E» | Incluidos en las cohortes D y E y en el O/E, ajustados por `TIPO_PROCEDENCIA` | Las Fases 3 y 4 los incluyeron el 18-10, antes de abrir, sin que una puerta lo detectara. La Fase 5 lo declaró (D9). La v4 lo adoptó después de abrir, con un motivo que cita el examen de 2024 | Desviación de ejecución, formalizada después | Ninguno en las cifras: el pipeline estaba congelado. En la exploración, entre el 94 y el 100 % de los hospitales conserva su zona sin ellos | Análisis 2.6: el indicador sin traslados entrantes |
| 2 | **Sensibilidad sin 2020–2021** (decisión 17) | Seminario y Fase 1 del 27-09: «se realizará» | «El plan no incluye análisis de sensibilidad» | La Fase 5 (D4) la dejó fuera. La v4 la rebaja a «planificada, sin resultados» | Se retiró en la v3, antes de abrir. La v4 la reformuló después | Desviación: análisis prometido que no se hizo | No hay resultado del proyecto. En 2024, el capítulo XXII (COVID-19) tiene O/E 0,58. En la exploración, entre el 95 y el 100 % de los hospitales conserva su zona | Análisis 2.2 |
| 3 | **Sensibilidad sin las 5 categorías sospechosas de Elixhauser** (decisión 8) | La lista de decisiones pendientes (06-10) la proponía | «Rechazo» | «Retirada; se declara como limitación» | En la v3 (sin fecha verificable); la v4 lo confirma | Desviación: salvaguarda retirada | Hallazgo H-02. En la exploración el PR AUC baja 0,028 y entre el 91 y el 100 % de los hospitales conserva su zona | Análisis 2.1 |
| 4 | **Rastreo de traslados salientes** (decisión 13) | Seminario: censurados; alta anticipada declarada | «Verde: viable; rastrear dentro de 2021–2024» | Retirado: quedan censurados y se muestra la tasa de traslado por hospital | La Fase 3 no lo implementó (antes de abrir). La v4 lo formalizó después | Desviación justificada: el identificador cambia entre 2020 y 2021 | El sesgo de alta anticipada no se corrige (H-06) | No se reanaliza; queda como limitación. La tasa de traslado se muestra como condición de lectura (3.1) |
| 5 | **Variables condicionales** (decisión 2) | Seminario: solo CIE-10 en bruto | Servicio, especialidad y derivado: «Rechazado». El nivel de cuidado al ingreso queda permitido | Excluye esas tres; incluye el nivel de cuidado. Agrega `PROCEDENCIA_AGR` (dos niveles de procedencia), como en la Fase 3 | Fase 3, antes de abrir | Aclaración: alinea el texto con lo ejecutado | Hallazgo H-10. Sin las 4 condicionales, el ranking de mortalidad cambia (ρ 0,80 y 0,89): es la única variante del modelo que no cumple la regla | Análisis 2.3; decisión clínica pendiente |
| 6 | **Validación clínica** (decisión 12) | — | «Generar un informe para un médico pero seguir con las fases» | «Conseguir una contraparte clínica antes de la Fase 3»; no se consiguió | — | Desviación pendiente | Nadie validó clínicamente EX03, la procedencia ni el nivel de cuidado | Fuera de la enmienda 01: las correcciones de cohortes van en la enmienda 02 |
| 7 | **Aprobación del profesor guía y cartas a FONASA** | La Fase 1 del 27-09 deja cada decisión para que el profesor la apruebe o la rechace | «Falta la confirmación del profesor guía en cada una»; cartas a FONASA pendientes | «El profesor otorgó plena libertad»; «se descartó enviar cartas a FONASA y adjuntar una constancia del profesor». En cambio, `DECISIONES_FASE5.md` deja la constancia pendiente | Después de abrir (v4) | Desviación de gobernanza: aprobación sin registro escrito | Ninguno en las cifras; afecta la credibilidad del pre-registro | Etapa 0.4: constancia del profesor (Partes A a C) |
| 8 | **Tope de estadía en el percentil 99** (53 días) | Lista de pendientes (06-10): definir la regla solo con 2019–2022 | Sin sección propia | Sección 10.4 y decisión 7 | Fase 3 (18-10) y protocolo v1.0 (`tope_dias = 53`), antes de abrir | Aclaración | Ninguno | — |
| 9 | **Volumen mínimo** (decisión 6) | Seminario: «número suficiente» | 500 egresos y 10 muertes esperadas, «para confirmar» | Adoptado, «con muertes esperadas en todas las fases». La Fase 3 había usado muertes observadas | Protocolo v1.0 (`min_esperado = 10`), antes de abrir | Aclaración | Ninguno: la Fase 5 usó muertes esperadas | — |
| 10 | **Nombres de hospitales** (decisión 10) | — | «Pendiente definir» / «Aceptado» | Solo códigos, sin nombres | Fase 5 (D6), el 19-10 | Aclaración | Ninguno. Los códigos DEIS no anonimizan (H-18) | — |
| 11 | **Qué no es el indicador** (§11.4) | Seminario §4.3 y §5.2 | Sin sección | Sección nueva | v4 | Aclaración | Ninguno | — |
| 12 | **Qué pasa si un criterio falla en 2024** (§12) | Versión 2 (§12): si el modelo no supera a la logística en 2024, el modelo final es la logística | Igual | El protocolo de la Fase 5 v1.0 mantuvo un «plan B» (logística o línea base congeladas) que se activaría con el resultado de 2024 | Pre-registrado el 19-10, antes de abrir. Lo señaló el profesor guía (observación O1, 24-10) | Desviación de diseño: usa 2024 para elegir, contra la regla R7 | Ninguno: no se activó, porque los siete criterios se cumplieron | La v6 de la Fase 1 fija que en 2024 solo se reporta; los análisis posteriores usan el diseño anidado |
| 13 | **Nombres de hospitales en la plataforma** (decisión 10; E2 del plan de la Fase 6) | — | «Pendiente definir» | Solo códigos (fila 10). **El 08-11-2026 el autor decidió mostrar el nombre** en la plataforma de la Fase 6, desde `Hospitales.csv`; los hospitales sin nombre en el catálogo no se muestran (hoy, el 200717) | 08-11-2026, después de las dos aperturas de 2024; no toca modelos ni la evaluación | Desviación | Ninguno en cifras. Cambia lo que ve el usuario: el riesgo de leer el indicador como ranking es mayor; se mantiene el orden por código y las advertencias. FONASA no ha respondido sobre las condiciones de publicación por hospital | — |

## 3. Cómo leer esta tabla

- Lo único que cambió el análisis respecto de lo pre-registrado son las filas 1 a 4. Las cuatro se decidieron
  **en la ejecución** (Fases 3 a 5) y la v4 las formalizó después de abrir 2024. Ninguna cambió una cifra ya
  calculada, pero no deben presentarse como decisiones previas.
- La enmienda 01 (`fase5_evaluacion/documentos/ENMIENDA_01.md`) convierte las filas 1, 2, 3 y 5 en análisis
  declarados, con una regla de lectura fijada antes de correrlos.
- Las filas 6 y 7 dependen de terceros: el profesor guía (constancia) y una contraparte clínica.

## 4. Enfoque revisado: versión 1.0 (04-12-2026)

El 03-12-2026 el autor cambió el enfoque del proyecto. La Fase 1 se reescribió y su numeración parte de nuevo en la
**versión 1.0 (enfoque revisado)**. Las versiones 2 a 6.1 quedan como historial del enfoque anterior y no se modifican.

**Qué cambió.**

- **Problema y usuario.** Antes: comparar el desempeño entre hospitales. Ahora: señalar dónde priorizar la revisión
  clínica, para equipos de calidad y gestión (D1).
- **Indicadores.** Antes: mortalidad y estadía con igual peso. Ahora: la mortalidad es el indicador principal y la
  estadía forma parte de una medida de balance que vigila el alta o el traslado anticipados (D2, D5).
- **Regla R9.** Lo que depende de la capacidad o la práctica del hospital no ajusta el modelo principal: el nivel de
  cuidado al ingreso pasa a la sensibilidad S2 (D3). Responde al hallazgo H-10 (fila 5 de la tabla 2).
- **Validez del indicador.** Se agregan los criterios V1 a V4 (kappa, estabilidad entre años, calibración por grupo
  de pares), que reemplazan la regla del 80 % de hospitales en la misma zona (D6).
- **Plataforma.** Solo códigos y acceso restringido hasta la respuesta de FONASA y la revisión ética (D9). Revierte la
  desviación 13.
  **Actualización del 31-12-2026:** el autor decidió mostrar nombre y código, con consulta abierta y cuenta solo para
  administradores. La respuesta de FONASA y la revisión ética siguen pendientes y se solicitarán antes de abrir la
  plataforma en internet. Falta la ratificación del profesor guía.

**Cómo se protege la evaluación.** La v1.0 se escribió después de explorar los datos y de abrir 2024 dos veces con
el enfoque anterior. Por eso no es un pre-registro. Todo análisis nuevo que exige se registra con fecha y código
antes de correrlo y se evalúa en el diseño anidado (entrenar 2019–2021, elegir 2022, evaluar 2023). 2024 se informa
solo como dato secundario.

**Decisiones por ratificar.** D3 a D9 requieren la aprobación del profesor guía y, cuando corresponde, de la
contraparte clínica. El detalle está en la sección 16 del informe y en `decisiones_v1.0.csv`.

**Archivos de la v1.0.** Los archivos de configuración anteriores no se modifican, para no romper el código que los
lee. Se agregan versiones nuevas con sufijo `_v1.0`:

| Archivo anterior | Archivo v1.0 | Qué cambia |
|---|---|---|
| `config/fase1_spec.json` | `config/fase1_spec_v1.0.json` | Variables del modelo principal (39), diseño anidado, criterios V1–V4, medida de balance, sensibilidades S1–S10, plataforma restringida y una sola lista de comorbilidades que pueden ser complicaciones |
| `decisiones_pendientes.csv` | `decisiones_v1.0.csv` | Decisiones D1–D13 con su estado |
| `reglas_variables.csv` | `reglas_variables_v1.0.csv` | El nivel de cuidado y el ingreso crítico pasan a SENSIBILIDAD; las variables de estructura del hospital pasan a DESCARTAR; la procedencia hospitalaria y el tipo de actividad pasan a FILTRO_COHORTE |
| `tipoalta_roles.csv` | `tipoalta_roles_v1.0.csv` | Alinea con la enmienda 03: la hospitalización domiciliaria cuenta como egreso vivo en mortalidad; alta voluntaria y fuga entran en estadía. Agrega la columna de medida de balance |

Hasta que el código de las Fases 3 a 6 lea los archivos `_v1.0`, los resultados existentes corresponden al enfoque
anterior.

## 5. Enmienda 1.1 del enfoque revisado (04-12-2026)

La revisión senior de la Fase 2 encontró cinco puntos donde la v1.0 no resistía los datos o quedaba incompleta. Se corrigieron en la v1.1,
antes de implementar nada:

| Punto | v1.0 | v1.1 | Por qué |
|---|---|---|---|
| Umbrales de lectura (D5) | Percentiles 10 y 90 entre todos los generales | Por año y nivel de complejidad | Los de mediana complejidad derivan 8,2 % frente a 3,1 %: quedarían marcados por su papel en la red |
| Institutos (D7) | Embudo aparte | Cada uno contra su propia historia | Con 3 institutos no se puede estimar la variación entre hospitales |
| COVID-19 (D15) | Sin regla | U07 principal fuera; S11 sin U07 en ninguna posición | NHS Digital excluye esta actividad del SHMI desde julio de 2020 |
| Traslados (D14) | Salientes fuera y entrantes enlazados fuera | Opción A o B, a decidir por el profesor | Sacar a la vez al saliente y al entrante enlazado dejaba esas muertes fuera de todo hospital. La opción B es la decisión 13 aprobada el 02-11-2026 |
| Reingreso (B4) | Solo desde 2021 | 2019–2020 y 2021–2024, dentro de cada régimen | El identificador es estable dentro de cada régimen |

Se agregan las sensibilidades S11 (sin U07 en ninguna posición), S12 (Elixhauser con las 10 primeras posiciones, D16) y S13 (topes por GRD,
declarada no factible). Los archivos `config/fase1_spec_v1.1.json` y `decisiones_v1.1.csv` reemplazan a los de la v1.0; `reglas_variables_v1.0.csv`
y `tipoalta_roles_v1.0.csv` siguen vigentes.

## 6. Ajuste del enfoque sobre la v1.1 (26-12-2026)

El autor modificó la v1.1 sin crear una versión nueva. El texto anterior está en git (commit `ba1c895`).

| Punto | Antes | Ahora | Por qué |
|---|---|---|---|
| Producto (D17) | Un sistema que genera el indicador de mortalidad | Una plataforma web; los modelos y los indicadores son su núcleo | Es una tesis de desarrollo y así lo planteó el informe de seminario |
| Estadía (D2) | Solo medida de balance | Indicador propio junto a la mortalidad, y también parte de la medida de balance | Que exista el IEMA no hace innecesario el indicador: usa otro ajuste y otra referencia |

No cambian los datos, los modelos, los límites ni el protocolo de la Fase 5, que ya evalúan los dos indicadores. El ajuste es posterior a
ver los resultados de 2023 y anterior a aplicar los modelos vigentes a 2024.

## 7. Ajuste de los modelos sobre la v1.1 (26-12-2026)

El autor actualizó la v1.1 en el mismo archivo para que coincida con la Fase 4 v1.1, que el profesor guía aceptó el 23-12-2026.

| Punto | Antes | Ahora |
|---|---|---|
| Variables (D11) | 39: 8 basales y 31 comorbilidades | 34: salen las 5 comorbilidades que pueden ser complicaciones, que pasan a S1 |
| Modelos (D18) | Regresión, LightGBM y XGBoost | Regresión logística y de Poisson ampliadas; la versión simple y LightGBM son comparación |
| Elección | Mejora de 0,01 en PR AUC | Equivalencia por hospital en 2023 y, si se cumple, menor pérdida en 2021 y 2022 |
| Hospitalización domiciliaria (D18) | Egreso vivo en mortalidad | Fuera de mortalidad; se incluye en S7 |
| Recalibración | Platt y factor único | Curva en los dos modelos, más dos términos para menores de 40 años en mortalidad |
| V1 y S10 | Frente a la regresión logística | Frente a LightGBM (y la versión simple en S10) |
| Diseño de 2023 | Entrena 2019–2021, elige 2022 | Elige con 2021 y 2022, entrena 2019–2022 y recalibra fuera de muestra |

Estas decisiones son posteriores a ver los resultados de 2023. No cambian los modelos, los límites ni el protocolo de la Fase 5.
