# Decisiones de la Fase 4 tras la revisión del 23 de diciembre de 2026

Registradas el 23 de diciembre de 2026. Son posteriores a ver 2023 y se escriben sin leer 2024 en esta fase. Las exposiciones previas de 2024 están declaradas en la Fase 1 v1.1.

Fuente: revisión del profesor guía del 23-12-2026 sobre la «Respuesta a la revisión del 16 de diciembre». Este registro no cambia los modelos, las reglas (`reglas_fase4.toml` 3.0) ni las salidas de la Fase 4 v1.1. No hay que reentrenar.

## 1. Decisiones del profesor

| Tema | Decisión | Condición |
| --- | --- | --- |
| Corrección para menores de 40 años (mortalidad) | Se acepta | En 2024 se informa el resultado con y sin ella. No se vuelve a cambiar |
| Tipo de ingreso y procedencia | Se mantienen en el modelo | Mostrar qué hospitales cambian al quitarlos |
| Diferencia por edad en estadía | Se acepta como límite, sin corregir | Explicar qué significa y cuántos hospitales tienen muchos pacientes mayores |

## 2. Límites fijos antes de 2024

No se cambian después de ver 2024, sea cual sea el resultado.

| Uso | Límite | Cuándo se fijó |
| --- | --- | --- |
| Equivalencia entre la versión simple y la ampliada | Kappa ≥ 0,80, Spearman ≥ 0,95 y 2 cambios de situación o menos | 23-11-2026 (`revision_profesor_2026-11-17.toml`, commit a52ce1a del paquete de la Fase 4 v7), antes de comparar los modelos por hospital. Se mantuvo en las reglas 2.0 (DF4-1, 6 y 7-12-2026) y 3.0 |
| Concordancia con otro algoritmo (V1) | Kappa ≥ 0,60 | Fase 1, enfoque revisado (04-12-2026) |
| Sensibilidades (V2) | Kappa ≥ 0,60 y al menos dos tercios de los marcados siguen marcados | Fase 1, enfoque revisado (04-12-2026) |
| Estabilidad entre años (V3) | Spearman ≥ 0,70 | Fase 1, enfoque revisado (04-12-2026) |

**Origen** (corregido el 25-12-2026; antes decía que la equivalencia se fijó el 6 y 7 de diciembre). Los criterios responden a problemas documentados; los valores exactos son criterio propio, sin una cita ni un cálculo que los respalde.

- **Equivalencia:** responde a la observación 1 del profesor guía (17-11-2026), que pidió comparar los valores del O/E, el orden y los hospitales fuera de límites. No se encontró por qué se eligieron justo 0,80, 0,95 y 2.
- **V1 y V2:** el kappa reemplaza la regla «80 % en la misma zona» de la enmienda 01 (decisión D6 de la Fase 1). El hallazgo R-02 de la revisión crítica del 09-11-2026 mostró que cerca del 73 % coincide por azar. El 0,60 se fijó conociendo un kappa de 0,57 entre dos cohortes, calculado con 2024. No se encontró por qué se eligió justo 0,60 ni dos tercios.
- **V3:** se fijó cuando ya se conocía una correlación de 0,82 entre 2023 y 2024 con modelos anteriores.

Todos son anteriores a los modelos vigentes, pero posteriores a otros resultados de 2023 y de 2024 con versiones anteriores. Si se cita la escala de Landis y Koch (1977) para el kappa, se debe decir que se agregó después.

## 3. Reglas para aplicar el modelo a 2024 (Fase 5)

1. Modelos: los congelados de la v1.1, sin reentrenar.
2. Mortalidad: el resultado principal lleva la corrección para menores de 40 años. Al lado se informa el resultado sin ella: O/E por tramo de edad, O/E por hospital y hospitales que cambian de situación.
3. No se modifica la corrección según lo que muestre 2024.
4. **Requisito previo, cumplido el 23-12-2026:** el recalibrador sin términos de edad (E0) se ajustó con todo 2023 y quedó congelado sin leer 2024 (`fase5_evaluacion/congelar_sin_edad.py`; SHA-256 `c276f4307d57fd82c30c0248195ba1e1d5ffb9a9e3255a9c8081b07b2be905d8`).

## 4. Marca para los hospitales que dependen de una decisión

Lleva la marca «su situación depende de esta decisión» todo hospital que cambie de situación al agregar el nivel de cuidado al ingreso o al quitar el tipo de ingreso y la procedencia. En 2023 son 9 en mortalidad y 6 en estadía. La marca no cambia su situación en el resultado principal.

## 5. Por qué el nivel de cuidado no está en el modelo

Ingresar a una cama crítica depende en parte de la capacidad y la práctica de cada hospital. Ajustar por eso podría esconder las diferencias que se quieren medir. Es la regla R9 de la Fase 1 y coincide con lo que indica el profesor. Queda como sensibilidad S2.

## 6. Comprobaciones hechas el 23-12-2026 (solo 2023)

- **Situación de los 62 hospitales:** mortalidad, 4 bajo, 57 dentro y 1 sobre; estadía, 7 bajo, 52 dentro y 3 sobre.
- **Mediana complejidad (O/E 0,73):** la sobrestimación en pacientes de menor riesgo no lo explica. En la mitad de mayor riesgo también es 0,73, y al corregir el error por decil nacional de riesgo sigue en 0,73. La causa no se conoce.
- **Edad en estadía:** corregir el patrón movería el O/E de un hospital en 0,009 como máximo. Un hospital de 62 tiene una proporción de pacientes de 70 años o más que supera en 50 % la nacional (25,4 %).

Se repiten con `fase5_evaluacion/comprobaciones_revision_2026_12_23.py` (24-12-2026).

## 7. Pendiente para el informe de la Fase 5

El autor decidió el 23-12-2026 pasar a la Fase 5 e incluir estos puntos en su informe.

| N.º | Qué agregar | Punto de la revisión | Estado |
| --- | --- | --- | --- |
| 1 | Tabla con los 62 hospitales según su situación, una por indicador, al comienzo de los resultados | 2.1 | Conteo listo; falta la tabla |
| 2 | Tabla de los hospitales que cambian con el nivel de cuidado (7) y sin tipo de ingreso ni procedencia (4) en mortalidad: nombre, O/E y situación antes y después. Incluir también estadía (3 y 3) | 2.2 | Datos listos; falta la tabla |
| 3 | Marca de la sección 4 en los resultados | 2.2 | Pendiente |
| 4 | Explicación del nivel de cuidado (sección 5) | 2.2 | Texto listo |
| 5 | Origen y fecha de los límites (sección 2) | 2.3 | Texto listo; falta verificar la cita |
| 6 | Significado de la diferencia por edad en estadía: los hospitales con más pacientes mayores aparecen un poco mejor de lo que son | 1 | Cifras listas |
| 7 | Revisión de la mediana complejidad | 3 | Cifras listas |
| 8 | Regla de 2024 con y sin la corrección por edad (sección 3) | 1 | Registrada; E0 congelado |

**Nombres de hospitales.** El profesor los pide en las tablas. Las salidas del repositorio siguen sin nombres ni códigos: la versión con nombres se genera fuera del repositorio.
