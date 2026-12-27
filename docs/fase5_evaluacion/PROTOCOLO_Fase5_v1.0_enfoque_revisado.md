# Protocolo de la Fase 5 v1.0 (enfoque revisado)

**Estado: aprobado por el autor el 23 de diciembre de 2026.** Su huella SHA-256 está en `fase5_evaluacion/revisado/registro_protocolo.json`. Un cambio posterior es una enmienda declarada. Se escribe antes de aplicar la Fase 4 v1.1 a 2024.

## 1. Qué se evalúa

Los modelos congelados de la Fase 4 v1.1, sin reentrenar ni ajustar nada con 2024. La Fase 5 de octubre y noviembre evaluó otros modelos (LightGBM) y otra cohorte: queda como historial.

| Pieza | Archivo | SHA-256 (inicio) |
| --- | --- | --- |
| Modelo de mortalidad, logística ampliada | `fase4_modelado/modelos/mortalidad/modelo_completo.joblib` | `3f92d79e39ee` |
| Recalibrador con corrección de menores de 40 (principal) | `fase4_modelado/modelos/mortalidad/recalibrador.joblib` | `9c92c897dbe7` |
| Recalibrador sin esa corrección | `recalibrador_mortalidad_sin_edad.joblib` (carpeta de trabajo de la Fase 5) | `c276f4307d57` |
| Modelo de estadía, Poisson ampliada | `fase4_modelado/modelos/estadia/modelo_completo.joblib` | `d190e718a65f` |
| Recalibrador de estadía | `fase4_modelado/modelos/estadia/recalibrador.joblib` | `2f5b1388d7a4` |
| Factores por grupo de hospitales | `fase4_modelado/modelos/factores_pares.json` | `5f32b86a1bc6` |

El recalibrador sin corrección se ajustó el 23-12-2026 solo con 2023 (`fase5_evaluacion/congelar_sin_edad.py`).

## 2. Qué valor tiene 2024

2024 **no es una prueba ciega**. Un prototipo se evaluó en él el 27-09-2026 y el enfoque anterior lo abrió el 19-10 y el 04-11-2026, además de los accesos declarados en `fase5_evaluacion/documentos/INCIDENTES.md`. Los modelos v1.1 no se entrenaron ni recalibraron con 2024, pero sus autores ya conocían resultados de ese año con otros modelos. Se informa como evaluación en un año posterior con exposición previa. No decide nada: ningún resultado de 2024 cambia el modelo, la cohorte ni los límites.

## 3. Cohorte de 2024

Las mismas reglas de la Fase 3 y la Fase 4 v1.1: adultos hospitalizados, sin MDC 14 ni 15, sin traslados salientes ni desenlace desconocido, sin filas repetidas ni COVID-19 principal. Mortalidad sin hospitalización domiciliaria. Estadía solo con sobrevivientes de 1 día o más, sin hospitalización domiciliaria y con tope de 53 días.

## 4. Qué se informa

**Resultado principal**
1. Hospitales bajo, dentro y sobre lo esperado, en mortalidad y en estadía, con las reglas del embudo de la Fase 4 (500 egresos o más, 10 eventos esperados o más, grupos generales de alta y mediana complejidad).
2. O/E nacional **antes** del ajuste anual, que muestra si el modelo se desfasó, y después de él.
3. Marca en los hospitales cuya situación depende del nivel de cuidado, o del tipo de ingreso y la procedencia.

**Calidad del modelo**
4. Discriminación, pérdida, pendiente y O/E por grupo de riesgo, edad y comorbilidades, con IC 95 %.
5. Mortalidad con y sin la corrección de menores de 40 años: O/E de 18–29 y 30–39 años, y hospitales que cambian de situación.

**Estabilidad**
6. O/E por hospital de 2023 frente a 2024.
7. Lectura por grupo de hospitales con los factores fijos de 2023.
8. Sensibilidades: versión simple, LightGBM, con nivel de cuidado y sin tipo de ingreso ni procedencia, todas entrenadas con 2019–2022.

## 5. Límites fijos

| Criterio | Límite | Si no se cumple |
| --- | --- | --- |
| O/E nacional antes del ajuste anual | 0,90 a 1,10 | Se declara desfase; no se recalibra |
| Pendiente de calibración (mortalidad) | 0,80 a 1,20 | Se declara |
| Concordancia con otro algoritmo (V1) | Kappa ≥ 0,60 | Se declara |
| Sensibilidades (V2) | Kappa ≥ 0,60 y dos tercios de los marcados siguen marcados | Se declara y se marcan los hospitales |
| Estabilidad entre años (V3) | Spearman ≥ 0,70 | Se declara |
| O/E por grupo de hospitales (V4) | 0,90 a 1,10 | Se declara y se informa la lectura por grupo |
| Corrección de menores de 40 años | El IC 95 % del O/E de cada tramo incluye el 1 | Se declara que no se confirmó en 2024 |

Son los límites de la Fase 1 y la Fase 4, salvo el último, que se propone aquí: es la misma condición con que se eligió la corrección en 2023. Origen de los límites: `docs/fase4_modelado/DECISIONES_revision_2026-12-23.md`.

## 6. Orden de trabajo

1. Escribir el código y probarlo solo con 2023: debe reproducir las cifras de la Fase 4 v1.1.
2. Aprobar este protocolo y registrar las huellas del protocolo, del código y de los modelos.
3. Autorizar por escrito la lectura de 2024, con la constancia del profesor guía **antes** de abrir. En octubre llegó después (incidente I-10).
4. Leer 2024 una vez, con el cortafuegos de la Fase 3, y dejar el acceso registrado.
5. Calcular, verificar e informar. Un error de código posterior se corrige y se declara como incidente.
6. Redactar el informe, con los pendientes de la revisión del 23 de diciembre.

## 7. Privacidad

Las salidas del repositorio no llevan nombres ni códigos de hospital, ni conteos de 1 a 9. La versión con nombres para el profesor se genera fuera del repositorio.
