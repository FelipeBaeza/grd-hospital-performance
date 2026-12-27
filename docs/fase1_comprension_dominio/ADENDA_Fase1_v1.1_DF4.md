# Adenda a la Fase 1 v1.1: decisiones de la Fase 4 v1.0

Fecha: 7 de diciembre de 2026. Estado: **propuesta, pendiente de ratificar por el profesor guía.** Mientras no se ratifique, rige lo
registrado en `fase4_modelado/config/reglas_fase4.toml` (versión 2.0), que se escribió antes de entrenar.

**Nota del 26-12-2026:** esta adenda corresponde a la Fase 4 v1.0. La regla de elección (DF4-1) y los candidatos (DF4-4) cambiaron en la
Fase 4 v1.1; rige `reglas_fase4.toml` 3.0 y la decisión D18 de la Fase 1 v1.1.

Esta adenda no reemplaza el informe de la Fase 1 v1.1: cambia solo los puntos de abajo. El resto de la Fase 1 v1.1 sigue vigente.

| ID | Qué decía la Fase 1 v1.1 | Qué dice la adenda | Por qué |
|---|---|---|---|
| DF4-1 | El modelo complejo gana si supera al simple en PR AUC por 0,01 | Si el indicador por hospital es equivalente en 2023 (kappa de zonas ≥ 0,80, Spearman del O/E ≥ 0,95, a lo más 2 hospitales cambian de zona) y el simple tiene O/E entre 0,9 y 1,1 en cada grupo de pares del embudo (V4), gana el simple. Si no, gana el de menor log loss (mortalidad) o devianza de Poisson (estadía), siempre que el IC 95 % de la diferencia, remuestreando hospitales, excluya 0; si no lo excluye, gana el simple | Observaciones 1 y 2 del profesor guía (17-11-2026): el PR AUC no mide calibración y el umbral 0,01 no estaba justificado |
| DF4-2 | Sin regla para el nivel nacional de cada año | El esperado de cada año se reescala para que el O/E nacional sea 1 | La mortalidad cambió entre años (4,97 % en 2020; 4,30 % en 2023); el reescalado corrige el nivel, no la forma |
| DF4-3 | — | Se congela el modelo entrenado con 2019–2022 y recalibrado con todo 2023 | Es el que se aplica a 2024 en la Fase 5 |
| DF4-4 | Candidatos sin restringir | Candidatos: regresión logística o de Poisson y LightGBM. XGBoost sale | En la v6 empató con LightGBM y duplicó el tiempo |
| DF4-5 | Vocabularios y tope de estadía con los años de entrenamiento | Se precisa: 2019–2022 | Coherente con DF4-7 |
| DF4-6 | Opción A de traslados (D14) | Se mantiene la opción A; la opción B es la sensibilidad S6, y B2 se lee por grupo de pares | Sin cambio de fondo |
| DF4-7 | Entrenamiento 2019–2022, calibración 2023, prueba 2024 | Se mantiene. Toda cifra de 2023 se mide recalibrada fuera de muestra (5 bloques por fecha de ingreso). 2024 se informa como evaluación con exposición previa | Observaciones 3 y 6 |

Declaración: DF4-1 se propuso después de conocer los resultados de las versiones 6 y 7 en 2023, donde la regresión logística sobrestimó
el riesgo bajo. 2023 no es un año ciego para esta decisión.
