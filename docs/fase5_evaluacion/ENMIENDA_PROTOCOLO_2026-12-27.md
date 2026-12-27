# Enmienda del protocolo de la Fase 5 v1.0 (27 de diciembre de 2026)

**Estado: aprobada por el autor el 27 de diciembre de 2026, antes de aplicar los modelos vigentes a 2024.** Fuente: revisión del profesor guía de la misma fecha, sección 2. El protocolo v1.0 no se modifica; esta enmienda lo completa y prevalece donde difieran.

No cambia los modelos, los recalibradores, la cohorte, los límites ni el código. Las cuatro reglas se responden con salidas que el programa ya produce.

## 1. Mortalidad con y sin la corrección para menores de 40 años

Se informa:

1. el O/E de cada hospital con la corrección y sin ella, y cuántos cambian de situación;
2. para 18–29 y 30–39 años: egresos, muertes observadas, muertes esperadas y O/E con intervalo de 95 %, con la corrección y sin ella.

Se mantiene la condición de que el intervalo incluya el 1, pero cumplirla no basta para decir que la corrección sirve: con pocas muertes el intervalo es ancho. Se dirá además si el O/E de cada tramo queda más cerca de 1 con la corrección o sin ella. El resultado principal lleva la corrección en cualquier caso.

## 2. Ajuste anual

Es una multiplicación: todos los casos esperados del año se multiplican por un mismo número, para que el O/E del país sea 1. El número es el O/E nacional antes del ajuste. No cambia el modelo ni el orden de los hospitales. En el ensayo con 2023 fue 1,0002 en mortalidad y 1,0009 en estadía. Se informará el de 2024 para cada indicador.

## 3. Origen de los demás límites

Todos son decisión propia, sin un cálculo que fije el valor exacto.

| Límite | Cuándo se fijó | Qué se conocía |
| --- | --- | --- |
| Pendiente entre 0,80 y 1,20 | Informe de seminario, 03-08-2026 | Ningún resultado de 2024 |
| O/E por grupo entre 0,90 y 1,10 | Fase 1, 04-12-2026 | Resultados de 2023 y 2024 con modelos anteriores |
| O/E nacional entre 0,90 y 1,10 | Protocolo, 23-12-2026 | Lo mismo, y los resultados de 2023 de los modelos vigentes |
| Correlación de 0,70 entre dos años | Fase 1, 04-12-2026 | Correlación de 0,82 en mortalidad y 0,88 en estadía entre 2023 y 2024, con modelos anteriores |
| Dos tercios de los hospitales marcados | Fase 1, 04-12-2026 | Resultados de 2023 y 2024 con modelos anteriores |

El informe de seminario pedía un O/E nacional entre 0,95 y 1,05. El rango vigente es más amplio. En 2024 se informará si se cumple cada uno.

## 4. Qué se concluye de cada hospital

La situación se calcula tres veces con 2024: con el modelo principal, con el nivel de cuidado (S2) y sin tipo de ingreso ni procedencia (S3).

| Resultado | Cómo se informa |
| --- | --- |
| Bajo lo esperado en las tres | Bajo lo esperado |
| Sobre lo esperado en las tres | Sobre lo esperado |
| Dentro de lo esperado en las tres | Dentro de lo esperado |
| Cambia en alguna, o no se puede clasificar en alguna | «Resultado que depende del modelo», sin conclusión sobre el hospital |

La última fila incluye a los hospitales que el modelo principal deja dentro de lo esperado. En la salida del programa corresponde a la columna `depende_decision`. La regla se aplica aunque el kappa de S2 o S3 no cumpla su límite, y ese incumplimiento también se informa.

En 2023 el resultado sería: mortalidad, 1 bajo, 51 dentro, 1 sobre y 9 que dependen del modelo; estadía, 6 bajo, 50 dentro, 0 sobre y 6 que dependen del modelo.

**Comparación con hospitales del mismo grupo.** Los casos esperados de cada hospital se multiplican por el factor de su grupo, fijado con 2023, y se aplica el mismo embudo. Factores: alta complejidad, 1,021 en mortalidad y 1,013 en estadía; mediana complejidad, 0,731 y 0,832. No se recalculan con 2024. Es un complemento: el resultado principal es la comparación nacional, y una diferencia entre ambas se informa sin cambiarlo.

## 5. Lectura de 2024

1. La evaluación se corre una sola vez y se informan todos los resultados, también los que no cumplan los límites.
2. Después no se modifican el modelo, la corrección ni los límites. Un error de programación se corrige y se informan los resultados antes y después.
3. 2024 no es una prueba ciega. Con modelos anteriores ya se conocía que:
   - el O/E nacional era 0,98 en mortalidad y 0,96 en estadía;
   - 11 de 69 hospitales quedaban fuera de lo esperado en cada indicador;
   - la correlación del O/E entre 2023 y 2024 era 0,82 en mortalidad y 0,88 en estadía;
   - 12 de 69 hospitales cambiaban de situación en mortalidad según cómo se definiera la cohorte.
