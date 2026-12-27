# Nota para el profesor guía: modelo principal de mortalidad y estadía

13 de diciembre de 2026, corregida el 15 de diciembre de 2026 · Felipe Baeza Muñoz

Sin las cinco comorbilidades dudosas, la regresión logística L2s y LightGBM dan el mismo indicador en los 62 hospitales: kappa de 0,93, Spearman de 0,995 y 1 hospital cambia de zona. Propongo L2s como modelo principal de mortalidad, con recalibración flexible, y LightGBM como análisis de sensibilidad (junto con L5s). En un solo hospital el O/E difiere más de 0,05 entre L2s y LightGBM: 1,28 con L2s y 1,18 con LightGBM (diferencia de 0,108), y queda dentro de lo esperado con los dos. En estadía ocurre lo mismo con una regresión de Poisson mejorada, que queda a menos de 0,05 de LightGBM en todos los hospitales.

## Propósito y advertencias

Esta nota responde a la revisión técnica del 9 de diciembre de 2026 y pide su opinión antes de rehacer la Fase 4.

- **Son pruebas exploratorias.** Se hicieron aparte de la corrida oficial, sin cambiar su código, sus reglas ni sus salidas. Están en `fase4_exploratorio/logistica_mejorada/`.
- **Se decidieron después de ver 2023.** En cada prueba, la versión se eligió solo con 2019–2022 y 2023 se usó al final. Aun así, 2023 se miró varias veces, así que estas decisiones deben declararse como posteriores a ese año. La evaluación en 2024, en la Fase 5, será una evaluación con exposición previa y no una prueba ciega.
- **No se leyó 2024.**
- **Controles:** cada prueba reprodujo antes el resultado oficial. La regresión logística dio las mismas predicciones que la de la Fase 4, y LightGBM sin las cinco comorbilidades, el mismo log loss y el mismo O/E por hospital que la sensibilidad S1.

## Qué se acepta de la revisión

- **La elección de LightGBM no se sostiene.** El cuarto criterio falla igual en los dos modelos: en los hospitales medianos, 0,764 con la regresión logística y 0,766 con LightGBM. Con 552.817 egresos, el intervalo del segundo paso excluye el cero casi para cualquier diferencia.
- **Las cinco comorbilidades sospechosas salen del modelo principal:** ELIX_04, ELIX_22, ELIX_24, ELIX_25 y ELIX_26.
- **La comparación nacional es la principal en 2023.** La de pares queda como resultado complementario, y su factor de 2023 se aplica sin cambios en 2024.
- **Correcciones de forma:** los 62 hospitales suman 543.372 egresos (los 552.817 incluyen 3 institutos y 3 hospitales pediátricos). El modelo final no se detiene con 2023: usa un número fijo de árboles, el promedio de los dos pliegues más un 10 % (3.357). La tabla de decisiones separará la comparación con pares, decidida después de ver 2023.

## Prueba 1: regresión logística mejorada

Con todas las variables, la regresión logística de la Fase 4 fallaba en grupos clínicos: O/E de 1,24 en ingresos programados, 1,42 entre los 18 y 29 años y 0,85 sin comorbilidades. Por eso un hospital de alta complejidad, con 71 % de ingresos programados, pasaba de 0,99 con LightGBM a 1,34 con la logística.

Se probaron versiones con lo que usan los indicadores oficiales y la literatura: interacciones fijadas de antemano, un modelo por grupo clínico (como el SHMI inglés y el HSMR holandés) e interacciones sugeridas por un modelo de árboles (Levy y O'Malley, 2020). La versión se eligió solo con los pliegues 2021 y 2022, y entre opciones a menos de 0,2 % se prefirió la más simple.

| Versión | Qué agrega | Log loss en los pliegues |
| --- | --- | --- |
| L0 (Fase 4) | Edad como curva, 31 comorbilidades | 0,1345 |
| L2 | Curva de edad y número de comorbilidades según el tipo de ingreso | 0,1342 |
| L5 | L2 + 5 interacciones sugeridas por LightGBM, entrenado solo con 2019–2020 | 0,1336 |
| L4 | L2 + un modelo por grupo clínico con 300 muertes o más | 0,1333 |

Ganó L5, porque L4 la mejoraba en menos de 0,2 %. En 2023, L5 bajó la mayor diferencia de O/E frente a LightGBM de 0,35 a 0,12, y los hospitales con una diferencia mayor que 0,05, de 4 a 1. Pero su segunda interacción usaba ELIX_25 (trastornos hidroelectrolíticos), que es una de las cinco comorbilidades sospechosas. Por eso la comparación válida es la de la prueba 2.

## Prueba 2: los dos modelos sin las cinco comorbilidades sospechosas

Sin esas cinco comorbilidades, el indicador ya no depende del modelo. Se repitió la elección de la prueba 1 con 34 predictores. En los pliegues ganó L5s: L2 más 10 interacciones sugeridas por LightGBM, la mayoría del grupo clínico con la edad, el tipo de ingreso o una comorbilidad. Se compararon L2s y L5s con LightGBM S1, que tiene los mismos hiperparámetros y árboles que la sensibilidad oficial. La primera tabla compara los modelos con recalibración de Platt; la segunda, con la recalibración elegida para cada modelo en la prueba 3 frente a LightGBM S1 con la suya (Platt por tramo).

| Frente a LightGBM S1, en 2023 (con Platt) | Logística L2s | Logística L5s |
| --- | --- | --- |
| Mayor diferencia de O/E | 0,056 | 0,028 |
| Hospitales con diferencia mayor que 0,05 | 1 | 0 |
| Kappa de zonas / cambios de zona | 0,93 / 1 | 0,93 / 1 |
| Spearman del O/E | 0,994 | 0,997 |
| Log loss (LightGBM S1: 0,1229) | 0,1271 | 0,1262 |
| AUC (LightGBM S1: 0,903) | 0,894 | 0,896 |

| Con la recalibración elegida | L2s (Platt por tramo) | L5s (curva del logit) |
| --- | --- | --- |
| Mayor diferencia de O/E | 0,108 | 0,054 |
| Segunda mayor diferencia | 0,044 | 0,031 |
| Hospitales con diferencia mayor que 0,05 | 1 | 1 |
| Kappa / cambios de zona | 0,93 / 1 | 0,93 / 1 |
| Spearman | 0,995 | 0,997 |
| Log loss (LightGBM S1: 0,1228) | 0,1265 | 0,1258 |
| Columnas del modelo | 956 | 1.695 |

- **La gran diferencia de la prueba 1 venía de las comorbilidades sospechosas.** En el hospital de la prueba 1, con 71 % de ingresos programados, LightGBM pasó de 0,99 a 1,16 sin ellas (con Platt); L5s quedó en 1,18 y L2s, a 0,056 de LightGBM. Con la recalibración elegida, ese mismo hospital es el de la diferencia de 0,108 (1,28 con L2s y 1,18 con LightGBM S1), y queda dentro de lo esperado con los dos. Parte de la ventaja de LightGBM venía de usar códigos que pueden ser complicaciones del propio hospital.
- **Entre L2s y L5s ningún hospital cambia de zona:** con sus recalibraciones elegidas, kappa es 1,00 y la mayor diferencia de O/E es 0,054.
- **Sin las cinco comorbilidades, LightGBM pierde la mayor parte de su ventaja.** Su log loss con Platt sube de 0,1185 a 0,1229, y la distancia con L5s baja a 2,6 %.
- **Por paciente, LightGBM sigue siendo algo mejor,** pero en el indicador hospitalario cambia la zona de un solo hospital de 62 (kappa 0,93) y, salvo en ese hospital con 71 % de ingresos programados, el O/E difiere a lo más en 0,044 con L2s y en 0,031 con L5s. Según el criterio de su observación 1, corresponde la regresión logística.
- **Los hospitales medianos dan entre 0,744 y 0,751 con los tres modelos.** El hallazgo no depende del modelo.

## Prueba 3: recalibración flexible por tramo de riesgo

La recalibración flexible corrige la sobrestimación del riesgo bajo, pero casi no cambia el O/E de los hospitales medianos. Sin las cinco comorbilidades, los tres modelos sobrestimaban el riesgo en la mitad de menor riesgo. Se compararon cuatro métodos, todos ajustados con cuatro partes de 2023 y medidos en la quinta: Platt, isotónica, Platt sobre una curva del logit, y Platt por tramo (menos de 2 %, 2 a 10 % y 10 % o más). La regla, fijada antes de ver los resultados, fue adoptar un método flexible solo si bajaba el log loss y el error por deciles frente a Platt.

| Sin las cinco comorbilidades | Log loss | Mitad de menor riesgo (O/E) | Medianos (O/E) | Medianos con riesgo < 10 % (O/E) |
| --- | --- | --- | --- | --- |
| L2s con Platt | 0,1271 | 0,48 | 0,744 | 0,67 |
| L2s con Platt por tramo (elegido) | 0,1265 | 0,97 | 0,750 | 0,65 |
| L5s con Platt | 0,1262 | 0,53 | 0,744 | 0,65 |
| L5s con curva del logit (elegido) | 0,1258 | 0,93 | 0,750 | 0,61 |
| LightGBM S1 con Platt | 0,1229 | 0,63 | 0,749 | 0,66 |
| LightGBM S1 por tramo (elegido) | 0,1228 | 0,94 | 0,751 | 0,65 |

- **El riesgo bajo queda corregido** en los tres modelos: la mitad de menor riesgo pasa a un O/E de 0,93 a 0,97.
- **La diferencia de los medianos no se explica por la sobrestimación del riesgo bajo.** Con L2s, su O/E pasa de 0,744 a 0,750, y en sus egresos con riesgo menor a 10 % sigue en 0,65 (0,61 con L5s y 0,65 con LightGBM S1). La sobrestimación afecta a todos los hospitales en proporción parecida, así que corregirla casi no cambia su O/E relativo.
- **El cambio frente a Platt es acotado en cada hospital:** su O/E se mueve frente a Platt a lo más 0,07 con L2s (0,05 con L5s) y ningún hospital cambia de zona.
- **Con la recalibración, L2s se acerca a LightGBM en los subgrupos:** en ingresos programados queda en 1,02 contra 0,96 (0,99 con L5s). El error total en edad, comorbilidades y tipo de ingreso queda en 754 muertes con L2s (723 con L5s) contra 686 con LightGBM S1.

## Tablas antes y después de recalibrar (L2s)

Estas dos tablas muestran el comportamiento de L2s en 2023 antes del ajuste (predicción cruda) y después de la recalibración elegida (Platt por tramo), en respuesta a lo que faltaba de la observación 3: los grupos de riesgo antes y después del ajuste, y las comparaciones por edad y por comorbilidades. En la primera tabla, los grupos se ordenan por el riesgo antes de recalibrar —por eso la mitad de menor riesgo da 0,98 aquí y 0,97 en la prueba 3— y los grupos 1 a 3 van juntos por tener pocas muertes.

| Grupo de riesgo | Egresos | Muertes | Esperadas antes | O/E antes (IC 95 %) | Esperadas después | O/E después (IC 95 %) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 a 3 | 165.845 | 30 | 122,0 | 0,25 (0,17–0,35) | 33,5 | 0,89 (0,60–1,28) |
| 4 | 55.282 | 80 | 190,9 | 0,42 (0,33–0,52) | 75,6 | 1,06 (0,84–1,32) |
| 5 | 55.282 | 199 | 408,0 | 0,49 (0,42–0,56) | 206,9 | 0,96 (0,83–1,11) |
| 6 | 55.281 | 552 | 842,4 | 0,66 (0,60–0,71) | 548,9 | 1,01 (0,92–1,09) |
| 7 | 55.282 | 1.384 | 1.643,2 | 0,84 (0,80–0,89) | 1.371,1 | 1,01 (0,96–1,06) |
| 8 | 55.281 | 2.737 | 2.961,3 | 0,92 (0,89–0,96) | 2.759,5 | 0,99 (0,96–1,03) |
| 9 | 55.282 | 5.671 | 5.508,0 | 1,03 (1,00–1,06) | 5.761,3 | 0,98 (0,96–1,01) |
| 10 | 55.282 | 13.122 | 14.879,4 | 0,88 (0,87–0,90) | 13.018,2 | 1,01 (0,99–1,03) |

Por edad y por número de comorbilidades (sobre las 26 que quedan en el modelo):

| Grupo | Muertes | O/E antes | O/E después (IC 95 %) |
| --- | --- | --- | --- |
| 18–29 años | 454 | 0,98 | 1,28 (1,16–1,40) |
| 30–39 años | 737 | 0,97 | 1,18 (1,09–1,27) |
| 40–49 años | 1.243 | 0,93 | 1,07 (1,01–1,13) |
| 50–59 años | 2.701 | 0,90 | 1,01 (0,97–1,05) |
| 60–69 años | 5.048 | 0,91 | 1,00 (0,97–1,03) |
| 70–79 años | 6.474 | 0,89 | 0,98 (0,96–1,01) |
| 80–89 años | 5.441 | 0,87 | 0,96 (0,94–0,99) |
| 90 o más años | 1.677 | 0,88 | 1,00 (0,95–1,05) |
| 0 comorbilidades | 1.717 | 0,86 | 1,01 (0,97–1,06) |
| 1 comorbilidad | 4.093 | 0,89 | 1,00 (0,97–1,03) |
| 2 comorbilidades | 5.488 | 0,90 | 1,00 (0,97–1,03) |
| 3 comorbilidades | 5.167 | 0,91 | 1,00 (0,97–1,03) |
| 4 o más comorbilidades | 7.310 | 0,90 | 1,00 (0,97–1,02) |

Antes del ajuste, el modelo espera de más sobre todo en el riesgo bajo: O/E de 0,25 en los grupos 1 a 3 y de 0,43 en la mitad de menor riesgo. Después de recalibrar, todos los grupos de riesgo tienen un intervalo que incluye el 1. Por número de comorbilidades, todos los grupos quedan entre 1,00 y 1,01. **Por edad queda un problema:** los menores de 40 años quedan subestimados, con 1,28 (1,16–1,40) entre 18 y 29 años y 1,18 (1,09–1,27) entre 30 y 39 años. Con Platt esos valores eran 1,10 y 1,09, así que la recalibración flexible mejora el riesgo bajo pero empeora la calibración en la edad joven. El mismo patrón aparece en los otros modelos: en L5s es 1,22 y 1,15, y en LightGBM S1, 1,18 y 1,11.

## Calibración de cada parte de 2023 antes del ajuste nacional

Antes de cualquier ajuste, los modelos esperan entre 11 % y 12 % más muertes de las que hubo en 2023, pero su pendiente es cercana a 1. Es decir, fallan en el nivel y no en la forma. La tabla es de L2s, sin las cinco comorbilidades; las partes son cinco bloques seguidos por fecha de ingreso.

| Parte de 2023 | Egresos | Muertes | O/E (IC 95 %) | Pendiente (IC 95 %) |
| --- | --- | --- | --- | --- |
| 1 | 110.564 | 4.921 | 0,925 (0,899–0,951) | 0,973 (0,949–0,997) |
| 2 | 110.563 | 4.602 | 0,897 (0,871–0,923) | 0,999 (0,974–1,024) |
| 3 | 110.563 | 5.052 | 0,911 (0,886–0,937) | 0,989 (0,965–1,013) |
| 4 | 110.563 | 4.904 | 0,889 (0,865–0,915) | 0,983 (0,958–1,007) |
| 5 | 110.564 | 4.296 | 0,852 (0,827–0,878) | 1,019 (0,992–1,045) |
| 2023 completo | 552.817 | 23.775 | 0,895 (0,884–0,907) | 0,992 (0,981–1,003) |

El O/E baja de 0,925 a 0,852 a lo largo del año, así que la mortalidad siguió bajando dentro de 2023. LightGBM S1 da lo mismo: O/E de 0,901 y pendiente de 1,016 (1,004–1,028). Por eso el ajuste nacional de cada año corrige sobre todo el nivel. Las cifras de 2023 después del ajuste (O/E de 1,000) no miden calidad del modelo, como usted señala. La pendiente de 1,000 del documento de respuesta se midió fuera de muestra, pero juntando las cinco partes, donde las diferencias se compensan; por separado, con el LightGBM oficial, va de 0,97 a 1,04 y el O/E de 0,97 a 1,02.

## Las mismas pruebas en estadía

En estadía pasa lo mismo: sin las cinco comorbilidades, una regresión de Poisson mejorada y LightGBM dan casi el mismo O/E en todos los hospitales. Antes de nada se reprodujeron la Poisson oficial (devianza de 4,876106 y 4,925012 en los pliegues) y LightGBM S1 (devianza 2023 de 4,617655), ambos con el mismo O/E por hospital que la corrida oficial. Ganó P5s_K10, que agrega a la Poisson las curvas por tipo de ingreso y 10 interacciones sugeridas por LightGBM, elegida solo con los pliegues.

| Sin las cinco comorbilidades, 2023 | Poisson actual (P0s) | Poisson mejorada (P5s) | LightGBM S1 |
| --- | --- | --- | --- |
| Recalibración elegida | Curva | Curva | Factor (la oficial) |
| Devianza de Poisson | 4,857 | 4,772 | 4,618 |
| Error en los subgrupos (días) | 137.488 | 108.233 | 101.803 |
| Mayor diferencia de O/E frente a LightGBM S1 | 0,074 | 0,049 | — |
| Kappa / cambios de zona frente a LightGBM S1 | 0,94 / 1 | 0,94 / 1 | — |
| O/E de los hospitales medianos | 0,824 | 0,832 | 0,838 |

- **Ningún subgrupo de edad, comorbilidades o tipo de ingreso queda fuera de 0,90 a 1,10** en ninguno de los tres modelos.
- **El hallazgo de los medianos tampoco depende del modelo en estadía:** entre 0,824 y 0,838.
- **Antes de recalibrar,** los tres modelos esperan cerca de 6 % más días de los observados en 2023 (O/E de 0,941 a 0,945), con pendiente de 0,999 a 1,013.
- **Máximo de árboles.** Con un tope de 10.000, LightGBM de estadía se detuvo en 3.149 y 4.416 árboles, y el modelo final usó 4.161. Su devianza 2023 bajó apenas de 4,4251 a 4,4248, y el O/E de ningún hospital cambió más de 0,0004. El tope de 4.000 no afectaba el indicador.

## Pendientes de mortalidad ya resueltos

**Sin 2020 ni 2021, antes del ajuste nacional.** Sacar los años de pandemia del entrenamiento sube el O/E crudo de 2023 en solo 0,02 y no cambia la zona de ningún hospital (0 cambios de zona en todos los modelos). La caída de 2023 no se explica por haber entrenado con la pandemia. LightGBM sin pandemia reprodujo exactamente la sensibilidad oficial S5 (log loss 0,118971).

| Modelo | O/E crudo 2023, con todos los años | O/E crudo 2023, sin 2020 ni 2021 | Mayor diferencia de O/E por hospital |
| --- | --- | --- | --- |
| Logística L2s | 0,895 | 0,918 | 0,019 |
| Logística L5s | 0,899 | 0,916 | 0,021 |
| LightGBM S1 | 0,901 | 0,922 | 0,023 |
| LightGBM completo (oficial) | 0,865 | 0,886 | 0,023 |

**Factor de la comparación con pares, con intervalo.** Se remuestrearon hospitales completos dentro de cada grupo (2.000 veces). El intervalo de los medianos es ancho porque son solo 10 hospitales, pero no incluye el 1 en ningún modelo.

| Grupo | Hospitales | Logística L2s con Platt por tramo (IC 95 %) | Logística L5s con curva del logit (IC 95 %) | LightGBM oficial (IC 95 %) |
| --- | --- | --- | --- | --- |
| General de alta complejidad | 52 | 1,018 (0,968–1,072) | 1,019 (0,969–1,072) | 1,017 (0,967–1,073) |
| General de mediana complejidad | 10 | 0,750 (0,667–0,820) | 0,750 (0,666–0,821) | 0,766 (0,692–0,824) |

**Hospitalización domiciliaria y más de diez diagnósticos secundarios.** Entre los 62 hospitales, el porcentaje de egresos que pasa a hospitalización domiciliaria va de 0,2 % a 23,7 % (mediana 3,2 %). El de egresos con más de diez diagnósticos secundarios va de 3,0 % a 32,1 % (mediana 12,2 %), así que la versión 3 sí afecta a una parte importante de los egresos en varios hospitales.

- **Al quitar los egresos a hospitalización domiciliaria (versión 6), los hospitales que más la usan suben su O/E.** La correlación de Spearman entre su porcentaje y el cambio de O/E es de 0,90 con L2s, 0,90 con L5s y 0,91 con LightGBM.
- **Cambian de zona 4 hospitales con L2s** (kappa 0,64), **5 con L5s** (kappa 0,58) **y 7 con LightGBM** (kappa 0,49). Entre L2s y LightGBM suman 10 hospitales distintos, que se marcan en la tabla por hospital.
- Esto confirma su observación: el desenlace de esos pacientes no queda en el registro, y la diferencia no depende del modelo.

**Kappa de cada versión de sensibilidad.** Ya están en una tabla, tomados de las salidas oficiales. En mortalidad, las versiones con kappa menor que 0,80 son la 6 (0,49), la que quita las 31 comorbilidades (0,50), la que quita las 5 sospechosas (0,54) y la que agrega el nivel de cuidado (0,63).

## Propuesta

1. **Modelo principal de mortalidad:** regresión logística L2s, sin las cinco comorbilidades sospechosas, con recalibración de Platt por tramo ajustada fuera de muestra en 2023. Las razones, en orden: cumple los tres criterios que comparan el indicador; da las mismas zonas que L5s en los 62 hospitales; y tiene 956 columnas contra 1.695 de L5s, así que es más fácil de revisar con el equipo clínico, que es el motivo por el que usted prefiere la logística. Esta elección tiene dos costos que se declaran: L5s ganó en la elección por pliegues (log loss 0,1370 contra 0,1377, más que el margen de 0,2 %), y L2s deja la diferencia de 0,108 en un hospital y la subestimación de los menores de 40 años.
2. **Modelo principal de estadía:** regresión de Poisson mejorada P5s_K10, sin las cinco comorbilidades y con recalibración por curva. El tope de 4.000 árboles de LightGBM se mantiene, porque subirlo no cambia el indicador.
3. **Análisis de sensibilidad:** LightGBM sin las cinco comorbilidades (S1) en las dos tareas, y la logística L5s en mortalidad.
4. **Hospitales que dependen del modelo:** se informan en una tabla aparte. Hay un solo hospital con una diferencia de O/E mayor que 0,05 en mortalidad (0,108) y ninguno en estadía.
5. **Hallazgo de los hospitales medianos:** se informa como resultado robusto al modelo y a la recalibración (mortalidad 0,744 a 0,751; estadía 0,824 a 0,838), con el factor de pares y su intervalo.
6. **Regla de elección:** se comparan el índice kappa (0,80 o más), la correlación de Spearman (0,95 o más) y los cambios de zona (2 o menos); si se cumplen los tres, se elige el modelo más simple. El O/E por grupo de pares se informa para los dos modelos y no decide. Esta regla reemplaza a DF4-1 y se declara posterior a ver 2023.
7. **Hospitalización domiciliaria:** esos egresos se mantienen en el modelo principal; se informa para cada hospital su porcentaje y el de egresos con más de diez diagnósticos secundarios, y se marcan los hospitales que cambian de zona al excluirlos. Con esto el indicador se lee con cautela en esos hospitales, aunque no corrige el desenlace que falta en el registro.
8. **Declaración:** las especificaciones, la salida de las cinco comorbilidades, la recalibración y la regla de elección se decidieron después de ver 2023. En la Fase 5 se aplican sin cambios a 2024, como evaluación con exposición previa y no como prueba ciega.

## Consultas

1. ¿Acepta L2s como modelo principal de mortalidad, o prefiere L5s, que reduce la diferencia en ese hospital a 0,054 pero suma 10 interacciones?
2. En estadía, por el mismo criterio bastaría la regresión de Poisson actual sin las cinco comorbilidades (P0s): da las mismas zonas que P5s en los 62 hospitales y difiere de ella a lo más en 0,033. ¿Prefiere P0s o P5s?
3. ¿Acepta mantener los egresos a hospitalización domiciliaria en el modelo principal y marcar los hospitales afectados, o prefiere excluirlos?
4. ¿Acepta declarar estas decisiones como posteriores a 2023 y evaluarlas en 2024 como evaluación con exposición previa —ya que 2024 tampoco es una prueba ciega—, o prefiere reservar una parte de 2023 que no se haya mirado?
5. ¿Mantiene un límite de diferencia por hospital (por ejemplo, 0,05 o 0,10 de O/E) dentro de la regla de elección? Con un límite de 0,10, L2s no cumpliría en un hospital y L5s sí.

## Pendientes de la revisión

- Llevar estas decisiones a una nueva versión de la Fase 4, si usted las aprueba.

## Fuentes

- [SHMI: datos del modelo estadístico (NHS Digital)](https://digital.nhs.uk/data-and-information/publications/statistical/shmi/2026-11/statistical-model-data)
- [HSMR 2023: modelo (CBS, Países Bajos)](https://www.cbs.nl/en-gb/longread/diversen/2024/hsmr-2023-methodological-report/3--h--smr-model)
- [Levy y O'Malley 2020, «Don't dismiss logistic regression»](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7325087/)
- [Van Calster et al. 2016, jerarquía de calibración](https://pmc.ncbi.nlm.nih.gov/articles/PMC6912996)
- [Christodoulou et al. 2019, revisión sistemática](https://ora.ox.ac.uk/objects/uuid:4167c905-5171-4fc7-b157-ff36d56a73db)
