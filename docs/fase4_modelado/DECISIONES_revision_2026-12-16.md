# Decisiones de la Fase 4 tras la revisión del 16 de diciembre de 2026

Escritas el 21 de diciembre de 2026, antes de correr la ronda 8 y antes de rehacer la Fase 4. Son posteriores a ver 2023: ese año ya se usó en las rondas 1 a 7. No se lee 2024.

## Decisiones del profesor

| Tema | Decisión |
| --- | --- |
| Mortalidad | Logística ampliada (L5s_K10), sin las cinco comorbilidades dudosas |
| Estadía | Poisson ampliada (P5s_K10), sin las cinco comorbilidades dudosas |
| Sensibilidad | Versiones simples (L2s y P0s) y LightGBM |
| Hospitalización domiciliaria, mortalidad | Se excluye del indicador principal, al entrenar y en 2023. La versión que la mantiene es sensibilidad |
| Hospitalización domiciliaria, estadía | Ya está excluida desde la Fase 3 (EX07b). La versión que la incluye es sensibilidad |

Seguir a esos pacientes hasta el término no es posible con esta base: no se encontró un registro propio de la hospitalización domiciliaria, y solo 0,4 % de esos egresos de 2023 tiene otro episodio en el día siguiente.

## Regla única para elegir entre la versión simple y la ampliada

1. Las dos versiones son equivalentes para el indicador si el kappa es 0,80 o más, el Spearman es 0,95 o más y cambian de situación 2 hospitales o menos.
2. Si son equivalentes, se elige la que predice mejor fuera de muestra en 2021 y 2022: menor pérdida logarítmica en mortalidad y menor devianza de Poisson en estadía.
3. Si no son equivalentes, no se elige en forma automática: se informa y se consulta.

## Regla para la recalibración con edad (mortalidad)

Motivo: con la recalibración por curva del riesgo, los menores de 40 años quedan subestimados (O/E 1,22 y 1,15). La edad ya entra en el modelo con una curva por tipo de ingreso.

Se parte del modelo principal sin hospitalización domiciliaria. Todo se mide fuera de muestra, en cinco partes de 2023. Candidatas, de la más simple a la más compleja:

- **E0:** curva del riesgo (R2, la actual).
- **E1:** E0 más un término para 18–29 años y otro para 30–39.
- **E2:** E0 más una curva de la edad.

Se adopta la más simple entre E1 y E2 que cumpla todo esto:

1. baja la pérdida logarítmica frente a E0;
2. los intervalos del O/E de 18–29 y de 30–39 años incluyen el 1;
3. el error por grupo de riesgo no sube más de 0,005 frente a E0;
4. ningún otro tramo de edad pasa a tener un intervalo que excluya el 1, si con E0 lo incluía.

Si ninguna cumple, se mantiene E0 y el error se informa como limitación. El recalibrador nunca recibe el hospital.

## Prueba de estadía con hospitalización domiciliaria

Se agregan esos egresos (estadía de 1 día o más, con el mismo tope de 53 días) al entrenamiento y a 2023, y se reentrena P5s_K10 con la misma recalibración. Se informan el kappa, el Spearman, los hospitales que cambian de situación y la relación entre el porcentaje de estos egresos y el cambio del O/E. No decide nada: es sensibilidad.
