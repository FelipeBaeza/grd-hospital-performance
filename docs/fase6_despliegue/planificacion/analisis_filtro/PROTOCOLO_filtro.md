# Análisis del filtro progresivo: criterios fijados antes de correrlo

**Registrado el 31-12-2026, antes de ver resultados.** Pregunta: ¿se puede mostrar el O/E por hospital para un grupo de pacientes elegido con filtros sin que el resultado sea poco confiable?

**Datos.** Solo 2023, con los esperados fuera de muestra de los modelos principales de la Fase 4 v1.1. No se usa 2024 ni se ajusta ningún modelo. Se analizan los 62 hospitales generales del embudo.

**Filtros.** Edad (18–39, 40–59, 60–74, 75 o más), sexo, tipo de ingreso, grupo clínico del diagnóstico principal y las 26 comorbilidades del modelo.

- Todos los filtros de una condición y todos los pares.
- De 1 a 6 condiciones: 600 combinaciones por nivel, tomadas de características de pacientes reales elegidos al azar (semilla 20261231).

**Un hospital es mostrable** en un filtro si tiene al menos 10 muertes esperadas (mortalidad) o al menos 100 egresos (estadía), y ninguna cifra de 1 a 9 casos.

**Un filtro es apto para mostrar O/E por hospital** si cumple los tres criterios:

| N.º | Criterio | Meta |
|---|---|---|
| F1 | El modelo sigue calibrado: O/E del conjunto de hospitales dentro del filtro | Entre 0,90 y 1,10 (igual que V4 de la Fase 1) |
| F2 | Cobertura: hospitales mostrables | Al menos 31 de 62 |
| F3 | Confiabilidad mediana: parte de la variación entre hospitales que no es azar, τ² / (τ² + φ/E) | Al menos 0,70 |

**Un nivel (número de condiciones) es apto** si al menos 80 % de sus combinaciones son aptas.

**También se informa, sin decidir:** correlación de Spearman entre dos mitades al azar de los pacientes, y porcentaje de hospitales que quedarían a más de 20 % de lo esperado solo por azar.

**Si un filtro no es apto,** la plataforma no muestra O/E por hospital para él. Los criterios no se cambian después de ver los resultados.
