# Guía de la Fase 5 v1.0 (enfoque revisado)

**Estado al 27-12-2026: evaluación oficial de 2024 hecha, en una sola corrida con los modelos de la Fase 4 v1.1.** Resultados en `salidas/revisado/oficial_2024/`; reglas en `docs/fase5_evaluacion/ENMIENDA_PROTOCOLO_2026-12-27.md`. La evaluación anterior está en `archivo/fase5_anterior/`. Evalúa los modelos de la Fase 4 v1.1. `GUIA_FASE5.md` y el resto de la carpeta describen la evaluación de octubre y noviembre, con otros modelos: son historial.

- Protocolo aprobado: `docs/fase5_evaluacion/PROTOCOLO_Fase5_v1.0_enfoque_revisado.md` (huellas en `revisado/registro_protocolo.json`).
- Código: `run_fase5_revisado.py` y `revisado/`; pruebas en `tests_revisado/`. Huellas del código en `revisado/registro_codigo.json`: si cambia un archivo, hay que revisarlo y registrarlo de nuevo antes de abrir 2024.
- Congelados (carpeta de trabajo): recalibrador sin corrección de edad y ocho modelos de comparación con su recalibrador, `comparadores.json`.

## Orden
1. `congelar_sin_edad.py` y `revisado/congelar_comparadores.py` (hecho).
2. `run_fase5_revisado.py --modo ensayo` con 2023 (hecho: O/E y situación iguales a la Fase 4 v1.1, diferencia 0).
3. Guardar la autorización del profesor guía en `revisado/constancia_profesor.txt`, con las líneas `firmante:`, `fecha:` y `alcance:` (**pendiente**).
4. `run_fase5_revisado.py --modo oficial`: lee 2024 una vez. Si se interrumpe, `--reanudar` sigue sin volver al archivo sellado.
5. Informe, con los pendientes de la sección 7 de `docs/fase4_modelado/DECISIONES_revision_2026-12-23.md`.
