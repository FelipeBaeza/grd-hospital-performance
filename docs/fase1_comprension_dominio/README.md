# Fase 1: comprensión del dominio

**Versión vigente: 1.1, enfoque revisado (04-12-2026).** La numeración se reinició porque el proyecto cambió de
enfoque: el producto es una plataforma web con dos indicadores ajustados por riesgo, mortalidad y estadía, para priorizar la
revisión clínica, no para comparar hospitales (ajuste del autor del 26-12-2026, sobre la misma v1.1). La 1.1 enmienda la 1.0 después de la revisión senior de la Fase 2. El detalle
está en `VERSIONES_Y_DESVIACIONES.md`, secciones 4 a 6.

## Documentos vigentes

| Archivo | Qué es |
|---|---|
| `Informe_Fase1_v1.1_enfoque_revisado.docx` | Informe de diseño de la Fase 1, versión 1.1 |
| `config/fase1_spec_v1.1.json` | Parámetros de la v1.1 en formato legible por el código |
| `decisiones_v1.1.csv` | Decisiones D1–D17 y su estado (adoptada o por ratificar) |
| `reglas_variables_v1.0.csv` | Categoría de cada columna especial (sin cambios en la v1.1) |
| `tipoalta_roles_v1.0.csv` | Rol de cada tipo de alta en mortalidad, estadía y medida de balance (sin cambios en la v1.1) |
| `VERSIONES_Y_DESVIACIONES.md` | Historia de versiones, desviaciones del enfoque anterior y cambios del enfoque revisado |

## Historial (no se usa para decisiones nuevas)

| Archivo | Qué es |
|---|---|
| `Informe_Fase1_v1.0_enfoque_revisado.docx`, `config/fase1_spec_v1.0.json`, `decisiones_v1.0.csv` | Primera versión del enfoque revisado. Copia del informe en `docs/historial/fase1/` |
| `Informe_Fase1_v6.docx` | Último informe del enfoque anterior (revisión 6.1). Copia en `docs/historial/fase1/Informe_Fase1_v6.1_enfoque_anterior.docx` |
| `config/fase1_spec.json`, `decisiones_pendientes.csv`, `reglas_variables.csv`, `tipoalta_roles.csv` | Configuración del enfoque anterior. Se conservan porque el código de las Fases 3 a 6 todavía los lee |

## Pendiente

- Ratificar D3 a D9 y D14 a D16 con el profesor guía y, donde corresponde, con la contraparte clínica.
- Migrar el código de las Fases 3 a 6 a los archivos `_v1.1` (sección 17 del informe).
- Sacar de esta carpeta los archivos de historial cuando se decida (hoy siguen aquí y en `docs/historial/fase1/`).
