# Plataforma web de indicadores hospitalarios ajustados por riesgo (GRD 2019–2024)

Proyecto de tesis. Ingeniería de Ejecución en Computación e Informática, Universidad de Santiago de Chile.
Estudiante: Felipe Ignacio Baeza Muñoz · Profesor guía: Manuel Villalobos Cid.

El producto es una plataforma web que ayuda a los equipos de gestión hospitalaria a decidir dónde revisar primero.
Muestra dos indicadores por hospital: **mortalidad intrahospitalaria** y **días de estadía**.

Cada indicador compara lo observado con lo esperado según los pacientes que atendió el hospital (razón O/E). Un valor
fuera de lo esperado es una señal para revisar, no una calificación de la calidad ni un ranking. Los datos son los
5.808.535 egresos de 2019 a 2024 que FONASA entregó por la Ley de Transparencia.

## Estado

| Fase | Estado | Dónde empezar |
| --- | --- | --- |
| 1. Comprensión del dominio | v1.1, vigente | [Informe](docs/fase1_comprension_dominio/Informe_Fase1_v1.1_enfoque_revisado.docx) |
| 2. Comprensión de los datos | v1.0, vigente | [Informe](docs/fase2_comprension_datos/Informe_Fase2_v1.0_enfoque_revisado.docx) |
| 3. Preparación de los datos | v1.0, vigente | [Informe](docs/fase3_preparacion_datos/Informe_Fase3_v1.0_enfoque_revisado.docx) y [versiones](fase3_preparacion/VERSIONES.md) |
| 4. Modelado | v1.1, vigente | [Informe](docs/fase4_modelado/Informe_Fase4_v1.1.docx) y [guía](fase4_modelado/GUIA_FASE4.md) |
| 5. Evaluación | 2024 evaluado el 27-12-2026; informe en revisión | [Protocolo](docs/fase5_evaluacion/PROTOCOLO_Fase5_v1.0_enfoque_revisado.md) y [reglas del 27-12-2026](docs/fase5_evaluacion/ENMIENDA_PROTOCOLO_2026-12-27.md) |
| 6. Plataforma web | En desarrollo: plan aprobado y base lista; todavía no muestra indicadores | [Plan](docs/fase6_despliegue/planificacion/Plan_Software_Fase6.pdf) y [cómo abrirla](plataforma/README.md) |

Todos los informes vigentes están en el [índice de documentos](docs/README.md). Las versiones anteriores están en [`archivo/`](archivo/README.md).

## Resultados de 2024

Los modelos son una regresión logística para mortalidad y una regresión de Poisson para estadía. Se entrenaron con 2019–2022
y se calibraron con 2023.

Se clasificaron 66 hospitales. Uno se informa como bajo, dentro o sobre lo esperado solo si mantiene esa situación en
dos pruebas que modifican el modelo:

| Indicador | Bajo | Dentro | Sobre | Depende del modelo |
| --- | --- | --- | --- | --- |
| Mortalidad | 3 | 54 | 3 | 6 |
| Estadía | 9 | 52 | 3 | 2 |

- **Calidad:** AUC de 0,905 en mortalidad y error medio de 4,6 días en estadía, similares a los de 2023.
- **O/E nacional antes del ajuste anual:** 0,980 en mortalidad y 0,956 en estadía.

Dos límites no se cumplieron:

- **Hospitales de mediana complejidad:** su O/E es 0,81 en mortalidad y 0,896 en estadía, bajo el mínimo de 0,90. No se
  conoce la causa.
- **Corrección de mortalidad para menores de 40 años:** no se confirmó entre 18 y 29 años, con un O/E de 0,82.

La situación en mortalidad cambia entre años: de los 5 hospitales fuera de lo esperado en 2023, 3 siguen igual en 2024.

Tablas completas: [`fase5_evaluacion/salidas/revisado/oficial_2024/tablas/`](fase5_evaluacion/salidas/revisado/oficial_2024/tablas/).

**Modelos anteriores:** 2024 ya se había evaluado con ellos entre septiembre y noviembre de 2026, por lo que no es una
prueba ciega. Esos modelos y sus registros están en [`archivo/`](archivo/README.md).

## Estructura

| Carpeta | Contenido |
| --- | --- |
| `docs/` | Informes y documentos vigentes de cada fase |
| `fase2_eda/` a `fase5_evaluacion/` | Código, pruebas y resultados de cada fase |
| `plataforma/` | Plataforma web en desarrollo |
| `fase6_despliegue/` | Plataforma anterior, con los modelos que ya no se usan |
| `archivo/` | Versiones anteriores, como respaldo |

## Cómo correr el código

La corrida vigente usó Python 3.12.3. Los datos no están en el repositorio: hay que tener los archivos de egresos de
FONASA en una carpeta aparte.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r fase4_modelado/requirements.txt
```

| Fase | Carpeta | Comando |
| --- | --- | --- |
| 2 | `fase2_eda/` | `python run_fase2_v1.py --fuente completo --data-root <datos>` |
| 3 | `fase3_preparacion/` | `python run_fase3.py --data-root <datos> --capas <capas>` |
| 4 | `fase4_modelado/` | `python run_fase4.py --capas <capas> --trabajo <trabajo4>` |
| 4, por grupo de hospitales | `fase4_modelado/` | `python run_pares.py --capas <capas> --trabajo <trabajo4>` |
| 5 | raíz | Ver la [guía de la Fase 5](fase5_evaluacion/GUIA_FASE5_REVISADA.md) |

Las carpetas `<capas>` y `<trabajo4>` guardan datos por paciente y deben quedar fuera del repositorio.

Las pruebas se corren desde la raíz y usan datos sintéticos:

```bash
python -m pytest fase3_preparacion/tests
python -m pytest fase4_modelado/tests
python -m pytest fase5_evaluacion/tests_revisado
```

## Privacidad

- Los datos de FONASA y los modelos entrenados no se publican.
- Las tablas de resultados de los modelos vigentes no llevan nombres ni códigos de hospital.
- Los conteos menores que 10 se ocultan o se agrupan.
