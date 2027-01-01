# Fase 6: planificación del software

**Proyecto:** Desarrollo de una plataforma web de indicadores hospitalarios ajustados por riesgo mediante aprendizaje automático a partir de datos GRD

**Versión:** 0.8, aprobada por el autor · 31 de diciembre de 2026

Este plan se basa en las reglas de las Fases 1 a 5, en los resultados que existen hoy y en las decisiones del autor del 31-12-2026: dos roles, carga de años futuros, filtro de pacientes y reutilización del código anterior que sirva.

## 1. Qué se va a construir

Una plataforma web para decidir **qué hospitales o períodos conviene revisar primero**. Muestra dos indicadores por hospital, mortalidad y estadía, como la razón entre lo observado y lo esperado (O/E). Un administrador puede agregar los años futuros.

| Incluye la versión 1 | No incluye |
|---|---|
| Embudo y tabla de cada indicador, para 2023 y 2024 | Ranking u orden por O/E |
| Años anteriores: resultado de cada hospital en cada año publicado | Años usados para entrenar los modelos (2019 a 2022) |
| Ficha de cada hospital, con su nombre y código | Recomendación de hospitales a pacientes |
| Filtro progresivo de pacientes, donde los datos lo permiten | O/E filtrado cuando el resultado es poco confiable |
| Administración: carga de años y cuentas de administrador | Reentrenamiento de los modelos desde la web |
| Advertencias, metodología y límites | Consulta o descarga de datos de pacientes |
| Demostración del modelo con un perfil inventado (deseable) | |

### Límites de los datos disponibles

- **Años:** el O/E con los modelos vigentes existe solo para 2023 y 2024. De 2019 a 2022 no se muestra, porque esos años entrenaron los modelos.
- **Hospitales:** hay 62 en 2023 y 66 en 2024, todos generales de alta o mediana complejidad. Los institutos no tienen O/E calculado con el método vigente.
- **Tasas de contexto:** traslado saliente, hospitalización domiciliaria y reingreso están calculados hasta 2023. Para 2024 se muestran como «no disponible» (decisión D4).
- **Filtro de pacientes:** se analizó con 2023. Para 2024 habría que volver a usar sus datos (decisión D4).

## 2. Roles

| Rol | Quién es | Cuenta | Qué puede hacer |
|---|---|---|---|
| **Consultor** | Cualquier persona | No necesita | Ver indicadores, fichas, filtro, metodología y demostración |
| **Administrador** | El autor y quienes él autorice | Sí | Lo mismo, y además cargar años nuevos, publicarlos y administrar cuentas de administrador |

El primer administrador se crea en la consola del servidor. Los demás se crean desde la plataforma.

**Consulta abierta.** Cualquier persona ve los resultados, con el nombre del hospital, sin cuenta ni clave. Si más adelante se necesita limitar el acceso, se agrega un usuario consultor: el código que se reutiliza ya permite exigir una cuenta para consultar.

**Condición pendiente.** La respuesta de FONASA y la revisión ética siguen pendientes. Según la Fase 1 (sección 13.4), se solicitan antes de abrir la plataforma en internet. Mientras no lleguen, queda declarado como riesgo (sección 12).

```mermaid
flowchart LR
  R([Consultor<br/>sin cuenta])
  A([Administrador<br/>con cuenta])
  subgraph S[Plataforma]
    E[Ver embudo, tabla y fichas]
    X[Filtrar pacientes]
    M[Consultar la metodología]
    D[Probar la demostración]
    L[Iniciar sesión]
    G[Cargar un año nuevo]
    V[Revisar y publicar]
    C[Crear o desactivar administradores]
  end
  R --> E
  R --> X
  R --> M
  R --> D
  A --> L
  L --> G
  G --> V
  L --> C
```

*Figura 1. Casos de uso. El administrador también puede hacer todo lo que hace el consultor.*

## 3. Requerimientos funcionales

Prioridad: **E** = esencial, **D** = deseable. Lo esencial se construye primero.

### Consultor

| N.º | La plataforma debe… | Prior. | Se acepta cuando… |
|---|---|---|---|
| RF01 | Permitir toda la consulta sin iniciar sesión | E | Ninguna pantalla de consulta pide una cuenta |
| RF02 | Mostrar el embudo de mortalidad y el de estadía por año | E | Cada punto coincide con el resultado oficial |
| RF03 | Mostrar los mismos datos en una tabla, con nombre y código | E | Está ordenada por código y no permite ordenar por O/E |
| RF04 | Filtrar hospitales por año, complejidad y situación, y buscar por nombre o código | E | El embudo y la tabla muestran los mismos hospitales |
| RF05 | Mostrar la situación: bajo, dentro, sobre o «depende del modelo» | E | Los totales de 2024 son 3, 54, 3 y 6 en mortalidad, y 9, 52, 3 y 2 en estadía |
| RF06 | Mostrar la ficha de un hospital con sus dos indicadores, intervalos y años | E | Muestra observado, esperado, O/E, intervalo y situación de cada año |
| RF07 | Explicar por qué un resultado depende del modelo | E | Indica la prueba que lo cambia: nivel de cuidado, o tipo de ingreso y procedencia |
| RF08 | Mostrar la comparación con hospitales de la misma complejidad | E | Aparece como dato secundario |
| RF09 | Mostrar condiciones de lectura y tasas de contexto | E | Si falta un dato dice «no disponible», nunca cero |
| RF10 | Mostrar advertencias junto a cada indicador | E | No se pueden cerrar ni ocultar |
| RF11 | Explicar el método, la calidad de los modelos y los límites no cumplidos | E | Indica la versión de los datos |
| RF12 | Filtrar pacientes con hasta 3 condiciones y mostrar el O/E por hospital cuando sea confiable | E | Solo ocurre con los filtros aptos del anexo O |
| RF13 | Mostrar un resumen nacional cuando el filtro no sea apto, y explicar por qué | E | Nunca aparece un O/E por hospital de un filtro no apto |
| RF14 | Predecir mortalidad y estadía para un perfil sintético | D | Entrega el mismo resultado que el modelo de la Fase 4 |
| RF15 | Explicar la predicción | D | Muestra cuánto cambia el resultado al quitar cada factor |
| RF25 | Tener un apartado «Años anteriores» con el O/E de cada hospital en cada año publicado | E | Cada año se calcula por separado, un año cargado aparece al publicarse y nunca aparecen 2019 a 2022 |

### Administrador

| N.º | La plataforma debe… | Prior. | Se acepta cuando… |
|---|---|---|---|
| RF16 | Permitir iniciar y cerrar sesión, y cambiar la clave propia | E | El cambio es obligatorio en el primer ingreso |
| RF17 | Tener una sección para crear administradores | E | Entrega una clave temporal que se muestra una sola vez |
| RF18 | Permitir activar y desactivar administradores | E | Nadie puede desactivarse a sí mismo ni dejar la plataforma sin administradores |
| RF19 | Permitir subir el archivo de egresos de un año futuro | E | Rechaza formatos, años o tamaños no válidos y explica la causa |
| RF20 | Procesar el año y calcular sus indicadores | E | Con los datos de 2023 reproduce exactamente el resultado oficial |
| RF21 | Mostrar un informe de control antes de publicar | E | Nada se publica solo; un control que bloquea impide publicar |
| RF22 | Publicar, descartar o volver a una versión anterior | E | El consultor ve siempre una versión completa |
| RF23 | Borrar los archivos de pacientes al terminar el proceso | E | No queda copia en disco, base, respaldos ni registros |
| RF24 | Registrar las acciones de los administradores | E | Guarda quién, qué y cuándo |

### Reglas que ninguna pantalla puede romper

1. Bajo, dentro o sobre se muestra solo si el resultado se mantiene en las dos pruebas. En otro caso dice «resultado que depende del modelo».
2. Los hospitales aparecen con nombre y código, ordenados por código. Si falta confirmar un nombre, se muestra el código y «Nombre por confirmar».
3. Ninguna cifra basada en 1 a 9 casos se publica, ni se puede deducir de otras. Si las muertes observadas son de 1 a 9, también se ocultan el esperado y el O/E.
4. «Bajo lo esperado» no se presenta como buen desempeño, ni «sobre lo esperado» como mala atención. No se usan rojo y verde.
5. El **O/E oficial** de un hospital no cambia al filtrar. El resultado filtrado se muestra aparte y sin clasificarlo como bajo, dentro o sobre.
6. La página de consulta no calcula indicadores. Solo muestra resultados ya calculados y publicados.
7. Los modelos no se reentrenan ni se recalibran con los años nuevos.
8. Solo se muestran años que no entrenaron los modelos. Cada uno indica su uso: 2023 sirvió para calibrar, 2024 para evaluar y los siguientes son posteriores.
9. El O/E oficial usa solo los pacientes de su año. Cargar un año no cambia los anteriores.

## 4. Requerimientos no funcionales

| N.º | Tema | Requisito | Cómo se comprueba |
|---|---|---|---|
| RNF01 | Rapidez | Demostración en menos de 2 s, en el 95 % de las solicitudes, con 20 usuarios a la vez | Prueba de carga |
| RNF02 | Rapidez | Consulta de indicadores y filtros en menos de 0,5 s, con la misma carga | Prueba de carga |
| RNF03 | Rapidez | Un año nuevo se procesa en menos de 60 minutos, sin detener la consulta | Prueba con 2023 |
| RNF04 | Privacidad | Los datos de pacientes están solo en una carpeta temporal cifrada, por 24 horas como máximo | Revisión del disco, la base y los respaldos |
| RNF05 | Privacidad | No se guarda ni registra el perfil de la demostración ni el filtro consultado | Revisión de los registros |
| RNF06 | Privacidad | No se puede reconstruir una cifra oculta, tampoco combinando filtros | Prueba automática que lo intenta |
| RNF07 | Seguridad | Claves cifradas con Argon2id; sesión en cookie `HttpOnly`, `Secure` y `SameSite`; vence a las 8 h | Pruebas de sesión |
| RNF08 | Seguridad | Tras 5 intentos fallidos, espera de 15 minutos | Prueba automática |
| RNF09 | Seguridad | Toda ruta de administración exige sesión. El permiso se revisa en el servidor | Recorrer todas las rutas sin sesión |
| RNF10 | Seguridad | HTTPS obligatorio fuera del computador local; la base, la API y el procesador no quedan expuestos a internet | Revisión del despliegue |
| RNF11 | Integridad | Cada modelo se carga solo si su huella SHA-256 coincide | Prueba con un modelo alterado |
| RNF12 | Consistencia | Archivo, base, API y pantalla muestran el mismo valor | Comparación de todos los hospitales y años |
| RNF13 | Accesibilidad | WCAG 2.1 nivel AA; se usa con teclado; el color nunca es la única señal | Revisión automática y manual |
| RNF14 | Uso | Funciona en celular y escritorio, en las versiones recientes de Chrome, Firefox, Edge y Safari | Pruebas en navegador |
| RNF15 | Utilidad | 5 usuarios, 6 tareas, al menos 4 de 5 aciertos por tarea | Prueba con usuarios |
| RNF16 | Reproducibilidad | Se instala desde cero con un comando y versiones fijas | Instalación en un equipo limpio |
| RNF17 | Mantención | Al menos 80 % de cobertura en la API; pruebas en cada cambio | Integración continua |
| RNF18 | Respaldo | Los resultados y las cuentas se respaldan; los datos de pacientes, nunca | Prueba de restauración |

Los valores de RNF01 y RNF15 vienen de la Fase 1. Los demás son propuestas de este plan.

## 5. Diagramas de flujo

### 5.1 Consultor

```mermaid
flowchart TD
  A([Entra sin cuenta]) --> G[Elige indicador y año]
  G --> H[Ve embudo, tabla y advertencias]
  H --> I[Abre la ficha de un hospital]
  I --> J{¿Cuál es su situación?}
  J -- Depende del modelo --> K[Lee el motivo. No se concluye]
  J -- Dentro --> L[Sin señal en este indicador]
  J -- Bajo o sobre --> M[Lee condiciones y contexto]
  M --> N[Decide si conviene una revisión clínica]
```

*Figura 2. Recorrido del consultor. La decisión final es de la persona, no de la plataforma.*

### 5.2 Filtro progresivo de pacientes

```mermaid
flowchart TD
  A[Agrega una condición, hasta 3] --> B{¿Hay casos suficientes en el país?}
  B -- No --> C[Casos insuficientes. Sugiere quitar una condición]
  B -- Sí --> D{¿El filtro es apto para este indicador?}
  D -- Sí --> E[O/E por hospital con su intervalo]
  E --> F[Indica cuántos hospitales no se muestran]
  D -- No --> G[Resumen nacional y motivo]
  F --> H{¿Agrega otra condición?}
  G --> H
  H -- Sí --> A
  H -- No --> I([Fin])
```

*Figura 3. Filtro progresivo. Al sumar condiciones, el O/E por hospital desaparece cuando deja de ser confiable.*

### 5.3 Administrador: cargar un año nuevo

```mermaid
flowchart TD
  A[Sube el archivo del año] --> B{¿Formato, año y tamaño correctos?}
  B -- No --> X[Rechaza, explica la causa y borra el archivo]
  B -- Sí --> C[Prepara los datos con las reglas de la Fase 3]
  C --> D[Predice con los modelos congelados y las dos pruebas]
  D --> E[Calcula O/E, límites, situación y filtros]
  E --> F[Oculta cifras de 1 a 9 casos]
  F --> P[Borra los archivos de pacientes]
  P --> G[Informe de control]
  G --> H{¿Hay un control que bloquea?}
  H -- Sí --> Y[No se puede publicar]
  H -- No --> I{¿El administrador aprueba?}
  I -- No --> Z[Descarta la carga]
  I -- Sí --> J[Publica la versión nueva]
```

*Figura 4. Carga de un año. Nada llega al consultor sin la revisión de un administrador.*

| Control | Límite | Si no se cumple |
|---|---|---|
| Columnas y formato del archivo | Iguales al formato conocido | Bloquea |
| Año de los egresos | Todos del año indicado | Bloquea |
| Año usado en el entrenamiento | Ninguno entre 2019 y 2022 | Bloquea |
| Egresos duplicados o sin hospital | Ninguno sin explicar | Bloquea |
| Cantidad de egresos frente al año anterior | Diferencia de hasta 20 % (propuesta) | Advierte |
| Códigos nuevos que el modelo no conoce | Hasta 1 % de los egresos (propuesta) | Advierte |
| O/E nacional antes del ajuste anual | Entre 0,90 y 1,10 | Advierte: el modelo se desfasó |
| Pendiente de calibración en mortalidad | Entre 0,80 y 1,20 | Advierte |
| Pruebas de nivel de cuidado y de tipo de ingreso | Kappa de 0,60 o más | Advierte |
| Privacidad de los resultados | Ninguna cifra de 1 a 9 casos | Bloquea |

Para publicar con una advertencia, el administrador debe escribir una justificación. La advertencia queda visible en la metodología.

### 5.4 Demostración del modelo

```mermaid
sequenceDiagram
  actor U as Consultor
  participant W as Aplicación web
  participant A as API
  participant M as Modelos de la Fase 4
  U->>W: Ingresa un perfil inventado
  W->>A: POST /demo/prediccion
  A->>A: Valida los campos
  alt Hay un dato inválido
    A-->>W: 422 con el nombre del campo
  else Todo es válido
    A->>M: Perfil con 34 variables
    M-->>A: Probabilidad y días, recalibrados
    A->>M: Mismo perfil, quitando un factor cada vez
    M-->>A: Resultados para comparar
    A-->>W: Predicción, efectos y advertencia
    W-->>U: Muestra el resultado
  end
  Note over A: No guarda ni registra el perfil
```

*Figura 5. Demostración. Los efectos no suman el total, porque el modelo combina variables.*

## 6. Arquitectura

```mermaid
flowchart LR
  N[Navegador]
  subgraph SRV[Servidor con Docker]
    P[Servidor web<br/>HTTPS]
    API[API en FastAPI]
    DB[(PostgreSQL<br/>resultados, cuentas y tareas)]
    PRO[Procesador<br/>sin acceso a internet]
    TMP[/Carpeta temporal cifrada<br/>datos de pacientes/]
    MOD[/Modelos congelados<br/>solo lectura/]
  end
  N -- HTTPS --> P
  P -- /api/v1 --> API
  API -- lee resultados --> DB
  API -- guarda el archivo --> TMP
  API -- crea la tarea --> DB
  PRO -- toma la tarea --> DB
  PRO -- lee y luego borra --> TMP
  PRO -- predice --> MOD
  PRO -- escribe resultados agregados --> DB
  API -- demostración --> MOD
```

*Figura 6. Arquitectura. Los datos de pacientes pasan solo por la carpeta temporal y el procesador; nunca llegan a la base.*

| Parte | Tecnología | Por qué |
|---|---|---|
| Aplicación web | Vue 3 con TypeScript | Ya existe una base que funciona, con tipos generados desde el contrato |
| Gráficos | SVG | El embudo necesita curvas de límites y puntos accesibles con teclado |
| API | Python con FastAPI | Los modelos están en Python y la base anterior ya la usa |
| Procesador | Python, en un contenedor aparte | Procesar un año es pesado: no debe frenar la consulta ni compartir permisos con ella |
| Base de datos | PostgreSQL | Exige las reglas de los datos y sirve como cola de tareas |
| Despliegue | Docker Compose | Una instalación igual en cualquier equipo |

**Sin microservicios ni cola externa.** Se procesa un año a la vez, y una tabla de tareas basta.

### Capas de la API

| Capa | Responsabilidad | No debe |
|---|---|---|
| Rutas | Recibir y validar solicitudes, y revisar el rol | Consultar la base |
| Servicios | Aplicar las reglas de presentación | Calcular O/E |
| Repositorios | Leer y escribir la base | Conocer HTTP |
| Predictor | Verificar huellas, cargar modelos y predecir | Guardar perfiles |

El procesador reutiliza el código de las Fases 3, 4 y 5: preparación, modelos, indicador y regla 4. Los archivos registrados de esas fases **no se modifican**; lo necesario para años nuevos se adapta en una copia dentro de la plataforma. Los modelos exigen las versiones exactas de sus librerías.

## 7. Modelo de datos

```mermaid
erDiagram
  VERSION_DATOS ||--o{ INDICADOR : contiene
  VERSION_DATOS ||--o{ FILTRO : contiene
  VERSION_DATOS ||--o{ CONTEXTO : contiene
  FILTRO ||--o{ FILTRO_HOSPITAL : detalla
  VERSION_DATOS ||--o{ FILTRO_ANUAL : contiene
  HOSPITAL ||--o{ INDICADOR : tiene
  HOSPITAL ||--o{ FILTRO_HOSPITAL : tiene
  HOSPITAL ||--o{ CONTEXTO : tiene
  ADMINISTRADOR ||--o{ SESION : abre
  ADMINISTRADOR ||--o{ CARGA : realiza
  CARGA |o--o| VERSION_DATOS : genera
  VERSION_DATOS {
    text version PK
    text huella_manifiesto
    text version_modelos
    boolean activa
  }
  HOSPITAL {
    char codigo PK
    text nombre
    text complejidad
  }
  INDICADOR {
    text version FK
    char codigo FK
    smallint anio
    text indicador
    numeric observado
    numeric esperado
    numeric oe
    text situacion
    boolean suprimido
  }
  FILTRO {
    bigint id PK
    text version FK
    smallint anio_desde
    smallint anio_hasta
    text indicador
    text condiciones
    boolean apto
    integer egresos_redondeados
  }
  FILTRO_ANUAL {
    text version FK
    char codigo FK
    smallint anio
    text indicador
    text condiciones
    numeric observado
    numeric esperado
  }
  FILTRO_HOSPITAL {
    bigint filtro_id FK
    char codigo FK
    numeric oe
    numeric ic_inf
    numeric ic_sup
  }
  CONTEXTO {
    text version FK
    char codigo FK
    smallint anio
    text medida
    numeric valor
  }
  ADMINISTRADOR {
    uuid id PK
    text usuario
    text clave_cifrada
    boolean activo
    boolean debe_cambiar_clave
  }
  SESION {
    text huella_token PK
    uuid admin_id FK
    timestamptz vence_en
  }
  CARGA {
    uuid id PK
    uuid admin_id FK
    smallint anio
    text estado
    jsonb controles
    boolean archivos_borrados
  }
```

*Figura 7. Tablas principales. No hay datos de pacientes. Existen además CONDICION_LECTURA, CALIDAD_MODELO y REGISTRO_ACCIONES. INDICADOR guarda también los intervalos, los límites, los motivos y la comparación por grupo.*

Reglas dentro de la base: una sola versión activa; una fila por versión, hospital, año e indicador; si `suprimido` es verdadero, las cifras van vacías; y FILTRO_HOSPITAL solo acepta filas de filtros aptos. FILTRO_ANUAL guarda totales internos que pueden ser pequeños: el usuario de la base que usa la API no tiene permiso para leerla.

## 8. Contratos

Un contrato define qué se entrega y en qué formato. Así cada parte se puede desarrollar y probar por separado.

### 8.1 Contrato de la API

Archivo: `contratos/openapi.yaml`

| Método y ruta | Para qué | Rol |
|---|---|---|
| `GET /indicadores` | Embudo y tabla de un indicador y un año | Consultor |
| `GET /hospitales/{codigo}` | Ficha de un hospital | Consultor |
| `GET /historial` | Años publicados y O/E de cada hospital por año | Consultor |
| `GET /filtros` | Condiciones disponibles | Consultor |
| `POST /filtros/consulta` | Resultado para un grupo de pacientes | Consultor |
| `GET /metodologia` | Método, calidad y límites | Consultor |
| `GET /demo/formulario` | Opciones de la demostración | Consultor |
| `POST /demo/prediccion` | Predicción de un perfil sintético | Consultor |
| `GET /salud` | Estado del servicio | Consultor |
| `POST /sesion` | Iniciar sesión | Administrador |
| `GET /sesion` | Ver la sesión actual | Administrador |
| `DELETE /sesion` | Cerrar sesión | Administrador |
| `PUT /cuenta/clave` | Cambiar la clave propia | Administrador |
| `GET /administracion/administradores` | Lista de administradores | Administrador |
| `POST /administracion/administradores` | Crear un administrador | Administrador |
| `PATCH /administracion/administradores/{id}` | Activar o desactivar | Administrador |
| `GET /administracion/cargas` | Cargas y su estado | Administrador |
| `POST /administracion/cargas` | Subir un año | Administrador |
| `GET /administracion/cargas/{id}` | Avance e informe de control | Administrador |
| `DELETE /administracion/cargas/{id}` | Descartar una carga | Administrador |
| `POST /administracion/cargas/{id}/publicacion` | Publicar | Administrador |
| `POST /administracion/versiones/{version}/activacion` | Volver a otra versión | Administrador |
| `GET /administracion/registro` | Acciones realizadas | Administrador |

Todos los errores usan el mismo formato: código, mensaje y campos. El mensaje nunca repite el valor ingresado.

### 8.2 Contrato de los resultados

Archivo: `contratos/paquete_datos.schema.json`. Sirve para la carga inicial, con 2023 y 2024, y para los resultados del procesador.

| Archivo del paquete | Una fila por | Columnas principales |
|---|---|---|
| `hospital.csv` | Hospital | código, nombre, complejidad |
| `indicador.csv` | Hospital, año e indicador | egresos, observado, esperado, O/E, intervalo, límites, situación, motivos, comparación por grupo, suprimido |
| `contexto.csv` | Hospital, año y medida | valor, disponible, suprimido |
| `condicion_lectura.csv` | Hospital y año | texto, completa |
| `filtro_anual.csv` | Filtro, hospital, año e indicador | egresos, observado y esperado. **Interno:** puede tener cifras pequeñas; nunca sale por la API |
| `filtro_nacional.csv` | Filtro, período e indicador | condiciones, egresos redondeados, valor nacional, apto, motivos |
| `filtro_hospital.csv` | Filtro apto, período y hospital | O/E e intervalo |
| `calidad_modelo.csv` | Medida y año | valor, límite, cumple |
| `manifiesto.json` | Paquete | versión, filas y huella de cada archivo |

Las columnas usan los mismos nombres que la API. El anexo D detalla las reglas de `indicador.csv`.

### 8.3 Contrato del archivo de un año nuevo

- **Formato:** un ZIP con un solo archivo de texto, igual al que entrega FONASA: 129 columnas separadas por barra vertical.
- **Tamaño de referencia:** el archivo de 2023 pesa 126 MB comprimido y 543 MB abierto. Límite propuesto: 300 MB y 1,5 GB.
- **Año:** posterior al último publicado, o una corrección de un año ya cargado. Los años 2019 a 2024 no se vuelven a procesar desde la web.
- **Si FONASA cambia el formato,** la carga se rechaza y hay que actualizar el programa.

### 8.4 Contrato del modelo

- **Entrada:** 34 variables. En la demostración, el usuario ingresa 7 datos y las comorbilidades. El sistema obtiene el grupo clínico desde el diagnóstico.
- **Salida:** probabilidad de muerte entre 0 y 1, y días de estadía, ambos recalibrados.
- **Garantía:** el resultado coincide con el de la Fase 4 en un conjunto fijo de perfiles sintéticos.

## 9. Pantallas

| Pantalla | Rol | Contenido | Requerimientos |
|---|---|---|---|
| Inicio | Consultor | Para qué sirve y para qué no; accesos | RF01, RF10 |
| Indicadores | Consultor | Mortalidad y estadía, filtros de hospitales, embudo y tabla | RF02 a RF05, RF10 |
| Ficha del hospital | Consultor | Los dos indicadores, años, motivos, grupo y contexto | RF06 a RF10 |
| Años anteriores | Consultor | Lista de años con su uso, y O/E por hospital y año | RF25 |
| Filtro de pacientes | Consultor | Condiciones y resultado permitido | RF12, RF13 |
| Metodología | Consultor | Cálculo, calidad, límites y qué no se puede concluir | RF11 |
| Demostración | Consultor | Formulario, resultado y explicación | RF14, RF15 |
| Iniciar sesión | Administrador | Usuario y clave; cambio en el primer ingreso | RF16 |
| Cargar un año | Administrador | Subida, avance, informe de control y publicación | RF19 a RF23 |
| Administradores | Administrador | Crear, activar y desactivar; registro de acciones | RF17, RF18, RF24 |

Cada pantalla debe definir cuatro estados: cargando, sin resultados, error y con datos. Los bocetos están en el anexo B.

## 10. Pruebas

| Tipo | Qué comprueba |
|---|---|
| Unitarias | Regla 4, supresión de cifras y validación de datos |
| De contrato | La API responde como dice `openapi.yaml` |
| De roles | El consultor no puede usar ninguna ruta de administración |
| De datos | Archivo, base y API coinciden en todos los hospitales y años |
| Del historial | Publicar un año no cambia los anteriores, y 2019 a 2022 se rechazan |
| Del procesador | Con los datos de 2023 entrega el resultado oficial. No se usa 2024 para probar |
| Del filtro | Un filtro no apto nunca entrega O/E por hospital |
| De privacidad | No hay cifras de 1 a 9 casos, no se deducen combinando filtros y no quedan datos de pacientes |
| De seguridad | Intentos repetidos, archivos maliciosos y modelo alterado |
| De extremo a extremo | Los recorridos de las figuras 2, 3 y 4 en un navegador |
| De carga | RNF01 a RNF03 |
| Con usuarios | RNF15. Las tareas se escriben antes de las sesiones (anexo L) |

## 11. Orden de desarrollo

| Etapa | Resultado | Termina cuando |
|---|---|---|
| 0. Aprobar el plan | Requerimientos, contratos y decisiones cerrados | El autor aprueba este documento |
| 1. Bocetos | Versión final de los bocetos del anexo B | Alguien ajeno al proyecto los entiende sin explicación |
| 2. Base (**lista, 31-12-2026**) | Código anterior rescatado, sin modelos ni datos antiguos | Sus pruebas pasan con las versiones de la Fase 4 |
| 3. Datos | Paquete inicial con 2023 y 2024, y filtros de 2023 | Pasan las pruebas de datos y del filtro |
| 4. Consulta | Indicadores, ficha, filtro y metodología | Se cumplen RF01 a RF13 y RF25 |
| 5. Administración | Sesión y cuentas de administrador | Se cumplen RF16 a RF18 y RF24 |
| 6. Años nuevos | Procesador, informe de control y publicación | Se cumplen RF19 a RF23 |
| 7. Demostración | Predicción y explicación | Coincide con la Fase 4 |
| 8. Calidad | Accesibilidad, carga, privacidad y prueba con usuarios | Se cumplen los requisitos no funcionales |
| 9. Despliegue | Plataforma instalada y manual | Se instala desde cero en el servidor elegido |

La etapa 6 es la más difícil. La 7 es deseable: si falta tiempo, se deja fuera sin afectar el resto.

**Un requerimiento está terminado** cuando cumple su criterio de aceptación, tiene pruebas que pasan, respeta el contrato y está documentado.

## 12. Riesgos

| Riesgo | Qué se hace |
|---|---|
| Publicar resultados con nombre antes de tener la respuesta de FONASA y la revisión ética | Pedir ambas cuanto antes, avisar al profesor guía antes de abrir la plataforma en internet y declararlo en la tesis. Si la respuesta es negativa, se exige cuenta para consultar |
| El servidor recibe datos de pacientes al cargar un año | Carpeta temporal cifrada, procesador sin internet y borrado comprobado. La revisión ética debe considerar este uso |
| Un O/E con nombre se lee como un juicio sobre el hospital | Advertencia fija, sin ranking y situación explicada con palabras |
| El filtro se usa para elegir hospital | No recomienda ni ordena, y no clasifica el resultado filtrado |
| Con muchos filtros, alguno parecerá llamativo solo por azar | Intervalo visible, advertencia y solo filtros aptos |
| Los modelos pierden calidad en años futuros | Informe de control; no se ajustan solos |
| FONASA cambia el formato del archivo | La carga se rechaza sin afectar lo publicado |
| El profesor pide cambios a la Fase 5 | Se genera otro paquete inicial |
| No se consiguen usuarios para la prueba | Buscar participantes desde la etapa 1 |

## 13. Decisiones

| N.º | Tema | Estado |
|---|---|---|
| D1 | Acceso | **Decidido (31-12-2026):** consultor sin cuenta y administrador con cuenta |
| D2 | Identificación | **Decidido (31-12-2026):** nombre y código |
| D3 | Filtro progresivo | **Decidido (31-12-2026):** se incluye, con los límites del análisis (anexo O) |
| D4 | Tasas de contexto y filtros para 2024 | **Pendiente:** consultar al profesor. No cambian los modelos ni la situación, pero exigen volver a usar datos de 2024 |
| D5 | Dónde se instala | **Propuesta:** primero en el computador del autor; después, en el servidor que se acuerde |
| D6 | Código anterior | **Decidido (31-12-2026):** se reutiliza lo que sirve (anexo P) |
| D7 | Modo cerrado para consultar | **Decidido (31-12-2026):** no se usa. La consulta es abierta; si se necesita, se agrega un usuario después |
| D9 | Años del filtro de pacientes | **Decidido (31-12-2026):** junta los últimos 3 años. El O/E oficial sigue siendo anual |
| D8 | Años anteriores | **Decidido (31-12-2026):** apartado propio, solo con años que no entrenaron los modelos |

La sección 13.4 y la decisión D9 de la Fase 1 ya reflejan D1, D2 y D7. Falta que el profesor guía las ratifique.

## 14. Pendiente antes de programar

1. Cerrar D4 y D5, y avisar al profesor guía de D1 a D3 y D7.
2. Enviar la carta a FONASA y presentar el proyecto al Comité de Ética.
3. Hacer la entrevista breve a una persona de calidad o gestión que pide la Fase 1. Puede cambiar los requerimientos.
4. Recibir la revisión del informe de la Fase 5. Se puede avanzar en bocetos mientras tanto.
5. Resolver los resultados por hospital de modelos anteriores que ya están en el GitHub público. Son de modelos que ya no se usan y podrían confundirse con los vigentes.

---

# Anexos

## A. Historias de usuario

| N.º | Como… | quiero… | para… | Requerimientos |
|---|---|---|---|---|
| H1 | consultor de calidad | ver qué hospitales están fuera de lo esperado | decidir dónde mirar primero | RF02 a RF05 |
| H2 | consultor de calidad | leer mortalidad y estadía de un hospital juntas | no concluir con un solo indicador | RF06, RF09 |
| H3 | consultor de gestión | saber si un resultado depende del modelo | no pedir una revisión sin fundamento | RF05, RF07 |
| H4 | consultor de gestión | ver los resultados en un grupo de pacientes | saber dónde enfocar la revisión | RF12, RF13 |
| H5 | integrante de la comisión | revisar el método y los límites no cumplidos | evaluar si el indicador es confiable | RF11 |
| H9 | consultor de gestión | ver los años anteriores de un hospital | saber si un resultado se repite o es aislado | RF25 |
| H6 | cualquier persona | probar un perfil inventado | entender cómo influyen los factores | RF14, RF15 |
| H7 | administrador | cargar un año nuevo y revisarlo antes de publicar | mantener la plataforma al día sin errores | RF19 a RF23 |
| H8 | administrador | crear y desactivar administradores | repartir el trabajo y cortar accesos | RF17, RF18 |

## B. Bocetos

Muestran la distribución, no el diseño final. Los nombres, códigos y valores son inventados.

![Boceto de la pantalla Indicadores](figuras/boceto_indicadores.svg)

*Figura 8. Indicadores. La advertencia queda arriba y siempre visible.*

![Boceto de la ficha de un hospital](figuras/boceto_ficha.svg)

*Figura 9. Ficha. Los dos indicadores se leen juntos.*

![Boceto del filtro de pacientes](figuras/boceto_filtro.svg)

*Figura 10. Filtro de pacientes. A la izquierda, un filtro apto; a la derecha, uno que solo permite el resumen nacional.*

![Boceto de la administración](figuras/boceto_admin.svg)

*Figura 11. Administración. Carga de años y cuentas de administrador.*

![Boceto de la demostración](figuras/boceto_demo.svg)

*Figura 12. Demostración. No menciona hospitales.*

![Boceto de los años anteriores](figuras/boceto_historial.svg)

*Figura 13. Años anteriores. Cada año se calcula por separado.*

**Pautas visuales:** azul para «bajo», naranjo para «sobre», gris para «dentro» y morado para «depende del modelo». Cada situación tiene además su propia forma y su texto. En celular, la tabla aparece antes que el embudo.

## C. Textos que siempre se muestran

Borradores, para revisar con el profesor y con los usuarios.

| Dónde | Texto |
|---|---|
| Junto a cada indicador | «Este resultado indica dónde conviene revisar. No mide por sí solo la calidad de la atención.» |
| Situación «bajo» | «Menos de lo esperado. No significa necesariamente una mejor atención: puede deberse a altas o traslados anticipados, o al registro.» |
| Situación «sobre» | «Más de lo esperado. No significa necesariamente una peor atención: puede deberse a la gravedad de los pacientes o al registro.» |
| Situación «depende del modelo» | «El resultado cambia según cómo se construye el modelo. No permite sacar una conclusión.» |
| Hospitales de mediana complejidad | «En este grupo el modelo espera más muertes y días que los observados. Lea también la comparación con su grupo.» |
| Años anteriores | «Cada año usa solo sus propios pacientes. Una diferencia entre dos años puede deberse al azar: compare los intervalos.» |
| Año 2023 | «Este año se usó para calibrar los modelos, no para entrenarlos.» |
| Resultado filtrado | «Resultado para un grupo de pacientes, con los años indicados juntos. No reemplaza el resultado del hospital y puede variar más por azar.» |
| Filtro no apto | «Con estas condiciones no se puede comparar hospitales de forma confiable. Se muestra el resumen nacional.» |
| Tasas no calculadas | «No disponible para este año.» |
| Demostración | «Ejemplo educativo con un perfil inventado. No ingrese datos de una persona real ni lo use para decisiones médicas.» |

## D. Diccionario del archivo de indicadores

Una fila por hospital, año e indicador. La clave es `codigo`, `anio` e `indicador`.

| Columna | Tipo | Regla que revisa el cargador |
|---|---|---|
| `codigo` | Texto de 6 dígitos | Existe en `hospital.csv` |
| `anio` | Entero | 2023 o posterior |
| `indicador` | Texto | `mortalidad` o `estadia` |
| `n_egresos` | Entero | 500 o más |
| `observado` | Número | Muertes enteras; o días, con tope de 53 por egreso |
| `esperado` | Número | Mayor que 0, después del ajuste anual |
| `oe` | Número | Igual a observado dividido por esperado, con tolerancia de 0,000001 |
| `ic_inf`, `ic_sup` | Número | El O/E está entre ambos |
| `lim_inf_95`, `lim_sup_95`, `lim_inf_998`, `lim_sup_998` | Número | El límite de 99,8 % contiene al de 95 % |
| `situacion` | Texto | Cumple la regla 4. Para 2023 y 2024, los totales coinciden con el informe de la Fase 5 |
| `motivo_depende` | Lista | Con valores solo si la situación es `depende_del_modelo` |
| `oe_grupo`, `zona_grupo` | Número y texto | Provienen de los factores fijados con 2023. En la API van dentro de `comparacion_grupo` |
| `suprimido` | Sí o no | Si es sí, todas las cifras del resultado, sus límites y su situación van vacías |

**Condiciones de lectura.** Se calculan al preparar los datos, no al consultar, con las reglas de la sección 11.3 de la Fase 1. En 2024 faltan tres medidas; por eso esas condiciones llevan `completa = no` y la pantalla lo informa.

## E. Estados

```mermaid
stateDiagram-v2
  direction LR
  [*] --> Recibida
  Recibida --> Rechazada: archivo no válido
  Recibida --> Procesando
  Procesando --> Rechazada: falla un paso
  Procesando --> PorRevisar: informe listo
  PorRevisar --> Publicada: el administrador aprueba
  PorRevisar --> Descartada: el administrador descarta
```

*Figura 14. Estados de una carga. Al salir de «Procesando» ya no quedan datos de pacientes. Una versión publicada puede reemplazarse por otra o volver a activarse.*

```mermaid
stateDiagram-v2
  direction LR
  [*] --> Inicial: se crea la cuenta
  Inicial --> Habilitada: cambia la clave
  Habilitada --> Bloqueada: 5 intentos fallidos
  Bloqueada --> Habilitada: pasan 15 minutos
  Inicial --> Desactivada: la desactiva otro
  Habilitada --> Desactivada: la desactiva otro
```

*Figura 15. Estados de una cuenta de administrador. Una cuenta inicial solo puede cambiar su clave.*

## F. Ambientes y configuración

| Ambiente | Para qué | Datos |
|---|---|---|
| Desarrollo | Programar y probar | Inventados |
| Pruebas | Pruebas automáticas en cada cambio | Inventados |
| Producción | Uso real, con consulta abierta | Paquete inicial y años nuevos |

La prueba del procesador con 2023 se hace solo en el computador del autor, porque usa datos de pacientes.

```mermaid
flowchart LR
  I[Internet o red de la universidad] -- puerto 443 --> N[Contenedor web]
  subgraph H[Servidor]
    N -- red interna --> A[Contenedor API]
    A -- red interna --> B[(Contenedor PostgreSQL)]
    C[Contenedor procesador] -- red interna --> B
    A --- T[/Carpeta temporal cifrada/]
    C --- T
    A --- M[/Modelos, solo lectura/]
    C --- M
  end
```

*Figura 16. Despliegue. Solo el puerto 443 queda abierto.*

Las claves y direcciones van en variables de entorno, en un archivo que no se sube a GitHub. El repositorio incluye un ejemplo sin valores reales. Requisitos iniciales propuestos: 4 núcleos, 16 GB de memoria y 20 GB de disco, por el procesamiento de un año. Se confirman con la prueba de 2023.

## G. Seguridad: qué puede salir mal

| Amenaza | Protección | Prueba |
|---|---|---|
| Un consultor intenta usar la administración | El servidor revisa la sesión en cada ruta, aunque la web oculte el botón | Recorrer todas las rutas sin sesión |
| Adivinar claves | Mínimo 12 caracteres, límite de intentos y un mensaje que no revela si el usuario existe | Intentos repetidos |
| Robo de la sesión | Cookie protegida, HTTPS, vencimiento y cierre al desactivar la cuenta | Usar una sesión cerrada |
| Un administrador pierde su clave o actúa mal | Otro lo desactiva; todo queda registrado; se puede volver a la versión anterior | Simular el caso |
| Solicitudes falsas desde otra página | Token CSRF y `SameSite` | Enviar sin token |
| Archivo subido malicioso o gigante | Un solo archivo por ZIP, límite de tamaño al abrirlo, sin ejecutar nada y procesador sin internet | ZIP engañoso |
| Fuga de datos de pacientes | Cifrado, borrado al terminar o a las 24 horas, y fuera de la base, los respaldos y los registros | Buscar restos después de procesar |
| Modelo o paquete alterado | Huella revisada **antes** de abrir el archivo | Cambiar un byte |
| Deducir una cifra oculta combinando filtros | Máximo 3 condiciones, conteos redondeados a la decena y supresión conjunta | Intento automático de reconstrucción |
| Inyección de código o SQL | Consultas con parámetros, validación y política de contenido | Entradas maliciosas |
| Saturar la plataforma | Límite de solicitudes por dirección | Prueba de carga |
| Librerías con fallas conocidas | Versiones fijas y revisión automática | Integración continua |

## H. Operación y mantención

| Tarea | Cómo se hace |
|---|---|
| Vigilar | `GET /salud` revisa la base, los datos y los modelos |
| Registrar | Fecha, ruta, resultado y duración. Nunca claves, sesiones, filtros ni perfiles |
| Conservar registros | Técnicos: 90 días. Acciones de administradores: 2 años (propuesta) |
| Respaldar | Base completa, una vez al día y después de cada publicación. La carpeta temporal queda excluida |
| Recuperar | Objetivo propuesto: menos de 1 hora, con pérdida máxima de un día |
| Actualizar | Respaldar, instalar la versión nueva, probar y volver atrás si falla |
| Agregar un año | Un administrador lo carga, revisa el informe de control y lo publica |
| Revisar los modelos | Si un año supera los límites de calibración, se decide fuera de la plataforma si corresponde reentrenar |

**Si algo falla:** si los modelos no pasan la revisión, se desactivan la demostración y las cargas, pero la consulta sigue funcionando. Si falla el procesador, la versión publicada no cambia. Si falla la base, la web muestra un aviso.

## I. Organización del código

```
plataforma/
  api/          rutas, servicios, repositorios, predictor y pruebas
  procesador/   preparación, predicción, O/E, filtros y control de un año
  inicial/      genera el paquete de 2023 y 2024 desde la Fase 5
  web/          pantallas, componentes y pruebas
  contratos/    openapi.yaml y paquete_datos.schema.json
  despliegue/   Docker, servidor web y ejemplo de configuración
```

- **Ramas:** `main` siempre funciona. Cada requerimiento se desarrolla en una rama corta y entra solo si pasan las pruebas.
- **Revisión automática en cada cambio:** formato, tipos, pruebas, contrato, librerías y búsqueda de claves o datos por hospital.
- **Versiones:** 0.x durante el desarrollo; 1.0 al cumplir todo lo esencial.
- **Cambios al plan:** se anotan con fecha, motivo y requerimientos afectados. Si cambia un contrato, se cambia primero el contrato y después el código.

## J. Decisiones de diseño

| Decisión | Alternativa descartada | Motivo |
|---|---|---|
| Consultor sin cuenta | Cuenta para todos | La consulta es para cualquier persona; menos datos personales que cuidar |
| Resultados calculados antes y guardados | Calcular el O/E al consultar | Evita diferencias con el informe, y la base no guarda datos de pacientes |
| Filtro con 3 años juntos | Un solo año | Con más casos varía menos por azar; a cambio, tarda más en mostrar un cambio reciente |
| Filtros calculados antes | Filtrar pacientes en el momento | Exigiría guardar datos de pacientes y permitiría deducir casos |
| Nombre y código | Solo códigos | Un equipo de gestión reconoce el hospital por su nombre, y el código oficial tampoco lo oculta |
| Revisión humana antes de publicar | Publicar en forma automática | Un archivo con errores podría mostrar resultados falsos de un hospital |
| Tabla de tareas en PostgreSQL | Redis o Celery | Se procesa un año a la vez |
| Sesión en el servidor con cookie | Token JWT en el navegador | Se puede cortar el acceso de inmediato |
| Partir del código anterior | Escribir todo de nuevo | Su estructura funciona y tiene pruebas |
| Efectos quitando un factor | SHAP | Es más simple de explicar y no requiere otra librería |

## K. Trazabilidad

Muestra que cada criterio de la Fase 1, y cada decisión nueva, tiene requerimientos y una prueba.

| Criterio | Requerimientos | Prueba |
|---|---|---|
| Indicadores por hospital | RF02 a RF06, RF08 | De datos y de extremo a extremo |
| Lectura responsable | RF07, RF09, RF10 | De extremo a extremo y con usuarios |
| Metodología | RF11 | De extremo a extremo |
| Demostración del modelo | RF14, RF15 | Comparación con la Fase 4 |
| U1, utilidad | RF02 a RF13, RNF15 | Con usuarios |
| O1, respuesta rápida | RNF01, RNF02 | De carga |
| O2, privacidad | RF23, RNF04 a RNF06 | De privacidad |
| O3, consistencia | RF20, RNF12 | De datos y del procesador |
| O4, reproducibilidad | RNF16, RNF18 | Instalación desde cero |
| O5, uso responsable | RF03, RF10, RF13 y RF21 | De roles y revisión de funciones |
| Roles (D1) | RF01, RF16 a RF18, RF24, RNF09 | De roles |
| Años futuros (D1) | RF19 a RF23, RNF03 | Del procesador |
| Filtro (D3) | RF12, RF13 | Del filtro |
| Años anteriores (D8) | RF25 | Del historial |

## L. Prueba con usuarios

Seis tareas, para cinco personas con perfil de calidad o gestión. Las respuestas correctas se fijan antes de la primera sesión.

1. Encontrar los hospitales con mortalidad sobre lo esperado en 2024.
2. Decir si un hospital indicado cambió de situación entre 2023 y 2024.
3. Explicar qué significa «depende del modelo» en un caso concreto.
4. Leer un caso «bajo lo esperado» y nombrar una explicación distinta de una mejor atención.
5. Usar el filtro de pacientes y explicar por qué a veces muestra solo el resumen nacional.
6. Responder si la plataforma permite decir cuál es el mejor hospital, y por qué.

**Meta:** al menos 4 de 5 aciertos en cada tarea. Se registran aciertos, tiempo y comentarios, sin nombres. Conviene preguntar al Comité de Ética si esta prueba necesita consentimiento informado.

## M. Supuestos, dependencias y recortes

**Supuestos:** hasta 20 consultores a la vez, un año nuevo por vez, el mismo formato de FONASA y un solo desarrollador.

**Depende de otros:** respuesta de FONASA, revisión ética, revisión de la Fase 5, un servidor y participantes para la prueba.

**Si falta tiempo, se recorta en este orden:** la explicación de la demostración (RF15); la demostración completa (RF14); y los filtros de dos condiciones, dejando solo los de una. No se recortan las advertencias, la privacidad, el informe de control ni las pruebas de datos.

## N. Glosario

| Término | Significado |
|---|---|
| API | Parte del sistema que entrega los datos a la web |
| Contrato | Acuerdo escrito sobre qué datos se entregan y en qué formato |
| CSRF | Ataque en que otra página envía solicitudes usando la sesión de una persona |
| Confiabilidad | Parte de la diferencia entre hospitales que no se explica por azar |
| Embudo | Gráfico que muestra qué resultados se alejan de lo esperado según el tamaño del hospital |
| GRD | Grupos relacionados por el diagnóstico: sistema que clasifica las hospitalizaciones |
| Huella SHA-256 | Código que cambia si el archivo cambia |
| O/E | Lo observado dividido por lo esperado. Un valor de 1 significa «igual a lo esperado» |
| Paquete de datos | Archivos revisados que se cargan en la plataforma |
| Regla 4 | Solo se informa bajo, dentro o sobre si el resultado se mantiene en las dos pruebas |
| Suprimido | Cifra oculta porque se basa en 1 a 9 casos |

## O. Análisis del filtro progresivo

**Pregunta:** ¿filtrar pacientes vuelve inestable el O/E? **Respuesta:** sí, sobre todo en mortalidad. El O/E oficial no cambia, pero el O/E filtrado pierde confiabilidad con cada condición.

Se usaron los 62 hospitales de 2023. Los criterios se fijaron antes de correr el análisis: el modelo sigue calibrado (F1), se pueden mostrar al menos 31 hospitales (F2) y al menos 70 % de la variación entre hospitales no es azar, en el hospital mediano (F3). Se probaron 600 combinaciones por nivel.

| Condiciones | Mortalidad: filtros aptos | Mortalidad: hospitales mostrables | Estadía: filtros aptos | Estadía: hospitales mostrables |
|---|---|---|---|---|
| 1 | 50 % | 62 | 97 % | 62 |
| 2 | 14 % | 40 | 74 % | 58 |
| 3 | 1 % | 1 | 43 % | 35 |
| 4 | 0 % | 0 | 20 % | 4 o 5 |
| 5 | 0 % | 0 | 1 % | 0 |
| 6 | 0 % | 0 | 0 % | 0 |

*Hospitales mostrables: mediana de las combinaciones. Las combinaciones se eligieron a partir de pacientes reales, así que las más comunes pesan más.*

**Por qué ocurre.** Hay menos muertes por hospital. Con 2 condiciones, un hospital tiene en promedio 27 % de probabilidad de alejarse más de 20 % de lo esperado solo por azar. La estadía resiste más porque cada egreso aporta días, mientras que las muertes son pocas.

### Calibración y volatilidad por tipo de filtro

Se midió después, con 300 combinaciones de cada tipo. Es descriptivo y no cambió los criterios. El margen es cuánto puede moverse el O/E de un hospital mediano solo por azar.

| Filtro | Mortalidad: calibrados | Mortalidad: margen | Estadía: calibrados | Estadía: margen |
|---|---|---|---|---|
| 1 comorbilidad | 99 % | ± 0,28 | 100 % | ± 0,07 |
| 2 comorbilidades | 85 % | ± 0,52 | 99 % | ± 0,13 |
| 3 comorbilidades | 74 % | ± 1,16 | 90 % | ± 0,32 |
| 1 comorbilidad y 1 característica | 79 % | ± 0,50 | 98 % | ± 0,12 |
| 1 comorbilidad y 2 características | 62 % | ± 1,13 | 94 % | ± 0,19 |

Sin filtro, el margen es ± 0,11 en mortalidad y ± 0,02 en estadía. El problema principal es la falta de casos, no la calibración: los filtros claramente descalibrados son 4 % o menos en todos los tipos. La comorbilidad que no cumple en mortalidad es cáncer metastásico, con un O/E de 1,13.

### Cómo se implementa

| Caso | Qué muestra |
|---|---|
| Filtro apto | O/E por hospital con su intervalo, sin clasificarlo como bajo o sobre |
| Filtro no apto | Resumen nacional: egresos redondeados y mortalidad o estadía promedio |
| Menos de 100 egresos en el país o de 1 a 9 muertes | «Casos insuficientes» |

- **Junta los últimos 3 años.** Se suman los observados y los esperados de cada hospital y se divide una sola vez; no se promedian los O/E. Al cargar un año, sale el más antiguo. La pantalla dice siempre qué años incluye.
- **Mientras no haya 3 años,** usa los disponibles. Hoy es solo 2023; agregar 2024 depende de la decisión D4.
- **Los criterios F1 a F3 se revisan con los años juntos,** no se suponen cumplidos.
- **Máximo 3 condiciones.** Con 4 no queda ningún filtro apto en mortalidad.
- **Mortalidad, una condición:** 8 filtros aptos de 54. Son 60 a 74 años, 75 o más, hombre, mujer, ingreso de urgencia, enfermedades respiratorias, hipertensión sin complicaciones y diabetes sin complicaciones.
- **Estadía, una condición:** 39 filtros aptos de 54.
- **Dos condiciones:** 10 pares aptos en mortalidad y 171 en estadía, de 1.250.
- **Tres condiciones:** la lista completa se calcula en la etapa 3, con los mismos criterios.
- **No se clasifica** el resultado filtrado, porque la regla 4 no se probó en grupos de pacientes.
- **En cada año nuevo** se revisan los mismos criterios, y un filtro puede dejar de ser apto.

**Límites del análisis:** se hizo con un solo año. Un filtro apto indica que la diferencia entre hospitales no es solo azar; no que se deba a la atención.

Protocolo, programa y tablas: carpeta `analisis_filtro/`.

## P. Qué se reutiliza del código anterior

Se revisaron las dos versiones anteriores. En `plataforma_web`, las 124 pruebas de la API y las 15 de la web pasan.

| Parte | Decisión | Motivo |
|---|---|---|
| Estructura de la API, errores y configuración | **Reutilizar** | Está ordenada por capas y tiene pruebas |
| Sesión, claves Argon2, límite de intentos y auditoría | **Reutilizar** | Cubre RF16 y RF24 casi completos |
| Pantalla y rutas de administración de usuarios | **Adaptar** | Ya crea y desactiva usuarios; se elimina el rol lector y se agrega la clave temporal |
| Carga verificada con huellas y revisión de privacidad | **Adaptar** | Sirve la idea; cambian los archivos |
| Base de la web: navegación, estilos, cliente de la API y pruebas | **Adaptar** | Cambian las pantallas y los textos |
| Gráfico de embudo de `fase6_despliegue` | **Adaptar** | Cambian los límites y se agrega «depende del modelo» |
| Docker y HTTPS | **Adaptar** | Falta el procesador |
| Motor de predicción LightGBM y SHAP | **Descartar** | Los modelos vigentes son regresiones |
| Datos, resultados y copias de los modelos | **Descartar** | Son de modelos anteriores |
| Simulador, exploración y sus textos | **Descartar** | Dependen de los modelos anteriores |
| Procesador de años nuevos | **Crear** | No existía |
| Filtro de pacientes | **Crear** | Lo anterior usaba otro método |

**Comprobado en la etapa 2 (31-12-2026):** se usa Python 3.12.3, el mismo de la Fase 4. Con él pasan las 124 pruebas anteriores. Los dos modelos dan resultados idénticos en el entorno nuevo, con 5.000 perfiles inventados. La base está en la carpeta `plataforma/`.

El código anterior no se borra: lo que se reutiliza se copia a la carpeta `plataforma/`, y el resto pasa a `archivo/` cuando la versión nueva funcione.
