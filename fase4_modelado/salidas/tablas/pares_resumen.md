# Lectura por grupo de pares del indicador por hospital (Enmienda E-pares, Fase 4 v1.1)

El resultado original del embudo nacional se conserva íntegro y se presenta junto a la lectura por pares.
Los factores de 2023 se guardan en `modelos/factores_pares.json` para aplicarlos fijos en el año de prueba.

## Factores de grupo (con IC 95 % por remuestreo de hospitales), tau2 y fuera del 95 % (2023)

| tarea      | grupo_pares                    |   establecimientos_grupo |   factor_grupo |   factor_ic95_inf |   factor_ic95_sup |   tau2_original |   tau2_pares |   fuera_95_original |   fuera_95_pares |   pct_fuera_95_pares |
|:-----------|:-------------------------------|-------------------------:|---------------:|------------------:|------------------:|----------------:|-------------:|--------------------:|-----------------:|---------------------:|
| mortalidad | General de alta complejidad    |                       52 |         1.0214 |            0.9674 |            1.0757 |          0.0284 |       0.0229 |                   5 |                8 |               0.129  |
| mortalidad | General de mediana complejidad |                       10 |         0.7311 |            0.6472 |            0.8105 |          0.0284 |       0.0229 |                   5 |                8 |               0.129  |
| estadia    | General de alta complejidad    |                       52 |         1.013  |            0.9826 |            1.0424 |          0.0105 |       0.0084 |                  10 |               12 |               0.1935 |
| estadia    | General de mediana complejidad |                       10 |         0.8317 |            0.729  |            0.9368 |          0.0105 |       0.0084 |                  10 |               12 |               0.1935 |

## Cambios de zona: embudo original frente a lectura por pares (2023)

| tarea      | zona_original   | zona_pares   |   establecimientos |   proporcion |
|:-----------|:----------------|:-------------|-------------------:|-------------:|
| mortalidad | bajo            | bajo         |                  3 |       0.0484 |
| mortalidad | bajo            | dentro       |                  1 |       0.0161 |
| mortalidad | dentro          | bajo         |                  3 |       0.0484 |
| mortalidad | dentro          | dentro       |                 53 |       0.8548 |
| mortalidad | dentro          | sobre        |                  1 |       0.0161 |
| mortalidad | sobre           | sobre        |                  1 |       0.0161 |
| estadia    | bajo            | bajo         |                  7 |       0.1129 |
| estadia    | dentro          | bajo         |                  1 |       0.0161 |
| estadia    | dentro          | dentro       |                 50 |       0.8065 |
| estadia    | dentro          | sobre        |                  1 |       0.0161 |
| estadia    | sobre           | sobre        |                  3 |       0.0484 |

## Criterios V1, V3 y V4 (original frente a lectura por pares)

### V1 — Concordancia del modelo principal con el modelo comparado (umbral kappa >= 0,60)

| tarea      | modelo_comparado   |   kappa_original |   kappa_pares |   rho_original |   rho_pares |   cambian_zona_original |   cambian_zona_pares | cumple_v1_original   | cumple_v1_pares   |
|:-----------|:-------------------|-----------------:|--------------:|---------------:|------------:|------------------------:|---------------------:|:---------------------|:------------------|
| mortalidad | lightgbm           |           0.9017 |        1      |         0.9962 |      0.9952 |                       1 |                    0 | True                 | True              |
| estadia    | lightgbm           |           0.94   |        0.9019 |         0.9975 |      0.9972 |                       1 |                    2 | True                 | True              |

### V3 — Estabilidad anual entre 2022 y 2023 (umbral Spearman >= 0,70)

| tarea      |   establecimientos_comunes |   rho_original |   rho_pares |   kappa_original |   kappa_pares |   cambian_zona_original |   cambian_zona_pares | cumple_v3_original   | cumple_v3_pares   |
|:-----------|---------------------------:|---------------:|------------:|-----------------:|--------------:|------------------------:|---------------------:|:---------------------|:------------------|
| mortalidad |                         60 |         0.8772 |      0.8291 |           0.7849 |        0.6396 |                       2 |                    4 | True                 | True              |
| estadia    |                         60 |         0.9369 |      0.9196 |           0.8738 |        0.8942 |                       2 |                    2 | True                 | True              |

### V4 — Brecha entre grupos de pares reportada explícitamente (2023)

| tarea      | grupo_pares                    |   establecimientos |   egresos |   oe_original_brecha |   oe_pares | cumple_v4_original   |
|:-----------|:-------------------------------|-------------------:|----------:|---------------------:|-----------:|:---------------------|
| mortalidad | General de alta complejidad    |                 52 |    487411 |               1.0214 |          1 | True                 |
| mortalidad | General de mediana complejidad |                 10 |     30160 |               0.7311 |          1 | False                |
| estadia    | General de alta complejidad    |                 52 |    442337 |               1.013  |          1 | True                 |
| estadia    | General de mediana complejidad |                 10 |     27913 |               0.8317 |          1 | False                |

## V2 — Sensibilidades en 2023 (original frente a lectura por pares)

| tarea      | variante                     | incluida_en_robustez   |   kappa_original |   kappa_pares |   fraccion_siguen_marcados_original |   fraccion_siguen_marcados_pares | cumple_v2_original   | cumple_v2_pares   |
|:-----------|:-----------------------------|:-----------------------|-----------------:|--------------:|------------------------------------:|---------------------------------:|:---------------------|:------------------|
| mortalidad | simple                       | True                   |           0.8819 |        1      |                                 0.8 |                           1      | True                 | True              |
| mortalidad | lightgbm                     | True                   |           0.9017 |        1      |                                 1   |                           1      | True                 | True              |
| mortalidad | hospitalizacion_domiciliaria | True                   |           0.6884 |        0.8021 |                                 1   |                           0.875  | True                 | True              |
| mortalidad | con_sospechosas              | True                   |           0.639  |        0.7786 |                                 0.8 |                           0.75   | True                 | True              |
| mortalidad | sin_comorbilidades           | False                  |           0.8195 |        0.8604 |                                 1   |                           0.875  | True                 | True              |
| mortalidad | S2_con_nivel_cuidado         | True                   |           0.4159 |        0.6327 |                                 0.6 |                           0.625  | False                | False             |
| mortalidad | S3_sin_condicionales         | True                   |           0.4746 |        0.5833 |                                 0.4 |                           0.5    | False                | False             |
| mortalidad | S4_sin_codigos_desenlace     | True                   |           1      |        0.8434 |                                 1   |                           0.75   | True                 | True              |
| mortalidad | S5_sin_pandemia              | True                   |           0.8819 |        0.9258 |                                 0.8 |                           0.875  | True                 | True              |
| mortalidad | S6_opcion_b                  | True                   |           1      |        0.8426 |                                 1   |                           0.75   | True                 | True              |
| mortalidad | S11_sin_u07                  | True                   |           1      |        0.9258 |                                 1   |                           0.875  | True                 | True              |
| mortalidad | S12_elixhauser_10            | True                   |           1      |        0.8426 |                                 1   |                           0.75   | True                 | True              |
| estadia    | simple                       | True                   |           1      |        1      |                                 1   |                           1      | True                 | True              |
| estadia    | lightgbm                     | True                   |           0.94   |        0.9019 |                                 0.9 |                           0.9167 | True                 | True              |
| estadia    | hospitalizacion_domiciliaria | True                   |           0.8199 |        0.8473 |                                 0.8 |                           0.8333 | True                 | True              |
| estadia    | con_sospechosas              | True                   |           0.94   |        0.9493 |                                 0.9 |                           0.9167 | True                 | True              |
| estadia    | sin_comorbilidades           | False                  |           0.8854 |        0.8576 |                                 0.9 |                           0.9167 | True                 | True              |
| estadia    | S2_con_nivel_cuidado         | True                   |           0.8019 |        0.7721 |                                 0.7 |                           0.6667 | True                 | False             |
| estadia    | S3_sin_condicionales         | True                   |           0.8355 |        0.8044 |                                 0.9 |                           0.8333 | True                 | True              |
| estadia    | S4_sin_codigos_desenlace     | True                   |           1      |        1      |                                 1   |                           1      | True                 | True              |
| estadia    | S5_sin_pandemia              | True                   |           1      |        1      |                                 1   |                           1      | True                 | True              |
| estadia    | S11_sin_u07                  | True                   |           1      |        1      |                                 1   |                           1      | True                 | True              |
| estadia    | S12_elixhauser_10            | True                   |           0.94   |        0.8576 |                                 0.9 |                           0.9167 | True                 | True              |

## Robustez entre versiones distintas de 2023 (excluye duplicados y prueba de esfuerzo)

| tarea      |   versiones_distintas | duplicados_omitidos   |   establecimientos_100_original |   establecimientos_ge85_original |   establecimientos_gt50_original |   establecimientos_100_pares |   establecimientos_ge85_pares |   establecimientos_gt50_pares |
|:-----------|----------------------:|:----------------------|--------------------------------:|---------------------------------:|---------------------------------:|-----------------------------:|------------------------------:|------------------------------:|
| mortalidad |                    12 | simple                |                               2 |                                3 |                                5 |                            3 |                             4 |                             7 |
| estadia    |                    11 | simple                |                               6 |                                7 |                               10 |                            7 |                             8 |                            12 |
