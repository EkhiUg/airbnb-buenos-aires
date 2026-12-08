# Estimación de precios publicados de alquiler temporario en Buenos Aires

**Trabajo práctico de Aprendizaje Automático**  
**Integrantes:** Aitzol Rivera, Paula Tapias, Ekhi Ugarte y Gari Garcia  
Diciembre de 2026

## Resumen

Este informe documenta el desarrollo de un proyecto de aprendizaje automático de principio a fin para estimar el precio publicado por noche (`price`, en ARS) de anuncios de alquiler temporario en la Ciudad Autónoma de Buenos Aires (CABA). A partir del corte público de Inside Airbnb de septiembre de 2026 (29.753 anuncios y 90 columnas), se realizó un análisis exploratorio detallado, se eliminaron columnas con fuga de información y se conservaron 27.138 registros en el rango operativo 25.000–900.000 ARS.

Se construyó un pipeline reproducible libre de *data leakage* y se compararon tres modelos manuales (`DummyRegressor` mediana, `Ridge` y `Random Forest`) frente a una búsqueda automatizada **AutoML con FLAML** (6 familias de algoritmos exploradas con validación cruzada de 5 folds). Seleccionando el modelo ganador estrictamente por **CV MAE** sin tocar el conjunto de prueba, **AutoML (FLAML — XGBoost)** obtuvo el mejor desempeño en validación cruzada (**35.029 ARS**, reduciendo el error un 34,0% respecto del baseline). En la evaluación única final sobre `test` alcanzó un **MAE de 35.512 ARS**, un **MAPE de 29,15%**, un **RMSE de 62.173 ARS** y un **$R^2$ de 0,535**. El análisis de *permutation importance* confirmó que capacidad (`accommodates`), ubicación (`latitude`), cantidad de baños (`bathrooms_num`) y disponibilidad (`availability_30`) son los principales factores predictivos. Por último, se incluye un **Apéndice de problemas encontrados** (técnicos, metodológicos y de trabajo en equipo).

**Palabras clave:** regresión, precios, Airbnb, CABA, AutoML, FLAML, XGBoost, permutation importance.

## 1. Introducción

### 1.1 Contexto y motivación

El mercado de alquiler temporario en Buenos Aires presenta una gran heterogeneidad: dos propiedades de tamaño similar pueden publicarse a precios muy distintos según el barrio, el tipo de habitación, los servicios incluidos y la reputación del anuncio. Contar con un modelo predictivo basado en datos públicos tiene aplicación práctica directa como referencia inicial de *pricing* para anfitriones y como herramienta exploratoria para analistas del mercado, teniendo siempre presente que el precio publicado no equivale necesariamente al precio final pactado en una transacción.

La pregunta que guía el trabajo es: **¿en qué medida las características registradas en un anuncio permiten estimar su precio publicado por noche?** El problema se formula como una tarea de regresión supervisada cuya variable objetivo es `price` (ARS por noche).

### 1.2 Objetivos y alcance

El objetivo general es recorrer el ciclo completo de un proyecto de aprendizaje automático —desde la exploración y limpieza hasta el contraste entre modelos manuales y AutoML— evaluando su desempeño global, por segmentos y sus limitaciones:

- Auditar la calidad del dataset crudo (nulos, valores extremos y fugas de información).
- Diseñar un preprocesamiento reproducible encapsulado en `Pipeline` sin fuga desde `test`.
- Comparar modelos manuales de complejidad creciente (`DummyRegressor`, `Ridge`, `Random Forest`) frente a **AutoML con FLAML** bajo un mismo criterio de validación cruzada (5 folds).
- Evaluar el modelo ganador sobre `test`, analizar dónde se equivoca más, medir la importancia de sus variables y documentar de forma transparente los problemas encontrados.

El estudio se acota a un único corte temporal de CABA (septiembre de 2026) y al rango operativo de 25.000–900.000 ARS/noche. No contempla un servicio productivo de inferencia ni validación temporal sobre meses futuros.

## 2. Datos y análisis exploratorio

### 2.1 Fuente, estructura y variable objetivo

El dataset proviene de Inside Airbnb (2026) para CABA (`data/listings.csv.gz`, relevado entre el 25 y el 27 de septiembre de 2026). Contiene **29.753 anuncios** y **90 columnas** (37 flotantes, 24 enteras y 29 de texto).

La variable objetivo `price` venía formateada como texto (`"$186,530.00"`) y presentaba **2.119 valores faltantes (7,12%)**. Tras convertirla a numérico, su distribución mostró una asimetría extrema hacia la derecha:

| Estadístico (`price` crudo) | Valor (ARS) | Observación |
| :--- | ---: | :--- |
| Mínimo | 246,59 | Probable error de carga (todas las cotizaciones están en ARS) |
| Percentil 25 | 79.498,50 | Inicio del rango masivo |
| Mediana (P50) | 106.393,00 | Referencia central del mercado |
| Media | 277.767,00 | 2,61 veces la mediana (fuerte sesgo) |
| Percentil 75 | 148.677,25 | Tercer cuartil |
| Percentil 99 | 899.463,19 | Techo del 99% del mercado |
| Máximo | 160.563.760,00 | Precios de bloqueo en habitaciones comunes |

Para dimensionar el efecto de las colas extremas, se evaluó un predictor constante igual a la mediana sobre todos los registros con precio frente al rango 25.000–900.000 ARS: el **RMSE se infla 37,3 veces** (de 95.144 a 3.549.251 ARS), mientras que el **MAE solo crece 3,8 veces** (de 53.061 a 201.983 ARS). Esta sensibilidad empírica fundamenta el uso de MAE como métrica principal.

![Distribución del precio y boxplot por tipo de habitación](docs/figuras/fig_06_0.png)

*Figura 1. Distribución del precio en escala logarítmica, zoom al rango operativo (25k–900k ARS) y dispersión por tipo de habitación.*

### 2.2 Valores faltantes y fugas de información

Cuarenta y siete de las 90 columnas presentaban valores faltantes: **14 columnas estaban 100% vacías** (entre ellas `bathrooms`, `host_since`, `instant_bookable` y `neighbourhood_group_cleansed`) y otras 2 superaban el 90% (`license` con 98,28% y `source` con 92,90%). Las variables de reseñas tenían 10,72% de nulos, mientras que `bathrooms_text` apenas registraba 0,07%, permitiendo rescatar la cantidad de baños pese a que `bathrooms` estaba vacía.

![Columnas con mayor porcentaje de valores nulos](docs/figuras/fig_04_2.png)

*Figura 2. Top 22 columnas con mayor proporción de valores faltantes y umbral de descarte del 50%.*

Además, la auditoría del esquema 2026 de Inside Airbnb detectó **6 columnas con fuga del target** (*target leakage*): cuatro con fuga directa —`price_quote_price_per_night` (correlación = **1,0000**, coincidencia exacta del **100%** con `price`), `price_quote_total_price` (correlación = 0,6242), `estimated_revenue_l365d` (ingresos derivados del precio) y `price_quote_raw`— y dos auxiliares que describen la misma cotización (`price_quote_checkin_date` y `price_quote_checkout_date`). Todas se excluyeron antes del modelado.

### 2.3 Distribución geográfica y por tipo de habitación

En el rango limpio aparecen **47 barrios**, con una marcada concentración: **Palermo (32,9%, 8.916 anuncios), Recoleta (13,7%, 3.709) y San Nicolás (8,3%, 2.249)** reúnen el **54,8%** de la oferta total, mientras que 9 barrios cuentan con menos de 20 publicaciones (mínimo: 1 en Versalles). Por tipo de habitación, el 90,8% son viviendas completas (`Entire home/apt`, mediana 109.549 ARS), el 8,4% habitaciones privadas (53.865 ARS), el 0,5% habitaciones de hotel (253.784 ARS) y el 0,4% habitaciones compartidas (39.421 ARS).

![Cantidad de publicaciones y mediana de precio por barrio](docs/figuras/fig_07_1.png)

*Figura 3. Top 15 barrios por volumen de anuncios y barrios con mayor mediana de precio (n >= 100).*

## 3. Preparación de datos y prevención de fugas

### 3.1 Limpieza y selección de atributos

Sobre los 29.753 registros iniciales se descartaron 2.119 filas sin precio, 219 por debajo de 25.000 ARS y 277 por encima de 900.000 ARS, conservando **27.138 anuncios** (98,21% de los registros con precio). También se eliminaron 37 columnas inútiles o riesgosas (16 con >50% nulos, 6 con fuga y 15 identificadores/URLs/constantes) y se acotaron valores extremos de `minimum_nights` (1–365), `maximum_nights` (1–1125) y `bathrooms_num` (0–15).

A partir de la información limpia se construyeron 4 atributos derivados simples y se rescató la información de baños mediante expresiones regulares sobre `bathrooms_text` (contemplando las 48 variantes del dataset crudo —42 en el subconjunto modelado—, tratando `Half-bath` como `0,5`, `No bathroom` como `0` y generando `is_shared_bath` con **0 textos fallidos**):

| Grupo | Variables utilizadas (16 numéricas + 3 categóricas = 19 en total) |
| :--- | :--- |
| Ubicación | `latitude`, `longitude`, `dist_obelisco_km` (Haversine al Obelisco), `neighbourhood_cleansed` |
| Capacidad | `accommodates`, `bedrooms`, `beds`, `bathrooms_num`, `is_shared_bath`, `is_studio` (`bedrooms == 0`), `accommodates_per_bedroom` (`accommodates / max(bedrooms, 1)`) |
| Anuncio | `room_type`, `property_type`, `amenities_count` (conteo del JSON), `minimum_nights`, `maximum_nights`, `availability_30` |
| Reputación | `number_of_reviews`, `review_scores_rating` |

### 3.2 Partición y pipeline sin *data leakage*

Los datos se dividieron en **80% entrenamiento (21.710 filas)** y **20% test (5.428 filas)** estratificando por deciles de `price` (`RANDOM_STATE = 42`). Todas las transformaciones dependientes de estadísticas se encapsularon en `ColumnTransformer` + `Pipeline` de `scikit-learn` (Pedregosa et al., 2011): imputación por mediana + `StandardScaler` para numéricas, e imputación por moda + `OneHotEncoder(handle_unknown="ignore")` para categóricas. El conjunto `test` nunca participó en ningún ajuste ni en la selección de modelos.

## 4. Metodología de modelado: modelos manuales vs. AutoML

### 4.1 Criterio de evaluación

Dado el sesgo positivo del precio, se adoptó **MAE (ARS)** como métrica principal por ser directamente interpretable en dinero y robusta frente a outliers extremos. Se reportan además **MAPE (%)** para contrastar errores relativos entre segmentos baratos y caros, **RMSE (ARS)** como diagnóstico de errores grandes en la cola alta y **$R^2$** como referencia de varianza explicada (Hastie et al., 2009). El modelado se realizó directamente en escala original (ARS) acotando predicciones a `>= 1 ARS` para evitar indefiniciones en el MAPE.

### 4.2 Modelos manuales (baselines)

Como referencia controlada se entrenaron tres modelos de complejidad creciente mediante **validación cruzada de 5 folds** (`KFold`, semilla 42), reajustando el `Pipeline` completo dentro de cada fold:

| Modelo manual | Configuración | Rol en el experimento |
| :--- | :--- | :--- |
| `Baseline mediana` | `DummyRegressor(strategy="median")` | Piso mínimo (la mediana minimiza MAE para un predictor constante) |
| `Ridge` | Regresión lineal con regularización L2 (`alpha=1`) | Referencia lineal interpretable sobre variables escaladas |
| `Random Forest` | 100 árboles, `min_samples_leaf=3`, semilla 42 (Breiman, 2001) | Referencia no lineal capaz de capturar interacciones |

### 4.3 Búsqueda automatizada con AutoML (FLAML)

Para explorar de forma sistemática algoritmos de *gradient boosting* y ensambles junto con sus hiperparámetros, se utilizó **FLAML** (*Fast and Lightweight AutoML*, Wang et al., 2021). A diferencia de una búsqueda en grilla exhaustiva, FLAML emplea una estrategia de optimización adaptativa guiada por costo computacional (CFO / BlendSearch): comienza evaluando configuraciones económicas de múltiples familias de algoritmos y concentra el presupuesto de tiempo en las ramas que muestran mayor reducción de error por segundo invertido.

Para que la comparación con los modelos manuales fuera lo más homogénea posible, se configuró FLAML con **la misma métrica (`mae`) y el mismo esquema de validación cruzada de 5 folds** sobre entrenamiento (`eval_method="cv"`, `n_splits=5`, `time_budget=60` segundos, semilla 42). Durante el presupuesto asignado, FLAML exploró **6 familias distintas de algoritmos**:

| Orden | Familia evaluada por FLAML | Mejor CV MAE (5-fold, ARS) | Diferencia vs. ganador |
| :---: | :--- | ---: | ---: |
| 1 | **`xgboost`** | **35.028,56** | **— (ganador)** |
| 2 | `lgbm` (LightGBM) | 36.243,12 | +1.214,56 ARS (+3,5%) |
| 3 | `extra_tree` (Extra Trees) | 40.566,64 | +5.538,08 ARS (+15,8%) |
| 4 | `sgd` (Descenso estocástico lineal) | 41.151,97 | +6.123,41 ARS (+17,5%) |
| 5 | `rf` (Random Forest) | 44.958,48 | +9.929,92 ARS (+28,3%) |
| 6 | `xgb_limitdepth` | 50.340,12 | +15.311,56 ARS (+43,7%) |

La arquitectura seleccionada por FLAML fue **XGBoost** (Chen & Guestrin, 2016) con una configuración regularizada orientada a controlar sobreajuste: `n_estimators=473`, `max_leaves=70`, `learning_rate=0,032`, `min_child_weight=1,71`, `subsample=0,939`, `colsample_bylevel=0,897`, `reg_alpha=0,0017` y `reg_lambda=2,20`.

Esta tabla muestra una ventaja práctica concreta de AutoML: en solo 60 segundos descartó rápidamente alternativas menos competitivas (como modelos lineales SGD o árboles restringidos), enfocó el cómputo en *gradient boosting* (`xgboost` y `lgbm`) y encontró una combinación de tasa de aprendizaje baja con regularización L2 difícil de ajustar manualmente en el mismo tiempo.

### 4.4 Regla de selección del modelo final

La selección final se realizó **exclusivamente comparando el CV MAE (5 folds)** de los tres modelos manuales y el ganador de AutoML sobre el conjunto de entrenamiento. El conjunto `test` permaneció completamente aislado hasta quedar definido un único modelo ganador.

## 5. Resultados e importancia de variables

### 5.1 Comparación en validación cruzada (selección)

| Modelo | CV MAE (ARS) | CV MAPE (%) | CV $R^2$ | Mejora vs. Baseline |
| :--- | ---: | ---: | ---: | ---: |
| **AutoML (FLAML) — `xgboost`** | **35.028,56** | — | — | **−34,0%** |
| `Random Forest` (manual) | 36.117,38 | 30,15 | 0,51 | −32,0% |
| `Ridge` (manual) | 40.927,75 | 35,27 | 0,43 | −22,9% |
| `Baseline mediana` (`DummyRegressor`) | 53.096,78 | 42,08 | −0,06 | 0,0% |

El salto principal se produce al pasar de modelos lineales (`Ridge`, 40.928 ARS) a modelos basados en árboles (`Random Forest`, 36.117 ARS), evidenciando relaciones no lineales e interacciones entre ubicación, capacidad y tipología. **AutoML (FLAML — `xgboost`)** obtuvo el menor CV MAE (**35.029 ARS**), mejorando en **1.089 ARS (−3,0%)** a Random Forest y en **18.068 ARS (−34,0%)** al baseline de la mediana, por lo que fue seleccionado como modelo final.

Esta comparación debe leerse con cautela. El CV MAE de FLAML corresponde al mínimo de varias configuraciones evaluadas, mientras que cada modelo manual es una especificación única; por eso la ventaja de 3,0% sobre Random Forest es optimista para AutoML. Tampoco se reportó el desvío por fold ni un test de significancia, de modo que la diferencia puede no ser estable. La propia familia `rf` de FLAML (44.958 ARS) quedó por debajo del Random Forest manual (36.117 ARS), lo que confirma que ambos entornos no son estrictamente equivalentes: cambian los hiperparámetros, los folds y el tratamiento del preprocesamiento.

En particular, el `ColumnTransformer` se ajustó una vez sobre todo `X_train` antes de la validación cruzada interna de FLAML, mientras que los modelos manuales reajustan el pipeline completo dentro de cada fold. Esto no involucra a `test`, pero puede hacer que el CV de FLAML sea algo optimista.

### 5.2 Evaluación única final en `test`

Al evaluar el modelo seleccionado (`AutoML FLAML — xgboost`) sobre los 5.428 anuncios reservados de `test`, los resultados fueron consistentes con validación cruzada (sin indicios graves de sobreajuste):

| Métrica en `test` | Valor | Lectura |
| :--- | ---: | :--- |
| **MAE** | **35.512 ARS** | Error promedio cercano al 33,4% de la mediana del mercado (106.253 ARS) |
| **MAPE** | **29,15%** | Error porcentual medio global |
| **RMSE** | **62.173 ARS** | 1,75x el MAE (persisten desvíos altos en la cola de lujo) |
| **$R^2$** | **0,535** | Explica más de la mitad de la varianza del precio publicado |

![Precio observado versus predicho y MAPE por tramo de precio](docs/figuras/fig_18_1.png)

*Figura 4. Relación entre precio observado y predicho (izquierda) y MAPE por tramo de precio en el conjunto de prueba (derecha).*

### 5.3 Importancia de variables (*Permutation Importance*)

Para auditar en qué se apoya el modelo ganador de forma interpretable sobre las **19 variables originales**, se calculó la importancia por permutación en `test` (`n_repeats=5`, métrica `MAE`), midiendo cuántos pesos empeora el error promedio cuando se desordena cada columna:

| Posición | Variable | Incremento medio del MAE (ARS) | Desvío estándar (ARS) |
| :---: | :--- | ---: | ---: |
| 1 | `accommodates` | +6.641 | ±208 |
| 2 | `latitude` | +5.566 | ±223 |
| 3 | `bathrooms_num` | +4.994 | ±225 |
| 4 | `availability_30` | +4.505 | ±237 |
| 5 | `minimum_nights` | +4.031 | ±148 |
| 6 | `bedrooms` | +3.137 | ±73 |
| 7 | `amenities_count` | +2.831 | ±116 |
| 8 | `longitude` | +2.694 | ±129 |
| 9 | `room_type` | +2.091 | ±31 |
| 10 | `dist_obelisco_km` | +1.796 | ±55 |

![Top 12 variables más importantes por permutation importance](docs/figuras/fig_18_2.png)

*Figura 5. Top 12 variables más influyentes sobre el MAE del modelo ganador (permutation importance en test).*

El orden es consistente con la intuición del negocio: el tamaño/capacidad (`accommodates`, `bathrooms_num`, `bedrooms`) y la ubicación fina (`latitude`, `longitude`, `dist_obelisco_km`) dominan la estimación. Debe interpretarse con cautela porque `latitude`, `longitude` y `dist_obelisco_km` están correlacionadas y se reparten la importancia, igual que `accommodates`, `bedrooms` y `bathrooms_num`; el orden exacto no es estable. Destaca especialmente **`bathrooms_num`** en el 3.° lugar (+4.994 ARS), lo que respalda el valor práctico de haber rescatado `bathrooms_text` mediante expresiones regulares cuando la columna numérica original venía 100% vacía.

## 6. Análisis de errores por segmento

### 6.1 Error por tramo de precio y tipo de habitación

| Tramo de precio (ARS) | n (test) | MAE (ARS) | MAPE (%) |
| :--- | ---: | ---: | ---: |
| Económico (hasta 75.000) | 1.128 | 27.659 | 52,49 |
| Medio (75.000–130.000) | 2.510 | 21.170 | 21,67 |
| Alto (130.000–250.000) | 1.401 | 38.582 | 22,26 |
| Lujo (más de 250.000) | 389 | 139.774 | 34,62 |

| Tipo de habitación (`room_type`) | n (test) | MAE (ARS) | MAPE (%) |
| :--- | ---: | ---: | ---: |
| `Shared room` | 21 | 20.765 | 48,64 |
| `Private room` | 453 | 32.186 | 45,91 |
| `Entire home/apt` | 4.936 | 35.833 | 27,56 |
| `Hotel room` | 18 | 48.392 | 22,21 |

El modelo concentra su mejor precisión en el centro del mercado: los tramos **medio** (21,67% MAPE) y **alto** (22,26% MAPE), que juntos representan el **72% del conjunto de prueba**, y las viviendas completas (`Entire home/apt`, 27,56%). En el tramo **económico** el MAE absoluto es moderado (27.659 ARS), pero el MAPE sube a 52,49% porque al optimizar MAE lineal en pesos un error de 25.000 ARS pesa igual para el algoritmo sobre una habitación de 50.000 ARS que sobre un departamento de 200.000 ARS. En **lujo** (MAE 139.774 ARS), la brecha responde a menor densidad de comparables y a atributos cualitativos ausentes en la tabla (diseño interior, luminosidad, vistas o categoría edilicia).

### 6.2 Error por barrio

La siguiente tabla compara los cinco barrios con mayor MAPE, los cinco con menor MAPE (entre aquellos con `n >= 10` en `test`) y los grandes mercados de referencia:

| Barrio | n (test) | MAE (ARS) | MAPE (%) | Grupo |
| :--- | ---: | ---: | ---: | :--- |
| Flores | 28 | 34.124 | 58,89 | Mayor error relativo |
| Boca | 24 | 46.113 | 58,33 | Mayor error relativo |
| Saavedra | 35 | 63.660 | 46,72 | Mayor error relativo |
| Boedo | 13 | 25.503 | 46,54 | Mayor error relativo |
| Villa Ortúzar | 17 | 44.252 | 39,89 | Mayor error relativo |
| Palermo | 1.733 | 36.570 | 27,57 | Gran mercado (referencia) |
| Recoleta | 736 | 40.177 | 30,34 | Gran mercado (referencia) |
| Monserrat | 265 | 27.796 | 25,44 | Menor error relativo |
| San Telmo | 150 | 24.419 | 24,98 | Menor error relativo |
| San Nicolás | 459 | 30.502 | 24,88 | Menor error relativo |
| Puerto Madero | 65 | 62.685 | 24,40 | Menor error relativo |
| San Cristóbal | 26 | 14.292 | 18,07 | Menor error relativo |

Los barrios con mayor error relativo corresponden mayormente a zonas con pocos casos en `test` (13 a 35 anuncios), donde unas pocas propiedades atípicas desplazan fuertemente el promedio. Por el contrario, barrios céntricos con oferta densa y homogénea (San Nicolás, San Telmo, Monserrat, Palermo) mantienen errores en torno al 25–28%. Puerto Madero ilustra bien la complementariedad de métricas: presenta un MAE alto (62.685 ARS) por el valor elevado de sus inmuebles, pero un MAPE bajo (24,40%).

## 7. Limitaciones y líneas de mejora

Con el fin de interpretar correctamente el alcance de los resultados y orientar futuras iteraciones, se destacan seis limitaciones principales junto con sus vías de mejora:

1. **Corte temporal único y dinámica en ARS:** los datos corresponden exclusivamente a septiembre de 2026. Incorporar múltiples cortes mensuales permitiría evaluar estabilidad frente a inflación y estacionalidad turística mediante validación temporal.
2. **Precio publicado, no precio de transacción:** el target refleja la tarifa anunciada por el anfitrión y no necesariamente el precio efectivamente reservado. Además, `price` no es una tarifa base única: corresponde a una cotización para fechas concretas (entre septiembre de 2026 y septiembre de 2027); alrededor del 25,7% de las cotizaciones incluyen descuento y el 3,26% tienen precio mensual. El modelo aprende esa mezcla y no necesariamente el precio de una noche arbitraria.
3. **Cobertura acotada (25.000–900.000 ARS):** el modelo no está calibrado fuera de este intervalo y tiende a mostrar mayor error porcentual en el tramo económico; una mejora directa consiste en entrenar con transformación logarítmica del objetivo (`log1p(price)`) para equilibrar errores relativos.
4. **Partición aleatoria y fuga por anfitrión:** en el subconjunto limpio hay 13.414 anfitriones y el 63,4% de los anuncios pertenecen a anfitriones con más de una propiedad (hasta 178 por anfitrión). Con el split aleatorio, el 60,5% de las filas de `test` corresponden a anfitriones que también aparecen en `train`, por lo que las métricas miden generalización a nuevos anuncios, no a anfitriones nuevos. Una partición con `GroupShuffleSplit`/`GroupKFold` por `host_id` daría una estimación más conservadora. Además, `number_of_reviews`, `review_scores_rating` y `availability_30` pueden faltar en anuncios recién publicados.
5. **Información no estructurada fuera del alcance actual:** atributos visuales (fotos), texto de descripciones y detalle fino de *amenities* probablemente expliquen buena parte de la varianza residual (especialmente en el segmento de lujo).
6. **Uso responsable:** el modelo es una referencia exploratoria, no una herramienta de fijación automática de precios. Sus errores son mayores en el tramo económico (52,5% MAPE) y en habitaciones compartidas o privadas (48,6% y 45,9%), por lo que usarlo sin supervisión podría perjudicar a anuncios de menor precio; además, se trabajó con datos públicos y se descartaron identificadores personales.

## 8. Conclusiones

El proyecto muestra que es posible construir, con un conjunto compacto de 19 variables interpretables y un pipeline libre de fugas, un modelo predictivo razonable para estimar precios publicados de alquiler temporario en CABA. El contraste metodológico dejó tres aprendizajes claros:

- **AutoML ofrece una mejora modesta con bajo costo de implementación:** en 60 segundos de búsqueda con validación cruzada de 5 folds, **FLAML** evaluó seis familias de algoritmos y seleccionó una configuración regularizada de **XGBoost** que mejoró a los baselines (`DummyRegressor` y `Ridge`) y, por un margen pequeño (3,0% de CV MAE), a `Random Forest`, alcanzando un **MAE en `test` de 35.512 ARS** (−34% frente al baseline), un **MAPE de 29,15%** y un **$R^2$ de 0,535**. La ventaja sobre Random Forest debe tomarse como indicativa: no se evaluó significancia estadística ni se reportó dispersión por fold.
- **La preparación de los datos tuvo un impacto decisivo:** eliminar las 6 columnas con fuga, acotar precios corruptos/de bloqueo y rescatar `bathrooms_num` con Regex tuvo un efecto importante (respaldado por *permutation importance*, donde `bathrooms_num` fue la 3.ª variable más influyente).
- **El desempeño varía por segmento:** el modelo funciona razonablemente bien en el núcleo del mercado (tramos medio y alto, ~22% MAPE), mientras que las mayores mejoras futuras pasarán por modelar en escala logarítmica, sumar cortes temporales e incorporar señales de texto/imágenes.

## 9. Reproducibilidad

Todo el código, el dataset y la documentación están disponibles en el repositorio de GitHub: **`https://github.com/EkhiUg/airbnb-buenos-aires`**. El experimento se ejecutó de principio a fin en un kernel limpio con **Python 3.14**, `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.9.1`, `FLAML 2.8.0` y semilla fija (`RANDOM_STATE = 42`). Las versiones exactas de las dependencias están fijadas en `requirements.txt` y las instrucciones paso a paso para crear el entorno virtual y ejecutar `notebooks/proyecto_avm_alquileres.ipynb` están detalladas en `README.md`. La búsqueda de FLAML está acotada por `time_budget=60` segundos, por lo que el resultado exacto puede variar levemente entre ejecuciones; la semilla fija reduce, pero no elimina, esa variabilidad.

## Apéndice A. Problemas encontrados durante el proyecto

A continuación se documentan los principales problemas técnicos, metodológicos y de trabajo en equipo surgidos a lo largo del desarrollo (también registrados en `docs/apendice_problemas.md`), resumiendo qué pasó, por qué importaba y cómo se resolvió.

### A.1 Problemas con los datos

- **Precio en formato texto y 2.119 valores faltantes (7,12%):** `price` llegaba como cadena (`"$186,530.00"`). Al ser la variable objetivo, se limpiaron símbolos y comas, se convirtió a numérico y se descartaron las filas sin precio en lugar de imputar etiquetas artificiales.
- **Outliers extremos y precios de bloqueo:** aparecieron registros desde 246 ARS hasta 160,5 millones de ARS/noche en habitaciones comunes, inflando el RMSE **37,3 veces**. Se acotó el rango operativo a **25.000–900.000 ARS** (conservando el 98,2% de los anuncios con precio) y se priorizó MAE sobre RMSE.
- **`bathrooms` 100% vacío y formato irregular en `bathrooms_text`:** 14 columnas venían completamente vacías (incluida `bathrooms`). Se rescató la cantidad de baños desde `bathrooms_text` mediante una función con Regex que contempla las 48 variantes del dataset crudo (42 en el subconjunto modelado) (`Half-bath` → 0,5, `No bathroom` → 0, `is_shared_bath`) con 0 fallos; luego *permutation importance* respaldó que `bathrooms_num` fue la 3.ª variable más importante (+4.994 ARS).
- **Monoambientes con `bedrooms == 0`:** existían **3.660 anuncios** con cero dormitorios en el subconjunto modelado (**3.948 en el dataset crudo**), lo que provocaba divisiones por cero (`inf`) al calcular `accommodates / bedrooms`. Se resolvió creando la bandera `is_studio` y protegiendo el denominador con `clip(lower=1)`.

### A.2 Problemas de *data leakage* (fugas de información)

- **Seis columnas con fuga de información sobre el precio:** la auditoría detectó `price_quote_price_per_night` (correlación 1,0000, coincidencia exacta 100%), `price_quote_total_price`, `estimated_revenue_l365d` y campos auxiliares de la misma cotización. Se eliminaron antes de definir `X`.
- **Riesgo de fuga en preprocesamiento:** toda imputación, escalado y codificación *one-hot* se encapsuló en `ColumnTransformer` + `Pipeline` ajustado únicamente sobre entrenamiento tras el split 80/20 estratificado.
- **Selección inicial mirando `test` (corregida en revisión):** en una primera iteración comparamos Random Forest contra FLAML directamente en `test` para elegir al ganador. Al revisarlo advertimos que eso introducía sesgo de selección (*test leakage*), por lo que pasamos FLAML de `holdout` a **validación cruzada de 5 folds (`eval_method="cv"`)**, comparando los cuatro modelos exclusivamente por **CV MAE** antes de tocar `test`.

### A.3 Problemas de modelado y resultados

- **Configuración de FLAML para regresión:** hizo falta instalar el extra `flaml[automl]` para habilitar `xgboost` y `lightgbm` y corregir un parámetro de partición incompatible con regresión. Con 60 segundos y 5 folds, FLAML evaluó 6 familias y encontró el mejor modelo (`xgboost`, CV MAE 35.029 ARS).
- **Brecha de error entre segmentos y barrios pequeños:** el MAPE alcanzó 52,5% en anuncios económicos (efecto esperable al minimizar MAE lineal en ARS) y varió mucho en barrios con menos de 30 casos en `test`, por lo que se filtró el análisis por barrio a `n >= 10` y se reportaron ambos indicadores (MAE y MAPE).
- **Sesgo de selección de AutoML y comparación no estrictamente equivalente:** el CV MAE de FLAML es el mínimo de varias configuraciones, mientras que cada modelo manual es una especificación única; además, FLAML ajustó el `ColumnTransformer` una vez sobre todo `X_train` antes de su CV interna, mientras que los modelos manuales reajustan el pipeline en cada fold. La diferencia de 3,0% frente a Random Forest quedó como indicativa, sin test de significancia ni desvío por fold.
- **Fuga por anfitrión en la partición aleatoria:** el 63,4% de los anuncios pertenecen a anfitriones con más de una propiedad y el 60,5% de las filas de `test` tienen un anfitrión presente en `train`. Se documentó como limitación y se propuso `GroupShuffleSplit`/`GroupKFold` por `host_id` para una estimación más conservadora.

### A.4 Problemas humanos, de criterio y de trabajo en equipo

- **Redefinir qué podíamos afirmar a partir de los datos:** inicialmente hablábamos de predecir el “precio justo” de alquiler. Al discutir el origen de los datos entre el grupo vimos que Inside Airbnb solo registra el **precio publicado** por el anfitrión, no transacciones reales; ajustamos el título, los objetivos y las conclusiones para ser rigurosos.
- **Tendencia inicial a sobrecomplicar el proyecto:** en las primeras versiones incorporamos demasiadas variables y secciones pensadas para despliegue productivo, volviendo el notebook difícil de seguir y defender en el equipo. Acordamos simplificar el alcance a un flujo claro (19 variables, 3 modelos manuales, FLAML y *permutation importance*) donde todo el equipo comprende y puede justificar cada paso.
- **Decisiones de criterio sin una única respuesta “correcta”:** debatimos el rango de corte de precios (25.000–900.000 ARS) y qué variables conservar (como reseñas o codificación *one-hot*), aprendiendo que en ML los compromisos deben explicitarse y documentarse con claridad.
- **Coordinación en Git con notebooks, rutas y entornos distintos:** al editar varias personas el mismo `.ipynb` surgieron fricciones reales de equipo: rutas absolutas locales en outputs, diferencias de librerías instaladas entre computadoras, un ID de celda duplicado tras fusionar cambios, celdas ejecutadas fuera de orden y tildes rotas con `?` (como `Econ?mico`) por el encoding de consola en Windows. Se resolvió estandarizando rutas relativas (`../data/listings.csv.gz`), fijando `requirements.txt`, corrigiendo los IDs y re-ejecutando el notebook completo desde un kernel limpio en UTF-8 antes de la entrega final.

## Referencias

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2.ª ed.). Springer.
- Inside Airbnb. (2026). *Buenos Aires, Argentina: listings*. https://insideairbnb.com/get-the-data/
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Wang, C., Wu, Q., Weimer, M., & Zhu, E. (2021). FLAML: A Fast and Lightweight AutoML Library. *Proceedings of Machine Learning and Systems (MLSys)*.
