# Estimación de precios publicados de alquiler temporario en Buenos Aires

**Trabajo práctico de Aprendizaje Automático**  
**Integrantes:** Aitzol Rivera, Paula Tapias, Ekhi Ugarte y Gari Garcia  
Diciembre de 2026

## Resumen

Este informe documenta el desarrollo de un modelo de regresión para estimar el precio publicado por noche de anuncios de alquiler temporario en la Ciudad Autónoma de Buenos Aires (CABA). Se utilizó el conjunto público de Inside Airbnb correspondiente a septiembre de 2026, con 29.753 anuncios y 90 columnas. Luego del análisis exploratorio y de la limpieza, se conservaron 27.138 registros con precios entre 25.000 y 900.000 ARS. Se compararon un baseline de mediana, una regresión Ridge y un Random Forest mediante validación cruzada de cinco folds, y se agregó una búsqueda AutoML con FLAML como complemento. El mejor resultado en test correspondió a XGBoost seleccionado por FLAML, con un MAE de 35.722 ARS, un MAPE de 29,44% y un R² de 0,532. El modelo mejora de forma clara al baseline, pero presenta errores importantes en los extremos de la distribución y en grupos con pocos casos. Por tratarse de un único corte temporal y de precios publicados, los resultados deben interpretarse como un prototipo y no como una herramienta de tasación lista para producción.

**Palabras clave:** regresión, precios, Airbnb, CABA, AutoML, XGBoost.

## 1. Introducción

### 1.1 Contexto y motivación

El mercado de alquiler temporario en Buenos Aires tiene una oferta muy heterogénea. Dos departamentos con la misma cantidad de ambientes pueden tener precios muy distintos según el barrio, la cercanía al transporte, el tipo de propiedad, los servicios disponibles y la reputación del anuncio. Contar con una estimación razonable del precio publicado puede ser útil para anfitriones, huéspedes y analistas, aunque el precio anunciado no necesariamente coincide con el precio final pagado.

La pregunta que guía el trabajo es: ¿en qué medida las características registradas en el anuncio permiten estimar su precio publicado por noche? El problema se aborda como una tarea de regresión supervisada. La variable objetivo es `price`, el precio publicado por noche en pesos argentinos (ARS). Las variables de entrada son características del anuncio disponibles en el archivo de listings: ubicación, capacidad, tipo de propiedad, tipo de habitación, baños, amenities, noches mínimas, disponibilidad y reseñas, entre otras.

### 1.2 Objetivos

El objetivo general es evaluar hasta qué punto las características registradas en un anuncio permiten estimar su precio publicado por noche. Los objetivos específicos son:

- Describir la estructura y la calidad del dataset, incluyendo valores faltantes, outliers y posibles fugas de información.
- Construir un conjunto de variables interpretables y un preprocesamiento reproducible que evite el uso de información del conjunto de test.
- Comparar un baseline simple con modelos de complejidad creciente: Ridge, Random Forest y una alternativa AutoML.
- Evaluar el desempeño global y por segmentos, e identificar las principales limitaciones del enfoque.

### 1.3 Alcance

El análisis se limita a anuncios de CABA incluidos en un único corte temporal de Inside Airbnb. Se excluyen los precios fuera del rango 25.000–900.000 ARS definido durante la limpieza, porque los valores extremos parecen corresponder a errores de carga, anuncios en otra moneda o precios de bloqueo. El trabajo no incluye un servicio de inferencia, monitoreo, reentrenamiento automático ni una validación temporal con varios meses de datos.

## 2. Datos

### 2.1 Fuente y estructura

El dataset utilizado es el archivo `listings.csv.gz` de Inside Airbnb (2026) para Buenos Aires. Contiene información de los anuncios publicados en CABA al momento del relevamiento.

| Elemento | Descripción |
| :--- | :--- |
| Fuente | Inside Airbnb |
| Ciudad | Ciudad Autónoma de Buenos Aires (CABA) |
| Archivo | `data/listings.csv.gz` |
| Registros | 29.753 anuncios |
| Columnas | 90 |
| Fechas de extracción | 25, 26 y 27 de septiembre de 2026 |
| Unidad de análisis | Anuncio individual |
| Variable objetivo | `price` (ARS por noche) |

Cada fila representa un anuncio. La mayoría de las columnas son numéricas (37 de tipo flotante y 24 enteras) y 29 son de texto. El archivo incluye identificadores, datos del anfitrión, ubicación, características de la propiedad, disponibilidad, reseñas y campos relacionados con el precio.

### 2.2 Variable objetivo

La columna `price` viene como texto, con símbolo de pesos y separador de miles. Por eso el primer paso fue convertirla a numérico. En el dataset crudo, la distribución del precio es fuertemente asimétrica hacia la derecha: la media es mucho mayor que la mediana y la cola derecha llega a valores improbables para una noche de alquiler.

| Estadístico | Precio (ARS) |
| :--- | ---: |
| Mínimo | 246,59 |
| Percentil 25 | 79.498,50 |
| Mediana | 106.393,00 |
| Media | 277.767,00 |
| Percentil 75 | 148.677,25 |
| Percentil 99 | 899.463,19 |
| Máximo | 160.563.760,00 |

La relación entre media y mediana es de 2,61, lo que confirma la presencia de valores extremos. Además, 2.119 registros (7,12%) no tenían precio. Como el precio es la variable objetivo, esas filas no podían utilizarse para entrenar ni evaluar el modelo.

### 2.3 Valores faltantes

El dataset tiene faltantes en 47 de las 90 columnas. Catorce columnas están completamente vacías, entre ellas `bathrooms`, `host_since`, `instant_bookable` y `neighbourhood_group_cleansed`. Otras dos superan el 90% de nulos: `license` (98,28%) y `source` (92,90%). Las variables de reseñas presentan un 10,72% de faltantes, mientras que `beds` tiene 1,72% y `bedrooms` apenas 0,04%.

Este patrón es importante porque muchas columnas con altísimo porcentaje de nulos no aportan información y solo agregan ruido. En cambio, `bathrooms_text` tiene muy pocos faltantes y permite recuperar la cantidad de baños, aunque `bathrooms` esté vacía.

![Columnas con mayor porcentaje de valores nulos](docs/figuras/fig_04_2.png)

*Figura 1. Columnas con mayor proporción de valores faltantes. La línea punteada marca el umbral de 50% utilizado para eliminar variables.*

## 3. Análisis exploratorio

### 3.1 Distribución del precio y outliers

La distribución del precio es difícil de modelar directamente por su cola derecha. En escala logarítmica se observa que la mayor parte de los anuncios se concentra entre 50.000 y 200.000 ARS, pero hay casos aislados que se alejan varios órdenes de magnitud. Algunos precios muy bajos, como 246 ARS por noche, parecen errores de carga o valores expresados en otra moneda. En el otro extremo aparecen precios de bloqueo o cargas incorrectas que superan los 100 millones de ARS por noche.

Para medir el impacto de esos valores se comparó un predictor constante igual a la mediana, primero sobre todos los registros con precio y luego sobre el rango 25.000–900.000 ARS.

| Conjunto | n | RMSE (ARS) | MAE (ARS) |
| :--- | ---: | ---: | ---: |
| Todos los precios | 27.634 | 3.549.251 | 201.983 |
| Rango 25.000–900.000 | 27.138 | 95.144 | 53.061 |

El RMSE se infla 37,3 veces por los valores extremos, mientras que el MAE se multiplica por 3,8. Esa diferencia muestra que el RMSE es muy sensible a unos pocos casos y que el MAE resulta más adecuado como métrica principal para este problema. El filtro de precios no busca “limpiar” la realidad del mercado, sino excluir registros que probablemente no representan un precio de alquiler válido.

![Distribución del precio y boxplot por tipo de habitación](docs/figuras/fig_06_0.png)

*Figura 2. Distribución del precio en escala logarítmica, zoom al rango operativo y boxplot por tipo de habitación (sin outliers visuales).*

### 3.2 Fugas de información

El esquema 2026 de Inside Airbnb incluye columnas que contienen o derivan directamente del precio. Si se usaran como variables de entrada, el modelo aprendería a copiar la variable objetivo y las métricas carecerían de sentido. La auditoría encontró los siguientes casos:

| Columna | Correlación con `price` | Coincidencia exacta | Decisión |
| :--- | ---: | ---: | :--- |
| `price_quote_price_per_night` | 1,000000 | 100,00% | Eliminar |
| `price_quote_total_price` | 0,624171 | 26,92% | Eliminar |
| `estimated_revenue_l365d` | 0,148352 | 0,00% | Eliminar |

`price_quote_price_per_night` es prácticamente una copia del precio por noche. `price_quote_total_price` representa el total de la estadía y está fuertemente asociado al precio. `estimated_revenue_l365d` es una estimación de ingresos anuales derivada del precio y la disponibilidad. También se eliminaron `price_quote_raw`, `price_quote_checkin_date` y `price_quote_checkout_date` por la misma razón.

### 3.3 Distribución geográfica y por tipo de propiedad

En el rango analizado aparecen 47 barrios. La oferta está muy concentrada: Palermo, Recoleta y San Nicolás reúnen el 54,8% de los anuncios. Palermo solo concentra el 32,9%, seguido por Recoleta con 13,7% y San Nicolás con 8,3%. En el otro extremo, nueve barrios tienen menos de 20 propiedades y uno tiene una sola publicación.

| Barrio | Anuncios | Participación | Mediana (ARS) |
| :--- | ---: | ---: | ---: |
| Palermo | 8.916 | 32,9% | 116.899 |
| Recoleta | 3.709 | 13,7% | 113.642 |
| San Nicolás | 2.249 | 8,3% | 96.316 |
| Retiro | 1.357 | 5,0% | 107.782 |
| Monserrat | 1.337 | 4,9% | 94.787 |
| Belgrano | 1.299 | 4,8% | 114.661 |
| Balvanera | 1.070 | 3,9% | 85.882 |
| Almagro | 985 | 3,6% | 89.436 |

También hay diferencias por tipo de habitación. El 90,8% de los anuncios son viviendas completas (`Entire home/apt`), el 8,4% son habitaciones privadas, el 0,5% son habitaciones de hotel y el 0,4% son habitaciones compartidas. Las medianas son muy distintas: 109.549 ARS para viviendas completas, 53.865 ARS para habitaciones privadas, 39.421 ARS para compartidas y 253.784 ARS para habitaciones de hotel. Esta heterogeneidad justifica incluir `room_type` y `property_type` como variables categóricas y evaluar los errores por segmento.

![Oferta y precio mediano por barrio](docs/figuras/fig_07_1.png)

*Figura 3. Cantidad de publicaciones por barrio y mediana de precio en los barrios con al menos 100 anuncios.*

## 4. Preparación de datos

### 4.1 Limpieza

La limpieza se realizó en el notebook `notebooks/proyecto_avm_alquileres.ipynb`. El resumen del filtrado de precios es el siguiente:

| Etapa | Filas |
| :--- | ---: |
| Dataset inicial | 29.753 |
| Sin precio | −2.119 |
| Precio menor a 25.000 ARS | −219 |
| Precio mayor a 900.000 ARS | −277 |
| Dataset final | 27.138 |

El dataset final representa el 91,2% de las filas originales y el 98,21% de los registros que tenían precio. El límite inferior elimina valores incompatibles con una noche de alquiler en CABA; el superior elimina en su mayoría precios de bloqueo y errores de carga, aunque también puede excluir propiedades de lujo extremo. El rango conserva aproximadamente el 98% central de los registros con precio y deja fuera los casos que más distorsionan las métricas.

Además del precio, se procesó `bathrooms_text`. La columna `bathrooms` estaba completamente vacía, pero el texto permitía recuperar la información. Se extrajo la cantidad numérica con expresiones regulares, se interpretaron casos como `Half-bath` como 0,5 y `No bathroom` como 0, y se creó una marca `is_shared_bath` para indicar si el baño era compartido. El parser no dejó textos sin interpretar entre los valores no nulos.

Después de agregar `bathrooms_num` e `is_shared_bath`, se eliminaron 37 columnas: 16 con más de 50% de nulos, 6 asociadas a fugas de información y 15 identificadores, URLs, nombres, campos constantes o columnas ya reemplazadas. Quedaron 55 columnas, aunque el modelo utiliza un subconjunto de 19. También se acotaron `minimum_nights` entre 1 y 365, `maximum_nights` entre 1 y 1125 y `bathrooms_num` entre 0 y 15, con el fin de evitar valores imposibles sin usar estadísticas del conjunto de test.

### 4.2 Variables utilizadas

Se construyeron algunas variables simples a partir de la información disponible:

- `dist_obelisco_km`: distancia en línea recta desde el anuncio hasta el Obelisco, calculada con la fórmula de Haversine. Se usa como proxy de centralidad.
- `amenities_count`: cantidad de amenities declarados en el campo JSON. Si el texto no se puede interpretar, se asigna 0.
- `is_studio`: vale 1 cuando `bedrooms` es igual a 0 y queda como faltante cuando `bedrooms` no está informado.
- `accommodates_per_bedroom`: capacidad dividida por cantidad de dormitorios, con el denominador acotado a un mínimo de 1 para evitar divisiones por cero.

Las variables de entrada se organizan de la siguiente manera:

| Grupo | Variables |
| :--- | :--- |
| Ubicación | `latitude`, `longitude`, `dist_obelisco_km`, `neighbourhood_cleansed` |
| Capacidad | `accommodates`, `bedrooms`, `beds`, `bathrooms_num`, `is_shared_bath`, `is_studio`, `accommodates_per_bedroom` |
| Anuncio | `room_type`, `property_type`, `amenities_count`, `minimum_nights`, `maximum_nights`, `availability_30` |
| Reputación | `number_of_reviews`, `review_scores_rating` |

En total se usan 16 variables numéricas y 3 categóricas. No se utilizaron el nombre del anuncio, la descripción, las fotos ni el listado completo de amenities; solo se resumieron los amenities con un conteo. Tampoco se usaron identificadores ni datos personales del anfitrión.

### 4.3 Partición y prevención de fuga

El conjunto se dividió en 80% para entrenamiento y 20% para test, estratificando por deciles de precio. La partición resultó en 21.710 filas de entrenamiento y 5.428 de test. La estratificación busca que ambos conjuntos cubran un rango similar de precios, algo importante dada la asimetría de la variable objetivo.

El preprocesamiento se implementó con `Pipeline` y `ColumnTransformer` de scikit-learn (Pedregosa et al., 2011). Las variables numéricas se imputan con la mediana y se escalan con `StandardScaler`. Las categóricas se imputan con la moda y se codifican con one-hot encoding, usando `handle_unknown="ignore"` para que las categorías no vistas en test no generen errores. Durante la validación cruzada, el pipeline se ajusta nuevamente en cada fold, de modo que la imputación y el escalado no usan información de las observaciones de validación.

Para AutoML se ajustó el mismo preprocesador sobre `X_train` y luego se transformaron `X_train` y `X_test`. El conjunto de test no participó en el ajuste. La semilla utilizada en todos los experimentos fue 42.

## 5. Metodología de modelado

### 5.1 Métricas

Se utilizaron cuatro métricas de regresión:

- **MAE:** error absoluto medio, en ARS. Es la métrica principal porque es fácil de interpretar y menos sensible a los valores extremos que el RMSE.
- **MAPE:** error porcentual absoluto medio. Permite comparar el error entre anuncios de distinto precio, aunque suele ser inestable cuando el precio real es bajo.
- **RMSE:** raíz del error cuadrático medio, en ARS. Penaliza con más fuerza los errores grandes y se usa como diagnóstico.
- **R²:** proporción de la varianza del precio explicada por el modelo. Se informa como referencia, pero no alcanza por sí solo para evaluar un modelo con una distribución tan asimétrica.

Las predicciones se acotaron a un mínimo de 1 ARS para evitar valores no positivos al calcular el MAPE. No se transformó el precio a logaritmo en los modelos finales; la escala logarítmica se usó solo para visualizar la distribución. Por lo tanto, las métricas quedan expresadas directamente en pesos.

### 5.2 Modelos manuales

Se compararon tres alternativas:

| Modelo | Configuración |
| :--- | :--- |
| Baseline mediana | Predice siempre la mediana del entrenamiento (`DummyRegressor`) |
| Ridge | Regresión lineal con regularización L2 (`alpha=1`) y variables numéricas estandarizadas |
| Random Forest | 100 árboles, `min_samples_leaf=3`, semilla 42 |

El baseline de mediana es una referencia razonable porque la mediana minimiza el MAE para una predicción constante. Ridge (Hastie et al., 2009) permite capturar relaciones lineales y sirve para ver cuánto se puede mejorar sin modelos no lineales. Random Forest (Breiman, 2001) puede capturar interacciones y relaciones no lineales entre ubicación, capacidad, tipo de propiedad y precio, aunque con 100 árboles y una profundidad no restringida puede sobreajustar en algunos grupos.

Los tres modelos se evaluaron con validación cruzada de cinco folds sobre el conjunto de entrenamiento, usando `KFold` con mezcla y la misma semilla. Las métricas de validación se calcularon sobre cada fold y luego se promediaron.

### 5.3 AutoML con FLAML

Como complemento se ejecutó una búsqueda AutoML con FLAML (Wang et al., 2021). La configuración fue:

| Parámetro | Valor |
| :--- | :--- |
| Tarea | Regresión |
| Métrica | MAE |
| Presupuesto de tiempo | 60 segundos |
| Validación interna | Holdout con 20% del entrenamiento |
| Semilla | 42 |

FLAML probó distintas familias de modelos y seleccionó XGBoost (Chen & Guestrin, 2016) como mejor estimador. La configuración encontrada tuvo 408 árboles, una tasa de aprendizaje de 0,032, un máximo de 66 hojas por árbol, submuestreo de 0,939 y regularización L2 de 2,20, entre otros parámetros. La búsqueda fue deliberadamente corta: el objetivo era cumplir con la consigna de AutoML y contrastar el resultado con los modelos manuales, no agotar el espacio de búsqueda.

A diferencia de los modelos manuales, FLAML no se evaluó con los mismos cinco folds. Su desempeño se midió con el holdout interno durante la búsqueda y luego con el conjunto de test. Por eso la columna de validación cruzada queda vacía para AutoML en la tabla comparativa.

### 5.4 Selección del modelo final

El mejor modelo manual según la validación cruzada fue Random Forest. Luego se comparó ese modelo con AutoML sobre el conjunto de test y se seleccionó el de menor MAE. AutoML obtuvo un MAE levemente menor, por lo que fue elegido para la evaluación final y el análisis de errores.

Esta forma de selección tiene una limitación: el conjunto de test se usó para comparar dos candidatos finales. La diferencia entre ambos es pequeña y no se realizó una prueba de significancia estadística, así que no conviene interpretar la ventaja de AutoML como una superioridad definitiva.

## 6. Resultados

### 6.1 Validación cruzada de los modelos manuales

| Modelo | CV MAE (ARS) | CV MAPE (%) | CV R² |
| :--- | ---: | ---: | ---: |
| Random Forest | 36.117,38 | 30,15 | 0,51 |
| Ridge | 40.927,75 | 35,27 | 0,43 |
| Baseline mediana | 53.096,78 | 42,08 | −0,06 |

Random Forest fue el mejor modelo manual. Su MAE es 32,0% menor que el del baseline y 11,8% menor que el de Ridge. La mejora frente a Ridge indica que hay relaciones no lineales e interacciones que un modelo lineal no captura bien. El R² negativo del baseline es esperable: una predicción constante no explica la variabilidad del precio y, en algunos folds, puede quedar peor que predecir la media.

### 6.2 Comparación en test

| Modelo | Test MAE (ARS) | Test MAPE (%) | Test R² |
| :--- | ---: | ---: | ---: |
| Random Forest | 36.715,28 | 30,67 | 0,51 |
| AutoML (FLAML, XGBoost) | 35.722,42 | 29,44 | 0,532 |

AutoML redujo el MAE en 992,86 ARS respecto de Random Forest, un 2,7%. También bajó el MAPE en 1,23 puntos porcentuales y subió el R² de 0,51 a 0,532. La mejora existe, pero es modesta. Esto sugiere que el límite principal no está tanto en el algoritmo sino en la información disponible y en la heterogeneidad del precio.

El modelo final seleccionado fue AutoML con XGBoost. Sus métricas en test son:

| Métrica | Valor |
| :--- | ---: |
| MAE | 35.722 ARS |
| MAPE | 29,44% |
| RMSE | 62.394 ARS |
| R² | 0,532 |

El MAE representa aproximadamente un 33,6% de la mediana del precio en el conjunto limpio (106.253 ARS), lo que es consistente con el MAPE de 29,44%. El RMSE es bastante mayor que el MAE (1,75 veces), señal de que siguen existiendo errores grandes en la cola de precios altos, aunque se hayan eliminado los valores extremos más evidentes. El R² indica que el modelo explica alrededor de la mitad de la varianza del precio en test.

Si se toma como referencia el MAE del baseline de mediana en validación cruzada (53.097 ARS), el modelo final reduce el error en 17.374 ARS, un 32,7%. La comparación es orientativa porque el baseline no se evaluó en test, pero marca la magnitud de la mejora. El error absoluto sigue siendo alto para un uso de tasación individual.

![Evaluación del modelo final en test](docs/figuras/fig_18_1.png)

*Figura 4. Precio observado versus predicho y MAPE por tramo de precio para el modelo final.*

## 7. Análisis de errores

### 7.1 Error por tramo de precio

| Tramo | n | MAE (ARS) | MAPE (%) |
| :--- | ---: | ---: | ---: |
| Económico (hasta 75.000) | 1.128 | 28.181,57 | 53,69 |
| Medio (75.000–130.000) | 2.510 | 21.170,95 | 21,68 |
| Alto (130.000–250.000) | 1.401 | 38.730,89 | 22,32 |
| Lujo (más de 250.000) | 389 | 140.646,41 | 34,81 |

El tramo medio es el mejor estimado, con un MAPE de 21,68%. En el tramo económico el MAE es relativamente bajo en pesos (28.182 ARS), pero el MAPE es muy alto (53,69%) porque el error se compara contra precios pequeños. Un error de 28.000 ARS sobre un alquiler de 50.000 ARS representa más de la mitad del precio.

En el tramo de lujo ocurre lo contrario: el MAPE es 34,81%, pero el MAE llega a 140.646 ARS. El modelo tiene dificultades para reproducir precios altos, probablemente porque son menos frecuentes y porque su precio depende de características que no están bien capturadas por las variables disponibles, como la calidad exacta del inmueble, la vista, el equipamiento o la ubicación dentro del barrio.

### 7.2 Error por tipo de habitación

| Tipo de habitación | n | MAE (ARS) | MAPE (%) |
| :--- | ---: | ---: | ---: |
| Shared room | 21 | 21.756,67 | 48,85 |
| Private room | 453 | 33.084,65 | 47,65 |
| Entire home/apt | 4.936 | 35.971,50 | 27,70 |
| Hotel room | 18 | 50.097,51 | 23,85 |

Las viviendas completas concentran casi todo el test y tienen el MAPE más bajo (27,70%). Las habitaciones privadas y compartidas presentan errores porcentuales más altos, posiblemente porque son más heterogéneas y porque hay menos observaciones para aprender sus patrones. Los resultados de `Shared room` y `Hotel room` deben tomarse con cautela: tienen 21 y 18 casos respectivamente, por lo que una sola observación extrema puede mover mucho el promedio.

### 7.3 Error por barrio

La siguiente tabla muestra los barrios con al menos 10 anuncios en test, ordenados por MAPE. Se incluyen los cinco con mayor error y los cinco con menor error.

| Barrio | n | MAE (ARS) | MAPE (%) |
| :--- | ---: | ---: | ---: |
| Flores | 28 | 35.203,67 | 60,39 |
| Boca | 24 | 47.535,05 | 58,46 |
| Boedo | 13 | 24.540,07 | 47,52 |
| Saavedra | 35 | 63.140,48 | 46,97 |
| Villa Ortúzar | 17 | 45.052,16 | 40,54 |
| … | — | — | — |
| Monserrat | 265 | 28.064,85 | 25,99 |
| San Nicolás | 459 | 30.929,45 | 25,31 |
| San Telmo | 150 | 24.302,64 | 24,96 |
| Puerto Madero | 65 | 63.459,34 | 24,48 |
| San Cristóbal | 26 | 15.070,91 | 19,52 |

Los barrios con mayor MAPE tienen pocos anuncios en test, salvo casos puntuales, por lo que sus métricas son inestables. En los barrios grandes, Palermo (1.733 casos) tiene un MAPE de 27,60% y Recoleta (736 casos) de 30,39%. Puerto Madero es un caso interesante: su MAE es alto (63.459 ARS) porque los precios son altos, pero su MAPE es relativamente bajo (24,48%). Esto muestra que MAE y MAPE miden aspectos distintos y que conviene mirar ambas métricas.

### 7.4 Interpretación general de los errores

Los errores no se distribuyen de manera uniforme. El modelo funciona mejor en el centro de la distribución y en viviendas completas de barrios con muchos datos. Le cuesta más en los extremos de precio, en habitaciones privadas o compartidas y en barrios con pocas observaciones. También es probable que parte del error se deba a variables que no están en el dataset: calidad de la decoración, estado del inmueble, vista, ruido, seguridad, políticas de la plataforma, temporada y estrategia de precios del anfitrión.

Las variables de reseñas y disponibilidad mejoran la información disponible, pero tienen dos problemas. Primero, no existen para anuncios nuevos o con poca historia. Segundo, pueden estar influidas por el propio precio y por decisiones del anfitrión, así que no deben interpretarse como causas del precio. El modelo es predictivo, no causal.

## 8. Limitaciones

- **Un solo corte temporal.** Todos los datos corresponden a septiembre de 2026. La partición aleatoria mide desempeño sobre anuncios del mismo período, no sobre meses futuros. No se puede afirmar que el modelo se mantenga estable en el tiempo.
- **Precio publicado, no precio de transacción.** La variable objetivo es el precio anunciado. Puede haber precios desactualizados, estratégicos o negociados. El modelo no estima el precio final pagado ni el valor de mercado del inmueble.
- **Cobertura restringida.** Se excluyeron los precios fuera de 25.000–900.000 ARS. El modelo no fue evaluado para esos anuncios, que incluyen tanto errores de carga como propiedades de lujo extremo.
- **Selección de variables y umbrales.** El rango de precios y algunas cotas de las variables se definieron con criterio de dominio. Otros umbrales podrían cambiar la composición del dataset y los resultados.
- **Variables con historial.** `review_scores_rating`, `number_of_reviews` y `availability_30` dependen del historial o del comportamiento del anfitrión. Para anuncios nuevos pueden faltar o no ser comparables. Además, `availability_30` puede estar influida por el precio.
- **Partición aleatoria.** La división no está agrupada por anfitrión. Un mismo anfitrión puede tener anuncios en train y en test, lo que puede facilitar la predicción y sobreestimar el desempeño frente a anfitriones no vistos.
- **Selección sobre test.** El modelo final se eligió comparando Random Forest y AutoML en test. Es una comparación razonable para una entrega, pero no es un esquema de validación completamente independiente. La diferencia de 993 ARS es pequeña y no se evaluó su significancia.
- **AutoML corto.** La búsqueda de FLAML duró 60 segundos. Un presupuesto mayor o varias ejecuciones con distintas semillas podrían producir una configuración distinta. Además, el preprocesador se ajustó sobre todo el entrenamiento antes del holdout interno de FLAML; esto puede introducir una fuga leve dentro de la validación, aunque no afecta al conjunto de test.
- **Sin transformación logarítmica de la variable objetivo.** Se modeló el precio en escala original. Probablemente una transformación logarítmica o una función de pérdida robusta ayuden a reducir el peso de los precios altos.
- **Sin intervalos de predicción.** El modelo devuelve un único valor. Para un uso real sería necesario reportar un rango o una medida de incertidumbre.

## 9. Conclusiones

El trabajo muestra que las características disponibles en el anuncio permiten estimar el precio publicado con un error moderado. El modelo final, XGBoost seleccionado por FLAML, obtuvo un MAE de 35.722 ARS, un MAPE de 29,44% y un R² de 0,532 en test. Tomando como referencia el baseline de mediana en validación cruzada, el MAE se reduce aproximadamente un 33%. La mejora respecto de Random Forest es mucho más pequeña (2,7%), lo que sugiere que el problema está más limitado por las variables disponibles y por la naturaleza del precio que por la elección del algoritmo.

El análisis por segmentos confirma que el error no es uniforme. El modelo estima mejor los precios medios y las viviendas completas. Falla más en el tramo económico, donde el error porcentual es alto, y en el tramo de lujo, donde el error absoluto es muy grande. También hay diferencias por barrio, aunque muchas de las métricas grupales se calculan con pocos casos y deben interpretarse con cautela.

En términos prácticos, el resultado sirve como prototipo y como apoyo exploratorio, no como una tasación automática. Para mejorar el modelo habría que obtener varios cortes temporales, evaluar con validación temporal, incorporar variables más ricas (texto, amenities detallados, características edilicias), probar transformaciones de la variable objetivo, ajustar hiperparámetros con un esquema anidado y reportar intervalos de predicción. También sería recomendable agrupar por anfitrión en la partición y estudiar modelos específicos por segmento.

## 10. Reproducibilidad

El repositorio se organiza de la siguiente manera:

```text
.
├── data/
│   └── listings.csv.gz
├── docs/
│   ├── apendice_problemas.md
│   └── figuras/
├── notebooks/
│   └── proyecto_avm_alquileres.ipynb
├── README.md
└── requirements.txt
```

El notebook contiene la carga, el EDA, la limpieza, la construcción de variables, la comparación de modelos, la búsqueda AutoML y la evaluación final. Las figuras incluidas en este informe se extrajeron de la ejecución guardada del notebook.

El entorno utilizado fue Python 3.13.7, con pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1, FLAML 2.8.0, matplotlib 3.11.2 y seaborn 0.13.2. Las dependencias mínimas están declaradas en `requirements.txt`.

Para ejecutar el proyecto en Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name avm-venv --display-name "Python (.venv AVM)"
jupyter notebook notebooks/proyecto_avm_alquileres.ipynb
```

En Linux o macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name avm-venv --display-name "Python (.venv AVM)"
jupyter notebook notebooks/proyecto_avm_alquileres.ipynb
```

El notebook lee el dataset con la ruta relativa `../data/listings.csv.gz`, por lo que debe ejecutarse desde un directorio de trabajo que permita resolver esa ruta. La semilla 42 se usa en la partición, en la validación cruzada y en FLAML para facilitar la repetición del experimento. Aun así, la búsqueda AutoML con presupuesto de tiempo puede variar levemente entre ejecuciones.

En `docs/apendice_problemas.md` se dejó un registro de los principales problemas encontrados durante el desarrollo: columnas con nulos, precios corruptos, fugas de información, parseo de baños, configuración de FLAML y dificultades de ejecución.

## Referencias

Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.

Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.

Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2.ª ed.). Springer.

Inside Airbnb. (2026). *Buenos Aires, Argentina: listings*. https://insideairbnb.com/get-the-data/

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

Wang, C., Wu, Q., Weimer, M., & Zhu, E. (2021). FLAML: A Fast and Lightweight AutoML Library. *Proceedings of Machine Learning and Systems (MLSys)*.
