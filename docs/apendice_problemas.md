# Apéndice: problemas encontrados

En este apéndice dejamos una lista de los problemas que nos fuimos encontrando durante el proyecto (EDA, limpieza, modelado y evaluación). No es una lista perfecta, pero resume lo más importante que tuvimos que resolver o tener en cuenta.

## 1. Problemas con los datos

- **El precio venía como texto**: la columna `price` no venía como número, venía con símbolos (`$`) y comas. Tuvimos que limpiarla y convertirla a numérico.
- **Precios faltantes**: había 2.119 filas sin precio. Como el precio era el objetivo del modelo, esas filas no nos servían y las sacamos.
- **Outliers raros**: aparecían precios muy bajos y otros exageradamente altos (parecían errores o valores de bloqueo). Para no romper el modelo, trabajamos solo con un rango de 25.000 a 900.000 ARS por noche.
- **Distribución muy sesgada**: los precios estaban muy corridos hacia la derecha (la media quedaba mucho más alta que la mediana). Por eso RMSE no era la mejor métrica principal y usamos MAE.

## 2. Problemas de leakage (fugas de información)

- **Columnas que "chivaban" el precio**: encontramos columnas como `price_quote_price_per_night`, `price_quote_total_price`, `price_quote_raw` y `estimated_revenue_l365d` que estaban relacionadas directamente con el precio. Si las dejábamos, el modelo iba a hacer trampa, así que las eliminamos.
- **Columnas que no aportaban**: también había IDs, URLs y campos poco útiles para predecir. Las sacamos para simplificar.
- **Variables con historial**: algunas variables (reseñas, disponibilidad) dependen del historial del anuncio. Las dejamos, pero sabiendo que para un anuncio nuevo podrían no estar completas.

## 3. Problemas en limpieza y preparación

- **`bathrooms` venía vacío**: la columna `bathrooms` estaba toda en nulo en este dataset, pero `bathrooms_text` sí traía información.
- **`bathrooms_text` no era uniforme**: había textos como `Half-bath`, `Shared half-bath`, etc. Tuvimos que parsearlo para sacar un número y además crear una marca de baño compartido.
- **Casos con 0 dormitorios**: aparecían propiedades con `bedrooms == 0` (tipo monoambiente/estudio). Lo tuvimos en cuenta para no hacer divisiones raras y para crear una variable `is_studio`.
- **Muchas columnas con nulos**: había varias columnas con muchísimos nulos (algunas 100%), así que no valía la pena usarlas.

## 4. Problemas de modelado y validación

- **Riesgo de leakage en el preprocesamiento**: al principio había que tener cuidado de no imputar/escalar usando todo el dataset. Lo resolvimos usando `Pipeline` y `ColumnTransformer` (y CV sobre el pipeline).
- **Modelo manual limitado**: probamos baseline, Ridge y Random Forest. Mejoraban al baseline, pero el error seguía siendo bastante alto.
- **Agregar AutoML sin complicarlo mucho**: para cumplir la consigna de AutoML usamos FLAML con una búsqueda corta (`time_budget=60s`). También tuvimos que ajustar la configuración porque una opción de split no era válida para regresión en FLAML.
- **Métricas**: decidimos usar MAE como métrica principal y dejar MAPE/RMSE/R2 como apoyo. También evitamos confundir métricas en escala log con métricas en pesos.

## 5. Problemas en los resultados

- **No anda igual en todos los segmentos**: el modelo se equivoca más (en porcentaje) en los anuncios más baratos y también tiene errores grandes en los caros/de lujo.
- **Grupos chicos**: en algunos barrios o tipos de propiedad hay pocos casos en test, entonces las métricas por grupo hay que mirarlas con cuidado.
- **Generalización**: el dataset es de un solo corte temporal. O sea, sirve para este experimento, pero no prueba que funcione igual en otros meses.

## 6. Problemas de ejecución / reproducibilidad

- **Ruta de archivos**: el notebook lee el dataset con ruta relativa (`../data/listings.csv.gz`), así que hay que abrirlo/ejecutarlo desde la raíz del proyecto.
- **Dependencias**: faltaba instalar FLAML en el entorno virtual para la parte de AutoML.
- **Correr todo de nuevo**: para entregar bien, había que ejecutar el notebook completo desde cero para que las tablas y gráficos salieran con la versión final del código.
