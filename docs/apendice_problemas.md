# Apéndice de Problemas Encontrados — Proyecto AVM Alquileres (Inside Airbnb Buenos Aires)

Este documento constituye la bitácora técnica oficial de **todos los problemas reales** detectados durante el desarrollo end-to-end del Sistema de Valuación Automatizada (AVM) sobre `data/listings.csv.gz` (Ciudad Autónoma de Buenos Aires, 29.753 registros × 90 columnas), sincronizada con la **Sección 9** del notebook [`notebooks/proyecto_avm_alquileres.ipynb`](../notebooks/proyecto_avm_alquileres.ipynb).

---

## Problema 1: Nombre inconsistente del archivo fuente en `data/`
- **Problema encontrado:** Al auditar la carpeta inicial del proyecto, el dataset de Inside Airbnb figuraba como `data/listings (1).csv.gz` (nombre duplicado típico de descarga desde navegador) en lugar de la ruta estándar requerida `data/listings.csv.gz`.
- **Impacto en los datos o el modelo:** Cualquier script de ingesta, notebook reproducible o pipeline CI/CD configurado para leer `data/listings.csv.gz` fallaría con `FileNotFoundError`.
- **Solución aplicada (y alternativas descartadas):** Se normalizó el archivo a `data/listings.csv.gz` y se añadió una validación explícita (`assert DATA_PATH.exists()`) en la primera celda del notebook. Se descartó hardcodear `listings (1).csv.gz` porque compromete la portabilidad y reproducibilidad del proyecto.

---

## Problema 2: Presencia de columnas con *Target Leakage* directo en el esquema 2026 de Inside Airbnb
- **Problema encontrado:** Al auditar todas las columnas del archivo crudo, se detectaron 6 columnas que replican o derivan directamente del precio objetivo (`price`):
  - `price_quote_price_per_night`: correlación de Pearson = `1.000000` y coincidencia exacta del **100,00%** con `price` (n = 27.633).
  - `price_quote_total_price`: correlación = `0.624171` (precio por noche multiplicado por noches cotizadas + tarifas).
  - `price_quote_raw`, `price_quote_checkin_date`, `price_quote_checkout_date`: metadatos crudos de la cotización de precio.
  - `estimated_revenue_l365d`: métrica post-hoc calculada como `estimated_occupancy_l365d × price`.
- **Impacto en los datos o el modelo:** Mantener cualquiera de estas variables produciría un *data leakage* catastrófico ($R^2 \approx 1.00$, MAE $\approx 0$), haciendo inviable el modelo en producción donde el precio justo es precisamente la variable desconocida.
- **Solución aplicada (y alternativas descartadas):** Eliminación explícita y temprana de las 6 columnas en la fase de *Data Wrangling* antes de definir la matriz de características `X`. Se descartó delegar su descarte a métodos automáticos de *feature selection*, que habrían seleccionado precisamente las columnas fugadas por su correlación perfecta con el target.

---

## Problema 3: Formato textual de `price`, 7,12% de nulos y outliers extremos (precios de bloqueo hasta \$160,5 millones ARS)
- **Problema encontrado:** La columna objetivo `price` llegó en formato string (`"$186,530.00"`), con **2.119 valores nulos (7,12%)** y anomalías severas en ambos extremos: mínimos de **\$246,59 ARS/noche** (~0,20 USD, probable error de moneda/prueba) y máximos de hasta **\$160.563.760 ARS/noche** en propiedades estándar (por ejemplo, una habitación privada para 1 persona en Balvanera publicada a \$152,88 millones ARS/noche, típica práctica de *blocking price* para pausar reservas sin eliminar el anuncio).
- **Impacto en los datos o el modelo:** El ~1,8% extremo infló el RMSE de un predictor constante en **37,3 veces** (\$3.549.251 vs. \$95.144 ARS) frente a solo 3,8x en el MAE, y distorsionó completamente tanto la pérdida cuadrática como los promedios por barrio.
- **Solución aplicada (y alternativas descartadas):** Se limpiaron `$` y `,`, se descartaron los 2.119 registros sin target y se aplicó un filtro justificado de validez de mercado **`[$25.000, $900.000]` ARS/noche** (conservando **27.138 propiedades**, el **98,21%** de los registros con precio, incluyendo departamentos y casas de lujo genuinas en Puerto Madero, Recoleta y Palermo). Se descartó imputar el target (introduciría etiquetas artificiales) y se descartó *winsorizar* los precios de \$160M a \$900k (convertiría habitaciones económicas con precio de bloqueo en falsos inmuebles de lujo).

---

## Problema 4: Columna `bathrooms` 100% nula y formato textual sucio en `bathrooms_text`
- **Problema encontrado:** La columna numérica `bathrooms` presentaba **100% de nulos (29.753/29.753)**, mientras que el dato real residía en `bathrooms_text` con 48 variantes heterogéneas (`"1 bath"`, `"1.5 shared baths"`, `"Private half-bath"`, `"Shared half-bath"`, `"Half-bath"`, `"No bathroom"`, `"20 shared baths"` y 22 valores nulos).
- **Impacto en los datos o el modelo:** Eliminar `bathrooms` sin rescatar `bathrooms_text` habría perdido uno de los 4 drivers más importantes del modelo (confirmado luego por SHAP: `bathrooms_num` fue el #4 predictor global). Además, una regex ingenua (`\d+`) habría fallado sobre `"Half-bath"` (78 filas) y `"No bathroom"` (2 filas).
- **Solución aplicada (y alternativas descartadas):** Se implementó un parser Regex dedicado que convierte `"half"` → `0.5`, `"no bathroom"` → `0.0`, extrae enteros/decimales con `(\d+(?:\.\d+)?)` con **0 valores fallidos**, y deriva la bandera `is_shared_bath` (que resultó ser la variable con mayor correlación negativa con el precio en train: `-0.17`). Los 22 nulos originales se preservaron como `NaN` para ser imputados únicamente sobre `train` dentro del `Pipeline`. Se descartó asignar `1.0` a textos sin número para no confundir *toilettes* (`0.5`) con baños completos.

---

## Problema 5: 16 columnas con >50% de nulos (14 completamente vacías)
- **Problema encontrado:** 14 columnas tenían **100% de valores nulos** (`neighborhood_overview`, `host_since`, `host_response_time`, `host_response_rate`, `host_acceptance_rate`, `instant_bookable`, `neighbourhood`, `neighbourhood_group_cleansed`, `calendar_updated`, `bathrooms`, entre otras) y otras 2 superaban el 90% (`license`: 98,28%; `source`: 92,90%).
- **Impacto en los datos o el modelo:** Mantener columnas totalmente vacías genera errores o advertencias en `SimpleImputer`, agrega ruido dimensional y fragiliza el esquema en producción.
- **Solución aplicada (y alternativas descartadas):** Eliminación sistemática de las 16 columnas >50% nulas y aprovechamiento de las columnas alternativas intactas del esquema 2026 (`hosts_time_as_host_years` y `hosts_time_as_host_months`, con 0% de nulos) para construir `host_tenure_months` en reemplazo de `host_since`. Se descartó imputar columnas >90% vacías con constantes artificiales.

---

## Problema 6: División por cero en ratios de capacidad por 3.948 monoambientes (`bedrooms == 0`)
- **Problema encontrado:** Al calcular el ratio de capacidad `accommodates / bedrooms`, **3.948 propiedades** (monoambientes/estudios típicos de CABA) tenían `bedrooms == 0` y otras 13 tenían `bedrooms == NaN`.
- **Impacto en los datos o el modelo:** Dividir directamente por `bedrooms` generaba valores `inf`, causando fallos inmediatos en `StandardScaler` y `Ridge`.
- **Solución aplicada (y alternativas descartadas):** Se creó la bandera `is_studio = (bedrooms == 0)` (preservando `NaN` cuando `bedrooms` es nulo) y se calculó el ratio usando `bedrooms.clip(lower=1)`, dejando que el `SimpleImputer` del `Pipeline` impute los pocos nulos estrictamente sobre `train`. Se descartó sumar `+1` a todos los valores de `bedrooms` porque distorsionaba la densidad real de propiedades de 1 o 2 dormitorios.

---

## Problema 7: Desbalance geográfico extremo entre barrios y riesgo de *Data Leakage* en la codificación
- **Problema encontrado:** De los 47 barrios de CABA, solo 3 (Palermo, Recoleta y San Nicolás) concentran el **54,8%** del mercado, mientras 9 barrios periféricos tienen menos de 20 propiedades (mínimo: **1 propiedad en Versalles**, 2 en Villa Soldati, 6 en Villa Real). Calcular precios promedio por barrio antes del `train/test split` causaría *target leakage* y sin regularización sobreajustaría barrios con baja muestra.
- **Impacto en los datos o el modelo:** Riesgo simultáneo de fuga de información hacia `test` y alta varianza de error en barrios minoritarios (confirmado en la auditoría de residuos: Flores `34,33%` MAPE, Boedo `32,93%`, Parque Chas `30,93%` vs. San Nicolás `19,49%` y Palermo `21,07%`).
- **Solución aplicada (y alternativas descartadas):** Integración de `TargetEncoder(target_type='continuous', smooth='auto', cv=5)` dentro de `ColumnTransformer`, ajustado estrictamente sobre `train`. Esto combina *cross-fitting* interno contra sobreajuste con suavizado bayesiano empírico hacia la media global en barrios pequeños. Se descartó `OneHotEncoder` sobre `neighbourhood_cleansed` + `property_type` (más de 100 columnas dispersas) y se descartó cualquier agregación manual previa al split.

---

## Problema 8: Fricciones de entorno y dependencias (`flaml[automl]`, `pandas 3.x`, caché/sockets de Jupyter)
- **Problema encontrado:** Durante la puesta en marcha en Windows con Python 3.14 surgieron tres incidencias reales:
  1. `pip install flaml` base en FLAML v2.8 no incluye los motores de *gradient boosting*; se requiere explícitamente el extra `flaml[automl]` para instalar `lightgbm` y `xgboost`.
  2. `pandas 3.1.2` utiliza `StringDtype` (`str`) por defecto en lugar de `object`, rompiendo selectores legacy tipo `select_dtypes(include=['object'])`.
  3. El registro del kernel de Jupyter, la caché de Matplotlib y los puertos TCP/ZMQ de `ipykernel` requirieron configuración de directorios locales en `.venv` (`--sys-prefix`, `JUPYTER_DATA_DIR`, `MPLCONFIGDIR`) y permisos de binding local para ejecutar el notebook de punta a punta.
- **Impacto en los datos o el modelo:** Imposibilidad de entrenar los mejores modelos de boosting, fallos silenciosos en pipelines categóricos o bloqueo en la ejecución automatizada del notebook.
- **Solución aplicada (y alternativas descartadas):** Instalación de `flaml[automl]`, cast explícito de columnas categóricas a `object` estándar antes del `ColumnTransformer`, registro del kernel en `.venv/share/jupyter/kernels/avm-venv` (`--sys-prefix`) y verificación end-to-end mediante `nbclient` con reporte de salida cero errores y 10 gráficos embebidos. Se descartó hacer *downgrade* forzado de Python/pandas ya que la solución aplicada mantiene compatibilidad con el stack moderno.

---

## Problema 9: Sobreajuste severo en `RandomForestRegressor` por defecto
- **Problema encontrado:** El baseline `RandomForestRegressor` con hiperparámetros por defecto (árboles sin límite de profundidad) memorizó el conjunto de entrenamiento: obtuvo **Train MAE = \$13.573 ARS ($R^2 = 0,9253$)** frente a **Test MAE = \$34.278 ARS ($R^2 = 0,5439$)** —una brecha de error Train/Test de **2,53x**.
- **Impacto en los datos o el modelo:** Falsa sensación de precisión en entrenamiento con pobre generalización sobre propiedades nuevas no vistas y elevado MAPE (**28,60%**).
- **Solución aplicada (y alternativas descartadas):** Uso de FLAML AutoML con validación cruzada 5-fold buscando hiperparámetros fuertemente regularizados (`lgbm` con `num_leaves=5`, `min_child_samples=15`, `reg_alpha=0.21`, `reg_lambda=0.05`), reduciendo la brecha Train/Test a **1,38x** (`$21.846` vs. `$30.115` ARS) y elevando el $R^2$ de test a **0,5857**. Se descartó ajustar manualmente una grilla exhaustiva de RandomForest por menor relación costo/rendimiento frente a *gradient boosting* regularizado.

---

## Problema 10: Compromiso de escala en FLAML (escala original vs. `log1p`) y sesgo residual en el segmento de lujo
- **Problema encontrado:** Entrenar FLAML directamente sobre `price` en escala lineal (`metric='mae'`, 60s) alcanzó Test MAE = **\$32.790 ARS** y $R^2 = 0,5884$, pero dejó un MAPE relativamente alto (**26,92%**) al priorizar errores absolutos en propiedades caras sobre errores porcentuales en propiedades económicas. Al transformar el target con `log1p(price)` (120s), el modelo ganador (`lgbm`) bajó el **Test MAE a \$30.115 ARS** y desplomó el **Test MAPE a 22,03%** (-4,89 pp vs. FLAML lineal y -6,57 pp vs. RF), pero el diagnóstico de residuos reveló una **subvaluación residual en el segmento de lujo (`$250k–$900k`, n=389)**: MAPE = **34,14%** y sesgo medio `+$119.395 ARS`.
- **Impacto en los datos o el modelo:** En propiedades exclusivas (donde influyen atributos no tabulados como diseño interior, vistas panorámicas, piso alto o categoría del edificio, sumado al efecto de la desigualdad de Jensen al invertir $\exp(\hat{z})-1$), el AVM tiende a ser conservador.
- **Solución aplicada (y alternativas descartadas):** Se adoptó el pipeline con `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` por dominar simultáneamente ambas métricas principales (**MAE \$30.115** y **MAPE 22,03%**), logrando **17,23% de MAPE** en el segmento medio (46% del mercado) y **19,51%** en el segmento alto. Para mitigar el sesgo del segmento de lujo sin empeorar el mercado masivo, se definió en Gobernanza (Sección 7) una regla *Human-in-the-Loop* para valuaciones superiores al P95 y la futura incorporación de *embeddings* de fotos/descripciones. Se descartó conservar el modelo en escala lineal por sacrificar casi 5 puntos porcentuales de MAPE en el grueso del mercado.
