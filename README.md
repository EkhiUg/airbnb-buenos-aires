# Sistema de Valuación Automatizada (AVM) — Alquileres Temporarios (Inside Airbnb Buenos Aires)

Proyecto completo de Machine Learning de principio a fin para construir un **Automated Valuation Model (AVM)** que predice el **precio justo de alquiler por noche (`price`, en ARS)** utilizando el dataset de Inside Airbnb de la Ciudad Autónoma de Buenos Aires (`29.753` publicaciones × `90` columnas).

---

## Estructura del Repositorio

```text
.
├── data/
│   └── listings.csv.gz                 # Dataset Inside Airbnb Buenos Aires (septiembre 2026)
├── docs/
│   └── apendice_problemas.md           # Bitácora técnica de los 10 problemas reales y soluciones
├── notebooks/
│   └── proyecto_avm_alquileres.ipynb   # Notebook completo ejecutado (9 secciones + 10 gráficos)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Resultados Principales (Cero *Data Leakage*)

Todas las imputaciones (`SimpleImputer`), escalados (`StandardScaler`), `OneHotEncoder` y codificaciones suavizadas por barrio/tipología (`TargetEncoder(smooth='auto', cv=5)`) se ajustan **exclusivamente sobre `train`** mediante `Pipeline` y `ColumnTransformer` de Scikit-Learn.

| Modelo | Train MAE (ARS) | Test MAE (ARS) | Test MAPE (%) | Test RMSE (ARS) | Test $R^2$ | Tiempo (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1:** `Ridge` (default, 5-fold CV) | \$37.620 | \$38.204 | 32,36% | \$66.207 | 0,4726 | 2,6 |
| **Baseline 2:** `RandomForestRegressor` (default, 5-fold CV) | \$13.573 | \$34.278 | 28,60% | \$61.573 | 0,5439 | 24,3 |
| **AutoML FLAML** — Escala original (`lgbm`, 60s) | \$28.374 | \$32.790 | 26,92% | \$58.488 | 0,5884 | 60,9 |
| **AutoML FLAML — `log1p(price)` (`lgbm`, 120s) — Ganador** | **\$21.846** | **\$30.115** | **22,03%** | **\$58.684** | **0,5857** | **124,8** |

- **Reducción de error frente a `Ridge`:** `-21,2%` en MAE y `-10,33 pp` en MAPE.
- **Control de sobreajuste frente a `RandomForest`:** la brecha `Test MAE / Train MAE` baja de `2,53x` a `1,38x`.
- **Precisión por segmento:** `17,23%` de MAPE en el segmento medio (\$75k–\$130k, 46% del mercado) y `19,51%` en el segmento alto (\$130k–\$250k).

---

## Contenido Técnico del Notebook (`notebooks/proyecto_avm_alquileres.ipynb`)

1. **Definición del Problema y Contexto de Negocio:** impacto de subvaluar/sobrevaluar y justificación cuantitativa de MAE y MAPE frente a RMSE (los outliers extremos inflan el RMSE **37,3x**).
2. **EDA (Análisis Exploratorio):** cobertura de nulos, distribución espacial en CABA, disparidad por barrio y detección de fugas y anomalías.
3. **Data Wrangling:** limpieza de `price`, eliminación explícita de 6 columnas con *target leakage* directo (`price_quote_*`, `estimated_revenue_l365d`), descarte de 16 columnas >50% nulas, extracción Regex de `bathrooms_text` (incluyendo `Half-bath`, `No bathroom` y `is_shared_bath`) y filtrado de precios corruptos/de bloqueo (`[$25.000, $900.000]` ARS).
4. **Feature Engineering:** distancias Haversine al Obelisco, Palermo Soho y Puerto Madero; parseo JSON de *amenities* + 10 indicadores de equipamiento premium; ratios de capacidad protegidos contra división por cero (`bedrooms == 0` en 3.948 monoambientes); división estratificada `train/test` previa a todo ajuste estadístico.
5. **Modelado (Baseline vs. AutoML FLAML):** comparación sistemática con 5-fold CV y empaquetamiento del modelo ganador en un `TransformedTargetRegressor` + `Pipeline` end-to-end.
6. **Evaluación y Explicabilidad (SHAP):** análisis de residuos por segmento, `room_type` y barrio, más explicabilidad global (*beeswarm* / barras) y local (*waterfall*) de 2 propiedades contrastantes traducidas a lenguaje de negocio.
7. **Gobernanza y Gestión de Riesgos (NIST AI RMF 1.0):** evaluación de sesgo geográfico, sobreajuste, opacidad y *data drift* por inflación/estacionalidad mapeados a `GOVERN`, `MAP`, `MEASURE` y `MANAGE`.
8. **Propuesta de Producción y MLOps:** diseño de API REST (**FastAPI + Docker**) y monitoreo continuo de *drift* y reentrenamiento con **Evidently AI**.
9. **Apéndice de Problemas Encontrados:** documentación exhaustiva de los 10 problemas reales encontrados (también disponible en [`docs/apendice_problemas.md`](docs/apendice_problemas.md)).

---

## Cómo Reproducir el Proyecto

### Windows (PowerShell)
```powershell
git clone https://github.com/<TU_USUARIO>/<NOMBRE_DEL_REPO>.git
cd <NOMBRE_DEL_REPO>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name avm-venv --display-name "Python (.venv AVM)"
jupyter notebook notebooks/proyecto_avm_alquileres.ipynb
```

### Linux / macOS
```bash
git clone https://github.com/<TU_USUARIO>/<NOMBRE_DEL_REPO>.git
cd <NOMBRE_DEL_REPO>
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name avm-venv --display-name "Python (.venv AVM)"
jupyter notebook notebooks/proyecto_avm_alquileres.ipynb
```
