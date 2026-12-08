# Estimación de precios de alquiler temporario en Buenos Aires (Airbnb)

**Integrantes:** Aitzol Rivera, Paula Tapias, Ekhi Ugarte y Gari Garcia.

Proyecto para la asignatura (aprendizaje automático / ciencia de datos) usando datos públicos de Inside Airbnb para CABA. La idea fue construir y evaluar un modelo de regresión para estimar el **precio publicado por noche** (`price`, en ARS) a partir de la información del anuncio.

Importante: el precio que usamos es el precio publicado en el anuncio (no el precio final pagado ni una tasación independiente).

## Estructura del proyecto

```text
.
├── data/
│   └── listings.csv.gz                 # Dataset de Inside Airbnb (CABA, septiembre 2026)
├── docs/
│   └── apendice_problemas.md           # Apéndice con problemas encontrados
├── notebooks/
│   └── proyecto_avm_alquileres.ipynb   # Notebook principal ejecutado (EDA, limpieza, modelos, evaluación e importancia)
├── .gitignore
├── requirements.txt
└── README.md
```

## Qué hicimos

- Carga y exploración del dataset (nulos, outliers, distribución de precios y cobertura por barrio).
- Limpieza de datos (remoción de columnas con fuga directa, extracción con Regex de `bathrooms_text`) y creación de variables interpretables.
- Comparación de modelos manuales (`DummyRegressor` mediana, `Ridge` y `Random Forest`) frente a **AutoML** con **FLAML** (`time_budget=60s`), todos evaluados mediante **validación cruzada de 5 folds** sobre entrenamiento para elegir el ganador sin mirar `test`.
- Evaluación única del modelo ganador en `test`, análisis de errores por tramo de precio, tipo de habitación y barrio, e importancia de variables por permutación (*permutation importance*).

## Resultados

El preprocesamiento se ejecutó dentro de `Pipeline` / `ColumnTransformer` ajustado únicamente con entrenamiento para evitar fuga de información. La selección del modelo se hizo estrictamente por **CV MAE (5 folds)** y solo el ganador se evaluó en `test`.

| Modelo | CV MAE (ARS) | CV MAPE (%) | CV R2 | Test MAE (ARS) | Test MAPE (%) | Test R2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline mediana (`DummyRegressor`) | 53.097 | 42,08 | -0,06 | - | - | - |
| `Ridge` | 40.928 | 35,27 | 0,43 | - | - | - |
| `Random Forest` | 36.117 | 30,15 | 0,51 | - | - | - |
| **AutoML (FLAML, XGBoost) — Ganador CV** | **35.747** | - | - | **36.902** | **30,81** | **0,513** |

Resultado final en `test` (modelo ganador):
- **MAE:** 36.902 ARS
- **MAPE:** 30,81%
- **RMSE:** 63.634 ARS
- **R²:** 0,513

## Comentario rápido sobre los resultados

- El modelo mejora claramente al baseline (reduce el MAE en más de 16.000 ARS) y se apoya en variables con sentido directo de mercado: según *permutation importance*, las que más pesan son `bathrooms_num`, `accommodates`, `availability_30`, `latitude`, `minimum_nights`, `bedrooms` y `amenities_count`.
- El error no es uniforme entre segmentos: en los tramos **medio** (22,26% MAPE) y **alto** (22,66% MAPE) funciona mucho mejor que en el tramo **económico** (58,18% MAPE, esperable al optimizar MAE en pesos lineales) y en **lujo** (35,97% MAPE, donde pesan factores no tabulados).
- Como el dataset corresponde a un único corte temporal, el trabajo se plantea como un prototipo académico y no como un sistema listo para producción.

## Cómo ejecutar el notebook

El dataset ya está incluido en `data/listings.csv.gz`. El notebook usa ruta relativa (`../data/listings.csv.gz`), por lo que conviene abrir Jupyter desde la raíz del repositorio y ejecutar `notebooks/proyecto_avm_alquileres.ipynb`.

### Windows (PowerShell)
```powershell
git clone https://github.com/EkhiUg/airbnb-buenos-aires.git
cd airbnb-buenos-aires
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name avm-venv --display-name "Python (.venv AVM)"
jupyter notebook notebooks/proyecto_avm_alquileres.ipynb
```

### Linux / macOS
```bash
git clone https://github.com/EkhiUg/airbnb-buenos-aires.git
cd airbnb-buenos-aires
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name avm-venv --display-name "Python (.venv AVM)"
jupyter notebook notebooks/proyecto_avm_alquileres.ipynb
```

## Nota

En [`docs/apendice_problemas.md`](docs/apendice_problemas.md) dejamos el apéndice con los problemas que fuimos encontrando durante el trabajo.
