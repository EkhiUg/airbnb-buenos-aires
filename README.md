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
│   ├── apendice_problemas.md           # Apéndice con problemas técnicos y de trabajo en equipo
│   └── figuras/                        # Figuras limpias exportadas del notebook
├── notebooks/
│   └── proyecto_avm_alquileres.ipynb   # Notebook principal ejecutado (EDA, limpieza, modelos, evaluación e importancia)
├── INFORME.md                          # Informe técnico fuente en Markdown
├── INFORME.pdf                         # Informe técnico compilado para entrega
├── .gitignore
├── requirements.txt
└── README.md
```

## Qué hicimos

- Carga y exploración del dataset (nulos, outliers, distribución de precios y cobertura por barrio).
- Limpieza de datos (remoción de 6 columnas con fuga, extracción con Regex de `bathrooms_text`) y creación de variables interpretables.
- Comparación de modelos manuales (`DummyRegressor` mediana, `Ridge` y `Random Forest`) frente a **AutoML** con **FLAML** (`time_budget=60s`, 6 familias evaluadas), todos comparados mediante **validación cruzada de 5 folds** sobre entrenamiento para elegir el ganador sin mirar `test`.
- Evaluación única del modelo ganador en `test`, análisis de errores por tramo de precio, tipo de habitación y barrio, e importancia de variables por permutación (*permutation importance*).

## Resultados

El preprocesamiento se ejecutó dentro de `Pipeline` / `ColumnTransformer` ajustado únicamente con entrenamiento para evitar fuga de información. La selección del modelo se hizo estrictamente por **CV MAE (5 folds)** y solo el ganador se evaluó en `test`.

| Modelo | CV MAE (ARS) | CV MAPE (%) | CV R2 | Test MAE (ARS) | Test MAPE (%) | Test R2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline mediana (`DummyRegressor`) | 53.097 | 42,08 | -0,06 | - | - | - |
| `Ridge` | 40.928 | 35,27 | 0,43 | - | - | - |
| `Random Forest` | 36.117 | 30,15 | 0,51 | - | - | - |
| **AutoML (FLAML, XGBoost) — Ganador CV** | **35.029** | - | - | **35.512** | **29,15** | **0,535** |

Resultado final en `test` (modelo ganador):
- **MAE:** 35.512 ARS
- **MAPE:** 29,15%
- **RMSE:** 62.173 ARS
- **R²:** 0,535

## Comentario rápido sobre los resultados

- El modelo mejora al baseline (reduce el CV MAE en un 34,0%) y supera por un margen pequeño (3,0%) a los modelos manuales en validación cruzada. Según *permutation importance*, las variables más influyentes son `accommodates` (+6.641 ARS), `latitude` (+5.566 ARS), `bathrooms_num` (+4.994 ARS), `availability_30` (+4.505 ARS), `minimum_nights` (+4.031 ARS) y `bedrooms` (+3.137 ARS).
- El error no es uniforme entre segmentos: en los tramos **medio** (21,67% MAPE) y **alto** (22,26% MAPE) funciona mejor que en el tramo **económico** (52,49% MAPE, esperable al optimizar MAE en pesos lineales) y en **lujo** (34,62% MAPE, donde pesan factores no tabulados).
- La ventaja de FLAML es indicativa: su CV MAE es el mínimo de varias configuraciones evaluadas y no se reportó test de significancia ni desvío por fold.
- Con el split aleatorio, el 60,5% de las filas de `test` tienen un anfitrión que también aparece en `train` (el 63,4% de los anuncios pertenecen a anfitriones con más de una propiedad), así que las métricas miden generalización a nuevos anuncios, no a anfitriones nuevos.
- `price` corresponde a una cotización para fechas concretas (septiembre de 2026 a septiembre de 2027); alrededor del 25,7% de las cotizaciones tienen descuento y el 3,26% precio mensual.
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

En [`docs/apendice_problemas.md`](docs/apendice_problemas.md) (y en la Sección 9 del notebook y el Apéndice A de `INFORME.pdf`) dejamos el registro de los problemas técnicos y de trabajo en equipo encontrados durante el desarrollo.
