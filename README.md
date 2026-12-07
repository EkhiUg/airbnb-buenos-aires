# Estimación de precios de alquiler temporario en Buenos Aires (Airbnb)

**Integrantes:** Aitzol Rivera, Paula Tapias, Ekhi Ugarte y Gari Garcia.

Proyecto para la asignatura (aprendizaje automático / ciencia de datos) usando datos públicos de Inside Airbnb para CABA. La idea fue probar un modelo de regresión para estimar el **precio publicado por noche** (`price`, en ARS) a partir de la información del anuncio.

Importante: el precio que usamos es el precio publicado en el anuncio (no el precio final pagado ni una tasación "real").

## Estructura del proyecto

```text
.
|-- data/
|   `-- listings.csv.gz                 # Dataset de Inside Airbnb (CABA, septiembre 2026)
|-- docs/
|   `-- apendice_problemas.md           # Apéndice con problemas encontrados
|-- notebooks/
|   `-- proyecto_avm_alquileres.ipynb   # Notebook principal (EDA, limpieza, modelos y evaluación)
|-- .gitignore
|-- requirements.txt
`-- README.md
```

## Qué hicimos

- Carga y exploración del dataset (nulos, outliers, distribución de precios, etc.).
- Limpieza de datos y creación de algunas variables (features) sencillas.
- Comparación de modelos manuales: baseline (mediana), Ridge y Random Forest.
- Prueba de **AutoML** con **FLAML** (búsqueda corta, 60 segundos) para cumplir esa parte de la consigna.
- Evaluación con métricas de regresión y análisis de errores por segmentos.

## Resultados

Los modelos manuales se compararon con validación cruzada (5 folds) dentro de entrenamiento. El preprocesamiento se hizo dentro del pipeline (o ajustado solo con train en el caso de AutoML) para evitar fuga de información.

| Modelo | CV MAE (ARS) | CV MAPE (%) | CV R2 | Test MAE (ARS) | Test MAPE (%) | Test R2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline mediana | 53.097 | 42,08 | -0,06 | - | - | - |
| Ridge | 40.928 | 35,27 | 0,43 | - | - | - |
| Random Forest | 36.117 | 30,15 | 0,51 | 36.715 | 30,67 | 0,51 |
| **AutoML (FLAML, XGBoost)** | - | - | - | **35.722** | **29,44** | **0,53** |

El mejor modelo manual por CV fue Random Forest. Después comparamos ese modelo contra AutoML en test y el que mejor MAE dio fue **AutoML (FLAML, XGBoost)**, así que lo usamos para la evaluación final.

Resultado final en test (AutoML):
- **MAE:** 35.722 ARS
- **MAPE:** 29,44%
- **RMSE:** 62.394 ARS
- **R2:** 0,532

## Comentario rápido sobre los resultados

El modelo mejora bastante al baseline, pero sigue teniendo errores importantes (sobre todo en algunos segmentos). Por ejemplo, el MAPE fue más alto en el tramo económico (53,69%) y también en lujo (34,81%) que en los tramos medio y alto (alrededor de 22%).

Además, el dataset es de un solo corte temporal, así que no sabemos cómo funcionaría en otros meses. Por eso lo tomamos como un primer modelo/prototipo, no como algo listo para producción.

## Cómo ejecutar el notebook

El dataset ya está en `data/listings.csv.gz`. El notebook usa rutas relativas (`../data/listings.csv.gz`), así que conviene abrir Jupyter desde la raíz del proyecto y ejecutar `notebooks/proyecto_avm_alquileres.ipynb`.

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

## Nota

En `docs/apendice_problemas.md` dejamos el apéndice con los problemas que fuimos encontrando durante el trabajo.
