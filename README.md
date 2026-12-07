# Clasificación de ciudades a partir de indicadores de contaminación atmosférica

Proyecto de Inteligencia Artificial de la Carrera de Informática de la Universidad Mayor de San Andrés. El objetivo es clasificar registros de calidad del aire de zonas industriales y residenciales y explorar los grupos que aparecen en los datos.

**Autores**\
Ruben Ignacio Bautista Apaza, Elvis Alberth Cantuta Quispe y Angeles Sarai Riveros Vera.

## Archivos del proyecto

| Carpeta | Contenido |
| --- | --- |
| [01_Datasets](01_Datasets) | CSV original con 52.704 observaciones horarias de seis ciudades durante 2024 y ficha de procedencia. |
| [02_Notebooks](02_Notebooks) | Clasificación de calidad del aire y ejercicios de N reinas y N caballos. |
| [03_Resultados](03_Resultados) | Figuras del informe y [métricas de la evaluación 80/20](03_Resultados/metricas_knn_80_20.csv). |
| [04_Articulo_Cientifico](04_Articulo_Cientifico) | Artículo en [PDF](04_Articulo_Cientifico/Articulo_Contaminacion_Atmosferica.pdf) y [Word](04_Articulo_Cientifico/Articulo_Contaminacion_Atmosferica.docx). |
| [05_Documentacion](05_Documentacion) | Informe del proyecto en [Markdown](05_Documentacion/Proyecto_IA.md) y [PDF](05_Documentacion/Proyecto_IA.pdf). |

## Metodología y resultados

El notebook genera seis características temporales cíclicas y las combina con seis indicadores de contaminación. Entrena un k-NN con cinco vecinos y estandariza las variables dentro del pipeline de entrenamiento. También compara el rendimiento con PCA y explora agrupaciones con K-means.

En la evaluación estratificada 80/20, el k-NN obtuvo una exactitud del **97,09 %**. Para la clase industrial, la precisión fue del **99,13 %**, la sensibilidad del **95,01 %** y el F1 del **97,03 %**. La prueba separa registros por muestreo aleatorio. Para comprobar si el modelo generaliza a ciudades nuevas haría falta una validación que reserve ciudades completas.

## Ejecución

Desde la raíz del repositorio, con Python 3.11 o posterior y un entorno virtual activo:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Abre **02_Notebooks/ProyectoIA.ipynb** y ejecuta las celdas en orden. También puedes [abrir el notebook en Google Colab](https://colab.research.google.com/github/ElvisIV/ArticuloIA/blob/main/02_Notebooks/ProyectoIA.ipynb) y cargar [City_Types.csv](01_Datasets/Originales/City_Types.csv) cuando te lo pida.

## Ejercicios de tablero

- **N reinas**. [Notebook en GitHub](02_Notebooks/N_Reinas.ipynb) · [Abrir en Colab](https://colab.research.google.com/github/ElvisIV/ArticuloIA/blob/main/02_Notebooks/N_Reinas.ipynb).
- **N caballos**. [Notebook en GitHub](02_Notebooks/N_Caballos.ipynb) · [Abrir en Colab](https://colab.research.google.com/github/ElvisIV/ArticuloIA/blob/main/02_Notebooks/N_Caballos.ipynb).

Ambos ejercicios se pueden ejecutar sin el CSV de calidad del aire.

## Fuente de los datos

[Industrial-Residential Air Quality Classification, de Youssef Elebiary en Kaggle](https://www.kaggle.com/datasets/youssefelebiary/industrial-residential-air-quality-classification).
