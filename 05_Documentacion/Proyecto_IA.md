**UNIVERSIDAD MAYOR DE SAN ANDRÉS**\
**FACULTAD DE CIENCIAS PURAS Y NATURALES**\
**CARRERA DE INFORMÁTICA**

**Clasificación de ciudades industriales y residenciales mediante aprendizaje automático a partir de indicadores de contaminación atmosférica.**

**INTEGRANTES:**

1. Bautista Apaza Ruben Ignacio

2. Cantuta Quispe Elvis Alberth

3. Riveros Vera Angeles Sarai

   **MATERIA:** INTELIGENCIA ARTIFICIAL

   **DOCENTE:** Ph.D. Moises Martin Silva Choque

   **FECHA:** 4/11/2026

**LA PAZ \- BOLIVIA**

**2026**

# **1\. Descripción Detallada del Dataset**

## **1.1. Origen y Fuente**

Para el desarrollo de la presente investigación se seleccionó el conjunto de datos denominado *Industrial-Residential Air Quality Classification*, disponible en la plataforma Kaggle y publicado por el usuario youssefelebiary.

El dataset se encuentra en formato CSV bajo el nombre City\_Types.csv y contiene 52.704 instancias y 9 atributos, correspondientes a registros horarios de contaminación atmosférica durante el año 2024\. Comprende seis ciudades, de las cuales Beijing, Delhi y Moscow pertenecen a la categoría industrial, mientras que Stockholm, Vancouver y Zurich pertenecen a la categoría residencial, según las etiquetas del dataset.

Entre las principales limitaciones se encuentra la reducida diversidad geográfica y la dependencia temporal entre registros consecutivos. Asimismo, cada ciudad pertenece exclusivamente a una categoría, lo que podría influir en la capacidad de generalización del modelo.

No se logró confirmar la procedencia primaria de las mediciones ni las unidades de todos los contaminantes.

Fuente: [https\://www\.kaggle.com/datasets/youssefelebiary/industrial-residential-air-quality-classification](https://www.kaggle.com/datasets/youssefelebiary/industrial-residential-air-quality-classification)

## **1.2. Características del Dataset**

El conjunto de datos está compuesto por variables numéricas, categóricas y temporales, descritas a continuación:

| Atributo | Descripción | Tipo |
| :---- | :---- | :---- |
| Date | Fecha y hora del registro. | Temporal |
| City | Nombre de la ciudad. | Categórica nominal |
| CO | Monóxido de carbono. | Numérica continua |
| NO2 | Dióxido de nitrógeno. | Numérica continua |
| SO2 | Dióxido de azufre. | Numérica continua |
| O3 | Ozono. | Numérica continua |
| PM2.5 | Material particulado fino. | Numérica continua |
| PM10 | Material particulado de hasta 10 micrómetros. | Numérica continua |
| Type | Tipo de ciudad. | Categórica binaria |

La variable objetivo corresponde al atributo Type, mientras que los indicadores de contaminación atmosférica constituyen las principales variables predictoras.

El dataset no presenta valores faltantes ni registros duplicados completos. Además, cuenta con una distribución equilibrada de clases, con 26.352 instancias industriales y 26.352 residenciales, representando cada categoría el 50 % del total.

Las variables numéricas presentan diferencias considerables en sus escalas, por lo que será necesario considerar una técnica de estandarización.

## **1.3. Propósito del Dataset**

El propósito del dataset es identificar patrones de contaminación atmosférica asociados a ciudades industriales y residenciales.

Debido a que las observaciones cuentan con categorías previamente establecidas, la investigación corresponde a un problema de aprendizaje automático supervisado, específicamente de clasificación binaria.

Se pretende utilizar los indicadores de contaminación y las características temporales para clasificar nuevas observaciones dentro de una de las dos categorías.

# **2\. Objetivo General de la Investigación**

## **2.1. Planteamiento del Objetivo**

Desarrollar y evaluar un modelo de aprendizaje automático supervisado mediante el algoritmo k vecinos más cercanos (k-NN), utilizando indicadores de contaminación atmosférica y características temporales, aplicando técnicas de preprocesamiento y reducción de dimensionalidad, con la finalidad de clasificar registros correspondientes a ciudades industriales y residenciales y determinar la confiabilidad del modelo mediante métricas de evaluación.

## **2.2. Justificación del Estudio**

La contaminación atmosférica constituye una problemática ambiental que afecta la salud de la población y la calidad de vida. Las actividades industriales, residenciales y el transporte vehicular pueden generar diferentes patrones de contaminación.

La aplicación de inteligencia artificial permite analizar grandes cantidades de información e identificar relaciones entre diferentes variables mediante algoritmos de aprendizaje automático.

Desde el ámbito académico, esta investigación permitirá aplicar técnicas de preprocesamiento, clasificación supervisada, reducción de dimensionalidad y aprendizaje no supervisado.

Desde el ámbito social y ambiental, los resultados podrían contribuir al desarrollo de herramientas complementarias para el monitoreo ambiental y la identificación de perfiles de contaminación, previa validación del modelo con información de otras ciudades.

# **3\. Preprocesamiento de los Datos**

El preprocesamiento se desarrolló mediante el lenguaje de programación Python en Google Colab, utilizando las bibliotecas Pandas, NumPy, Matplotlib y Scikit-learn, con la finalidad de preparar los datos para su posterior utilización en el modelo de clasificación.

## **3.1. Identificación y Tratamiento de Valores Faltantes**

Mediante las funciones isnull() y duplicated() de la biblioteca Pandas se realizó la identificación de valores faltantes y registros duplicados. Adicionalmente, se verificó la existencia de valores infinitos y negativos en las variables numéricas.

Los resultados obtenidos fueron:

* Valores faltantes: 0\.\
* Registros duplicados completos: 0\.\
* Valores infinitos: 0\.\
* Valores negativos: 0\.

Debido a estos resultados, no fue necesario aplicar técnicas de imputación por media, mediana o moda, ni realizar la eliminación de registros.

Asimismo, se decidió conservar los valores extremos, puesto que podrían representar episodios de elevada contaminación atmosférica y no necesariamente errores de medición.

Por lo tanto, se conservaron las 52.704 instancias originales.

## **3.2. Normalización y/o Estandarización**

Mediante el análisis estadístico de las variables numéricas se identificaron diferencias considerables en sus escalas. Por ejemplo, la variable CO presenta un valor máximo de 12.876, mientras que la variable NO2 presenta un máximo de 218\.

Estas diferencias podrían afectar el rendimiento de algoritmos basados en distancias, debido a que las variables de mayor magnitud podrían dominar los cálculos.

Por esta razón, se seleccionó la estandarización mediante Z-score, implementada a través de StandardScaler de la biblioteca Scikit-learn.

La expresión matemática utilizada es: z \= (x − μ) / σ

Donde:

* x: valor original.\
* μ: media de la variable.\
* σ: desviación estándar.\
* z: valor estandarizado.

Esta técnica permite obtener variables con media aproximadamente igual a cero y desviación estándar igual a uno en los datos utilizados para ajustar el escalador.

Se seleccionó la estandarización en lugar de la normalización Min-Max debido a su pertinencia para el algoritmo k-NN y la posterior aplicación del Análisis de Componentes Principales (PCA).

Durante esta etapa se definió el escalador, cuyo ajuste se realizará posteriormente utilizando únicamente los datos de entrenamiento, con la finalidad de evitar la fuga de información.

## **3.3. Transformación de Variables**

**Ingeniería de características**

Con la finalidad de aprovechar la información temporal del dataset y ampliar la cantidad de variables predictoras, se aplicó una técnica de ingeniería de características sobre el atributo Date.

Inicialmente, se convirtió dicho atributo a formato temporal y posteriormente se extrajeron la hora del día, el día de la semana y el mes del año, conservando la referencia temporal UTC.

Estas características permiten representar posibles variaciones en la contaminación atmosférica según diferentes periodos temporales.

**Codificación cíclica**

Las variables temporales presentan un comportamiento periódico. Por ejemplo, las 23:00 y las 00:00 se encuentran separadas por una hora; sin embargo, mediante una representación numérica convencional, su distancia sería de 23 unidades.

Para solucionar este problema, se aplicó una codificación cíclica mediante las funciones trigonométricas seno y coseno, utilizando las siguientes expresiones:

x\_sin \= sen(2πx / T)

x\_cos \= cos(2πx / T)

Donde x representa el valor temporal y T representa la duración del ciclo, siendo 24 para las horas, 7 para los días de la semana y 12 para los meses.

![][image1]

Esta transformación permite conservar la proximidad entre valores correspondientes al inicio y al final de cada ciclo, facilitando el cálculo de distancias realizado por el algoritmo k-NN.

Como resultado, se generaron seis nuevas características:

* Hour\_sin y Hour\_cos: representación del ciclo horario.\
* Day\_sin y Day\_cos: representación del ciclo semanal.\
* Month\_sin y Month\_cos: representación del ciclo mensual.

De esta manera, el dataset pasó de contener 9 a 15 atributos, conservando la cantidad original de instancias.

**Codificación de la variable objetivo**

Se realizó una codificación binaria del atributo Type, asignando el valor 0 a la categoría residencial y el valor 1 a la categoría industrial.

**Selección de variables predictoras**

Se excluyó el atributo City de la matriz predictora, debido a que cada ciudad pertenece exclusivamente a una categoría. Su inclusión podría ocasionar que el modelo memorice la clasificación de las ciudades en lugar de identificar patrones de contaminación.

Asimismo, se excluyó el atributo Date en su formato original, debido a que su información temporal seleccionada ya se encuentra representada mediante las características generadas.

Finalmente, se separó la variable objetivo Type de las variables predictoras.

Como resultado, se obtuvo una matriz X conformada por 52.704 instancias y 12 variables predictoras numéricas, mientras que el vector objetivo y contiene 52.704 elementos.

La disponibilidad de doce variables predictoras permitirá realizar posteriormente experimentos de PCA con diferentes cantidades de componentes principales. No obstante, la utilidad predictiva de las nuevas características deberá comprobarse experimentalmente.

## **3.4. Balanceo de Datos**

Se analizó la distribución de las clases correspondientes a la variable objetivo, obteniendo 26.352 instancias industriales y 26.352 residenciales, representando cada categoría el 50 % del conjunto de datos.

![][image2]*.*

Debido a que ambas categorías presentan exactamente la misma cantidad de registros, no fue necesario aplicar técnicas de balanceo como sobremuestreo, submuestreo o SMOTE.

Por consiguiente, se conservó la distribución original de las clases y la totalidad de las instancias.

Al finalizar el preprocesamiento, se comprobó que las transformaciones realizadas no introdujeron valores faltantes ni infinitos, obteniendo una matriz preparada para la siguiente etapa de la investigación, con la estandarización pendiente de ajuste.

# **4\. Selección del Clasificador**

## **4.1. Elección del Clasificador**

Para la presente investigación se seleccionó el algoritmo k-Nearest Neighbors (k-NN), denominado en español algoritmo de k vecinos más cercanos.

Este algoritmo de aprendizaje supervisado permite clasificar una nueva observación mediante la identificación de las instancias más cercanas del conjunto de entrenamiento, asignándole la categoría predominante entre sus vecinos.

![][image3]

Para determinar la proximidad entre observaciones se utilizará la distancia euclidiana, cuya expresión matemática es:

**d(x, v) \= √\[Σ(xᵢ − vᵢ)²\]**

Donde xᵢ y vᵢ representan los valores de las características correspondientes a dos observaciones.

La configuración inicial del clasificador será de cinco vecinos (k \= 5), distancia euclidiana y votación uniforme.

Se seleccionó inicialmente este valor de k para considerar múltiples observaciones cercanas y reducir la dependencia de un único vecino. Su rendimiento será evaluado posteriormente.

## **4.2. Justificación Académica**

Cover y Hart (1967), en su artículo *Nearest Neighbor Pattern Classification*, establecieron fundamentos teóricos sobre la clasificación mediante vecinos cercanos, demostrando la importancia de las relaciones de proximidad en el reconocimiento de patrones.

Asimismo, Hastie, Tibshirani y Friedman (2009), en el libro *The Elements of Statistical Learning*, describen los métodos de vecinos cercanos como técnicas no paramétricas capaces de representar relaciones complejas sin establecer previamente una función específica entre las variables predictoras y la variable objetivo.

La selección del algoritmo k-NN se fundamenta en que el dataset presenta variables predictoras numéricas, clases equilibradas y posibles relaciones no lineales entre los indicadores de contaminación atmosférica.

Además, su dependencia del cálculo de distancias permite estudiar la influencia de la estandarización y la reducción de dimensionalidad mediante PCA sobre el rendimiento del modelo.

Entre sus principales limitaciones se encuentran la sensibilidad a las escalas, las características irrelevantes y el incremento del costo computacional durante la clasificación.

Por otra parte, Roberts et al. (2017) señalan la importancia de considerar las dependencias espaciales y temporales durante la validación de modelos predictivos. Este aspecto resulta relevante debido a que el dataset contiene registros horarios consecutivos correspondientes a las mismas ciudades.

En consecuencia, se considera que k-NN constituye una alternativa adecuada como clasificador inicial para la investigación, cuya efectividad deberá comprobarse mediante métricas de evaluación y experimentos posteriores.

# 5\. Primera Ejecución del Modelo

## 5.1. Configuración y Entrenamiento del Modelo

Una vez concluido el preprocesamiento, se entrenó el clasificador k-NN mediante Scikit-learn en Google Colab, utilizando las doce variables predictoras: seis indicadores de contaminación atmosférica y seis características temporales. Se mantuvo la configuración inicial de cinco vecinos (k \= 5), distancia euclidiana y votación uniforme.

Se integraron StandardScaler y KNeighborsClassifier mediante Pipeline. El escalador se ajustó exclusivamente con los datos de entrenamiento y se aplicó posteriormente a los datos de prueba, evitando la fuga de información asociada a la estandarización. La primera ejecución utilizó una división aleatoria estratificada 80/20 con semilla 42\.

## 5.2. Confiabilidad del Modelo

Para evaluar el rendimiento se emplearon Accuracy (proporción total de aciertos), Precision (proporción de predicciones industriales correctas), Recall (proporción de registros industriales identificados) y F1-score (media armónica de Precision y Recall). Se consideró la categoría industrial como positiva (1) y la residencial como negativa (0).

Los resultados de la primera ejecución fueron: Accuracy \= 97,09 %; Precision \= 99,13 %; Recall \= 95,01 %; F1-score \= 97,03 %. El modelo clasificó correctamente la mayor parte de los registros evaluados. La precisión superior a la sensibilidad indica que las predicciones industriales fueron generalmente correctas, aunque algunos registros industriales no fueron detectados.

En el reporte por categoría, la clase residencial obtuvo Precision \= 0,9521, Recall \= 0,9917 y F1-score \= 0,9715, con 5.271 registros; la clase industrial obtuvo Precision \= 0,9913, Recall \= 0,9501 y F1-score \= 0,9703, con 5.270 registros.

## 5.3. Matriz de Confusión

La matriz de confusión permite identificar los aciertos y errores por categoría. Las filas representan las clases reales y las columnas las clases predichas, en el orden residencial e industrial.

Matriz de confusión 80/20:![][image4]

Clase real residencial: 5.227 predicciones residenciales (VN) y 44 industriales (FP).

Clase real industrial: 263 predicciones residenciales (FN) y 5.007 industriales (VP).

De las 10.541 observaciones de prueba, se clasificaron correctamente 10.234 y de manera incorrecta 307\. La mayor cantidad de errores corresponde a falsos negativos, lo que evidencia una mayor dificultad para identificar ciertos registros industriales. La posible similitud entre perfiles de contaminación de ambas categorías constituye una hipótesis que requiere análisis adicional.

# 6\. Evaluación a través de Divisiones de Datos

## 6.1. Proporción de Datos para Entrenamiento y Prueba

La primera ejecución utilizó el 80 % de las 52.704 instancias para entrenamiento (42.163 registros) y el 20 % para prueba (10.541 registros). La división estratificada conservó aproximadamente el equilibrio entre categorías. La exactitud obtenida fue del 97,09 %, estableciendo una referencia inicial.

## 6.2. Segunda Ejecución para Investigación

Se realizó una segunda ejecución con una distribución 50/50, utilizando 26.352 instancias para entrenamiento y 26.352 para prueba. Se mantuvieron las doce variables predictoras, k \= 5, la distancia euclidiana, la votación uniforme y la semilla 42\. Se ajustó nuevamente el escalador y el clasificador exclusivamente con el conjunto de entrenamiento de esta división.

Los resultados fueron: Accuracy \= 96,14 %; Precision \= 98,66 %; Recall \= 93,56 %; F1-score \= 96,04 %. La categoría residencial obtuvo Precision \= 0,9387, Recall \= 0,9872 y F1-score \= 0,9624; la industrial obtuvo Precision \= 0,9866, Recall \= 0,9356 y F1-score \= 0,9604. Cada categoría contó con 13.176 registros de prueba.![][image5]

## 6.3. Comparación de las Ejecuciones

La división 80/20 superó a la división 50/50 en las cuatro métricas: 0,95 puntos porcentuales en Accuracy, 0,47 en Precision, 1,45 en Recall y 0,99 en F1-score. La mayor diferencia se observó en la sensibilidad de la clase industrial. Estos resultados sugieren que disponer de más registros de entrenamiento favorece el rendimiento de k-NN, aunque una sola división no es suficiente para establecer la estabilidad del modelo.![][image6]

## 6.4. Evaluación con Múltiples Asignaciones Aleatorias

Se realizaron cien divisiones aleatorias estratificadas por cada proporción (80/20 y 50/50), completando doscientas ejecuciones. Se emplearon semillas comprendidas entre 0 y 99\. En cada repetición se ajustó nuevamente el escalador y el clasificador, se realizaron las predicciones y se calcularon las cuatro métricas de evaluación. Se mantuvieron constantes los hiperparámetros del modelo.

Las cien ejecuciones 80/20 registraron un tiempo total de 202,69 segundos y las cien ejecuciones 50/50 registraron 305,75 segundos. Estos tiempos corresponden al entorno de ejecución utilizado y no constituyen una medida universal del costo computacional.

## 6.5. Mediana de Confiabilidad y Análisis Estadístico

Se calculó la mediana de las métricas de cada grupo de cien ejecuciones, correspondiente al promedio de los valores centrales de las posiciones 50 y 51 tras ordenar los resultados. También se calcularon la media, desviación estándar, mínimo y máximo.

Medianas obtenidas (80/20 y 50/50, respectivamente): Accuracy: 97,31 % y 96,21 %; Precision: 99,23 % y 98,73 %; Recall: 95,35 % y 93,61 %; F1-score: 97,25 % y 96,11 %.

Para la división 80/20, las estadísticas de Accuracy fueron: media 0,9730; mediana 0,9731; desviación estándar 0,0013; mínimo 0,9695; máximo 0,9764. Para la división 50/50 fueron: media 0,9622; mediana 0,9621; desviación estándar 0,0013; mínimo 0,9579; máximo 0,9656.

La mediana de exactitud de la división 80/20 superó a la de 50/50 en 1,10 puntos porcentuales. Ambas distribuciones presentaron una desviación estándar de aproximadamente 0,13 puntos porcentuales, lo que indica una baja variabilidad de la exactitud ante las asignaciones aleatorias realizadas.

## 6.6. Estabilidad e Interpretación de los Resultados

Se generaron en Google Colab un gráfico lineal de las exactitudes de las cien ejecuciones por proporción, con sus respectivas medianas, y un diagrama de caja para comparar la distribución de los resultados. Los intervalos observados de exactitud fueron 96,95 % a 97,64 % para 80/20 y 95,79 % a 96,56 % para 50/50. Los resultados muestran un rendimiento estable dentro del procedimiento de evaluación utilizado y favorecen la división 80/20.

No obstante, las divisiones aleatorias pueden incluir registros de las mismas ciudades y de horas próximas tanto en entrenamiento como en prueba. Conforme a Roberts et al. (2017), estas dependencias espaciales y temporales pueden producir estimaciones optimistas del rendimiento. Por tanto, las métricas obtenidas no garantizan la generalización del modelo a ciudades desconocidas. Se recomienda complementar la evaluación mediante divisiones agrupadas por ciudad y validación temporal.

Los resultados obtenidos constituyen la referencia experimental del modelo con doce variables predictoras, antes de aplicar el Análisis de Componentes Principales (PCA).

Fuente de los resultados: elaboración propia a partir del cuaderno ProyectoIA.ipynb de Google Colab.![][image7]![][image8]

# **7\. Aplicación de Análisis de Componentes Principales (PCA)**

**7.1. Fundamentos de PCA**\
El Análisis de Componentes Principales (Principal Component Analysis, PCA) es una técnica estadística multivariante que transforma las variables originales en componentes principales, obtenidos mediante combinaciones lineales ortogonales y ordenados de acuerdo con la varianza que explican. Según Jolliffe y Cadima (2016), permite reducir la dimensionalidad procurando conservar la mayor cantidad posible de variabilidad.

En esta investigación se aplicó PCA sobre las doce variables predictoras para determinar si era posible reducir la dimensionalidad sin afectar considerablemente el rendimiento del clasificador k-NN. PCA no utiliza las etiquetas de clase para identificar las direcciones de máxima varianza.

**7.2. Fundamentación Matemática**

Se estandarizaron las variables mediante Z-score, de acuerdo con el procedimiento descrito en el apartado 3.2. A partir de la matriz de datos estandarizados y centrados Z, con n observaciones y d \= 12 variables, la matriz de covarianza se expresa como:

C \= ZᵀZ / (n − 1\)

La matriz C tiene dimensión 12 × 12\. Sus valores propios y vectores propios se obtienen resolviendo la siguiente expresión:

Cvᵢ \= λᵢvᵢ

Los vectores propios vᵢ representan las direcciones principales y los valores propios λᵢ indican la varianza explicada por cada componente. Se ordenan de mayor a menor, de modo que el primer componente concentra la mayor varianza posible.

Una formulación equivalente se obtiene mediante la descomposición en valores singulares (SVD) de la matriz centrada:

Z \= UΣVᵀ

U y V contienen los vectores singulares izquierdos y derechos, respectivamente, y Σ contiene los valores singulares σᵢ. Las direcciones principales corresponden a las columnas de V y los valores propios de C se relacionan con los valores singulares mediante:

λᵢ \= σᵢ² / (n − 1\)

La proporción de varianza explicada por el componente i se calcula dividiendo su valor propio entre la suma de todos los valores propios:

VEᵢ \= (λᵢ / Σⱼ λⱼ) × 100

La varianza acumulada se obtiene sumando las proporciones correspondientes a los primeros m componentes. La proyección de los datos se expresa como P \= ZVₘ, donde Vₘ contiene los m vectores propios seleccionados. Si m es menor que d, la representación resultante tiene menos dimensiones.

**7.3. Aplicación de PCA**

Se utilizó la clase PCA de Scikit-learn en Google Colab. Se mantuvo la división estratificada 80/20 con semilla 42 (42.163 registros de entrenamiento y 10.541 de prueba), cinco vecinos, distancia euclidiana y votación uniforme. Se integraron StandardScaler, PCA y KNeighborsClassifier mediante Pipeline.

Tanto la estandarización como PCA se ajustaron exclusivamente con los datos de entrenamiento y se aplicaron posteriormente a los datos de prueba, evitando la fuga de información asociada a estas transformaciones. Se conservaron los mismos datos y parámetros del clasificador en cada ejecución para comparar el efecto de la cantidad de componentes.

**7.4. Análisis de la Varianza Explicada**

Inicialmente, se calcularon los valores propios y los porcentajes de varianza explicada de los doce componentes principales.

| Componente | Valor propio | Varianza explicada (%) | Varianza acumulada (%) |
| :---- | :---: | :---: | :---: |
| PC1 | 4,0797 | 33,9963 | 33,9963 |
| PC2 | 1,3691 | 11,4085 | 45,4048 |
| PC3 | 1,0287 | 8,5726 | 53,9774 |
| PC4 | 1,0077 | 8,3975 | 62,3749 |
| PC5 | 0,9980 | 8,3162 | 70,6911 |
| PC6 | 0,9962 | 8,3017 | 78,9928 |
| PC7 | 0,9810 | 8,1746 | 87,1674 |
| PC8 | 0,7438 | 6,1978 | 93,3651 |
| PC9 | 0,3480 | 2,8998 | 96,2650 |
| PC10 | 0,2168 | 1,8063 | 98,0712 |
| PC11 | 0,1799 | 1,4988 | 99,5700 |
| PC12 | 0,0516 | 0,4300 | 100,0000 |

*Fuente: elaboración propia a partir de los resultados del notebook.*

El primer componente explica el 34,00 % de la varianza total; los tres primeros conservan el 53,98 %. Con ocho componentes se supera el 90 % (93,37 %) y con nueve se supera el 95 % (96,27 %). La mayor contribución individual se concentra en PC1; los últimos cuatro componentes aportan una proporción menor de la varianza.

![][image9]

*Varianza explicada acumulada de los componentes principales. Fuente: elaboración propia, Google Colab.*

Conservar una elevada proporción de varianza no garantiza una exactitud equivalente, puesto que PCA no considera la variable objetivo. Por ello, fue necesario evaluar el rendimiento del clasificador con diferentes cantidades de componentes.

**7.5. Optimización de Componentes Principales**

# Se realizaron cinco ejecuciones con 12, 10, 9, 5 y 3 componentes principales, manteniendo las mismas condiciones experimentales. Se calcularon Accuracy, Precision, Recall y F1-score, considerando la categoría industrial como positiva.

| Componentes | Varianza (%) | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) |
| :---- | :---: | :---: | :---: | :---: | :---: |
| Sin PCA | 100,00 | 97,09 | 99,13 | 95,01 | 97,03 |
| 12 | 100,00 | 97,09 | 99,13 | 95,01 | 97,03 |
| 10 | 98,07 | 95,95 | 98,07 | 93,74 | 95,86 |
| 9 | 96,27 | 94,66 | 97,31 | 91,86 | 94,50 |
| 5 | 70,69 | 93,49 | 95,75 | 91,02 | 93,33 |
| 3 | 53,98 | 89,81 | 91,71 | 87,53 | 89,57 |

# *Fuente: elaboración propia a partir de los resultados del notebook.*

# Adicionalmente, se calculó el porcentaje de reducción dimensional mediante la expresión RD \= \[(D − m) / D\] × 100, donde D representa la cantidad original de variables predictoras (12) y m la cantidad de componentes conservados. La pérdida de Accuracy se calculó como la diferencia respecto al modelo original, expresada en puntos porcentuales (pp).

| Componentes | Reducción dimensional (%) | Pérdida de Accuracy (pp) |
| :---- | :---: | :---: |
| 12 | 0,00 | 0,00 |
| 10 | 16,67 | 1,14 |
| 9 | 25,00 | 2,43 |
| 5 | 58,33 | 3,60 |
| 3 | 75,00 | 7,28 |

# Fuente: elaboración propia a partir de los resultados del notebook.

# ![][image10]

Comparación de las métricas de evaluación de k-NN con y sin PCA. Fuente: elaboración propia, Google Colab.

## **7.6. Análisis Comparativo e Interpretación de los Resultados**

Al conservar los doce componentes se obtuvo un Accuracy del 97,09 %, equivalente al modelo original. Esto se explica porque PCA sin blanqueamiento, al conservar todas las direcciones, realiza una transformación ortogonal que mantiene las distancias euclidianas entre las observaciones. En este caso no existe reducción dimensional.

Con diez componentes se conservó el 98,07 % de la varianza y se obtuvo un Accuracy del 95,95 %, con una reducción dimensional del 16,67 % y una pérdida de 1,14 puntos porcentuales. Con nueve componentes se conservó el 96,27 % de la varianza, pero la exactitud disminuyó a 94,66 %.

Con cinco componentes se consiguió reducir la dimensionalidad en un 58,33 %, manteniendo un Accuracy del 93,49 %. Con tres componentes se alcanzó una reducción del 75 %, aunque la exactitud descendió a 89,81 %. La disminución de la varianza y del rendimiento no fue proporcional: con cinco componentes se descartó el 29,31 % de la varianza, pero la exactitud disminuyó 3,60 puntos porcentuales.

# **![][image11]**

# Relación entre varianza conservada y Accuracy. Fuente: elaboración propia, Google Colab.

# Las cuatro métricas disminuyeron al reducir el número de componentes. Entre las configuraciones analizadas, el modelo sin reducción dimensional presentó la mayor exactitud. Diez componentes constituyen una alternativa conservadora, mientras que cinco ofrecen una reducción considerable con una pérdida moderada de rendimiento. Dado que solo se dispone de doce variables predictoras, no se identificó una necesidad clara de reducir las dimensiones para maximizar la exactitud. No se midió el tiempo de predicción en estos experimentos, por lo que no se puede afirmar una mejora computacional.

# La comparación es exploratoria y se limita a la división 80/20 utilizada. La selección definitiva de una cantidad óptima de componentes requeriría una validación adicional en los datos de entrenamiento, y los resultados no garantizan la generalización a ciudades desconocidas.

# **8\. Aprendizaje No Supervisado**

## **8.1. Fundamentos del Aprendizaje No Supervisado**

El aprendizaje no supervisado permite identificar patrones y estructuras inherentes a un conjunto de datos sin utilizar etiquetas durante el entrenamiento. A diferencia de k-NN, que aprende a partir de categorías conocidas, el agrupamiento busca identificar observaciones similares mediante sus características.

En esta investigación se analizó si los registros de contaminación atmosférica y sus características temporales forman agrupaciones naturales sin conocer previamente si corresponden a ciudades industriales o residenciales. El análisis complementa la clasificación supervisada y permite explorar la relación entre las agrupaciones y las categorías originales.

## **8.2. Selección y Fundamentación del Algoritmo K-means**

Se seleccionó K-means (k-medias), debido a que las variables predictoras son numéricas y pueden compararse mediante distancias euclidianas después de la estandarización. El método alterna la asignación de observaciones al centroide más cercano y la actualización de los centroides mediante el promedio de las observaciones asignadas, hasta alcanzar un criterio de convergencia (Lloyd, 1982).

La función objetivo de K-means consiste en minimizar la suma de las distancias cuadráticas de las observaciones a los centroides de sus clusters, denominada inercia:

**J \= Σⱼ Σₓ∈Cⱼ ‖x − μⱼ‖²**

Donde j recorre los k clusters, Cⱼ representa las observaciones del grupo j y μⱼ su centroide, calculado como el promedio de dichas observaciones. K-means requiere definir previamente el número de clusters y es sensible a los valores extremos, a la escala de los atributos y a agrupaciones de formas o densidades irregulares.

## **8.3. Aplicación del Algoritmo**

Se utilizó la clase KMeans de Scikit-learn con las 52.704 instancias y las doce variables predictoras, excluyendo los atributos Type y City. Se ajustó StandardScaler sobre la matriz X completa, puesto que el objetivo fue realizar un análisis exploratorio del dataset y no medir la capacidad predictiva sobre observaciones desconocidas.

| Parámetro | Configuración |
| :---- | :---: |
| Registros | 52.704 |
| Variables predictoras | 12 |
| Clusters evaluados | 2, 3, 4, 5, 6 y 7 |
| Inicialización | K-means++ (valor predeterminado) |
| Número de inicializaciones | 10 |
| Semilla aleatoria | 42 |
| Estandarización | Z-score |
| Variable objetivo | Excluida del entrenamiento |

*Fuente: elaboración propia a partir de los resultados del notebook ProyectoIA (2).ipynb.*

Se evaluaron seis cantidades de clusters sin asumir previamente que las dos categorías originales necesariamente correspondían a dos agrupaciones naturales. Se mantuvieron constantes los demás parámetros.

## **8.4. Determinación de la Cantidad de Clusters**

Se emplearon el método del codo y el coeficiente de silueta. El primero analiza la disminución de la inercia al aumentar la cantidad de grupos, buscando un cambio en la pendiente a partir del cual las reducciones adicionales son menos considerables. La inercia por sí sola no permite seleccionar el número de clusters, dado que generalmente disminuye al incrementar k.

Rousseeuw (1987) propuso el coeficiente de silueta para evaluar la cohesión interna y la separación entre grupos. La silueta de una observación i se expresa mediante:

**s(i) \= \[b(i) − a(i)\] / máx\[a(i), b(i)\]**

Donde a(i) es la distancia promedio a las demás observaciones de su cluster y b(i) es la menor distancia promedio a las observaciones de otro cluster. El coeficiente promedio toma valores entre −1 y 1; valores próximos a 1 indican mayor separación, próximos a cero indican superposición o separación limitada, y los negativos sugieren asignaciones poco adecuadas.

Debido al costo del cálculo de distancias, se estimó la silueta sobre una muestra aleatoria reproducible de 3.000 registros con semilla 42\. El entrenamiento de K-means se realizó sobre la totalidad de las observaciones.

| Cantidad de clusters | Inercia | Coeficiente de silueta |
| :---- | :---: | :---: |
| 2 | 493228,5935 | 0,3345 |
| 3 | 450496,1219 | 0,1161 |
| 4 | 411860,4037 | 0,1191 |
| 5 | 379696,1079 | 0,1276 |
| 6 | 358293,7775 | 0,1157 |
| 7 | 343822,2792 | 0,1243 |

Fuente: elaboración propia a partir de los resultados del notebook.

![][image12]

# Método del codo para las seis configuraciones evaluadas. Fuente: elaboración propia, Google Colab.

# La inercia disminuyó progresivamente, sin evidenciar un codo claramente definido. La silueta permitió establecer un criterio cuantitativo de selección: la configuración de dos clusters obtuvo el mayor coeficiente (0,3345), frente a valores comprendidos entre 0,1157 y 0,1276 para las demás configuraciones.

# **![][image13]**

Coeficiente de silueta según la cantidad de clusters. Fuente: elaboración propia, Google Colab.

Por consiguiente, se seleccionaron dos clusters y se entrenó nuevamente K-means con la misma semilla y diez inicializaciones. La inercia final fue 493.228,5935. La silueta de 0,3345 indica una estructura de agrupamiento limitada, no una separación perfecta. La selección se refiere únicamente a los valores de k evaluados y al criterio utilizado.

## **8.5. Visualización y Caracterización de los Clusters**

La distribución de registros mostró que los grupos no tienen tamaños equivalentes, a pesar de que las categorías originales del dataset se encuentran balanceadas.

| Cluster | Cantidad | Porcentaje (%) |
| :---- | :---: | :---: |
| 0 | 8.101 | 15,37 |
| 1 | 44.603 | 84,63 |
| Total | 52.704 | 100,00 |

Fuente: elaboración propia a partir de los resultados del notebook.

![][image14]

# Distribución de registros por cluster. Fuente: elaboración propia, Google Colab.

# El cluster 1 concentra la mayoría de las observaciones, mientras que el cluster 0 representa un subconjunto menor con características diferenciadas. K-means no impone un número equivalente de registros por grupo.

# Para visualizar los resultados se aplicó PCA con dos componentes principales sobre la matriz estandarizada y se proyectaron los centroides del modelo. El agrupamiento se realizó en las doce dimensiones originales; la representación bidimensional conserva el 45,49 % de la varianza total, por lo que no refleja toda la estructura del espacio de características.

# **![][image15]**

# Visualización bidimensional de los clusters y sus centroides mediante PCA. Fuente: elaboración propia, Google Colab.

# Se calcularon los valores promedio de los seis indicadores de contaminación atmosférica para interpretar las características de cada grupo.

| Cluster | CO | NO2 | SO2 | O3 | PM2.5 | PM10 |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 1.642,35 | 67,91 | 76,98 | 22,93 | 112,48 | 159,58 |
| 1 | 302,01 | 22,66 | 12,47 | 58,96 | 18,48 | 30,86 |

# Fuente: elaboración propia a partir de los resultados del notebook ProyectoIA (2).ipynb.

# El cluster 0 presenta mayores concentraciones promedio de CO, NO2, SO2, PM2.5 y PM10, mientras que el cluster 1 presenta un promedio superior de O3. El primer grupo se caracteriza por un perfil relativo de mayor concentración de cinco contaminantes y el segundo por menores concentraciones de estos indicadores y mayor ozono.

# **![][image16]**

# Perfil estandarizado de contaminantes por cluster. Fuente: elaboración propia, Google Colab.

# Los valores estandarizados permiten comparar los promedios respecto a la media general de cada contaminante. No se asignaron categorías ambientales como contaminación peligrosa o saludable, puesto que no se confirmaron las unidades de todos los indicadores ni los umbrales de referencia correspondientes.

## **8.6. Evaluación Externa del Agrupamiento**

Una vez concluido el entrenamiento y seleccionada la cantidad de clusters, se utilizó la variable Type exclusivamente como referencia externa. La tabla de contingencia permite comparar la composición de los grupos con las categorías del dataset.

| Cluster | Industrial | Residencial | Total |
| :---- | :---: | :---: | :---: |
| 0 | 8.101 | 0 | 8.101 |
| 1 | 18.251 | 26.352 | 44.603 |
| Total | 26.352 | 26.352 | 52.704 |

Fuente: elaboración propia a partir de los resultados del notebook..

| Cluster | Industrial (%) | Residencial (%) |
| :---- | :---: | :---: |
| 0 | 100,00 | 0,00 |
| 1 | 40,92 | 59,08 |

Fuente: elaboración propia a partir de los resultados del notebook.

![][image17]

# Composición porcentual de los clusters según la categoría original. Fuente: elaboración propia, Google Colab.

# El cluster 0 está conformado exclusivamente por registros industriales. Sin embargo, representa solo el 30,74 % del total de registros industriales (8.101 de 26.352). Los 18.251 registros industriales restantes se agrupan junto a todos los registros residenciales en el cluster 1\. Por tanto, el agrupamiento permite identificar un subconjunto industrial particular, pero no reproduce la separación binaria de las categorías originales.

# Se utilizó el índice Rand ajustado (Adjusted Rand Index, ARI), propuesto por Hubert y Arabie (1985), para comparar ambas particiones considerando la coincidencia esperada por azar:

# ARI \= \[RI − E(RI)\] / \[máx(RI) − E(RI)\]

# Un valor igual a 1 indica coincidencia perfecta entre particiones; valores cercanos a cero representan una coincidencia próxima a la esperada por azar y valores negativos indican una coincidencia inferior a dicha referencia. El ARI obtenido fue 0,0945, lo cual evidencia una baja correspondencia global entre los clusters y las categorías industriales y residenciales.

# La utilización posterior de las etiquetas no modifica la naturaleza no supervisada del análisis, puesto que no intervinieron en el entrenamiento ni en la elección de k.

## **8.7. Análisis e Interpretación de los Resultados**

# La configuración seleccionada de K-means identificó dos grupos, con inercia de 493.228,5935 y coeficiente de silueta de 0,3345. A pesar de coincidir en número con las dos categorías originales, los grupos presentan tamaños desiguales y una baja correspondencia con las etiquetas (ARI \= 0,0945).

# El cluster 0 identifica un perfil atmosférico específico, compuesto exclusivamente por registros industriales y caracterizado por mayores promedios de cinco contaminantes. El cluster 1 agrupa la totalidad de las observaciones residenciales y una proporción considerable de registros industriales. Esto sugiere que las características atmosféricas y temporales de ambas categorías pueden compartir patrones, mientras que algunos registros industriales presentan perfiles más diferenciados.

# El Accuracy del 97,09 % obtenido mediante k-NN y el bajo ARI de K-means no constituyen resultados contradictorios. El primero utiliza etiquetas conocidas para establecer relaciones de proximidad local y clasificar nuevas observaciones; el segundo intenta minimizar las distancias a centroides sin conocer dichas etiquetas. Asimismo, las seis características temporales pueden influir en la formación de los grupos, por lo que no corresponde atribuir los agrupamientos exclusivamente a los contaminantes.

# En consecuencia, el aprendizaje no supervisado permitió identificar perfiles relativos de contaminación y evidenciar que las agrupaciones naturales no reproducen plenamente las etiquetas del dataset. Estos resultados son exploratorios y no demuestran una relación causal entre las actividades industriales y las concentraciones observadas ni garantizan la generalización a otras ciudades.

#

# **Referencias Bibliográficas**

Cover, T. M., & Hart, P. E. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory, 13*(1), 21–27. [https\://doi.org/10.1109/TIT.1967.1053964](https://doi.org/10.1109/TIT.1967.1053964)

Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2.ª ed.). Springer. ISBN: 978-0-387-84858-7. [https\://doi.org/10.1007/978-0-387-84858-7](https://doi.org/10.1007/978-0-387-84858-7)

Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929. [https\://doi.org/10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881)

Scikit-learn. (s. f.). *Time-related feature engineering*. [https\://scikit-learn.org/stable/auto\_examples/applications/plot\_cyclical\_feature\_engineering.html](https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html)

youssefelebiary. (s. f.). *Industrial-Residential Air Quality Classification* \[Conjunto de datos\]. Kaggle. [https\://www\.kaggle.com/datasets/youssefelebiary/industrial-residential-air-quality-classification](https://www.kaggle.com/datasets/youssefelebiary/industrial-residential-air-quality-classification)

Jolliffe, I. T., & Cadima, J. (2016). Principal component analysis: A review and recent developments. Philosophical Transactions of the Royal Society A, 374(2065), 20150202\. [https\://doi.org/10.1098/rsta.2015.0202](https://doi.org/10.1098/rsta.2015.0202)

Lloyd, S. (1982). Least squares quantization in PCM. IEEE Transactions on Information Theory, 28(2), 129–137. [https\://doi.org/10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489)

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics, 20, 53–65. [https\://doi.org/10.1016/0377-0427(87)90125-7](https://doi.org/10.1016/0377-0427\(87\)90125-7)

Hubert, L., & Arabie, P. (1985). Comparing partitions. Journal of Classification, 2, 193–218. [https\://doi.org/10.1007/BF01908075](https://doi.org/10.1007/BF01908075)

[image1]: ../03_Resultados/Figuras/figura_01.png

[image2]: ../03_Resultados/Figuras/figura_02.png

[image3]: ../03_Resultados/Figuras/figura_03.png

[image4]: ../03_Resultados/Figuras/figura_04.png

[image5]: ../03_Resultados/Figuras/figura_05.png

[image6]: ../03_Resultados/Figuras/figura_06.png

[image7]: ../03_Resultados/Figuras/figura_07.png

[image8]: ../03_Resultados/Figuras/figura_08.png

[image9]: ../03_Resultados/Figuras/figura_09.png

[image10]: ../03_Resultados/Figuras/figura_10.png

[image11]: ../03_Resultados/Figuras/figura_11.png

[image12]: ../03_Resultados/Figuras/figura_12.png

[image13]: ../03_Resultados/Figuras/figura_13.png

[image14]: ../03_Resultados/Figuras/figura_14.png

[image15]: ../03_Resultados/Figuras/figura_15.png

[image16]: ../03_Resultados/Figuras/figura_16.png

[image17]: ../03_Resultados/Figuras/figura_17.png