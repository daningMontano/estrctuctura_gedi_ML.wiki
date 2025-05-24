# Modelo de predicción de estratos forestales mediante imágenes satelitales y ML

Por: Daning Montaño


Modulo: Herramientas para inteligencia artificial

## 1.Introducción

El monitoreo de la vegetación es vital para comprender y manejar los servicios ecosistémicos, ya que la complejidad estructural del dosel regula procesos ecológicos claves, como el ciclo del carbono, la biodiversidad y la productividad primaria (Walter, Stovall, & Atkins, 2021). Las métricas avanzadas derivadas del lidar, como la entropía del dosel propuesta para la medición cuantitativa de la complejidad estructural a partir de nubes de puntos multiplataforma (Liu et al., 2022), también se han comprobado ser capaces de capturar las variaciones verticales en la diversidad de especies (Liu et al., 2022).

La misión Global Ecosystem Dynamics Investigation (GEDI) ofrece muestreos lidar de forma de onda completa, generando métricas de cobertura de dosel, índice de área foliar (PAI) y FHD con una huella de ~25 m (Tang & Armston, 2019). Estas variables han sido extrapoladas espacialmente fusionando GEDI con datos multisensor (Sentinel-1/2) en entornos de cómputo en la nube, logrando mapas de alta resolución del Chaco Paraguayo con valores medianos de R² de 64.0 % para altura de dosel y 61.4 % para cobertura total usando bosques aleatorios (Kacic, Hirner, & Da Ponte, 2021) 

Para escalar las métricas de GEDI a grandes áreas, el aprendizaje automático se ha convertido en la herramienta principal. Modelos de regresión de bosque aleatorio han permitido integrar grandes series temporales de imágenes satelitales para predecir variables estructurales de forma eficiente (Kacic et al., 2021), y enfoques de armonización con LVIS han alcanzado R² de 0.72 en diversidad de altura de follaje (Diaz-Kloch & Murray, 2024). Además, la combinación de GEDI, Sentinel-1/2 y datos de campo mediante aprendizaje automático ha mejorado la estimación de biomasa aérea en ecosistemas áridos y semiáridos (Hernández-Martínez et al., 2025).

## 2.Marco teórico de librerías usadas

En el flujo de trabajo se emplean librerías clave de Python para el procesamiento de datos, el entrenamiento del modelo y la construcción de la interfaz. A continuación se describen las principales:

- Pandas: Proporciona la estructura DataFrame para la manipulación eficiente de tablas, carga de CSVs, filtrado y agregación de datos satelitales y LiDAR (McKinney, 2010).

- NumPy: Base para el cálculo numérico en Python, facilita el manejo de arreglos multidimensionales y operaciones algebraicas necesarias en el preprocesamiento de matrices de píxeles (Harris et al., 2020).

- scikit-learn: Biblioteca de machine learning que implementa algoritmos de regresión y clasificación —entre ellos el Random Forest usado en este estudio, así como utilidades de validación cruzada y métricas de desempeño (Pedregosa et al., 2011).

- MLflow: Plataforma para gestionar el ciclo de vida del aprendizaje automático: registro de experimentos, versionado de modelos y almacenamiento de métricas e hiperparámetros (Chen et al., 2020).

- Rasterio: Especializada en lectura y escritura de rásteres geoespaciales (GeoTIFF); permite extraer bandas, metadatos de georreferenciación y escribir mapas de predicción (Gillies & Smith, 2013).

- Streamlit: Framework ligero para desplegar aplicaciones web interactivas en Python sin necesidad de HTML/CSS; se usa para construir la interfaz de carga de datos, ejecución del modelo y visualización de resultados (Streamlit Inc., 2020).

- folium: Genera mapas interactivos basados en Leaflet.js; en conjunto con Streamlit permite superponer las predicciones sobre mapas base de forma dinámica (Ko, 2018).

- Matplotlib: Paquete para la generación de gráficos estáticos (diagramas de dispersión, mapas de calor de correlación) durante el análisis exploratorio (Hunter, 2007).

- Seaborn: Extiende Matplotlib para crear visualizaciones estadísticas de forma más sencilla y estéticamente agradable, como heatmaps de correlación Spearman (Waskom, 2021).

## 3.Descripción del dataset utilizado

Para entender cómo está organizado el bosque en altura, se descargaron las “huellas” de GEDI, un sensor láser que mide directamente la altura y densidad de las hojas a lo largo de pequeños trazos de ~25 m (Tang & Armston, 2019). En lugar de hablar de “métricas complejas”, podemos pensar que cada huella nos cuenta cuántas hojas hay a diferentes alturas del dosel. De ese modo, obtenemos un perfil vertical que resume la composición y estructura de los bosques, información crítica para conocer la biodiversidad y la salud del bosque (Hirschmugl, Lippl, & Sobe, 2023).

Empleando los centroides de las huellas GEDI, se extrajeron valores de reflectancia de bandas ópticas de Sentinel-2, retrodispersión de radar de Sentinel-1 y parámetros de polarimetría de PALSAR-2. Este procedimiento sigue enfoques de fusión multisensor demostrados para modelar características estructurales de la vegetación a partir de datos GEDI (Kacic, Hirner, & Da Ponte, 2021).

## 4. Pasos realizados

### 4.1.Análisis exploratorio (EDA)

Para garantizar la calidad y coherencia del dataset, se realizó un análisis exploratorio en el que se:

- Generaron estadísticas descriptivas (medias, rangos, desviaciones) de cada variable para detectar valores faltantes o atípicos.

- Calculó la matriz de correlaciones mediante el coeficiente de Spearman, identificando predictores con fuerte relación no lineal con la diversidad de estratos.

- Visualizaron distribuciones y posibles outliers mediante boxplots y gráficos de dispersión geoespaciales, asegurando que las tendencias observadas respondieran a patrones reales y no a errores de medición (Kacic et al., 2021).

### 4.2.Entrenamiento y selección de modelos de aprendizaje automático

La construcción del modelo se enfocó en maximizar la capacidad predictiva de la diversidad de estratos a partir de las variables satelitales, pero al mismo tiempo minimizar la complejidad para facilitar su interpretación y aplicación. Para ello, se siguió este flujo:

- Se separó el conjunto completo en entrenamiento (80 %) y validación (20 %) de forma estratificada, asegurando que la distribución de la diversidad de estratos estuviera representada en ambas particiones.

- Se entrenó un bosque aleatorio utilizando todos los predictores satelitales. Este modelo “completo” sirvió como referencia de rendimiento máximo alcanzable. Se empleó validación cruzada de 5 pliegues en el conjunto de entrenamiento para evaluar estabilidad y ajustar parámetros como el número de árboles y la profundidad máxima, basándose en la minimización del error cuadrático medio promedio (RMSE).

- A partir del modelo completo se extrajeron las importancias de cada predictor. Variables con importancias por debajo del percentil 50 % fueron descartadas en un segundo modelo, reduciendo así el conjunto de predictores a aquellos con mayor contribución al ajuste.

- Con el subconjunto de variables seleccionadas, se reentrenó el bosque aleatorio ajustando nuevamente los hiperparámetros dentro de rangos más acotados, y validando de nuevo con cinco pliegues. 

- El modelo optimizado se evaluó sobre el conjunto de validación independiente, calculando R², RMSE y MAE. Además, se analizó la dispersión de errores para asegurarse de que el modelo no estuviera sesgado hacia cierto rango de valores de diversidad de estratos. Este proceso garantizó un balance entre parsimony y precisión, siguiendo buenas prácticas descritas en aplicaciones a biomasa y diversidad estructural (Hernández-Martínez et al., 2025).

### 4.3. Desarrollo de la aplicación en Streamlit

Con el modelo final en mano, se desarrolló una aplicación web sencilla para que cualquier usuario —incluso sin conocimientos de programación— pueda aplicar el flujo completo. La metodología de implementación incluyó:

- Página de carga de datos: permite subir archivos GeoTIFF o CSV con las bandas satelitales ya extraídas.

- Página de parámetros: ofrece opciones para seleccionar el modelo (completo u optimizado) y ajustar umbrales de predicción si fuera necesario.

- Cada vez que se suben datos, la app ejecuta automáticamente el preprocesamiento: georreferenciación, alineación de columnas y escalado de variables. Se implementó un sistema de almacenamiento en caché para evitar recálculos innecesarios al cargar los mismos datos varias veces.

- Una vez preprocesados los datos, la app llama al modelo optimizado para generar predicciones de diversidad de estratos. Los resultados se muestran sobre un mapa interactivo, utilizando capas de calor que permiten identificar zonas con mayor o menor complejidad estructural. Esta visualización facilita la interpretación espacial de los resultados.

- Se incluyó un botón de descarga que exporta las predicciones en formatos CSV o GeoTIFF, manteniendo la georreferenciación original. Todo el código fuente, junto con instrucciones detalladas de instalación y uso, se publicó en el repositorio de GitHub, permitiendo a otros investigadores clonar y extender la aplicación fácilmente (Kacic, Hirner, & Da Ponte, 2021).

### 4.4. Diagrama de flujo

![ChatGPT Image 23 may 2025, 18_14_52](https://github.com/user-attachments/assets/bdd02cb6-658f-4327-aeef-d931210aac86)


## 5.Descripción de los resultados

### 5.1. Análisis exploratorio

El análisis de correlación muestra que no hay variables con una fuerte correlación positiva o negativa con las variables objetivo (N_efectivo_estratos). Con las variables que muestra una mayor correlación positiva son latitud y longitud, ambas con 0.35. Se muestra una mayor correlación negativa con la banda B11 y B12, con -0.39 y -0.41 respectivamente, estas últimas variables provenientes del satélite Sentinel 2. 

![corplot](https://github.com/user-attachments/assets/ed3ec0ae-4cea-4462-93bb-629194c7c36c)

En cuanto a la dispersión observamos que las variables anteriormente mencionadas con las que mantienen una notoria relación no lineal con la variable objetivo N_efectivo_estratos. También se observa que en ciertas variables hay valores atípicos, los cuales derivan por errores de obtención de información del satélite, los cuales fueron removidos mediante filtros y con previa consulta técnica. 

![dispersion1](https://github.com/user-attachments/assets/0954ebc3-30dd-47fb-a4d2-8e55af9619ca)

Una vez se elimino los valores detectados como atípicos/errores del sensor, se procedió a mostrar nuevamente el gráfico de dispersión. El cual claramente mejoró en algunas variables, pero las tendencias se mantienen. 

![dispersion2](https://github.com/user-attachments/assets/9c18aabe-4785-4de6-9efd-62a10a5439bc)

### 5.2. Rendimiento del modelo

El modelo Random Forest usando la base de datos filtrada y todas las variables tuvo el siguiente rendimiento. 


- R²   :    0.505   
- RMSE :    1.049   
- MAPE :    10.69 %     
- KGE  :    0.573       

El modelo explica el 50.5 % de la variabilidad observada (R²=0.505) con un error medio de 1.049 unidades (RMSE), mientras que sus predicciones se desvían en promedio un 10.69 % respecto al valor real (MAPE). Su eficiencia global, evaluada mediante el índice Kling–Gupta (KGE=0.573), indica una correlación sólida y un sesgo controlado, reflejando un desempeño moderado–bueno. Además se obtuvo la importancia de cada variable dentro del modelo 

![image](https://github.com/user-attachments/assets/c7dd8110-658a-47da-9f17-005c55fd8677)

Donde se se observa que las variables que mas aportan al modelo son B12, B11, lat, lon y GCI. Las cuales fueron usadas para volver a entrenar el modelo y donde se obtuvo las siguientes métricas. 

Al observar los valores predichos vs. observados se aprecia que la nube de puntos se agrupa alrededor de la línea identidad, lo que evidencia una capacidad predictiva razonable. Sin embargo, la línea de regresión presenta una pendiente menor que 1 y queda sistemáticamente por debajo de la diagonal, indicando que el modelo tiende a subestimar los valores más altos y sobreestimar los más bajos. La mayor concentración de puntos en la zona intermedia refleja que las predicciones son más coherentes en ese rango, mientras que en los extremos la dispersión crece. En conjunto, el modelo captura la tendencia general pero exhibe un sesgo de regresión hacia la media.

![image](https://github.com/user-attachments/assets/538f2553-ec0d-4d77-8acc-9a7dd0dcdb7a)

A continuación se muestra los resultados en las métricas de desempeño del segundo modelo Random forest entrenado con las variables seleccionadas. 

- R²   :    0.498       
- RMSE :    1.057       
- MAPE :    10.61 %     
- KGE  :    0.599       


El segundo modelo, que utiliza un subconjunto de variables, explica el 49.8 % de la variabilidad observada (R²=0.498) frente al 50.5 % del modelo completo, con un ligero incremento en el error medio (RMSE de 1.057 versus 1.049 unidades). A pesar de emplear menos predictores, el desvío porcentual medio disminuye marginalmente (MAPE de 10.61 % frente a 10.69 %), y la eficiencia global mejora (KGE de 0.599 frente a 0.573), lo que indica que, aunque sacrifica una fracción mínima de capacidad explicativa, ofrece un balance más favorable entre correlación y sesgo con un menor número de variables, lo que hace menos complejo el modelo.

Los predichos se agrupan aún más cerca de la línea identidad, evidenciando una correspondencia general mejorada. La recta de regresión, con pendiente más próxima a 1, indica que el sesgo de subestimar valores altos y sobreestimar los bajos se reduce. La concentración de puntos en el rango medio sigue siendo alta, lo que asegura coherencia en esas predicciones. Aunque persiste cierta dispersión en los extremos, el desempeño global muestra un ajuste más equilibrado.

![image](https://github.com/user-attachments/assets/9d922d20-6f2d-484a-b78e-5b4565cef50b)


## 6.Conclusión


El estudio demuestra que la integración de datos lidar de GEDI con variables multisensor (Sentinel-1, Sentinel-2 y PALSAR-2) permite capturar de manera robusta la complejidad vertical del dosel y su relación con indicadores clave de biodiversidad y ciclo de carbono. El análisis exploratorio reveló que las variables seleccionadas aportan información complementaria, mientras que el uso de modelos de Random Forest, tanto en su versión completa como optimizada, mostró un desempeño predictivo aceptable, con un balance favorable entre parsimonia y precisión. La ligera reducción en la capacidad explicativa al aplicar selección de variables se vio compensada por una mejora en la eficiencia global del modelo (KGE), lo que confirma que un conjunto más reducido pero informativo de predictores puede ser suficiente para obtener estimaciones confiables.

La implementación de la aplicación en Streamlit cierra el ciclo de investigación al proporcionar una herramienta accesible para usuarios no especializados: permite cargar fácilmente capas satelitales, ejecutar el modelo entrenado y visualizar y descargar los resultados georreferenciados. Este componente interactivo no solo facilita la reproducibilidad, sino que también sienta las bases para futuras extensiones, como la incorporación de validación espacial avanzada o la exploración de otros algoritmos de ensamblado. En conjunto, la metodología propuesta ofrece un flujo de trabajo modular y escalable para el monitoreo de la estructura del dosel en diferentes ecosistemas forestales.

## 7.Referencias 


Chen, A., Chow, E., Davidson, A., D’Cunha, A., Ghodsi, A., Hong, S. A., … Zham, R. (2020). Developments in MLflow: A system to accelerate the machine learning lifecycle. ACM.

Diaz-Kloch, N., & Murray, D. L. (2024). Harmonizing GEDI and LVIS data for accurate and large-scale mapping of foliage height diversity. Canadian Journal of Remote Sensing, 50(1), 2341762. https://doi.org/10.1080/07038992.2024.2341762

Gillies, S., & Smith, A. (2013). Rasterio: Geospatial raster I/O and warping library for Python [Software]. https://github.com/mapbox/rasterio

Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., … Oliphant, T. E. (2020). Array programming with NumPy. Nature, 585(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2

Hernández-Martínez, L. A., Dupuy-Rada, J. M., Medel-Narváez, A., Portillo-Quintero, C., & Hernández-Stefanoni, J. L. (2025). Improving aboveground biomass density mapping of arid and semi-arid vegetation by combining GEDI LiDAR, Sentinel-1/2 imagery and field data. Science of Remote Sensing, 11, 100204. https://doi.org/10.1016/j.srs.2025.100204

Hirschmugl, M., Lippl, F., & Sobe, C. (2023). Assessing the vertical structure of forests using airborne and spaceborne LiDAR data in the Austrian Alps. Remote Sensing, 15(3), 664. https://doi.org/10.3390/rs15030664

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. Computing in Science & Engineering, 9(3), 90–95. https://doi.org/10.1109/MCSE.2007.55

Kacic, P., Hirner, A., & Da Ponte, E. F. (2021). Fusing Sentinel-1 and -2 to model GEDI-derived vegetation structure characteristics in GEE for the Paraguayan Chaco. Remote Sensing, 13, 5105. https://doi.org/10.3390/rs13245105

Ko, J. (2018). folium: Python data. Leaflet.js maps for Python [Software]. https://github.com/python-visualization/folium

Liu, X., Ma, Q., Wu, X., Hu, T., Liu, Z., Liu, L., Guo, Q., & Su, Y. (2022). A novel entropy-based method to quantify forest canopy structural complexity from multiplatform LiDAR point clouds. Remote Sensing of Environment, 282, 113280. https://doi.org/10.1016/j.rse.2022.113280

McKinney, W. (2010). Data structures for statistical computing in Python. In S. van der Walt & J. Millman (Eds.), Proceedings of the 9th Python in Science Conference (pp. 51–56).

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.

Streamlit Inc. (2020). Streamlit documentation [Software]. https://docs.streamlit.io

Tang, H., & Armston, J. (2019). Algorithm Theoretical Basis Document for GEDI L2B Footprint Canopy Cover and Vertical Profile Metrics (Version 1.0). NASA.

Walter, J. A., Stovall, A. E. L., & Atkins, J. W. (2021). Vegetation structural complexity and biodiversity in the Great Smoky Mountains. Ecosphere, 12(3), e03390. https://doi.org/10.1002/ecs2.3390

Waskom, M. (2021). seaborn: Statistical data visualization. Journal of Open Source Software, 6(60), 3021. https://doi.org/10.21105/joss.03021