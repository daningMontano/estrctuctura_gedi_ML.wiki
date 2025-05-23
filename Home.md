# Modelo de predicción de estratos forestales mediante imágenes satelitales y ML

Por: Daning Montaño


Modulo: Herramientas para inteligencia artificial

## Introducción

El monitoreo de la vegetación es vital para comprender y manejar los servicios ecosistémicos, ya que la complejidad estructural del dosel regula procesos ecológicos claves, como el ciclo del carbono, la biodiversidad y la productividad primaria (Walter, Stovall, & Atkins, 2021). Las métricas avanzadas derivadas del lidar, como la entropía del dosel propuesta para la medición cuantitativa de la complejidad estructural a partir de nubes de puntos multiplataforma (Liu et al., 2022), también se han comprobado ser capaces de capturar las variaciones verticales en la diversidad de especies (Liu et al., 2022).

La misión Global Ecosystem Dynamics Investigation (GEDI) ofrece muestreos lidar de forma de onda completa, generando métricas de cobertura de dosel, índice de área foliar (PAI) y FHD con una huella de ~25 m (Tang & Armston, 2019). Estas variables han sido extrapoladas espacialmente fusionando GEDI con datos multisensor (Sentinel-1/2) en entornos de cómputo en la nube, logrando mapas de alta resolución del Chaco Paraguayo con valores medianos de R² de 64.0 % para altura de dosel y 61.4 % para cobertura total usando bosques aleatorios (Kacic, Hirner, & Da Ponte, 2021) 

Para escalar las métricas de GEDI a grandes áreas, el aprendizaje automático se ha convertido en la herramienta principal. Modelos de regresión de bosque aleatorio han permitido integrar grandes series temporales de imágenes satelitales para predecir variables estructurales de forma eficiente (Kacic et al., 2021), y enfoques de armonización con LVIS han alcanzado R² de 0.72 en diversidad de altura de follaje (Diaz-Kloch & Murray, 2024). Además, la combinación de GEDI, Sentinel-1/2 y datos de campo mediante aprendizaje automático ha mejorado la estimación de biomasa aérea en ecosistemas áridos y semiáridos (Hernández-Martínez et al., 2025).

## Metodología


## Resultados


## Discusión

