# som-rgb-colors

Implementación en Python de un **Self-Organizing Map (SOM / Mapa Autoorganizado de Kohonen)** para **organizar colores RGB** en una cuadrícula 2D (10×10).  
El modelo aprende a distribuir colores de forma topológica, actualizando los pesos de las neuronas con una función de vecindad.

## ¿Qué hace el proyecto?

- Genera entre **100 y 200 colores RGB aleatorios**.
- Inicializa una cuadrícula SOM de **10×10 neuronas**, donde cada neurona tiene un vector de pesos **(R, G, B)**.
- Encuentra la **neurona ganadora (BMU)** usando una función de activación que combina:
  - **Distancia Euclidiana**
  - **Similitud coseno**
- Actualiza los pesos de toda la cuadrícula con:
  - **tasa de aprendizaje decreciente**
  - **función de vecindad exponencial** basada en la distancia a la BMU
- Visualiza el resultado como una imagen (mapa de colores) con Matplotlib.

## Archivos

- `SOM_1.py`: versión con visualización de **colores iniciales** y luego **colores finales** tras el entrenamiento.
- `SOM_2.py`: versión simplificada (solo visualiza el resultado final) con parámetros distintos.

## Requisitos

- Python 3.8+ (recomendado 3.10+)
- Dependencias:
  - `numpy`
  - `matplotlib`

Instalación:
```bash
pip install numpy matplotlib
