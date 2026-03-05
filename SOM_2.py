import numpy as np
import matplotlib.pyplot as plt
import random

# Generar una lista de colores RGB aleatorios
num_colores = random.randint(100, 200)
colores_rgb = [(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for _ in range(num_colores)]

# cuadrícula de 10x10 neuronas, (R, G, B)
filas, columnas = 10, 10
cuadricula_neuronas = np.random.randint(0, 256, (filas, columnas, 3)).astype(float) #inicializados aleatoriamente

# Mostrar los colores iniciales de la cuadrícula
plt.figure(figsize=(8, 8))
plt.imshow(cuadricula_neuronas / 255)  # Escalar valores para visualización en rango [0, 1]
plt.title("Colores Iniciales SOM")
plt.axis("off")
plt.show()

# Función para calcular la activación usando la euclidiana y similitud coseno
def calcular_activacion(color_entrada, cuadricula_neuronas):
    activaciones = np.zeros((filas, columnas))
    for i in range(filas):
        for j in range(columnas):
            wj = cuadricula_neuronas[i, j]
            distancia_euclidiana = np.linalg.norm(color_entrada - wj)
            similitud_coseno = np.dot(color_entrada, wj) / (np.linalg.norm(color_entrada) * np.linalg.norm(wj))
            activaciones[i, j] = 0.5 * (distancia_euclidiana + 1 - similitud_coseno)
    return activaciones

# Función para identificar la neurona ganadora usando la activación
def encontrar_neurona_ganadora(color_entrada, cuadricula_neuronas):
    activaciones = calcular_activacion(color_entrada, cuadricula_neuronas)
    posicion_ganadora = np.unravel_index(np.argmin(activaciones), activaciones.shape)
    return posicion_ganadora

# tasa de aprendizaje decreciente
def tasa_de_aprendizaje(iteracion_actual, tasa_inicial, total_iteraciones):
    return tasa_inicial * (1 - iteracion_actual / total_iteraciones)

# vecindad 
def funcion_vecindad(distancia, n):
    return np.exp(-distancia / (2 * np.sqrt(n)))

# Actualización de pesos 
def actualizar_pesos(color_entrada, cuadricula_neuronas, posicion_ganadora, tasa_aprendizaje, n):
    filas, columnas, _ = cuadricula_neuronas.shape
    for i in range(filas):
        for j in range(columnas):
            distancia = np.linalg.norm(np.array([i, j]) - np.array(posicion_ganadora))
            h_j = funcion_vecindad(distancia, n)  # Vecindad h_j usando la fórmula (3)
            # Aplicar la ecuación (2) para actualizar el peso
            delta_w = tasa_aprendizaje * h_j * (color_entrada - cuadricula_neuronas[i, j])
            cuadricula_neuronas[i, j] += delta_w

# Parámetros 
num_iteraciones = 5
radio_inicial = 100
tasa_inicial = 0.6
n = 10  # Tamaño del SOM

# Entrenamiento y actualizar pesos
for iteracion in range(num_iteraciones):
    for color in colores_rgb:
        color_entrada = np.array(color, dtype=float)

        # Identificar la neurona ganadora usando la activación
        posicion_ganadora = encontrar_neurona_ganadora(color_entrada, cuadricula_neuronas)

        # Calcular tasa de aprendizaje actual
        tasa_aprendizaje_actual = tasa_de_aprendizaje(iteracion, tasa_inicial, num_iteraciones)

        # Actualizar los pesos de la neurona ganadora y sus vecinas 
        actualizar_pesos(color_entrada, cuadricula_neuronas, posicion_ganadora, tasa_aprendizaje_actual, n)

# Visualización de los colores finales
plt.figure(figsize=(8, 8))
plt.imshow(cuadricula_neuronas / 255)  # Escalar valores para visualización en rango [0, 1]
plt.title("Colores finales SOM")
plt.axis("off")
plt.show()

