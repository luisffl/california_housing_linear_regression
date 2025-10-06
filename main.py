import numpy as np
import matplotlib.pyplot as plt
import argparse

from sklearn.datasets import fetch_california_housing

# Configurar argumentos de línea de comandos
parser = argparse.ArgumentParser(description='Regresión lineal con California Housing dataset')
parser.add_argument('-targetCol', type=int, default=0, help='Índice de la columna a usar como variable independiente (0-7)')
args = parser.parse_args()

housing = fetch_california_housing()
targetCol = args.targetCol

# Nombres de las características
feature_names = housing.feature_names

# Validar que el índice sea válido
if targetCol < 0 or targetCol >= len(feature_names):
    raise ValueError(f"targetCol debe estar entre 0 y {len(feature_names)-1}")

X = np.array(housing.data[:,targetCol])
print(f"Número de muestras: {len(X)}")
print(f"Variable independiente: {feature_names[targetCol]}")

Y = np.array(housing.target)
plt.scatter(X, Y, alpha=0.3, label='Datos')
limit = max(X) - 1

X = np.array([np.ones(len(X)), X]).T

B = np.linalg.inv(X.T @ X) @ X.T @ Y
plt.plot([0, limit], [B[0], B[0] + B[1] * limit], c="red", label=f'Regresión: y = {B[0]:.2f} + {B[1]:.2f}x')

# Configurar leyendas y etiquetas
plt.xlabel(feature_names[targetCol])
plt.ylabel('Precio medio de vivienda (100k $)')
plt.title(f'Regresión Lineal: Precio vs {feature_names[targetCol]}')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

