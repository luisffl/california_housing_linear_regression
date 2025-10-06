# Regresion lineal por minimos cuadrados

Prediccion del precio de vivienda usando el dataset California Housing. Implementacion desde cero con numpy para entender como funciona la regresion lineal simple.

Proyecto educativo hecho por curiosidad, sin usar librerias de ML tipo sklearn para el calculo, solo numpy puro.

## Uso
```
python main.py -targetCol 0
```

El parametro va de 0 a 7 (las columnas del dataset)

## Como funciona
Calcula los coeficientes por minimos cuadrados: β = (X^T X)^(-1) X^T Y