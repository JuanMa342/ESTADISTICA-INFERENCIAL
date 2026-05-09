import pandas as pd
import numpy as np
from scipy import stats

print('''En esta práctica descargamos un archivo ".CSV" que es un set de datos, que es el que vamos a 
utilizar y con el método "SAMPLE" vamos a obtener una muestra de tamaño 25 (n=25) con los datos dentro 
del set de datos en el archivo ".CSV".

El archivo ".CSV" que es el set de datos debemos descargarlo y guardarlo en la misma carpeta dónde 
esta el archivo ".PY" en el cuál yo escribo el código para procesar el set de datos, para así no tener 
inconvenientes ó errores a la hora de cargar el set de datos en el archivo ".PY".

Vamos a usar la librería "PANDAS", que es una librería que está construida sobre la librería "NUMPY", 
y que a diferencia de la librería "NUMPY" que usa objetos de tipo ARRAYS, la librería "PANDAS" usa objetos de tipo 
SERIES y objetos de tipo DATAFRAMES que los DATAFRAMES son las TABLAS DE DATOS.

El comando "archivo_importado.pd.read_csv('(Nombre del archivo .CSV a importar)',header=None,names=['scores'])" 
permite importar a la variable "archivo_importado" el archivo con extensión .CSV a python. Todos los archivos .CSV 
que almacenan datos se conocen como DATA SET o SET DE DATOS.

En el comando "archivo_importado.sample(n=25,replace=False,random=1234,axis=0)", el comando "random_state=1234" es 
para que al correr el código siempre tome la misma muestra y no valla cambiando la muestra a medida que voy corriendo 
una y otra vez el código.

En el comando "random_generator.default_rng(seed=1234)", el comando "seed=1234" sirve para que al correr el código más 
de una vez siempre elijo los mismos números aleatorios.

Como el tamaño de la muestra tomada de la población "n" es menor que 30, si el desvío estándar poblacional es conocido 
usamos una distribución NORMAL para calcular los valores críticos del intervalo de confianza; si el desvío estándar 
poblacional es desconocido usamos una distribución T DE STUDENT para calcular los valores críticos del intervalo de 
confianza.
Entonces si el tamaño de la muestra obtenida de la población "n" fuera mayor que 30 (n>30) y la distribución 
de los datos poblacionales fuera simétrica, usaríamos una distribución NORMAL para calcular los valores críticos 
del intervalo de confianza.

El comando "print(data_klout.shape)" me dice cuantas filas y cuantas columnas posee la variable "data_klout".

Los archivos con extensión .CSV son de Coma Separated Values.
''')

# Vamos a extraer los datos en el set de datos en el archivo ".CSV"
data_klout = pd.read_csv('klout-scores.csv',header=None,names=['scores'])
print(data_klout.shape)

# Vamos a sacar la muestra de tamaño 25 (n=25) del set de datos en la variable "data_klout"
sample = data_klout.sample(n=25,replace=False,random_state=1234,axis=0)
print(sample.shape)

# Vamos a usar un generador de números aleatorios de distribución UNIFORME para generar los índices de las filas a seleccionar
random_generator = np.random.default_rng(seed=1234)
index_sample = random_generator.choice(data_klout.index,size=25,replace=False)
sample_2 = data_klout.loc[index_sample]
print(sample_2.shape)

print('''
Vamos a calcular los valores críticos que usaríamos en la construcción de intervalos de confianza de por ejemplo
el 95% para el valor medio de una muestra que saquemos, con desvío estándar poblacional conocido
y con desvío estándar poblacional desconocido.
''')

# Vamos a definir el tamaño de la muestra a tomar de la población "n"
n = 20

# Defino los valores críticos del intervalo de confianza de la muestra con distribución "NORMAL"
alpha = 0.05
critical_value_normal = stats.norm.ppf(alpha/2)
print(critical_value_normal)

# Defino los valores críticos del intervalo de confianza de la muestra con distribución T DE STUDENT
df = n-1
critical_value_t = stats.t.ppf(alpha/2,df)
print(critical_value_t)