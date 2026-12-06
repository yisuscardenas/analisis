import pandas as pd

df = pd.read_csv("dataset_opiniones.csv")

print("=== 1. EXPLORACION INICIAL ===")
print("Total de filas y columnas:", df.shape)

print("\nValores vacios por columna:")
print(df.isnull().sum())

print("\nComentarios por area:")
print(df["area"].value_counts())

print("\nComentarios por polaridad de referencia:")
print(df["polaridad_referencia"].value_counts())

promedio_palabras = df["comentario"].astype(str).apply(lambda x: len(x.split())).mean()
print(f"\nPromedio de palabras por comentario: {promedio_palabras:.2f}")