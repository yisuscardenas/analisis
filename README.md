# Analisis de opiniones estudiantiles

Proyecto de procesamiento de lenguaje natural sobre `dataset_opiniones.csv` para explorar comentarios, limpiar y lematizar texto, extraer terminos relevantes con TF-IDF y clasificar polaridad.

## estructura del Codigo
- `dataset_opiniones.csv`: conjunto de datos de entrada.
- `paso1_exploracion.py`: revision inicial, valores faltantes, distribución por area/polaridad y promedio de palabras.
- `paso2_limpieza.py`: normalizacion, eliminacion de stopwords, lematizacion y tabla comparativa.
- `paso3_tfidf.py`: calculo TF-IDF (unigramas y bigramas) y generacion de `top15_negativos.png` y `tfidf_areas.png`.
- `paso4_clasificacion.py`: entrenamiento y evaluación del clasificador de polaridad y pruebas con ejemplos nuevos.
- `requirements.txt`: dependencias necesarias para ejecutar el proyecto.

## Ejecucion
1. Instala las dependencias:
```bash
pip install -r requirements.txt
```
2. Ejecuta los scripts en orden desde la raíz del proyecto:
```bash
python paso1_exploracion.py
python paso2_limpieza.py
python paso3_tfidf.py
python paso4_clasificacion.py
```