import re
import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("dataset_opiniones.csv")

STOPWORDS = {
    "a", "al", "algo", "alguna", "algunas", "alguno", "algunos", "ante", "antes", "asi",
    "así", "aun", "aunque", "bien", "cada", "casi", "como", "cómo", "con", "contra", "cual",
    "cuando", "cuanto", "de", "del", "demas", "demasiado", "desde", "dia", "día", "dias",
    "días", "donde", "dos", "el", "él", "ella", "ellas", "en", "entre", "era", "eran",
    "es", "esa", "esas", "ese", "eso", "esos", "esta", "está", "están", "estar", "este",
    "esto", "estos", "fue", "ha", "haber", "habia", "había", "hace", "hacen", "hacer",
    "hasta", "hay", "la", "las", "le", "les", "lo", "los", "mas", "más", "me", "mi",
    "mientras", "muy", "nada", "nadie", "ni", "no", "nos", "nuestra", "nuestro", "nunca",
    "o", "otra", "otras", "otro", "otros", "para", "pero", "poco", "poca", "por", "porque",
    "que", "qué", "quien", "se", "sea", "ser", "si", "sí", "sin", "sobre", "solo", "sólo",
    "son", "su", "sus", "tambien", "también", "tan", "te", "tener", "tiene", "tienen",
    "todo", "todos", "tu", "tus", "un", "una", "unas", "uno", "unos", "y", "ya", "yo"
}

LEMAS = {
    "aires": "aire", "clases": "clase", "exámenes": "examen", "examenes": "examen",
    "problemas": "problema", "archivos": "archivo", "correos": "correo", "salas": "sala",
    "diapositivas": "diapositiva", "prácticas": "practica", "practicas": "practica",
    "laboratorios": "laboratorio", "errores": "error", "enchufes": "enchufe",
    "salones": "salon", "guías": "guia", "guias": "guia", "sillas": "silla",
    "aulas": "aula", "calificaciones": "calificacion", "notas": "nota",
    "profesores": "profesor", "docentes": "docente", "entregas": "entrega",
    "instrucciones": "instruccion", "rápido": "rapido", "rapido": "rapido",
    "rápida": "rapida", "rapida": "rapida", "amable": "amable", "clara": "claro",
    "claridad": "claro", "excelente": "excelente", "buen": "bueno", "buena": "bueno",
    "buenos": "bueno", "buenas": "bueno", "pésima": "pesimo", "pesima": "pesimo",
    "frustrante": "frustrante", "desactualizado": "desactualizado",
    "deterioradas": "deteriorado", "incómodas": "incomodo", "incomodas": "incomodo",
    "confusas": "confuso", "contradictorias": "contradictorio", "inestable": "inestable",
    "retraso": "retraso", "ruido": "ruido", "limpieza": "limpieza",
    "mantenimiento": "mantenimiento", "actualizados": "actualizado", "intuitiva": "intuitivo",
    "silenciosas": "silencioso", "cómodas": "comodo", "comodas": "comodo",
    "seguro": "seguro", "dinámicas": "dinamico", "dinamicas": "dinamico",
    "participativas": "participativo", "paciencia": "paciencia", "motiva": "motivar",
    "funciona": "funcionar", "funcionan": "funcionar", "funcionó": "funcionar",
    "cae": "caer", "contesta": "contestar", "responde": "responder",
    "entrega": "entregar", "subir": "subir", "descargar": "descargar",
    "cargar": "cargar", "explica": "explicar", "ayudan": "ayudar",
    "mejorar": "mejorar", "falta": "faltar", "faltan": "faltar", "entiendo": "entender"
}

def sin_tilde(texto):
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")

def limpiar_texto(texto):
    t = re.sub(r"https?://\S+|www\.\S+|\d+|[^\w\sáéíóúüñ]", " ", str(texto).lower())
    tokens_limpios = []
    for tok in t.split():
        if tok in STOPWORDS or sin_tilde(tok) in STOPWORDS:
            continue
        lema = LEMAS.get(tok, LEMAS.get(sin_tilde(tok), sin_tilde(tok)))
        if len(lema) > 2 and lema not in STOPWORDS:
            tokens_limpios.append(lema)
    return " ".join(tokens_limpios)

df["comentario_limpio"] = df["comentario"].apply(limpiar_texto)

# Top 15 TF-IDF en comentarios negativos
negativos = df[df["polaridad_referencia"] == "Negativa"]["comentario_limpio"]
vec_neg = TfidfVectorizer(ngram_range=(1, 2))
X_neg = vec_neg.fit_transform(negativos)
top15_neg = pd.Series(
    np.asarray(X_neg.mean(axis=0)).ravel(),
    index=vec_neg.get_feature_names_out()
).nlargest(15)

print("=== 3A. TOP 15 TERMINOS/FRASES TF-IDF EN NEGATIVOS ===")
print(top15_neg.round(4).to_string())

plt.figure(figsize=(8, 5))
top15_neg.sort_values().plot(kind="barh")
plt.title("Top 15 TF-IDF en comentarios negativos")
plt.xlabel("Puntaje TF-IDF promedio")
plt.tight_layout()
plt.savefig("top15_negativos.png")
plt.close()

# Top terminos TF-IDF por area
areas = df["area"].unique()
fig, axes = plt.subplots(len(areas), 1, figsize=(8, 12))
for ax, area in zip(axes, areas):
    sub = df[df["area"] == area]["comentario_limpio"]
    vec_area = TfidfVectorizer(ngram_range=(1, 2))
    X_area = vec_area.fit_transform(sub)
    top_area = pd.Series(
        np.asarray(X_area.mean(axis=0)).ravel(),
        index=vec_area.get_feature_names_out()
    ).nlargest(5)
    top_area.sort_values().plot(kind="barh", ax=ax)
    ax.set_title(f"Area: {area}")
    ax.set_xlabel("TF-IDF promedio")

plt.tight_layout()
plt.savefig("tfidf_areas.png")
plt.close()

print("\nGraficos guardados: top15_negativos.png y tfidf_areas.png")