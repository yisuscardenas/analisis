import re
import unicodedata
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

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

X_train, X_test, y_train, y_test = train_test_split(
    df["comentario_limpio"],
    df["polaridad_referencia"],
    test_size=0.25,
    random_state=42,
    stratify=df["polaridad_referencia"]
)

vectorizador = TfidfVectorizer(ngram_range=(1, 2))
X_train_vec = vectorizador.fit_transform(X_train)
X_test_vec = vectorizador.transform(X_test)

modelo = LogisticRegression(max_iter=1000)
modelo.fit(X_train_vec, y_train)

predicciones = modelo.predict(X_test_vec)
acc = accuracy_score(y_test, predicciones)

print("=== 4. CLASIFICACION DE POLARIDAD ===")
print(f"Accuracy en prueba: {acc:.2%}")
print("\nMatriz de confusion (filas = real, columnas = predicho):")
print("Etiquetas:", list(modelo.classes_))
print(confusion_matrix(y_test, predicciones, labels=modelo.classes_))
print("\nReporte detallado:")
print(classification_report(y_test, predicciones, zero_division=0))

nuevos_comentarios = [
    "El laboratorio estuvo excelente y los equipos funcionaron muy bien.",
    "La plataforma se cae siempre y las instrucciones son confusas."
]
nuevos_limpios = [limpiar_texto(c) for c in nuevos_comentarios]
nuevas_pred = modelo.predict(vectorizador.transform(nuevos_limpios))

print("=== PRUEBA CON COMENTARIOS NUEVOS ===")
for original, pred in zip(nuevos_comentarios, nuevas_pred):
    print(f"- \"{original}\" -> {pred}")