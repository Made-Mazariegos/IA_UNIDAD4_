import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from PIL import Image, ImageTk
import os
import tkinter as tk

# ==========================================================
# CARGAR DATASET
# ==========================================================

dataset_entrenamiento = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(64, 64),
    batch_size=8
)

dataset_validacion = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(64, 64),
    batch_size=8
)

nombres_clases = dataset_entrenamiento.class_names
print("Clases encontradas:", nombres_clases)

# ==========================================================
# NORMALIZAR IMAGENES
# ==========================================================

normalizacion = layers.Rescaling(1./255)

dataset_entrenamiento = dataset_entrenamiento.map(lambda x, y: (normalizacion(x), y))
dataset_validacion = dataset_validacion.map(lambda x, y: (normalizacion(x), y))

# ==========================================================
# CREAR RED NEURONAL
# ==========================================================

modelo = models.Sequential([
    layers.Input(shape=(64, 64, 3)),
    layers.Conv2D(16, (3, 3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(len(nombres_clases), activation='softmax')
])

modelo.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ==========================================================
# ENTRENAMIENTO
# ==========================================================

print("\nEntrenando la red neuronal...\n")

modelo.fit(
    dataset_entrenamiento,
    validation_data=dataset_validacion,
    epochs=5
)

# ==========================================================
# FUNCION PARA PREDECIR UNA IMAGEN
# ==========================================================

def predecir_imagen(ruta_imagen):
    imagen = Image.open(ruta_imagen).convert("RGB")
    imagen = imagen.resize((64, 64))
    imagen_array = np.array(imagen) / 255.0
    imagen_array = np.expand_dims(imagen_array, axis=0)

    prediccion = modelo.predict(imagen_array, verbose=0)
    indice = np.argmax(prediccion)
    clase_predicha = nombres_clases[indice]
    confianza = np.max(prediccion) * 100

    print(f"\nImagen probada: {ruta_imagen}")
    print(f"Predicción: {clase_predicha}")
    print(f"Confianza: {confianza:.2f}%")

    return clase_predicha

# ==========================================================
# FUNCION PARA CARGAR UNA IMAGEN PEQUEÑA
# ==========================================================

def cargar_imagen_tk(ruta, tamaño=(35, 35)):
    imagen = Image.open(ruta).convert("RGBA")
    imagen = imagen.resize(tamaño)
    return ImageTk.PhotoImage(imagen)

# ==========================================================
# FUNCION PARA DIBUJAR CASA CON IMAGENES
# ==========================================================

def dibujar_casa_con_patron(ruta_imagen, titulo="Casa"):
    ventana = tk.Tk()
    ventana.title(titulo)
    ventana.geometry("900x700")
    ventana.configure(bg="white")

    canvas = tk.Canvas(ventana, width=900, height=700, bg="white")
    canvas.pack()

    canvas.create_text(
        450, 30,
        text=titulo,
        font=("Arial", 20, "bold"),
        fill="darkblue"
    )

    imagen_patron = cargar_imagen_tk(ruta_imagen, (35, 35))

    # Guardar referencia para que no desaparezca
    imagenes_guardadas = []

    posiciones = []

    # Techo
    posiciones += [
        (450, 100),
        (420, 130), (450, 130), (480, 130),
        (390, 160), (420, 160), (450, 160), (480, 160), (510, 160),
        (360, 190), (390, 190), (420, 190), (450, 190), (480, 190), (510, 190), (540, 190),
        (330, 220), (360, 220), (390, 220), (420, 220), (450, 220), (480, 220), (510, 220), (540, 220), (570, 220)
    ]

    # Cuerpo de la casa
    for y in range(260, 501, 35):
        for x in range(330, 571, 30):
            # dejar espacio para puerta
            if not (430 <= x <= 470 and 400 <= y <= 500):
                posiciones.append((x, y))

    # Dibujar patrón
    for x, y in posiciones:
        img = cargar_imagen_tk(ruta_imagen, (35, 35))
        imagenes_guardadas.append(img)
        canvas.create_image(x, y, image=img)

    # Puerta
    canvas.create_rectangle(425, 400, 475, 520, fill="#8d6e63", outline="#5d4037", width=3)

    # Ventanas
    canvas.create_rectangle(370, 335, 415, 380, fill="#bbdefb", outline="blue", width=2)
    canvas.create_line(392, 335, 392, 380, fill="blue", width=2)
    canvas.create_line(370, 357, 415, 357, fill="blue", width=2)

    canvas.create_rectangle(485, 335, 530, 380, fill="#bbdefb", outline="blue", width=2)
    canvas.create_line(507, 335, 507, 380, fill="blue", width=2)
    canvas.create_line(485, 357, 530, 357, fill="blue", width=2)

    # Suelo
    canvas.create_line(180, 540, 720, 540, fill="green", width=4)

    canvas.create_text(
        450, 590,
        text="Casa generada con el patrón reconocido por la red neuronal",
        font=("Arial", 14),
        fill="black"
    )

    # mantener referencias
    canvas.imagenes_guardadas = imagenes_guardadas
    canvas.imagen_patron = imagen_patron

    ventana.mainloop()

# ==========================================================
# PRUEBA SOLO CON FRESA
# ==========================================================

ruta_prueba = "dataset/fresa/fresa1.png"

if os.path.exists(ruta_prueba):
    resultado = predecir_imagen(ruta_prueba)

    if resultado == "fresa":
        dibujar_casa_con_patron(ruta_prueba, "Casa de Fresas")
    else:
        print("\nLa red no predijo fresa en esta prueba.")
else:
    print(f"\nNo se encontró la imagen de prueba: {ruta_prueba}")
