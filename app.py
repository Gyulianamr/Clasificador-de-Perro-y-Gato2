import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json


st.set_page_config(
    page_title="Clasificador IA",
    page_icon="🐾",
    layout="centered"
)

# ==========================
# ESTILOS
# ==========================
st.markdown("""
<style>

.stApp{
    background: linear-gradient(135deg,#dbeafe,#eff6ff,#ffffff);
}

#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

/* Nombre */
.nombre{
    text-align:center;
    color:#2563eb;
    font-size:20px;
    font-weight:bold;
    margin-top:10px;
}

/* Título */
.titulo{
    text-align:center;
    font-size:40px;
    font-weight:bold;
    color:#111827;
}

.subtitulo{
    text-align:center;
    color:#4b5563;
    font-size:16px;
    margin-bottom:25px;
}

/* Tarjeta */
.card{
    background:white;
    border-radius:20px;
    padding:20px;
    box-shadow:0px 8px 20px rgba(0,0,0,.12);
}

</style>
""", unsafe_allow_html=True)

# ==========================
# MODELO
# ==========================
@st.cache_resource
def cargar_recursos():
    modelo = tf.keras.models.load_model(
        "modelo_perro_Gato/waste_mobilenet.keras",
        compile=False
    )

    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    with open("modelo_perro_Gato/class_names.json","r") as f:
        clases = json.load(f)

    return modelo, clases

modelo, class_names = cargar_recursos()

# ==========================
# HEADER
# ==========================
st.markdown("<div class='nombre'>👩‍💻 Genesis Medina-20231900117</div>", unsafe_allow_html=True)

st.markdown("<div class='titulo'>🐾 Clasificador de Mascotas IA</div>", unsafe_allow_html=True)

st.markdown("<div class='subtitulo'>Detecta si una imagen es un Perro 🐶 o un Gato 🐱 usando IA</div>", unsafe_allow_html=True)

st.markdown("<div class='card'>", unsafe_allow_html=True)

# ==========================
# INPUT
# ==========================
tab1, tab2 = st.tabs(["📂 Subir Foto", "📸 Cámara"])

imagen = None

with tab1:
    archivo = st.file_uploader("Sube una imagen", type=["jpg","jpeg","png"])
    if archivo:
        imagen = Image.open(archivo)

with tab2:
    camara = st.camera_input("Toma una foto")
    if camara:
        imagen = Image.open(camara)

# ==========================
# PREDICCIÓN
# ==========================
if imagen is not None:

    imagen_rgb = imagen.convert("RGB")

    col1, col2 = st.columns([1.2, 1])

    # IMAGEN
    with col1:
        st.image(imagen_rgb, use_container_width=True)

        analizar = st.button("🚀 Analizar Imagen", type="primary", use_container_width=True)

    # RESULTADO
    with col2:

        st.markdown("### 📊 Resultado")

        if analizar:

            with st.spinner("Analizando..."):

                img = imagen_rgb.resize((224,224))

                arr = np.expand_dims(
                    np.array(img, dtype=np.float32)/255.0,
                    axis=0
                )

                pred = modelo.predict(arr, verbose=0)[0]

                prob = pred[0]

                if prob > 0.5:
                    resultado = "🐱 Gato"
                    confianza = float(prob)
                else:
                    resultado = "🐶 Perro"
                    confianza = float(1-prob)

                st.session_state["resultado"] = resultado
                st.session_state["confianza"] = confianza

        if "resultado" in st.session_state:

            st.metric("Predicción", st.session_state["resultado"])

            st.metric("Confianza", f"{st.session_state['confianza']:.2%}")

            st.progress(st.session_state["confianza"])

            if "Perro" in st.session_state["resultado"]:
                st.success("La IA detecta un perro.")
            else:
                st.success("La IA detecta un gato.")

            if st.session_state["confianza"] >= 0.90:
                st.balloons()

        else:
            st.info("Sube una imagen y presiona analizar")

st.markdown("</div>", unsafe_allow_html=True)

# ==========================
# FOOTER
# ==========================
st.markdown("""
<hr>
<div style='text-align:center; color:gray;'>
👩‍💻 Genesis Medina <br>
UNAH • IA 2026 <br>
20231900117
</div>
""", unsafe_allow_html=True)