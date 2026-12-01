"""Medellín Housing Lab: inferencia únicamente, sin reentrenamiento."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Medellín Housing Lab', page_icon='🏠', layout='wide')

# --- ESTILOS VISUALES PERSONALIZADOS (SOLO DISEÑO) ---
st.markdown("""
<style>
    /* Fondo general y color de texto base */
    .stApp {
        background-color: #F4F7F6;
        color: #1E293B;
    }

    /* Título principal */
    h1 {
        color: #0F3D3E !important;
        font-weight: 800 !important;
        letter-spacing: -0.5px;
    }

    /* Subtítulos */
    h2, h3 {
        color: #134E4A !important;
        font-weight: 700 !important;
    }

    /* Tarjeta del formulario */
    [data-testid="stForm"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE5E2;
        border-radius: 14px;
        padding: 1.5rem;
        box-shadow: 0 4px 14px rgba(15, 61, 62, 0.05);
    }

    /* Botón principal */
    [data-testid="stFormSubmitButton"] button {
        background-color: #0F766E !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.2rem !important;
        transition: background-color 0.2s ease;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        background-color: #115E59 !important;
    }

    /* Tarjetas de métricas (Precio estimado y Precio por m²) */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border-left: 5px solid #0F766E;
        border-top: 1px solid #DCE5E2;
        border-right: 1px solid #DCE5E2;
        border-bottom: 1px solid #DCE5E2;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        box-shadow: 0 4px 12px rgba(15, 61, 62, 0.04);
    }
    [data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #0F3D3E !important;
        font-weight: 800 !important;
    }

    /* Caja de información (st.info) */
    [data-testid="stAlert"] {
        background-color: #E6F4F1;
        color: #0F3D3E;
        border: 1px solid #99D5C9;
        border-radius: 10px;
    }

    /* Expander */
    [data-testid="stExpander"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE5E2;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)
# -----------------------------------------------------

MODEL_PATH = Path(__file__).resolve().parent / 'modelo_regresion.joblib'
FEATURES = ['area_construida','estrato','habitaciones','banos','parqueaderos','antiguedad',
            'piso','ascensor','balcon','piscina','vigilancia','administracion','distancia_metro',
            'tipo_propiedad','sector','estado_propiedad']

@st.cache_resource
def cargar_modelo(ruta, modificacion):
    # Cargar únicamente un archivo de origen confiable, exportado por nosotros en Colab.
    return joblib.load(ruta)

st.title('Medellín Housing Lab')
st.caption('Regresión lineal múltiple · Proyecto educativo de ciencia de datos')
st.info('El modelo utiliza datos sintéticos. Las predicciones no son avalúos ni precios reales del mercado inmobiliario.')
if not MODEL_PATH.is_file():
    st.error('Falta modelo_regresion.joblib. Ejecuta la sección 15 del notebook en Colab, descarga el archivo y súbelo a la raíz del repositorio junto con app.py.')
    st.stop()
try:
    modelo = cargar_modelo(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    if list(modelo.feature_names_in_) != FEATURES:
        raise ValueError('Las columnas del modelo no coinciden con la aplicación.')
except Exception as exc:
    st.error('No se pudo cargar el modelo. Comprueba que fue exportado con el notebook y las versiones de requirements.txt.')
    st.caption(str(exc))
    st.stop()

st.subheader('Características de la vivienda')
c1,c2 = st.columns(2)
with c1:
    tipo = st.selectbox('Tipo de propiedad', ['Apartamento','Casa'])
    sector = st.selectbox('Sector', ['Belén','El Poblado','Laureles-Estadio','Robledo','Buenos Aires','La América'])
with c2:
    estado = st.selectbox('Estado de conservación', ['Bueno','Nuevo','Por remodelar'])
    estrato = st.selectbox('Estrato', list(range(1,7)), index=4)

with st.form('vivienda'):
    a,b,c = st.columns(3)
    with a:
        area = st.number_input('Área construida (m²)', 30.0, 320.0, 150.0, step=5.0)
        habitaciones = st.number_input('Habitaciones', 1, 6, 3)
        banos = st.number_input('Baños', 1, 5, 2)
        parqueaderos = st.number_input('Parqueaderos', 0, 3, 1)
    with b:
        antiguedad = st.number_input('Antigüedad (años)', 0, 50, 0 if estado=='Nuevo' else 10)
        piso = 0 if tipo=='Casa' else st.number_input('Piso', 1, 18, 4)
        administracion = 0 if tipo=='Casa' else st.number_input('Administración mensual (COP)', 0, 2_000_000, 400_000, step=10_000)
        distancia = st.number_input('Distancia al metro (km)', .1, 4.5, 1.2, step=.1)
    with c:
        ascensor = False if tipo=='Casa' else st.checkbox('Ascensor', value=True)
        balcon = st.checkbox('Balcón', value=True)
        piscina = False if tipo=='Casa' else st.checkbox('Piscina')
        vigilancia = False if tipo=='Casa' else st.checkbox('Vigilancia', value=True)
        st.caption('Para casas se fija piso y administración en cero, y se omiten servicios comunes, siguiendo el escenario simulado.')
    enviar = st.form_submit_button('Predecir precio', type='primary', use_container_width=True)

if enviar:
    if estado=='Nuevo' and antiguedad>1:
        st.warning('En el escenario de entrenamiento, una vivienda nueva tiene máximo un año de antigüedad. Revisa la entrada.')
        st.stop()
    entrada = pd.DataFrame([{'area_construida':area,'estrato':estrato,'habitaciones':habitaciones,
        'banos':banos,'parqueaderos':parqueaderos,'antiguedad':antiguedad,'piso':piso,
        'ascensor':int(ascensor),'balcon':int(balcon),'piscina':int(piscina),'vigilancia':int(vigilancia),
        'administracion':administracion,'distancia_metro':distancia,'tipo_propiedad':tipo,
        'sector':sector,'estado_propiedad':estado}], columns=FEATURES)
    try:
        precio = float(modelo.predict(entrada)[0])
    except Exception as exc:
        st.error(f'No fue posible generar una predicción: {exc}')
        st.stop()
    if not np.isfinite(precio) or precio <= 0:
        st.warning('El modelo produjo una estimación no válida. Revisa las características; la regresión no garantiza precios positivos.')
        st.stop()
    def cop(v):
        return '$' + f'{v:,.0f}'.replace(',', '.') + ' COP'
    st.divider()
    m1,m2 = st.columns(2)
    m1.metric('Precio estimado',cop(precio))
    m2.metric('Precio estimado por m²',cop(precio/area))
    st.caption('Estimación puntual del pipeline entrenado en Colab; no incluye intervalo de incertidumbre.')
    with st.expander('Ver las variables enviadas al modelo'):
        st.dataframe(entrada.T.rename(columns={0:'Valor'}).astype(str),use_container_width=True)

st.divider()
st.caption('Modelo: imputación + StandardScaler + OneHotEncoder + LinearRegression. No se entrena ni se necesita el CSV en esta aplicación.')
