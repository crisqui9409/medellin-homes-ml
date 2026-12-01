"""Medellín Housing Lab: inferencia únicamente, sin reentrenamiento."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title='Medellín Housing Lab | Estimador Inmobiliario',
    page_icon='🏙️',
    layout='wide'
)

# --- ESTILOS VISUALES ALEGRES (SOLO DISEÑO) ---
st.markdown("""
<style>
    /* Fondo general cálido y luminoso */
    .stApp {
        background-color: #FFFDF9;
        color: #1E293B;
    }

    /* Título principal con degradado alegre */
    h1 {
        background: linear-gradient(90deg, #FF6B35 0%, #F7931E 50%, #00A896 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
        letter-spacing: -0.5px;
    }

    /* Subtítulos */
    h2, h3 {
        color: #008080 !important;
        font-weight: 700 !important;
    }

    /* Tarjeta del formulario */
    [data-testid="stForm"] {
        background-color: #FFFFFF;
        border: 2px solid #FFE4D6;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 8px 20px rgba(255, 107, 53, 0.08);
    }

    /* Botón principal vibrante */
    [data-testid="stFormSubmitButton"] button {
        background: linear-gradient(135deg, #FF6B35 0%, #FF8E53 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
        padding: 0.65rem 1.2rem !important;
        box-shadow: 0 4px 12px rgba(255, 107, 53, 0.3);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(255, 107, 53, 0.4);
    }

    /* Tarjetas de métricas (Precio estimado y Precio por m²) */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #FFFFFF 0%, #FFF8EB 100%);
        border-left: 6px solid #FFB703;
        border-top: 1px solid #FDE68A;
        border-right: 1px solid #FDE68A;
        border-bottom: 1px solid #FDE68A;
        border-radius: 14px;
        padding: 1rem 1.25rem;
        box-shadow: 0 6px 15px rgba(255, 183, 3, 0.12);
    }
    [data-testid="stMetricLabel"] {
        color: #D97706 !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricValue"] {
        color: #FF6B35 !important;
        font-weight: 800 !important;
    }

    /* Caja de información (st.info) */
    [data-testid="stAlert"] {
        background-color: #E0F7F4;
        color: #006D62;
        border: 1px solid #80DED2;
        border-radius: 12px;
    }

    /* Expander */
    [data-testid="stExpander"] {
        background-color: #FFFFFF;
        border: 1px solid #BAE6FD;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)
# ----------------------------------------------

MODEL_PATH = Path(__file__).resolve().parent / 'modelo_regresion.joblib'
FEATURES = ['area_construida','estrato','habitaciones','banos','parqueaderos','antiguedad',
            'piso','ascensor','balcon','piscina','vigilancia','administracion','distancia_metro',
            'tipo_propiedad','sector','estado_propiedad']

@st.cache_resource
def cargar_modelo(ruta, modificacion):
    # Cargar únicamente un archivo de origen confiable, exportado por nosotros en Colab.
    return joblib.load(ruta)

st.title('🏙️ Medellín Housing Lab')
st.caption('📊 Modelo predictivo de regresión lineal múltiple · Proyecto educativo de Ciencia de Datos')
st.info('ℹ️ **Nota metodológica:** Este modelo fue entrenado con datos sintéticos. Las estimaciones generadas tienen fines académicos y no constituyen avalúos comerciales reales.')

if not MODEL_PATH.is_file():
    st.error('❌ **Archivo no encontrado:** Falta `modelo_regresion.joblib`. Ejecuta la sección 15 del notebook en Colab, descarga el archivo y súbelo a la raíz del repositorio junto con `app.py`.')
    st.stop()

try:
    modelo = cargar_modelo(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    if list(modelo.feature_names_in_) != FEATURES:
        raise ValueError('Las columnas del modelo no coinciden con la aplicación.')
except Exception as exc:
    st.error('⚠️ **Error de carga:** No se pudo inicializar el modelo. Verifica que fue exportado correctamente y que coincide con las versiones de `requirements.txt`.')
    st.caption(str(exc))
    st.stop()

st.subheader('🏡 Perfil general del inmueble')
c1, c2 = st.columns(2)
with c1:
    tipo = st.selectbox('🏢 Tipo de inmueble', ['Apartamento', 'Casa'])
    sector = st.selectbox('📍 Sector / Zona', ['Belén', 'El Poblado', 'Laureles-Estadio', 'Robledo', 'Buenos Aires', 'La América'])
with c2:
    estado = st.selectbox('✨ Estado de conservación', ['Bueno', 'Nuevo', 'Por remodelar'])
    estrato = st.selectbox('🏷️ Estrato socioeconómico', list(range(1, 7)), index=4)

st.subheader('📋 Especificaciones y amenidades')
with st.form('vivienda'):
    a, b, c = st.columns(3)
    with a:
        area = st.number_input('📐 Área construida (m²)', 30.0, 320.0, 150.0, step=5.0)
        habitaciones = st.number_input('🛏️ Habitaciones', 1, 6, 3)
        banos = st.number_input('🚿 Baños', 1, 5, 2)
        parqueaderos = st.number_input('🚗 Parqueaderos', 0, 3, 1)
    with b:
        antiguedad = st.number_input('⏳ Antigüedad (años)', 0, 50, 0 if estado == 'Nuevo' else 10)
        piso = 0 if tipo == 'Casa' else st.number_input('🪜 Número de piso', 1, 18, 4)
        administracion = 0 if tipo == 'Casa' else st.number_input('🧾 Administración mensual (COP)', 0, 2_000_000, 400_000, step=10_000)
        distancia = st.number_input('🚇 Distancia a estación Metro (km)', .1, 4.5, 1.2, step=.1)
    with c:
        st.markdown('**Servicios y zonas comunes**')
        ascensor = False if tipo == 'Casa' else st.checkbox('🛗 Ascensor', value=True)
        balcon = st.checkbox('🌿 Balcón', value=True)
        piscina = False if tipo == 'Casa' else st.checkbox('🏊 Piscina')
        vigilancia = False if tipo == 'Casa' else st.checkbox('🛡️ Vigilancia 24/7', value=True)
        st.caption('💡 *Nota:* Para casas se asigna piso 0, sin administración ni amenidades compartidas, según el escenario simulado.')
    
    enviar = st.form_submit_button('🚀 Calcular estimación de precio', type='primary', use_container_width=True)

if enviar:
    if estado == 'Nuevo' and antiguedad > 1:
        st.warning('⚠️ **Inconsistencia detectada:** En el conjunto de entrenamiento, una propiedad nueva tiene máximo 1 año de antigüedad. Ajusta este valor para continuar.')
        st.stop()
        
    entrada = pd.DataFrame([{
        'area_construida': area, 'estrato': estrato, 'habitaciones': habitaciones,
        'banos': banos, 'parqueaderos': parqueaderos, 'antiguedad': antiguedad, 'piso': piso,
        'ascensor': int(ascensor), 'balcon': int(balcon), 'piscina': int(piscina), 'vigilancia': int(vigilancia),
        'administracion': administracion, 'distancia_metro': distancia, 'tipo_propiedad': tipo,
        'sector': sector, 'estado_propiedad': estado
    }], columns=FEATURES)
    
    try:
        precio = float(modelo.predict(entrada)[0])
    except Exception as exc:
        st.error(f'❌ No fue posible generar una predicción: {exc}')
        st.stop()
        
    if not np.isfinite(precio) or precio <= 0:
        st.warning('⚠️ **Estimación fuera de rango:** El modelo arrojó un valor no válido. Revisa las características ingresadas, ya que la regresión lineal no garantiza valores positivos.')
        st.stop()
        
    def cop(v):
        return '$' + f'{v:,.0f}'.replace(',', '.') + ' COP'
        
    st.divider()
    st.subheader('📈 Resultado de la valoración')
    m1, m2 = st.columns(2)
    m1.metric('💰 Valor total estimado', cop(precio))
    m2.metric('📏 Valor estimado por m²', cop(precio / area))
    st.caption('📌 Estimación puntual calculada mediante el pipeline entrenado en Google Colab (no incluye intervalo de incertidumbre).')
    
    with st.expander('🔍 Inspeccionar variables enviadas al modelo'):
        st.dataframe(entrada.T.rename(columns={0: 'Valor registrado'}).astype(str), use_container_width=True)

st.divider()
st.caption('⚙️ Arquitectura del pipeline: Imputación + StandardScaler + OneHotEncoder + LinearRegression · Inferencia directa sin reentrenamiento ni carga de CSV.')
