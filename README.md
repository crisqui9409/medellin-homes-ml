# Medellín Housing Lab
Proyecto educativo de limpieza, transformación, EDA, visualización y regresión lineal. Datos sintéticos; no representan el mercado inmobiliario real.

## 1. Archivos entregados
- `viviendas_medellin_raw.csv`: 5.100 filas, 20 columnas, errores deliberados.
- `Medellin_Housing.ipynb`: notebook autónomo y resuelto para Google Colab.
- `app.py`: aplicación de inferencia en Streamlit.
- `requirements.txt`: versiones de las librerías del modelo y de la app.
- `README.md`: estas instrucciones.

## 2. Google Colab (en el navegador)
1. Abre https://colab.research.google.com/ y carga `Medellin_Housing.ipynb` mediante Archivo → Subir notebook. Alternativamente, abre el notebook desde GitHub.
2. Ejecuta la sección 0 para preparar las dependencias. Si Colab pide reiniciar la sesión, hazlo y vuelve a ejecutar en orden. Las versiones del modelo deben ser las mismas en ambos entornos. El notebook comprueba las versiones importadas antes de continuar.
3. En la sección 1, selecciona `viviendas_medellin_raw.csv` cuando Colab abra el selector. Ejecuta las secciones siguientes en orden.
4. En la sección 7, descarga `viviendas_medellin_clean.csv`. Contiene 21 columnas (se añade antigüedad); los predictores ausentes permanecen vacíos para que el pipeline aprenda la imputación solo del entrenamiento.
5. Continúa con EDA, escalamiento, entrenamiento y evaluación. La sección 15 descarga `modelo_regresion.joblib`, que contiene el pipeline entrenado y verificado.

El CSV limpio y el modelo son resultados del estudiante; no se incluyen ya generados en el paquete. Colab trabaja sobre almacenamiento temporal, por lo que conviene descargar los resultados antes de cerrar la sesión. El CSV limpio usa unidades originales y no escaladas; el escalamiento y la codificación se guardan en el pipeline.

## 3. GitHub (sin terminal)
Crea un repositorio en https://github.com/new, por ejemplo `medellin-housing-ai`. En la pestaña Code usa Add file → Upload files (o el enlace de subida de archivos del repositorio nuevo) y confirma el commit. Sube a la raíz:

```text
medellin-housing-ai/
├── app.py
├── requirements.txt
├── modelo_regresion.joblib  # generado por Colab
└── README.md               # recomendado
```

No subas el ZIP como único archivo. No es necesario subir el notebook ni los CSV para el despliegue. Puedes guardarlos en el mismo repositorio para documentar el proyecto si lo deseas. No incluyas claves ni tokens de acceso. El archivo joblib debe ser de origen confiable.

## 4. Streamlit Community Cloud
En https://share.streamlit.io/ inicia sesión y conecta tu GitHub. Crea una aplicación, selecciona el repositorio y la rama `main` (o la rama real), y escribe `app.py` como ruta principal. En Advanced settings selecciona Python 3.12. Pulsa Deploy. Streamlit instala las dependencias y carga el pipeline, sin entrenar de nuevo. Si se modifica el modelo, sube el nuevo joblib al repositorio y reinicia la app si es necesario.

Prueba con las características predeterminadas de la app, que coinciden con la vivienda de ejemplo del notebook: apartamento en Belén, estado bueno, estrato 5, 150 m², 3 habitaciones, 2 baños, 1 parqueadero, 10 años, piso 4, ascensor, balcón, vigilancia, sin piscina, administración 400.000 COP y distancia 1,2 km. Compara la predicción con la sección 14.

## 5. Entregable
Notebook ejecutado con conclusiones, CSV limpio, enlace al repositorio y enlace a la app desplegada. Justifica decisiones de calidad y evita interpretar la exactitud sobre datos sintéticos como rendimiento comercial. No necesitas Python ni Git instalados localmente.

## 6. Contrato del modelo
La app utiliza 16 predictores, en las unidades y categorías del notebook. El modelo guarda exclusivamente objetos estándar de scikit-learn. No se incluyen scripts externos ni se requieren API keys. No cambies las columnas ni las versiones del modelo sin actualizar la app y las dependencias. Si cambias el preprocesamiento, vuelve a entrenar y exportar el pipeline completo en Colab.
