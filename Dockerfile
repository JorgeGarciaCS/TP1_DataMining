# Imagen de inferencia: solo código + artefactos del modelo (no incluye datos de entrenamiento).
FROM python:3.11-slim
WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY models/ models/
COPY data/sample/ data/sample/
COPY .streamlit/ .streamlit/
# Solo la figura que muestra la pestaña "Sobre el modelo" (el resto de reports/ no entra en la imagen)
COPY reports/tf1/figures/calibracion.png reports/tf1/figures/
EXPOSE 8501 8000
# Por defecto la app; para la API: docker run -p 8000:8000 <img> uvicorn api.main:app --host 0.0.0.0 --port 8000
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
