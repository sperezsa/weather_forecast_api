from fastapi import FastAPI
import pandas as pd
import joblib
import os

app = FastAPI(title="Weather Forecast API")

# 1. Ruta absoluta o relativa al archivo físico del modelo (.pkl)
# Cuando ejecutas 'dvc repro', mlflow guarda el modelo en la carpeta local 'mlartifacts'
# Buscaremos el archivo model.pkl dentro de esa estructura de carpetas.
MODEL_PATH = "src/model.pkl"
# Nota: Si te cuesta encontrar la ruta exacta del .pkl, puedes copiar el archivo 'model.pkl' 
# directamente a la raíz de tu proyecto o a 'src/model.pkl' y apuntar la ruta ahí.

# Cargamos el modelo en memoria al arrancar la API
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None
    print(f"⚠️ Alerta: No se encontró el modelo en {MODEL_PATH}. Asegúrate de subirlo.")

@app.get("/")
def home():
    return {"message": "API de Predicción Meteorológica Activa y Corriendo"}

@app.post("/predict")
def predict(data: dict):
    """
    Recibe un JSON con los datos de prueba. Ejemplo:
    {"latitud":404.168, "longitud":	-37.038, "temp_min_c":18.2, "precipitacion_mm":0.0,"viento_max_kmh":9.2, "rachas_max_kmh":23.0, "weathercode":0, "mes":6, "ciudad_guadarrama":false, "ciudad_madrid":true, "ciudad_torrelodones":false}

    """
    if model is None:
        return {"error": "El modelo no está cargado en el servidor."}
    
    try:
        # Convertimos el diccionario recibido en un DataFrame de Pandas (1 fila)
        df = pd.DataFrame([data])
        
        # Realizamos la predicción con el RandomForest
        prediction = model.predict(df)
        
        return {
            "status": "success",
            "prediction_temp_max": float(prediction[0])
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}