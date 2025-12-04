from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib

# Reemplace esto con su implementación:
class ApiInput(BaseModel):
    features: List[float]

# Reemplace esto con su implementación:
class ApiOutput(BaseModel):
    forecast: float

app = FastAPI()
model = joblib.load("model.joblib")

# Reemplace esto con su implementación:
@app.post("/predict")
async def predict(data: ApiInput) -> ApiOutput:
    # Ajustamos la entrada a una lista de listas (2D) como lo requiere sklearn
    features_2d = [data.features]
    
    # Realizamos la predicción
    result = model.predict(features_2d)[0]
    
    # Retornamos el resultado encapsulado en la clase de salida
    return ApiOutput(forecast=result)
