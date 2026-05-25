from schemas.stress_schema import StressInput
from fastapi import FastAPI
from pydantic import BaseModel
from predict import predict_stress
from recommendation import get_recommendation
from chatbot import chatbot_response

app = FastAPI()

# -------------------------------
# INPUT SCHEMA
# -------------------------------

class StressInput(BaseModel):

    anxiety_level: int
    self_esteem: int
    mental_health_history: int
    depression: int
    sleep_quality: int
    study_load: int
    future_career_concerns: int
    social_support: int
    peer_pressure: int
    bullying: int


# -------------------------------
# HOME ROUTE
# -------------------------------

@app.get("/")
def home():

    return {
        "message": "SmartSense FastAPI Backend Running"
    }


# -------------------------------
# PREDICTION ROUTE
# -------------------------------

@app.post("/predict")

def predict(data: StressInput):

    prediction = predict_stress(data.dict())

    recommendations = get_recommendation(prediction)

    return {
        "stress_level": prediction,
        "recommendations": recommendations
    }


# -------------------------------
# CHATBOT ROUTE
# -------------------------------

class ChatInput(BaseModel):

    message: str


@app.post("/chat")

def chat(data: ChatInput):

    response = chatbot_response(data.message)

    return {
        "response": response
    }