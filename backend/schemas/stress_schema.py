from pydantic import BaseModel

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