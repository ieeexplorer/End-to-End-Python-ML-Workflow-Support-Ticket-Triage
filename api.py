from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path
from features import SupportTicketFeatureEngineer

app = FastAPI(title="Support Ticket Triage API", description="Predict ticket priority from input features")

MODEL_PATH = Path("artifacts/support_ticket_triage_model.joblib")
model = joblib.load(MODEL_PATH)

class TicketInput(BaseModel):
    ticket_id: str
    category: str
    product: str
    channel: str
    customer_tier: str
    ticket_text: str
    affected_users: int
    sla_hours: int
    attachment_count: int
    has_error_code: int

@app.post("/predict")
def predict(ticket: TicketInput):
    try:
        df = pd.DataFrame([ticket.model_dump()])
        pred = model.predict(df)[0]
        # Get probabilities if classifier supports it
        proba = None
        if hasattr(model.best_estimator_.named_steps['classifier'], "predict_proba"):
            proba = model.predict_proba(df).tolist()[0]
        return {"ticket_id": ticket.ticket_id, "predicted_priority": pred, "probabilities": proba}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok"}