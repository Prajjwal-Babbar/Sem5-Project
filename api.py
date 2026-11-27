from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from functions.Features import FEATURE_MAP, BINARY_KEYS, LIKERT_MAX, answers_to_profile
from skin_pipeline import skin_routine_pipeline

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # restrict to your frontend URL in production
    allow_methods=["*"],
    allow_headers=["*"],
)

class Submission(BaseModel):
    user_id: str
    concerns: list[str]
    answers: dict[str, int]

@app.get("/questions")
def get_questions():
    return {
        "questions": [
            {
                "key": k,
                "text": v,
                "type": "binary" if k in BINARY_KEYS else "likert",
                "min": 0 if k in BINARY_KEYS else 1,
                "max": 1 if k in BINARY_KEYS else LIKERT_MAX,
            }
            for k, v in FEATURE_MAP.items()
        ]
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/analyze")
def analyze(body: Submission):
    try:
        profile = answers_to_profile(body.answers)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    try:
        return skin_routine_pipeline(profile, concerns=body.concerns, user_id=body.user_id)
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))