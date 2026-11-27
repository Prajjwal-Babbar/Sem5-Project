import json
import re
from pathlib import Path

import joblib
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions

from llm import call_llm

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "skin_type_rf.pkl"
CHROMA_PATH = BASE_DIR / "chroma_db"

model = joblib.load(MODEL_PATH)
FEATURES = list(model.feature_names_in_)

client = chromadb.PersistentClient(path=str(CHROMA_PATH))
embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
dynamic_collection = client.get_or_create_collection(
    "skininsight_user_history",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"},
)
static_collection = client.get_or_create_collection(
    "skininsight_skincare",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"},
)

class ChromaRetriever:
    def __init__(self, collection, k: int = 4):
        self.collection = collection
        self.k = k

    def invoke(self, query: str, user_id: str | None = None) -> list[str]:
        count = self.collection.count()
        if count == 0:
            return []
        where = {"user_id": user_id} if user_id else None
        res = self.collection.query(
            query_texts=[query],
            n_results=min(self.k, count),
            where=where,
        )
        docs = res.get("documents") or []
        return docs[0] if docs else []

static_retriever = ChromaRetriever(static_collection, k=4)
dynamic_retriever = ChromaRetriever(dynamic_collection, k=4)

print("Retrievers ready")

def predict_skin_type(profile: dict) -> str:
    row = pd.DataFrame([profile])[FEATURES]
    return model.predict(row)[0]

def predict_proba(profile: dict) -> dict:
    row = pd.DataFrame([profile])[FEATURES]
    return dict(zip(model.classes_, model.predict_proba(row)[0].round(3)))

def retrieve_context(skin_type: str, concerns: list[str], user_id: str | None = None, k: int = 4):
    concern_text = f", concerns: {', '.join(concerns)}" if concerns else ""
    query = f"skincare routine for {skin_type} skin{concern_text}"
    return {
        "static": static_retriever.invoke(query)[:k],
        "dynamic": dynamic_retriever.invoke(query, user_id=user_id)[:k] if user_id else [],
    }

INGREDIENT_GUIDE = {
    "oily": ["salicylic acid (cleanser or toner)", "niacinamide", "gel moisturizer", "clay mask (1x per week)"],
    "acne": ["salicylic acid (BHA)", "benzoyl peroxide (spot treatment)", "non-comedogenic moisturizer"],
    "combination": ["gentle gel cleanser", "niacinamide", "lightweight moisturizer"],
    "dry": ["hyaluronic acid", "ceramide moisturizer", "cream cleanser"],
    "sensitive": ["fragrance-free products", "centella asiatica", "avoid strong acids"],
    "normal": ["gentle cleanser", "vitamin C (AM)", "moisturizer", "SPF 30+"],
}

def ingredient_hints(skin_type: str, concerns: list[str]) -> list[str]:
    hints = list(INGREDIENT_GUIDE.get(skin_type.lower(), []))
    for c in concerns:
        hints += INGREDIENT_GUIDE.get(c.lower(), [])
    return list(dict.fromkeys(hints))  # remove duplicates, keep order

CONFLICTS = {
    ("retinol", "aha"), 
    ("retinol", "bha"),
    ("benzoyl peroxide", "retinol"),
    ("vitamin c", "niacinamide")
}

def check_conflicts(steps: list[str]) -> list[str]:
    warnings = []
    lowered = [s.lower() for s in steps]
    for a, b in CONFLICTS:
        if any(a in s for s in lowered) and any(b in s for s in lowered):
            warnings.append(f"Avoid combining {a} and {b} in the same routine.")
    return warnings

def _parse_routine_json(raw: str | None) -> dict:
    if not raw:
        raise RuntimeError("LLM returned an empty response.")
    cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
    try:
        routine = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise ValueError(f"LLM response did not contain valid JSON: {cleaned[:200]}")
        routine = json.loads(match.group(0))
    routine.setdefault("am", [])
    routine.setdefault("pm", [])
    routine.setdefault("avoid", [])
    routine.setdefault("notes", "")
    return routine

def build_routine(skin_type: str, context: dict, concerns: list[str]) -> dict:
    hints = ingredient_hints(skin_type, concerns)
    prompt = f"""
Skin type: {skin_type}
Concerns: {concerns}
Recommended ingredients for this profile: {hints}
Knowledge base: {context['static']}
User history: {context['dynamic']}

Build a routine using the recommended ingredients where they fit.
If the profile is oily or acne-prone, include salicylic acid in the PM cleanser or toner.
Return JSON only with keys: am (list of steps), pm (list of steps), avoid (list), notes (string).
Keep each step short.
"""
    raw = call_llm(prompt)
    routine = _parse_routine_json(raw)
    routine["warnings"] = check_conflicts(routine.get("am", []) + routine.get("pm", []))
    return routine

def skin_routine_pipeline(profile: dict, concerns: list[str], user_id: str | None = None):
    skin_type = predict_skin_type(profile)
    probs = predict_proba(profile)
    context = retrieve_context(skin_type, concerns, user_id)
    routine = build_routine(skin_type, context, concerns)
    return {
        "skin_type": skin_type,
        "confidence": probs[skin_type],
        "routine": routine,
        "sources": {"static_count": len(context["static"]), "dynamic_count": len(context["dynamic"])},
    }
