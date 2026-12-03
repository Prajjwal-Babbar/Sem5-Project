"""Core ML classification, dual-RAG retrieval, and Gemini routine generation pipeline."""

import json
import re
from pathlib import Path

import chromadb
import joblib
import pandas as pd
from chromadb.utils import embedding_functions

from llm import call_llm

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "skin_type_rf.pkl"
CHROMA_PATH = BASE_DIR / "chroma_db"

# Load trained Random Forest classifier and its expected feature order
model = joblib.load(MODEL_PATH)
FEATURES = list(model.feature_names_in_)

# Connect to persistent ChromaDB collections (static knowledge + per-user history)
client = chromadb.PersistentClient(path=str(CHROMA_PATH))
embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
static_collection = client.get_or_create_collection(
    "skininsight_skincare",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"},
)
dynamic_collection = client.get_or_create_collection(
    "skininsight_user_history",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"},
)

INGREDIENT_GUIDE: dict[str, list[str]] = {
    "oily": ["salicylic acid (cleanser or toner)", "niacinamide", "gel moisturizer", "clay mask (1x per week)"],
    "acne": ["salicylic acid (BHA)", "benzoyl peroxide (spot treatment)", "non-comedogenic moisturizer"],
    "combination": ["gentle gel cleanser", "niacinamide", "lightweight moisturizer"],
    "dry": ["hyaluronic acid", "ceramide moisturizer", "cream cleanser"],
    "sensitive": ["fragrance-free products", "centella asiatica", "avoid strong acids"],
    "normal": ["gentle cleanser", "vitamin C (AM)", "moisturizer", "SPF 30+"],
}

CONFLICTS: set[tuple[str, str]] = {
    ("retinol", "aha"),
    ("retinol", "bha"),
    ("benzoyl peroxide", "retinol"),
    ("vitamin c", "niacinamide"),
}


class ChromaRetriever:
    """Thin wrapper for querying a ChromaDB collection with optional user scoping."""

    def __init__(self, collection, k: int = 4):
        self.collection = collection
        self.k = k

    def invoke(self, query: str, user_id: str | None = None) -> list[str]:
        """Return top-k matching document texts, optionally filtered by user_id."""
        count = self.collection.count()
        if count == 0:
            return []
        where = {"user_id": user_id} if user_id else None
        results = self.collection.query(
            query_texts=[query],
            n_results=min(self.k, count),
            where=where,
        )
        docs = results.get("documents") or []
        return docs[0] if docs else []


static_retriever = ChromaRetriever(static_collection, k=4)
dynamic_retriever = ChromaRetriever(dynamic_collection, k=4)


def _to_dataframe(profile: dict[str, int]) -> pd.DataFrame:
    """Convert a validated profile dict into a single-row DataFrame matching model features."""
    return pd.DataFrame([profile])[FEATURES]


def predict_skin_type(profile: dict[str, int]) -> str:
    """Predict the most likely skin type label for a profile."""
    return str(model.predict(_to_dataframe(profile))[0])


def predict_proba(profile: dict[str, int]) -> dict[str, float]:
    """Return rounded class probabilities keyed by skin type label."""
    probs = model.predict_proba(_to_dataframe(profile))[0].round(3)
    return {str(label): float(prob) for label, prob in zip(model.classes_, probs)}


def retrieve_context(
    skin_type: str,
    concerns: list[str],
    user_id: str | None = None,
    k: int = 4,
) -> dict[str, list[str]]:
    """Query both the static skincare knowledge base and user-specific history."""
    concern_text = f", concerns: {', '.join(concerns)}" if concerns else ""
    query = f"skincare routine for {skin_type} skin{concern_text}"
    return {
        "static": static_retriever.invoke(query)[:k],
        "dynamic": dynamic_retriever.invoke(query, user_id=user_id)[:k] if user_id else [],
    }


def ingredient_hints(skin_type: str, concerns: list[str]) -> list[str]:
    """Collect deduplicated ingredient suggestions for the predicted type and concerns."""
    hints = list(INGREDIENT_GUIDE.get(skin_type.lower(), []))
    for concern in concerns:
        hints.extend(INGREDIENT_GUIDE.get(concern.lower(), []))
    return list(dict.fromkeys(hints))


def check_conflicts(steps: list[str]) -> list[str]:
    """Flag incompatible active ingredient pairings present across routine steps."""
    lowered = [step.lower() for step in steps]
    return [
        f"Avoid combining {a} and {b} in the same routine."
        for a, b in CONFLICTS
        if any(a in step for step in lowered) and any(b in step for step in lowered)
    ]


def _parse_routine_json(raw: str | None) -> dict:
    """Extract and normalize the structured routine JSON returned by the LLM."""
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


def build_routine(skin_type: str, context: dict[str, list[str]], concerns: list[str]) -> dict:
    """Generate a personalized AM/PM routine via Gemini and run safety conflict checks."""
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
    routine = _parse_routine_json(call_llm(prompt))
    routine["warnings"] = check_conflicts(routine["am"] + routine["pm"])
    return routine


def skin_routine_pipeline(
    profile: dict[str, int],
    concerns: list[str],
    user_id: str | None = None,
) -> dict:
    """Run end-to-end skin classification, RAG context retrieval, and routine generation."""
    probs = predict_proba(profile)
    skin_type = max(probs, key=probs.get)
    context = retrieve_context(skin_type, concerns, user_id)
    routine = build_routine(skin_type, context, concerns)
    return {
        "skin_type": skin_type,
        "confidence": probs[skin_type],
        "routine": routine,
        "sources": {
            "static_count": len(context["static"]),
            "dynamic_count": len(context["dynamic"]),
        },
    }
