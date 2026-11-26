import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
from functions.Features import FEATURE_MAP, BINARY_KEYS, LIKERT_MAX, answers_to_profile
from skin_pipeline import skin_routine_pipeline

# Friendly labels for the 1-5 scale
SCALE_LABELS = {
    1: "Strongly disagree",
    2: "Disagree",
    3: "Neutral",
    4: "Agree",
    5: "Strongly agree",
}

# Goal label shown to the user -> concern key used by INGREDIENT_GUIDE
GOAL_OPTIONS = {
    "Clear acne or breakouts": "acne",
    "Reduce oiliness": "oily",
    "Hydrate dry skin": "dry",
    "Calm redness or sensitivity": "sensitive",
    "Fade dark spots": "dark spots",
    "Reduce wrinkles or firmness": "anti-aging",
    "Even out skin tone": "even tone",
    "Minimise pores": "pores",
    "Brighten dull skin": "dullness",
}

st.set_page_config(page_title="SkinInsight", page_icon="🧴", layout="centered")
st.title("SkinInsight")
st.write("Answer the questions, tell us your goals, and get a skincare routine.")

with st.form("skin_form"):
    # Section 1: ML questionnaire
    st.header("1. Skin questionnaire")
    st.caption("Rate how well each statement describes your skin.")
    answers = {}
    for key, text in FEATURE_MAP.items():
        if key in BINARY_KEYS:
            answers[key] = st.radio(
                text, [0, 1], horizontal=True,
                format_func=lambda v: "Yes" if v else "No",
                key=f"q_{key}",
            )
        else:
            answers[key] = st.radio(
                text, list(range(1, LIKERT_MAX + 1)), horizontal=True,
                format_func=lambda v: f"{v} - {SCALE_LABELS[v]}",
                key=f"q_{key}",
                index=None,
            )

    # Section 2: goals (feeds the dynamic RAG and routine)
    st.header("2. Your goals")
    selected_goals = st.multiselect("What do you want your routine to focus on?",
                                    list(GOAL_OPTIONS.keys()))

    # Section 3: extra comments (feeds the dynamic RAG and routine)
    st.header("3. Anything else?")
    comments = st.text_area(
        "Share any allergies, products you already use, or other details",
        placeholder="e.g. I react to fragrance, I use a retinol at night",
        max_chars=500,
    )

    user_id = st.text_input("User ID", value="u001")
    submitted = st.form_submit_button("Get my routine", type="primary")

if submitted:
    # Any unanswered Likert question stays None, so catch it before the pipeline
    unanswered = [FEATURE_MAP[k] for k, v in answers.items() if v is None]
    if unanswered:
        st.error(f"Please answer all questions. Missing: {len(unanswered)}")
        st.stop()

    try:
        profile = answers_to_profile(answers)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    # Combine goals and comments into the concerns list used by the pipeline
    concerns = [GOAL_OPTIONS[g] for g in selected_goals]
    if comments.strip():
        concerns.append(comments.strip())

    with st.spinner("Building your routine..."):
        result = skin_routine_pipeline(profile, concerns=concerns, user_id=user_id)

    st.divider()
    st.subheader(f"Skin type: {result['skin_type'].title()}")
    st.caption(f"Model confidence: {result['confidence']:.2f}")

    routine = result["routine"]
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**AM**")
        for step in routine.get("am", []):
            st.write(f"- {step}")
    with col2:
        st.markdown("**PM**")
        for step in routine.get("pm", []):
            st.write(f"- {step}")

    if routine.get("avoid"):
        st.markdown("**Avoid**")
        for item in routine["avoid"]:
            st.write(f"- {item}")

    for w in routine.get("warnings", []):
        st.warning(w)

    if routine.get("notes"):
        st.info(routine["notes"])