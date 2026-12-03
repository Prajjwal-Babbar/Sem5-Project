"""Streamlit web interface for the SkinInsight skincare routine recommender."""

import html
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functions.Features import BINARY_KEYS, FEATURE_MAP, LIKERT_MAX, answers_to_profile

# ---------------------------------------------------------------------------
# Questionnaire & Label Configuration
# ---------------------------------------------------------------------------
SCALE_LABELS: dict[int, str] = {
    1: "Strongly disagree",
    2: "Disagree",
    3: "Sometimes / neutral",
    4: "Agree",
    5: "Strongly agree",
}

GOAL_OPTIONS: dict[str, str] = {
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

# User-friendly prompts keyed by FEATURE_MAP keys
QUESTIONS: dict[str, str] = {
    "sensitive": "Does your skin react easily to products, fragrance, or weather?",
    "wrinkles": "Over the past year, have you noticed fine lines, wrinkles, or looser skin on your face?",
    "rare_break": "I rarely get breakouts or skin reactions.",
    "spots": "I often develop sun spots, dark spots, or marks that stay after a pimple heals.",
    "pores": "Without makeup, my pores are clearly visible, especially on my nose and cheeks.",
    "oily_wake": "When I wake up, my face already feels oily, before I have washed it.",
    "dull": "My skin often looks dull or lacks a healthy glow.",
    "dark_circles": "I often have visible dark circles under my eyes.",
    "unexplained_breakout": "I get breakouts or redness that I cannot explain by diet, stress, or products.",
    "even_tone": "My complexion looks even in colour across my face.",
    "radiant": "On a typical day, my skin looks radiant and healthy.",
    "hydrated_wake": "When I wake up, my skin feels hydrated and supple.",
    "rarely_shiny": "My skin rarely looks shiny during the day.",
    "smooth": "When I touch my face, it feels smooth rather than rough or bumpy.",
    "tight_dry_wake": "When I wake up, my skin feels tight, itchy, or dry.",
    "firm": "My skin feels firm and dense rather than thin or soft.",
}

SECTIONS: list[tuple[str, str, list[str]]] = [
    (
        "Sensitivity and reactions",
        "How your skin responds to products and the environment.",
        ["sensitive", "rare_break", "unexplained_breakout"],
    ),
    (
        "Oil and shine",
        "How your skin behaves through the day.",
        ["oily_wake", "rarely_shiny"],
    ),
    (
        "Hydration and comfort",
        "How your skin feels, especially after waking.",
        ["hydrated_wake", "tight_dry_wake"],
    ),
    (
        "Texture and pores",
        "The look and feel of your skin surface.",
        ["pores", "smooth", "firm"],
    ),
    (
        "Tone and radiance",
        "Brightness, evenness, and dark areas.",
        ["dull", "radiant", "even_tone", "dark_circles", "spots"],
    ),
    (
        "Ageing",
        "Fine lines and firmness.",
        ["wrinkles"],
    ),
]

CUSTOM_CSS = """
<style>
.hero {
    background: linear-gradient(135deg, #1F3A5F 0%, #2E5C8A 60%, #7FB0E0 100%);
    padding: 2rem 1.75rem;
    border-radius: 18px;
    color: #ffffff;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 24px rgba(31, 58, 95, 0.18);
}
.hero h1 { color: #ffffff; margin: 0 0 0.4rem 0; font-size: 2.1rem; }
.hero p { margin: 0; opacity: 0.92; font-size: 1.02rem; }
.section-title { font-size: 1.15rem; font-weight: 700; color: #1F3A5F; margin-bottom: 0.1rem; }
.section-sub { font-size: 0.9rem; color: #5b6573; margin-bottom: 0.6rem; }
.result-card {
    background: #F3F6FA;
    color: #1a202c;
    border-left: 5px solid #2E5C8A;
    padding: 1rem 1.2rem;
    border-radius: 12px;
    margin-bottom: 0.8rem;
}
.skin-badge {
    display: inline-block;
    background: #2E5C8A;
    color: #ffffff;
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    font-weight: 600;
    font-size: 1rem;
}
.step-list { margin: 0; padding-left: 1.1rem; }
.step-list li { margin-bottom: 0.35rem; }
</style>
"""


@st.cache_resource(show_spinner="Loading skin analysis model and knowledge base...")
def get_pipeline():
    """Load and cache the ML + RAG routine pipeline across Streamlit reruns."""
    from skin_pipeline import skin_routine_pipeline

    return skin_routine_pipeline


def render_step_card(title: str, steps: list[str]) -> None:
    """Render an escaped HTML card listing routine steps."""
    items = "".join(f"<li>{html.escape(str(step))}</li>" for step in steps) or "<li>No steps listed.</li>"
    st.markdown(
        f'<div class="result-card"><strong>{html.escape(title)}</strong><ul class="step-list">{items}</ul></div>',
        unsafe_allow_html=True,
    )


def render_questionnaire_sections() -> dict[str, int | None]:
    """Render grouped questionnaire sections and return raw user selections."""
    listed = {key for _, _, keys in SECTIONS for key in keys}
    other_keys = [key for key in FEATURE_MAP if key not in listed]
    sections = list(SECTIONS)
    if other_keys:
        sections.append(("Other", "Additional questions.", other_keys))

    answers: dict[str, int | None] = {}
    for title, subtitle, keys in sections:
        valid_keys = [key for key in keys if key in FEATURE_MAP]
        if not valid_keys:
            continue
        with st.container(border=True):
            st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)
            for key in valid_keys:
                prompt = QUESTIONS.get(key, FEATURE_MAP[key])
                if key in BINARY_KEYS:
                    answers[key] = st.radio(
                        prompt,
                        [0, 1],
                        horizontal=True,
                        index=None,
                        format_func=lambda v: "Yes" if v else "No",
                        key=f"q_{key}",
                    )
                else:
                    answers[key] = st.radio(
                        prompt,
                        list(range(1, LIKERT_MAX + 1)),
                        horizontal=True,
                        index=None,
                        format_func=lambda v: f"{v} · {SCALE_LABELS[v]}",
                        key=f"q_{key}",
                    )
    return answers


def render_results(result: dict) -> None:
    """Display the predicted skin type, confidence, AM/PM routine, and warnings."""
    st.divider()
    st.markdown("## Your results")
    st.markdown(
        f'<span class="skin-badge">Skin type: {html.escape(result["skin_type"].title())}</span>',
        unsafe_allow_html=True,
    )
    st.caption(f"Model confidence: {result['confidence']:.0%}")

    routine = result["routine"]
    col1, col2 = st.columns(2)
    with col1:
        render_step_card("☀️ Morning (AM)", routine.get("am", []))
    with col2:
        render_step_card("🌙 Evening (PM)", routine.get("pm", []))

    if routine.get("avoid"):
        render_step_card("🚫 Avoid", routine["avoid"])

    for warning in routine.get("warnings", []):
        st.warning(warning)

    if routine.get("notes"):
        st.info(routine["notes"])


def main() -> None:
    """Configure the Streamlit page and orchestrate the questionnaire workflow."""
    st.set_page_config(page_title="SkinInsight", page_icon="🧴", layout="centered")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero">
            <h1>🧴 SkinInsight</h1>
            <p>Answer a short skin questionnaire, pick your goals, and get a routine built for your skin.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("skin_form", clear_on_submit=False):
        st.markdown("### Step 1 · Skin questionnaire")
        st.caption("For each statement, choose how well it describes your skin over the past month.")
        answers = render_questionnaire_sections()

        st.markdown("### Step 2 · Your goals")
        with st.container(border=True):
            selected_goals = st.multiselect(
                "Which concerns matter most to you right now?",
                list(GOAL_OPTIONS.keys()),
                placeholder="Choose one or more goals",
            )

        st.markdown("### Step 3 · Anything else?")
        with st.container(border=True):
            comments = st.text_area(
                "Allergies, products you already use, or other details",
                placeholder="e.g. I react to fragrance, I use a retinol at night",
                max_chars=500,
            )

        with st.expander("Advanced"):
            user_id = st.text_input("User ID", value="u001")

        submitted = st.form_submit_button("Get my routine", type="primary", use_container_width=True)

    if not submitted:
        return

    unanswered = [QUESTIONS.get(k, FEATURE_MAP[k]) for k, v in answers.items() if v is None]
    if unanswered:
        st.error(f"Please answer all questions. {len(unanswered)} still unanswered.")
        st.stop()

    try:
        profile = answers_to_profile(answers)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    concerns = [GOAL_OPTIONS[g] for g in selected_goals]
    if comments.strip():
        concerns.append(comments.strip())

    with st.spinner("Building your routine..."):
        try:
            pipeline = get_pipeline()
            result = pipeline(profile, concerns=concerns, user_id=user_id.strip() or None)
        except Exception as exc:
            st.error(f"Could not generate routine: {exc}")
            st.stop()

    render_results(result)


if __name__ == "__main__":
    main()
