from typing import Any
import numpy as np
import pandas as pd

from schemas import SuggestionItem

# Actionable student/institutional levers: (direction, target_benchmark, suggestion_text)
ACTIONABLE_RULES: dict[str, tuple[str, Any, str]] = {
    "Attendance": (
        "higher",
        90,
        "Trigger attendance intervention; raise class attendance toward 90%+.",
    ),
    "Hours_Studied": (
        "higher",
        25,
        "Increase structured weekly study time toward 24–26 hours/week.",
    ),
    "Tutoring_Sessions": (
        "higher",
        3,
        "Enroll in 2–3 weekly peer or faculty tutoring sessions.",
    ),
    "Access_to_Resources": (
        "category",
        "High",
        "Provide library, lab, or digital study-kit access ('High').",
    ),
    "Parental_Involvement": (
        "category",
        "High",
        "Schedule structured parent-teacher progress check-ins ('High').",
    ),
    "Motivation_Level": (
        "category",
        "High",
        "Set weekly milestone goals with an academic mentor ('High').",
    ),
    "Peer_Influence": (
        "category",
        "Positive",
        "Connect student with a positive peer study group.",
    ),
    "Internet_Access": (
        "category",
        "Yes",
        "Arrange on-campus Wi-Fi or computer lab study hours.",
    ),
    "Extracurricular_Activities": (
        "category",
        "Yes",
        "Encourage balanced participation in one structured club or activity.",
    ),
    "Physical_Activity": (
        "higher",
        4,
        "Add regular physical activity (3–4 sessions/week) to support focus.",
    ),
    "Previous_Scores": (
        "higher",
        80,
        "Assign foundational bridge modules to close prerequisite knowledge gaps.",
    ),
}


def classify_risk(predicted_score: float) -> str:
    if predicted_score < 64.0:
        return "CRITICAL RISK"
    if predicted_score < 68.0:
        return "MODERATE RISK"
    return "ON TRACK"


def generate_interventions(
    model: Any,
    student_df: pd.DataFrame,
    student_payload: dict[str, Any],
    base_score: float,
    importance_map: dict[str, float],
    top_n: int = 4,
    min_gain: float = 0.2,
) -> list[SuggestionItem]:
    """Run a batched what-if simulation on suboptimal actionable features."""
    sim_rows: list[pd.DataFrame] = []
    candidate_meta: list[tuple[str, Any, Any, str]] = []

    for feature, (direction, target_val, advice) in ACTIONABLE_RULES.items():
        if feature not in student_df.columns:
            continue

        curr_val = student_payload[feature]
        needs_fix = (
            (direction == "higher" and curr_val < target_val)
            or (direction == "category" and curr_val != target_val)
        )

        if needs_fix:
            modified_row = student_df.copy()
            modified_row[feature] = target_val
            sim_rows.append(modified_row)
            candidate_meta.append((feature, curr_val, target_val, advice))

    if not sim_rows:
        return []

    # Single vectorized inference call for all candidate what-if scenarios
    sim_batch = pd.concat(sim_rows, ignore_index=True)
    sim_scores = np.clip(model.predict(sim_batch), 0.0, 100.0)

    suggestions: list[SuggestionItem] = []
    for (feature, curr_val, target_val, advice), new_score in zip(candidate_meta, sim_scores):
        gain = float(new_score - base_score)
        if gain >= min_gain:
            suggestions.append(
                SuggestionItem(
                    feature=feature,
                    current_value=curr_val,
                    target_value=target_val,
                    importance_score=round(float(importance_map.get(feature, 0.0)), 4),
                    estimated_mark_gain=round(gain, 2),
                    recommendation=advice,
                )
            )

    suggestions.sort(
        key=lambda item: (item.estimated_mark_gain, item.importance_score),
        reverse=True,
    )
    return suggestions[:top_n]