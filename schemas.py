from typing import Literal, Union
from pydantic import BaseModel, ConfigDict, Field


class StudentInput(BaseModel):
    """Exact 16-feature payload matching the trained scikit-learn Pipeline."""

    Hours_Studied: int = Field(..., ge=1, le=44, description="Weekly study hours (1–44)")
    Attendance: int = Field(..., ge=0, le=100, description="Class attendance percentage (0–100)")
    Previous_Scores: int = Field(..., ge=0, le=100, description="Prior exam score (0–100)")
    Tutoring_Sessions: int = Field(..., ge=0, le=10, description="Tutoring sessions per week (0–10)")
    Physical_Activity: int = Field(..., ge=0, le=7, description="Physical activity sessions per week (0–7)")
    Parental_Involvement: Literal["Low", "Medium", "High"]
    Access_to_Resources: Literal["Low", "Medium", "High"]
    Extracurricular_Activities: Literal["Yes", "No"]
    Motivation_Level: Literal["Low", "Medium", "High"]
    Internet_Access: Literal["Yes", "No"]
    Family_Income: Literal["Low", "Medium", "High"]
    Teacher_Quality: Literal["Low", "Medium", "High"]
    Peer_Influence: Literal["Negative", "Neutral", "Positive"]
    Learning_Disabilities: Literal["Yes", "No"]
    Parental_Education_Level: Literal["High School", "College", "Postgraduate"]
    Distance_from_Home: Literal["Near", "Moderate", "Far"]

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "Hours_Studied": 12,
                "Attendance": 68,
                "Previous_Scores": 62,
                "Tutoring_Sessions": 0,
                "Physical_Activity": 1,
                "Parental_Involvement": "Low",
                "Access_to_Resources": "Low",
                "Extracurricular_Activities": "No",
                "Motivation_Level": "Low",
                "Internet_Access": "Yes",
                "Family_Income": "Medium",
                "Teacher_Quality": "Medium",
                "Peer_Influence": "Negative",
                "Learning_Disabilities": "No",
                "Parental_Education_Level": "High School",
                "Distance_from_Home": "Moderate",
            }
        },
    )


class SuggestionItem(BaseModel):
    feature: str
    current_value: Union[int, float, str]
    target_value: Union[int, float, str]
    importance_score: float
    estimated_mark_gain: float
    recommendation: str


class PredictionResponse(BaseModel):
    predicted_exam_score: float = Field(..., ge=0.0, le=100.0)
    risk_status: Literal["CRITICAL RISK", "MODERATE RISK", "ON TRACK"]
    suggestions: list[SuggestionItem]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    expected_features: int