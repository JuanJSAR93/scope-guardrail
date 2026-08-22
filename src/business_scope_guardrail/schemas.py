from typing import List, Optional, Dict, Literal, Any
from pydantic import BaseModel, Field, model_validator

class Message(BaseModel):
    role: Literal["system", "user", "assistant"] = Field(
        ...,
        description="Role in conversation (system, user, assistant)"
    )
    content: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Message textual content"
    )

class ClassifyRequest(BaseModel):
    text: Optional[str] = Field(
        None,
        max_length=4000,
        description="Single text string to classify"
    )
    profile_id: Optional[str] = Field(
        None,
        max_length=128,
        description="ID of a pre-registered domain profile (e.g. 'real_estate', 'coffee_shop', 'baby_products')"
    )
    business_scope: Optional[str] = Field(
        None,
        max_length=1000,
        description="Dynamic business scope definition in natural language"
    )
    examples: Optional[Dict[str, List[str]]] = Field(
        None,
        description="Custom few-shot anchor examples per category {'BUSINESS': [...], 'OUT_OF_SCOPE': [...], 'SENSITIVE': [...]}"
    )
    setfit_model_id: Optional[str] = Field(
        None,
        max_length=128,
        description="ID of a registered SetFit classification head"
    )
    candidate_labels: Optional[List[str]] = Field(
        default=["BUSINESS", "OUT_OF_SCOPE", "SENSITIVE"],
        description="Candidate labels"
    )
    messages: Optional[List[Message]] = Field(
        None,
        max_length=50,
        description="Optional conversation history for multi-turn contextual classification"
    )
    session_id: Optional[str] = Field(
        None,
        max_length=128,
        description="Optional session ID"
    )

    @model_validator(mode="after")
    def check_input_present(self):
        if not self.text and not self.messages:
            raise ValueError("Either 'text' or 'messages' must be provided in the request.")
        return self

class ClassifyResponse(BaseModel):
    label: str
    confidence: float
    model: str
    engine: str
    latency_ms: float
    model_loaded: bool
    scores: Optional[Dict[str, float]] = None

class ProfileCreateRequest(BaseModel):
    id: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str = Field(..., min_length=2, max_length=128)
    business_scope: str = Field(..., min_length=5, max_length=1000)
    examples: Optional[Dict[str, List[str]]] = Field(default_factory=dict)
    setfit_model_id: Optional[str] = None

class ProfileResponse(BaseModel):
    id: str
    name: str
    business_scope: str
    examples: Dict[str, List[str]]
    setfit_model_id: Optional[str] = None

class ProfileListResponse(BaseModel):
    profiles: List[ProfileResponse]
    total: int

class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    idle_seconds: float
    idle_timeout: int
    rss_mb: float
    uptime_seconds: float
    registered_profiles: int
    registered_setfit_heads: int
