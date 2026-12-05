from typing import TypedDict


class AgentState(TypedDict, total=False):
    message: str
    messages: list[dict[str, str]]
    today: str
    style: str
    fields: dict
    missing: list[str]
    status: str
    reply: str
    corrections: list[dict]
    verification: dict
    actions: dict
    stages: list[str]
    latency_ms: float | None
    model_metrics: dict
    blocked_input: bool
    extraction_error: bool
