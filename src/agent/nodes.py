import re
from datetime import date

from src.llm import LLMError
from src.offline import INJECTION, candidates, language, reply_for
from src.validators import finalize


def prepare(state):
    text = state["message"].strip()
    if not text or len(text) > 8000:
        raise ValueError("Enter a message of 1 to 8,000 characters.")
    today = state.get("today") or date.today().isoformat()
    date.fromisoformat(today)
    prior = state.get("messages", [])
    style = language(text)
    if style == "french" and len(re.findall(r"[^\W\d_]+", text)) < 3:
        style = state.get("style", style)
    return {"message": text, "today": today, "style": style, "stages": ["input"],
            "messages": [*prior, {"role": "user", "content": text}],
            "blocked_input": bool(re.search(INJECTION, text, re.I)),
            "extraction_error": False, "latency_ms": None, "model_metrics": {}}


def extract_turn(state, extractor):
    previous = state.get("fields", {})
    requested = next(iter(state.get("missing", [])), None)
    verification = state.get("verification", {})
    if verification.get("status") in {"retry", "pending"}:
        requested = verification.get("field") or requested
    text = state["message"]
    today = state["today"]
    if state["blocked_input"]:
        declaration = finalize(previous, today, out_of_scope=not previous.get("incident_type"))
        return {**declaration.model_dump(), "stages": [*state["stages"], "input_rejected"]}

    local = candidates(text, today, requested)
    try:
        if hasattr(extractor, "extract_conversation"):
            turns = [entry["content"] for entry in state["messages"]
                     if entry["role"] == "user" and not re.search(INJECTION, entry["content"], re.I)]
            model, metrics = extractor.extract_conversation(turns[-6:], today, requested)
        else:
            model, metrics = extractor.extract([text], today, requested)
    except LLMError:
        declaration = finalize(previous, today, out_of_scope=not previous.get("incident_type"))
        return {**declaration.model_dump(), "extraction_error": True,
                "stages": [*state["stages"], "provider_error"]}
    proposed = model.fields.model_dump(exclude_none=True)
    # A field-only follow-up can be understood from the preceding question.
    if previous.get("incident_type") or proposed.get("incident_type") or local.get("incident_type"):
        proposed.update(local)
        declaration = finalize({**previous, **proposed}, today)
    else:
        declaration = finalize({}, today, out_of_scope=True)

    corrections = [
        {"field": key, "previous": previous[key], "value": value}
        for key, value in declaration.fields.model_dump(exclude_none=True).items()
        if previous.get(key) is not None and previous[key] != value
    ]
    return {**declaration.model_dump(), "latency_ms": metrics.latency_ms,
            "model_metrics": {"prompt_tokens": metrics.prompt_tokens,
                              "completion_tokens": metrics.completion_tokens,
                              "valid_json": metrics.valid_json},
            "corrections": [*state.get("corrections", []), *corrections],
            "stages": [*state["stages"], "extract", "validate"]}


ERROR_REPLIES = {
    "french": "Le service d’extraction est indisponible. Pouvez-vous réessayer ?",
    "arabizi": "Service ma khddamch daba. 3afak 3awed 7awel.",
    "arabic": "الخدمة ما خداماش دابا. عافاك عاود حاول.",
}


def respond(state):
    from src.schemas import Declaration

    declaration = Declaration.model_validate({key: state[key] for key in ("status", "fields", "missing", "reply")})
    style = state["style"]
    if state["extraction_error"]:
        reply = ERROR_REPLIES[style]
    else:
        reply = state.get("reply") or reply_for(declaration, style)
    return {"reply": reply, "stages": [*state["stages"], "reply"],
            "messages": [*state["messages"], {"role": "assistant", "content": reply}]}
