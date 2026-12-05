from data.banking_schema import APPLICABLE_BY_TYPE, FIELDS, required_fields, validate_fields
from src.schemas import Declaration, Fields


def finalize(fields, today, out_of_scope=False, reply=""):
    if out_of_scope:
        return Declaration(status="out_of_scope", fields=Fields(), missing=[], reply=reply)
    errors = validate_fields(fields, today)
    incident = fields.get("incident_type") if "incident_type" not in errors else None
    applicable = APPLICABLE_BY_TYPE.get(incident, FIELDS)
    clean = {key: fields.get(key) if key in applicable and key not in errors else None
             for key in FIELDS}
    missing = [key for key in required_fields(incident) if clean[key] is None]
    return Declaration(status="needs_clarification" if missing else "complete",
                       fields=Fields(**clean), missing=missing, reply=reply)
