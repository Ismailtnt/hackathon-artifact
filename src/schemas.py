from typing import Literal

from pydantic import BaseModel, ConfigDict

Status = Literal["complete", "needs_clarification", "out_of_scope"]
FieldName = Literal["full_name", "cin", "phone", "incident_type", "incident_date",
                    "amount_mad", "card_last4", "city"]


class Fields(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    full_name: str | None = None
    cin: str | None = None
    phone: str | None = None
    incident_type: Literal["lost_card", "stolen_card", "card_swallowed_atm",
                           "unrecognized_transaction", "failed_transfer"] | None = None
    incident_date: str | None = None
    amount_mad: float | None = None
    card_last4: str | None = None
    city: str | None = None


class Declaration(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Status
    fields: Fields
    missing: list[FieldName]
    reply: str


class InputRow(BaseModel):
    id: str
    today: str
    user_turns: list[str]
