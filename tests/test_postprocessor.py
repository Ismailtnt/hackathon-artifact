from src.postprocessor import postprocess
from src.schemas import Declaration


def test_provenance_corrections_and_distractor():
    predicted = Declaration.model_validate({
        "status": "complete", "fields": {"full_name": "Alice Test", "cin": "AB99999",
        "amount_mad": 95000, "incident_type": "failed_transfer"}, "missing": [], "reply": ""
    })
    result = postprocess(predicted, [
        "Mon virement de 1.500 DH n'est pas arrivé. Solde 95000 DH. CIN AB12345. "
        "Non pardon, plutôt AB12346. tél : +212 6 12 34 56 78. hier."
    ], "2026-12-05")
    assert result.fields.full_name is None
    assert result.fields.cin == "AB12346"
    assert result.fields.phone == "0612345678"
    assert result.fields.amount_mad == 1500
    assert result.fields.incident_date == "2026-12-04"
