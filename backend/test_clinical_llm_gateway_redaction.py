import pytest

from backend.clinical_llm_gateway import _redact


@pytest.mark.parametrize(
    "text",
    [
        "NHS guidance says exercise and stretches may help.",
        "Ask for an urgent GP appointment or get help from NHS 111 if:",
        "Patient number of visits rose in 2024.",
        "NHS 2019 recommendations",
    ],
)
def test_ordinary_clinical_text_is_not_redacted(text):
    assert _redact(text) == text


@pytest.mark.parametrize(
    "text, leaked",
    [
        ("NHS number: 943 476 5919", "943 476 5919"),
        ("NHS no 9434765919", "9434765919"),
        ("MRN: A12345", "A12345"),
        ("patient id 88231", "88231"),
        ("Chart for FM-CKTD-724Z reviewed", "FM-CKTD-724Z"),
    ],
)
def test_identifiers_are_redacted(text, leaked):
    redacted = _redact(text)
    assert leaked not in redacted
    assert "[REDACTED_PATIENT_ID]" in redacted
