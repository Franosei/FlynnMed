from backend.rag_system import RAGEngine


def test_clinical_evidence_trail_lists_only_sources_cited_in_answer():
    answer = "## Prioritized Decision\nUse the urgent pathway [S2]."
    sources = [
        {"source_id": "S1", "title": "Reviewed but unused", "journal": "NICE"},
        {"source_id": "S2", "title": "Stroke guidance", "journal": "NICE"},
    ]

    result = RAGEngine._append_clinical_evidence_trail(
        answer, sources, "healthcare_professional"
    )

    assert "## Evidence Used" in result
    assert "[S2] NICE: Stroke guidance" in result
    assert "Reviewed but unused" not in result


def test_patient_answer_receives_plain_language_source_trail():
    answer = "Guidance [S1]."
    sources = [
        {
            "source_id": "S1",
            "title": "Source",
            "authority": "NICE",
            "year": "2025",
            "tier_label": "Tier 1",
        }
    ]

    result = RAGEngine._append_clinical_evidence_trail(answer, sources, "patient")

    assert "## Sources Behind This Answer" in result
    assert "[S1] NICE: Source (2025)" in result
    assert "Tier 1" not in result


def test_evidence_trail_does_not_list_uncited_literature():
    answer = "Supported advice [S2]."
    sources = [
        {"source_id": "S1", "title": "Unused review"},
        {"source_id": "S2", "title": "Used guideline"},
    ]

    result = RAGEngine._append_clinical_evidence_trail(answer, sources, "nurse")

    assert "Used guideline" in result
    assert "Unused review" not in result
