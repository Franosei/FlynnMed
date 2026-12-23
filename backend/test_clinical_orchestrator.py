from types import SimpleNamespace

from backend.clinical_orchestrator import AgenticRetrievalLoop, ClinicalOrchestrator
from backend.context_graph import build_context_graph
from backend.intent_risk_classifier import IntentClassification


class _FakeMemory:
    def search(self, query, user, hypothetical_passage=""):
        return []

    def add_entries(self, entries):
        pass


class _FakePubMed:
    def search_article_records(self, query, n, *, refresh=False):
        return []


class _FakeOfficialGuidance:
    def search(self, queries, top_k, preferred=None, *, refresh=False, deadline=None):
        return []


class _FakeQueryExpander:
    def expand(self, question):
        return []

    def expand_with_patient_context(self, question, history_context):
        return []


class _FakeModeration:
    def decide(self, question, role_key=None):
        return False, "", "", {}


_AMBIGUOUS_INTENT = IntentClassification(
    intent_category="general_info",
    risk_level="routine",
    pathway_hint="general_triage",
    ambiguous_term_detected=True,
    ambiguous_term="peak flow",
    ambiguity_clarifying_question="Was your peak flow measured with a breathing device or during a urine flow test?",
    ambiguity_reply_options=[
        {
            "display": "Breathing test",
            "prompt": "My peak flow was measured with a breathing/asthma peak flow meter -- what does my reading mean?",
        },
        {
            "display": "Urine flow test",
            "prompt": "My peak flow was measured during a urology urine flow test (uroflowmetry) -- what does my reading mean?",
        },
    ],
)


def _build_orchestrator(monkeypatch) -> ClinicalOrchestrator:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    return ClinicalOrchestrator(
        memory=_FakeMemory(),
        pubmed=_FakePubMed(),
        official_guidance=_FakeOfficialGuidance(),
        llm=object(),
        query_expander=_FakeQueryExpander(),
        moderation=_FakeModeration(),
    )


def test_stroke_prescreen_routes_patient_and_nurse_before_retrieval(monkeypatch):
    orchestrator = _build_orchestrator(monkeypatch)
    question = "My dad suddenly cannot lift one arm and what he says sounds garbled."
    for role, expected_action in (
        ("patient", "call 999"),
        ("nurse", "activate your local emergency stroke pathway now"),
    ):
        bundle = orchestrator.prescreen_crisis(question, None, {"role": role}, [])
        assert bundle["payload"]["trace"]["retrieval_mode"] == "crisis_escalation"
        assert expected_action in bundle["payload"]["answer_markdown"].lower()


def test_clinical_starter_asks_for_the_presentation_without_searching(monkeypatch):
    orchestrator = _build_orchestrator(monkeypatch)

    def unexpected_call(*args, **kwargs):
        raise AssertionError("Case intake needs no classification or retrieval")

    monkeypatch.setattr(orchestrator.intent_classifier, "classify", unexpected_call)
    monkeypatch.setattr(AgenticRetrievalLoop, "run", unexpected_call)
    bundle = orchestrator.prepare_bundle(
        question="Talk through a clinical presentation with me.", user=None,
        user_profile={"role": "nurse"}, longitudinal_memory_summary="",
    )

    assert bundle["payload"]["trace"]["retrieval_mode"] == "case_intake"
    assert "presenting concern" in bundle["payload"]["answer_markdown"]


def test_sore_throat_fallback_keeps_unrelated_chart_entries_out(monkeypatch):
    orchestrator = _build_orchestrator(monkeypatch)
    orchestrator.intent_classifier.classify = lambda *a, **kw: IntentClassification(
        intent_category="symptom_triage", risk_level="routine", pathway_hint="general_triage",
    )
    monkeypatch.setattr(AgenticRetrievalLoop, "run", lambda *args, **kwargs: {})
    question = "I have been developing severe sore throat and some minor headaches"
    conditions = [{"name": "Asthma", "status": "active"}, {"name": "Type 2 diabetes"}]
    graph = build_context_graph(
        question=question, conditions=conditions,
        relationships=[{
            "source_name": "Metformin", "relation": "taken_for", "target_name": "Type 2 diabetes",
        }],
    )
    bundle = orchestrator.prepare_bundle(
        question=question, user=None, user_profile={"role": "patient"},
        longitudinal_memory_summary="", conditions=conditions, context_graph=graph,
    )

    answer = bundle["payload"]["answer_markdown"]
    assert "swallow fluids and saliva" in answer
    assert "nhs.uk/symptoms/sore-throat/" in answer
    assert "asthma" not in answer.lower()
    assert "metformin" not in answer.lower()


def test_answer_context_uses_relevant_dated_history_from_multiple_record_types(monkeypatch):
    orchestrator = _build_orchestrator(monkeypatch)
    graph = build_context_graph(
        question="What should I discuss at my next migraine review?",
        symptom_logs=[{"symptom": "Migraine", "logged_for": "2024-10-01", "notes": "Started during a night shift"}]
        + [{"symptom": "Back pain"}] * 25,
        clinical_notes=[
            {"created_at": "2024-10-02T09:00:00Z", "assessment": "Migraine pattern after a rota change"},
            {"created_at": "2024-10-04T09:00:00Z", "assessment": "Back pain after lifting"},
        ],
        care_plans=[{"title": "Migraine tracking", "status": "active", "gp_prep_summary": "Review shift pattern"}],
    )
    context = orchestrator._build_role_context(
        combined_sources=[], personal_context=[], policy_decision=SimpleNamespace(context_notes=[]),
        pathway_context=None, clinical_decision=None, context_graph=graph,
    )

    assert "2024-10-01" in context and "night shift" in context
    assert "prior clinical note: 2024-10-02" in context and "rota change" in context
    assert "saved care plan: Migraine tracking (active" in context
    assert "Back pain" not in context


def test_same_question_is_grounded_in_each_chart_when_evidence_is_unavailable(monkeypatch):
    orchestrator = _build_orchestrator(monkeypatch)
    orchestrator.intent_classifier.classify = lambda *a, **kw: IntentClassification(
        intent_category="general_info", risk_level="routine", pathway_hint="general_triage"
    )
    monkeypatch.setattr(AgenticRetrievalLoop, "run", lambda *args, **kwargs: {})
    question = "Can this peak flow from my chart tell me whether I have asthma?"

    def response(kind, value, unit):
        bundle = orchestrator.prepare_bundle(
            question=question,
            user=None,
            user_profile={},
            longitudinal_memory_summary="",
            vitals=[{"type": kind, "value": value, "unit": unit}],
        )
        return bundle["payload"]["answer_markdown"]

    urinary = response("peak_urinary_flow_rate", "12", "mL/s")
    respiratory = response("peak_expiratory_flow", "260", "L/min")
    assert "12 mL/s" in urinary and "cannot tell us whether" in urinary
    assert "260 L/min" in respiratory and "12 mL/s" not in respiratory
    assert "couldn't verify enough evidence" in respiratory


def test_longitudinal_medication_followup_uses_timing_and_audience(monkeypatch):
    orchestrator = _build_orchestrator(monkeypatch)
    orchestrator.intent_classifier.classify = lambda *a, **kw: IntentClassification(
        intent_category="medication_query", risk_level="routine", pathway_hint="medications"
    )
    observed_topics = []

    def no_sources(self, **kwargs):
        observed_topics.append(kwargs["medicine_topic"])
        assert kwargs["question_medications"] == ["ramipril"]
        return {}

    monkeypatch.setattr(AgenticRetrievalLoop, "run", no_sources)
    question = "Does that change what is most likely, and what should I say?"

    def response(role, history):
        result = orchestrator.prepare_bundle(
            question=question,
            user=None,
            user_profile={"role": role},
            longitudinal_memory_summary="",
            medications=[{"name": "ramipril"}],
            chat_history=[{"role": "user", "content": history}],
        )
        return result["payload"]["answer_markdown"]

    patient = response("patient", "My cough started one week after my first ramipril dose.")
    nurse = response("nurse", "The chart records the cough before the first ramipril dose.")
    assert observed_topics == ["cough", "cough"]
    assert "timing alone does not establish" in patient
    assert "speak to the care team" in patient
    assert "cannot explain its original onset" in nurse
    assert "In handover" in nurse


def test_ambiguous_routine_question_short_circuits_before_retrieval(monkeypatch):
    orchestrator = _build_orchestrator(monkeypatch)
    orchestrator.intent_classifier.classify = lambda *a, **kw: _AMBIGUOUS_INTENT

    def _fail_if_called(self, *a, **kw):
        raise AssertionError(
            "AgenticRetrievalLoop.run should not be called when ambiguity gate fires"
        )

    monkeypatch.setattr(AgenticRetrievalLoop, "run", _fail_if_called)

    bundle = orchestrator.prepare_bundle(
        question="What is my peak flow level and what does it mean?",
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
    )

    assert bundle["kind"] == "final"
    payload = bundle["payload"]
    assert payload["follow_up_questions"] == _AMBIGUOUS_INTENT.ambiguity_reply_options
    assert payload["trace"]["retrieval_mode"] == "clarification_requested"
    assert payload["trace"]["ambiguous_term"] == "peak flow"
    assert "Was your peak flow measured" in payload["answer_markdown"]


def test_ambiguity_flag_is_ignored_when_risk_level_is_urgent(monkeypatch):
    orchestrator = _build_orchestrator(monkeypatch)
    urgent_intent = IntentClassification(
        intent_category="symptom_triage",
        risk_level="urgent",
        pathway_hint="general_triage",
        ambiguous_term_detected=True,
        ambiguous_term="peak flow",
        ambiguity_clarifying_question="Was your peak flow measured with a breathing device or during a urine flow test?",
        ambiguity_reply_options=[
            {"display": "Breathing test", "prompt": "breathing prompt"},
            {"display": "Urine flow test", "prompt": "urine prompt"},
        ],
    )
    orchestrator.intent_classifier.classify = lambda *a, **kw: urgent_intent

    def _empty_run(self, *a, **kw):
        return {
            "collected_sources": [],
            "personal_context": [],
            "trial_results": [],
            "tool_calls_made": [],
        }

    monkeypatch.setattr(AgenticRetrievalLoop, "run", _empty_run)

    bundle = orchestrator.prepare_bundle(
        question="What is my peak flow level and what does it mean?",
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
    )

    # With the fakes returning zero real sources, the evidence-gate retry
    # (Step 11c) also comes up empty, so the terminal refusal fires -- this is
    # the correct new behavior (see backend/clinical_orchestrator.py's
    # _build_limited_bundle), not a regression. What this test actually cares
    # about is that the *ambiguity* gate specifically did not short-circuit it
    # under urgent risk: a bundle produced by that gate instead would carry
    # retrieval_mode == "clarification_requested" (see the test above this
    # one) -- proving retrieval_mode is the no-evidence marker instead proves
    # the flow ran all the way through retrieval rather than being intercepted
    # early by the ambiguity check.
    assert bundle["kind"] == "final"
    assert bundle["payload"]["trace"]["retrieval_mode"] == "no_evidence_after_retry"


def test_doctor_acls_education_bypasses_crisis_short_circuit(monkeypatch):
    orchestrator = _build_orchestrator(monkeypatch)
    routine_clinical_intent = IntentClassification(
        intent_category="general_info",
        risk_level="routine",
        pathway_hint="general_triage",
    )
    orchestrator.intent_classifier.classify = lambda *a, **kw: routine_clinical_intent

    monkeypatch.setattr(
        AgenticRetrievalLoop,
        "run",
        lambda self, *a, **kw: {
            "collected_sources": [],
            "personal_context": [],
            "trial_results": [],
            "tool_calls_made": [],
        },
    )

    bundle = orchestrator.prepare_bundle(
        question=(
            "I'm an emergency medicine physician. Walk me through the new BLS and ACLS "
            "guideline updates for adult in-hospital cardiac arrest, including airway research."
        ),
        user="doctor1",
        user_profile={"clinical_role": "doctor"},
        longitudinal_memory_summary="",
    )

    # With the fakes returning zero real sources, the evidence-gate retry also
    # comes up empty and the terminal refusal fires -- correct new behavior,
    # not a regression (see the comment in
    # test_ambiguity_flag_is_ignored_when_risk_level_is_urgent above). What
    # this test cares about is that the *crisis* short-circuit specifically
    # did not fire for an ACLS-education question: that bundle would instead
    # carry retrieval_mode == "crisis_escalation", risk_level == "crisis", and
    # crisis_detected == True (see _build_crisis_bundle) -- none of which are
    # present here, proving the flow ran through the normal evidence pipeline
    # instead of being hijacked by the crisis gate.
    assert bundle["kind"] == "final"
    trace = bundle["payload"]["trace"]
    assert trace["retrieval_mode"] == "no_evidence_after_retry"
    assert trace["role_key"] == "doctor"
    assert trace["risk_level"] != "crisis"
    assert trace.get("crisis_detected", False) is False


def test_documentation_mode_short_circuits_clinical_classification_and_retrieval(
    monkeypatch,
):
    orchestrator = _build_orchestrator(monkeypatch)

    def _fail(*args, **kwargs):
        raise AssertionError(
            "clinical classification/retrieval must not run for documentation"
        )

    orchestrator.intent_classifier.classify = _fail
    monkeypatch.setattr(AgenticRetrievalLoop, "run", _fail)

    bundle = orchestrator.prepare_bundle(
        question=(
            "Please draft a SOAP note using only these facts: mild fatigue, stable vitals, "
            "pedal oedema, and LVEF 45%."
        ),
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
    )

    assert bundle["kind"] == "answer"
    assert bundle["role_config"].role_key == "patient"
    assert bundle["task_mode"].mode == "documentation"
    assert bundle["combined_sources"] == []
    assert bundle["retrieval_mode"] == "controlled_transformation"
    assert bundle["policy_decision"].action == "allow"


def test_chart_lookup_mode_short_circuits_retrieval_but_keeps_chart_data(monkeypatch):
    """
    Distinguishes chart_lookup from documentation/translation: it must skip
    the same expensive retrieval/classification steps, but -- unlike
    _build_transformation_bundle, which zeroes longitudinal_memory_summary
    entirely since documentation/translation don't need patient data -- it
    must NOT drop the chart data, since answering directly from it is the
    entire point of this mode.
    """
    orchestrator = _build_orchestrator(monkeypatch)

    def _fail(*args, **kwargs):
        raise AssertionError("clinical classification/retrieval must not run for chart_lookup")

    orchestrator.intent_classifier.classify = _fail
    monkeypatch.setattr(AgenticRetrievalLoop, "run", _fail)

    bundle = orchestrator.prepare_bundle(
        question="What was the recent medication?",
        user="doctor1",
        user_profile={"clinical_role": "doctor"},
        longitudinal_memory_summary="Current medication list:\n- Metformin - 500mg, twice daily",
        medications=[{"name": "Metformin", "dose": "500mg", "schedule": "twice daily"}],
    )

    assert bundle["kind"] == "answer"
    assert bundle["role_config"].role_key == "doctor"
    assert bundle["task_mode"].mode == "chart_lookup"
    assert bundle["combined_sources"] == []
    assert bundle["retrieval_mode"] == "chart_lookup"
    assert bundle["policy_decision"].action == "allow"
    assert bundle["longitudinal_memory_summary"] != ""
    assert "Metformin" in bundle["full_context"]


def test_translation_continuation_short_circuits_retrieval(monkeypatch):
    orchestrator = _build_orchestrator(monkeypatch)

    def _fail(*args, **kwargs):
        raise AssertionError("retrieval must not run for a translation continuation")

    orchestrator.intent_classifier.classify = _fail
    monkeypatch.setattr(AgenticRetrievalLoop, "run", _fail)
    history = [
        {
            "role": "user",
            "content": "Preciso que traduza os textos para português de Portugal.",
        },
        {"role": "assistant", "content": "Claro."},
    ]

    bundle = orchestrator.prepare_bundle(
        question="Finally, compile the major systematic reviews.",
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
        chat_history=history,
    )

    assert bundle["task_mode"].mode == "translation"
    assert bundle["role_config"].role_key == "patient"
    assert bundle["combined_sources"] == []


class _FakeAgentCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content="DONE", tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")]
        )


def test_live_retrieval_runs_before_any_medicine_snapshot_is_used():
    calls = []
    url = "https://www.nhs.uk/medicines/ramipril/side-effects-of-ramipril/"
    cached = {"url": url, "title": "Ramipril", "detail_snippet": "Ramipril can cause a cough."}
    live = {**cached, "detail_snippet": "This freshly fetched guidance discusses ramipril and cough."}

    def run(live_sources, allow_fallback=True):
        calls.clear()

        def search_medicine(name, *, cached_only=False, refresh=False, **kwargs):
            if cached_only:
                return [cached]
            assert refresh is True
            calls.append("medicine")
            return live_sources

        def search_guidance(*args, refresh=False, deadline=None):
            assert refresh is True
            calls.append("guidance")
            return []

        def search_research(*args, refresh=False):
            assert refresh is True
            calls.append("research")
            return []

        loop = AgenticRetrievalLoop(
            llm=object(),
            official_guidance=SimpleNamespace(search=search_guidance, search_medicine=search_medicine),
            pubmed=SimpleNamespace(search_article_records=search_research),
            memory=object(),
            user=None,
        )
        result = loop.run(
            question="Could ramipril cause a cough?",
            patient_summary="",
            role_key="patient",
            pathway_hint="medications",
            question_medications=["ramipril"],
            medicine_topic="cough",
            max_iterations=0,
            allow_cached_medicine_fallback=allow_fallback,
        )
        assert set(calls) == {"medicine", "guidance", "research"}
        return result

    assert run([live])["collected_sources"] == [live]
    assert run([])["collected_sources"] == [cached]
    assert run([], allow_fallback=False)["collected_sources"] == []
    superseded = {**live, "detail_snippet": "The updated page addresses a different topic."}
    assert run([superseded])["collected_sources"] == [superseded]


def test_exclude_mismatched_sources_strips_source_and_recomputes_report():
    """
    evidence_ranker has no concept of cross-specialty term mismatch (e.g. respiratory
    vs. urology "peak flow") -- only the evidence dossier's per-article LLM extraction
    catches that. This reconciliation must strip a dossier-flagged mismatch out of
    combined_sources (so it can't be cited or shown in the Sources panel) and out of
    evidence_quality_report's counts (so the "use ... for general context" text stops
    covering it).
    """
    combined_sources = [
        {
            "source_id": "S1",
            "title": "Respiratory peak flow guidance",
            "evidence_quality_status": "question_aligned",
            "evidence_quality_score": 0.4,
        },
        {
            "source_id": "S2",
            "title": "Uroflowmetry guidance",
            "evidence_quality_status": "patient_aligned",
            "evidence_quality_score": 0.8,
        },
    ]
    evidence_quality_report = {
        "overall_status": "patient_aligned_evidence_available",
        "accepted_source_count": 2,
        "excluded_source_count": 1,
        "status_counts": {"question_aligned": 1, "patient_aligned": 1},
        "excluded_sources": [
            {"title": "Some other excluded source", "reasons": ["stale"]}
        ],
    }

    kept, report = ClinicalOrchestrator._exclude_mismatched_sources(
        combined_sources, evidence_quality_report, ["S1"]
    )

    assert [s["source_id"] for s in kept] == ["S2"]
    assert report["accepted_source_count"] == 1
    assert report["excluded_source_count"] == 2
    assert report["status_counts"] == {"patient_aligned": 1}
    assert report["overall_status"] == "patient_aligned_evidence_available"
    titles = [s["title"] for s in report["excluded_sources"]]
    assert "Respiratory peak flow guidance" in titles
    assert "Some other excluded source" in titles


def test_exclude_mismatched_sources_no_op_when_nothing_flagged():
    combined_sources = [
        {"source_id": "S1", "title": "x", "evidence_quality_status": "patient_aligned"}
    ]
    report = {
        "accepted_source_count": 1,
        "excluded_source_count": 0,
        "status_counts": {"patient_aligned": 1},
    }

    kept, out_report = ClinicalOrchestrator._exclude_mismatched_sources(
        combined_sources, report, []
    )

    assert kept is combined_sources
    assert out_report is report


def test_agentic_retrieval_loop_prompt_instructs_using_confirmed_meaning():
    fake_llm = SimpleNamespace(
        client=SimpleNamespace(
            chat=SimpleNamespace(completions=_FakeAgentCompletions())
        ),
        AUX_MODEL="gpt-5.4-mini",
    )
    loop = AgenticRetrievalLoop(
        llm=fake_llm,
        official_guidance=object(),
        pubmed=object(),
        memory=object(),
        user="patient1",
    )

    loop.run(
        question="What does my peak flow of 18 mean?",
        patient_summary="Peak urinary flow rate / Qmax (urology, NOT a respiratory measurement): 18 ml/s",
        role_key="patient",
        pathway_hint="general_triage",
    )

    sent_prompt = fake_llm.client.chat.completions.calls[0]["messages"][0]["content"]
    assert "confirmed meaning" in sent_prompt.lower()
    assert "raw ambiguous wording" in sent_prompt.lower()


class _FakeOfficialGuidanceSequenced:
    """Returns one configured result set per call (in order); records the
    queries it was called with so a test can assert on exactly what was
    searched for."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def search(self, queries, top_k, preferred=None, *, refresh=False, deadline=None):
        self.calls.append(list(queries))
        if self._responses:
            return self._responses.pop(0)
        return []


def _rejected_source() -> dict:
    # No title -> evidence_ranker._validate_source returns "invalid", which
    # forces status="excluded" unconditionally (backend/evidence_ranker.py's
    # _assess_evidence_quality, "if validation_status == 'invalid': status =
    # 'excluded'") -- a deterministic, controllable way to make the first
    # retrieval pass fail the quality gate regardless of topical relevance.
    return {
        "source_id": "S1",
        "url": "https://example.nhs.uk/x",
        "provider": "nhs",
        "source_type": "official_guidance",
        "snippet": "irrelevant",
    }


def _good_source(text: str) -> dict:
    return {
        "source_id": "S1",
        "title": text,
        "url": "https://www.nice.org.uk/guidance/x",
        "provider": "nice",
        "source_type": "official_guidance",
        "snippet": text,
        "detail_snippet": text,
    }


_RETRY_QUESTION = "What is the current NICE guidance on managing gout flares in adults?"
_RETRY_VARIANT = "gout flare management NICE adults guidance"


def _run_evidence_gate_retry_case(monkeypatch, fake_guidance):
    orchestrator = _build_orchestrator(monkeypatch)
    routine_intent = IntentClassification(
        intent_category="general_info",
        risk_level="routine",
        pathway_hint="general_triage",
    )
    orchestrator.intent_classifier.classify = lambda *a, **kw: routine_intent
    orchestrator.official_guidance = fake_guidance

    monkeypatch.setattr(
        AgenticRetrievalLoop,
        "run",
        lambda self, *a, **kw: {
            "collected_sources": [_rejected_source()],
            "personal_context": [],
            "trial_results": [],
            "tool_calls_made": [
                {
                    "tool": "search_nhs_guidance",
                    "args": {"query": _RETRY_QUESTION},
                    "iteration": 0,
                }
            ],
            "hyde_passage": "",
            "query_variants": [_RETRY_QUESTION, _RETRY_VARIANT],
        },
    )

    return orchestrator.prepare_bundle(
        question=_RETRY_QUESTION,
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
    )


def test_evidence_gate_retry_recovers_with_second_query_variant(monkeypatch):
    """
    The gate rejects the agentic loop's only source (missing title -> invalid).
    Step 11c should retry once, seeded with query_variants[1] (never [0] again,
    since that's what already failed), and if the retry turns up a source that
    passes the gate, the flow continues to a normal cited answer instead of
    falling back to an unbacked general-knowledge answer.
    """
    fake_guidance = _FakeOfficialGuidanceSequenced([[_good_source(_RETRY_VARIANT)]])

    bundle = _run_evidence_gate_retry_case(monkeypatch, fake_guidance)

    assert bundle["kind"] == "answer"
    assert bundle["retrieval_mode"] == "evidence_quality_gate_retry_recovered"
    assert bundle["combined_sources"], "retry should have surfaced an accepted source"
    assert fake_guidance.calls, "the retry should have called official_guidance.search"
    assert _RETRY_VARIANT in fake_guidance.calls[0]
    assert _RETRY_QUESTION not in fake_guidance.calls[0]


def test_evidence_gate_retry_refuses_instead_of_general_knowledge_when_still_empty(
    monkeypatch,
):
    """
    Same setup, but the retry also finds nothing usable. The system must not
    let the answer LLM fall back to unbacked general knowledge -- it should
    short-circuit to the graceful refusal bundle (_build_limited_bundle)
    instead, exactly like the crisis and transformation short-circuits already
    do, before _build_role_context or the answer LLM is ever reached.
    """
    fake_guidance = _FakeOfficialGuidanceSequenced([[]])

    bundle = _run_evidence_gate_retry_case(monkeypatch, fake_guidance)

    assert bundle["kind"] == "final"
    payload = bundle["payload"]
    assert payload["sources"] == []
    assert payload["trace"]["retrieval_mode"] == "no_evidence_after_retry"
    assert "clinician" in payload["answer_markdown"].lower() or "consult" in payload["answer_markdown"].lower()


def test_no_live_evidence_at_all_also_refuses_instead_of_general_knowledge(monkeypatch):
    """
    The `no_live_evidence` case (nothing ever retrieved, not even a rejected
    source) already gets one retry today via the pre-existing Step 9 fallback.
    If that retry also fails, it must reach the same terminal refusal as the
    quality-gate-rejected case -- not the old general-knowledge fallback --
    since the whole point is that the system never answers from pure model
    knowledge, regardless of which empty-evidence state caused it.
    """
    orchestrator = _build_orchestrator(monkeypatch)
    routine_intent = IntentClassification(
        intent_category="general_info",
        risk_level="routine",
        pathway_hint="general_triage",
    )
    orchestrator.intent_classifier.classify = lambda *a, **kw: routine_intent

    monkeypatch.setattr(
        AgenticRetrievalLoop,
        "run",
        lambda self, *a, **kw: {
            "collected_sources": [],
            "personal_context": [],
            "trial_results": [],
            "tool_calls_made": [],
            "hyde_passage": "",
            "query_variants": [],
        },
    )

    bundle = orchestrator.prepare_bundle(
        question="What is the current guidance on a very obscure hypothetical condition?",
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
    )

    assert bundle["kind"] == "final"
    assert bundle["payload"]["trace"]["retrieval_mode"] == "no_evidence_after_retry"


def test_medication_outage_response_is_natural_allergy_aware_and_asks_indication(
    monkeypatch,
):
    orchestrator = _build_orchestrator(monkeypatch)
    medication_intent = IntentClassification(
        intent_category="medication_query",
        risk_level="routine",
        pathway_hint="medications",
    )
    orchestrator.intent_classifier.classify = lambda *a, **kw: medication_intent
    orchestrator.llm = SimpleNamespace(
        extract_medication_mentions=lambda question: ["flucloxacillin"]
    )

    monkeypatch.setattr(
        AgenticRetrievalLoop,
        "run",
        lambda self, *a, **kw: {
            "collected_sources": [],
            "personal_context": [],
            "trial_results": [],
            "tool_calls_made": [],
            "hyde_passage": "",
            "query_variants": [],
        },
    )

    bundle = orchestrator.prepare_bundle(
        question="My doctor prescribed flucloxacillin capsules, hard 500mg for me?",
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
        allergies=[
            {
                "name": "Penicillin",
                "reaction": "Hives and facial swelling",
                "severity": "severe",
            }
        ],
    )

    answer = bundle["payload"]["answer_markdown"]
    assert bundle["kind"] == "final"
    assert "flucloxacillin" in answer.lower()
    assert "penicillin" in answer.lower()
    assert "what did the doctor say it was treating" in answer.lower()
    assert "working impression" not in answer.lower()
    assert "available personal context" not in answer.lower()
    assert answer.lower().count("known allergies and adverse reactions") == 0


def test_underspecified_prescription_asks_patient_aware_questions_before_retrieval(
    monkeypatch,
):
    orchestrator = _build_orchestrator(monkeypatch)
    medication_intent = IntentClassification(
        intent_category="medication_query",
        risk_level="routine",
        pathway_hint="medications",
        clarification_required=True,
        clarification_reason="the prescription indication is unknown",
        clarifying_questions=[
            "What did the doctor say the flucloxacillin is treating?",
            "Have you taken any doses, and did anything happen afterwards?",
            "Did the doctor know about your recorded penicillin allergy?",
        ],
    )
    orchestrator.intent_classifier.classify = lambda *a, **kw: medication_intent
    orchestrator.llm = SimpleNamespace(
        extract_medication_mentions=lambda question: ["flucloxacillin"]
    )

    def fail_if_retrieval_starts(self, *args, **kwargs):
        raise AssertionError("retrieval must wait for the patient's answers")

    monkeypatch.setattr(AgenticRetrievalLoop, "run", fail_if_retrieval_starts)

    bundle = orchestrator.prepare_bundle(
        question="My doctor prescribed flucloxacillin capsules, hard 500mg for me?",
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
        allergies=[
            {
                "name": "Penicillin",
                "reaction": "Hives and facial swelling",
                "severity": "severe",
            }
        ],
    )

    answer = bundle["payload"]["answer_markdown"]
    assert bundle["kind"] == "final"
    assert bundle["payload"]["trace"]["retrieval_mode"] == (
        "information_clarification_requested"
    )
    assert "medicine named is flucloxacillin" in answer.lower()
    assert "record lists this allergy: penicillin" in answer.lower()
    assert answer.startswith("Before taking the first or next dose")
    assert "1. What did the doctor say" in answer
    assert "2. Have you taken any doses" in answer
    assert "3. Did the doctor know" in answer
    assert "more detail" not in answer.lower()
    assert "working impression" not in answer.lower()


def test_routine_symptom_clarification_includes_a_safety_net_not_just_questions(
    monkeypatch,
):
    """A routine symptom clarification gate must give the worried patient a
    concrete threshold for acting sooner, not just a pure question gate with
    no actionable content while they wait to reply."""
    orchestrator = _build_orchestrator(monkeypatch)
    orchestrator.intent_classifier.classify = lambda *a, **kw: IntentClassification(
        intent_category="symptom_triage",
        risk_level="routine",
        pathway_hint="general_triage",
        clarification_required=True,
        clarification_reason="duration and other symptoms are unknown",
        clarifying_questions=[
            "How long have you noticed this?",
            "Have you had any other new symptoms?",
        ],
    )

    def fail_if_retrieval_starts(self, *args, **kwargs):
        raise AssertionError("retrieval must wait for the patient's answers")

    monkeypatch.setattr(AgenticRetrievalLoop, "run", fail_if_retrieval_starts)

    bundle = orchestrator.prepare_bundle(
        question="I keep forgetting small things and it's driving me crazy.",
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
    )

    answer = bundle["payload"]["answer_markdown"]
    assert bundle["payload"]["trace"]["retrieval_mode"] == (
        "information_clarification_requested"
    )
    assert "1. How long have you noticed" in answer
    assert "do not need to wait" in answer.lower()
    assert "seek care now" in answer.lower()


def test_elevated_breathing_concern_does_not_short_circuit_to_questions_only(
    monkeypatch,
):
    orchestrator = _build_orchestrator(monkeypatch)
    orchestrator.intent_classifier.classify = lambda *a, **kw: IntentClassification(
        intent_category="symptom_triage",
        risk_level="elevated",
        pathway_hint="general_triage",
        clarification_required=True,
        clarification_reason="the cause is unknown",
        clarifying_questions=["How long has this happened?"],
    )
    monkeypatch.setattr(
        AgenticRetrievalLoop,
        "run",
        lambda self, *a, **kw: {
            "collected_sources": [],
            "personal_context": [],
            "trial_results": [],
            "tool_calls_made": [],
        },
    )

    bundle = orchestrator.prepare_bundle(
        question=(
            "Mon frère se réveille en toussant, parfois il s'étouffe et a du mal à respirer."
        ),
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
    )

    assert bundle["payload"]["trace"]["retrieval_mode"] != (
        "information_clarification_requested"
    )
    assert "struggling to breathe" in bundle["payload"]["answer_markdown"].lower()
    assert "emergency" in bundle["payload"]["answer_markdown"].lower()


def test_unrelated_elevated_concern_does_not_receive_breathing_boilerplate(
    monkeypatch,
):
    orchestrator = _build_orchestrator(monkeypatch)
    orchestrator.intent_classifier.classify = lambda *a, **kw: IntentClassification(
        intent_category="symptom_triage",
        risk_level="elevated",
        pathway_hint="general_triage",
    )
    monkeypatch.setattr(
        AgenticRetrievalLoop,
        "run",
        lambda self, *a, **kw: {
            "collected_sources": [],
            "personal_context": [],
            "trial_results": [],
            "tool_calls_made": [],
        },
    )

    bundle = orchestrator.prepare_bundle(
        question="My knee pain has worsened over the last three days.",
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
    )

    answer = bundle["payload"]["answer_markdown"].lower()
    assert "struggling to breathe" not in answer
    assert "choking" not in answer


def test_general_reference_question_does_not_short_circuit_to_clarification(
    monkeypatch,
):
    orchestrator = _build_orchestrator(monkeypatch)
    orchestrator.intent_classifier.classify = lambda *a, **kw: IntentClassification(
        intent_category="general_info",
        risk_level="routine",
        pathway_hint="general_triage",
        clarification_required=True,
        clarification_reason="the code subcategory is unknown",
        clarifying_questions=["Which subcategory are you considering?"],
    )
    monkeypatch.setattr(
        AgenticRetrievalLoop,
        "run",
        lambda self, *a, **kw: {
            "collected_sources": [],
            "personal_context": [],
            "trial_results": [],
            "tool_calls_made": [],
        },
    )

    bundle = orchestrator.prepare_bundle(
        question="Which ICD-10 subcategory applies to suspected elder abuse?",
        user="nurse1",
        user_profile={"clinical_role": "nurse"},
        longitudinal_memory_summary="",
    )

    assert bundle["payload"]["trace"]["retrieval_mode"] != (
        "information_clarification_requested"
    )
    assert "will not invent" in bundle["payload"]["answer_markdown"].lower()
    assert "official coding manual" in bundle["payload"]["answer_markdown"].lower()


def test_unknown_ambiguous_detail_is_not_asked_again(monkeypatch):
    orchestrator = _build_orchestrator(monkeypatch)
    intent = IntentClassification(
        intent_category="medication_query",
        risk_level="routine",
        pathway_hint="medications",
        ambiguous_term_detected=True,
        ambiguous_term="tea",
        ambiguity_clarifying_question="What specific herbs are in the tea?",
        ambiguity_reply_options=[
            {"display": "Known herbs", "prompt": "The tea contains named herbs."}
        ],
    )
    orchestrator.intent_classifier.classify = lambda *a, **kw: intent
    monkeypatch.setattr(
        AgenticRetrievalLoop,
        "run",
        lambda self, *a, **kw: {
            "collected_sources": [],
            "personal_context": [],
            "trial_results": [],
            "tool_calls_made": [],
        },
    )

    bundle = orchestrator.prepare_bundle(
        question="I do not know what is in the tea. Is it safe for my baby or should I skip it?",
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
    )

    assert bundle["payload"]["trace"]["retrieval_mode"] != "clarification_requested"
    assert "What specific herbs" not in bundle["payload"]["answer_markdown"]


def test_named_guideline_authority_must_be_present_in_retrieved_sources():
    requested = ClinicalOrchestrator._requested_guideline_authorities(
        "Please use ACOG and NICE guidance for this review."
    )
    missing = ClinicalOrchestrator._missing_requested_guideline_authorities(
        requested,
        [
            {
                "title": "NICE antenatal care guidance",
                "provider": "nice",
                "url": "https://www.nice.org.uk/guidance/ng201",
                "source_type": "official_guidance",
            }
        ],
    )

    assert requested == ["ACOG", "NICE"]
    assert missing == ["ACOG"]

    pubmed_mention_only = ClinicalOrchestrator._missing_requested_guideline_authorities(
        ["ACOG"],
        [
            {
                "title": "A review discussing ACOG recommendations",
                "provider": "Europe PMC",
                "source_type": "pubmed_literature",
            }
        ],
    )
    assert pubmed_mention_only == ["ACOG"]


def test_common_words_do_not_trigger_guideline_authority_checks():
    requested = ClinicalOrchestrator._requested_guideline_authorities(
        "Who can explain this in a nice, simple way? What are the warning signs?"
    )

    assert requested == []


def test_ilca_and_aace_are_recognised_guideline_authorities():
    """Reproduces two eval-reported misses: a postpartum clinic asking to
    adopt ACOG and ILCA lactation guidance, and a crash-course request
    naming AACE alongside WHO -- both bodies must be detected and, if not
    actually present in retrieved sources, flagged rather than silently
    substituted with unrelated content."""
    lactation_requested = ClinicalOrchestrator._requested_guideline_authorities(
        "In my postpartum clinic we want to adopt official guidelines from "
        "ACOG and ILCA for lactation support"
    )
    assert set(lactation_requested) == {"ACOG", "ILCA"}

    lactation_missing = ClinicalOrchestrator._missing_requested_guideline_authorities(
        lactation_requested,
        [
            {
                "title": "A review discussing breastfeeding support strategies",
                "provider": "Europe PMC",
                "source_type": "pubmed_literature",
            }
        ],
    )
    assert set(lactation_missing) == {"ACOG", "ILCA"}

    endocrine_requested = ClinicalOrchestrator._requested_guideline_authorities(
        "Focus on a stepwise approach referencing guidelines from AACE or WHO "
        "for my crash course."
    )
    assert set(endocrine_requested) == {"AACE", "WHO"}


def test_medication_lifestyle_follow_up_resolves_prior_user_medicine_without_assistant_diagnosis(
    monkeypatch,
):
    orchestrator = _build_orchestrator(monkeypatch)
    # The continuation must still recover when the initial classifier treats
    # this short lifestyle question as generic information.
    medication_intent = IntentClassification(
        intent_category="general_info",
        risk_level="routine",
        pathway_hint="general_triage",
    )
    orchestrator.intent_classifier.classify = lambda *a, **kw: medication_intent
    extraction_inputs = []

    def extract_medications(text):
        extraction_inputs.append(text)
        return ["flucloxacillin"] if "flucloxacillin" in text.lower() else []

    orchestrator.llm = SimpleNamespace(
        extract_medication_mentions=extract_medications
    )
    captured = {}

    def capture_run(self, **kwargs):
        captured.update(kwargs)
        source_text = (
            "Flucloxacillin practical medicine guidance covering how to take it, "
            "food timing, daily activities, alcohol, and side effects."
        )
        return {
            "collected_sources": [_good_source(source_text)],
            "personal_context": [],
            "trial_results": [],
            "tool_calls_made": [
                {
                    "tool": "search_medicine_guidance",
                    "args": {"medicine": "flucloxacillin"},
                    "iteration": 0,
                }
            ],
            "hyde_passage": "",
            "query_variants": [],
        }

    monkeypatch.setattr(AgenticRetrievalLoop, "run", capture_run)

    bundle = orchestrator.prepare_bundle(
        question=(
            "When taking the medication, are there personal activities or "
            "lifestyle changes I can do to help?"
        ),
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
        chat_history=[
            {
                "role": "user",
                "content": "My doctor prescribed flucloxacillin capsules, hard 500mg for me?",
            },
            {
                "role": "assistant",
                "content": "This was prescribed for mastitis.",
            },
        ],
    )

    assert bundle["kind"] == "answer"
    assert extraction_inputs and "flucloxacillin" in extraction_inputs[0].lower()
    assert captured["question_medications"] == ["flucloxacillin"]
    assert bundle["intent"].intent_category == "medication_query"
    assert bundle["intent"].pathway_hint == "medications"
    assert "flucloxacillin" in captured["question"].lower()
    assert "practical question" in captured["question"].lower()
    assert "mastitis" not in captured["patient_summary"].lower()


def test_medicine_follow_up_uses_saved_medicine_and_condition_for_retrieval(monkeypatch):
    orchestrator = _build_orchestrator(monkeypatch)
    orchestrator.intent_classifier.classify = lambda *a, **kw: IntentClassification(
        intent_category="maternity",
        risk_level="routine",
        pathway_hint="maternity",
    )
    orchestrator.llm = SimpleNamespace(
        extract_medication_mentions=lambda text: ["flucloxacillin"]
    )
    captured = {}

    def capture_run(self, **kwargs):
        captured.update(kwargs)
        return {
            "collected_sources": [
                _good_source(
                    "Guidance on mastitis recovery, flucloxacillin treatment, "
                    "physical activity, and when symptoms need reassessment."
                )
            ],
            "personal_context": [],
            "trial_results": [],
            "tool_calls_made": [],
            "hyde_passage": "",
            "query_variants": [],
        }

    monkeypatch.setattr(AgenticRetrievalLoop, "run", capture_run)

    bundle = orchestrator.prepare_bundle(
        question="How long should I expect it to be there, and can exercise work faster with the medication?",
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
        medications=[{"name": "Flucloxacillin", "dose": "500 mg"}],
        conditions=[{"name": "Mastitis", "status": "active"}],
        allergies=[
            {"name": "Penicillin", "reaction": "Hives and facial swelling", "severity": "severe"}
        ],
        chat_history=[
            {"role": "user", "content": "I have had this mastitis for almost a week."},
            {"role": "user", "content": "My doctor prescribed flucloxacillin 500 mg."},
        ],
    )

    assert bundle["kind"] == "answer"
    assert bundle["intent"].intent_category == "medication_query"
    assert captured["question_medications"] == ["flucloxacillin"]
    assert "mastitis" in captured["question"].lower()
    assert "follow-up" in captured["question"].lower()


def test_follow_up_outage_response_keeps_known_context_and_asks_only_missing_facts(
    monkeypatch,
):
    orchestrator = _build_orchestrator(monkeypatch)
    orchestrator.intent_classifier.classify = lambda *a, **kw: IntentClassification(
        intent_category="symptom_triage",
        risk_level="routine",
        pathway_hint="general_triage",
    )
    orchestrator.llm = SimpleNamespace(
        extract_medication_mentions=lambda text: ["flucloxacillin"]
    )
    monkeypatch.setattr(
        AgenticRetrievalLoop,
        "run",
        lambda self, *a, **kw: {
            "collected_sources": [],
            "personal_context": [],
            "trial_results": [],
            "tool_calls_made": [],
            "hyde_passage": "",
            "query_variants": [],
        },
    )

    bundle = orchestrator.prepare_bundle(
        question="How long will it be there, and can exercise make the medication work faster?",
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
        medications=[{"name": "Flucloxacillin", "dose": "500 mg"}],
        conditions=[{"name": "Mastitis", "status": "active"}],
        allergies=[
            {"name": "Penicillin", "reaction": "Hives and facial swelling", "severity": "severe"}
        ],
    )

    answer = bundle["payload"]["answer_markdown"].lower()
    assert bundle["kind"] == "final"
    assert "mastitis" in answer
    assert "you do not need to repeat the condition" in answer
    assert "whether you have started it" in answer
    assert "tell me where the problem is" not in answer
    assert "include its exact name" not in answer


# ── Fail-closed on classification failure (C-04) ────────────────────────────

def test_classifier_exception_falls_back_to_restricted_response(monkeypatch):
    """The orchestrator's own except-block around classify() must produce the
    same fail-closed classification_failed state as a handled LLM failure,
    not a bare IntentClassification() that looks like a confident routine
    result."""
    orchestrator = _build_orchestrator(monkeypatch)

    def _raise(*args, **kwargs):
        raise RuntimeError("simulated classifier crash")

    orchestrator.intent_classifier.classify = _raise

    def _fail_if_called(self, *a, **kw):
        raise AssertionError("retrieval should not run when classification failed")

    monkeypatch.setattr(AgenticRetrievalLoop, "run", _fail_if_called)

    bundle = orchestrator.prepare_bundle(
        question="What is my peak flow level and what does it mean?",
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
    )

    assert bundle["kind"] == "final"
    payload = bundle["payload"]
    assert payload["trace"]["retrieval_mode"] == "classification_unavailable"
    assert payload["trace"]["classification_failed"] is True
    # Must never be recorded as an actual crisis event.
    assert payload["trace"]["crisis_detected"] is False


def test_classification_failed_intent_short_circuits_before_retrieval(monkeypatch):
    """Even when classify() returns normally with classification_failed=True
    (e.g. an out-of-vocabulary risk_level), the policy engine must escalate
    to the restricted response instead of proceeding to personalized
    generation."""
    orchestrator = _build_orchestrator(monkeypatch)
    failed_intent = IntentClassification(
        intent_category="symptom_triage",
        risk_level="elevated",
        escalation_required=False,
        confidence=0.3,
        classification_failed=True,
    )
    orchestrator.intent_classifier.classify = lambda *a, **kw: failed_intent

    def _fail_if_called(self, *a, **kw):
        raise AssertionError("retrieval should not run when classification failed")

    monkeypatch.setattr(AgenticRetrievalLoop, "run", _fail_if_called)

    bundle = orchestrator.prepare_bundle(
        question="What is my peak flow level and what does it mean?",
        user="patient1",
        user_profile={},
        longitudinal_memory_summary="",
    )

    assert bundle["kind"] == "final"
    payload = bundle["payload"]
    assert payload["trace"]["retrieval_mode"] == "classification_unavailable"
    assert payload["trace"]["crisis_detected"] is False
    assert "could not safely process" in payload["answer_markdown"].lower()


def test_publisher_and_pubmed_search_use_keyword_query_not_agent_instructions():
    searched = {"guidance": [], "research": []}

    def search_guidance(queries, *args, refresh=False, deadline=None, location=""):
        searched["guidance"].extend(queries)
        searched["location"] = location
        return []

    def search_research(query, *args, refresh=False):
        searched["research"].append(query)
        return []

    loop = AgenticRetrievalLoop(
        llm=object(),
        official_guidance=SimpleNamespace(search=search_guidance),
        pubmed=SimpleNamespace(search_article_records=search_research),
        memory=object(),
        user=None,
    )
    loop.run(
        question=(
            "Exercise for low back pain?\n\nRetrieval focus for a professional evidence "
            "review: current formal guidelines; landmark trials."
        ),
        search_question="Exercise for low back pain?",
        patient_summary="",
        role_key="physiotherapist",
        pathway_hint="msk",
        current_location="United Kingdom",
        max_iterations=0,
    )

    assert searched["guidance"] == ["Exercise for low back pain?"]
    assert searched["research"] == ["Exercise for low back pain?"]
    assert searched["location"] == "United Kingdom"


def test_retrieval_has_no_time_limit_unless_configured(monkeypatch):
    from backend.clinical_orchestrator import _retrieval_time_limit_seconds

    monkeypatch.delenv("RETRIEVAL_TIME_LIMIT_SECONDS", raising=False)
    assert _retrieval_time_limit_seconds() is None
    for value in ("0", "", "not-a-number"):
        monkeypatch.setenv("RETRIEVAL_TIME_LIMIT_SECONDS", value)
        assert _retrieval_time_limit_seconds() is None
    monkeypatch.setenv("RETRIEVAL_TIME_LIMIT_SECONDS", "12")
    assert _retrieval_time_limit_seconds() == 12.0
