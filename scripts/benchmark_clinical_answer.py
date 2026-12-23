"""Run one fictional clinical question through the real evidence pipeline.

This deliberately bypasses account persistence so it can benchmark a role-specific
answer without creating a patient or clinician record. It still uses live official
guidance/PubMed retrieval, answer generation, claim-source verification, citation
linking, and the normal fail-closed finalization path.
"""

from __future__ import annotations

import argparse
import json
from time import perf_counter

from backend.rag_system import RAGEngine


def run_benchmark(question: str, role: str, location: str = "") -> dict:
    rag = RAGEngine(embedding_dir="data/uploads")
    started = perf_counter()

    bundle = rag._orchestrator.prepare_bundle(
        question=question,
        user=None,
        user_profile={
            "display_name": "Fictional benchmark user",
            "clinical_role": role,
            "role": role,
            "care_context": "Fictional evidence benchmark",
            **({"current_location": location} if location else {}),
        },
        longitudinal_memory_summary="",
        medications=[],
        triage_summaries=[],
        allergies=[],
        conditions=[],
        vitals=[],
        document_summaries=[],
        chat_history=[],
        previous_five_chat=[],
    )

    preparation_ms = round((perf_counter() - started) * 1000, 3)
    if bundle["kind"] == "final":
        payload = bundle["payload"]
        payload.setdefault("trace", {}).setdefault("stage_timings_ms", {})[
            "prepare_bundle"
        ] = preparation_ms
        return payload

    bundle.setdefault("_stage_timings_ms", {})["prepare_bundle"] = preparation_ms
    generation_started = perf_counter()
    policy_decision = bundle.get("policy_decision")
    clinical_decision = bundle.get("clinical_decision")
    if clinical_decision and clinical_decision.deterministic_response:
        bundle["_generation_mode"] = "deterministic_pathway"
        raw_answer = clinical_decision.render_markdown(
            bundle["role_config"].role_key, bundle["combined_sources"]
        )
    else:
        bundle["_generation_mode"] = "answer_model"
        raw_answer = rag.llm.answer_question(
            question=question,
            context=bundle["full_context"],
            chat_history=bundle.get("previous_five_chat", []),
            stream=False,
            user_profile=bundle["user_profile"],
            source_briefings=bundle["combined_sources"],
            longitudinal_memory=bundle["longitudinal_memory_summary"],
            conversation_summary=bundle.get("conversation_summary", ""),
            patient_history_context=bundle.get("patient_history_context", ""),
            evidence_dossier=bundle.get("evidence_dossier"),
            role_config=bundle.get("role_config"),
            escalation_banner=(
                policy_decision.escalation_banner if policy_decision else ""
            ),
            policy_context_note=(
                "\n".join(policy_decision.context_notes) if policy_decision else ""
            ),
            clinical_context=(
                bundle["clinical_context"].as_prompt_block()
                if bundle.get("clinical_context")
                and bundle["clinical_context"].status != "insufficient"
                else ""
            ),
            selected_skills=bundle.get("selected_skills", []),
            current_location=bundle.get("current_location", ""),
            task_mode=bundle.get("task_mode"),
            response_completion_guidance=bundle.get(
                "response_completion_guidance", ""
            ),
            is_patient_scoped=False,
        )

    bundle["_stage_timings_ms"]["generation"] = round(
        (perf_counter() - generation_started) * 1000, 3
    )
    payload = rag._finalize_answer_payload(
        question=question, raw_answer=raw_answer, bundle=bundle
    )
    payload["trace"]["stage_timings_ms"]["total"] = round(
        (perf_counter() - started) * 1000, 3
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", default="patient")
    parser.add_argument("--question", required=True)
    parser.add_argument(
        "--location", default="", help="Fictional stored location, e.g. 'United Kingdom'"
    )
    args = parser.parse_args()

    payload = run_benchmark(args.question, args.role, args.location)
    trace = payload.get("trace", {})
    sources = payload.get("sources", [])
    report = {
        "role": trace.get("role_key", args.role),
        "retrieval_mode": trace.get("retrieval_mode"),
        "generation_mode": trace.get("generation_mode"),
        "evidence_response_standard": trace.get("evidence_response_standard"),
        "timings_ms": trace.get("stage_timings_ms", {}),
        "source_count": len(sources),
        "sources": [
            {
                "id": source.get("source_id"),
                "title": source.get("title"),
                "authority": source.get("authority") or source.get("journal"),
                "year": source.get("year"),
                "tier": source.get("tier_label"),
                "quality": source.get("evidence_quality_status"),
            }
            for source in sources
        ],
        "claim_alignment": trace.get("claim_alignment", []),
    }
    print("BENCHMARK_REPORT")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("FINAL_ANSWER")
    print(payload.get("answer_markdown", ""))


if __name__ == "__main__":
    main()
