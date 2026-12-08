"""
Evidence Ledger Phase 1 write path: persists retrieved sources and the exact
passages extracted facts were grounded in, so a citation can be traced to a
specific version of a specific source, checked at a specific time -- not just
"this source was used somewhere".

Deliberately isolated from the retrieval/orchestrator call chain (no `db:
Session` threaded through ClinicalOrchestrator/AgenticRetrievalLoop) --
persistence happens once, after a bundle's sources are finalized, via a
short-lived session opened here. This matches the per-call-session convention
already used elsewhere in this codebase (see backend/api.py's
_save_previsit_chat_message) rather than plumbing a session through many
layers of the retrieval hot path.

A persistence failure must never block answer generation -- callers wrap
persist_evidence_for_bundle in a broad try/except and continue without the
enriched fields on failure (see backend/rag_system.py's _prepare_answer_bundle).
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db import get_session_factory
from backend.evidence_quality import apply_certainty_downgrade, assign_risk_of_bias
from backend.models.evidence import (
    CERTAINTY_LEVELS,
    STUDY_DESIGNS,
    EvidenceClaim,
    EvidencePassage,
    SourceArtifact,
)


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stored_snapshot_text(source: Dict[str, Any]) -> str:
    """The fullest available text for a source -- prefers the longer detail
    excerpt over the short display snippet, since the hash/passages should be
    computed from as much of the actual fetched content as we have."""
    return str(
        source.get("detail_snippet")
        or source.get("snippet")
        or source.get("text")
        or ""
    ).strip()


def persist_source_artifact(db: Session, source: Dict[str, Any]) -> Optional[SourceArtifact]:
    """Dedupes on (url, content_hash): refetching an unchanged source reuses
    its existing row; a changed source (e.g. a guideline update) gets a new
    row rather than overwriting the old one, so a past citation keeps
    pointing at the exact version it was actually checked against."""
    url = str(source.get("url") or "").strip()
    snapshot_text = _stored_snapshot_text(source)
    if not url or not snapshot_text:
        return None

    content_hash = _hash_text(snapshot_text)
    existing = db.execute(
        select(SourceArtifact).where(
            SourceArtifact.url == url, SourceArtifact.content_hash == content_hash
        )
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    fetched_at = datetime.now(timezone.utc)
    if source.get("retrieved_at"):
        try:
            timestamp = datetime.fromisoformat(str(source["retrieved_at"]))
            if timestamp.tzinfo is not None and timestamp <= fetched_at:
                fetched_at = timestamp
        except ValueError:
            pass
    artifact = SourceArtifact(
        url=url,
        title=str(source.get("title") or "")[:1024],
        publisher=str(source.get("provider") or source.get("journal") or "")[:256],
        jurisdiction="",  # best-effort; not derivable from most retrieved sources today
        source_type=str(source.get("source_type") or "")[:32],
        published_date=str(source.get("year") or "").strip()[:32] or None,
        retrieved_at=fetched_at,
        content_hash=content_hash,
        stored_snapshot_text=snapshot_text,
    )
    db.add(artifact)
    db.flush()  # populate artifact.id for the passage rows below, no commit yet
    return artifact


def persist_evidence_passage(
    db: Session, source_artifact: SourceArtifact, exact_text: str, locator: str
) -> Optional[EvidencePassage]:
    """Dedupes on (source_artifact_id, passage_hash): the same exact quote
    extracted twice from the same source version reuses one row."""
    cleaned = exact_text.strip()
    if not cleaned:
        return None

    passage_hash = _hash_text(cleaned)
    existing = db.execute(
        select(EvidencePassage).where(
            EvidencePassage.source_artifact_id == source_artifact.id,
            EvidencePassage.passage_hash == passage_hash,
        )
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    passage = EvidencePassage(
        source_artifact_id=source_artifact.id,
        exact_text=cleaned,
        locator=locator[:256],
        passage_hash=passage_hash,
    )
    db.add(passage)
    db.flush()
    return passage


def persist_evidence_claim(
    db: Session,
    source_artifact: SourceArtifact,
    passage: Optional[EvidencePassage],
    claim: Any,
) -> Optional[EvidenceClaim]:
    """Dedupes on (source_artifact_id, claim_hash), same pattern as
    persist_evidence_passage: the same claim re-extracted on a later
    question reuses the existing row rather than duplicating it. `claim` is
    a StructuredClaim (backend/evidence_schema.py) or anything with the same
    attributes. study_design/certainty are re-validated here (not just
    trusted from the caller) so a bad value can never reach the DB even if
    an extractor-side check is ever bypassed or changed."""
    claim_text = str(getattr(claim, "claim_text", "")).strip()
    if not claim_text:
        return None

    population = str(getattr(claim, "population", "") or "")[:512]
    intervention = str(getattr(claim, "intervention", "") or "")[:512]
    comparator = str(getattr(claim, "comparator", "") or "")[:512]
    outcome = str(getattr(claim, "outcome", "") or "")[:512]
    study_design = str(getattr(claim, "study_design", "unknown") or "unknown").strip().lower()
    if study_design not in STUDY_DESIGNS:
        study_design = "unknown"
    certainty = str(getattr(claim, "certainty", "unknown") or "unknown").strip().lower()
    if certainty not in CERTAINTY_LEVELS:
        certainty = "unknown"
    # Deterministic, independent of the LLM's own study_design/certainty
    # self-report -- see backend/evidence_quality.py.
    risk_of_bias = assign_risk_of_bias(study_design)
    certainty = apply_certainty_downgrade(certainty, risk_of_bias)

    claim_hash = _hash_text(
        _normalize_for_hash(claim_text)
        + "|" + _normalize_for_hash(population)
        + "|" + _normalize_for_hash(intervention)
        + "|" + _normalize_for_hash(comparator)
        + "|" + _normalize_for_hash(outcome)
    )
    existing = db.execute(
        select(EvidenceClaim).where(
            EvidenceClaim.source_artifact_id == source_artifact.id,
            EvidenceClaim.claim_hash == claim_hash,
        )
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    evidence_claim = EvidenceClaim(
        source_artifact_id=source_artifact.id,
        passage_id=passage.id if passage is not None else None,
        claim_text=claim_text[:2000],
        population=population,
        intervention=intervention,
        comparator=comparator,
        outcome=outcome,
        study_design=study_design,
        certainty=certainty,
        risk_of_bias=risk_of_bias,
        claim_hash=claim_hash,
    )
    db.add(evidence_claim)
    db.flush()
    return evidence_claim


def _normalize_for_hash(value: str) -> str:
    return " ".join(value.strip().casefold().split())


def _dossier_quotes_by_source_id(evidence_dossier: Any) -> Dict[str, List[str]]:
    """Pulls validated extracted_passages per source_id out of the
    orchestrator's ArticleEvidence dossier (see backend/evidence_extractor.py,
    which verifies each is a verbatim substring of the source before it's
    ever set). Returns {} for a dossier from before this field existed --
    callers fall back to no passage-level detail for that source rather than
    failing."""
    quotes_by_source: Dict[str, List[str]] = {}
    if evidence_dossier is None:
        return quotes_by_source
    for article in getattr(evidence_dossier, "articles", []) or []:
        quotes = [
            q.strip()
            for q in (getattr(article, "extracted_passages", None) or [])
            if isinstance(q, str) and q.strip()
        ]
        if quotes:
            quotes_by_source[article.source_id] = quotes
    return quotes_by_source


def _dossier_claims_by_source_id(evidence_dossier: Any) -> Dict[str, List[Any]]:
    """Pulls validated structured_claims per source_id out of the
    orchestrator's ArticleEvidence dossier -- each claim's exact_quote has
    already been verified as a genuine source passage by
    backend/evidence_extractor.py before it's ever set."""
    claims_by_source: Dict[str, List[Any]] = {}
    if evidence_dossier is None:
        return claims_by_source
    for article in getattr(evidence_dossier, "articles", []) or []:
        claims = [
            c for c in (getattr(article, "structured_claims", None) or [])
            if getattr(c, "exact_quote", "").strip() and getattr(c, "claim_text", "").strip()
        ]
        if claims:
            claims_by_source[article.source_id] = claims
    return claims_by_source


def persist_evidence_for_bundle(
    combined_sources: List[Dict[str, Any]], evidence_dossier: Any = None
) -> None:
    """Persists a SourceArtifact per retrieved source and an EvidencePassage
    per validated exact_quote, then mutates combined_sources IN PLACE with
    the new fields the API/frontend need: source_version, retrieved_at, and
    (when an extracted quote exists for that source) exact_passage/
    passage_locator/passage_id. Silent no-op per-source on any failure --
    never raises, since a persistence failure must not block the answer
    already being generated from these same sources.
    """
    if not combined_sources:
        return

    quotes_by_source = _dossier_quotes_by_source_id(evidence_dossier)
    claims_by_source = _dossier_claims_by_source_id(evidence_dossier)
    session_factory = get_session_factory()
    with session_factory() as db:
        for source in combined_sources:
            source_id = source.get("source_id")
            try:
                artifact = persist_source_artifact(db, source)
                if artifact is None:
                    continue

                source["source_version"] = artifact.content_hash[:12]
                source["retrieved_at"] = artifact.retrieved_at.isoformat()
                # Evidence Ledger v2, #4: lets contradiction_detector.py
                # resolve a claim's source_id back to the SourceArtifact row
                # a contradiction pair should reference.
                source["source_artifact_id"] = str(artifact.id)

                quotes = quotes_by_source.get(source_id, [])
                if quotes:
                    primary_quote = quotes[0]
                    locator = f"passage 1 of {len(quotes)} extracted from this source"
                    passage = persist_evidence_passage(db, artifact, primary_quote, locator)
                    if passage is not None:
                        source["passage_id"] = str(passage.id)
                        source["exact_passage"] = passage.exact_text
                        source["passage_locator"] = passage.locator
                    for extra_quote in quotes[1:]:
                        persist_evidence_passage(
                            db,
                            artifact,
                            extra_quote,
                            "additional passage extracted from this source",
                        )

                # Evidence Ledger Phase 2: each claim's exact_quote is persisted
                # as its own EvidencePassage first (dedupes against the quotes
                # above if it's the same text), then the claim is linked to that
                # passage_id -- a claim is always traceable to the exact
                # passage it was extracted from, not just to the source.
                for claim in claims_by_source.get(source_id, []):
                    claim_locator = "passage supporting an extracted structured claim"
                    claim_passage = persist_evidence_passage(
                        db, artifact, claim.exact_quote, claim_locator
                    )
                    persist_evidence_claim(db, artifact, claim_passage, claim)
            except Exception as exc:  # persistence must never block the answer
                print(f"[EvidenceLedger] persistence failed for {source_id}: {exc}")
                continue
        db.commit()
