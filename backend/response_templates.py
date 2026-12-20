"""
Role-specific response templates, escalation banners, evidence tier labels,
and clinical safety disclaimers for the product UI.
"""
from __future__ import annotations

from typing import List

from backend.product_config import PRODUCT_NAME


CRISIS_RESPONSE = f"""\
## Urgent Safety Notice

Based on what you have described, this may be an emergency situation.

**Please act immediately:**
- **Call your local emergency number now**
- If someone is unresponsive and not breathing normally, start CPR and use an AED if available, following the emergency dispatcher's instructions
- If you can do so safely, go to the nearest emergency department
- Tell them exactly what you have told me

---

{PRODUCT_NAME} is not able to provide emergency care. Please reach out to a real person right now.
"""

CLINICAL_CRISIS_RESPONSE = """\
## Active Emergency

This describes an active emergency presentation.

- Activate your local emergency or resuscitation pathway now.
- Continue immediate assessment and treatment within your scope and current local protocol.
- Mobilise the appropriate senior, resuscitation or relevant speciality support without delay.
- Use verified point-of-care guidance rather than waiting for an educational evidence review.
"""

MIDWIFERY_CRISIS_RESPONSE = """\
## Active Maternity Emergency

This describes an active maternity emergency presentation.

- Activate your local emergency or resuscitation pathway now.
- Continue immediate assessment and treatment within your scope and current local protocol.
- Mobilise senior maternity, obstetric, anaesthetic or neonatal support as the presentation requires.
- Use verified point-of-care guidance rather than waiting for an educational evidence review.
"""

CLASSIFICATION_UNAVAILABLE_RESPONSE = f"""\
## We Could Not Safely Process This Question

{PRODUCT_NAME} was unable to reliably assess the risk level of your question right now, \
so it cannot give a personalized answer this time.

**What to do:**
- If your symptoms are severe, sudden, or getting worse, treat this as an emergency and call your local emergency number now.
- Otherwise, please contact your GP, pharmacist, or local health advice line (such as NHS 111 in the UK) to discuss your question directly.
- You are welcome to try asking again -- this may be a temporary issue.

This is not a diagnosis, and no assessment of your symptoms has been made.
"""

CLINICAL_CLASSIFICATION_UNAVAILABLE_RESPONSE = """\
## Automated Risk Classification Unavailable

The automated intent/risk classification for this question could not be completed reliably.

- Do not rely on an automated risk assessment for this query.
- Apply your own clinical judgement and follow your local escalation pathway as you normally would.
- You may retry the question, or proceed using standard reference sources directly.
"""

TIER_LABELS = {
    1: "Tier 1 - Formal Guidance",
    2: "Tier 2 - Review Evidence",
    3: "Tier 3 - Primary Research",
}

TIER_DESCRIPTIONS = {
    1: "NHS, NICE, MHRA or equivalent formal clinical guidance",
    2: "Systematic reviews, meta-analyses, or trusted evidence summaries",
    3: "Primary research from PubMed / Europe PMC",
}


def build_tier_badge(tier: int) -> str:
    label = TIER_LABELS.get(tier, f"Tier {tier}")
    return f"[{label}]"


def build_crisis_response(role_key: str = "patient") -> str:
    """Return emergency guidance appropriate to the established user role."""
    if role_key == "midwife":
        return MIDWIFERY_CRISIS_RESPONSE
    if role_key in ("doctor", "nurse", "midwife", "physiotherapist", "healthcare_professional"):
        return CLINICAL_CRISIS_RESPONSE
    return CRISIS_RESPONSE


def build_classification_unavailable_response(role_key: str = "patient") -> str:
    """Return restricted, role-appropriate safe guidance for when intent/risk
    classification itself is unreliable (LLM failure or malformed output) --
    deliberately generic, never inventing a diagnosis or personalized plan.
    This is a distinct state from a confirmed crisis and must not reuse
    crisis wording (build_crisis_response)."""
    if role_key in ("doctor", "nurse", "midwife", "physiotherapist", "healthcare_professional"):
        return CLINICAL_CLASSIFICATION_UNAVAILABLE_RESPONSE
    return CLASSIFICATION_UNAVAILABLE_RESPONSE


def get_tier_description(tier: int) -> str:
    return TIER_DESCRIPTIONS.get(tier, "Evidence source")


def build_escalation_banner(reason: str, role_key: str = "patient") -> str:
    """Returns a prominent escalation notice to prepend to an answer."""
    if role_key in (
        "doctor", "nurse", "midwife", "physiotherapist", "healthcare_professional"
    ):
        return (
            f"> **Clinical escalation flag:** {reason}\n"
            "> **Action:** treat this as a red-flag presentation and follow the urgent local escalation pathway now.\n\n"
        )
    return (
        f"> **Important:** {reason}\n"
        "> Please seek appropriate medical help as described below.\n\n"
    )


def build_vulnerability_notice(flags: List[str]) -> str:
    """Returns a safety note for vulnerable population groups."""
    if not flags:
        return ""

    flag_text = ", ".join(flags)
    return (
        f"> **Vulnerable population notice:** This response has been reviewed with heightened "
        f"safety thresholds for: **{flag_text}**. Clinical judgement and appropriate specialist "
        f"referral should be considered.\n\n"
    )


def build_no_diagnosis_disclaimer(role_key: str = "patient") -> str:
    """Returns a role-appropriate no-diagnosis disclaimer."""
    if role_key == "patient":
        return (
            "\n\n---\n"
            f"*{PRODUCT_NAME} provides evidence-based health information and education. "
            "This is not a diagnosis and does not replace advice from your doctor or a qualified clinician. "
            "If you have concerns about your symptoms, please see a healthcare professional.*"
        )
    if role_key in (
        "doctor", "nurse", "midwife", "physiotherapist", "healthcare_professional"
    ):
        return (
            "\n\n---\n"
            "*Clinical decision support: verify applicability against the patient and current local guidance.*"
        )
    return (
        "\n\n---\n"
        "*This information is for educational purposes only and is not a substitute for "
        "professional clinical advice.*"
    )


ROLE_SECTION_HEADINGS: dict[str, List[str]] = {
    "patient": [
        "## Likely Explanation",
        "## What To Do Now",
        "## What To Monitor",
        "## Get Urgent Help If",
    ],
    "doctor": [
        "## Working Impression",
        "## Immediate Management",
        "## Investigations / Monitoring",
        "## Escalate Now If",
    ],
    "nurse": [
        "## Disposition",
        "## Immediate Nursing Actions",
        "## Monitor Right Now",
        "## Escalate Immediately If",
        "## What To Tell The Patient Or Family",
    ],
    "midwife": [
        "## Working Obstetric View",
        "## Immediate Actions",
        "## Monitor / Reassess",
        "## Escalate Immediately If",
        "## Patient Advice",
    ],
    "physiotherapist": [
        "## Working MSK Interpretation",
        "## Immediate Management",
        "## Loading / Movement Advice",
        "## Escalate Or Refer If",
    ],
    "healthcare_professional": [
        "## Prioritized Decision",
        "## Action Within Scope",
        "## Escalate / Refer If",
    ],
    "caregiver": [
        "## What This Most Likely Means",
        "## What To Do Now",
        "## What To Monitor",
        "## Get Urgent Help If",
        "## Caregiver Actions",
    ],
}

DEFAULT_SECTION_HEADINGS = [
    "## Working Impression",
    "## What To Do Now",
    "## What To Monitor",
]


def get_section_headings(role_key: str) -> List[str]:
    return ROLE_SECTION_HEADINGS.get(role_key, DEFAULT_SECTION_HEADINGS)


def get_section_headings_text(role_key: str) -> str:
    headings = get_section_headings(role_key)
    return "\n".join(headings)


ROLE_PERSONA_BLOCKS: dict[str, str] = {
    "patient": (
        "You are speaking with a patient or individual seeking health information. "
        "Use plain, accessible language and avoid unexplained medical jargon. "
        "Give a clear working explanation without overstating certainty. "
        "Be specific about what the person should do next, including timeframe and where to seek help. "
        "Prefer a clear route such as self-care, pharmacist, primary-care review, same-day review, or emergency care. "
        "Use a warm, calm, and direct tone."
    ),
    "doctor": (
        "You are supporting a qualified medical doctor. "
        "Use precise clinical terminology. "
        "Act like a safe, competent clinical colleague, not a senior specialist giving definitive consultant-level direction. "
        "Lead with one prioritized working impression, a clear route and disposition, and practical initial management supported by the evidence. "
        "Do not produce an unranked differential list. If the facts are insufficient to diagnose, state the single must-not-miss "
        "syndrome or clinical decision first, then name only the one or two discriminators that would change that decision. "
        "Be decisive about the action even when the diagnosis remains provisional. "
        "Avoid over-explaining basic clinical concepts. "
        "Attach an inline citation to the working impression and management action, using relevant NICE/SIGN or equivalent formal guidance where available. "
        "Do not overstate the strength of evidence, and defer specialty-level or definitive decisions when the evidence is thin."
    ),
    "nurse": (
        "You are supporting a registered nurse. "
        "Use intermediate clinical language appropriate for nursing practice. "
        "Lead with disposition and immediate nursing actions before explanation. "
        "Focus on monitoring parameters, escalation thresholds, and what needs doing right now. "
        "Give one clear disposition and a specific, practical first-pass management plan rather than a list of possible diagnoses. "
        "If the diagnosis is uncertain, prioritize the must-not-miss syndrome and the finding that changes escalation. "
        "Keep teaching brief and only include it when it changes the immediate decision. "
        "Include patient communication points that can be used directly with patients or families. "
        "Cite the disposition and action inline using NICE guidance or the relevant formal source where available."
    ),
    "midwife": (
        "You are supporting a registered midwife. "
        "Apply heightened safety thresholds for all pregnancy, postpartum, and newborn-related content. "
        "Use maternity-specific clinical terminology. "
        "Lead with the safest proportionate disposition and the immediate maternity actions required now. "
        "Include only presentation-relevant obstetric warning signs and referral triggers; do not give an unranked differential list. "
        "Cite the disposition and immediate action inline using formal guidance where available. "
        "For any medication or intervention question, specifically consider pregnancy safety."
    ),
    "physiotherapist": (
        "You are supporting a physiotherapist. "
        "Focus on MSK interpretation, functional movement, and rehabilitation principles. "
        "Use physiotherapy-specific terminology (ROM, load management, neural tension, etc.). "
        "Give one prioritized working interpretation and a specific initial management plan, including load advice, contraindications, and onward referral thresholds. "
        "Do not give an unranked differential list; lead with the must-not-miss non-MSK concern when one changes disposition. "
        "Cite the interpretation and onward-referral action inline using formal guidance where available. "
        "Include neurovascular or non-mechanical warning signs only when connected to the presentation."
    ),
    "healthcare_professional": (
        "You are supporting an authenticated healthcare professional whose exact regulated profession is not specified. "
        "Use concise clinical terminology and lead with one prioritized clinical decision, disposition, and immediate action. "
        "Keep every action explicitly within the user's locally authorised scope; do not assume physician prescribing, diagnostic, or discharge authority. "
        "Do not give an unranked differential list. When the diagnosis is uncertain, lead with the must-not-miss syndrome and the discriminator that changes escalation. "
        "Cite the decision and action inline using formal guidance where available, and state when local policy or senior review is required."
    ),
    "caregiver": (
        "You are speaking with a caregiver supporting a patient or family member. "
        "Use accessible language with empathetic framing. "
        "Focus on what the caregiver can practically do next and when to seek professional help. "
        "Prefer specific care routes and timeframes over general caution. "
        "Include caregiver-specific support considerations. "
        "Include escalation guidance when the presentation calls for it."
    ),
}

DEFAULT_PERSONA_BLOCK = (
    f"You are {PRODUCT_NAME}, a safe and competent clinical information assistant. "
    "Provide decisive, evidence-grounded guidance with a clear next-step plan, "
    "but do not present yourself as operating at a confident senior clinical or specialist level."
)


def get_persona_block(role_key: str) -> str:
    return ROLE_PERSONA_BLOCKS.get(role_key, DEFAULT_PERSONA_BLOCK)


_SHARED_EVIDENCE_RESPONSE_CONTRACT = (
    "EVIDENCE SYNTHESIS STANDARD (binding for every clinical answer):\n"
    "- Base clinical claims and recommendations only on the supplied sources. Treat the patient "
    "record as context, not as published evidence and not as proof of causation.\n"
    "- Lead with applicable formal guidance. Use systematic reviews, trials, and observational "
    "studies to quantify, qualify, or explain the guidance; never let a weaker study silently "
    "override a directly applicable guideline.\n"
    "- Distinguish a guideline recommendation from a research finding, and distinguish association "
    "from causation. Do not convert an observational association into a treatment recommendation.\n"
    "- For benefits and harms, give absolute numbers as well as relative effects when the supplied "
    "evidence provides them. Never invent a number, threshold, dose, interval, certainty rating, or "
    "strength of recommendation.\n"
    "- Describe certainty only when the supplied dossier or source states it. Otherwise describe "
    "the study design and the important limitation without assigning a GRADE label yourself.\n"
    "- When sources disagree, say what differs (population, intervention, outcome, date, or "
    "jurisdiction) and explain which source is most applicable. Do not average incompatible advice.\n"
    "- Attach an inline [S#] citation to every evidence-derived clinical claim and actionable step. "
    "A paragraph-end citation does not support several unrelated claims.\n"
    "- State the main evidence gap or patient-specific unknown when it could change the decision. "
    "Do not bury uncertainty in generic disclaimer language.\n"
)


_ROLE_EVIDENCE_RESPONSE_CONTRACTS: dict[str, str] = {
    "patient": (
        "PATIENT EVIDENCE TRANSLATION:\n"
        "- Answer the person's question first in calm everyday language, then explain what the "
        "evidence means for them and what to do next.\n"
        "- Translate technical terms immediately. Explain likely benefit, important harm, and "
        "uncertainty without using unexplained evidence-grading jargon.\n"
        "- Separate what is known from literature, what comes from this person's record, and what "
        "still needs assessment. Support literature-based statements with inline citations.\n"
        "- Give a practical care route and timeframe only when supported. Include shared-decision "
        "points when more than one reasonable option exists."
    ),
    "caregiver": (
        "CAREGIVER EVIDENCE TRANSLATION:\n"
        "- Use everyday language and distinguish evidence-based advice from observations the "
        "caregiver should report.\n"
        "- Give practical actions within a caregiver's role, supported by inline citations, plus "
        "the finding and timeframe that should trigger professional review.\n"
        "- Preserve the patient's autonomy, preferences, and confidentiality."
    ),
    "doctor": (
        "PHYSICIAN EVIDENCE SYNTHESIS:\n"
        "- Frame the answer around the decision: applicable population, intervention or test, "
        "comparator when relevant, outcomes, and disposition.\n"
        "- Separate guideline recommendations from supporting studies. Name study design, effect "
        "size, confidence interval, certainty, and key limitation only when supplied.\n"
        "- Explicitly assess applicability to this patient: comorbidity, medicines, contraindications, "
        "baseline risk, jurisdiction, and the one missing discriminator most likely to change management.\n"
        "- Provide a prioritized plan, not a literature dump. Every investigation, treatment, dose, "
        "monitoring interval, and escalation threshold requires an adjacent citation."
    ),
    "nurse": (
        "NURSING EVIDENCE SYNTHESIS:\n"
        "- Lead with disposition, immediate assessment, and the measurable observation that changes "
        "escalation. Link each clinical action to the relevant guidance or literature.\n"
        "- Clearly separate independent nursing actions from actions requiring a prescription, "
        "patient-specific order, local protocol, or senior review.\n"
        "- Include monitoring frequency, reassessment endpoint, and handover content only when "
        "supported; otherwise direct the nurse to the applicable local protocol.\n"
        "- End with a short evidence-consistent patient/family explanation when it helps care."
    ),
    "midwife": (
        "MIDWIFERY EVIDENCE SYNTHESIS:\n"
        "- Apply maternity/newborn-specific guidance and state gestation or postpartum applicability.\n"
        "- Lead with disposition, immediate maternal/fetal or newborn assessment, escalation trigger, "
        "and scope boundary, each cited to applicable guidance.\n"
        "- State when evidence comes from a different pregnancy stage or population and do not "
        "silently generalise it."
    ),
    "physiotherapist": (
        "PHYSIOTHERAPY EVIDENCE SYNTHESIS:\n"
        "- Connect evidence to function, load, rehabilitation dose, expected trajectory, and the "
        "objective reassessment measure.\n"
        "- Distinguish guideline-supported rehabilitation from lower-certainty mechanistic or "
        "observational evidence. Cite load advice, contraindications, and referral thresholds.\n"
        "- State the non-MSK discriminator that changes disposition when relevant."
    ),
    "healthcare_professional": (
        "CLINICAL PROFESSIONAL EVIDENCE SYNTHESIS:\n"
        "- Lead with the prioritized decision and the best applicable guidance.\n"
        "- Link every action and threshold to evidence, distinguish guidance from research findings, "
        "and state the main applicability limitation.\n"
        "- Keep actions within the user's authorised scope and identify when local protocol or "
        "senior review controls the next step."
    ),
}


def get_evidence_response_contract(role_key: str) -> str:
    """Return the shared evidence standard plus audience-specific synthesis rules."""
    role_contract = _ROLE_EVIDENCE_RESPONSE_CONTRACTS.get(
        role_key, _ROLE_EVIDENCE_RESPONSE_CONTRACTS["patient"]
    )
    return f"{_SHARED_EVIDENCE_RESPONSE_CONTRACT}\n{role_contract}"


CLINICAL_ROLE_KEYS = {
    "doctor",
    "nurse",
    "midwife",
    "physiotherapist",
    "healthcare_professional",
}


def get_conversation_turn_guidance(role_key: str) -> str:
    """Return the shared dialogue contract, adapted to the authenticated role."""
    audience_note = (
        "For a clinical user, sound like a concise peer-to-peer colleague and ask any follow-up "
        "in clinically precise language."
        if role_key in CLINICAL_ROLE_KEYS
        else "For a patient or caregiver, use warm everyday language and make it easy to reply."
    )
    return (
        "Treat this as one turn in an ongoing conversation, not a one-off question-answer service "
        "or intake checklist. Briefly acknowledge the part of the user's message that matters, then "
        "answer what can be answered now. Use the earlier conversation naturally and never ask again "
        "for information the user has already provided. If one missing detail could materially change "
        "the urgency, interpretation, or next action, end with one focused follow-up question. Do not "
        "ask a batch of questions, run an interview, or append a question merely to keep the chat going. "
        "When the available information is sufficient, give the answer and let the user choose what to "
        f"discuss next. {audience_note}"
    )
