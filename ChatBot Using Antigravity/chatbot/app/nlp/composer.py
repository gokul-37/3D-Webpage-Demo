"""
Template-Based Natural Language Generation (NLG) Composer for Lafora Guidance.

Theory & Surface Realization Architecture
-----------------------------------------
Instead of free-form generative AI (which risks clinical hallucination or
inappropriate diagnostic claims), MediBot uses deterministic Template-Based NLG
backed strictly by verified reference material in ``program_policy.json`` and
retrieved FAQ passages:

1. **Non-Diagnostic Guardrails**: Every clinical/symptom template states clearly
   that this guide shares general educational information only and cannot
   diagnose or rule out Lafora disease.
2. **Official Eligibility Transparency**: Outcome templates summarize the
   user's responses first, use neutral clinician/program wording, and explicitly
   note that official program staff make or confirm final eligibility decisions.
3. **Structured Card Payloads**: Emits dictionary payloads compatible with the
   existing ``.appt-card`` / ``.picker-card`` UI components without requiring HTML
   or CSS modifications.
"""

from __future__ import annotations

import random
from typing import Any

from chatbot.app.nlp.intent import INTENT_DISPLAY_LABELS
from chatbot.app.nlp.retrieval import FAQRetrievalResult
from chatbot.app.services.program_policy import (
    PolicyEvaluationResult,
    ProgramPolicyEngine,
    QuestionnaireQuestion,
)


class ResponseComposer:
    """Compassionate, plain-language NLG composer grounded in policy config."""

    def __init__(
        self,
        policy_engine: ProgramPolicyEngine,
        rng: random.Random | None = None,
    ) -> None:
        self.policy = policy_engine
        self.rng = rng or random.Random()

    def _pick(self, variants: list[str]) -> str:
        return self.rng.choice(variants)

    def compose_greeting(self) -> str:
        return self._pick(
            [
                (
                    "Hello, and welcome. I'm **MediBot**, a patient and caregiver guide for **Lafora disease symptom information** "
                    "and **Chelsea's Hope / Probably Genetic no-cost genetic testing guidance**.\n\n"
                    "You don't need to sign in or share personal contact details here. Ask about Lafora symptoms, the US testing & "
                    "saliva kit process, or start our brief 5-question guidance check anytime."
                ),
                (
                    "Hi there. I can share plain-language background on **Lafora disease** (pediatric seizures, myoclonic jerks, "
                    "developmental changes), explain the referenced **no-cost genetic testing & counseling program**, or walk you through "
                    "a short, skip-friendly guidance questionnaire. How can I help today?"
                ),
            ]
        )

    def compose_thanks(self) -> str:
        return self._pick(
            [
                "You're very welcome. Take all the time you need—I'm here if you'd like to review symptoms, check FAQs, or step through the questionnaire.",
                "Happy to help. Feel free to ask another question about Lafora disease, genetic counseling, or how to reach Chelsea's Hope.",
            ]
        )

    def compose_goodbye(self) -> str:
        return self._pick(
            [
                "Take care. Your temporary session answers clear automatically on exit or after brief inactivity. Wishing you and your family support and clarity.",
                "Goodbye for now. Remember that a pediatric neurologist or genetic counselor is always the best partner for evaluating individual symptoms.",
            ]
        )

    def compose_urgent_care(self) -> str:
        return (
            "**Seek Immediate Emergency Care**\n\n"
            f"{self.policy.urgent_care_message}\n\n"
            "If this is an urgent medical situation right now, please step away from this webpage and contact local emergency services immediately."
        )

    def compose_non_diagnostic_boundary(self) -> str:
        return (
            "**Important Note:** I cannot diagnose or rule out Lafora disease, assess a specific child's diagnosis, "
            "or prescribe treatment. Only a qualified healthcare professional (such as a pediatric neurologist or clinical geneticist) "
            "can evaluate individual symptoms and medical history.\n\n"
        )

    def compose_symptom_info(
        self,
        topic_title: str | None = None,
        faq_result: FAQRetrievalResult | None = None,
        asks_for_diagnosis: bool = False,
    ) -> str:
        prefix = self.compose_non_diagnostic_boundary() if asks_for_diagnosis else ""

        if faq_result and faq_result.above_threshold and faq_result.best_match:
            match = faq_result.best_match
            body = (
                f"**{match.question}**\n\n"
                f"{match.answer}\n\n"
                "_For personal evaluation, please discuss these observations with a pediatric neurologist or genetic counselor._"
            )
            return f"{prefix}{body}"

        if topic_title:
            for topic in self.policy.topics:
                if topic.get("title", "").lower() == topic_title.lower():
                    return (
                        f"{prefix}**{topic['title']}** _(Educational Summary)_\n\n"
                        f"{topic['summary']} {topic['details']}\n\n"
                        "_This educational overview does not diagnose any condition. You can explore the 5-step guidance questionnaire "
                        "or speak with a qualified clinician._"
                    )

        return (
            f"{prefix}**Lafora Disease & Pediatric Symptoms (Educational Overview)**\n\n"
            "Lafora disease is a rare inherited neurological condition caused by variants in **EPM2A** or **EPM2B (NHLRC1)**. "
            "Early features often overlap with more common childhood or adolescent epilepsies and may include:\n"
            "- **Sudden myoclonic jerks** or unexplained generalized/visual seizures\n"
            "- **Progressive developmental or school changes** (attention, memory, learning)\n"
            "- **Ataxia, walking unsteadiness, or speech changes** over time\n\n"
            "Would you like to begin the **5-question guidance questionnaire** or ask how the **no-cost genetic testing program** works?"
        )

    def compose_faq_answer(
        self,
        faq_result: FAQRetrievalResult,
        mid_questionnaire_prompt: str | None = None,
    ) -> str:
        match = faq_result.best_match
        assert match is not None
        confidence_pct = round(faq_result.confidence * 100)
        reply = (
            f"**{match.question}** _({match.category} · confidence {confidence_pct}%)_\n\n"
            f"{match.answer}"
        )
        if mid_questionnaire_prompt:
            reply += f"\n\n---\n_Your questionnaire progress is saved._ {mid_questionnaire_prompt}"
        return reply

    def compose_contact_info(self) -> str:
        c = self.policy.contact
        return (
            "**Contact the Program or Connect with a Clinician**\n\n"
            f"- **Organization:** {c.get('organization', 'Chelsea’s Hope Lafora Children Research Fund')}\n"
            f"- **Official Symptom Checker Page:** {c.get('program_url', 'https://chelseashope.org/lafora-disease-symptom-checker/')}\n"
            f"- **Email:** `{c.get('email', 'info@chelseashope.org')}`\n"
            f"- **Phone:** `{c.get('phone', '859-913-0575')}`\n\n"
            "Because official clinical inclusion rules are confirmed directly by program staff, contacting Chelsea's Hope "
            "or consulting a **pediatric neurologist / genetic counselor** is the clearest next step—especially if you live outside "
            "the United States or want to verify current enrollment availability."
        )

    def compose_question_prompt(
        self,
        question: QuestionnaireQuestion,
        step_index: int,
        total_steps: int,
        updated_label: str | None = None,
        prefill_note: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        prefix_parts: list[str] = []
        if updated_label:
            prefix_parts.append(
                f"Got it—I updated **{updated_label}** while keeping the rest of your answers."
            )
        if prefill_note:
            prefix_parts.append(prefill_note)

        intro = self._pick(
            [
                "Let's continue the short guidance questionnaire.",
                "Here is the next guidance question:",
                "Moving to the next brief question:",
            ]
        )
        header = " ".join(prefix_parts) if prefix_parts else intro

        options_md = " · ".join(f"**{opt}**" for opt in question.options)
        text = (
            f"{header}\n\n"
            f"**Question {step_index + 1} of {total_steps} — {question.field_label}**\n"
            f"{question.prompt}\n\n"
            f"Options: {options_md}\n"
            "_(You can skip this question, ask any general FAQ, edit an earlier answer, restart, or exit anytime.)_"
        )

        card = {
            "card_type": "question_picker",
            "title": f"Guidance Step {step_index + 1} of {total_steps}: {question.field_label}",
            "prompt": question.prompt,
            "question_id": question.id,
            "options": question.options,
            "step": step_index + 1,
            "total_steps": total_steps,
        }
        return text, card

    def _build_answer_rows(self, answers: dict[str, str]) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        for idx, q in enumerate(self.policy.questions, start=1):
            val = answers.get(q.id, "Not answered")
            rows.append(
                {
                    "step": str(idx),
                    "question_id": q.id,
                    "label": q.field_label,
                    "value": val,
                }
            )
        return rows

    def compose_answer_summary(
        self, answers: dict[str, str], updated_label: str | None = None
    ) -> tuple[str, dict[str, Any]]:
        rows = self._build_answer_rows(answers)
        lines = [
            f"- **{r['step']}. {r['label']}:** {r['value']}" for r in rows
        ]
        lead = (
            f"Updated **{updated_label}**. Here is your updated summary before viewing guidance:"
            if updated_label
            else "Here is a summary of your answers before we display general guidance:"
        )
        text = (
            f"{lead}\n\n"
            + "\n".join(lines)
            + "\n\nClick **Confirm & View Result** (or reply _yes_) to view neutral program guidance, "
            "or tell me which answer you'd like to edit (for example, _\"change residence to No\"_)."
        )
        card = {
            "card_type": "questionnaire_summary",
            "title": "Review Your Questionnaire Answers",
            "rows": rows,
            "note": "No identifying details are stored; you may edit, restart, or exit before viewing guidance.",
        }
        return text, card

    def compose_guidance_outcome(
        self,
        answers: dict[str, str],
        evaluation: PolicyEvaluationResult,
    ) -> tuple[str, dict[str, Any]]:
        rows = self._build_answer_rows(answers)
        facts = evaluation.verified_facts
        c = evaluation.contact

        summary_bullets = "\n".join(f"- **{r['label']}:** {r['value']}" for r in rows)
        criteria_note = (
            ""
            if evaluation.clinical_criteria_supplied
            else (
                "\n- **Official Decision Note:** Specific clinical criteria are not encoded here; "
                "**Chelsea's Hope / Probably Genetic program staff make or confirm final eligibility decisions.**"
            )
        )

        text = (
            "### Guidance Summary & Next Steps\n\n"
            "**What You Shared:**\n"
            f"{summary_bullets}\n\n"
            f"**Guidance Result:** {evaluation.outcome_text}\n\n"
            "**Verified Reference Process (Chelsea's Hope / Probably Genetic):**\n"
            f"- **Program Cost & Scope:** {facts.get('cost_statement', '')}\n"
            f"- **US Availability:** {facts.get('availability_note', '')}\n"
            f"- **At-Home Collection:** {facts.get('kit_process', '')}\n"
            f"- **Timeline:** {facts.get('result_turnaround', '')}\n"
            f"- **Counseling:** {facts.get('genetic_counseling', '')}{criteria_note}\n\n"
            "**Contact & Clinical Support:**\n"
            f"- Official page: {c.get('program_url', 'https://chelseashope.org/lafora-disease-symptom-checker/')}\n"
            f"- Email `{c.get('email', 'info@chelseashope.org')}` · Phone `{c.get('phone', '859-913-0575')}`\n\n"
            "_Important: This guidance tool does NOT diagnose or rule out Lafora disease and does not replace care from a qualified clinician._"
        )

        card = {
            "card_type": "guidance_outcome",
            "title": "Informational Guidance Result",
            "outcome_code": evaluation.outcome_code,
            "outcome_text": evaluation.outcome_text,
            "clinical_criteria_supplied": evaluation.clinical_criteria_supplied,
            "rows": rows,
            "verified_facts": facts,
            "contact": c,
            "non_diagnostic_notice": "Educational guidance only — does not diagnose, rule out disease, or confirm official eligibility.",
        }
        return text, card

    def compose_exited(self) -> str:
        return (
            "I've closed the questionnaire and cleared those temporary answers from this session.\n\n"
            "You can still ask about Lafora symptoms, the at-home kit and 6–8 week turnaround, "
            "how to contact Chelsea's Hope, or start fresh anytime."
        )

    def compose_low_confidence_clarification(
        self,
        suggested_intents: list[str],
        faq_result: FAQRetrievalResult | None = None,
    ) -> str:
        if faq_result and faq_result.above_threshold and faq_result.best_match:
            return self.compose_faq_answer(faq_result)

        labels = [
            INTENT_DISPLAY_LABELS.get(intent_key, intent_key.replace("_", " ").title())
            for intent_key in suggested_intents[:2]
        ]
        hint = " or ".join(f"**{lbl}**" for lbl in labels) if labels else "**symptom information** or **starting the questionnaire**"
        return (
            "I want to make sure I point you to the most helpful information. "
            f"Were you looking for {hint}?\n\n"
            "You can tap a quick option below or ask in your own words."
        )
