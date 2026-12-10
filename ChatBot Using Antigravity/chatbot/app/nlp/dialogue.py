"""
Finite-State Machine (FSM) Dialogue Manager for Lafora Guidance MediBot.

Theory & Dialogue Architecture
------------------------------
Multi-turn health guidance requires tracking context across answers, interruptions,
revisions, and explicit safety boundaries:

1. **States (``DialogueState``)**:
   - ``IDLE``: Answers condition/program questions, contact details, greetings,
     or launches the configurable guidance questionnaire.
   - ``QUESTIONNAIRE_ACTIVE``: Guides through ``ProgramPolicyEngine.questions``
     one step at a time while supporting mixed-initiative pre-filling, skipping,
     mid-flow FAQ interruptions without losing progress, restarting, and exiting.
   - ``QUESTIONNAIRE_SUMMARY``: Always summarizes all collected/skipped answers
     BEFORE displaying any neutral guidance outcome, letting users review or
     edit earlier responses in place.
   - ``QUESTIONNAIRE_COMPLETED``: Displays neutral clinician/program guidance
     while permitting answer revisions, restart, or session clearing.

2. **Clinical & Privacy Boundaries**:
   - **Urgent Care Priority**: Urgent seizure/breathing/emergency red-flag
     utterances bypass every state immediately and direct users to local
     emergency services (911) without attempting triage or diagnosis.
   - **Non-Diagnostic Enforcement**: Diagnostic/prescription phrasing triggers
     an explicit boundary noting this educational tool cannot diagnose or rule
     out Lafora disease or make formal clinical eligibility decisions.
   - **Minimal Ephemeral Storage**: Answers reside only in short-lived Redis
     session memory (default 15-minute TTL) and clear on restart or exit.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from chatbot.app.config import settings
from chatbot.app.nlp.composer import ResponseComposer
from chatbot.app.nlp.entities import EntityExtractor, ExtractedEntities
from chatbot.app.nlp.intent import (
    INTENT_DISPLAY_LABELS,
    IntentClassifier,
    IntentPrediction,
)
from chatbot.app.nlp.retrieval import HybridFAQRetriever
from chatbot.app.services.privacy import (
    mask_dict,
    mask_sensitive_text,
    redact_for_storage,
)
from chatbot.app.services.program_policy import ProgramPolicyEngine, QuestionnaireQuestion
from chatbot.app.services.session_store import SessionContext, SessionStore


logger = logging.getLogger(__name__)


class DialogueState(str, Enum):
    """Finite-state machine states for Lafora guidance sessions."""

    IDLE = "IDLE"
    QUESTIONNAIRE_ACTIVE = "QUESTIONNAIRE_ACTIVE"
    QUESTIONNAIRE_SUMMARY = "QUESTIONNAIRE_SUMMARY"
    QUESTIONNAIRE_COMPLETED = "QUESTIONNAIRE_COMPLETED"


@dataclass
class DialogueTurnResult:
    """Structured output of one guidance turn consumed by FastAPI routers."""

    session_id: str
    reply: str
    intent: str
    confidence: float
    state: str
    entities: dict[str, Any]
    answers: dict[str, Any] = field(default_factory=dict)
    quick_replies: list[str] = field(default_factory=list)
    card: dict[str, Any] | None = None
    faq_result: dict[str, Any] | None = None
    explainability: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DialogueManager:
    """
    Coordinates intent classification, entity/policy-option extraction,
    configurable FSM questionnaire navigation, hybrid FAQ retrieval, and NLG.
    """

    def __init__(
        self,
        intent_classifier: IntentClassifier,
        entity_extractor: EntityExtractor,
        policy_engine: ProgramPolicyEngine,
        session_store: SessionStore,
        faq_retriever: HybridFAQRetriever,
        response_composer: ResponseComposer | None = None,
    ) -> None:
        self.intent_classifier = intent_classifier
        self.entity_extractor = entity_extractor
        self.policy = policy_engine
        self.session_store = session_store
        self.faq_retriever = faq_retriever
        self.composer = response_composer or ResponseComposer(policy_engine=policy_engine)

    def _next_unanswered_question(
        self, answers: dict[str, Any]
    ) -> tuple[int, QuestionnaireQuestion] | None:
        for idx, q in enumerate(self.policy.questions):
            if q.id not in answers:
                return idx, q
        return None

    def _question_index(self, question_id: str | None) -> int | None:
        if not question_id:
            return None
        for idx, q in enumerate(self.policy.questions):
            if q.id == question_id:
                return idx
        return None

    @staticmethod
    def _build_explainability(
        pred: IntentPrediction,
        entities: ExtractedEntities,
        state_before: str,
        state_after: str,
        faq_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "normalized_text": mask_sensitive_text(pred.normalized_text),
            "corrected_text": mask_sensitive_text(pred.corrected_text),
            "spelling_corrections": pred.corrections,
            "model_used": pred.model_used,
            "raw_intent": pred.raw_intent,
            "final_intent": pred.intent,
            "confidence": pred.confidence,
            "cosine_similarity": pred.cosine_similarity,
            "is_low_confidence": pred.is_low_confidence,
            "safety_override": pred.safety_override,
            "top_candidates": pred.top_candidates,
            "extracted_entities": mask_dict(entities.to_dict(non_empty_only=True)),
            "state_transition": f"{state_before} -> {state_after}",
            "faq_retrieval": faq_meta,
        }

    def _finalize(
        self,
        ctx: SessionContext,
        pred: IntentPrediction,
        entities: ExtractedEntities,
        state_before: str,
        reply: str,
        quick_replies: list[str] | None = None,
        card: dict[str, Any] | None = None,
        faq_meta: dict[str, Any] | None = None,
        store_turn_history: bool = True,
    ) -> DialogueTurnResult:
        ctx.turn_count += 1
        if store_turn_history:
            ctx.history.append(
                {
                    "role": "user",
                    "content": redact_for_storage(
                        pred.normalized_text or "",
                        allow_store=settings.store_sensitive_text,
                    ),
                    "intent": pred.intent,
                    "confidence": pred.confidence,
                    "state": state_before,
                    "card": None,
                }
            )
            ctx.history.append(
                {
                    "role": "bot",
                    "content": reply,
                    "intent": pred.intent,
                    "confidence": pred.confidence,
                    "state": ctx.state,
                    "card": card,
                }
            )
        self.session_store.save(ctx)

        logger.info(
            "LaforaGuide turn session=%s intent=%s conf=%.3f transition=%s->%s",
            ctx.session_id,
            pred.intent,
            pred.confidence,
            state_before,
            ctx.state,
        )

        return DialogueTurnResult(
            session_id=ctx.session_id,
            reply=reply,
            intent=pred.intent,
            confidence=pred.confidence,
            state=ctx.state,
            entities=entities.to_dict(non_empty_only=True),
            answers=dict(ctx.answers),
            quick_replies=quick_replies or [],
            card=card,
            faq_result=faq_meta,
            explainability=self._build_explainability(
                pred=pred,
                entities=entities,
                state_before=state_before,
                state_after=ctx.state,
                faq_meta=faq_meta,
            ),
        )

    def _prompt_next_or_summary(
        self,
        ctx: SessionContext,
        updated_label: str | None = None,
        prefill_note: str | None = None,
    ) -> tuple[str, list[str], dict[str, Any]]:
        nxt = self._next_unanswered_question(ctx.answers)
        if nxt is not None:
            idx, q = nxt
            ctx.state = DialogueState.QUESTIONNAIRE_ACTIVE.value
            ctx.question_cursor = idx
            ctx.pending_question_id = q.id
            text, card = self.composer.compose_question_prompt(
                question=q,
                step_index=idx,
                total_steps=len(self.policy.questions),
                updated_label=updated_label,
                prefill_note=prefill_note,
            )
            chips = list(q.options) + ["Restart", "Exit"]
            return text, chips, card

        ctx.state = DialogueState.QUESTIONNAIRE_SUMMARY.value
        ctx.pending_question_id = None
        text, card = self.composer.compose_answer_summary(
            answers=ctx.answers, updated_label=updated_label
        )
        chips = ["Confirm & View Result", "Edit Residence", "Restart", "Exit"]
        return text, chips, card

    def _start_questionnaire(
        self, ctx: SessionContext, entities: ExtractedEntities
    ) -> tuple[str, list[str], dict[str, Any]]:
        ctx.clear_questionnaire()
        ctx.state = DialogueState.QUESTIONNAIRE_ACTIVE.value
        ctx.active_intent = "start_questionnaire"

        prefill_note: str | None = None
        if entities.explicit_answers:
            for k, v in entities.explicit_answers.items():
                if k in self.policy.question_map:
                    ctx.answers[k] = v
            if ctx.answers:
                labels = [
                    f"{self.policy.question_map[k].field_label}: {v}"
                    for k, v in ctx.answers.items()
                ]
                prefill_note = (
                    "I noted **" + "; ".join(labels) + "** from your message."
                )

        return self._prompt_next_or_summary(ctx, prefill_note=prefill_note)

    def _handle_faq_or_symptom_or_contact(
        self,
        message: str,
        intent_name: str,
        entities: ExtractedEntities,
        mid_questionnaire_prompt: str | None = None,
    ) -> tuple[str, list[str], dict[str, Any] | None]:
        faq_meta: dict[str, Any] | None = None

        if intent_name == "contact_program":
            reply = self.composer.compose_contact_info()
            if mid_questionnaire_prompt:
                reply += f"\n\n---\n_Your questionnaire answers remain saved._ {mid_questionnaire_prompt}"
            chips = (
                ["Continue Questionnaire", "Show Summary", "Restart"]
                if mid_questionnaire_prompt
                else ["Start Questionnaire", "US Availability FAQ", "Lafora Symptoms"]
            )
            return reply, chips, faq_meta

        retrieval = self.faq_retriever.retrieve(message)
        faq_meta = retrieval.to_dict() if retrieval.best_match else None

        if intent_name == "symptom_info" or entities.asks_for_diagnosis:
            reply = self.composer.compose_symptom_info(
                topic_title=entities.symptom_topic,
                faq_result=retrieval if retrieval.above_threshold else None,
                asks_for_diagnosis=entities.asks_for_diagnosis,
            )
            if mid_questionnaire_prompt:
                reply += f"\n\n---\n_Your questionnaire answers remain saved._ {mid_questionnaire_prompt}"
            chips = (
                ["Continue Questionnaire", "Show Summary", "Contact Chelsea's Hope"]
                if mid_questionnaire_prompt
                else [
                    "Start Questionnaire",
                    "How does the saliva kit work?",
                    "Contact Chelsea's Hope",
                ]
            )
            return reply, chips, faq_meta

        # Program / General FAQ lookup
        if retrieval.above_threshold and retrieval.best_match is not None:
            reply = self.composer.compose_faq_answer(
                retrieval, mid_questionnaire_prompt=mid_questionnaire_prompt
            )
            chips = (
                ["Continue Questionnaire", "Show Summary", "Restart"]
                if mid_questionnaire_prompt
                else [
                    "Start Questionnaire",
                    "Results turnaround time?",
                    "Contact Chelsea's Hope",
                ]
            )
            return reply, chips, faq_meta

        reply = self.composer.compose_low_confidence_clarification(
            ["symptom_info", "start_questionnaire"], faq_result=retrieval
        )
        if mid_questionnaire_prompt:
            reply += f"\n\n---\n{mid_questionnaire_prompt}"
        chips = (
            ["Continue Questionnaire", "Contact Chelsea's Hope"]
            if mid_questionnaire_prompt
            else ["Start Questionnaire", "What is Lafora disease?", "Contact Chelsea's Hope"]
        )
        return reply, chips, faq_meta

    def handle_message(
        self,
        message: str,
        session_id: str | None = None,
        model_type: str = "embedding_svm",
    ) -> DialogueTurnResult:
        """Process a single patient/caregiver turn safely through the FSM."""
        ctx = self.session_store.get_or_create(session_id)
        state_before = ctx.state

        pred = self.intent_classifier.predict(message, model_type=model_type)
        entities = self.entity_extractor.extract(
            message, active_question_id=ctx.pending_question_id
        )

        # 1. Urgent care always overrides every active dialogue state immediately.
        if pred.intent == "urgent_care" or pred.safety_override:
            reply = self.composer.compose_urgent_care()
            urgent_card = {
                "card_type": "urgent_care",
                "title": "Urgent Medical Care Guidance",
                "body": self.policy.urgent_care_message,
            }
            return self._finalize(
                ctx=ctx,
                pred=pred,
                entities=entities,
                state_before=state_before,
                reply=reply,
                quick_replies=["Contact Chelsea's Hope", "What is Lafora disease?"],
                card=urgent_card,
                store_turn_history=False,
            )

        # 2. Global Restart / Exit controls when questionnaire is active, summary, or completed.
        if entities.is_exit and ctx.state != DialogueState.IDLE.value:
            ctx.clear_questionnaire()
            return self._finalize(
                ctx=ctx,
                pred=pred,
                entities=entities,
                state_before=state_before,
                reply=self.composer.compose_exited(),
                quick_replies=[
                    "Start Questionnaire",
                    "What is Lafora disease?",
                    "Contact Chelsea's Hope",
                ],
            )

        if entities.is_restart:
            reply, chips, card = self._start_questionnaire(ctx, ExtractedEntities())
            reply = (
                "All earlier answers were cleared so you can begin fresh.\n\n"
                + reply
            )
            return self._finalize(
                ctx=ctx,
                pred=pred,
                entities=entities,
                state_before=state_before,
                reply=reply,
                quick_replies=chips,
                card=card,
            )

        # 3. Handle diagnostic requests proactively anywhere in the conversation
        if entities.asks_for_diagnosis and pred.intent not in {
            "start_questionnaire",
            "questionnaire_action",
        }:
            mid_prompt = (
                f"To resume: **{self.policy.question_map[ctx.pending_question_id].prompt}**"
                if ctx.pending_question_id in self.policy.question_map
                else None
            )
            reply, chips, faq_meta = self._handle_faq_or_symptom_or_contact(
                message=message,
                intent_name="symptom_info",
                entities=entities,
                mid_questionnaire_prompt=mid_prompt,
            )
            return self._finalize(
                ctx=ctx,
                pred=pred,
                entities=entities,
                state_before=state_before,
                reply=reply,
                quick_replies=chips,
                faq_meta=faq_meta,
            )

        # 4. Active Questionnaire / Summary / Post-Completion Revision FSM
        if ctx.state in {
            DialogueState.QUESTIONNAIRE_ACTIVE.value,
            DialogueState.QUESTIONNAIRE_SUMMARY.value,
            DialogueState.QUESTIONNAIRE_COMPLETED.value,
        }:
            # Mid-flow navigation: resume explicit prompt when user clicks "Continue Questionnaire"
            if message.strip().lower() in {"continue questionnaire", "continue"}:
                reply, chips, card = self._prompt_next_or_summary(ctx)
                return self._finalize(
                    ctx=ctx,
                    pred=pred,
                    entities=entities,
                    state_before=state_before,
                    reply=reply,
                    quick_replies=chips,
                    card=card,
                )

            if message.strip().lower() in {
                "start questionnaire again",
                "restart questionnaire",
            }:
                reply, chips, card = self._start_questionnaire(ctx, ExtractedEntities())
                return self._finalize(
                    ctx=ctx,
                    pred=pred,
                    entities=entities,
                    state_before=state_before,
                    reply=reply,
                    quick_replies=chips,
                    card=card,
                )

            if message.strip().lower() in {"exit & clear answers", "clear answers"}:
                ctx.clear_questionnaire()
                return self._finalize(
                    ctx=ctx,
                    pred=pred,
                    entities=entities,
                    state_before=state_before,
                    reply=self.composer.compose_exited(),
                    quick_replies=[
                        "Start Questionnaire",
                        "What is Lafora disease?",
                        "Contact Chelsea's Hope",
                    ],
                )

            # Go back one question cleanly without wiping other answers
            if entities.is_go_back:
                prev_idx = (
                    len(self.policy.questions) - 1
                    if ctx.state == DialogueState.QUESTIONNAIRE_SUMMARY.value
                    else max(0, ctx.question_cursor - 1)
                )
                prev_q = self.policy.get_question(prev_idx)
                if prev_q is not None:
                    ctx.state = DialogueState.QUESTIONNAIRE_ACTIVE.value
                    ctx.question_cursor = prev_idx
                    ctx.pending_question_id = prev_q.id
                    reply, card = self.composer.compose_question_prompt(
                        question=prev_q,
                        step_index=prev_idx,
                        total_steps=len(self.policy.questions),
                    )
                    return self._finalize(
                        ctx=ctx,
                        pred=pred,
                        entities=entities,
                        state_before=state_before,
                        reply=reply,
                        quick_replies=list(prev_q.options) + ["Restart", "Exit"],
                        card=card,
                    )

            # Explicit request to jump to summary
            if entities.is_summary_request and ctx.answers:
                ctx.state = DialogueState.QUESTIONNAIRE_SUMMARY.value
                ctx.pending_question_id = None
                reply, card = self.composer.compose_answer_summary(ctx.answers)
                return self._finalize(
                    ctx=ctx,
                    pred=pred,
                    entities=entities,
                    state_before=state_before,
                    reply=reply,
                    quick_replies=["Confirm & View Result", "Edit Residence", "Restart", "Exit"],
                    card=card,
                )

            # Mid-flow edit/correction (either targeting a field or switching value in place)
            if entities.is_correction or (
                entities.question_target
                and (
                    entities.question_target != ctx.pending_question_id
                    or ctx.state != DialogueState.QUESTIONNAIRE_ACTIVE.value
                )
            ):
                target_id = entities.question_target
                new_val = entities.answer_value
                if not target_id and entities.explicit_answers:
                    target_id, new_val = next(iter(entities.explicit_answers.items()))
                if target_id and target_id in self.policy.question_map:
                    target_q = self.policy.question_map[target_id]
                    if not new_val:
                        new_val = entities.explicit_answers.get(target_id)
                    if new_val:
                        ctx.answers[target_id] = new_val
                        reply, chips, card = self._prompt_next_or_summary(
                            ctx, updated_label=target_q.field_label
                        )
                        return self._finalize(
                            ctx=ctx,
                            pred=pred,
                            entities=entities,
                            state_before=state_before,
                            reply=reply,
                            quick_replies=chips,
                            card=card,
                        )
                    # User asked to edit a specific field without giving the new value yet
                    idx = self._question_index(target_id)
                    if idx is not None:
                        ctx.state = DialogueState.QUESTIONNAIRE_ACTIVE.value
                        ctx.question_cursor = idx
                        ctx.pending_question_id = target_q.id
                        reply, card = self.composer.compose_question_prompt(
                            question=target_q,
                            step_index=idx,
                            total_steps=len(self.policy.questions),
                        )
                        return self._finalize(
                            ctx=ctx,
                            pred=pred,
                            entities=entities,
                            state_before=state_before,
                            reply=f"Sure—you can update **{target_q.field_label}** below.\n\n" + reply,
                            quick_replies=list(target_q.options) + ["Restart", "Exit"],
                            card=card,
                        )

            # Mid-flow FAQ / symptom / contact interruption (preserving all answers)
            if (
                pred.intent in {"program_faq", "symptom_info", "contact_program"}
                and not entities.is_skip
                and not entities.is_confirm
                and not (entities.answer_value and pred.intent != "program_faq")
                and not (
                    ctx.state == DialogueState.QUESTIONNAIRE_ACTIVE.value
                    and entities.answer_value is not None
                    and "?" not in message
                )
            ):
                active_q = (
                    self.policy.question_map.get(ctx.pending_question_id)
                    if ctx.pending_question_id
                    else None
                )
                mid_prompt = (
                    f"Whenever you're ready, we're on **{active_q.field_label}**: _{active_q.prompt}_"
                    if active_q
                    else "Say **Confirm & View Result** whenever you're ready to see the summary outcome."
                )
                reply, chips, faq_meta = self._handle_faq_or_symptom_or_contact(
                    message=message,
                    intent_name=pred.intent,
                    entities=entities,
                    mid_questionnaire_prompt=mid_prompt
                    if ctx.state != DialogueState.QUESTIONNAIRE_COMPLETED.value
                    else None,
                )
                return self._finalize(
                    ctx=ctx,
                    pred=pred,
                    entities=entities,
                    state_before=state_before,
                    reply=reply,
                    quick_replies=chips,
                    faq_meta=faq_meta,
                )

            # Handle confirmation in QUESTIONNAIRE_SUMMARY
            if ctx.state == DialogueState.QUESTIONNAIRE_SUMMARY.value:
                if entities.is_confirm or message.strip().lower() in {
                    "confirm & view result",
                    "show guidance result",
                    "show result",
                    "yes",
                }:
                    eval_res = self.policy.evaluate(ctx.answers)
                    ctx.state = DialogueState.QUESTIONNAIRE_COMPLETED.value
                    ctx.pending_question_id = None
                    reply, card = self.composer.compose_guidance_outcome(
                        ctx.answers, eval_res
                    )
                    return self._finalize(
                        ctx=ctx,
                        pred=pred,
                        entities=entities,
                        state_before=state_before,
                        reply=reply,
                        quick_replies=[
                            "Start Questionnaire Again",
                            "Contact Chelsea's Hope",
                            "How does the saliva kit work?",
                            "Exit & Clear Answers",
                        ],
                        card=card,
                    )

                # If user picked an unambiguous option value on summary, update it cleanly
                if entities.explicit_answers:
                    updated_labels: list[str] = []
                    for q_id, opt_val in entities.explicit_answers.items():
                        if q_id in self.policy.question_map:
                            ctx.answers[q_id] = opt_val
                            updated_labels.append(self.policy.question_map[q_id].field_label)
                    reply, card = self.composer.compose_answer_summary(
                        ctx.answers,
                        updated_label=", ".join(updated_labels) if updated_labels else None,
                    )
                    return self._finalize(
                        ctx=ctx,
                        pred=pred,
                        entities=entities,
                        state_before=state_before,
                        reply=reply,
                        quick_replies=["Confirm & View Result", "Edit Residence", "Restart", "Exit"],
                        card=card,
                    )

                # Re-show summary gently
                reply, card = self.composer.compose_answer_summary(ctx.answers)
                return self._finalize(
                    ctx=ctx,
                    pred=pred,
                    entities=entities,
                    state_before=state_before,
                    reply=reply,
                    quick_replies=["Confirm & View Result", "Edit Residence", "Restart", "Exit"],
                    card=card,
                )

            # Handle active step answer / skip in QUESTIONNAIRE_ACTIVE
            if ctx.state == DialogueState.QUESTIONNAIRE_ACTIVE.value:
                active_q = self.policy.question_map.get(ctx.pending_question_id or "")
                updated_this_turn = False
                if active_q is not None:
                    if entities.is_skip:
                        ctx.answers[active_q.id] = "Skipped"
                        updated_this_turn = True
                    else:
                        if entities.explicit_answers:
                            for k, v in entities.explicit_answers.items():
                                if k in self.policy.question_map:
                                    ctx.answers[k] = v
                                    updated_this_turn = True
                        if active_q.id not in ctx.answers and entities.answer_value:
                            ctx.answers[active_q.id] = entities.answer_value
                            updated_this_turn = True

                if updated_this_turn:
                    reply, chips, card = self._prompt_next_or_summary(ctx)
                    return self._finalize(
                        ctx=ctx,
                        pred=pred,
                        entities=entities,
                        state_before=state_before,
                        reply=reply,
                        quick_replies=chips,
                        card=card,
                    )

                # Unrecognized answer during QUESTIONNAIRE_ACTIVE: re-prompt current step
                if active_q is not None:
                    idx = self._question_index(active_q.id) or 0
                    reply, card = self.composer.compose_question_prompt(
                        question=active_q,
                        step_index=idx,
                        total_steps=len(self.policy.questions),
                    )
                    reply = (
                        f"I want to record a clear response for **{active_q.field_label}**—please pick an option below, type **skip**, or ask any question.\n\n"
                        + reply
                    )
                    return self._finalize(
                        ctx=ctx,
                        pred=pred,
                        entities=entities,
                        state_before=state_before,
                        reply=reply,
                        quick_replies=list(active_q.options) + ["Restart", "Exit"],
                        card=card,
                    )

        # 5. IDLE (or COMPLETED post-flow new topic) routing by predicted intent
        if pred.intent == "start_questionnaire":
            reply, chips, card = self._start_questionnaire(ctx, entities)
            return self._finalize(
                ctx=ctx,
                pred=pred,
                entities=entities,
                state_before=state_before,
                reply=reply,
                quick_replies=chips,
                card=card,
            )

        if pred.intent in {"symptom_info", "program_faq", "contact_program"}:
            reply, chips, faq_meta = self._handle_faq_or_symptom_or_contact(
                message=message,
                intent_name=pred.intent,
                entities=entities,
            )
            return self._finalize(
                ctx=ctx,
                pred=pred,
                entities=entities,
                state_before=state_before,
                reply=reply,
                quick_replies=chips,
                faq_meta=faq_meta,
            )

        if pred.intent == "greet":
            return self._finalize(
                ctx=ctx,
                pred=pred,
                entities=entities,
                state_before=state_before,
                reply=self.composer.compose_greeting(),
                quick_replies=[
                    "Start Questionnaire",
                    "What is Lafora disease?",
                    "How does no-cost testing work?",
                    "Contact Chelsea's Hope",
                ],
            )

        if pred.intent == "thanks":
            return self._finalize(
                ctx=ctx,
                pred=pred,
                entities=entities,
                state_before=state_before,
                reply=self.composer.compose_thanks(),
                quick_replies=[
                    "Start Questionnaire",
                    "Contact Chelsea's Hope",
                    "Results turnaround time?",
                ],
            )

        if pred.intent == "goodbye":
            return self._finalize(
                ctx=ctx,
                pred=pred,
                entities=entities,
                state_before=state_before,
                reply=self.composer.compose_goodbye(),
                quick_replies=["Start Questionnaire", "What is Lafora disease?"],
            )

        # Fallback: try hybrid FAQ first in case an unusual wording matches a FAQ cleanly
        retrieval = self.faq_retriever.retrieve(message)
        faq_meta = retrieval.to_dict() if retrieval.best_match else None
        if retrieval.above_threshold and retrieval.best_match is not None:
            reply = self.composer.compose_faq_answer(retrieval)
            chips = [
                "Start Questionnaire",
                "What is Lafora disease?",
                "Contact Chelsea's Hope",
            ]
        else:
            suggestions = pred.suggested_intents or ["symptom_info", "start_questionnaire"]
            reply = self.composer.compose_low_confidence_clarification(
                suggestions, faq_result=retrieval
            )
            chips = [
                INTENT_DISPLAY_LABELS.get(s, s.replace("_", " ").title())
                for s in suggestions
            ]
        return self._finalize(
            ctx=ctx,
            pred=pred,
            entities=entities,
            state_before=state_before,
            reply=reply,
            quick_replies=chips,
            faq_meta=faq_meta,
        )
