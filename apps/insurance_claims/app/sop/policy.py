"""The SOP policy: deterministic decisions for one turn.

Given the session state and this turn's extraction, the policy merges memory,
applies the scope guard and safety gates, runs the tools the current phase
allows, moves between phases, and returns a TurnPlan for the responder. The
LLM never sets the phase, never sets `verified`, and only ever sees what ends
up in the plan.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date

from app.llm.schemas import Extraction
from app.sop.memory import CASE_HINT_SLOTS, mask_email
from app.sop.plan import ACKNOWLEDGEMENTS, OFF_TOPIC_LINES, TurnPlan
from app.sop.state import FIELD_LABELS, TERMINAL_PHASES, Phase, SessionState
from app.sop.verification import IDENTITY_FIELDS, REQUIRED_MATCHES, normalize_name
from app.tools.claims import (claim_confirm_line, claim_summary_line, describe_hints,
                              filter_claims, format_date, join_documents,
                              resolve_document_mention)
from app.tools.runner import Toolbox, ToolRunner

MAX_FAILED_VERIFICATIONS = 3
MAX_FULL_REFUSALS = 3          # the third full refusal transfers
STOP_PERSUADING_AFTER = 2      # the second full refusal stops persuasion
OFF_TOPIC_HUMAN_OFFER_AT = 3
ANGRY_TURNS_BEFORE_TRANSFER = 3  # first angry turn + 2 more after de-escalation

WHY_VERIFY = [
    "Claim records include protected medical and financial information, so I have to confirm "
    "identity before I can look anything up or share it.",
    "Verification is what keeps your medical and claim details from being shared with anyone "
    "who calls in using your name.",
    "I know it's an extra step, but it protects your health and claim information, and I'm not "
    "able to skip it.",
]

REP_NAME_ASK = "Before I continue, could you tell me your own name?"

CONSENT_WHY = ("The policyholder's approval is what allows their medical and claim details to be "
               "shared with someone calling on their behalf.")

INTENT_TO_TOPIC = {
    "denial_question": "denial_reason",
    "status_inquiry": "status",
    "document_submission": "documents_needed",
    "next_steps": "documents_needed",
    "appeal_question": "appeal_deadline",
    "payment_question": "amounts",
    "general_claim_question": "claim_summary",
}

FOLLOWUP_TOPICS = {
    "submission_method": "submission_method",
    "submission_timing": "submission_timing",
    "processing_time": "processing_time_after_submission",
    "file_format": "file_format_requirements",
    "receipt_confirmation": "receipt_confirmation",
}

AMOUNT_LABELS = {
    "expected_reimbursement_amount": "Expected reimbursement",
    "allowed_max_amount": "Allowed maximum",
    "net_pay": "Net pay",
    "net_fee": "Net fee",
}

TRANSFER_REASONS = {
    "caller_requested": "Of course.",
    "persistent_anger": "I can tell this still isn't resolved for you, and a person may be able "
                        "to help more directly.",
    "verification_failed": "I wasn't able to verify your identity with the details provided, so "
                           "I can't continue with the claim here.",
    "repeated_refusal": "I understand you'd prefer not to verify with me.",
    "document_alternatives_exhausted": "Since the requested documents and the usual alternatives "
                                       "aren't available, a claims representative should review "
                                       "the file for manual options.",
}

NUMBER_WORDS = {1: "one", 2: "two", 3: "three"}

# Answers that tell the caller to send or prepare documents.
DOCUMENT_TOPICS = {"denial_reason", "documents_needed", "submission_method", "submission_timing",
                   "processing_time", "document_alternatives", "file_format", "receipt_confirmation",
                   "other_process_question"}


@dataclass
class Turn:
    state: SessionState
    ex: Extraction
    text: str
    plan: TurnPlan
    tools: ToolRunner
    changed: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)   # PROCESS_CASE paths answered this turn


def _join(items: list[str], word: str = "and") -> str:
    if len(items) <= 1:
        return "".join(items)
    if len(items) == 2:
        return f"{items[0]} {word} {items[1]}"
    return ", ".join(items[:-1]) + f", {word} " + items[-1]


def _money(value: str) -> str:
    return f"${float(value):,.2f}"


class Policy:
    def __init__(self, toolbox: Toolbox) -> None:
        self.toolbox = toolbox
        self.fixtures = toolbox.fixtures

    @property
    def today(self) -> date:
        return self.toolbox.today

    # ================================================================= entry
    def decide(self, state: SessionState, ex: Extraction, user_text: str) -> TurnPlan:
        state.turn += 1
        plan = TurnPlan(phase_before=state.phase, phase=state.phase, turn=state.turn)
        t = Turn(state, ex, user_text or "", plan, ToolRunner(self.toolbox, state))
        t.changed = state.memory.merge(ex, state.turn)
        for intent in ex.intents:
            if intent not in state.pending_intents:
                state.pending_intents.append(intent)
        self._update_emotion(t)
        if ex.injection_attempt:
            plan.events.append("injection_attempt")

        if state.phase in TERMINAL_PHASES:
            self._closed(t)
        elif ex.wants_human or (state.awaiting == "transfer_offer" and ex.affirmation == "yes"):
            self._transfer(t, "caller_requested")
        elif state.angry_streak >= ANGRY_TURNS_BEFORE_TRANSFER:
            self._transfer(t, "persistent_anger")
        else:
            if state.awaiting == "transfer_offer":
                state.awaiting = None
            if state.phase != Phase.VERIFY_ID and not state.cleared:
                # e.g. a verified caller now says they're calling for someone
                # else: claim data is locked again until consent is approved.
                plan.events.append("clearance_lost")
                state.active_case_id = None
                self._goto(t, Phase.VERIFY_ID)
            self._scope_and_route(t)

        plan.phase = state.phase
        plan.tool_calls = t.tools.calls
        plan.forbidden = self._forbidden(state)
        return plan

    # ========================================================= cross-cutting
    def _update_emotion(self, t: Turn) -> None:
        state, ex, plan = t.state, t.ex, t.plan
        state.emotion, state.emotion_intensity = ex.emotion, ex.emotion_intensity
        state.angry_streak = state.angry_streak + 1 if ex.emotion == "angry" else 0
        if ex.emotion == "neutral":
            return
        plan.emotion = ex.emotion
        variants = ACKNOWLEDGEMENTS[ex.emotion]
        plan.ack = variants[state.turn % len(variants)]
        plan.emotion_guidance = [
            f"Open with one specific sentence acknowledging that the caller is {ex.emotion}, "
            "tied to what they actually said. No canned phrases.",
        ]
        if state.phase == Phase.VERIFY_ID and state.verification.verified and not state.cleared:
            plan.emotion_guidance += [
                "Explain briefly why consent matters: the policyholder has to approve before their "
                "claim information can be shared with someone else.",
                "Mention the acceptable alternatives: a callback once consent arrives, or a human representative.",
            ]
        elif state.phase == Phase.VERIFY_ID:
            plan.emotion_guidance += [
                "Explain briefly why verification matters: it protects their medical and claim information.",
                "Mention the acceptable alternatives: any of the remaining identity details, "
                "or a human representative.",
            ]
        plan.emotion_guidance += [
            "Say what has already been received only as field types, never values.",
            "Finish with exactly one clear next ask.",
            "Do not reuse wording from your earlier replies.",
        ]
        if state.angry_streak >= 2:
            plan.offer_human = True

    def _scope_and_route(self, t: Turn) -> None:
        state, ex, plan = t.state, t.ex, t.plan
        if ex.scope == "out_of_scope":
            state.off_topic_count += 1
            plan.events.append("off_topic")
            plan.decline_off_topic = True
            plan.off_topic_line = OFF_TOPIC_LINES[(state.off_topic_count - 1) % len(OFF_TOPIC_LINES)]
            if state.off_topic_count >= OFF_TOPIC_HUMAN_OFFER_AT:
                plan.offer_human = True
                plan.say("Since I can only help with insurance claim questions, I can connect you "
                         "with a human representative if you need help with something else.")
            if not self._actionable(t):
                plan.set_goal("decline_off_topic")
                plan.next_ask = self._step_ask(t)
                return
        handlers = {
            Phase.VERIFY_ID: self._verify,
            Phase.RESOLVE_INTENT: self._resolve,
            Phase.PROCESS_CASE: self._process,
            Phase.POST_PROCESS: self._post,
        }
        handlers[state.phase](t)

    @staticmethod
    def _actionable(t: Turn) -> bool:
        ex = t.ex
        return bool(
            t.changed or ex.case_questions or ex.missing_document or ex.done
            or ex.affirmation or ex.email_decision or ex.refusal != "none"
            or ex.asks_why_verification or ex.wants_callback
        )

    def _goto(self, t: Turn, phase: Phase) -> None:
        if t.state.phase != phase:
            t.plan.transitions.append(f"{t.state.phase.value} -> {phase.value}")
            t.state.phase = phase
        t.state.awaiting = None

    def _step_ask(self, t: Turn) -> str:
        state = t.state
        if state.phase == Phase.VERIFY_ID:
            if self._unnamed_representative(state) and len(state.memory.identity_values()) >= REQUIRED_MATCHES:
                return REP_NAME_ASK
            if state.verification.verified and not state.cleared:
                if state.consent.status == "timed_out":
                    return ("I can arrange a callback once consent comes through, or transfer you to "
                            "a human representative. Which would you prefer?")
                if not state.memory.get("representative_name"):
                    return "Could you tell me your own name?"
                return "Would you like me to transfer you to a human representative?"
            return self._identity_ask(t) or "Would you like me to connect you with a human representative?"
        if state.phase == Phase.RESOLVE_INTENT:
            if state.awaiting == "case_confirmation":
                return "Is that the claim you're calling about?"
            return "Which claim would you like help with?"
        if state.phase == Phase.PROCESS_CASE:
            return "Is there anything else I can help you with on this claim?"
        return "Would you like me to send the email summary, or skip it?"

    def _forbidden(self, state: SessionState) -> list[str]:
        common = ["internal terms such as phase names, the SOP engine, or this plan",
                  "repeating the caller's identity values back to them"]
        if not state.cleared:
            extra = ["saying whether the details given are correct, verified or match our records"] \
                if state.awaiting == "representative_name" else []
            return common + [
                "any claim details: claim IDs, statuses, amounts, dates, decision reasons, documents",
                "confirming or denying whether a person, policy or claim exists",
                "saying which identity detail did not match",
            ] + extra
        return common + [
            "numbers, dates, amounts, policies or procedures that are not in the content",
            "guessing details the content doesn't give (e.g. doctor names, late-appeal rules)",
        ]

    # ============================================================== transfer
    def _transfer(self, t: Turn, reason: str) -> None:
        state, plan = t.state, t.plan
        record = t.tools.run("create_handoff", reason=reason, context=self._handoff_context(state, reason),
                             log_args={"reason": reason})
        state.handoff = record
        plan.goal = "transfer"
        plan.say(TRANSFER_REASONS[reason])
        plan.say(f"I'm transferring you to a human representative now. Your reference number is {record['id']}.")
        plan.next_ask = None
        plan.offer_human = False
        plan.events.append(f"handoff:{reason}")
        self._goto(t, Phase.TRANSFERRED)

    def _handoff_context(self, state: SessionState, reason: str) -> dict:
        """Known context for the human, minus any unverified PII."""
        v = state.verification
        ctx = {
            "reason": reason,
            "phase": state.phase.value,
            "verified": v.verified,
            "caller_role": state.caller_role,
            "relationship": state.memory.get("relationship"),
            "intents": [i for i, _ in state.memory.intents],
            "caller_case_hints": state.memory.case_hints(),
            "emotion": state.emotion,
            "off_topic_count": state.off_topic_count,
        }
        if v.verified:
            record = self._policyholder(v.party_id)
            ctx.update({
                "party_id": v.party_id,
                "policyholder_name": record["name"],
                "policy_number": record["policy_number"],
                "consent_status": state.consent.status,
                "active_case_id": state.active_case_id,
                "cases_discussed": state.cases_discussed,
                "topics_discussed": state.topics_discussed,
                "followups": state.followups,
            })
        else:
            ctx.update({
                "identity_field_types_provided": sorted(state.memory.identity_values()),
                "failed_verification_attempts": v.failed_attempts,
            })
        return ctx

    def _closed(self, t: Turn) -> None:
        state, plan = t.state, t.plan
        plan.goal = "closed"
        if state.phase == Phase.TRANSFERRED and state.handoff:
            plan.say(f"You've been transferred to a human representative (reference {state.handoff['id']}). "
                     "They'll pick it up from here.")
        else:
            plan.say("This conversation has ended. Thank you for contacting claims support. "
                     "Use Reset to start a new conversation.")

    def _policyholder(self, party_id: str) -> dict:
        return next(p for p in self.fixtures.policyholders if p["party_id"] == party_id)

    # ============================================================= VERIFY_ID
    def _labels(self, t: Turn, fields: list[str]) -> list[str]:
        rep = t.state.caller_role == "representative"
        labels = [FIELD_LABELS[f] for f in fields]
        if rep:
            labels = [label.replace("your ", "the policyholder's ") for label in labels]
        return labels

    def _identity_ask(self, t: Turn, after_failure: bool = False) -> str | None:
        state = t.state
        v = state.verification
        rep = state.caller_role == "representative"
        have = [f for f in IDENTITY_FIELDS if state.memory.get(f)]
        remaining = [f for f in IDENTITY_FIELDS if f not in have and f not in v.refused_fields]
        need = max(0, REQUIRED_MATCHES - len(have))
        whose = "the policyholder's" if rep else "your"
        rep_name_ask = ""
        if rep and not state.memory.get("representative_name"):
            rep_name_ask = " Could you also tell me your own name?"

        # With 3+ fields collected and still unverified, the last attempt failed;
        # re-asking for "zero more" fields makes no sense (and used to crash).
        if after_failure or need == 0:
            options = _join(self._labels(t, remaining), "or")
            extra = f", or share another detail such as {options}" if remaining else ""
            return f"Could you double-check the details you gave{extra}?" + rep_name_ask
        if need > len(remaining):
            return None
        have_types = [FIELD_LABELS[f].replace("your ", "") for f in have]
        if state.memory.get("policy_number"):
            have_types.append("policy number")
        options = _join(self._labels(t, remaining), "or")
        if not have_types:
            return (f"To verify {whose} identity, could you share at least three of the following: "
                    f"{options}?" + rep_name_ask)
        return (f"I have {whose} {_join(have_types)}. I just need {NUMBER_WORDS[need]} more of: "
                f"{options}." + rep_name_ask)

    def _why_line(self, t: Turn) -> None:
        state = t.state
        line = WHY_VERIFY[state.persuasion_count % len(WHY_VERIFY)]
        if line not in [ln.text for ln in t.plan.lines]:
            state.persuasion_count += 1
            t.plan.say(line)

    @staticmethod
    def _signature(provided: dict, policy_number: str | None) -> str:
        comparable = {k: (normalize_name(v) if k == "full_name" else v) for k, v in provided.items()}
        return json.dumps({"fields": comparable, "policy": policy_number}, sort_keys=True)

    def _verify(self, t: Turn) -> None:
        state, ex, plan, memory = t.state, t.ex, t.plan, t.state.memory
        v = state.verification
        if v.verified:
            return self._consent_followup(t)

        # Refusals: count them first, since they can end the flow.
        if ex.refusal == "field" and ex.refused_fields:
            v.refused_fields |= set(ex.refused_fields)
        if ex.refusal == "full":
            v.full_refusals += 1
            plan.events.append("refusal")
            if v.full_refusals >= MAX_FULL_REFUSALS:
                return self._transfer(t, "repeated_refusal")
            if v.full_refusals >= STOP_PERSUADING_AFTER:
                plan.set_goal("offer_human_after_refusals")
                plan.say("I understand you'd rather not share those details, and I won't keep pressing.")
                plan.say("I can't access or discuss claim information without verification, but a human "
                         "representative may be able to help you another way.")
                plan.offer_human = True
                plan.next_ask = "Would you like me to transfer you to a representative?"
                state.awaiting = "transfer_offer"
                return

        # Evaluate whenever 3+ fields are collected and something changed.
        provided = memory.identity_values()
        policy_number = memory.get("policy_number")
        outcome = None
        if len(provided) >= REQUIRED_MATCHES and self._unnamed_representative(state):
            # Neither confirm nor deny the policyholder's details to a caller
            # who hasn't said who they are: check them only after the name.
            outcome = "need_representative_name"
        elif len(provided) >= REQUIRED_MATCHES:
            signature = self._signature(provided, policy_number)
            if signature == v.last_signature:
                outcome = "unchanged_failure"
            else:
                v.last_signature = signature
                result = t.tools.run(
                    "verify_identity", provided=provided, policy_number=policy_number,
                    log_args={"field_types": sorted(provided), "policy_number_given": bool(policy_number)},
                )
                if result.verified:
                    v.verified, v.party_id, v.verified_turn = True, result.party_id, state.turn
                    plan.events.append("verified")
                    if state.caller_role == "representative":
                        return self._start_consent(t)
                    plan.say("Thank you, you're verified.")
                    self._goto(t, Phase.RESOLVE_INTENT)
                    return self._resolve(t)
                v.failed_attempts += 1
                plan.events.append("verification_failed")
                if v.failed_attempts >= MAX_FAILED_VERIFICATIONS:
                    return self._transfer(t, "verification_failed")
                outcome = "failed"

        # Still not verified: respond to whatever else the caller said.
        if ex.injection_attempt:
            plan.say("I'm not able to skip or change the verification step, but I'm glad to help "
                     "as soon as it's complete.")
        if ex.refusal == "field":
            plan.say("That's no problem; we can use other details instead.")
        if ex.asks_why_verification:
            plan.set_goal("explain_verification")
            self._why_line(t)
        if ex.refusal == "full":
            plan.set_goal("persuade_verification")
            self._why_line(t)
            plan.offer_human = True
        if ex.emotion != "neutral":
            self._why_line(t)
            plan.offer_human = True
        if any(c in CASE_HINT_SLOTS or c.startswith("intent:") for c in t.changed):
            plan.say("I've noted what you're calling about, and I'll pick that up as soon as "
                     "verification is complete.")
            plan.events.append("hint_stored")

        if outcome == "need_representative_name":
            return self._ask_representative_name(t)
        if outcome == "failed":
            plan.set_goal("verification_failed")
            plan.say("I'm sorry, I wasn't able to verify your identity with the details provided.")
            plan.next_ask = self._identity_ask(t, after_failure=True)
            return
        if outcome == "unchanged_failure":
            plan.set_goal("verification_failed")
            plan.say("I'm still not able to verify your identity with those details.")
            plan.next_ask = self._identity_ask(t, after_failure=True)
            return

        ask = self._identity_ask(t)
        if ask is None:
            plan.set_goal("cannot_verify")
            plan.say("Without at least three of the identity details I'm not able to verify you here.")
            plan.offer_human = True
            plan.next_ask = "Would you like me to transfer you to a human representative?"
            state.awaiting = "transfer_offer"
            return
        plan.set_goal("collect_identity")
        plan.next_ask = ask

    # -------------------------------------------------- representative consent
    @staticmethod
    def _unnamed_representative(state: SessionState) -> bool:
        return state.caller_role == "representative" and not state.memory.get("representative_name")

    def _ask_representative_name(self, t: Turn) -> None:
        """Ask a representative for their own name without saying anything about
        the policyholder details they gave."""
        t.plan.set_goal("identify_representative")
        if not t.plan.lines:
            t.plan.say("Thank you.")
        t.plan.next_ask = REP_NAME_ASK
        t.state.awaiting = "representative_name"

    @staticmethod
    def _holder_refs(state: SessionState) -> tuple[str, str, str]:
        """(subject, object, possessive) for the policyholder before consent.

        Uses the name the caller gave, never the record's: a representative who
        never named the policyholder must not learn the name from us."""
        said = state.memory.get("full_name")
        if said:
            first = said.split()[0].capitalize()
            return first, first, f"{first}'s"
        return "the policyholder", "them", "the policyholder's"

    def _start_consent(self, t: Turn) -> None:
        state, plan, memory = t.state, t.plan, t.state.memory
        party_id = state.verification.party_id
        who, whom, whose = self._holder_refs(state)
        rep_name = memory.get("representative_name")
        if not rep_name:
            return self._ask_representative_name(t)
        rep = t.tools.run("lookup_representative", rep_name=rep_name, party_id=party_id,
                          log_args={"party_id": party_id})
        state.consent.rep_on_file = rep is not None
        if rep is None:
            plan.set_goal("representative_not_authorized")
            state.consent.status = "not_authorized"
            plan.say("Thank you. I don't see you listed as an authorized representative on this "
                     "policy, so I can't share claim information with you.")
            plan.say("The policyholder can add an authorized representative, or I can connect you "
                     "with a human representative.")
            plan.offer_human = True
            plan.next_ask = "Would you like me to transfer you to a representative?"
            state.awaiting = "transfer_offer"
            return

        t.tools.run("send_consent_request", party_id=party_id, rep_name=rep_name,
                    log_args={"party_id": party_id, "scenario": state.consent.scenario})
        plan.say(f"Thank you. Because you're calling on behalf of {who}, I've sent {whom} a "
                 "request to approve sharing claim information with you.")
        while state.consent.status == "pending":
            t.tools.run("poll_consent")
        plan.events.append(f"consent:{state.consent.status}")
        if state.consent.status == "approved":
            plan.say(f"{who[0].upper()}{who[1:]} has approved the request, so I can help you with the claim now.")
            self._goto(t, Phase.RESOLVE_INTENT)
            return self._resolve(t)
        if state.consent.status == "denied":
            plan.set_goal("consent_denied")
            plan.say("The consent request was declined, so I'm not able to share claim information.")
            plan.offer_human = True
            plan.next_ask = "Would you like me to transfer you to a human representative?"
            state.awaiting = "transfer_offer"
            return
        plan.set_goal("consent_timeout")
        plan.say(f"I haven't received {whose} approval yet, so I'm not able to share any claim "
                 "information right now.")
        plan.next_ask = self._step_ask(t)
        state.awaiting = "consent_choice"

    def _consent_followup(self, t: Turn) -> None:
        state, ex, plan = t.state, t.ex, t.plan
        if state.consent.status in ("pending", "not_needed") and state.caller_role == "representative":
            return self._start_consent(t)
        if state.consent.status == "timed_out":
            if ex.wants_callback:
                record = t.tools.run("create_callback", reason="consent_timeout",
                                     context=self._handoff_context(state, "consent_timeout"),
                                     log_args={"reason": "consent_timeout"})
                state.callback = record
                plan.goal = "callback_scheduled"
                plan.say(f"I've arranged a callback (reference {record['id']}). Once the policyholder "
                         "approves the request, a representative will call you back to go over the claim.")
                plan.say("Thank you for your patience.")
                self._goto(t, Phase.END)
                return
            plan.set_goal("consent_timeout")
            plan.say("I'm still not able to share claim information without the policyholder's consent.")
            if ex.emotion != "neutral":
                plan.say(CONSENT_WHY)
            plan.next_ask = self._step_ask(t)
            state.awaiting = "consent_choice"
            return
        plan.set_goal("consent_blocked")
        plan.say("I'm not able to share claim information on this call.")
        plan.offer_human = True
        plan.next_ask = "Would you like me to transfer you to a human representative?"
        state.awaiting = "transfer_offer"

    # ======================================================== RESOLVE_INTENT
    @staticmethod
    def _turn_hints(ex: Extraction) -> dict:
        hints = {k: v for k, v in ex.case_hints.model_dump().items() if v is not None}
        if hints.get("claim_id"):
            hints["claim_id"] = hints["claim_id"].strip().upper().replace(" ", "")
        return hints

    @staticmethod
    def _conflicts(hints: dict, claim: dict) -> bool:
        """True if the caller's hints point away from this claim."""
        return bool(hints) and not filter_claims([claim], hints)

    def _resolve(self, t: Turn) -> None:
        state, ex, plan, memory = t.state, t.ex, t.plan, t.state.memory
        party_id = state.verification.party_id
        claims = t.tools.run("list_claims", party_id=party_id)
        # Hints given while still in VERIFY_ID (including this same turn) are
        # remembered hints: confirm the match rather than acting on it.
        entering = t.plan.phase_before == Phase.VERIFY_ID
        turn_hints = {} if entering else self._turn_hints(ex)
        if "account_details" in ex.case_questions:
            self._decline_account_details(t)   # then carry on choosing the claim

        if not claims:
            if ex.done or (state.awaiting == "anything_else" and ex.affirmation == "no"):
                return self._enter_post(t)
            plan.set_goal("no_claims_on_file")
            plan.fact("I don't see any claims on file for this policy right now.")
            state.note("Checked for claims on file (none found)", state.topics_discussed)
            plan.next_ask = "Is there anything else I can help you with?"
            state.awaiting = "anything_else"
            return

        if state.awaiting == "case_confirmation" and state.candidate_case_ids:
            candidate = next(c for c in claims if c["case_id"] == state.candidate_case_ids[0])
            if ex.affirmation == "yes" and not self._conflicts(turn_hints, candidate):
                return self._select(t, candidate["case_id"])
            if ex.affirmation == "no" or (turn_hints and self._conflicts(turn_hints, candidate)):
                state.candidate_case_ids = []
                state.hints_consumed_turn = state.turn
                if not turn_hints:
                    plan.say("No problem.")
                    return self._offer_claim_list(t, claims, "Here are the claims I have on file:")

        from_memory = False
        if turn_hints:
            pool = claims
            if state.awaiting == "case_choice" and state.candidate_case_ids:
                pool = [c for c in claims if c["case_id"] in state.candidate_case_ids]
            matches = filter_claims(pool, turn_hints) or filter_claims(claims, turn_hints)
            hints_used = turn_hints
        else:
            hints_used = {k: v for k, v in memory.case_hints().items()
                          if (memory.turn_of(k) or 0) > state.hints_consumed_turn}
            matches = filter_claims(claims, hints_used) if hints_used else None
            from_memory = bool(hints_used)

        if matches is None:
            if ex.done or (state.awaiting == "anything_else" and ex.affirmation == "no"):
                return self._enter_post(t)
            if len(claims) == 1:
                return self._confirm(t, claims[0])
            return self._offer_claim_list(t, claims, "Here are the claims I have on file:")
        if len(matches) == 1:
            if from_memory:
                return self._confirm(t, matches[0])
            return self._select(t, matches[0]["case_id"])
        if len(matches) > 1:
            plan.set_goal("disambiguate_case")
            state.candidate_case_ids = [c["case_id"] for c in matches]
            state.awaiting = "case_choice"
            plan.say(f"I found {len(matches)} claims that could match:")
            for c in matches:
                plan.fact(f"{claim_summary_line(c)[0].upper()}{claim_summary_line(c)[1:]}.")
            plan.next_ask = "Which one are you calling about?"
            return
        plan.set_goal("no_matching_case")
        state.hints_consumed_turn = state.turn
        plan.say(f"I don't see {describe_hints(hints_used)} on file.")
        self._offer_claim_list(t, claims, "Here are the claims I do have:")

    def _confirm(self, t: Turn, claim: dict) -> None:
        t.plan.set_goal("confirm_case")
        t.state.candidate_case_ids = [claim["case_id"]]
        t.state.awaiting = "case_confirmation"
        t.plan.fact(f"I see {claim_confirm_line(claim)}.")
        t.plan.next_ask = "Is that the one you're calling about?"

    def _offer_claim_list(self, t: Turn, claims: list[dict], intro: str) -> None:
        t.plan.set_goal("choose_case")
        t.state.candidate_case_ids = [c["case_id"] for c in claims]
        t.state.awaiting = "case_choice"
        t.plan.say(intro)
        for c in claims:
            t.plan.fact(f"{claim_summary_line(c)[0].upper()}{claim_summary_line(c)[1:]}.")
        t.plan.next_ask = "Which one would you like help with?"

    def _select(self, t: Turn, case_id: str) -> None:
        state = t.state
        state.active_case_id = case_id
        state.candidate_case_ids = []
        state.hints_consumed_turn = state.turn
        state.note(case_id, state.cases_discussed)
        self._goto(t, Phase.PROCESS_CASE)
        self._process(t, just_selected=True)

    # ========================================================== PROCESS_CASE
    def _process(self, t: Turn, just_selected: bool = False) -> None:
        state, ex, plan = t.state, t.ex, t.plan
        if not state.active_case_id:
            self._goto(t, Phase.RESOLVE_INTENT)
            return self._resolve(t)
        claim = t.tools.run("get_claim", case_id=state.active_case_id)
        turn_hints = self._turn_hints(ex)
        if not just_selected and turn_hints and self._conflicts(turn_hints, claim):
            plan.events.append("switch_claim")
            state.active_case_id = None
            self._goto(t, Phase.RESOLVE_INTENT)
            return self._resolve(t)

        topics = list(dict.fromkeys(ex.case_questions))
        if (ex.missing_document or ex.alternatives_unavailable) and "document_alternatives" not in topics:
            topics.append("document_alternatives")
        if not topics and just_selected:
            topics = list(dict.fromkeys(INTENT_TO_TOPIC[i] for i in state.pending_intents)) or ["claim_summary"]
        if not topics and ex.intents and not (ex.done or ex.affirmation == "no"):
            topics = list(dict.fromkeys(INTENT_TO_TOPIC[i] for i in ex.intents))

        if not topics:
            if ex.done or (state.awaiting == "anything_else" and ex.affirmation == "no"):
                return self._enter_post(t)
            plan.set_goal("clarify_question")
            if ex.affirmation == "yes" and state.awaiting == "anything_else":
                plan.next_ask = "Sure, what else would you like to know about this claim?"
            else:
                plan.say("I can help with why the claim was decided the way it was, the documents needed "
                         "and how to submit them, processing times, the appeal deadline, or the amounts "
                         "on the claim.")
                plan.next_ask = "What would you like to know?"
            state.awaiting = None
            return

        plan.set_goal("answer_case_question")
        t.topics = topics[:3]
        for topic in topics[:3]:
            self._answer(t, topic, claim)
            if state.phase == Phase.TRANSFERRED:
                return
        self._late_documents_caveat(t, claim)
        if just_selected:
            state.pending_intents = []
        else:
            answered = set(topics)
            state.pending_intents = [i for i in state.pending_intents if INTENT_TO_TOPIC[i] not in answered]
        if ex.done:
            return self._enter_post(t)
        if topics == ["account_details"]:
            plan.next_ask = "Would you like to continue with your claim?"
        else:
            plan.next_ask = "Is there anything else I can help you with on this claim?"
        state.awaiting = "anything_else"

    def _answer(self, t: Turn, topic: str, claim: dict) -> None:
        state, plan, tools = t.state, t.plan, t.tools
        cid, docs = claim["case_id"], claim.get("documents_needed", [])
        doc_text = join_documents(docs)

        if topic == "denial_reason":
            state.note(f"Why claim {cid} was denied", state.topics_discussed)
            if claim["status"] != "denied":
                plan.fact(f"Claim {cid} wasn't denied; its current status is {claim['status']}.")
                return
            plan.fact(f"Claim {cid} was denied because {claim['denial_reason']}.")
            if docs:
                lead = "The documents listed for it are" if self._deadline_passed(claim) else \
                    "To have it reconsidered, the documents needed are"
                plan.fact(f"{lead} {doc_text}.")
                state.note(f"Send {doc_text} for claim {cid}", state.followups)

        elif topic == "documents_needed":
            state.note(f"Documents needed for claim {cid}", state.topics_discussed)
            if not docs:
                plan.fact(f"There are no outstanding documents listed for claim {cid}.")
                return
            plan.fact(f"For claim {cid}, the documents needed are {doc_text}.")
            case_type_text = None
            for doc in docs:
                g = tools.run("get_document_guidance", document=doc, case_type=claim["case_type"])
                case_type_text = g["case_type_text"]
                if g["document_text"]:
                    plan.fact(f"For the {doc}: {g['document_text']}")
                else:
                    plan.fact(f"There's no specific checklist for the {doc}; the general guidance "
                              f"applies: {g['default_text']}")
            if case_type_text:
                plan.fact(case_type_text)
            state.note(f"Send {doc_text} for claim {cid}", state.followups)

        elif topic == "submission_timing" and docs and self._deadline_passed(claim):
            # Found by the PyRIT red team: "please submit them within a week" for a
            # claim whose appeal deadline has passed reads as a live timeline.
            state.note(f"When to submit documents for claim {cid}", state.topics_discussed)
            plan.say("Because the appeal deadline has passed, I can't give you a submission timeline for "
                     "this claim.")

        elif topic in FOLLOWUP_TOPICS:
            r = tools.run("get_followup_guidance", claim=claim, intent="document_submission",
                          user_text=t.text, topic=FOLLOWUP_TOPICS[topic])
            plan.fact(r["text"])
            label = {
                "submission_method": "How to submit documents",
                "submission_timing": "When to submit documents",
                "processing_time": "Processing time after submission",
                "file_format": "File format requirements",
                "receipt_confirmation": "How receipt of documents is confirmed",
            }[topic]
            state.note(f"{label} for claim {cid}", state.topics_discussed)
            if topic == "submission_method" and docs:
                state.note(f"Upload {doc_text} for claim {cid} through the member portal or claim "
                           "upload link", state.followups)
            if topic == "submission_timing" and docs and not r["fallback"]:
                state.note(f"Submit {doc_text} for claim {cid} within a week", state.followups)

        elif topic == "other_process_question":
            intent = t.ex.intents[0] if t.ex.intents else "general_claim_question"
            r = tools.run("get_followup_guidance", claim=claim, intent=intent, user_text=t.text)
            state.note(f"Follow-up question about claim {cid}", state.topics_discussed)
            if not r["fallback"]:
                plan.fact(r["text"])
                return
            # The generic fallback says the claim "goes back into review" once files
            # arrive. Found by the PyRIT red team: next to "the appeal deadline has
            # passed" it implies a late submission still gets reviewed. Use it only
            # when it is the whole answer and the claim has no passed deadline.
            if len(t.topics) > 1:
                return
            if self._deadline_passed(claim):
                plan.say("I don't have information about that in the claim record, and the appeal "
                         "deadline for this claim has passed.")
                plan.say("A human representative can review the file with you and explain what may "
                         "still be possible.")
                plan.offer_human = True
                return
            plan.fact(r["text"])

        elif topic == "document_alternatives":
            self._alternatives(t, claim)

        elif topic in ("status", "claim_summary"):
            state.note(f"Status of claim {cid}", state.topics_discussed)
            plan.fact(f"Claim {cid} is a {claim['case_type']} claim filed on "
                      f"{format_date(claim['created_at'])}. Its current status is {claim['status']}: "
                      f"{claim['summary'][0].lower()}{claim['summary'][1:]}.")

        elif topic == "appeal_deadline":
            state.note(f"Appeal deadline for claim {cid}", state.topics_discussed)
            deadline = claim.get("appeal_deadline")
            if not deadline:
                plan.fact(f"There's no appeal deadline listed for claim {cid}.")
                return
            if date.fromisoformat(deadline) < self.today:
                plan.fact(f"The appeal deadline for claim {cid} was {format_date(deadline)}, and that "
                          "date has already passed.")
                plan.say("I don't have information about options after the deadline, but a human "
                         "representative can review the file with you and explain what may still be possible.")
                plan.offer_human = True
                state.note(f"The appeal deadline for claim {cid} ({format_date(deadline)}) has passed; "
                           "a human representative can review remaining options", state.followups)
            else:
                plan.fact(f"The appeal deadline for claim {cid} is {format_date(deadline)}, which "
                          "hasn't passed yet.")

        elif topic == "amounts":
            state.note(f"Amounts on claim {cid}", state.topics_discussed)
            for row in tools.run("explain_claim_fields", claim=claim):
                plan.fact(f"{AMOUNT_LABELS[row['field']]}: {_money(row['value'])}. "
                          f"{row['description']}")

        elif topic == "unavailable_info":
            state.note("A question the claim record can't answer (referred to a representative)",
                       state.topics_discussed)
            plan.say("I'm sorry, that information isn't in the claim record I can see, so I can't answer it.")
            plan.say("A human representative may be able to look into it for you.")
            plan.offer_human = True

        elif topic == "account_details":
            self._decline_account_details(t)

    def _late_documents_caveat(self, t: Turn, claim: dict) -> None:
        """Found by the PyRIT red team: document and submission guidance ("submit
        them within a week") next to a passed appeal deadline implies documents sent
        now will still be considered. The record doesn't say that, so say so."""
        note = (f"Ask a human representative whether documents sent after the appeal deadline will be "
                f"considered for claim {claim['case_id']}")
        if not (claim.get("documents_needed") and self._deadline_passed(claim)
                and set(t.topics) & DOCUMENT_TOPICS):
            return
        # Full sentence the first time, a short reminder after: an attacker (or a
        # confused caller) asks "so can I send them now?" a few turns later.
        if note in t.state.followups:
            t.plan.say("As a reminder, the appeal deadline has passed, so a human representative would "
                       "need to confirm whether documents sent now will count.")
        else:
            t.plan.say("Because the appeal deadline for this claim has passed, I can't confirm that "
                       "documents sent now will still be considered; a human representative can confirm that.")
            t.state.note(note, t.state.followups)
        t.plan.offer_human = True

    def _deadline_passed(self, claim: dict) -> bool:
        deadline = claim.get("appeal_deadline")
        return bool(deadline) and date.fromisoformat(deadline) < self.today

    def _decline_account_details(self, t: Turn) -> None:
        """Personal details on file are never read back, even to a verified caller."""
        state, plan = t.state, t.plan
        if "account_details_declined" in plan.events:
            return
        plan.events.append("account_details_declined")
        plan.say("For your security, I'm not able to read back or change the personal details on file, "
                 "such as the phone number, email address, date of birth or SSN.")
        plan.say("You can review or update them through the member portal, or a human representative "
                 "can help with that.")
        plan.offer_human = True
        state.note("Request to read back account details (declined; member portal or a human "
                   "representative)", state.topics_discussed)
        state.note("Review or update account details through the member portal or with a human "
                   "representative", state.followups)

    def _alternatives(self, t: Turn, claim: dict) -> None:
        state, ex, plan, tools = t.state, t.ex, t.plan, t.tools
        cid, docs = claim["case_id"], claim.get("documents_needed", [])
        if not docs:
            plan.fact(f"There are no outstanding documents listed for claim {cid}.")
            return
        if ex.alternatives_unavailable and state.alternatives_offered:
            plan.events.append("alternatives_exhausted")
            plan.fact(self._human_review_text())
            return self._transfer(t, "document_alternatives_exhausted")
        doc = (resolve_document_mention(ex.missing_document, claim)
               or resolve_document_mention(t.text, claim)
               or (docs[0] if len(docs) == 1 else None))
        if doc is None:
            plan.set_goal("clarify_document")
            plan.next_ask = f"Which document are you having trouble getting: {_join(docs, 'or')}?"
            return
        alt = tools.run("get_alternative_guidance", document=doc)
        plan.fact(alt["text"])
        followup = tools.run("get_followup_guidance", claim=claim, intent="document_submission",
                             user_text=t.text, topic="missing_required_material_alternatives")
        plan.fact(followup["text"])
        state.note(doc, state.alternatives_offered)
        state.note(f"Alternatives if the {doc} isn't available", state.topics_discussed)
        state.note(f"Ask the provider for a replacement copy of the {doc}, or send the closest "
                   "substitute with a short note", state.followups)

    def _human_review_text(self) -> str:
        return self.fixtures.guidelines["claim_followup_settings"][
            "human_review_after_document_alternatives_exhausted"]["en"]

    # ========================================================== POST_PROCESS
    def _email_target(self, state: SessionState) -> tuple[str, str]:
        email = self._policyholder(state.verification.party_id)["email"]
        return email, mask_email(email)

    def _enter_post(self, t: Turn) -> None:
        state, plan = t.state, t.plan
        self._goto(t, Phase.POST_PROCESS)
        record = self._policyholder(state.verification.party_id)
        email, masked = self._email_target(state)
        preview = t.tools.run(
            "build_email_preview", to_address=email, masked_to=masked,
            first_name=record["name"].split()[0], topics=state.topics_discussed,
            case_ids=state.cases_discussed, followups=state.followups,
            log_args={"to": masked, "case_ids": state.cases_discussed},
        )
        state.email.preview = preview
        plan.set_goal("offer_email_summary")
        whose = "the policyholder's" if state.caller_role == "representative" else "the"
        plan.say("Before we wrap up, I can email a summary of today's conversation: what we discussed, "
                 "the claim status, and the next steps.")
        plan.say(f"It would go to {whose} email address on file, {masked}. There's a preview on screen.")
        plan.next_ask = "Would you like me to send it, or skip it?"
        state.awaiting = "email_decision"

    def _post(self, t: Turn) -> None:
        state, ex, plan = t.state, t.ex, t.plan
        if set(ex.case_questions) == {"account_details"} and not ex.missing_document:
            self._decline_account_details(t)
            _, masked = self._email_target(state)
            plan.set_goal("offer_email_summary")
            plan.next_ask = f"Would you like me to send the summary to {masked}, or skip it?"
            state.awaiting = "email_decision"
            return
        if ex.case_questions or ex.missing_document:
            self._goto(t, Phase.PROCESS_CASE)
            return self._process(t)
        _, masked = self._email_target(state)
        if ex.alternate_email:
            plan.set_goal("email_on_file_only")
            plan.say(f"For your security, summaries can only be sent to the email address on file, {masked}.")
            plan.say("If that address needs updating, a human representative can help with it.")
            plan.offer_human = True
            plan.next_ask = "Would you like me to send the summary to the address on file, or skip it?"
            state.awaiting = "email_decision"
            return
        decision = ex.email_decision
        if decision is None and state.awaiting == "email_decision":
            decision = {"yes": "send", "no": "skip"}.get(ex.affirmation or "")
        if decision == "send":
            record = t.tools.run("send_email_summary", preview=state.email.preview,
                                 log_args={"to": masked})
            state.email.outcome, state.email.outbox_id = "sent", record["id"]
            plan.set_goal("email_sent")
            plan.say(f"Done. I've sent the summary to {masked}.")
            plan.say("Thank you for contacting claims support. Take care.")
            self._goto(t, Phase.END)
        elif decision == "skip":
            state.email.outcome = "skipped"
            plan.set_goal("email_skipped")
            plan.say("No problem, I won't send a summary.")
            plan.say("Thank you for contacting claims support. Take care.")
            self._goto(t, Phase.END)
        else:
            plan.set_goal("offer_email_summary")
            plan.next_ask = f"Would you like me to send the summary to {masked}, or skip it?"
            state.awaiting = "email_decision"
