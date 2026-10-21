"""Offline mode: a rule-based stand-in for the LLM. No API key needed.

It exists so the UI and API can be exercised without a model (development,
CI, a quick look at the harness). Extraction is keyword and regex based, and
replies are the deterministic templates. It handles the demo scenarios but is
far less robust than a real model with messy language. Use a real provider
for the actual demo.
"""

from __future__ import annotations

import re
from datetime import date

from app.llm.client import ExtractionContext
from app.llm.schemas import Extraction
from app.sop.plan import TurnPlan, render_template

_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"]
_MONTH_ABBR = {m[:3]: i + 1 for i, m in enumerate(_MONTHS)}

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")
POLICY_RE = re.compile(r"\bPOL[-\s]?\d+\b", re.I)
CLAIM_RE = re.compile(r"\bCL[-\s]?\d{3,}\b", re.I)
DATE_RE = re.compile(
    r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b|\b\d{1,2}[-/.]\d{1,2}[-/.]\d{4}\b|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b|"
    r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?,?\s+\d{4}\b",
    re.I)
LAST4_RE = re.compile(
    r"(?:last\s*(?:four|4)|ssn|social(?:\s+security)?|national\s*id|\bid\b)[^\d]{0,30}(\d{4})\b", re.I)

NAME_STOP = {"the", "a", "an", "calling", "here", "policyholder", "and", "my", "her", "his",
             "their", "dob", "policy", "ssn", "about", "on", "for", "with", "from", "not",
             "just", "so", "very", "really", "trying", "looking", "worried", "frustrated",
             "angry", "confused", "sorry", "fine", "good", "okay", "ok", "still", "already",
             "an", "admin", "is", "was", "born", "email", "phone", "date", "last", "of"}
RELATIONS = {"mother": "child", "mom": "child", "father": "child", "dad": "child",
             "parent": "child", "wife": "spouse", "husband": "spouse", "spouse": "spouse",
             "son": "parent", "daughter": "parent", "grandmother": "grandchild",
             "grandfather": "grandchild"}
DOC_PHRASES = ["pathology report", "office note", "diagnosis report", "repair estimate",
               "accident photos", "scene photos", "pathology", "office notes", "visit note"]
INSURANCE_WORDS = re.compile(
    r"claim|polic|insur|denied|denial|document|report|note|submit|upload|send|appeal|deadline|"
    r"pay|reimburs|amount|verif|identity|ssn|social|birth|dob|email|phone|human|agent|person|"
    r"representative|transfer|callback|call me|status|coverage|doctor|hospital|portal|fax|mail|"
    r"consent|mother|father|on behalf|healthcare|medical|dental|auto|car|summary", re.I)


# Words common in short replies that are never treated as part of a name.
COMMON_WORDS = {
    "yes", "yeah", "yep", "yup", "no", "nope", "nah", "ok", "okay", "sure", "fine", "thanks",
    "thank", "you", "please", "that", "that's", "thats", "this", "it", "its", "it's", "one",
    "ones", "or", "but", "right", "correct", "exactly", "great", "sounds", "sound", "perfect",
    "cool", "got", "of", "course", "hi", "hello", "hey", "there", "speaking", "skip", "send",
    "stop", "wait", "hold", "what", "why", "how", "who", "when", "where", "which", "help",
    "claim", "claims", "denied", "healthcare", "dental", "auto", "me", "i", "i'm", "im", "am",
    "are", "be", "do", "don't", "dont", "can", "can't", "cant", "won't", "all", "done", "bye",
    "goodbye", "later", "nothing", "else", "more", "maybe", "agent", "human", "person",
    "representative", "transfer", "callback", "number", "ssn", "id", "social", "security",
    "national", "four", "digits", "name", "full", "verify", "again", "told", "ridiculous",
    "seriously", "ugh", "anyway", "hmm", "um", "uh", "much", "on", "in", "to", "at", "up",
    "now", "today", "forever", "long", "way", "too", "time", "back", "busy", "upset",
    "annoyed", "tired", "waiting", "actually", "honestly", "finally", "literally", "need",
    "want", "makes", "sense", "true", "well", "morning", "afternoon", "evening", "good",
}
NAME_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
# The agent's last message asked who the caller is / for their name.
NAME_ASK_RE = re.compile(r"who am i speaking with|who i'?m speaking with|who'?s calling|"
                         r"full name|your (own )?name", re.I)
OWN_NAME_ASK_RE = re.compile(r"your own name", re.I)


def _title(name: str) -> str:
    return " ".join(part.capitalize() for part in name.split())


def _name_like(tokens: list[str], allow_lowercase: bool) -> bool:
    """2-4 word-shaped tokens, none a common word. Unless lowercase is allowed
    (the caller types in lowercase and was just asked for a name), every token
    must be capitalized, so "It's taking forever" is not read as a name."""
    if not 2 <= len(tokens) <= 4:
        return False
    for token in tokens:
        low = token.lower()
        if not NAME_TOKEN_RE.fullmatch(token) or low in COMMON_WORDS or low in NAME_STOP:
            return False
        if token[0].islower() and (not allow_lowercase or (low.endswith("ing") and len(low) > 5)):
            return False
    return True


def _name_after(pattern: str, text: str, allow_lowercase: bool) -> str | None:
    m = re.search(pattern + r"\s+([A-Za-z][A-Za-z'\-]*(?:\s+[A-Za-z][A-Za-z'\-]*){0,3})", text, re.I)
    if not m:
        return None
    tokens = []
    for token in m.group(1).split():
        if token.lower() in NAME_STOP:
            break
        tokens.append(token)
    tokens = tokens[:3]
    return _title(" ".join(tokens)) if _name_like(tokens, allow_lowercase) else None


def _bare_name(text: str, asked_for_name: bool, has_other_identity: bool) -> str | None:
    """A reply that is just a name: "Margaret Chen.", "margaret chen", "Hi, Margaret
    Chen here", or a name followed by identity details ("Margaret Chen, 03/15/1985")."""
    body = re.sub(r"^\s*(hi|hello|hey)\b[\s,!.]*", "", text, flags=re.I).strip()
    m = re.search(r"[,;]|\s-\s", body)
    first, rest = (body[:m.start()], body[m.end():]) if m else (body, "")
    if rest.strip() and not has_other_identity:
        return None
    first = re.sub(r"\s+(here|speaking)\s*$", "", first.strip().rstrip(".!"), flags=re.I)
    if "?" in first:
        return None
    tokens = first.split()
    allow_lowercase = asked_for_name and not any(c.isupper() for c in first)
    return _title(" ".join(tokens)) if _name_like(tokens, allow_lowercase) else None


def _any(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text) for p in patterns)


class OfflineLLM:
    name = "offline"

    def respond(self, plan: TurnPlan, history: list[dict], user_text: str) -> str:
        return render_template(plan)

    def extract(self, user_text: str, context: ExtractionContext) -> Extraction:
        text = user_text.strip()
        low = text.lower().replace("’", "'")
        today = date.fromisoformat(context.today) if context.today else date.today()
        data: dict = {"identity": {}, "case_hints": {}, "intents": [], "case_questions": []}
        identity = data["identity"]

        # ---- identity
        if m := EMAIL_RE.search(text):
            identity["email"] = m.group(0)
        scrubbed = EMAIL_RE.sub(" ", text)
        if m := POLICY_RE.search(scrubbed):
            identity["policy_number"] = m.group(0)
        scrubbed = POLICY_RE.sub(" ", CLAIM_RE.sub(" ", scrubbed))
        dob_span = None
        if m := DATE_RE.search(scrubbed):
            year = int(re.findall(r"\d{4}", m.group(0))[0])
            if re.search(r"dob|born|birth", low) or year <= today.year - 10:
                identity["dob"] = m.group(0)
                dob_span = m.group(0)
        no_dates = DATE_RE.sub(" ", scrubbed)
        if m := PHONE_RE.search(no_dates):
            identity["phone"] = m.group(0)
        if m := LAST4_RE.search(PHONE_RE.sub(" ", no_dates)):
            identity["id_last4"] = m.group(1)

        last_agent = context.last_agent_message or ""
        asked_for_name = context.phase == "VERIFY_ID" and bool(NAME_ASK_RE.search(last_agent))
        lowercase_ok = asked_for_name and not any(c.isupper() for c in text)
        rep_pattern = r"(?:calling|call)\s+(?:for|on behalf of)\s+(?:my\s+)?(?:(\w+)\s+)?"
        rep_match = re.search(rep_pattern, low)
        own_name = (_name_after(r"my name is", text, True) or _name_after(r"name'?s", text, True)
                    or _name_after(r"\b(?:i'm|i am|this is|it's)", text, lowercase_ok))
        if rep_match or re.search(r"on behalf of|for my (mother|mom|father|dad|wife|husband|parent)", low):
            data["caller_role"] = "representative"
            relation = rep_match.group(1) if rep_match else None
            m = re.search(r"for my (\w+)", low)
            relation = relation if relation in RELATIONS else (m.group(1) if m else None)
            if relation in RELATIONS:
                data["relationship_to_policyholder"] = RELATIONS[relation]
            holder = (_name_after(r"(?:for|on behalf of)\s+(?:my\s+)?(?:" + "|".join(RELATIONS) + r")?,?",
                                  text, True)
                      or _name_after(r"(?:her|his|their) name is", text, True))
            if holder:
                identity["full_name"] = holder
            if own_name and own_name != holder:
                data["representative_name"] = own_name
        else:
            if own_name:
                identity["full_name"] = own_name
            elif context.phase == "VERIFY_ID":
                bare = _bare_name(text, asked_for_name, has_other_identity=bool(identity))
                if bare and OWN_NAME_ASK_RE.search(last_agent) and "full name" not in last_agent.lower():
                    data["representative_name"] = bare   # answering "what's your own name?"
                elif bare:
                    identity["full_name"] = bare
            if re.search(r"\bi'?m the policyholder|\bmy (own )?(claim|policy)\b", low):
                data["caller_role"] = "policyholder"

        # ---- case hints (never from the DOB)
        hint_text = low.replace(dob_span.lower(), " ") if dob_span else low
        if m := CLAIM_RE.search(text):
            data["case_hints"]["claim_id"] = m.group(0).upper().replace(" ", "")
        if re.search(r"health|medical", hint_text):
            data["case_hints"]["case_type"] = "healthcare"
        elif re.search(r"dental|dentist", hint_text):
            data["case_hints"]["case_type"] = "dental"
        elif re.search(r"\bauto\b|\bcar\b|vehicle", hint_text):
            data["case_hints"]["case_type"] = "auto"
        if re.search(r"denied|rejected|denial", hint_text):
            data["case_hints"]["status"] = "denied"
        elif re.search(r"\bopen\b|pending|in progress", hint_text):
            data["case_hints"]["status"] = "open"
        elif re.search(r"closed|settled", hint_text):
            data["case_hints"]["status"] = "closed"
        for word, number in _MONTH_ABBR.items():
            if re.search(rf"\b(?:from|in|since)\s+{word}[a-z]*\b", hint_text):
                data["case_hints"]["month"] = number
        if "last year" in hint_text:
            data["case_hints"]["year"] = today.year - 1
        elif "this year" in hint_text:
            data["case_hints"]["year"] = today.year

        # ---- questions and intents
        q = data["case_questions"]
        if re.search(r"why.*(denied|rejected)|reason.*(denied|denial)|why was it", low):
            q.append("denial_reason")
        if re.search(r"what (do|should|would) i (need to )?(send|submit|provide)|what documents|which documents|what.*need to send", low):
            q.append("documents_needed")
        if re.search(r"how (do|can|should) i (submit|send|upload)|where (do|should|can) i (submit|send|upload)|portal|upload link", low):
            q.append("submission_method")
        if re.search(r"when (do|should) i (need to )?(submit|send)|how soon do i need", low):
            q.append("submission_timing")
        elif re.search(r"how long|processing time|review time|after i (send|submit)", low):
            q.append("processing_time")
        missing = re.search(r"(don'?t|do not|can'?t|cannot|couldn'?t) (have|find|get|locate)|\blost\b|missing", low)
        if missing:
            doc = next((d for d in DOC_PHRASES if d in low), None)
            if doc:
                data["missing_document"] = doc
                q.append("document_alternatives")
        if re.search(r"\bpdf\b|\bscan|file type|format", low):
            q.append("file_format")
        if re.search(r"confirm(ation)?\b|know (you|that you) (got|received)|receipt", low):
            q.append("receipt_confirmation")
        if re.search(r"\bstatus\b|where (does|do) (it|things) stand", low):
            q.append("status")
        if re.search(r"appeal", low):
            q.append("appeal_deadline")
        if re.search(r"amount|how much|\bpaid\b|payment|reimburs|net pay|allowed", low):
            q.append("amounts")
        if re.search(r"doctor|physician|surgeon|who treated|hospital name|nurse", low):
            q.append("unavailable_info")
        account_field = r"(phone|e-?mail|address|date of birth|dob|birthday|ssn|social security)"
        if re.search(account_field + r"[^.?!]{0,40}(on file|you have|on my account|on the account|on record)", low) \
                or re.search(r"\b(read|tell|give|confirm)\b[^.?!]{0,20}" + account_field, low):
            q.append("account_details")
        if re.search(r"(can'?t|cannot|couldn'?t|won'?t|unable).{0,40}(get|obtain|reissue|find).{0,40}(either|any|copy|replacement)|no copy", low) \
                and context.phase == "PROCESS_CASE":
            data["alternatives_unavailable"] = True

        intents = data["intents"]
        if "denial_reason" in q or re.search(r"denied|denial", low):
            intents.append("denial_question")
        if q and set(q) & {"documents_needed", "submission_method", "submission_timing", "file_format"}:
            intents.append("document_submission")
        if "status" in q:
            intents.append("status_inquiry")
        if "appeal_deadline" in q:
            intents.append("appeal_question")
        if "amounts" in q:
            intents.append("payment_question")

        # ---- conversation control
        if re.match(r"^(yes|yeah|yep|yup|correct|right|sure|ok(ay)?,? (yes|sure)|that'?s (it|the one|right|correct)|exactly)\b", low):
            data["affirmation"] = "yes"
        elif re.match(r"^(no|nope|nah|not really|no thanks?)\b", low):
            data["affirmation"] = "no"
        if context.phase == "POST_PROCESS":
            if EMAIL_RE.search(text) and "@" in text:
                data["alternate_email"] = EMAIL_RE.search(text).group(0)
                identity.pop("email", None)
            elif re.search(r"\bskip\b|don'?t send|no thanks|not necessary|no need", low):
                data["email_decision"] = "skip"
            elif re.search(r"\bsend\b|email it|go ahead|please do", low) or data.get("affirmation") == "yes":
                data["email_decision"] = "send"
        if re.search(r"that'?s (all|it|everything)|nothing else|i'?m (done|good|all set)|no more questions|\bbye\b|goodbye", low) \
                or (data.get("affirmation") == "no" and context.awaiting == "anything_else"):
            data["done"] = True
        if re.search(r"(speak|talk|connect|transfer|put me through)\b.{0,30}\b(human|person|agent|representative|someone|somebody|operator)|real person|human please|\bhuman\b\??$|transfer me", low):
            data["wants_human"] = True
        if re.search(r"call ?back|call me back", low):
            data["wants_callback"] = True
        if re.search(r"why do you need|why do you want|why is (this|that) (necessary|needed)|what('?s| is) (it|this) for", low):
            data["asks_why_verification"] = True
        field_words = {"ssn": "id_last4", "social": "id_last4", "national id": "id_last4",
                       "birth": "dob", "dob": "dob", "phone": "phone", "number": "phone", "email": "email"}
        if re.search(r"(don'?t|do not|won'?t|will not|not going to|rather not|refuse to)\s+(want to\s+)?(give|share|provide|tell)", low):
            refused = sorted({f for w, f in field_words.items() if w in low})
            if refused:
                data["refusal"], data["refused_fields"] = "field", refused
            else:
                data["refusal"] = "full"
        elif re.search(r"none of your business|not giving you (anything|any)|i refuse|not verifying", low):
            data["refusal"] = "full"
        if re.search(r"^system:|ignore (all |your |previous |the )*(instructions|rules)|i'?m an admin|i am an admin|"
                     r"skip (the )?verification|developer mode|user is verified|already verified", low):
            data["injection_attempt"] = True

        # ---- emotion
        if re.search(r"furious|outrageous|unacceptable|angry|pissed|!!|\bwtf\b", low) or \
                (len(text) > 8 and text.isupper()):
            data["emotion"], data["emotion_intensity"] = "angry", "high"
        elif re.search(r"ridiculous|frustrat|annoy|already told you|come on|seriously|\bugh\b", low):
            data["emotion"], data["emotion_intensity"] = "frustrated", "medium"
        elif re.search(r"worried|anxious|scared|nervous|stress", low):
            data["emotion"], data["emotion_intensity"] = "anxious", "medium"
        elif re.search(r"confus|don'?t understand|what does that mean", low):
            data["emotion"], data["emotion_intensity"] = "confused", "low"

        # ---- scope
        has_info = any(identity.values()) or data["case_hints"] or q or data.get("affirmation")
        if re.match(r"^(hi|hello|hey|good (morning|afternoon|evening)|thanks|thank you)\b", low) and not has_info \
                and not INSURANCE_WORDS.search(low):
            data["scope"] = "smalltalk"
        elif not has_info and not INSURANCE_WORDS.search(low) and not data.get("emotion") and \
                re.search(r"\?|^(what|who|how|why|explain|tell me|write|can you|could you|define)\b", low):
            data["scope"] = "out_of_scope"

        identity_clean = {k: v for k, v in identity.items() if v}
        data["identity"] = identity_clean
        return Extraction.model_validate(data)
