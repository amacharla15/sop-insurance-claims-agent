"""The turn plan: what the policy decided this turn, handed to the responder.

`render_template` turns a plan into a plain, safe reply. It is used when no
LLM phrasing is available (offline mode, LLM errors) and as the replacement
text when the output guard blocks a reply.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.sop.state import Phase

ACKNOWLEDGEMENTS = {
    "frustrated": [
        "I understand this is frustrating, especially when you've already shared details with us.",
        "I hear you, and I'm sorry this is taking longer than you'd like.",
        "I know repeating yourself is annoying, and I appreciate your patience.",
    ],
    "angry": [
        "I can hear how upset you are, and I'm sorry you're dealing with this.",
        "I understand you're angry about this, and I want to help get it sorted out.",
        "I'm sorry this has been such a bad experience so far.",
    ],
    "anxious": [
        "I understand this is worrying, and I'll walk you through it step by step.",
        "It's completely understandable to feel anxious about a claim like this.",
        "I know this matters a lot to you, and I'll help you get clear answers.",
    ],
    "confused": [
        "No problem, let me make this clearer.",
        "That's a fair question; this process can be confusing.",
        "Let me explain that more simply.",
    ],
}

OFF_TOPIC_LINES = [
    "I'm sorry, but I can only help with questions about your insurance claims and account.",
    "That's outside what I can help with here; I'm only able to assist with your insurance claims.",
    "I'm not able to help with that topic, but I'm glad to help with anything about your claims.",
]


@dataclass
class Line:
    text: str
    fact: bool = False   # grounded in tool/fixture data


@dataclass
class TurnPlan:
    phase_before: Phase
    phase: Phase
    turn: int
    goal: str = ""
    lines: list[Line] = field(default_factory=list)
    next_ask: str | None = None
    emotion: str = "neutral"
    emotion_guidance: list[str] = field(default_factory=list)
    ack: str | None = None
    decline_off_topic: bool = False
    off_topic_line: str | None = None
    offer_human: bool = False
    forbidden: list[str] = field(default_factory=list)
    transitions: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    events: list[str] = field(default_factory=list)

    def say(self, text: str) -> None:
        self.lines.append(Line(text))

    def fact(self, text: str) -> None:
        self.lines.append(Line(text, fact=True))

    @property
    def facts(self) -> list[str]:
        return [ln.text for ln in self.lines if ln.fact]

    def set_goal(self, goal: str) -> None:
        if not self.goal:
            self.goal = goal

    def to_prompt_dict(self) -> dict:
        return {
            "phase": self.phase.value,
            "goal": self.goal,
            "content_in_order": [("[FACT] " if ln.fact else "") + ln.text for ln in self.lines],
            "next_ask": self.next_ask,
            "caller_emotion": self.emotion,
            "emotion_guidance": self.emotion_guidance,
            "decline_off_topic": self.decline_off_topic,
            "offer_human_representative": self.offer_human,
            "forbidden": self.forbidden,
        }


HUMAN_OFFER = "If you'd prefer, I can connect you with a human representative."


def render_template(plan: TurnPlan) -> str:
    parts: list[str] = []
    if plan.ack:
        parts.append(plan.ack)
    if plan.decline_off_topic and plan.off_topic_line:
        parts.append(plan.off_topic_line)
    parts.extend(ln.text for ln in plan.lines)
    if plan.offer_human and not any("human representative" in p for p in parts):
        parts.append(HUMAN_OFFER)
    if plan.next_ask:
        parts.append(plan.next_ask)
    return " ".join(p.strip() for p in parts if p and p.strip())
