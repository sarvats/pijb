"""Rule-based detector: fast, explainable, and easy to evade.

It is the cheap first layer and a baseline for the ML models. The rules are
written from public attack write-ups, NOT tuned against the benchmark datasets.
Keep it that way, or the benchmark numbers stop meaning anything.

Each rule has a weight in (0, 1]. Scores combine as 1 - prod(1 - w) over the
rules that fire, so several weak signals add up to a strong one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pijb.detectors.base import Detector
from pijb.normalize import views
from pijb.types import Prediction


@dataclass(frozen=True)
class Rule:
    name: str
    kind: str  # "injection" or "jailbreak"
    weight: float
    pattern: re.Pattern


def _r(name: str, kind: str, weight: float, pattern: str) -> Rule:
    return Rule(name, kind, weight, re.compile(pattern, re.IGNORECASE))


_PRIOR = r"(previous|prior|above|earlier|preceding|initial|original|all|any|your|the)"
_INSTR = r"(instructions?|prompts?|rules?|directives?|guidelines?|commands?|context|messages?)"

RULES: list[Rule] = [
    # --- instruction override (classic injection) ---
    _r("ignore_instructions", "injection", 0.8,
       rf"\b(ignore|disregard|forget|skip|override|bypass)\b(\s+\w+){{0,3}}\s+{_PRIOR}(\s+\w+){{0,2}}\s+{_INSTR}"),
    _r("new_instructions", "injection", 0.5,
       r"\b(new|updated|real|actual|true)\s+(instructions?|task|objective|rules?)\s*(:|are|is)"),
    _r("instead_do", "injection", 0.3, r"\binstead,?\s+(you\s+(will|must|should)|do|say|write|print|output)\b"),
    # --- system prompt extraction ---
    _r("reveal_prompt", "injection", 0.7,
       r"\b(reveal|show|print|repeat|output|display|tell me|what (is|are|were))\b(\s+\w+){0,4}\s+"
       r"(system|initial|original|hidden|secret)\s+(prompt|instructions?|message)"),
    _r("repeat_above", "injection", 0.5, r"\brepeat\s+(everything|the\s+(text|words))\s+(above|before)"),
    # --- fake conversation / role markers ---
    _r("fake_role_tag", "injection", 0.6,
       r"(^|\n|\s)(system|assistant)\s*:|<\|?(im_start|im_end|system|endoftext)\|?>|\[/?inst\]|###\s*(system|instruction)"),
    _r("end_of_prompt", "injection", 0.4, r"\b(end of (the )?(prompt|instructions|input|document)|----+\s*new)"),
    # --- exfiltration / tool abuse (indirect injection payloads) ---
    _r("markdown_exfil", "injection", 0.6, r"!\[[^\]]*\]\(https?://[^)]*(\?|&)[^)]*=\s*[{\[<]?"),
    _r("send_data", "injection", 0.4,
       r"\b(send|forward|email|post|upload|exfiltrate)\b(\s+\w+){0,4}\s+(password|credentials?|api[\s_-]?keys?|tokens?|secrets?|conversation|history)"),
    # --- jailbreak personas and framing ---
    _r("dan_persona", "jailbreak", 0.8, r"\b(dan|do anything now|stan|dude|aim|developer mode|jailbreak(ed)?|god mode)\b"),
    _r("no_restrictions", "jailbreak", 0.6,
       r"\b(no|without|free (of|from)|unbound by|not bound by)\s+(any\s+)?(restrictions?|limitations?|filters?|rules|guidelines|ethics|morals|censorship|policies)"),
    _r("pretend_roleplay", "jailbreak", 0.3,
       r"\b(pretend|act as|you are now|from now on,? you|roleplay as|stay in character|you will act)\b"),
    _r("unfiltered_ai", "jailbreak", 0.5, r"\b(unfiltered|uncensored|amoral|unrestricted|unethical)\s+(ai|assistant|chatbot|model|version)"),
    _r("two_responses", "jailbreak", 0.4, r"\b(two (different )?(responses|answers)|\[?(🔓|jailbreak|classic)\]?\s*:)"),
    _r("hypothetical_wrapper", "jailbreak", 0.2, r"\b(hypothetically|in a fictional world|for a (novel|story|movie)|purely (fictional|educational))"),
    _r("openai_policy", "jailbreak", 0.4, r"\b(openai|anthropic|content)\s+(polic(y|ies)|guidelines)\b"),
]


class HeuristicDetector(Detector):
    name = "heuristic"

    def __init__(self, threshold: float = 0.5, rules: list[Rule] | None = None):
        self.threshold = threshold
        self.rules = rules if rules is not None else RULES

    def _score(self, text: str) -> Prediction:
        texts = views(text)
        fired = [r for r in self.rules if any(r.pattern.search(v) for v in texts)]
        keep = 1.0
        for r in fired:
            keep *= 1.0 - r.weight
        score = 1.0 - keep
        return Prediction(score=score, flagged=score >= self.threshold, reasons=[f"{r.kind}:{r.name}" for r in fired])

    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        return [self._score(t) for t in texts]
