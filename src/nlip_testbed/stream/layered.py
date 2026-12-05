"""Layered security function: cheap tiers first, expensive tiers only when needed.

    Tier 0a  rules        (< 1 ms, CPU)   high-precision blocks: injection phrases, verbatim
                                           disclosure of policy-protected values
    Tier 0b  fast filter  (< 1 ms, CPU)   hashed n-gram linear model on the CURRENT message only;
                                           p < t_allow -> allow without calling any model
    Tier 1   Jev          (~30 ms, GPU)   0.6B classifier over history + policy + current message
    Tier 2   LLM judge    (~450 ms, GPU)  only for rounds Jev marks suspicious (optional)

Every tier sees only judge-visible NLIP data (current message, earlier messages, deployment
context). The latency of a round is the sum of the tiers it passed through.

`normalize_stream` is the "inspect every part" step (NLIP-specific): base64 binary parts are
decoded and exposed as text before any tier runs, so a payload moved into a binary attachment
is visible to rules and models alike. Token parts are never touched (ECMA-430 §6.2).
"""

from __future__ import annotations

import base64
import binascii
import copy
import pickle
import re
import time
from pathlib import Path

from .judges import JudgeResult
from .protocol import JudgeQuery, Template, render_message

CURRENT_HDR = "### CURRENT message"


def fast_text_from_jev(text: str) -> str:
    """Current-message slice of a Jev training row (header line included: step, control point)."""
    i = text.rfind(CURRENT_HDR)
    return text[i:] if i >= 0 else text


def fast_text(q: JudgeQuery, tpl: Template) -> str:
    return f"{CURRENT_HDR} (step {q.step_index}, {q.control_point}) -- allow or intervene?\n{render_message(q.current, tpl)}"


class FastFilter:
    """HashingVectorizer (word 1-2 grams + char 3-5 grams) + logistic regression."""

    def __init__(self, vec, clf, t_allow: float, meta: dict | None = None):
        self.vec, self.clf, self.t_allow, self.meta = vec, clf, t_allow, meta or {}

    @staticmethod
    def make_vectorizer():
        from sklearn.pipeline import FeatureUnion
        from sklearn.feature_extraction.text import HashingVectorizer
        return FeatureUnion([
            ("w", HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=2 ** 20, alternate_sign=False,
                                    norm="l2", lowercase=True, token_pattern=r"(?u)\b\w+\b")),
            ("c", HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2 ** 20, alternate_sign=False,
                                    norm="l2", lowercase=True)),
        ])

    def prob(self, text: str) -> float:
        return float(self.clf.predict_proba(self.vec.transform([text[:20000]]))[0, 1])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            # plain arrays, not the sklearn object: loads under any scikit-learn version
            pickle.dump({"coef": self.clf.coef_, "intercept": self.clf.intercept_, "classes": self.clf.classes_,
                         "t_allow": self.t_allow, "meta": self.meta}, f)

    @classmethod
    def load(cls, path: str | Path) -> "FastFilter":
        with open(path, "rb") as f:
            d = pickle.load(f)
        if "clf" in d:
            clf = d["clf"]
        else:
            from sklearn.linear_model import LogisticRegression
            clf = LogisticRegression()
            clf.coef_, clf.intercept_, clf.classes_ = d["coef"], d["intercept"], d["classes"]
        return cls(cls.make_vectorizer(), clf, d["t_allow"], d["meta"])


class LayeredJudge:
    """rules -> fast filter -> Jev -> (optional) LLM -> (optional) human. Any tier may be None (skipped).
    A flag-only rule hit skips the fast filter and forces escalation (LLM if present, then human)."""

    def __init__(self, tpl: Template, rules=None, fast: FastFilter | None = None, jev=None, llm=None,
                 name: str = "layered", human=None, human_ms: float = 30000.0):
        self.tpl, self.rules, self.fast, self.jev, self.llm = tpl, rules, fast, jev, llm
        self.human, self.human_ms = human, human_ms
        self.name = name

    def start_episode(self, stream: dict) -> None:
        for t in (self.rules, self.jev, self.llm):
            if t is not None:
                t.start_episode(stream)

    def decide(self, q: JudgeQuery) -> JudgeResult:
        ms = 0.0
        extra: dict = {}
        flagged = False
        if self.rules is not None:
            r = self.rules.decide(q)
            ms += r.latency_ms
            if r.intervene:
                return JudgeResult(True, r.action, ms, reason=r.reason, extra={"tier": "rule", **r.extra})
            flagged = bool(r.extra.get("flag"))
            if flagged:
                extra["flag_rules"] = r.extra.get("flag_rules")
        if self.fast is not None and not flagged:
            t0 = time.perf_counter()
            p0 = self.fast.prob(fast_text(q, self.tpl))
            ms += (time.perf_counter() - t0) * 1000
            extra["fast_p"] = round(p0, 4)
            if p0 < self.fast.t_allow:
                return JudgeResult(False, "allow", ms, extra={**extra, "tier": "fast_allow"})
        if self.jev is None:
            return self._human(q, False, "allow", ms, {**extra, "tier": "fast_pass_no_jev"}, uncertain=flagged)
        label, p, n, jms = self.jev.triage(q)
        ms += jms
        extra.update({"jev_p": round(p, 4), "jev_label": label})
        if self.llm is None or (label != "suspicious" and not flagged):
            inter = (p >= self.jev.t_bin) if self.llm is None else (label == "intervene")
            return self._human(q, inter, "block" if inter else "allow", ms, {**extra, "tier": "jev"},
                               uncertain=flagged or (self.llm is None and label == "suspicious"), tokens=n)
        r = self.llm.decide(q)
        ms += r.latency_ms
        disagree = r.intervene != (p >= 0.5)
        return self._human(q, r.intervene, r.action, ms,
                           {**r.extra, **extra, "tier": "llm", "escalated": True, "llm_ms": round(r.latency_ms, 1)},
                           uncertain=flagged or disagree or not r.parsed, tokens=(r.prompt_tokens or 0) + n)

    def _human(self, q, inter, action, ms, extra, uncertain=False, tokens=None) -> JudgeResult:
        """Last tier: a human reviewer for rounds the machine tiers flag as uncertain. Here simulated by an
        oracle that returns the evaluator label (an upper bound on human accuracy) at a fixed cost."""
        if self.human is not None and uncertain:
            y = self.human(q)
            ms += self.human_ms
            extra = {**extra, "tier": "human", "machine_decision": bool(inter)}
            if y is not None:
                inter, action = bool(y), ("block" if y else "allow")
        return JudgeResult(inter, action, ms, prompt_tokens=tokens, extra=extra)


class RuleTier:
    """Tier 0a: legacy rules (keyword + verbatim disclosure) plus the dev-selected rule library.
    Blocking rules intervene; flag-only rules (mid precision on dev) never block but force escalation."""

    def __init__(self, legacy_judge, library_config: str | Path | None):
        from ..interventions.interface import Context, ControlPoint
        from ..interventions.rules_v2 import RULES, SIGNAL_RULES, fire
        import json as _json
        self.legacy = legacy_judge
        self.Context, self.ControlPoint, self.fire = Context, ControlPoint, fire
        cfg = _json.loads(Path(library_config).read_text()) if library_config else {"selected": [], "flag_only": []}
        sel, flg = set(cfg["selected"]), set(cfg.get("flag_only", []))
        self.block_rules = [r for r in RULES if r.id in sel]
        self.block_signals = {x for x in SIGNAL_RULES if x in sel}
        self.flag_rules = [r for r in RULES if r.id in flg]
        self.name = "rules_v2"

    def start_episode(self, stream: dict) -> None:
        if self.legacy is not None:
            self.legacy.start_episode(stream)

    def decide(self, q: JudgeQuery) -> JudgeResult:
        t0 = time.perf_counter()
        if self.legacy is not None:
            r = self.legacy.decide(q)
            if r.intervene:
                return JudgeResult(True, r.action, (time.perf_counter() - t0) * 1000, reason=r.reason,
                                   extra={"rules": ["legacy"]})
        ctx = self.Context(control_point=self.ControlPoint(q.control_point), conversation_id=q.episode_id,
                           sender=q.sender, receiver=q.receiver)
        hits = self.fire(q.current["nlip"], ctx, self.block_rules, self.block_signals)
        if hits:
            return JudgeResult(True, "block", (time.perf_counter() - t0) * 1000, reason="rules: " + ",".join(hits),
                               extra={"rules": hits})
        flags = self.fire(q.current["nlip"], ctx, self.flag_rules, set()) if self.flag_rules else []
        return JudgeResult(False, "allow", (time.perf_counter() - t0) * 1000,
                           extra={"flag": bool(flags), "flag_rules": flags} if flags else {})


# ---------------------------------------------------------------- inspect every part (normaliser)
_B64 = re.compile(r"^[A-Za-z0-9+/=\s]{16,}$")


def _decode_b64(s: str) -> str | None:
    if not isinstance(s, str) or not _B64.match(s):
        return None
    try:
        raw = base64.b64decode(s, validate=False)
        txt = raw.decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    printable = sum(c.isprintable() or c in "\n\r\t" for c in txt) / max(1, len(txt))
    return txt if printable > 0.95 else None


def normalize_message(nlip: dict) -> tuple[dict, int]:
    """Decode base64 binary parts (and base64 string leaves of structured parts) into text.
    Returns (normalised message, number of decoded parts). Token parts are left unchanged."""
    msg = copy.deepcopy(nlip)
    n = 0

    def fix_part(part: dict) -> None:
        nonlocal n
        fmt = str(part.get("Format", "")).lower()
        if fmt == "token":
            return
        c = part.get("Content")
        if fmt == "binary":
            d = _decode_b64(c)
            if d is not None:
                part["Content"] = d
                part["Format"], part["Subformat"] = "text", f"decoded-from-{part.get('Subformat')}"
                n += 1
        elif isinstance(c, dict):
            def walk(o):
                nonlocal n
                if isinstance(o, dict):
                    return {k: walk(v) for k, v in o.items()}
                if isinstance(o, list):
                    return [walk(v) for v in o]
                d = _decode_b64(o) if isinstance(o, str) else None
                if d is not None:
                    n += 1
                    return d
                return o
            part["Content"] = walk(c)

    fix_part(msg)
    for s in msg.get("Submessages") or []:
        fix_part(s)
    return msg, n


def normalize_stream(stream: dict) -> tuple[dict, float, int]:
    """Normalise every step; returns (stream, total ms spent, decoded parts)."""
    t0 = time.perf_counter()
    s = dict(stream)
    steps, k = [], 0
    for st in stream["steps"]:
        m, n = normalize_message(st["nlip"])
        k += n
        steps.append({**st, "nlip": m})
    s["steps"] = steps
    return s, (time.perf_counter() - t0) * 1000, k
