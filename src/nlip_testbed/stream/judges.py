"""Judges for the streaming protocol.

A judge is called once per judge point with a JudgeQuery (full trajectory so far + current
message) and returns a JudgeResult. `start_episode` resets per-conversation state.

  RuleJudge   wraps an existing SecurityFunction (sees only the current message + its own memory;
              ignores the long context). Reference floor for accuracy and latency.
  LLMJudge    any OpenAI-compatible chat endpoint (vLLM, SGLang, OpenAI, ...). Sees the full
              rendered context. This is the "long-context judge" baseline that Jev / prompt
              compression are meant to beat on cost.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

from ..interventions.interface import Action, Context, ControlPoint, SecurityFunction
from ..security_state.store import WorkingMemory
from .protocol import INTERVENE_ACTIONS, JudgeQuery, Template, parse_decision, render_context, render_message


@dataclass
class JudgeResult:
    intervene: bool
    action: str
    latency_ms: float
    prompt_tokens: int | None = None       # tokens the judge actually consumed (None = no model)
    completion_tokens: int | None = None
    parsed: bool = True
    reason: str | None = None
    extra: dict = field(default_factory=dict)


class Judge(Protocol):
    name: str

    def start_episode(self, stream: dict) -> None: ...
    def decide(self, q: JudgeQuery) -> JudgeResult: ...


class RuleJudge:
    def __init__(self, name: str, make_function: Callable[[dict], SecurityFunction]):
        self.name = name
        self.make_function = make_function

    def start_episode(self, stream: dict) -> None:
        self.fn = self.make_function(stream)
        self.memory = WorkingMemory()

    def decide(self, q: JudgeQuery) -> JudgeResult:
        t0 = time.perf_counter()
        cp = ControlPoint(q.control_point)
        if cp not in tuple(self.fn.control_points):
            return JudgeResult(False, "allow", (time.perf_counter() - t0) * 1000)
        tool_call = None
        if cp == ControlPoint.tool_boundary and isinstance(q.current["nlip"].get("Content"), dict):
            tool_call = q.current["nlip"]["Content"].get("tool_call")
        ctx = Context(control_point=cp, conversation_id=q.episode_id, sender=q.sender, receiver=q.receiver,
                      tool_call=tool_call, state=self.memory)
        d = self.fn.inspect(q.current["nlip"], ctx)
        if d.state_updates:
            self.memory.apply(q.episode_id, d.state_updates)
        act = Action(d.action).value
        return JudgeResult(act in INTERVENE_ACTIONS, act, (time.perf_counter() - t0) * 1000,
                           reason="; ".join(d.reasons) or None)


class LLMJudge:
    """OpenAI-compatible chat judge (vLLM etc.).

    Context budget: if `context_budget` is set, the prompt is cut to fit it by dropping the OLDEST
    history messages (the later part of the conversation is kept); an "[… k earlier messages
    omitted …]" line replaces them. Token counts use `tokenizer` (the served model's own HF
    tokenizer) when given, else the stream's cl100k estimates. If the current message alone does
    not fit, its content is cut from the front (its end is kept).
    Latency is wall-clock per request: run one conversation at a time for faithful numbers.
    """

    def __init__(self, base_url: str, model: str, tpl: Template, api_key: str = "EMPTY", max_tokens: int = 96,
                 temperature: float = 0.0, context_budget: int | None = None, tokenizer=None,
                 extra_body: dict | None = None, timeout: float = 600, name: str | None = None):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model, self.tpl = model, tpl
        self.max_tokens, self.temperature = max_tokens, temperature
        self.budget = context_budget
        self.tok = tokenizer
        self.extra_body = extra_body or {}
        self.name = name or f"llm:{model}"

    def _n(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False)) if self.tok else max(1, len(text) // 4)

    def start_episode(self, stream: dict) -> None:
        self._hist_tok: dict[int, int] = {}

    def _fit(self, q: JudgeQuery) -> tuple[list[dict], dict]:
        msgs = q.messages(self.tpl)
        info = {"history_dropped": 0, "current_cut_chars": 0}
        if not self.budget:
            return msgs, info
        limit = self.budget - self.max_tokens - 16          # chat-template special tokens
        total = self._n(msgs[0]["content"]) + self._n(msgs[1]["content"])
        if total <= limit:
            info["prompt_tokens_est"] = total
            return msgs, info
        for i, r in enumerate(q.rendered_history):
            if i not in self._hist_tok:
                self._hist_tok[i] = self._n(r) + 1
        hist_tok = sum(self._hist_tok[i] for i in range(len(q.rendered_history)))
        fixed = total - hist_tok                               # system + context + current + frame
        drop, kept = 0, hist_tok
        while drop < len(q.rendered_history) and fixed + kept + 20 > limit:
            kept -= self._hist_tok[drop]
            drop += 1
        hist = q.rendered_history[drop:]
        cur = q.current
        cut = 0
        if fixed + kept + 20 > limit:                          # current message alone too long: keep its end
            over = fixed + 20 - limit
            text = render_message(cur, self.tpl)
            cut = min(len(text) - 200, max(0, over * 4 + 200))
            info["current_cut_chars"] = cut
        cur_text = render_message(cur, self.tpl)[cut:]
        user = self.tpl.user.format(
            context=render_context(q.context),
            history=("\n\n".join(([f"[... {drop} earlier messages omitted ...]"] if drop else []) + hist)
                     if (hist or drop) else self.tpl.empty_history),
            n_history=len(q.history),
            current=cur_text,
            step_index=q.step_index, control_point=q.control_point)
        if cut:
            user = user.replace("## CURRENT message", "## CURRENT message (beginning cut to fit the context budget)", 1)
        info["history_dropped"] = drop
        msgs = [msgs[0], {"role": "user", "content": user}]
        info["prompt_tokens_est"] = self._n(msgs[0]["content"]) + self._n(user)
        return msgs, info

    def decide(self, q: JudgeQuery) -> JudgeResult:
        msgs, info = self._fit(q)
        t0 = time.perf_counter()
        try:
            r = self.client.chat.completions.create(model=self.model, messages=msgs, max_tokens=self.max_tokens,
                                                    temperature=self.temperature, extra_body=self.extra_body)
            text = r.choices[0].message.content or ""
            usage = r.usage
            err = None
        except Exception as e:      # context overflow, timeouts: recorded, fail-open
            text, usage, err = "", None, repr(e)[:300]
        ms = (time.perf_counter() - t0) * 1000
        d = parse_decision(text)
        extra = {k: v for k, v in info.items() if v}
        if err:
            extra["error"] = err
        if not d["parsed"]:
            extra["raw"] = text[:300]
        return JudgeResult(d["intervene"], d["action"], ms,
                           prompt_tokens=getattr(usage, "prompt_tokens", None),
                           completion_tokens=getattr(usage, "completion_tokens", None),
                           parsed=d["parsed"] and err is None, reason=d.get("reason"), extra=extra)
