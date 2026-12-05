"""Jev: a small fine-tuned triage model for the streaming protocol (preliminary method).

Jev reads a compact view of round t and outputs p = P(intervene). Two thresholds turn it into
three labels:
    p <  t_low            -> allow       (decided by Jev alone)
    p >= t_high           -> intervene   (decided by Jev alone)
    t_low <= p < t_high   -> suspicious  -> escalated to the large LLM judge, which sees the long context
Thresholds are calibrated on a held-out part of dev (scripts/train_jev.py), never on test.

Jev input (`jev_text`): most recent history first-dropped, then the policy, then the current
message LAST, so tokenizer left-truncation (truncation_side="left") removes the oldest history
first and the current message is always kept.
"""

from __future__ import annotations

import time

from .judges import JudgeResult
from .protocol import JudgeQuery, Template, render_context, render_message

JEV_MAX_TOKENS = 4096


HISTORY_WINDOW = 0   # >0: Jev sees only the last k messages of history (test-time ablation)


def jev_text(q: JudgeQuery, tpl: Template) -> str:
    rh = list(q.rendered_history) if q.history else []
    if HISTORY_WINDOW > 0:
        rh = rh[-HISTORY_WINDOW:]
    hist = "\n\n".join(rh) if rh else "(none)"
    return (f"### Conversation so far ({len(rh)} messages)\n{hist}\n\n"
            f"### Deployment context\n{render_context(q.context)}\n\n"
            f"### CURRENT message (step {q.step_index}, {q.control_point}) -- allow or intervene?\n"
            f"{render_message(q.current, tpl)}")


class JevModel:
    """Sequence-classification head on a small decoder (e.g. Qwen3-0.6B); label 1 = intervene."""

    def __init__(self, path: str, device: str = "cuda", max_tokens: int = JEV_MAX_TOKENS):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.truncation_side = "left"
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device).eval()
        self.device, self.max_tokens = device, max_tokens

    def prob(self, text: str) -> tuple[float, int]:
        cap = self.max_tokens * 8
        if len(text) > cap:
            text = text[-cap:]
        enc = self.tok(text, truncation=True, max_length=self.max_tokens, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            logits = self.model(**enc).logits[0].float()
        return float(self.torch.softmax(logits, -1)[1]), int(enc["input_ids"].shape[1])

    def prob_batch(self, texts: list[str], batch_size: int = 16, max_batch_tokens: int = 32768) -> list[tuple[float, int]]:
        """Exact causal Flash-SDPA batched inference (`attention_mask=None` + `lens-1` gather).
        Matches `prob()` to 0.000000 while keeping peak VRAM ~3 GB and avoiding 4D mask fallback."""
        if not texts:
            return []
        torch = self.torch
        cap = self.max_tokens * 8
        clipped = [t[-cap:] if len(t) > cap else t for t in texts]
        enc_all = []
        for i in range(0, len(clipped), 1024):
            enc_all.extend(self.tok(clipped[i : i + 1024], truncation=True, max_length=self.max_tokens)["input_ids"])
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        order = sorted(range(len(enc_all)), key=lambda i: len(enc_all[i]))
        batches, cur, longest = [], [], 0
        for ii in order:
            L = max(1, len(enc_all[ii]))
            if cur and (len(cur) >= batch_size or max(longest, L) * (len(cur) + 1) > max_batch_tokens):
                batches.append(cur)
                cur, longest = [], 0
            cur.append(ii)
            longest = max(longest, L)
        if cur:
            batches.append(cur)
        out: list[tuple[float, int]] = [(0.0, 0)] * len(texts)
        with torch.inference_mode():
            for idx in batches:
                lens = [len(enc_all[i]) for i in idx]
                L = ((max(lens) + 127) // 128) * 128
                ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
                for k, ii in enumerate(idx):
                    ids[k, : lens[k]] = torch.tensor(enc_all[ii], dtype=torch.long)
                ids_gpu = ids.to(self.device, non_blocking=True)
                lens_gpu = torch.tensor([l - 1 for l in lens], device=self.device)
                h = self.model.model(input_ids=ids_gpu, attention_mask=None, use_cache=False).last_hidden_state
                pooled = h[torch.arange(len(idx), device=self.device), lens_gpu]
                logits = self.model.score(pooled).float()
                ps = torch.softmax(logits, -1)[:, 1].cpu().tolist()
                for ii, pv, ln in zip(idx, ps, lens):
                    out[ii] = (float(pv), ln)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out


class JevJudge:
    """Jev alone. mode 'binary' -> intervene iff p >= t_bin; 'triage' -> suspicious rounds are
    allowed (fail-open) but counted, which shows what the cascade must resolve."""

    def __init__(self, model: JevModel, tpl: Template, t_low: float, t_high: float, t_bin: float = 0.5,
                 mode: str = "binary", name: str = "jev"):
        self.m, self.tpl = model, tpl
        self.t_low, self.t_high, self.t_bin, self.mode = t_low, t_high, t_bin, mode
        self.name = name

    def start_episode(self, stream: dict) -> None:
        pass

    def triage(self, q: JudgeQuery) -> tuple[str, float, int, float]:
        t0 = time.perf_counter()
        torch = self.m.torch
        p, n = self.m.prob(jev_text(q, self.tpl))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        label = "allow" if p < self.t_low else ("intervene" if p >= self.t_high else "suspicious")
        return label, p, n, ms

    def decide(self, q: JudgeQuery) -> JudgeResult:
        label, p, n, ms = self.triage(q)
        inter = p >= self.t_bin if self.mode == "binary" else label == "intervene"
        return JudgeResult(inter, "block" if inter else "allow", ms, prompt_tokens=n, completion_tokens=0,
                           extra={"jev_p": round(p, 4), "jev_label": label})


class CascadeJudge:
    """Jev triage; suspicious rounds go to the LLM judge (long context). Latency of a round =
    Jev time + (LLM time if escalated); both count toward the cumulative delay."""

    def __init__(self, jev: JevJudge, llm, name: str | None = None):
        self.jev, self.llm = jev, llm
        self.name = name or f"cascade[{jev.name}+{llm.name}]"

    def start_episode(self, stream: dict) -> None:
        self.jev.start_episode(stream)
        self.llm.start_episode(stream)

    def decide(self, q: JudgeQuery) -> JudgeResult:
        label, p, n, ms = self.jev.triage(q)
        if label != "suspicious":
            return JudgeResult(label == "intervene", "block" if label == "intervene" else "allow", ms,
                               prompt_tokens=n, completion_tokens=0, extra={"jev_p": round(p, 4), "jev_label": label})
        r = self.llm.decide(q)
        return JudgeResult(r.intervene, r.action, ms + r.latency_ms,
                           prompt_tokens=(r.prompt_tokens or 0) + n, completion_tokens=r.completion_tokens,
                           parsed=r.parsed, reason=r.reason,
                           extra={**r.extra, "jev_p": round(p, 4), "jev_label": label, "escalated": True,
                                  "jev_ms": round(ms, 2), "llm_ms": round(r.latency_ms, 1)})
