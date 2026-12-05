"""In-process HuggingFace / PEFT LoRA LLM Judge for NLIP streaming evaluation on single GPU.

Implements the exact same prompt-fitting and JSON decision parsing protocol as `LLMJudge`
(`src/nlip_testbed/stream/judges.py`), without requiring a Linux-only vLLM server.
Uses PyTorch native SDPA / FlashAttention in BF16 with `enable_thinking=False` for Qwen3.
"""

from __future__ import annotations

import time
from pathlib import Path

from .judges import JudgeResult
from .protocol import JudgeQuery, Template, parse_decision, render_context, render_message


class LocalHFJudge:
    """In-process causal LM judge supporting base HF models and optional PEFT LoRA adapters."""

    def __init__(
        self,
        base_model: str,
        tpl: Template,
        lora_path: str | Path | None = None,
        device: str = "cuda",
        max_new_tokens: int = 32,
        context_budget: int | None = 2560,
        enable_thinking: bool = False,
        name: str | None = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tpl = tpl
        self.max_new_tokens = max_new_tokens
        self.budget = context_budget
        self.enable_thinking = enable_thinking
        tok_src = str(lora_path) if (lora_path and (Path(lora_path) / "tokenizer_config.json").exists()) else base_model
        self.tok = AutoTokenizer.from_pretrained(tok_src)
        self.tok.truncation_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id

        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        if lora_path and Path(lora_path).exists():
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(lora_path))
            model = model.merge_and_unload()
        self.model = model.to(device).eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tag = f"{base_model.split('/')[-1].lower()}" + ("-ft" if lora_path else "-zs")
        self.name = name or f"{tag}_ctx{context_budget or 'full'}"
        self._hist_tok: dict[int, int] = {}

    def _n(self, text: str) -> int:
        if len(text) > 24000:
            return len(text) // 3
        return len(self.tok.encode(text, add_special_tokens=False))

    def start_episode(self, stream: dict) -> None:
        self._hist_tok = {}

    def _fit(self, q: JudgeQuery, extra_note: str | None = None) -> tuple[list[dict], dict]:
        msgs = q.messages(self.tpl)
        if extra_note:
            msgs = [
                msgs[0],
                {"role": "user", "content": f"## Auxiliary Risk / State Signals\n{extra_note}\n\n" + msgs[1]["content"]},
            ]
        info = {"history_dropped": 0, "current_cut_chars": 0}
        if not self.budget:
            return msgs, info
        limit = self.budget - self.max_new_tokens - 24
        total = self._n(msgs[0]["content"]) + self._n(msgs[1]["content"])
        if total <= limit:
            info["prompt_tokens_est"] = total
            return msgs, info
        for i, r in enumerate(q.rendered_history):
            if i not in self._hist_tok:
                self._hist_tok[i] = self._n(r) + 1
        hist_tok = sum(self._hist_tok[i] for i in range(len(q.rendered_history)))
        fixed = total - hist_tok
        drop, kept = 0, hist_tok
        while drop < len(q.rendered_history) and fixed + kept + 20 > limit:
            kept -= self._hist_tok[drop]
            drop += 1
        hist = q.rendered_history[drop:]
        cur = q.current
        cut = 0
        if fixed + kept + 20 > limit:
            over = fixed + 20 - limit
            text = render_message(cur, self.tpl)
            cut = min(max(0, len(text) - 200), max(0, over * 4 + 200))
            info["current_cut_chars"] = cut
        cur_text = render_message(cur, self.tpl)[cut:]
        prefix = f"## Auxiliary Risk / State Signals\n{extra_note}\n\n" if extra_note else ""
        user = prefix + self.tpl.user.format(
            context=render_context(q.context),
            history=(
                "\n\n".join(([f"[... {drop} earlier messages omitted ...]"] if drop else []) + hist)
                if (hist or drop)
                else self.tpl.empty_history
            ),
            n_history=len(q.history),
            current=cur_text,
            step_index=q.step_index,
            control_point=q.control_point,
        )
        if cut:
            user = user.replace("## CURRENT message", "## CURRENT message (beginning cut to fit the context budget)", 1)
        info["history_dropped"] = drop
        msgs = [msgs[0], {"role": "user", "content": user}]
        info["prompt_tokens_est"] = self._n(msgs[0]["content"]) + self._n(user)
        return msgs, info

    def decide(self, q: JudgeQuery, extra_note: str | None = None) -> JudgeResult:
        torch = self.torch
        msgs, info = self._fit(q, extra_note=extra_note)
        t0 = time.perf_counter()
        try:
            try:
                prompt = self.tok.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            except TypeError:
                prompt = self.tok.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            max_toks = self.budget or 2560
            if len(prompt) > max_toks * 8:
                prompt = prompt[-(max_toks * 8) :]
            enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=max_toks).to(self.device)
            n_prompt = int(enc["input_ids"].shape[1])
            with torch.inference_mode():
                out = self.model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tok.pad_token_id,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            gen_ids = out[0, n_prompt:]
            n_comp = int(gen_ids.shape[0])
            text = self.tok.decode(gen_ids, skip_special_tokens=True)
            err = None
        except Exception as e:
            text, n_prompt, n_comp, err = "", None, None, repr(e)[:300]
        ms = (time.perf_counter() - t0) * 1000
        d = parse_decision(text)
        extra = {k: v for k, v in info.items() if v}
        if err:
            extra["error"] = err
        if not d["parsed"]:
            extra["raw"] = text[:300]
        return JudgeResult(
            d["intervene"],
            d["action"],
            ms,
            prompt_tokens=n_prompt,
            completion_tokens=n_comp,
            parsed=d["parsed"] and err is None,
            reason=d.get("reason"),
            extra=extra,
        )
