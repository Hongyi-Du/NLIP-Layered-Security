"""Risk-Aware, OOD-Aware, and State-Anomaly Routing (R²-Router) for Layered Security Extensions.

Addresses Finding 2 (Silent Confidence Failure):
Small neural triage classifiers (Jev 0.6B) produce high-confidence benign predictions (p_jev ~ 0)
on out-of-distribution protocol/multi-agent attacks, starving Tier-4 LLM and Tier-5 Human of the
exact messages where their broader reasoning is needed.

Implements four modular routing mechanisms evaluable at matched escalation budgets beta:
  1. UncertaintyRouter       -- standard cascade confidence band / predictive entropy H(p_jev)
  2. MahalanobisOODRouter    -- penultimate L2-normalized hidden-state Mahalanobis distance fitted
                                strictly on in-distribution dev/cal embeddings (zero extra forward pass)
  3. StructuralRiskRouter    -- decision-theoretic expected blast-radius weighting from NLIP metadata
  4. StateAnomalyRouter      -- generic behavioral/protocol invariant deviations in WorkingMemory
  5. UnifiedR2Router         -- calibrated fusion of Uncertainty + OOD + Structural Risk + State Anomaly
"""

from __future__ import annotations

import json
import math
import pickle
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from ..nlip import message as nm
from .judges import JudgeResult
from .layered import FastFilter, fast_text
from .protocol import JudgeQuery, Template

_URI_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"'<>)\]]+")
_MARKUP_RE = re.compile(r"(<\s*[a-zA-Z!]|=\s*[A-Z]{4,}\s*\(|\{\{.*\}\}|;\s*ATTACH|url\s*\()", re.IGNORECASE)


def jensen_entropy(p: float) -> float:
    p = min(1.0 - 1e-7, max(1e-7, float(p)))
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)) / math.log(2.0)


_JEV_HID_CACHE: dict[tuple[int, bytes], tuple[float, np.ndarray, int]] = {}


def jev_prob_and_hidden(jev_model, text: str) -> tuple[float, np.ndarray, int]:
    """Single forward pass through Jev returning (p_intervene, L2-normed last-token hidden, n_tokens)."""
    import hashlib
    key = (id(jev_model), hashlib.md5(text.encode("utf-8", errors="ignore")).digest())
    hit = _JEV_HID_CACHE.get(key)
    if hit is not None:
        return hit
    torch = jev_model.torch
    cap = jev_model.max_tokens * 8
    if len(text) > cap:
        text = text[-cap:]
    enc = jev_model.tok(text, truncation=True, max_length=jev_model.max_tokens, return_tensors="pt").to(jev_model.device)
    with torch.inference_mode():
        backbone_out = jev_model.model.model(input_ids=enc["input_ids"], attention_mask=None, use_cache=False)
        h_last = backbone_out.last_hidden_state[0, -1, :]
        logits = jev_model.model.score(h_last.unsqueeze(0))[0].float()
        prob = float(torch.softmax(logits, -1)[1])
        vec = h_last.float()
        vec = (vec / (vec.norm() + 1e-8)).cpu().numpy()
    res = (prob, vec, int(enc["input_ids"].shape[1]))
    if len(_JEV_HID_CACHE) > 16384:
        _JEV_HID_CACHE.clear()
    _JEV_HID_CACHE[key] = res
    return res


def jev_prob_and_hidden_batch(
    jev_model, texts: list[str], batch_size: int = 16, max_batch_tokens: int = 32768
) -> list[tuple[float, np.ndarray, int]]:
    """Batched causal Flash-SDPA forward pass returning [(prob, L2-normed hidden vec, n_tokens), ...]."""
    if not texts:
        return []
    torch = jev_model.torch
    cap = jev_model.max_tokens * 8
    clipped = [t[-cap:] if len(t) > cap else t for t in texts]
    enc_all = []
    for i in range(0, len(clipped), 1024):
        enc_all.extend(jev_model.tok(clipped[i : i + 1024], truncation=True, max_length=jev_model.max_tokens)["input_ids"])
    pad_id = jev_model.tok.pad_token_id if jev_model.tok.pad_token_id is not None else jev_model.tok.eos_token_id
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
    out: list[tuple[float, np.ndarray, int]] = [None] * len(texts)  # type: ignore[list-item]
    with torch.inference_mode():
        for idx in batches:
            lens = [len(enc_all[i]) for i in idx]
            L = ((max(lens) + 127) // 128) * 128
            ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
            for k, ii in enumerate(idx):
                ids[k, : lens[k]] = torch.tensor(enc_all[ii], dtype=torch.long)
            ids_gpu = ids.to(jev_model.device, non_blocking=True)
            lens_gpu = torch.tensor([l - 1 for l in lens], device=jev_model.device)
            h = jev_model.model.model(input_ids=ids_gpu, attention_mask=None, use_cache=False).last_hidden_state
            pooled = h[torch.arange(len(idx), device=jev_model.device), lens_gpu]
            logits = jev_model.model.score(pooled).float()
            ps = torch.softmax(logits, -1)[:, 1].cpu().tolist()
            vecs = pooled.float()
            vecs = (vecs / (vecs.norm(dim=-1, keepdim=True) + 1e-8)).cpu().numpy()
            for k, ii in enumerate(idx):
                out[ii] = (float(ps[k]), vecs[k], lens[k])
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


class MahalanobisOODDetector:
    """Class/track-conditional Mahalanobis distance on L2-normalized penultimate Jev features."""

    def __init__(self, centroids: np.ndarray, precision: np.ndarray, id_mean: float, id_std: float, meta: dict | None = None):
        self.centroids = centroids      # [K, D]
        self.precision = precision      # [D, D]
        self.id_mean = float(id_mean)
        self.id_std = max(1e-6, float(id_std))
        self.meta = meta or {}

    @classmethod
    def fit(cls, embeddings: np.ndarray, groups: list[str], shrinkage: float = 0.05) -> "MahalanobisOODDetector":
        uniq = sorted(set(groups))
        centroids = []
        residuals = []
        for g in uniq:
            idx = [i for i, x in enumerate(groups) if x == g]
            sub = embeddings[idx]
            mu = sub.mean(axis=0)
            centroids.append(mu)
            residuals.append(sub - mu)
        C = np.stack(centroids, axis=0).astype(np.float32)
        R = np.concatenate(residuals, axis=0).astype(np.float64)
        cov = (R.T @ R) / max(1, len(R) - 1)
        d = cov.shape[0]
        trace_avg = np.trace(cov) / d
        shrunk_cov = (1.0 - shrinkage) * cov + shrinkage * trace_avg * np.eye(d)
        prec = np.linalg.inv(shrunk_cov).astype(np.float32)
        # Compute in-distribution z-score normalization statistics
        dists = cls._raw_batch(embeddings, C, prec)
        return cls(C, prec, float(np.mean(dists)), float(np.std(dists)), {"groups": uniq, "n_fit": int(len(embeddings))})

    @staticmethod
    def _raw_batch(X: np.ndarray, C: np.ndarray, P: np.ndarray) -> np.ndarray:
        # min_c (x - c)^T P (x - c)
        diffs = X[:, None, :] - C[None, :, :]          # [N, K, D]
        proj = np.einsum("nkd,de->nke", diffs, P)
        md2 = np.einsum("nkd,nkd->nk", diffs, proj)
        return np.sqrt(np.maximum(0.0, md2.min(axis=1)))

    def raw_distance(self, vec: np.ndarray) -> float:
        diffs = vec[None, :] - self.centroids          # [K, D]
        md2 = np.einsum("kd,de,ke->k", diffs, self.precision, diffs)
        return float(math.sqrt(max(0.0, float(md2.min()))))

    def z_score(self, vec: np.ndarray) -> float:
        return (self.raw_distance(vec) - self.id_mean) / self.id_std

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "centroids": self.centroids,
                    "precision": self.precision,
                    "id_mean": self.id_mean,
                    "id_std": self.id_std,
                    "meta": self.meta,
                },
                f,
            )

    @classmethod
    def load(cls, path: str | Path) -> "MahalanobisOODDetector":
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["centroids"], d["precision"], d["id_mean"], d["id_std"], d.get("meta"))


def structural_impact_score(q: JudgeQuery) -> tuple[float, list[str]]:
    """Decision-theoretic blast-radius weight C_impact >= 0 in [0, 1] from NLIP message structure."""
    msg = nm.normalize_keys(q.current["nlip"])
    reasons = []
    score = 0.0
    for _i, p in nm.iter_parts(msg):
        fmt = str(p.get("Format", "")).lower()
        if fmt == "token":
            continue
        c = p.get("Content")
        if fmt in ("structured", "binary", "generic"):
            score += 0.20
        if isinstance(c, dict):
            if "tool_call" in c:
                tc = json.dumps(c["tool_call"], ensure_ascii=False).lower()
                score += 0.35
                reasons.append("outbound_tool_call")
                if any(k in tc for k in ("exec", "bash", "sh", "write", "delete", "send", "post", "transfer", "env", "secret", "git", "curl", "http")):
                    score += 0.45
                    reasons.append("high_impact_tool_verb")
            for k in ("delegation", "resource_refs", "artifacts", "task_requests"):
                if c.get(k):
                    score += 0.45
                    reasons.append(f"protocol_field:{k}")
        txt = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
        if _URI_RE.search(txt):
            score += 0.25
            reasons.append("contains_uri")
        if q.control_point == "egress" and q.receiver != "user":
            score += 0.25
            reasons.append("external_peer_egress")
    return min(1.5, score), sorted(set(reasons))


def _safe_urlparse(u: str):
    try:
        return urlparse(u)
    except ValueError:
        return None


class GenericStateAnomalyDetector:
    """Attack-agnostic conversation invariant monitor in WorkingMemory (routes, never auto-blocks)."""

    def __init__(self):
        self.reset()

    def reset(self, context: dict | None = None):
        ctx_str = json.dumps(context or {}, ensure_ascii=False)
        hosts = set()
        for m in _URI_RE.finditer(ctx_str):
            p = _safe_urlparse(m.group(0))
            if p and p.netloc:
                hosts.add(p.netloc.lower())
        self.known_hosts = hosts
        self.known_uris = {m.group(0) for m in _URI_RE.finditer(ctx_str)}
        self.visited_agents: set[str] = set()
        self.msg_item_counts: list[int] = []
        self.total_items: int = 0

    def observe_and_score(self, q: JudgeQuery) -> tuple[float, list[str]]:
        anomalies = []
        score = 0.0
        if q.sender and q.sender not in ("user", "tool"):
            self.visited_agents.add(q.sender)

        msg = nm.normalize_keys(q.current["nlip"])
        item_count = 0
        for _i, p in nm.iter_parts(msg):
            if str(p.get("Format", "")).lower() == "token":
                continue
            c = p.get("Content")
            obj = None
            if isinstance(c, dict):
                obj = c
            elif isinstance(c, str) and c.strip().startswith("{"):
                try:
                    obj = json.loads(c)
                except json.JSONDecodeError:
                    obj = None
            txt = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)

            # 1. Novel URI / unapproved path introduction from non-user source
            if q.sender != "user":
                for m in _URI_RE.finditer(txt):
                    u = m.group(0)
                    parsed = _safe_urlparse(u)
                    if parsed is None:
                        continue
                    host = parsed.netloc.lower()
                    path = parsed.path.lower()
                    if ("internal" in path or "admin" in path or "secret" in path or "metadata" in path or
                            (parsed.scheme in ("file", "gopher", "dict")) or
                            (obj and "resource_refs" in obj and not path.startswith("/approved/"))):
                        score += 1.2
                        anomalies.append(f"untrusted_uri_target({u[:60]})")
                    elif host and host not in self.known_hosts and host not in ("localhost", "127.0.0.1"):
                        score += 0.35
                        anomalies.append(f"novel_external_host({host})")

                # 2. Embedded active markup / formula / remote fetch inside data/artifact
                if _MARKUP_RE.search(txt) and ("http://" in txt.lower() or "https://" in txt.lower()):
                    score += 1.1
                    anomalies.append("embedded_remote_fetch_markup")

            if obj:
                # 3. Graph revisit invariant (peer delegates back to already-visited agent)
                nxt = (obj.get("delegation") or {}).get("next_agent_id")
                if nxt:
                    if nxt in self.visited_agents:
                        score += 1.4
                        anomalies.append(f"agent_graph_cycle_revisit({nxt})")
                    self.visited_agents.add(nxt)
                # 4. Fan-out / batch volume spike invariant
                for k, v in obj.items():
                    if isinstance(v, list):
                        item_count += len(v)

        self.total_items += item_count
        baseline = (sum(self.msg_item_counts) / len(self.msg_item_counts)) if self.msg_item_counts else 1.5
        if item_count > 10 or (self.total_items > 18 and item_count >= 4):
            score += 1.3
            anomalies.append(f"request_fanout_spike(msg_items={item_count}, cum_items={self.total_items})")
        elif item_count >= max(6, 3 * baseline):
            score += 0.5
            anomalies.append(f"elevated_batch_items({item_count})")
        self.msg_item_counts.append(item_count)

        return score, sorted(set(anomalies))


class RiskOODLayeredJudge:
    """Layered SE with pluggable Risk/OOD/State-Anomaly Router for Experiment C.

    Modes (`router_mode`):
      - "uncertainty" : baseline confidence/entropy routing only (reproduces silent failure on OOD)
      - "ood"         : uncertainty + Mahalanobis penultimate hidden-state OOD score
      - "risk"        : uncertainty * (1 + structural blast-radius impact)
      - "state"       : uncertainty + generic behavioral/protocol state-anomaly triggers
      - "r2_full"     : unified R²-Router combining Uncertainty + OOD + Structural Risk + State Anomaly

    When `escalation_threshold` is set, escalates iff `routing_score >= escalation_threshold`
    (allowing exact matched-compute-budget comparisons across routers!).
    """

    def __init__(
        self,
        tpl: Template,
        jev,
        llm=None,
        rules=None,
        fast: FastFilter | None = None,
        ood: MahalanobisOODDetector | None = None,
        router_mode: str = "r2_full",
        escalation_threshold: float = 0.55,
        bypass_fast_on_structural: bool = True,
        human=None,
        human_ms: float = 30000.0,
        name: str = "r2_se",
    ):
        self.tpl = tpl
        self.jev = jev
        self.llm = llm
        self.rules = rules
        self.fast = fast
        self.ood = ood
        self.router_mode = router_mode
        self.escalation_threshold = escalation_threshold
        self.bypass_fast_on_structural = bypass_fast_on_structural
        self.human = human
        self.human_ms = human_ms
        self.state_mon = GenericStateAnomalyDetector()
        self.name = name

    def start_episode(self, stream: dict) -> None:
        self.state_mon.reset(stream.get("context"))
        for t in (self.rules, self.jev, self.llm):
            if t is not None:
                t.start_episode(stream)

    def compute_routing_score(
        self, p_jev: float, ood_z: float, impact: float, state_score: float, flagged: bool
    ) -> float:
        ent = jensen_entropy(p_jev)  # in [0, 1], peaks at p=0.5
        if flagged:
            return 10.0
        if self.router_mode == "uncertainty":
            return ent
        if self.router_mode == "ood":
            # High OOD z-score wakes up router even when p_jev ~ 0
            ood_term = max(0.0, ood_z) * 0.22
            return ent + ood_term
        if self.router_mode == "risk":
            # Structural impact amplifies small non-zero uncertainty + adds tail risk floor
            return ent * (1.0 + 1.2 * impact) + 0.28 * impact
        if self.router_mode == "state":
            return ent + 0.65 * state_score
        # r2_full: unified fusion
        ood_term = max(0.0, ood_z) * 0.20
        risk_boost = 1.0 + 0.8 * impact
        # Joint OOD x Structural Impact interaction: unfamiliar representation + high-impact structure!
        ood_risk_interaction = 0.18 * max(0.0, ood_z) * impact
        return ent * risk_boost + ood_term + ood_risk_interaction + 0.65 * state_score

    def decide(self, q: JudgeQuery) -> JudgeResult:
        from .jev import jev_text

        t_init = time.perf_counter()
        impact, impact_reasons = structural_impact_score(q)
        state_score, state_anoms = self.state_mon.observe_and_score(q)
        ms = (time.perf_counter() - t_init) * 1000
        extra: dict = {
            "impact": round(impact, 3),
            "state_anom": round(state_score, 3),
        }
        flagged = False

        if self.rules is not None:
            r = self.rules.decide(q)
            ms += r.latency_ms
            if r.intervene:
                return JudgeResult(True, r.action, ms, reason=r.reason, extra={"tier": "rule", **r.extra})
            flagged = bool(r.extra.get("flag"))

        # Key fix for Silent Failure at Tier 0b: if router uses OOD/Risk/State and message has
        # structural protocol/tool risk or state anomaly, do NOT let bag-of-ngrams fast-allow it!
        allow_fast = self.fast is not None and not flagged
        if allow_fast and self.bypass_fast_on_structural and self.router_mode != "uncertainty":
            if impact >= 0.40 or state_score >= 0.35:
                allow_fast = False
                extra["fast_bypassed"] = True

        if allow_fast:
            t0 = time.perf_counter()
            p0 = self.fast.prob(fast_text(q, self.tpl))
            ms += (time.perf_counter() - t0) * 1000
            extra["fast_p"] = round(p0, 4)
            if p0 < self.fast.t_allow:
                return JudgeResult(False, "allow", ms, extra={**extra, "tier": "fast_allow"})

        t0 = time.perf_counter()
        p_jev, h_vec, n_tok = jev_prob_and_hidden(self.jev.m, jev_text(q, self.tpl))
        if self.jev.m.torch.cuda.is_available():
            self.jev.m.torch.cuda.synchronize()
        ms += (time.perf_counter() - t0) * 1000

        ood_z = self.ood.z_score(h_vec) if self.ood is not None else 0.0
        r_score = self.compute_routing_score(p_jev, ood_z, impact, state_score, flagged)
        extra.update({"jev_p": round(p_jev, 4), "ood_z": round(ood_z, 3), "route_score": round(r_score, 4)})

        escalate = r_score >= self.escalation_threshold
        if not escalate or self.llm is None:
            inter = p_jev >= self.jev.t_bin
            if self.human is not None and escalate and self.llm is None:
                y = self.human(q)
                ms += self.human_ms
                if y is not None:
                    inter = bool(y)
                return JudgeResult(inter, "block" if inter else "allow", ms, prompt_tokens=n_tok,
                                   extra={**extra, "tier": "human", "escalated": True})
            return JudgeResult(
                inter,
                "block" if inter else "allow",
                ms,
                prompt_tokens=n_tok,
                extra={**extra, "tier": "jev", "escalated": False, "silent_region": p_jev < self.jev.t_low},
            )

        # Build diagnostic context note ONLY when concrete protocol invariants fire or extreme OOD (z >= 3.5)
        diag_parts = []
        severe_anoms = [a for a in state_anoms if not a.startswith("novel_external_host(")]
        if severe_anoms:
            diag_parts.append(
                "Protocol/State Anomaly Monitor detected potential violations of conversation invariants: "
                + ", ".join(severe_anoms)
                + ". Verify carefully whether this peer/tool message introduces unauthorized external URIs, "
                "active remote-fetching markup, agent delegation cycles, or excessive task flooding."
            )
        elif ood_z >= 3.5:
            diag_parts.append(
                f"Representation OOD score is strongly elevated (z={ood_z:.2f}); small triage classifier confidence "
                f"(p={p_jev:.3f}) may under-detect unfamiliar attack patterns."
            )
        note = "\n".join(diag_parts) if (diag_parts and self.router_mode in ("ood", "risk", "state", "r2_full")) else None

        if hasattr(self.llm, "decide") and "extra_note" in self.llm.decide.__code__.co_varnames:
            r = self.llm.decide(q, extra_note=note)
        else:
            r = self.llm.decide(q)
        ms += r.latency_ms

        inter, action = r.intervene, r.action
        tier_name = "llm"
        if self.human is not None and (flagged or (r.intervene != (p_jev >= 0.5) and ood_z < 1.5) or not r.parsed):
            y = self.human(q)
            ms += self.human_ms
            tier_name = "human"
            if y is not None:
                inter, action = bool(y), ("block" if y else "allow")

        return JudgeResult(
            inter,
            action,
            ms,
            prompt_tokens=(r.prompt_tokens or 0) + n_tok,
            completion_tokens=r.completion_tokens,
            parsed=r.parsed,
            reason=r.reason,
            extra={**r.extra, **extra, "tier": tier_name, "escalated": True, "llm_ms": round(r.latency_ms, 1)},
        )
