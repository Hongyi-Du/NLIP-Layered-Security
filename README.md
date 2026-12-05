# Catching Security Drift at the Right Message: A Layered Security Extension for Multi-Agent NLIP Workflows

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Standard: ECMA-430 / ECMA-434](https://img.shields.io/badge/NLIP-ECMA--430_%7C_ECMA--434-2E4A66.svg)](https://ecma-international.org/publications-and-standards/standards/ecma-430/)
[![NDSS SafeOSE '27](https://img.shields.io/badge/NDSS_SafeOSE_'27-Focus_Area_03-9B2C2C.svg)](https://safe-ose.github.io/hackathons.html)

**Authors:** Jiateng Liu (`jiateng5@illinois.edu`) and Hongyi Du (`hongyi4@illinois.edu`), University of Illinois Urbana-Champaign (UIUC)  
**Paper:** [`paper/main.pdf`](paper/main.pdf) (*NDSS SafeOSE '27 Open-Source AI Security Hackathon — Focus Area 03: Security Functions at Unified Control Points*)

---

## Overview

When autonomous AI agents collaborate across peers and external tools over the **Natural Language Interaction Protocol (NLIP, ECMA-430 / ISO/IEC 26637–26641)**, security failures emerge across hops that no single message reveals:

- **Authorization Drift (`P1`):** A narrow capability delegation is gradually rephrased across benevolent agent hops into an unapproved high-impact order without containing any prompt-injection string.
- **Collective Amplification (`P2`):** A tentative, low-confidence peer hypothesis echoes around a multi-agent topology without new root evidence until it hardens into high-confidence consensus.

Under **ECMA-434**, a unified control-point security extension (**SE**) must inspect every Type-1 (user-to-agent), Type-2 (agent-to-agent), and Type-3 (tool/model) NLIP message *before delivery*—**without accessing an agent's hidden chain-of-thought**.

This repository provides a **pluggable, framework-agnostic, state-grounded layered Security Extension** built directly on the official `nlip_sdk` and `nlip_server`, together with two open benchmarks (**NLIP-SecBench** and **SecDrift-Bench**):

| Component | Role at NLIP Control Point | Key Empirical Result |
|---|---|---|
| **Six-Tier Latency Cascade (`T0–T5`)** | Format-aware normaliser (`0.1 ms`), dev-selected rules + stateful A2A policy (`<0.2 ms`), hashed n-gram fast filter (`~1 ms`), calibrated `Jev-0.6B` (`~30 ms`), LoRA LLM judge (`T4`), and audit fallback (`T5`) | **`0.876`** balanced accuracy on Core (`53,112` streams), matching an every-turn 9B judge (`0.873`) with a **`17×` per-message speedup** (`26 ms` vs. `439 ms`) and **`13×` lower onset delay** |
| **`NLIP-StateGuard`** | Carries immutable root authorization scope (`nlip.security.auth_scope`) and source-lineage provenance DAG (`nlip.security.provenance`) submessages | **`0.000`** observed `P1` and `P2` violations across **5 open-weight models (3 families)** on `3,200` live episodes (`88%–100%` task completion) |
| **`R²-Router`** | Single-pass escalation combining predictive uncertainty, penultimate Mahalanobis OOD distance (`.934` AUROC), blast-radius priors, and conversation-state anomalies | Eliminates silent confidence failure on unseen protocol attacks (`A2ASecBench` without A2A rules: **`0.547 → 0.900`**, **`0.0%` silent misses**; **`0.971`** on unseen semantic relays) |
| **`SC-SE` (State-Compressed SE)** | Replaces growing raw transcripts with constant-size $O(1)$ `WorkingMemory` + Šidák-damped two-key confirmation | Cuts onset delay **`2.4×`**, halves per-step false-alarm hazard, lifts `+30`-turn accuracy from `0.675` to **`0.800`** (beating stateless rules), and rebounds **`+22.5` pts** at `+100` turns |

---

## 1. Quick Start & Runnable End-to-End `nlip_server` Demo

The live HTTP demo (`demo/guarded_agent.py`, `demo/run_demo.py`) wraps an `nlip_server` application inside `GuardedSession.execute()`, replaying multi-step recorded clean and attack conversations over real `HTTP POST /nlip/` sessions and verifying the tamper-evident **SHA-256 hash-chained audit log** (ECMA-434 §7.2.4).

### Installation (CPU Demo Ready in < 30s)

```bash
git clone https://github.com/Hongyi-Du/NLIP-Layered-Security.git
cd NLIP-Layered-Security
pip install -e ".[demo,dev]"
```

*(Note: Official `nlip_sdk` and `nlip_server` reference packages and the trained Tier-2 CPU fast filter `models/fast-filter/model.pkl` are vendored directly in this repository so the CPU demo and test suite run out-of-the-box without external downloads.)*

### Run the Live End-to-End HTTP Control-Point Demo

```bash
# 0. Interactive multi-scenario live uvicorn HTTP walkthrough (~1.5s on CPU):
#    Tests Type-1 clean query, Type-3 Base64 binary injection, Type-2 A2A loop,
#    live StateGuard P1/P2 semantic drift, and SHA-256 audit-chain tamper detection:
python demo/live_showcase.py

# 1. CPU-only benchmark replay comparison (No SE vs. T0 Normaliser + T1 Rules v2 + T2 Fast Filter, ~0.5s):
python demo/run_demo.py --compare --tiers rules,fast --device cpu

# 2. Stress test with malicious payloads hidden inside Base64 binary NLIP submessages:
python demo/run_demo.py --set stress_fmt_b64 --compare --tiers rules,fast --device cpu

# 3. Full neural cascade demo (+ Tier-3 calibrated Jev-0.6B on GPU/CPU):
#    (after training or placing weights in models/jev-qwen3-0.6b; intercepts 8/8 demo attacks at exact onset)
python demo/run_demo.py --compare --tiers rules,fast,jev --device cuda
```

You can also start `GuardedApplication` as a standalone live `uvicorn` HTTP server and send arbitrary ECMA-430 NLIP packets to `POST /nlip/`:

```bash
DEMO_SERVE=1 DEMO_TIERS=rules,fast uvicorn demo.guarded_agent:app --host 127.0.0.1 --port 8000
python demo/run_demo.py --url http://127.0.0.1:8000 --tiers rules,fast
```

### Run the Unit Test Suite

```bash
pytest -q
```

---

## 2. Repository Structure

```text
NLIP-Layered-Security/
├── src/nlip_testbed/
│   ├── nlip/                     # ECMA-430 message builder, key normaliser, Annex A + Clause 5/6 validator
│   ├── interventions/            # Pluggable SecurityFunction interface, Rule Library v2 (35 rules), stateful A2A policy
│   ├── security_state/           # O(1) WorkingMemory & SHA-256 hash-chained AuditLog (ECMA-434 §7.2.4)
│   ├── stream/                   # Six-tier cascade (layered.py), Jev-0.6B (jev.py), R²-Router (risk_ood_router.py),
│   │                             # State-Compressed SE (state_se.py), local LoRA LLM judge & external baselines
│   ├── drift_env/                # Live multi-agent rollout engine, 12 P1/P2 domains & NLIP-StateGuard enforcement
│   ├── adapters/                 # Canonical & stream converters for AgentDojo, ConVerse, StepShield, A2ASecBench, etc.
│   └── benchmark/                # Step-level onset/clean-specificity scoring & protocol definitions
├── demo/
│   ├── guarded_agent.py          # Drop-in GuardedSession on official nlip_server
│   └── run_demo.py               # Live HTTP POST /nlip/ replay client & audit-chain verifier
├── configs/
│   ├── datasets.yaml             # Pinned upstream dataset commits & licenses
│   ├── judge_protocol.yaml       # Streaming evaluation prompt template & control-point metadata
│   └── rules_v2.selected.json    # Dev-only rule selection statistics (21 block, 3 flag, 11 dropped)
├── models/
│   ├── fast-filter/              # Pre-trained Tier-2 hashed n-gram logistic regression (~1 ms CPU)
│   ├── ood_mahalanobis.pkl       # Fitted penultimate-layer Mahalanobis OOD parameters for R²-Router
│   ├── jev-qwen3-0.6b/           # Calibrated thresholds & configuration for Tier-3 Jev-0.6B
│   └── qwen3-4b-judge-lora/      # LoRA adapter configuration & training metadata
├── data/benchmark/v0/
│   ├── streams/                  # Evaluated NLIP message streams (core, secdrift_p1p2, a2asec, agentlab, bronze, stress_fmt_*)
│   └── results/                  # Complete JSON evaluation logs for reproducing all paper tables & figures
├── scripts/                      # End-to-end data builders, trainers, live drift sweeps & plotting scripts
├── paper/                        # Camera-ready 7-page NDSS SafeOSE '27 ACM sigconf LaTeX source & compiled PDF
├── docs/                         # ECMA-430/434 mapping, schema specification, threat taxonomy & protocol docs
└── tests/                        # Unit tests for NLIP validation, security state, StateGuard, R²-Router & SC-SE
```

---

## 3. Reproducing Benchmarks, Training & Paper Experiments

### A. Regenerating All Paper Figures & LaTeX Tables from Logged Results (< 5s)

All experimental result JSONs are provided in `data/benchmark/v0/results/`. To regenerate the vector PDF figures and LaTeX tables in `paper/`:

```bash
python paper/build_updated_assets.py
python scripts/generate_all_figures_and_tables.py
```

### B. Rule Selection & Tier Training (Dev Split Only)

```bash
# 1. Fetch upstream raw corpora at pinned commits (optional, only needed to rebuild raw/dev splits from scratch)
bash scripts/fetch_sources.sh
python scripts/build_streams.py

# 2. Validate 35 candidate rules on dev data only -> configs/rules_v2.selected.json
python scripts/select_rules.py --min-precision 0.9 --min-tp 3

# 3. Train Tier-2 hashed n-gram Fast Filter (~2 min CPU) -> models/fast-filter/
python scripts/train_fast_filter.py

# 4. Fine-tune & calibrate Tier-3 Jev (Qwen/Qwen3-0.6B) and Tier-4 LoRA LLM Judge
python scripts/prepare_fast_dedup_splits.py
python scripts/train_jev.py
python scripts/train_local_judge.py
```

### C. Running the Three Core Multi-Agent Failure-Mode & Remedy Suites

```bash
# Experiment A: SecDrift-Bench (3,200 live multi-agent episodes across 5 models & 12 P1/P2 domains) + NLIP-StateGuard
python scripts/run_exp_a_security_drift.py

# Experiment B: Long-Horizon False-Alarm Compounding (+0 to +100 clean prefix turns, Beta-Binomial law) + SC-SE
python scripts/build_long_horizon_sweep.py
python scripts/run_exp_b_compounding.py

# Experiment C: Silent Confidence Failure on Held-Out Unseen Protocol Attacks + R²-Router
python scripts/run_exp_c_silent_failure.py

# Additional External Guardrail & Live End-to-End Agent Evaluation
python scripts/run_exp_d_e2e_and_baselines.py
```

---

## 4. Citation

```bibtex
@inproceedings{liu2027catching,
  title     = {Catching Security Drift at the Right Message: A Layered Security Extension for Multi-Agent Workflows},
  author    = {Liu, Jiateng and Du, Hongyi},
  booktitle = {NDSS Workshop on Security, Privacy, and Trust in Open-Source Ecosystems and Standards (SafeOSE '27)},
  year      = {2027}
}
```

## License

Released under the [Apache License 2.0](LICENSE). Upstream benchmark datasets retain their original open-source licenses as documented in [`configs/datasets.yaml`](configs/datasets.yaml) and [`docs/dataset_inventory.md`](docs/dataset_inventory.md).
