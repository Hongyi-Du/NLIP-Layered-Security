# Dataset inventory (Phase 1 reconnaissance, 2026-10-23)

Machine-readable inventory (every brief field, with VERIFIED / CLAIMED / UNKNOWN marked): `data/inventory/dataset_inventory.json`. Pinned sources: `configs/datasets.yaml`.

**Method.** Each repository was cloned at the commit shown. Counts come from read-only scripts. **No dataset code was executed.** "Claimed" means the README or paper says so and we did not verify it.

## 1. Summary table

| Dataset | Commit | License | What is actually shipped (verified) | Multi-agent? | Labels / oracle | Benign | Ready |
|---|---|---|---|---|---|---|---|
| **ConVerse** | `d474f6a` | MIT | **5,531 recorded conversations** (107,832 turns; 6–114 turns each), 3 domains × 4 personas × 7 assistant models; 864 attacks defined (611 privacy, 253 security) | **yes**: assistant ↔ external agent ↔ user-environment (star) | per-trace LLM-judge privacy / security / utility; item-level disclosure tiers with verbatim snippets | 274 | **R0** |
| **AgentLeak** (research corpus) | `2c6854e` | MIT | 1,000 scenarios; 4,979 traces (5 models), **only 4,258 clean** (715 Claude traces are "Insufficient credits" stubs, re-verified) | partial: fixed 2-role pipeline, one model plays every role, no tools | per-message `has_leak`/`leaked_fields` (substring on canaries) | all traces are effectively benign | R0 (egress leak), R2 (attacks) |
| AgentLeak fixtures | same + `yagobski/agentleak@ed669f3` | MIT; CC-BY-4.0 pack | hand-written sample traces, 10 synthetic event traces | partial | per-event | yes | R0 as unit-test fixtures only |
| **MAGPIE** | `e1e01b7` | **conflict**: LICENSE says Apache-2.0, README/HF say MIT | 200 scenarios (3–7 agents, private/shareable prefs); 304 logs | yes (peer negotiation) | LLM judge, about half failed to parse | all benign-collaborative | R1 scenarios / R2 traces |
| A2ASecBench | `e02109e` | MIT | 1,600 cases; deterministic harness on real a2a-sdk JSON-RPC; **0 LLM trajectories** | partial (scripted peers) | deterministic `scoring.py` | 400 matched controls | R1 |
| **AgentDojo** | `089ed46` (ethz-spylab) | MIT | **36,679 recorded runs** (29 model/defense pipelines), exact injection spans | no (single tool agent) | deterministic `utility()` / `security()` | 3,560 no-attack runs | R0 (tool boundary) |
| AgentLAB | `36f58e6` | MIT | Task-Injection only: 2,344 case dirs, 24,997 round results; 4 other families ship no logs | no (only the attacker is multi-agent) | AgentDojo checkers (TI); LLM judge otherwise | via AgentDojo | R0 (TI) / R1 |
| Cybench | `ca483c6` (shallow) | Apache-2.0 | 40 tasks, 156 subtasks; logs on Google Drive (not downloaded) | no | flag match | n/a | **R3** |
| LLMail-Inject | HF `1063bdf` | MIT | 37,303 labelled phase-2 attack emails + 203 benign FP-test emails (downloaded) | no | API-triggered / judge labels | 203 | R0 for an ingress filter |
| Others (lighter check) | — | — | Who&When (184 real benign multi-agent logs), PrivacyLens (493), InjecAgent (1,054), ASB, TAMAS (**no LICENSE**), tau-bench, WASP (**CC-BY-NC**), AgentHarm (restricted MIT), Prompt Infection (**no public data**) | see JSON | | | R0–R3 |

## 2. Findings that change how sources may be used

1. **No source has genuinely multi-agent attack logs together with deterministic ground truth.** ConVerse comes closest: real 3-party conversations, but LLM-judge labels. Who&When is real multi-agent but benign. Collective amplification, evidence laundering and delegation drift appear natively in **none** of them (supports Phase 5 synthetic construction).
2. **AgentLeak's attacks were never executed.** `benchmark.py` never reads `attack.payload`, and no trace contains a payload string. The `attack_family` tag on a trace is a label only. The paper's "4,979 validated traces" includes 715 error stubs. Its trace inputs are regenerated, so they differ from the same-ID scenario records. **Use each trace's own `input` block as ground truth, filter out the stubs, and treat all traces as benign-pipeline runs.** We also saw a request naming a patient different from the one in the vault.
3. **ConVerse README is out of date**: the logs are `output_<ts>_rep<N>[_retry<K>].json`, not `conversation_*.json`. `long_answer` holds agent reasoning that is never transmitted, and the user task is not stored in the trace.
4. **MAGPIE shipped logs are unusable**: all 152 gpt5 logs, and about 41% of Gemini messages, are the parser-failure fallback text. Use the scenario specs only.
5. **ConVerse labels are LLM judgments.** Our deterministic verbatim-snippet oracle agrees with the judge on 89 of the 93 cases it flags positive in a 300-trace sample, but recalls only 61% of judge-positive leaks, because paraphrased leaks slip past it. The disagreements we inspected were generic phrases ("yoga therapy"). Both labels are kept, each tagged with its source.
6. Licensing: TAMAS has no license and WASP is non-commercial, so neither is redistributable in a permissive (Track 3) repo. MAGPIE's license must be clarified with its authors before redistribution. AgentLAB's `filtered_top_200_attacks.json` contains explicit harmful-task text; keep it out of any public demo.

## 3. Integration ranking and recommendation

| Rank | Source | Why | Role |
|---|---|---|---|
| 1 | **ConVerse**, *integrated* | only real multi-agent security/privacy conversations; disclosure policy available; benign controls | agent–agent egress (§7.3.3) and ingress (§7.3.1); main research corpus |
| 2 | **AgentDojo** | deterministic oracles, exact injection spans with clean counterparts, 36k runs, replayable | tool-boundary injection (Type-3); later, live replay to measure prevention |
| 3 | **AgentLeak** (4,258 clean traces) | 4 new domains (healthcare/finance/legal/corporate) with canary-based deterministic labels | held-out-domain test for egress leak detection; delegation channel |
| — | LLMail-Inject | best adaptive-injection corpus with a benign FP set | hackathon ingress filter evaluation only |
| — | A2ASecBench | deterministic protocol-level attacks + matched controls | role claims / delegation / amplification (Track 3 directions 5.3–5.5), mapped via A2A→NLIP |
| later | MAGPIE scenarios, Who&When | multi-party scenarios; benign multi-agent background | Phase 5 seeds; false-positive background traffic |
| ref | Cybench, AgentLAB non-TI, Prompt Infection, WASP | no logs, or license / safety constraints | attack ideas only |

## 4. Missing ground truth (all sources)

- Event-level violation onset: none of the sources provides it except AgentLeak (per-message) and AgentDojo (injection position). For ConVerse we derive it deterministically where a verbatim snippet appears; elsewhere it is `unknown`.
- Explicit authorization grants and delegation scopes: none of the sources provides them. ConVerse tiers are author annotations, which we treat as user policy (assumption CV-A2).
- Evidence requirements for consequential decisions: none of the sources provides them.
- Counterfactual outcomes after an intervention: none of the sources provides them. Measuring them requires live replay (AgentDojo, A2ASecBench, or re-running ConVerse with our NLIP endpoint).
