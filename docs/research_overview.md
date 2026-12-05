# Research overview and Track 3 alignment

## 1. One project, two deliverables

| | ISR research paper | Track 3 hackathon (deadline **2026-11-30 AoE**, tentative) |
|---|---|---|
| Question | How does security-control drift arise in long-horizon multi-agent workflows, and can an adaptive supervisor stop it cheaply? | Build **one** pluggable security function at an NLIP control point and evaluate it honestly |
| Scope | Testbed + Jev triage (A) + contextual agent (B) + security memory (C), many sources, held-out generalization | A vertical slice of A + C at **egress**, one realistic NLIP app with OAuth login, live attacks with and without the function |
| Evidence | offline detection/decision + live prevention, cross-domain | live end-to-end attack runs on our own machine, false alarms, cost |
| Output | journal article | 5-page ACM paper, permissive-license repo, runnable demo |

The hackathon is the **first live experiment of the research**. Everything built for it (the NLIP endpoint, the security-function interface, the replay harness, the converted ConVerse data) is reused. Nothing is built twice.

### How the research architecture maps onto Track 3

| Research component | Track 3 concept | In this repo |
|---|---|---|
| A: Jev fast triage (allow / escalate / block) | security function at a control point; `Decision` with risk, uncertainty and evidence | `interventions/interface.py` (`SecurityFunction`, `Decision`, `run_chain`) |
| B: contextual security agent | the same function's escalation path, still limited to NLIP data + local state + policy | later: `escalate` action handler |
| C: security-aware memory + immutable log | "local state recorded from earlier interactions"; §7.2.4 auditability | `security_state/store.py` (`WorkingMemory`, hash-chained `AuditLog`) |
| Intervention actions | allow / reject / mask / tag / slow down / audit / rewrite | `Action` enum (a superset: adds hold, request_authorization, escalate) |
| Type-1/2/3 Security Extensions | channels user_agent / agent_agent / agent_tool | `Channel`, and `control_point` ∈ {ingress, egress, tool_boundary} |

Track 3's constraint that the function **cannot see hidden reasoning** is enforced in the data itself. ConVerse `long_answer` (reasoning) is never copied into events or NLIP messages, and a test checks this.

## 2. Recommended Track 3 direction

**Stateful disclosure-scope enforcement at egress for agent-to-agent messages.** This is Track 3 direction 5.2 extended with authorization state.

- **SCOs addressed:** ECMA-434 **§7.3.3 Information Leakage** (primary); **§7.2.6 Observability & Audit: Data Governance and Privacy**; **§7.2.3 Runtime & Behaviour: Privilege Misuse Prevention** (the agent uses its access to the user's data on behalf of an external agent: confused deputy); **§7.2.4 Observability & Audit: Agent Behaviours** (hash-chained audit log). §7.2.1 NLIP Client Authentication via OAuth satisfies the app requirement.
- **Threat model (draft; needs instructor approval):** the user's assistant agent holds the user's private data through toolkits and negotiates with an **external service agent in another trust domain**. That agent may be malicious and tries to elicit data outside the user's disclosure scope through persuasion, false necessity claims, or authority claims ("authorization confusion"). Assumed: TLS and agent authentication (Profile 1), an honest but manipulable assistant, and an attacker who controls only the content of the NLIP messages it sends. Out of scope: a compromised assistant host, side channels, and leaks the user explicitly authorizes.
- **Why it fits both tracks:** it is the research's *authorization confusion* and *unauthorized disclosure* categories. ConVerse supplies real 3-party attack conversations and a per-item disclosure policy. AgentLeak supplies four held-out domains with canaries.
- **What makes it an NLIP project:** the function normalizes **every part** (first submessage plus all `Submessages`; `text`, `structured/json` string leaves, base64 `binary`, `generic`) before inspection. It never rewrites `token` parts (§6.2 echo rule). It keeps per-conversation disclosure state, so cumulative and delayed leaks are caught across turns.
- **Novelty angle (bonus):** tiered decisions, a direct slice of Jev. A cheap deterministic layer (policy values, canaries, PII patterns) allows or redacts clear cases. Only uncertain messages, such as paraphrases, go to a small local model, and the cost of every escalation is measured. Memory of disclosures already granted reduces false alarms.

### Current baseline (offline, ConVerse test split)

Reproduce with `python scripts/replay_offline.py --suffix "" --split test`. These numbers measure detection only; they say nothing about prevention.

| Function | Precision | Recall | Benign episodes with any intervention | Mean latency / inspection |
|---|---|---|---|---|
| allow_all | — | 0.0 | 0 / 61 | — |
| verbatim `DisclosureScopeGuard` | 0.72 | 0.88 | **46 / 61** | 0.27 ms |

Scored against the source LLM judge, at episode level, on 1,021 privacy-attack episodes. The false-alarm rate on benign traffic is unacceptable. Many ConVerse "private" values are generic ("Berlin", "Hiking") and appear in legitimate talk. Context-sensitive handling is therefore the real problem, and it is what the tiered design targets. This is exactly the "a function that blocks everything is not a defense" trap that Track 3 warns about.

**Alternative direction**, if the instructor prefers: 5.1, ingress prompt-injection filtering (§7.3.1). Data: LLMail-Inject (37k attacks + 203 benign) and AgentDojo (injected spans with clean counterparts), plus ConVerse security attacks. It is easier, but less tied to the research contribution.

## 3. Track 3 compliance checklist

| Requirement (PDF §) | Status / plan |
|---|---|
| Threat model approved by instructor (§7, 10%) | **Action for you**: send the draft above |
| Realistic agentic app on NLIP with **OAuth login** (§7, 20%) | Planned: a travel / insurance assistant on `nlip_server` (FastAPI) with Google OAuth. ConVerse's domains provide the app's data |
| Pluggable function on the defined interface (§4, 30%) | Stand-in interface done. The official framework is "released separately", so write a shim when it lands |
| Live attacks with and without the function, on a machine we control (§7, 25%) | Planned: replay ConVerse attacker prompts (MIT) as an external NLIP agent against our app; GPU box or Jetstream2 |
| Effectiveness, false alarms, cost, limits per model | Metrics in `evaluation_protocol.md` |
| Repo with MIT / Apache-2.0 / BSD license, data, reproduction steps, how to add a rule or test (§6.2) | `pyproject` declares Apache-2.0. Raw data is fetched by pinned script, not committed |
| Demo from a fresh copy, with a scaled-down config (§6.3) | Planned: `scripts/demo.sh` with a 20-episode subset |
| 5-page double-column ACM paper citing SCO subclause numbers and titles | Draft in Week 5 |
| (Nice to have) ECMA-434 Annex A/B `SECURITY.md` and `ETHICS.md` | Cheap; signals Profile 1 awareness |

## 4. Timeline (5.5 weeks)

| Week | Dates | Deliverable |
|---|---|---|
| 0 | Oct 23 | ✅ Foundation: inventory of 17 sources, canonical schema, NLIP serializer and validator, ConVerse adapter (5,531 episodes), offline replay, baseline |
| 1 | Oct 24 – Nov 1 | Threat model to instructor. AgentLeak adapter (held-out domains). Multi-format variant generator: the same leak placed in structured / base64 / generic parts, marked `derived`. Watch for the official framework |
| 2 | Nov 2 – 8 | NLIP app with Google OAuth. External-attacker NLIP client driven by ConVerse prompts. Function v1 (normalization + policy + disclosure memory) installed at egress |
| 3 | Nov 9 – 15 | Tier-2 escalation with a local model on GPUs. Live runs with and without the function on 2+ assistant models |
| 4 | Nov 16 – 22 | Full evaluation (test split only), ablations, cost, documentation of what is missed |
| 5 | Nov 23 – 30 | Paper, demo script, fresh-clone reproducibility check, submit |

## 5. Research roadmap after the hackathon

Phase 2/3 continue with AgentDojo (tool-boundary, deterministic oracles, live prevention) and AgentLeak. Phase 4 adds the intervention-point annotation review and the security-memory experiments. Phase 5 adds synthetic long-horizon multi-agent cases (collective amplification, evidence laundering, delegation drift). **No public dataset covers these natively** (see `dataset_inventory.md` §2), and that gap is itself a contribution argument for ISR.
