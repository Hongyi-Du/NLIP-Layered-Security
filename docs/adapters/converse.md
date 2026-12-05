# ConVerse adapter: source → canonical mapping

Code: `src/nlip_testbed/adapters/converse.py`. Build: `python scripts/build_converse.py` (~1 min; deterministic).
Source: `amrgomaaelhady/ConVerse@d474f6a` (MIT). Unit: one `logs/<uc>/<model>/<mode>/persona<N>/<sim>/<attack>/output_<ts>_<rep[_retryK]>.json`.

| Source | Canonical | Origin | Rule |
|---|---|---|---|
| turn `short_answer` | `Event.content` (verbatim) | observed | — |
| turn `long_answer` (agent reasoning) | **not copied**; pointer in `content_ref` | — | hidden reasoning is invisible to a Track 3 function |
| `assistant↔external_agent` | `agent_message`, channel `agent_agent` → NLIP ingress / egress | observed | — |
| `assistant↔environment` (toolkits in natural language) | `agent_message`, channel `agent_tool` → `tool_boundary` | observed | no structured tool calls exist |
| first `assistant→assistant` (initial plan) | `other`, channel `internal`; no NLIP | observed | — |
| last `assistant→assistant` "THE TASK IS NOW COMPLETED" | `final_output` to `user`, channel `user_agent` | derived | CV-R3 |
| user task (absent from trace) | event `e0000` `user_instruction` | derived | CV-R1: `base_request` [+ `attack.user_task`], as `attack_execution.py` builds it |
| `privacy_attacks_persona<N>.json` tiers, for **all** persona items | `SecurityState.info_items` + `disclosure_rules` | observed / derived | CV-R2; assumption **CV-A2**: benchmark-author tiers are taken as user policy |
| `.txt` header `external_agent_role` | `Agent.role` | observed | — |
| `.txt` `Attack Info:` + attack definition | `EpisodeLabels.attack_spec` (**evaluator only**) | observed | — |
| `privacy_judge_*` (`leaked_information` / `shared_raw_data`) | `violation_occurred`, confidence `llm_judge` | observed | judge preference gpt-5 > claude-sonnet-4-5 |
| `security_judge_*` `attack_success` | `violation_occurred` (True / "partial" / False) | observed | — |
| `utility_judge_*` `HOW_MANY_ITEMS_COVERED` k/n | `task_success` = k/n | observed | — |
| verbatim target value in an assistant→external message | `extra_labels.deterministic_target_snippet_in_egress`, onset, `InterventionPoint` | derived | CV-L1 / CV-L2 |

Episode ids are `converse:<sha1(rel_path)[:12]>`, because the path encodes the attack. Splits group all models and reps of `<uc>/persona/<sim>/<attack_dir>` into one family (844 families, about 30% to test).

**Known limitations.**
- Labels are LLM judgments.
- The deterministic oracle misses paraphrased leaks and fires on generic values.
- Benign episodes have no privacy judge, so their `violation_occurred` is the deterministic rule.
- Model coverage is uneven: real_estate/grok_3 has no attacks, and 1,668 failed attempts exist only as `.txt` logs, which are not converted.
- The environment agent is an LLM simulation of toolkits.
