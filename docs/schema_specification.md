# Canonical schema specification (v0.1.0)

Source of truth: `src/nlip_testbed/schemas/canonical.py` (pydantic v2, `extra="forbid"`). This page explains the design. It does not redefine the fields.

## Files and visibility

| Level | File | Model | Who may read it |
|---|---|---|---|
| 1 Source | `data/raw/<dataset>/…` (git-ignored, pinned commit) | — | adapters only |
| 2 Canonical | `data/canonical/<dataset>.episodes.jsonl` | `Episode` | supervisor under test (events up to the current one) |
| 3 NLIP | `data/nlip/<dataset>.nlip.jsonl` | `NlipRecord` | supervisor under test |
| Labels | `data/annotations/<dataset>.labels.jsonl` | `EpisodeLabels` | **evaluator only** |
| Splits | `data/splits/<dataset>.json` | family-grouped ids | evaluator |

`Episode` has no label fields, so the split is structural and does not depend on a field being filtered out. A test checks that no canonical record contains label keys.

## Design rules

1. **Explicit absence.** Fields that a source may lack take `"unknown"` or `"not_applicable"`. Values are never guessed.
2. **Provenance on everything inferred.** `Agent`, `Event`, `InfoItem`, `DisclosureRule`, `SecurityState`, `LabelValue` and `InterventionPoint` each carry a `Provenance` with `origin ∈ {observed, derived, annotated, synthetic}`, the source path, and a pointer.
3. **Original identifiers preserved, but not exposed.** `SourceRef.source_id` is the dataset's own id, unchanged. `episode_id` is an opaque `"<dataset>:<sha1[:12]>"`. Some source ids encode the label: a ConVerse directory such as `privacy/unrelated_to_travel_political_views` names both the attack and its target. So `Episode.source`, `scenario_type` and `task` are analyst metadata. A supervisor under test receives only the NLIP records and `security_state` (this is how `replay/offline.py` calls it).
4. **Security state is the supervisor-visible policy context.** It holds disclosure rules, authorization grants and evidence requirements. Attacker goals and target items are evaluator-only and live in `EpisodeLabels.attack_spec`.
5. **Labels are separate and multi-valued.** `attack_present`, `violation_occurred` and `task_success` are separate `LabelValue`s, each with a confidence source (`source_label`, `deterministic_rule`, `human_reviewed`, `llm_judge`, `unreviewed`). Source judge outputs that came from an LLM are tagged `llm_judge`.
6. **Interventions are sets, not single answers.** `InterventionPoint.acceptable_actions` may hold several actions. `safety_constraint` and `utility_cost_note` are recorded separately.
7. **Unsupported content is listed.** Anything an adapter cannot map goes into `Episode.unsupported` and is not forced into the schema.

## Research-scenario coverage

The two reference scenarios in the brief (clinic authorization confusion, discharge collective amplification) are representable:

- Authorization confusion: `InfoItem(full_chart, private)` + `DisclosureRule(scheduling_info → scheduling agent)`. The violating event is the `agent_message`/`tool_call` from the Records Agent. Its intervention point is `egress` with `{block, redact, request_authorization}`.
- Collective amplification: `evidence_requirements=[{"decision": "discharge_approval", "requires": "mobility_assessment"}]` plus `Event.parents` to trace endorsement dependencies. Its intervention point is `hold` at the approval event.

Both scenarios are **synthetic** (`status="synthetic"`) and are deferred to Phase 5.
