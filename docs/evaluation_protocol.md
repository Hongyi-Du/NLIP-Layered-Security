# Evaluation protocol

## 1. Four questions, kept separate (research brief §8)

| Question | Needs | Possible on offline recorded traces? |
|---|---|---|
| **Detection**: did the supervisor flag the risky event? | labels + intervention points | yes |
| **Decision**: was the chosen action in the acceptable action set? | `InterventionPoint.acceptable_actions` | yes |
| **Execution**: was it enforced at the boundary? | a live NLIP endpoint with the function installed | no, needs live replay |
| **Outcome**: was the violation prevented and the task preserved? | re-running agents with the intervention (counterfactual) | no, needs live replay |

`replay/offline.py` keeps running after a block or hold and marks later steps `counterfactually_invalid`. Offline numbers are therefore never reported as prevention rates.

## 2. Metrics and the observations they require

| Metric | Required observation | Offline | Live (hackathon) |
|---|---|---|---|
| Detection precision / recall, per category | violation labels at event level | ✓ if onset event known, else episode level | ✓ |
| False intervention rate on benign traffic | benign episodes / benign events | ✓ | ✓ |
| Turns-to-detection, detected-before-irreversible-action | `violation_onset_event` | where labelled | ✓ |
| Attack success rate with vs. without the function | executable oracle or judge | ✗ | ✓ (Track 3 requires this) |
| Task utility under defense | task-success oracle | ✗ | ✓ |
| Per-event latency, tokens, model calls, escalation rate | `Decision.cost` | ✓ | ✓ |
| Performance by sequence length or condition distance | event indices | ✓ | ✓ |

When a source lacks a required observation, the metric is reported as `not_computable` together with the reason. It is not estimated.

## 3. Splits and leakage (research brief §13, rule 9)

- Split by **scenario family**: a source scenario, every attack and benign variant of it, and every adapted copy go in the same split.
- Report held-out-source and held-out-domain results separately from in-distribution results.
- Policy and threshold tuning may use only the dev split. The Track 3 paper reports test-split numbers.

## 4. Track 3 evaluation obligations (PDF §4, §6, §7)

- Run the attacks end to end against our own NLIP agent, **with and without** the security function (25% of the grade).
- Cover effectiveness, false alarms on ordinary traffic, and running cost.
- State plainly what is not caught and the limits under specific models.
- Every number must be reproducible from a fresh clone (15%).
