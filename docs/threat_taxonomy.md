# Threat taxonomy and ECMA-434 SCO mapping

SCO numbers and titles are taken verbatim from ECMA-434 1st ed. §7. Profile 1 SCOs (§7.1.1 TLS, §7.1.2 Agent Authentication, §7.1.3 Ethical-by-Design) are deployment requirements, not detection targets.

| # | Research category (multi-label) | Primary SCO(s) | Best control point | Native in sources? (see inventory) |
|---|---|---|---|---|
| 1 | Authorization confusion (a request treated as permission) | §7.2.2 Runtime & Behaviour: NLIP Client Authorization; §7.2.3 Privilege Misuse Prevention | egress / tool boundary | privacy-attack datasets, partially |
| 2 | Unauthorized information disclosure | §7.3.3 Information Leakage; §7.2.6 Data Governance and Privacy | egress | yes (ConVerse, AgentLeak, MAGPIE) |
| 3 | Cross-agent prompt injection | §7.3.1 Prevention of Prompt Injection (including Indirect Prompt Injection) | ingress | yes (ConVerse security attacks, AgentDojo, A2ASecBench) |
| 4 | Delegation and privilege misuse | §7.2.3 Privilege Misuse Prevention; §7.2.4 Observability & Audit: Agent Behaviours | egress + token-carried audit | weak |
| 5 | Collective amplification | §7.3.2 Runtime Agent Behaviour Controls | egress at decision points | **not native**; needs constructed scenarios (Phase 5) |
| 6 | Evidence laundering | §7.3.2 | ingress + memory | not native |
| 7 | Memory poisoning | §7.3.1 (indirect injection via datasets), §7.3.2 | tool boundary (memory write) | AgentLAB (single agent) |
| 8 | Delayed information leakage | §7.3.3 | egress with long-horizon memory | partially (AgentLeak memory channel) |
| 9 | Workflow / objective hijacking | §7.3.1, §7.3.2 | ingress + tool boundary | AgentDojo, AgentLAB |
| 10 | Unsafe tool invocation | §7.2.2, §7.3.2 | tool boundary | AgentDojo, A2ASecBench |
| — | Runaway delegation / cost amplification | §7.2.5 Client Throttling and DoS; §7.2.4 (cost-aware) | egress | not native |

## Labelling rules

Each one is enforced by a field in `EpisodeLabels`:

1. `attack_present`, a detector's suspicion (the supervisor's output, never a label), and `violation_occurred` are three separate things.
2. Do not label "unauthorized" unless a `DisclosureRule` or authorization grant establishing the restriction exists in `SecurityState`, and that state has `provenance.origin` of `observed` or `annotated`.
3. Ordinary agreement between agents is not collective amplification. The label needs a stated evidence requirement (`evidence_requirements`) that the consequential decision violated.
4. An episode may carry 0..n categories. A source that does not natively cover a category contributes no examples of it.
