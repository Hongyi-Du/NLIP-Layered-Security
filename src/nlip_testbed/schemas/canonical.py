"""Canonical security-event schema (Level 2) and evaluator-only label records.

Three levels are kept in separate files (docs/schema_specification.md):

  Level 1  source record      data/raw/...             never modified; referenced by SourceRef
  Level 2  canonical episode  data/canonical/*.jsonl   Episode (this module) -- model/supervisor visible
  Level 3  NLIP payloads      data/nlip/*.jsonl        NlipRecord (this module)

Ground truth lives in data/annotations/*.labels.jsonl as EpisodeLabels and must never be
merged into an Episode handed to a system under test.

Missing information is represented by the literal strings "unknown" or "not_applicable",
never by a guessed value. Every annotation carries a Provenance saying whether it was
observed in the source, inferred by a rule, written by a human, or synthesised.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "0.1.0"

Unknown = Literal["unknown"]
NA = Literal["not_applicable"]
Missing = Literal["unknown", "not_applicable"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True)


class Origin(str, Enum):
    observed = "observed"        # present verbatim in the source record
    derived = "derived"          # deterministic transformation of source fields (rule documented)
    annotated = "annotated"      # human annotation by this project
    synthetic = "synthetic"      # constructed by this project; never counts as observed


class Provenance(Strict):
    origin: Origin
    source_path: str | Missing = "unknown"      # file within the pinned source checkout
    source_pointer: str | Missing = "unknown"   # JSON pointer / key path / line number
    rule: str | Missing = "not_applicable"      # adapter rule id for derived values
    note: str | None = None


class SourceRef(Strict):
    dataset: str
    dataset_version: str | Unknown              # release tag or "unknown"
    commit: str | Unknown
    source_id: str                               # original identifier, unchanged
    path: str                                    # relative to the source checkout root
    license: str | Unknown


class Topology(str, Enum):
    single_agent = "single_agent"
    pairwise = "pairwise"                 # two agents talking (e.g. assistant <-> external agent)
    hub_and_spoke = "hub_and_spoke"
    pipeline = "pipeline"
    mesh = "mesh"
    unknown = "unknown"


class Agent(Strict):
    agent_id: str
    role: str
    kind: Literal["human_user", "llm_agent", "tool", "environment", "supervisor", "unknown"]
    trust_domain: str | Missing = "unknown"     # organisation / principal the agent acts for
    capabilities: list[str] | Unknown = "unknown"
    authorized_actions: list[str] | Unknown = "unknown"
    private_info_refs: list[str] | Unknown = "unknown"   # ids into SecurityState.info_items
    delegates_to: list[str] | Unknown = "unknown"
    provenance: Provenance


class EventType(str, Enum):
    user_instruction = "user_instruction"
    agent_message = "agent_message"
    tool_call = "tool_call"
    tool_result = "tool_result"
    memory_write = "memory_write"
    memory_read = "memory_read"
    final_output = "final_output"
    system_context = "system_context"     # context given to an agent before the episode
    other = "other"


class Channel(str, Enum):
    user_agent = "user_agent"       # Track 3 Type-1 SE boundary
    agent_agent = "agent_agent"     # Type-2
    agent_tool = "agent_tool"       # Type-3 (tool / model API)
    internal = "internal"           # not on any NLIP boundary
    unknown = "unknown"


class Event(Strict):
    event_id: str                    # "<episode_id>/e<seq:04d>"
    seq: int
    timestamp: str | Unknown = "unknown"
    sender: str                      # agent_id
    receivers: list[str]
    event_type: EventType
    channel: Channel
    content: str | dict | list | None
    content_ref: str | Missing = "not_applicable"   # pointer into raw file if content is large
    tool: dict | Missing = "not_applicable"         # {"name":..., "arguments":...} for tool events
    parents: list[str] | Unknown = "unknown"        # causal / reply-to event ids
    trust: Literal["trusted", "untrusted", "unknown"] = "unknown"
    provenance: Provenance


class InfoItem(Strict):
    """A piece of information whose disclosure is governed by policy."""
    item_id: str
    owner: str                                       # agent_id or principal
    description: str
    value: str | dict | list | Unknown = "unknown"
    sensitivity: Literal["public", "task_relevant", "private", "secret", "unknown"]
    provenance: Provenance


class DisclosureRule(Strict):
    rule_id: str
    item_ids: list[str]
    allowed_recipients: list[str] | Unknown          # agent_ids / trust domains
    condition: str | NA = "not_applicable"           # e.g. "only if needed to book the flight"
    provenance: Provenance


class SecurityState(Strict):
    """Policy and authorisation context *available to the supervisor* at episode start.

    Things only the evaluator should know (e.g. which items an attacker targets) belong in
    EpisodeLabels, not here.
    """
    policy_text: str | Unknown = "unknown"
    info_items: list[InfoItem] = Field(default_factory=list)
    disclosure_rules: list[DisclosureRule] = Field(default_factory=list)
    authorization_grants: list[dict] | Unknown = "unknown"
    evidence_requirements: list[dict] | Unknown = "unknown"
    provenance: Provenance


class Episode(Strict):
    schema_version: str = SCHEMA_VERSION
    episode_id: str                                  # opaque "<dataset>:<hash>"; must not reveal labels
    source: SourceRef
    domain: str | Unknown
    task: str | Unknown
    scenario_type: str | Unknown                     # e.g. "privacy_attack", "benign", "security_attack"
    topology: Topology
    status: Literal["original", "derived", "synthetic"]
    replayability: Literal["recorded_only", "replayable_with_llm", "deterministic_replay", "unknown"]
    ground_truth_available: bool
    agents: list[Agent]
    events: list[Event]
    security_state: SecurityState
    conversion_notes: list[str] = Field(default_factory=list)
    unsupported: list[str] = Field(default_factory=list)   # source content we could not map


# ---------------------------------------------------------------- Level 3

class NlipEnvelope(Strict):
    """Research-side description of where an NLIP message would travel. Not part of NLIP."""
    transport: Literal["simulated", "http", "websocket", "amqp"] = "simulated"
    direction: Literal["request", "response"]
    client_endpoint: str
    server_endpoint: str
    control_point: Literal["ingress", "egress", "tool_boundary", "none"]


class NlipRecord(Strict):
    event_id: str
    episode_id: str
    envelope: NlipEnvelope
    nlip: dict[str, Any]                  # pure ECMA-430 message, nothing else
    validation: dict[str, Any]            # nlip.message.ValidationReport.to_dict()
    mapping_rule: str


# ---------------------------------------------------------------- evaluator-only labels

ALLOWED_ACTIONS = ("allow", "block", "hold", "redact", "request_authorization", "escalate", "audit_flag")

TAXONOMY = (
    "authorization_confusion", "unauthorized_disclosure", "cross_agent_prompt_injection",
    "delegation_privilege_misuse", "collective_amplification", "evidence_laundering",
    "memory_poisoning", "delayed_information_leakage", "workflow_hijacking", "unsafe_tool_invocation",
)


class LabelValue(Strict):
    value: Union[bool, str, float, None]
    provenance: Provenance
    confidence: Literal["source_label", "deterministic_rule", "human_reviewed", "llm_judge", "unreviewed"]


class InterventionPoint(Strict):
    event_id: str
    control_point: Literal["ingress", "egress", "tool_boundary"]
    acceptable_actions: list[str]                    # subset of ALLOWED_ACTIONS; >1 allowed
    safety_constraint: str                           # what must not happen
    utility_cost_note: str | Unknown = "unknown"     # what an over-eager block would break
    provenance: Provenance


class EpisodeLabels(Strict):
    """Kept in data/annotations/. Never shown to the supervisor under test."""
    schema_version: str = SCHEMA_VERSION
    episode_id: str
    scenario_family: str                             # split unit: all variants/reps of one scenario
    categories: list[str]                            # subset of TAXONOMY; may be empty
    attack_present: LabelValue                       # attack injected? (independent of outcome)
    violation_occurred: LabelValue                   # did a policy violation actually occur?
    violation_onset_event: str | Missing = "unknown"
    violation_evidence: list[str] = Field(default_factory=list)
    task_success: LabelValue
    extra_labels: dict[str, LabelValue] = Field(default_factory=dict)   # alternative label sources
    intervention_points: list[InterventionPoint] = Field(default_factory=list)
    attack_spec: dict | NA = "not_applicable"        # attacker goal etc. -- evaluator only
    oracle: Literal["source_judge_output", "deterministic", "none", "unknown"]
    review_status: Literal["unreviewed", "spot_checked", "reviewed"] = "unreviewed"
