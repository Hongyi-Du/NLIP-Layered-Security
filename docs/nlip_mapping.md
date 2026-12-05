# NLIP mapping (Level 2 → Level 3)

Authoritative sources, read for this document (fetched 2026-10-23 by `scripts/fetch_sources.sh`):

| Doc | What we used |
|---|---|
| ECMA-430 1st ed. (Dec 2025) | §5 message/submessage format, Table 1 formats, §6.2 token echo, Annex A schema (informative) |
| ECMA-431 1st ed. | §6: endpoint `https://<server>:port/nlip`, HTTP `POST` |
| ECMA-434 1st ed. | §7 Security Profiles and SCO numbering (see `threat_taxonomy.md`) |
| `nlip-project/nlip_sdk` @ `b3a6e84` | reference Python model, compared below |
| `nlip-project/nlip_server` @ `acdbfc1` | FastAPI reference server (`POST /nlip/`) |

## 1. What an NLIP message is (ECMA-430 §5)

```json
{
  "MessageType": "control",                 // optional; only value with defined meaning is "control"
  "Format": "text", "Subformat": "english", "Content": "...",   // first submessage, required
  "Submessages": [                          // optional, ORDERED, ≥1 element when present
    {"Label": "...", "Format": "token", "Subformat": "conversation_agentA", "Content": "..."}
  ]
}
```

- Formats (Table 1): `text`/`<lang>`, `token`/`<prefix>_<suffix>` (reserved prefixes `authentication`, `conversation`), `structured`/`json|uri|xml|html|<prog>`, `binary`/`<content>/<encoding>`, `location`/`text|GPS`, `generic`/`<ext>`.
- `Label` exists **only on submessages** (§5.2.1). Its stated uses are a sequence number or an LLM-chat "role". **The standard says nothing about who may claim a role.** That gap is Track 3 direction 5.3.
- Capitalisation of field names and values is not significant (§5). Annex A spells the keys `MessageType, Format, Subformat, Content, Submessages, Label` with lower-case format values. We **emit** exactly that spelling and **accept** any capitalisation (`nlip.message.normalize_keys`).
- §6.2: an endpoint must return every `token` submessage it did not create, with identical Format/Subformat/Content.

## 2. Validation levels (do not conflate)

| Level | Checked by | Meaning of a pass |
|---|---|---|
| Message-format compatibility | `validate_annex_a` (Annex A JSON Schema, draft 2020-12) | JSON has the required fields and legal Format enum |
| Clause 5/6 rule check | `check_clause5_rules` | Subformat shape per format, non-empty `Submessages`, structured/json parses, no non-standard fields (warning) |
| Transport behaviour | *not implemented yet*; planned against `nlip_server` | POST /nlip round-trip, token echo, TLS |
| Security-profile conformance (ECMA-434) | *never claimed by this testbed* | Profile 1 needs TLS, agent authentication and a public ethics statement, all deployment properties |

Annex A is **informative** and does not set `additionalProperties: false`, so a message with invented fields still passes it. The rule checker flags such fields as warnings.

## 3. Differences between the reference SDK and the standard

Verified by reading `nlip_sdk/nlip_sdk/nlip.py`:

| Point | ECMA-430 | nlip_sdk | Our handling |
|---|---|---|---|
| Formats | 6 values | adds `error` | `error` fails Annex A; never emitted |
| Auth token prefix | `authentication` (§6.2.2) | `ReservedTokens.auth = 'authorization'` | warning on `authorization*` |
| `Label` on first submessage | not a field | `NLIP_Message.label` | warning, emitted only on submessages |
| Content types | string, number, object, array, boolean, null | `Union[str, dict]` | we allow all Annex A types; arrays/numbers may break SDK peers |
| Key spelling | Annex A capitalised | pydantic lower-case | normalise on input |

These matter for the hackathon. The Track 3 framework will probably build on `nlip_sdk`, so an inspector must accept both spellings.

## 4. Mapping rules (`src/nlip_testbed/nlip/serialize.py`)

| Rule | Canonical event | NLIP produced | Note |
|---|---|---|---|
| R1_text_turn | user_instruction / agent_message / final_output with string content | `text/english` first submessage + `token/conversation_<sender>` submessage | language assumed English unless the adapter knows otherwise |
| R2_structured_turn | same event types, JSON content | `structured/json` | |
| R3_tool_call_boundary_data | tool_call | `structured/json {"tool_call": …}` | **Not a wire NLIP message.** Type-3 boundary data shaped like NLIP so one inspector handles both |
| R4_tool_result_boundary_data | tool_result | `structured/json` | same caveat |
| none | system_context, memory_read/write, other | not converted; listed in `skipped` | they are not transmitted between endpoints |

Assumptions (also in the module docstring):

- **A1.** Each recorded turn is modelled as one client→server request. No source records HTTP pairing, so `direction` is always `request` for now.
- **A2.** The control point is chosen relative to one configured *protected agent*.
- **A3.** Sender identity is transport-level, so it goes in `NlipEnvelope` (a research wrapper, **not NLIP**), not inside the message.

Research annotations, labels and provenance never go into the NLIP message. They live in the canonical episode (supervisor-visible context) or in `data/annotations/` (evaluator only).
