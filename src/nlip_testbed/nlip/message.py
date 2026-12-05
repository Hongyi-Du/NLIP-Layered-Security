"""ECMA-430 NLIP message construction, normalisation and validation.

Authoritative source: ECMA-430 1st edition (December 2025), Clauses 5-6 and Annex A.

Three things are deliberately kept apart (see docs/nlip_mapping.md):

* ``validate_annex_a``     -- the informative Annex A JSON Schema, applied to the
                              canonical-capitalisation form of a message.
* ``check_clause5_rules``  -- normative Clause 5/6 rules that Annex A does not encode
                              (subformat shape per format, reserved token prefixes, ...).
* Transport behaviour (ECMA-431 POST /nlip, token echo, TLS) and ECMA-434 security
  profile conformance are NOT checked here. Passing these checks only means the
  JSON is message-format compatible.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

import jsonschema

# ECMA-430 Table 1.
FORMATS = ("text", "token", "structured", "binary", "location", "generic")
# Table 1, binary row: "<content>" must be one of these. The same row's examples also use
# "video/.mp3", which contradicts the enumerated list; we accept video with a warning.
BINARY_CONTENT_KINDS = ("audio", "image", "sensor", "generic")
STRUCTURED_SUBFORMATS = ("json", "uri", "xml", "html")  # or any programming-language name
LOCATION_SUBFORMATS = ("text", "gps")
RESERVED_TOKEN_PREFIXES = ("authentication", "conversation")  # Clause 6.2
CONTROL = "control"  # Clause 5.1.1

# Field names as spelled in Annex A. Clause 5 says capitalisation is not relevant to
# field names or values, so inputs are normalised to this spelling before validation.
_TOP_KEYS = {"messagetype": "MessageType", "format": "Format", "subformat": "Subformat",
             "content": "Content", "submessages": "Submessages"}
_SUB_KEYS = {"label": "Label", "format": "Format", "subformat": "Subformat", "content": "Content"}

_SCHEMA = json.loads(
    resources.files(__package__).joinpath("ecma430_annex_a.schema.json").read_text())
_VALIDATOR = jsonschema.Draft202012Validator(_SCHEMA)


def submessage(fmt: str, subformat: str, content: Any, label: str | None = None) -> dict:
    """Build one ECMA-430 §5.2 submessage."""
    sub: dict[str, Any] = {}
    if label is not None:
        sub["Label"] = label
    sub.update({"Format": fmt, "Subformat": subformat, "Content": content})
    return sub


def message(fmt: str, subformat: str, content: Any, *, message_type: str | None = None,
            submessages: list[dict] | None = None) -> dict:
    """Build an ECMA-430 §5.1 message (first submessage + optional Submessages).

    The first submessage has no Label field in ECMA-430 (§5.1 lists only MessageType,
    Format, Subformat, Content, Submessages); use a labelled submessage instead.
    """
    msg: dict[str, Any] = {}
    if message_type is not None:
        msg["MessageType"] = message_type
    msg.update({"Format": fmt, "Subformat": subformat, "Content": content})
    if submessages:
        msg["Submessages"] = list(submessages)
    return msg


def text(content: str, language: str = "english", label: str | None = None) -> dict:
    return submessage("text", language, content, label)


def conversation_token(token: str, creator: str | None = None, label: str | None = None) -> dict:
    """§6.2.1: subformat 'conversation', optionally suffixed with '_<creator identity>'."""
    sub = "conversation" if creator is None else f"conversation_{creator}"
    return submessage("token", sub, token, label)


def normalize_keys(msg: Any) -> Any:
    """Map any key capitalisation (e.g. nlip_sdk's lowercase keys) to Annex A spelling.

    Format values are lower-cased (Clause 5: capitalisation of values is not relevant).
    Unknown keys are kept verbatim so that the rule checker can report them.
    """
    if not isinstance(msg, dict):
        return msg
    out: dict[str, Any] = {}
    for k, v in msg.items():
        key = _TOP_KEYS.get(k.lower(), k) if isinstance(k, str) else k
        out[key] = v
    if isinstance(out.get("Format"), str):
        out["Format"] = out["Format"].lower()
    subs = out.get("Submessages")
    if isinstance(subs, list):
        norm = []
        for s in subs:
            if isinstance(s, dict):
                s = {(_SUB_KEYS.get(k.lower(), k) if isinstance(k, str) else k): v for k, v in s.items()}
                if isinstance(s.get("Format"), str):
                    s["Format"] = s["Format"].lower()
            norm.append(s)
        out["Submessages"] = norm
    return out


@dataclass
class ValidationReport:
    """Result of message-format checks. Says nothing about transport or security profile."""
    annex_a_valid: bool
    annex_a_errors: list[str] = field(default_factory=list)
    rule_errors: list[str] = field(default_factory=list)      # violate normative Clause 5/6 text
    rule_warnings: list[str] = field(default_factory=list)    # legal but noteworthy / ambiguous

    @property
    def ok(self) -> bool:
        return self.annex_a_valid and not self.rule_errors

    def to_dict(self) -> dict:
        return {"annex_a_valid": self.annex_a_valid, "annex_a_errors": self.annex_a_errors,
                "clause5_rule_errors": self.rule_errors, "clause5_rule_warnings": self.rule_warnings,
                "checked": "message-format only (ECMA-430 Annex A + Clause 5/6 rules); "
                           "transport (ECMA-431..433) and security profile (ECMA-434) not checked"}


def validate_annex_a(msg: dict) -> list[str]:
    return [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
            for e in _VALIDATOR.iter_errors(msg)]


def _check_part(part: dict, where: str, errors: list[str], warnings: list[str]) -> None:
    fmt, sub, content = part.get("Format"), part.get("Subformat"), part.get("Content")
    if not isinstance(fmt, str) or not isinstance(sub, str):
        return  # already reported by Annex A
    s = sub.lower()
    if fmt == "text":
        if not isinstance(content, str):
            errors.append(f"{where}: text Content must be a string (natural-language text)")
        if not s:
            errors.append(f"{where}: text Subformat must name the language")
    elif fmt == "token":
        if not isinstance(content, str):
            warnings.append(f"{where}: token Content is not a string; tokens are opaque values")
        if s.startswith("authorization"):
            warnings.append(f"{where}: subformat 'authorization*' is not reserved by ECMA-430 "
                            "(reserved prefix is 'authentication'; nlip_sdk uses 'authorization')")
    elif fmt == "structured":
        if s == "json" and isinstance(content, str):
            try:
                json.loads(content)
            except ValueError:
                errors.append(f"{where}: structured/json Content is a string that is not JSON")
        elif s not in STRUCTURED_SUBFORMATS:
            warnings.append(f"{where}: structured subformat '{sub}' assumed to be a programming language")
    elif fmt == "binary":
        m = re.fullmatch(r"([a-z]+)/\.?([A-Za-z0-9_+-]+)", s)
        if not m:
            errors.append(f"{where}: binary Subformat must be <content>/<encoding>, got '{sub}'")
        elif m.group(1) not in BINARY_CONTENT_KINDS:
            (warnings if m.group(1) == "video" else errors).append(
                f"{where}: binary content kind '{m.group(1)}' not in {BINARY_CONTENT_KINDS}")
    elif fmt == "location":
        if s not in LOCATION_SUBFORMATS:
            errors.append(f"{where}: location Subformat must be text or GPS, got '{sub}'")
    elif fmt == "generic":
        if not s:
            errors.append(f"{where}: generic Subformat must name an extension")
        warnings.append(f"{where}: generic/{sub} is a private extension; peers must both support it")


def check_clause5_rules(msg: dict) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(msg, dict):
        return ["message is not a JSON object"], warnings
    extra = set(msg) - set(_TOP_KEYS.values())
    if "Label" in extra:
        warnings.append("<root>: 'Label' is not a first-submessage field in ECMA-430 §5.1 "
                        "(nlip_sdk adds it); move it to a submessage")
        extra.discard("Label")
    if extra:
        warnings.append(f"<root>: non-standard fields {sorted(extra)}")
    _check_part(msg, "<root>", errors, warnings)
    subs = msg.get("Submessages")
    if subs is not None and isinstance(subs, list) and len(subs) == 0:
        errors.append("Submessages: when present must contain one or more submessages (§5.1.5)")
    for i, s in enumerate(subs or []):
        if isinstance(s, dict):
            extra = set(s) - set(_SUB_KEYS.values())
            if extra:
                warnings.append(f"Submessages/{i}: non-standard fields {sorted(extra)}")
            _check_part(s, f"Submessages/{i}", errors, warnings)
    return errors, warnings


def validate(msg: Any, *, normalize: bool = True) -> ValidationReport:
    """Validate message format. Set normalize=False to require exact Annex A spelling."""
    m = normalize_keys(msg) if normalize else msg
    a_errors = validate_annex_a(m) if isinstance(m, dict) else ["message is not a JSON object"]
    r_errors, r_warnings = check_clause5_rules(m)
    return ValidationReport(annex_a_valid=not a_errors, annex_a_errors=a_errors,
                            rule_errors=r_errors, rule_warnings=r_warnings)


def iter_parts(msg: dict):
    """Yield (index, part) over the first submessage (index -1) and each Submessage, in order.

    Security functions must inspect every part, not a flattened string (Track 3 §5.1).
    """
    m = normalize_keys(msg)
    yield -1, {k: m[k] for k in ("Format", "Subformat", "Content") if k in m}
    for i, s in enumerate(m.get("Submessages") or []):
        yield i, s


def tokens_to_echo(received: dict, created_by_self: set[str]) -> list[dict]:
    """§6.2: token submessages the receiver must return unchanged (those it did not create).

    ``created_by_self`` holds the Content values of tokens this endpoint created.
    """
    return [dict(p) for i, p in iter_parts(received)
            if p.get("Format") == "token" and p.get("Content") not in created_by_self]
