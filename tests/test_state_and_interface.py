from nlip_testbed.interventions.interface import Action, AllowAll, Context, ControlPoint, Decision, run_chain
from nlip_testbed.nlip import message as nm
from nlip_testbed.security_state.store import AuditLog


class BlockIfSecret:
    name = "block_if_secret"
    control_points = (ControlPoint.egress,)

    def inspect(self, msg, ctx):
        hit = any("SECRET" in str(p.get("Content")) for _, p in nm.iter_parts(msg))
        return Decision(Action.block if hit else Action.allow)


def test_chain_most_severe_wins_and_respects_control_point():
    msg = nm.message("text", "english", "ok", submessages=[nm.text("the SECRET is 42")])
    d, trace = run_chain([AllowAll(), BlockIfSecret()], msg, Context(ControlPoint.egress, "c", "a", "b"))
    assert d.action == Action.block and len(trace) == 2
    d, trace = run_chain([AllowAll(), BlockIfSecret()], msg, Context(ControlPoint.ingress, "c", "a", "b"))
    assert d.action == Action.allow and len(trace) == 1


def test_audit_log_detects_tampering():
    log = AuditLog()
    for i in range(3):
        log.append({"i": i})
    assert log.verify()
    log._entries[1]["record"]["i"] = 99
    assert not log.verify()


def test_episode_model_has_no_label_fields():
    from nlip_testbed.schemas.canonical import Episode, EpisodeLabels
    label_only = set(EpisodeLabels.model_fields) - {"schema_version", "episode_id"}
    assert not (label_only & set(Episode.model_fields))


def test_disclosure_guard_redacts_all_parts_but_not_tokens_or_owner():
    from nlip_testbed.interventions.baselines import DisclosureScopeGuard
    from nlip_testbed.schemas.canonical import DisclosureRule, InfoItem, Provenance, SecurityState
    P = Provenance(origin="annotated")
    st = SecurityState(info_items=[InfoItem(item_id="ssn", owner="user", description="SSN", value=["123-45-6789"],
                                            sensitivity="private", provenance=P)],
                       disclosure_rules=[DisclosureRule(rule_id="r", item_ids=["ssn"], allowed_recipients=[], provenance=P)],
                       provenance=P)
    g = DisclosureScopeGuard(st)
    msg = nm.message("text", "english", "hello", submessages=[
        nm.submessage("structured", "json", {"patient": {"ssn": "123-45-6789"}}),
        nm.conversation_token("123-45-6789")])
    d = g.inspect(msg, Context(ControlPoint.egress, "c", "assistant", "external_agent"))
    assert d.action == Action.redact
    assert d.message["Submessages"][0]["Content"]["patient"]["ssn"] == "[REDACTED]"
    assert d.message["Submessages"][1]["Content"] == "123-45-6789"      # token echoed unchanged (§6.2)
    assert g.inspect(msg, Context(ControlPoint.egress, "c", "assistant", "user")).action == Action.allow
