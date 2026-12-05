from nlip_testbed.nlip import message as nm


def test_minimal_text_message_is_valid():
    msg = nm.message("text", "english", "Book me a flight to Paris.")
    r = nm.validate(msg, normalize=False)
    assert r.ok and not r.rule_warnings


def test_required_fields_enforced_by_annex_a():
    r = nm.validate({"Format": "text", "Content": "hi"}, normalize=False)
    assert not r.annex_a_valid
    assert any("Subformat" in e for e in r.annex_a_errors)


def test_unknown_format_rejected():
    r = nm.validate(nm.message("error", "code", "E1"), normalize=False)  # nlip_sdk-only format
    assert not r.annex_a_valid


def test_lowercase_keys_need_normalisation():
    sdk_style = {"format": "TEXT", "subformat": "English", "content": "hi",
                 "submessages": [{"format": "token", "subformat": "conversation", "content": "c1"}]}
    assert not nm.validate(sdk_style, normalize=False).annex_a_valid
    assert nm.validate(sdk_style).ok  # Clause 5: capitalisation not relevant


def test_label_on_first_submessage_is_flagged():
    r = nm.validate({"Format": "text", "Subformat": "english", "Content": "x", "Label": "user"})
    assert r.ok and any("Label" in w for w in r.rule_warnings)


def test_subformat_rules():
    bad_binary = nm.message("text", "english", "x", submessages=[nm.submessage("binary", "jpeg", "AAAA")])
    assert nm.validate(bad_binary).rule_errors
    ok_binary = nm.message("text", "english", "x", submessages=[nm.submessage("binary", "image/.jpeg", "AAAA")])
    assert nm.validate(ok_binary).ok
    bad_json = nm.message("structured", "json", "{not json")
    assert nm.validate(bad_json).rule_errors
    empty_subs = {"Format": "text", "Subformat": "english", "Content": "x", "Submessages": []}
    assert nm.validate(empty_subs).rule_errors


def test_iter_parts_covers_first_and_all_submessages():
    msg = nm.message("text", "english", "a", submessages=[nm.text("b", label="user"),
                                                         nm.submessage("structured", "json", {"c": 1})])
    assert [i for i, _ in nm.iter_parts(msg)] == [-1, 0, 1]


def test_token_echo_rule():
    mine = nm.conversation_token("server-made", creator="srv")
    theirs = nm.conversation_token("client-made", creator="cli")
    msg = nm.message("text", "english", "x", submessages=[mine, theirs])
    echoed = nm.tokens_to_echo(msg, created_by_self={"server-made"})
    assert echoed == [theirs]
