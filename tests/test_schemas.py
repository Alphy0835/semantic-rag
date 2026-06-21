from rag.schemas import (ANSWER_SCHEMA, SchemaError, validate, validate_or_raise)


def test_valid_answer_passes():
    ok = {"answer": "x [#a::0]", "citations": ["a::0"], "abstained": False, "lang": "en"}
    assert validate(ok, ANSWER_SCHEMA) == []


def test_missing_required_is_caught():
    errs = validate({"answer": "x", "citations": [], "abstained": False}, ANSWER_SCHEMA)
    assert any("missing required 'lang'" in e for e in errs)


def test_wrong_type_is_caught():
    errs = validate({"answer": 1, "citations": [], "abstained": False, "lang": "en"}, ANSWER_SCHEMA)
    assert any("expected string" in e for e in errs)


def test_enum_is_caught():
    errs = validate({"answer": "x", "citations": [], "abstained": False, "lang": "de"}, ANSWER_SCHEMA)
    assert any("not in" in e for e in errs)


def test_boolean_not_accepted_as_number():
    schema = {"type": "object", "properties": {"n": {"type": "number"}}}
    assert any("expected number" in e for e in validate({"n": True}, schema))


def test_maxlength():
    schema = {"type": "string", "maxLength": 3}
    assert validate("abcd", schema)
    assert validate("abc", schema) == []


def test_validate_or_raise():
    try:
        validate_or_raise({"answer": 1}, ANSWER_SCHEMA, "ans")
        assert False, "should have raised"
    except SchemaError:
        pass
