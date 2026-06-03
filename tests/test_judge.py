from retrievalbench.scoring.llm_judge import (
    Dimension,
    LLMJudge,
    MockJudge,
    build_judge,
    build_prompt,
    parse_response,
)

DIMS = [
    Dimension("relevance", "is it relevant", 1, 5),
    Dimension("specificity", "is it specific", 1, 5),
]


def test_dimension_normalize():
    d = Dimension("x", "", 1, 5)
    assert d.normalize(1) == 0.0
    assert d.normalize(5) == 1.0
    assert d.normalize(3) == 0.5
    assert d.normalize(99) == 1.0  # clamped


def test_build_prompt_lists_dimensions():
    prompt = build_prompt("q", "doc text", DIMS)
    assert "relevance" in prompt
    assert "specificity" in prompt
    assert "doc text" in prompt


def test_parse_response_extracts_json():
    text = 'noise before {"relevance": 4, "specificity": 2, "rationale": "ok"} noise after'
    j = parse_response(text, DIMS)
    assert j.scores["relevance"] == 4
    assert j.scores["specificity"] == 2
    assert j.rationale == "ok"


def test_parse_response_clamps_and_fails_closed():
    j = parse_response('{"relevance": 99}', DIMS)
    assert j.scores["relevance"] == 5  # clamped to max
    assert j.scores["specificity"] == 1  # missing -> min (fail closed)


def test_parse_response_handles_garbage():
    j = parse_response("not json at all", DIMS)
    assert j.scores["relevance"] == 1
    assert j.scores["specificity"] == 1


def test_mock_judge_overlap_drives_score():
    judge = MockJudge()
    high = judge.judge("faiss vector search", "faiss vector search library", DIMS)
    low = judge.judge("faiss vector search", "completely unrelated text", DIMS)
    assert high.scores["relevance"] > low.scores["relevance"]


def test_build_judge_factory():
    assert isinstance(build_judge("mock"), MockJudge)


def test_build_judge_unknown():
    try:
        build_judge("nope")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_mock_is_llmjudge():
    assert isinstance(MockJudge(), LLMJudge)
