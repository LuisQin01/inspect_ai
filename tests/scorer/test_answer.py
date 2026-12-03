import re
import textwrap

import pytest
from test_helpers.utils import simple_task_state

from inspect_ai.scorer import CORRECT, INCORRECT, AnswerPattern, Target, answer, pattern

LINE_CASES = [
    ("ANSWER: 42", "42"),
    ("answer: Yes", "Yes"),
    ("AnSwEr : Yes", "Yes"),
    ("ANſWER: Yes", "Yes"),
    ("ANSWER\n:\n42", "42"),
    ("ANSWER:\nThis is a whole new line", "This is a whole new line"),
    ("ANSWER: forty  two \t", "forty  two \t"),
    ("ANSWER: 42 ", "42 "),
    ("ANSWER: 42\t", "42\t"),
    ("ANSWER: 42\r\n", "42\r"),
    ("ANSWER: 42\n \t\n", "42"),
    ("ANSWER:\u00a042\u2003", "42\u2003"),
    ("ANSWER: first\nANSWER: second", "second"),
    ("ANSWER: first ANSWER: second", "first ANSWER: second"),
    ("ANSWER:\nANSWER: second", "ANSWER: second"),
    ("Unprefixed text. ANSWER: 42", "42"),
    ("NOANSWER: 42", "42"),
    ("ANSWER: 42\nMore text", None),
    ("ANSWER: \nMore text\nAnother line", None),
    ("ANSWER: first\nANSWER:", None),
    ("ANSWER: ", " "),
    ("ANSWER: \t\n", "\t"),
    ("ANSWER: \n\t\n\n", "\t"),
    ("ANSWER: \n\n", " "),
    ("ANSWER:\n", None),
    ("ANSWER:", None),
    ("An answer without a colon", None),
    ("", None),
    (" \t\n", None),
]


@pytest.mark.parametrize("completion,expected", LINE_CASES)
@pytest.mark.parametrize("ignore_case", [False, True])
@pytest.mark.parametrize("match_all", [False, True])
async def test_line_preserves_regex_semantics(
    completion: str, expected: str | None, ignore_case: bool, match_all: bool
) -> None:
    # A separate copy pins the previous capture and score contract. The extra
    # empty group makes the oracle use the general regex scorer path.
    legacy = r"(?i)ANSWER\s*:\s*([^\n]+)\s*\Z"
    match = re.search(legacy, completion)
    assert (match.group(1) if match else None) == expected
    public_match = re.search(AnswerPattern.LINE, completion)
    assert (public_match.group(1) if public_match else None) == expected

    state = simple_task_state(model_output=completion)
    for target_text in [expected if expected is not None else "42", "yes", "other"]:
        target = Target(target_text)
        reference = await pattern(legacy + "(?:)", ignore_case, match_all)(
            state, target
        )
        result = await pattern(AnswerPattern.LINE, ignore_case, match_all)(
            state, target
        )
        assert result is not None and reference is not None
        assert result.model_dump() == reference.model_dump()
        if ignore_case and not match_all:
            answer_result = await answer("line")(state, target)
            assert answer_result is not None
            assert answer_result.model_dump() == reference.model_dump()


async def test_line_avoids_backtracking_search(monkeypatch: pytest.MonkeyPatch) -> None:
    original_search = re.search

    def checked_search(
        regex: str | re.Pattern[str], text: str, flags: int = 0
    ) -> re.Match[str] | None:
        assert regex != AnswerPattern.LINE, "LINE must use the linear parser"
        return original_search(regex, text, flags)

    monkeypatch.setattr(re, "search", checked_search)
    state = simple_task_state(model_output="ANSWER: \nMore text\nAnother line")
    for scorer in [answer("line"), pattern(AnswerPattern.LINE)]:
        result = await scorer(state, Target("42"))
        assert result is not None
        assert result.answer is None
        assert result.value == INCORRECT
        assert result.reason == "invalid_response_format"


@pytest.mark.anyio
async def test_letter_success():
    scorer = answer("letter")
    state = simple_task_state(model_output="ANSWER: B")
    result = await scorer(state, Target(["B"]))

    assert result.text == CORRECT


@pytest.mark.anyio
async def test_letter_failure():
    scorer = answer("letter")
    state = simple_task_state(model_output="ANSWER: B")
    result = await scorer(state, Target(["C"]))

    assert result.text == INCORRECT


@pytest.mark.anyio
async def test_word_success():
    scorer = answer("word")
    state = simple_task_state(model_output="ANSWER: Yes")
    result = await scorer(state, Target(["Yes"]))

    assert result.text == CORRECT


@pytest.mark.anyio
async def test_word_failure():
    scorer = answer("letter")
    state = simple_task_state(model_output="ANSWER: Yes")
    result = await scorer(state, Target(["No"]))

    assert result.text == INCORRECT
    assert result.reason == "invalid_response_format"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "model_output,target",
    [
        ("ANSWER: ☆", "☆"),
        ("ANSWER: ○", "○"),
        ("ANSWER: ◎", "◎"),
        ("ANSWER: Yes.", "Yes"),
        ("ANSWER: 42,\n", "42"),
        ("ANSWER: correct!", "correct"),
        ("ANSWER: 3.14", "3.14"),
    ],
)
async def test_word_matching(model_output: str, target: str):
    scorer = answer("word")
    state = simple_task_state(model_output=model_output)
    result = await scorer(state, Target([target]))

    assert result is not None
    assert result.text == CORRECT


@pytest.mark.anyio
@pytest.mark.parametrize(
    "model_output,target",
    [
        ("ANSWER: Yes then more text", "Yes"),
        ("ANSWER: No, because reasons", "No"),
    ],
)
async def test_word_trailing_prose_is_format_violation(model_output: str, target: str):
    scorer = answer("word")
    state = simple_task_state(model_output=model_output)
    result = await scorer(state, Target([target]))

    assert result is not None and result.text == INCORRECT
    assert result.reason == "invalid_response_format"


@pytest.mark.anyio
async def test_line_success():
    scorer = answer("line")
    state = simple_task_state(model_output="ANSWER:\nThis is a whole new line")
    result = await scorer(state, Target(["This is a whole new line"]))

    assert result.text == CORRECT


@pytest.mark.anyio
async def test_line_failure():
    scorer = answer("line")
    state = simple_task_state(model_output="ANSWER:\nThis is a whole new line")
    result = await scorer(state, Target(["This doesn't match does it?"]))

    assert result.text == INCORRECT


@pytest.mark.anyio
async def test_letter_last_occurrence_wins():
    # Models sometimes self-correct ("ANSWER: A ... wait, ANSWER: B"). The
    # final ANSWER: line should be the one that is scored, consistent with
    # the behaviour of answer("line").
    scorer = answer("letter")
    state = simple_task_state(
        model_output="Let me think. ANSWER: A\nWait, that is wrong.\nANSWER: B"
    )
    result = await scorer(state, Target(["B"]))

    assert result.answer == "B"
    assert result.text == CORRECT


@pytest.mark.anyio
async def test_word_last_occurrence_wins():
    scorer = answer("word")
    state = simple_task_state(
        model_output="ANSWER: No\nActually, on reflection...\nANSWER: Yes"
    )
    result = await scorer(state, Target(["Yes"]))

    assert result.answer == "Yes"
    assert result.text == CORRECT


@pytest.mark.anyio
async def test_line_multiple_matches():
    scorer = answer("line")
    state = simple_task_state(
        model_output=textwrap.dedent("""\
            What if I submitted this as the answer: some stuff we don't want to be the answer

            No, that seems wrong.

            ANSWER: 0.1
        """)
    )
    result = await scorer(state, Target(["0.1"]))

    assert result.text == CORRECT
