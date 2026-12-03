import re

# LETTER and WORD skip earlier ANSWER: occurrences so self-corrections win.
# LINE takes the first match whose answer line is followed only by whitespace;
# multiple markers on that line remain part of the same capture.
ANSWER_PATTERN_LETTER = r"(?is)ANSWER\s*:\s*([A-Za-z])(?:[^\w]|\n|$)(?!.*ANSWER\s*:)"
ANSWER_PATTERN_WORD = (
    r"(?is)ANSWER\s*:\s*(\S+?)(?=[.,;:!?]?\s*(?:\n|$))(?!.*ANSWER\s*:)"
)
ANSWER_PATTERN_LINE = r"(?i)ANSWER\s*:\s*([^\n]+)\s*\Z"


def parse_answer_line(completion: str) -> str | None:
    """Extract the LINE pattern's capture in linear time.

    Preserve its greedy whitespace handling and first successful match,
    including multiple markers on one line and whitespace-only answers.
    The public regex stays unchanged for callers that persist its value.
    """
    content_end = len(completion)
    while content_end and completion[content_end - 1].isspace():
        content_end -= 1
    final_line_start = completion.rfind("\n", 0, content_end) + 1

    # Marker whitespace cannot contain another marker. These searches and
    # the whitespace scans below therefore traverse disjoint runs, O(n) total.
    for marker in re.finditer(r"(?i)ANSWER\s*+:", completion):
        start = marker.end()
        while start < len(completion) and completion[start].isspace():
            start += 1

        if start == len(completion):
            # The greedy prefix gives back the last non-newline whitespace
            # character to satisfy the required, nonempty capture.
            end = len(completion)
            while end > marker.end() and completion[end - 1] == "\n":
                end -= 1
            return completion[end - 1 : end] if end > marker.end() else None

        if start >= final_line_start:
            end = completion.find("\n", start)
            return completion[start : end if end != -1 else len(completion)]

    return None
