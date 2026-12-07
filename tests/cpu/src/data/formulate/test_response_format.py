from src.data.formulate.response_format import extract_code, format_answer


def test_extract_code_requires_the_requested_paradigm_and_strips_fences():
    text = "<PARADIGM>CP</PARADIGM><MODEL>```python\ndef solve(data):\n    return {}\n```</MODEL>"
    assert extract_code(text, "cp") == "def solve(data):\n    return {}"
    assert extract_code(text, "milp") is None


def test_format_answer_reads_back_through_extract_code():
    code = "def solve(data):\n    return {}"
    text = format_answer("maxsat", code)
    assert text == f"<PARADIGM>MAXSAT</PARADIGM>\n<MODEL>{code}</MODEL>"
    assert extract_code(text, "maxsat") == code
    assert extract_code(text, "milp") is None
