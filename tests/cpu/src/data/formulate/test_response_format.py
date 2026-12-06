from src.data.formulate.response_format import extract_code


def test_extract_code_requires_the_requested_paradigm_and_strips_fences():
    text = "<PARADIGM>CP</PARADIGM><MODEL>```python\ndef solve(data):\n    return {}\n```</MODEL>"
    assert extract_code(text, "cp") == "def solve(data):\n    return {}"
    assert extract_code(text, "milp") is None
