from backend.analyzer import analyze_python, apply_static_corrections


def test_syntax_error_detection():
    result = analyze_python("for i in range(3)\n    print(i)")
    assert result["is_valid"] is False
    assert result["issues"][0]["type"] in ("SyntaxError", "IndentationError")
    assert result["issues"][0]["line"] == 1


def test_valid_code():
    result = analyze_python("def add(a, b):\n    return a + b\n")
    assert result["is_valid"] is True


def test_empty_input():
    result = analyze_python(" ")
    assert result["is_valid"] is False
    assert "empty" in result["error"].lower()


def test_undefined_global_name():
    code = (
        "def add_numbers(a, b):\n"
        "    result = a + c\n"
        "    return result\n"
        "\n"
        "print(add_numbers(10, 20))\n"
    )
    result = analyze_python(code)
    issue = next(item for item in result["issues"] if item["type"] == "NameError")
    assert issue["line"] == 2
    assert "'c' is not defined" in issue["message"]


def test_defined_global_and_builtin_names_are_not_reported():
    result = analyze_python(
        "factor = 2\n"
        "def double(value):\n"
        "    return value * factor\n"
        "print(double(3))\n"
    )
    assert not any(item["type"] == "NameError" for item in result["issues"])


def test_collects_misspelled_builtin_and_missing_colon_after_parse_failure():
    code = "for i in rnge(1, 101):\nif i % 2 == 0\nprint(i)"

    result = analyze_python(code)
    assert len(result["issues"]) == 2
    typo = next(
        issue
        for issue in result["issues"]
        if issue.get("replacement") == "range"
    )
    missing_colon = next(
        issue
        for issue in result["issues"]
        if issue.get("fix_kind") == "missing_colon"
    )

    assert typo["line"] == 1
    assert typo["code_line"] == "for i in rnge(1, 101):"
    assert "intended to be 'range'" in typo["description"]
    assert typo["suggested_correction"] == "Replace 'rnge' with 'range'."
    assert 0 < typo["confidence"] <= 1
    assert missing_colon["line"] == 2
    assert "missing colon" in missing_colon["description"].lower()
    assert missing_colon["original_code_line"] == "if i % 2 == 0"
    assert missing_colon["parser_error_type"] == "IndentationError"

    corrected = apply_static_corrections(code, result["issues"])
    assert "for i in range(1, 101):" in corrected
    assert "if i % 2 == 0:" in corrected


def test_valid_syntax_detects_builtin_typo_without_flagging_defined_names():
    typo_result = analyze_python("for value in rnge(3):\n    print(value)")
    typo = next(issue for issue in typo_result["issues"] if issue["type"] == "NameError")
    assert typo["line"] == 1
    assert typo["replacement"] == "range"

    defined_result = analyze_python(
        "def rnge(value):\n"
        "    return value\n"
        "def use_it(rnge):\n"
        "    return rnge(3)\n"
    )
    assert not any(
        issue["type"] == "NameError" for issue in defined_result["issues"]
    )
