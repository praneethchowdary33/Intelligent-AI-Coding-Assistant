import ast
import builtins
import difflib
import io
import re
import symtable
import tokenize
from dataclasses import asdict, dataclass
from typing import List, Optional


@dataclass
class AnalysisIssue:
    type: str
    line: Optional[int]
    column: Optional[int]
    message: str
    severity: str
    suggestion: str
    confidence: float = 0.8
    fix_kind: Optional[str] = None
    replacement: Optional[str] = None
    parser_message: Optional[str] = None
    name: Optional[str] = None
    parser_error_type: Optional[str] = None


COMMON_ERROR_GUIDANCE = {
    "SyntaxError": "Check punctuation, brackets, colons, and quoting.",
    "IndentationError": "Use consistent indentation, preferably four spaces per level.",
    "NameError": "The variable or function may be misspelled or not defined yet.",
    "TypeError": "An operation is being used with an incompatible data type.",
    "ValueError": "A value has the right type but is not in an accepted range or format.",
    "ZeroDivisionError": "Do not divide by zero; validate the divisor first.",
    "IndexError": "An index is outside the available sequence bounds.",
    "KeyError": "The dictionary key may be misspelled or absent.",
    "AttributeError": "The object does not provide the attribute or method being used.",
    "ImportError": "The module or imported name may be unavailable or misspelled.",
}

_COMPOUND_HEADERS = {"if", "elif", "else", "for", "while", "def", "class"}
_CALLABLE_BUILTINS = {
    name for name in dir(builtins) if callable(getattr(builtins, name, None))
}
_BUILTIN_TYPO_CUTOFF = 0.76


def analyze_python(code: str) -> dict:
    if not isinstance(code, str) or not code.strip():
        return {
            "is_valid": False,
            "error": "Code cannot be empty.",
            "issues": [],
            "summary": "No code was supplied.",
        }

    source_lines = code.splitlines()
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        issue_type = exc.__class__.__name__
        if "indent" in str(exc.msg).lower():
            issue_type = "IndentationError"
        syntax_issue = AnalysisIssue(
            type=issue_type,
            line=getattr(exc, "lineno", None),
            column=getattr(exc, "offset", None),
            message=exc.msg,
            severity="high",
            suggestion=COMMON_ERROR_GUIDANCE.get(
                issue_type, "Review the syntax near this line."
            ),
            confidence=1.0,
            parser_message=exc.msg,
        )
        tokens = _safe_tokens(code)
        missing_colons = _missing_colon_checks(tokens)
        matching_colon = next(
            (item for item in missing_colons if item.line == syntax_issue.line),
            None,
        )
        if matching_colon:
            matching_colon.parser_message = exc.msg
            matching_colon.parser_error_type = issue_type
            if "expected ':'" not in exc.msg.lower():
                matching_colon.message += (
                    f" Parser also reported {issue_type}: {exc.msg}"
                )
            issues = missing_colons
        else:
            issues = [syntax_issue, *missing_colons]
        issues.extend(_builtin_typo_checks(tokens))
        return _analysis_result(issues, source_lines, ast_available=False)
    except Exception as exc:
        issue = AnalysisIssue(
            type=exc.__class__.__name__,
            line=None,
            column=None,
            message=str(exc),
            severity="high",
            suggestion="Review the code structure.",
            confidence=1.0,
        )
        return _analysis_result([issue], source_lines, ast_available=False)

    issues = _ast_static_checks(tree, code)
    issues.extend(_undefined_name_checks(tree, code))
    return _analysis_result(issues, source_lines, ast_available=True)


def _analysis_result(issues, source_lines, ast_available):
    issues = _deduplicate_issues(issues)
    issues.sort(
        key=lambda issue: (
            issue.line if issue.line is not None else float("inf"),
            issue.column if issue.column is not None else float("inf"),
            issue.type,
        )
    )
    serialized = []
    for issue in issues:
        item = asdict(issue)
        code_line = (
            source_lines[issue.line - 1]
            if issue.line and 0 < issue.line <= len(source_lines)
            else ""
        )
        item.update(
            {
                "code_line": code_line,
                "original_code_line": code_line,
                "description": issue.message,
                "suggested_correction": issue.suggestion,
            }
        )
        serialized.append(item)
    count = len(serialized)
    return {
        "is_valid": count == 0,
        "issues": serialized,
        "summary": (
            f"{count} potential issue(s) detected."
            if count
            else "The code parses successfully and no basic static issues were found."
        ),
        "ast_available": ast_available,
    }


def _deduplicate_issues(issues):
    unique = []
    seen = set()
    for issue in issues:
        key = (issue.type, issue.line, issue.column, issue.message)
        if key not in seen:
            seen.add(key)
            unique.append(issue)
    return unique


def _ast_static_checks(tree: ast.AST, code: str) -> List[AnalysisIssue]:
    issues = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Div):
            if isinstance(node.right, ast.Constant) and node.right.value == 0:
                issues.append(
                    AnalysisIssue(
                        "ZeroDivisionError",
                        node.lineno,
                        node.col_offset + 1,
                        "Constant zero is used as a divisor.",
                        "high",
                        COMMON_ERROR_GUIDANCE["ZeroDivisionError"],
                        0.98,
                    )
                )
        if isinstance(node, ast.ImportFrom) and node.module is None:
            issues.append(
                AnalysisIssue(
                    "ImportError",
                    node.lineno,
                    node.col_offset + 1,
                    "Relative import detected; ensure it is used inside a package.",
                    "medium",
                    COMMON_ERROR_GUIDANCE["ImportError"],
                    0.85,
                )
            )
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append(
                AnalysisIssue(
                    "BareExcept",
                    node.lineno,
                    node.col_offset + 1,
                    "A bare except catches all exceptions, including system exits.",
                    "medium",
                    "Catch a specific exception type such as Exception or ValueError.",
                    0.98,
                )
            )
    issues.extend(_unused_names(tree))
    return issues


def _unused_names(tree: ast.AST) -> List[AnalysisIssue]:
    issues = []
    assignments = {}
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                assignments.setdefault(node.id, node)
            elif isinstance(node.ctx, ast.Load):
                used.add(node.id)
    declared = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    declared.update(
        alias.asname or alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    )
    for name, node in assignments.items():
        if (
            name not in used
            and name not in declared
            and not name.startswith("_")
            and not hasattr(builtins, name)
        ):
            issues.append(
                AnalysisIssue(
                    "UnusedVariable",
                    getattr(node, "lineno", None),
                    getattr(node, "col_offset", 0) + 1,
                    f"Variable '{name}' appears assigned but not used.",
                    "low",
                    "Remove it if unnecessary or use it in the intended logic.",
                    0.72,
                )
            )
    return issues


def _undefined_name_checks(tree: ast.AST, code: str) -> List[AnalysisIssue]:
    try:
        module_symbols = symtable.symtable(code, "<user-code>", "exec")
    except SyntaxError:
        return []

    module_names = {
        symbol.get_name()
        for symbol in module_symbols.get_symbols()
        if symbol.is_assigned()
    }
    nodes_by_name = {}
    call_nodes_by_name = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            nodes_by_name.setdefault(node.id, node)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            call_nodes_by_name.setdefault(node.func.id, node.func)

    issues = []
    reported = set()
    for scope in _walk_symbol_tables(module_symbols):
        for symbol in scope.get_symbols():
            name = symbol.get_name()
            if (
                symbol.is_global()
                and symbol.is_referenced()
                and not symbol.is_assigned()
                and name not in module_names
                and not hasattr(builtins, name)
                and name in nodes_by_name
                and name not in reported
            ):
                node = call_nodes_by_name.get(name, nodes_by_name[name])
                likely_builtin = (
                    _likely_builtin_typo(name) if name in call_nodes_by_name else None
                )
                if likely_builtin:
                    replacement, confidence = likely_builtin
                    message = (
                        f"Function '{name}' is not defined; it may be a misspelling "
                        f"of '{replacement}'."
                    )
                    suggestion = f"Replace '{name}' with '{replacement}'."
                    fix_kind = "replace_name"
                else:
                    message = f"Name '{name}' is not defined."
                    suggestion = COMMON_ERROR_GUIDANCE["NameError"]
                    replacement = None
                    confidence = 0.96
                    fix_kind = None
                issues.append(
                    AnalysisIssue(
                        "NameError",
                        node.lineno,
                        node.col_offset + 1,
                        message,
                        "high",
                        suggestion,
                        confidence,
                        fix_kind,
                        replacement,
                        name=name,
                    )
                )
                reported.add(name)
    return issues


def _safe_tokens(code):
    tokens = []
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            tokens.append(token)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    return tokens


def _significant_tokens(tokens):
    ignored = {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
        tokenize.ENCODING,
    }
    return [token for token in tokens if token.type not in ignored]


def _logical_statements(tokens):
    statements = []
    current = []
    for token in tokens:
        if token.type == tokenize.NEWLINE:
            if current:
                statements.append(current)
                current = []
        elif token.type in (
            tokenize.COMMENT,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.NL,
            tokenize.ENDMARKER,
            tokenize.ENCODING,
        ):
            continue
        else:
            current.append(token)
    if current:
        statements.append(current)
    return statements


def _header_keyword(tokens):
    names = [token.string for token in tokens if token.type == tokenize.NAME]
    if not names:
        return None
    if names[0] == "async" and len(names) > 1:
        return names[1] if names[1] in {"for", "def"} else None
    return names[0] if names[0] in _COMPOUND_HEADERS else None


def _has_top_level_colon(tokens):
    depth = 0
    for token in tokens:
        if token.type != tokenize.OP:
            continue
        if token.string in "([{":
            depth += 1
        elif token.string in ")]}":
            depth = max(0, depth - 1)
        elif token.string == ":" and depth == 0:
            return True
    return False


def _missing_colon_checks(tokens):
    issues = []
    for statement in _logical_statements(tokens):
        keyword = _header_keyword(statement)
        if keyword is None or _has_top_level_colon(statement):
            continue
        line = statement[0].start[0]
        description = f"Missing colon after the '{keyword}' statement header."
        suggestion = f"Add a colon after the '{keyword}' statement header."
        issues.append(
            AnalysisIssue(
                "SyntaxError",
                line,
                statement[0].start[1] + 1,
                description,
                "high",
                suggestion,
                0.96,
                "missing_colon",
            )
        )
    return issues


def _builtin_typo_checks(tokens):
    significant = _significant_tokens(tokens)
    defined_names = _token_defined_names(significant)
    call_names = set()
    for index, token in enumerate(significant[:-1]):
        if (
            token.type == tokenize.NAME
            and significant[index + 1].type == tokenize.OP
            and significant[index + 1].string == "("
            and (index == 0 or significant[index - 1].string != ".")
            and (index == 0 or significant[index - 1].string not in {"def", "class"})
        ):
            call_names.add(token.string)

    issues = []
    for name in sorted(call_names - defined_names):
        if hasattr(builtins, name):
            continue
        likely_builtin = _likely_builtin_typo(name)
        if not likely_builtin:
            continue
        replacement, confidence = likely_builtin
        token = next(
            token
            for index, token in enumerate(significant[:-1])
            if token.type == tokenize.NAME
            and token.string == name
            and significant[index + 1].type == tokenize.OP
            and significant[index + 1].string == "("
            and (index == 0 or significant[index - 1].string != ".")
        )
        line = token.start[0]
        issues.append(
            AnalysisIssue(
                "NameError",
                line,
                token.start[1] + 1,
                f"Function '{name}' is undefined or misspelled; it is likely "
                f"intended to be '{replacement}'.",
                "high",
                f"Replace '{name}' with '{replacement}'.",
                confidence,
                "replace_name",
                replacement,
                name=name,
            )
        )
    return issues


def _token_defined_names(tokens):
    defined = set()
    for index, token in enumerate(tokens):
        if token.type != tokenize.NAME:
            continue
        if token.string in {"def", "class"}:
            if index + 1 < len(tokens) and tokens[index + 1].type == tokenize.NAME:
                defined.add(tokens[index + 1].string)
            if token.string == "def":
                defined.update(_function_parameters(tokens, index + 1))
        elif token.string == "import":
            cursor = index + 1
            while cursor < len(tokens) and tokens[cursor].type == tokenize.NAME:
                defined.add(tokens[cursor].string)
                cursor += 1
                if cursor < len(tokens) and tokens[cursor].string == ".":
                    cursor += 1
                elif cursor < len(tokens) and tokens[cursor].string == ",":
                    cursor += 1
                else:
                    break
        elif token.string == "as" and index + 1 < len(tokens):
            if tokens[index + 1].type == tokenize.NAME:
                defined.add(tokens[index + 1].string)
        elif token.string == "for":
            cursor = index + 1
            while cursor < len(tokens) and tokens[cursor].string != "in":
                if tokens[cursor].type == tokenize.NAME:
                    defined.add(tokens[cursor].string)
                cursor += 1
        elif (
            index + 1 < len(tokens)
            and tokens[index + 1].type == tokenize.OP
            and tokens[index + 1].string == "="
        ):
            defined.add(token.string)
    return defined


def _function_parameters(tokens, def_index):
    open_index = next(
        (
            index
            for index in range(def_index + 1, len(tokens))
            if tokens[index].string in {"(", "NEWLINE"}
        ),
        None,
    )
    if open_index is None or tokens[open_index].string != "(":
        return set()
    parameters = set()
    depth = 1
    segment = []
    for token in tokens[open_index + 1 :]:
        if token.string == "(":
            depth += 1
        elif token.string == ")":
            depth -= 1
            if depth == 0:
                _add_parameter_segment(parameters, segment)
                break
        if depth == 1 and token.string == ",":
            _add_parameter_segment(parameters, segment)
            segment = []
        else:
            segment.append(token)
    return parameters


def _add_parameter_segment(parameters, segment):
    for token in segment:
        if token.type == tokenize.NAME:
            parameters.add(token.string)
            return


def _likely_builtin_typo(name):
    if len(name) < 3:
        return None
    matches = difflib.get_close_matches(
        name, _CALLABLE_BUILTINS, n=1, cutoff=_BUILTIN_TYPO_CUTOFF
    )
    if not matches:
        return None
    replacement = matches[0]
    ratio = difflib.SequenceMatcher(None, name, replacement).ratio()
    return replacement, round(min(0.98, 0.84 + max(0.0, ratio - 0.76) * 0.6), 2)


def apply_static_corrections(code: str, issues: list) -> str:
    """Apply only high-confidence token/colon corrections identified by analysis."""
    lines = code.splitlines(keepends=True)
    if code and not lines:
        lines = [code]
    for issue in issues:
        line_number = issue.get("line")
        if not line_number or line_number > len(lines):
            continue
        index = line_number - 1
        line = lines[index]
        body = line.rstrip("\r\n")
        ending = line[len(body) :]
        if issue.get("fix_kind") == "replace_name" and issue.get("replacement"):
            target_name = issue.get("name")
            tokens = _significant_tokens(_safe_tokens(body))
            for token_index, token in enumerate(tokens[:-1]):
                if (
                    token.type == tokenize.NAME
                    and token.string == target_name
                    and tokens[token_index + 1].type == tokenize.OP
                    and tokens[token_index + 1].string == "("
                    and (
                        token_index == 0
                        or tokens[token_index - 1].string != "."
                    )
                ):
                    start, end = token.start[1], token.end[1]
                    body = body[:start] + issue["replacement"] + body[end:]
                    break
        elif issue.get("fix_kind") == "missing_colon":
            line_tokens = [
                token
                for token in _logical_statements(_safe_tokens(body))
                if token and token[0].start[0] == 1
            ]
            if (
                not line_tokens
                or _header_keyword(line_tokens[0]) is None
                or _has_top_level_colon(line_tokens[0])
            ):
                continue
            comment = re.search(r"\s+#", body)
            code_end = comment.start() if comment else len(body)
            header = body[:code_end].rstrip()
            if header and not header.endswith(":"):
                body = header + ":" + body[code_end:]
        lines[index] = body + ending
    return "".join(lines)


def _walk_symbol_tables(table):
    yield table
    for child in table.get_children():
        yield from _walk_symbol_tables(child)
