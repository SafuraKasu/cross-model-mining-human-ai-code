"""Code-to-feature extraction for the Human vs AI Code Mining project.

Every snippet is dedented and stripped of blank edge lines first.
ast.parse is attempted on every snippet: if it fails, parseable=False,
parse-free features are still computed and AST features are NaN.
"""
import ast, io, keyword, textwrap, tokenize, warnings
import numpy as np

warnings.filterwarnings("ignore", category=SyntaxWarning)

NAN = float("nan")
PARSE_FREE = ["loc", "avg_line_length", "line_length_variability", "blank_line_density",
              "comment_density", "avg_identifier_length", "identifier_diversity"]
AST_BASED = ["cyclomatic_complexity", "max_nesting_depth", "branch_density", "loop_density",
             "function_count", "avg_function_length", "function_call_density", "ast_depth"]
FEATURE_COLUMNS = PARSE_FREE + AST_BASED

NEST = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try)
BRANCH = (ast.If, ast.IfExp)
LOOP = (ast.For, ast.AsyncFor, ast.While)
FUNC = (ast.FunctionDef, ast.AsyncFunctionDef)


def clean(code):
    """Dedent and drop blank lines at the start/end. Returns a list of lines."""
    lines = textwrap.dedent(code).splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def get_tokens(code):
    """Tokens of the code; if tokenizing fails midway, keep what was read."""
    tokens = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(code).readline):
            tokens.append(t)
    except Exception:
        pass
    return tokens


# Features from text and tokens (computed even if parsing fails)
def count_source_lines(lines):
    """Non-blank lines that are not comment-only."""
    return sum(1 for l in lines if l.strip() and not l.strip().startswith("#"))


def line_lengths(lines):
    """Length of each non-blank line, ignoring indentation."""
    return [len(l.strip()) for l in lines if l.strip()]


def average_line_length(lines):
    return float(np.mean(line_lengths(lines)))


def line_length_variability(lines):
    return float(np.std(line_lengths(lines)))


def blank_line_density(lines):
    return sum(1 for l in lines if not l.strip()) / len(lines)


def comment_density(lines, tokens):
    """Lines with a # comment / non-blank lines (docstrings are not comments)."""
    comment_lines = {t.start[0] for t in tokens if t.type == tokenize.COMMENT}
    return len(comment_lines) / len(line_lengths(lines))


def identifiers(tokens):
    return [t.string for t in tokens if t.type == tokenize.NAME and not keyword.iskeyword(t.string)]


def average_identifier_length(tokens):
    names = identifiers(tokens)
    return float(np.mean([len(n) for n in names])) if names else NAN


def identifier_diversity(tokens):
    names = identifiers(tokens)
    return len(set(names)) / len(names) if names else NAN


# Features that need a successful parse
def count_nodes(nodes, types):
    return sum(1 for n in nodes if isinstance(n, types))


def cyclomatic_complexity(nodes):
    """1 + if/ternary/for/while/except/comprehension + (operands-1) for each and/or."""
    cc = 1
    for n in nodes:
        if isinstance(n, BRANCH + LOOP + (ast.ExceptHandler, ast.comprehension)):
            cc += 1
        elif isinstance(n, ast.BoolOp):
            cc += len(n.values) - 1
    return cc


def max_nesting_depth(node, depth=0):
    """
    Deepest nesting of if/for/while/try.

    A nested ast.If is treated as an `elif` only when it is the
    sole statement in the parent If's orelse block.
    """
    best = depth

    for child in ast.iter_child_nodes(node):

        if isinstance(child, NEST):
            is_elif = (
                isinstance(node, ast.If)
                and isinstance(child, ast.If)
                and len(node.orelse) == 1
                and node.orelse[0] is child
            )

            child_depth = depth if is_elif else depth + 1
        else:
            child_depth = depth

        best = max(
            best,
            max_nesting_depth(child, child_depth)
        )

    return best


def ast_depth(node):
    """Longest root-to-leaf path in the AST (Module = 1)."""
    kids = [c for c in ast.iter_child_nodes(node) if not isinstance(c, ast.expr_context)]
    return 1 + max((ast_depth(c) for c in kids), default=0)


def average_function_length(nodes):
    spans = [n.end_lineno - n.lineno + 1 for n in nodes if isinstance(n, FUNC)]
    return float(np.mean(spans)) if spans else NAN


# Entry point: one snippet in, one row of features out
def extract_features(code):
    """Return one dict with 'parseable' + all features for one implementation."""
    row = {"parseable": False}
    row.update({c: NAN for c in FEATURE_COLUMNS})
    if not isinstance(code, str) or not code.strip():
        return row
    lines = clean(code)
    text = "\n".join(lines)
    tokens = get_tokens(text)

    row.update(loc=count_source_lines(lines),
               avg_line_length=average_line_length(lines),
               line_length_variability=line_length_variability(lines),
               blank_line_density=blank_line_density(lines),
               comment_density=comment_density(lines, tokens),
               avg_identifier_length=average_identifier_length(tokens),
               identifier_diversity=identifier_diversity(tokens))
    try:
        tree = ast.parse(text)
    except Exception:           # SyntaxError, ValueError, RecursionError ...
        return row
    row["parseable"] = True
    try:
        nodes = list(ast.walk(tree))
        loc = row["loc"] or NAN  # avoid dividing by 0 for comment-only code
        row.update(cyclomatic_complexity=cyclomatic_complexity(nodes),
                   max_nesting_depth=max_nesting_depth(tree),
                   branch_density=count_nodes(nodes, BRANCH) / loc,
                   loop_density=count_nodes(nodes, LOOP) / loc,
                   function_count=count_nodes(nodes, FUNC),
                   avg_function_length=average_function_length(nodes),
                   function_call_density=count_nodes(nodes, ast.Call) / loc,
                   ast_depth=ast_depth(tree))
    except RecursionError:      # absurdly deep code: keep AST features as NaN
        pass
    return row
