"""Prototype engine: structural profile + archetype + rule-based review guidance.

No ML and no retrieval. Every message comes from a fixed rule with a stated trigger, a verbatim
quote from official Python guidance, a review question and a caveat.

Two kinds of rule:
  practice : deterministic AST / token check against an explicit official statement (PEP 8, PEP 20,
             PEP 257, PEP 484, the Python tutorial). Gives the "good parts" and most recommendations.
  corpus   : "unusual compared with our corpus" (percentile of the pooled discovery data) combined
             with a general principle (PEP 20). There is NO official numeric threshold for nesting,
             complexity or function count, so the cut-off comes from our data and says so.
Reads one frozen bundle: data/prototype_bundle.json (written by Cell A).
"""
import ast, json, os, re, sys, textwrap
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_HERE, "..", "src"), "src"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
import feature_engineering as fe

SOURCES = ["human", "chatgpt", "deepseek", "qwen"]
LABEL = {"human": "Human", "chatgpt": "ChatGPT", "deepseek": "DeepSeek", "qwen": "Qwen"}
SHOW_PROMPTS = 5

# Official guidance: verbatim quotes (each one was checked against the source text).
G = {
    "line_len": ("PEP 8 · Maximum Line Length", "Limit all lines to a maximum of 79 characters."),
    "name_func": ("PEP 8 · Function and Variable Names", "Function names should be lowercase, with words separated by underscores as necessary to improve readability."),
    "none_cmp": ("PEP 8 · Programming Recommendations", "Comparisons to singletons like None should always be done with is or is not, never the equality operators."),
    "bare_except": ("PEP 8 · Programming Recommendations", "mention specific exceptions whenever possible instead of using a bare except: clause"),
    "bool_cmp": ("PEP 8 · Programming Recommendations", "Don't compare boolean values to True or False using =="),
    "ret_consistent": ("PEP 8 · Programming Recommendations", "Either all return statements in a function should return an expression, or none of them should."),
    "isinstance": ("PEP 8 · Programming Recommendations", "Object type comparisons should always use isinstance() instead of comparing types directly"),
    "lambda": ("PEP 8 · Programming Recommendations", "Always use a def statement instead of an assignment statement that binds a lambda expression directly to an identifier"),
    "inline_comment": ("PEP 8 · Inline Comments", "Inline comments are unnecessary and in fact distracting if they state the obvious."),
    "pep257_all": ("PEP 257 · What is a Docstring?", "all functions and classes exported by a module should also have docstrings."),
    "pep257_oneline": ("PEP 257 · One-line Docstrings", "The docstring is a phrase ending in a period."),
    "flat": ("PEP 20 · The Zen of Python", "Flat is better than nested."),
    "simple": ("PEP 20 · The Zen of Python", "Simple is better than complex."),
    "readability": ("PEP 20 · The Zen of Python", "Readability counts."),
    "pep484_nongoal": ("PEP 484 · Non-goals", "the authors have no desire to ever make type hints mandatory, even by convention."),
    "tut_default": ("Python tutorial · 4.9.1 Default Argument Values", "The default value is evaluated only once. This makes a difference when the default is a mutable object such as a list, dictionary, or instances of most classes."),
    "tut_with": ("Python tutorial · 7.2 Reading and writing files", "It is good practice to use the with keyword when dealing with file objects."),
}


def guidance(key):
    src, quote = G[key]
    return {"source": src, "quote": quote}


# Bundle + corpus helpers
def load_bundle(path=None):
    cands = [path] if path else ["data/prototype_bundle.json", os.path.join(_HERE, "..", "data", "prototype_bundle.json")]
    for c in cands:
        if c and os.path.exists(c):
            with open(c) as fh:
                return json.load(fh)
    raise FileNotFoundError("prototype_bundle.json not found: run Cell A first")


def corpus_percentile(bundle, feat, value):
    """Mid-rank percentile (0-1) of `value` within the pooled discovery corpus."""
    grid = np.asarray(bundle["grid"][feat], dtype=float)
    lo = np.searchsorted(grid, value, side="left")
    hi = np.searchsorted(grid, value, side="right")
    return float((lo + hi) / 2 / len(grid))


def band(p):
    if p < 0.10:
        return "among the lowest"
    if p < 0.35:
        return "below typical"
    if p <= 0.65:
        return "typical"
    if p <= 0.90:
        return "above typical"
    return "among the highest"


def bin_label(spec, v):
    """Frozen zero-aware bins (section 11.1): none / light / heavy."""
    if spec["scheme"] in ("zero_split", "presence"):
        if v == 0:
            return "none"
        if spec["scheme"] == "presence":
            return "present"
        return "light" if v <= spec["edges"][0] else "heavy"
    return None

def rule_bin_label(spec, v):
    """Reproduce the exact section 11 association-rule labels."""
    if v is None or v != v:
        return None

    scheme = spec["scheme"]
    edges = spec["edges"]

    if scheme == "presence":
        return "none" if v == 0 else "present"

    if scheme == "zero_split":
        if v == 0:
            return "none"
        return "low" if v <= edges[0] else "high"

    if scheme == "terciles":
        if v <= edges[0]:
            return "low"
        if v <= edges[1]:
            return "medium"
        return "high"

    # median split
    return "low" if v <= edges[0] else "high"


# Facts from the pasted code (AST + lines)
SNAKE = re.compile(r"^_*[a-z][a-z0-9_]*$|^_+$")
CONST = re.compile(r"^[A-Z][A-Z0-9_]*$")
FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
MUTABLE_NODES = (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)


def _own_nodes(func):
    """Nodes of one function body, not descending into nested functions, lambdas or classes."""
    out, stack = [], list(func.body)
    while stack:
        n = stack.pop()
        out.append(n)
        for c in ast.iter_child_nodes(n):
            if not isinstance(c, FUNCS + (ast.ClassDef, ast.Lambda)):
                stack.append(c)
    return out


def collect_facts(tree, text):
    parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
    funcs = [n for n in ast.walk(tree) if isinstance(n, FUNCS)]
    f = {"n_funcs": len(funcs), "n_classes": sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree))}
    f["toplevel_other"] = sum(not isinstance(n, FUNCS + (ast.ClassDef, ast.Import, ast.ImportFrom)) and not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant)) for n in tree.body)

    # docstrings (public functions only)
    public = [x for x in funcs if not x.name.startswith("_")]
    f["public_funcs"] = [x.name for x in public]
    f["missing_doc"] = [x.name for x in public if not ast.get_docstring(x)]
    one = [(x.name, ast.get_docstring(x)) for x in public if ast.get_docstring(x) and "\n" not in ast.get_docstring(x)]
    f["oneline_docs"] = len(one)
    f["oneline_no_period"] = [n for n, d in one if not d.rstrip().endswith(".")]

    # lines
    lines = text.splitlines()
    long_lines = [(i + 1, len(l)) for i, l in enumerate(lines) if len(l) > 79]
    f["long_lines"] = long_lines

    # names
    bad_names, n_names = [], 0
    def _chk(name, module_level=False):
        nonlocal n_names
        n_names += 1
        if SNAKE.match(name) or (module_level and CONST.match(name)):
            return
        if name not in bad_names:
            bad_names.append(name)
    for fn in funcs:
        _chk(fn.name)
        a = fn.args
        for arg in a.posonlyargs + a.args + a.kwonlyargs + ([a.vararg] if a.vararg else []) + ([a.kwarg] if a.kwarg else []):
            _chk(arg.arg)
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            _chk(n.id, module_level=isinstance(parents.get(n), ast.Assign) and isinstance(parents.get(parents.get(n)), ast.Module))
    f["bad_names"], f["n_names"] = bad_names, n_names

    # comparisons
    none_eq, bool_eq, none_is, type_cmp = [], [], 0, []
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare):
            operands = [n.left] + n.comparators
            for op, a, b in zip(n.ops, operands[:-1], operands[1:]):
                for side in (a, b):
                    if isinstance(side, ast.Constant):
                        if isinstance(op, (ast.Eq, ast.NotEq)):
                            if side.value is None:
                                none_eq.append(n.lineno)
                            elif side.value is True or side.value is False:
                                bool_eq.append(n.lineno)
                        elif isinstance(op, (ast.Is, ast.IsNot)) and side.value is None:
                            none_is += 1
                if any(isinstance(s, ast.Call) and isinstance(s.func, ast.Name) and s.func.id == "type" for s in (a, b)):
                    type_cmp.append(n.lineno)
    f["none_eq"], f["bool_eq"], f["none_is"], f["type_cmp"] = none_eq, bool_eq, none_is, type_cmp

    # exceptions
    handlers = [h for n in ast.walk(tree) if isinstance(n, ast.Try) for h in n.handlers]
    f["n_handlers"] = len(handlers)
    f["bare_except"] = [h.lineno for h in handlers if h.type is None]

    # defaults
    n_def, mutable = 0, []
    for fn in funcs:
        for d in fn.args.defaults + [d for d in fn.args.kw_defaults if d is not None]:
            n_def += 1
            if isinstance(d, MUTABLE_NODES) or (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id in ("list", "dict", "set")):
                mutable.append((fn.name, d.lineno))
    f["n_defaults"], f["mutable_defaults"] = n_def, mutable

    # open() without with
    open_with, open_bare = 0, []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "open":
            p = parents.get(n)
            if isinstance(p, ast.withitem) and p.context_expr is n:
                open_with += 1
            else:
                open_bare.append(n.lineno)
    f["open_with"], f["open_bare"] = open_with, open_bare

    # lambda assigned to a name
    f["lambda_assign"] = [n.lineno for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign)) and isinstance(getattr(n, "value", None), ast.Lambda)]

    # returns
    ret_incons, n_returns = [], 0
    for fn in funcs:
        rets = [n for n in _own_nodes(fn) if isinstance(n, ast.Return)]
        n_returns += len(rets)
        bare = [r for r in rets if r.value is None]
        expr = [r for r in rets if r.value is not None]
        if bare and expr:
            ret_incons.append((fn.name, bare[0].lineno))
    f["ret_inconsistent"], f["n_returns"] = ret_incons, n_returns

    # type hints
    f["has_hints"] = any(a.annotation for fn in funcs for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs) or any(fn.returns for fn in funcs)
    return f


# Rules.  practice rules: fn(facts) -> (observation | None, good_text | None)
#         corpus rules  : fn(ctx)   -> observation | None      (ctx has feats + percentiles)
def _lines_txt(lines, k=3):
    ls = sorted(set(lines))
    return "line " + ", ".join(map(str, ls[:k])) + ("…" if len(ls) > k else "") if len(ls) == 1 else "lines " + ", ".join(map(str, ls[:k])) + ("…" if len(ls) > k else "")


def r_docstring(f):
    if not f["public_funcs"]:
        return None, None
    if f["missing_doc"]:
        return f"No docstring on: {', '.join(f['missing_doc'][:4])}.", None
    return None, "Every public function has a docstring."

def r_docstring_period(f):
    if not f["oneline_docs"]:
        return None, None
    if f["oneline_no_period"]:
        return f"The one-line docstring of {', '.join(f['oneline_no_period'][:3])} does not end with a period.", None
    return None, "One-line docstrings are phrases ending in a period."

def r_line_length(f):
    ll = f["long_lines"]
    if ll:
        longest = max(ll, key=lambda t: t[1])
        return f"{len(ll)} line(s) exceed 79 characters (longest: {longest[1]} on line {longest[0]}).", None
    return None, "All lines are within 79 characters."

def r_naming(f):
    if not f["n_names"]:
        return None, None
    if f["bad_names"]:
        return f"Names not in lowercase_with_underscores: {', '.join(f['bad_names'][:5])}.", None
    return None, "Function and variable names are lowercase with underscores."

def r_none_cmp(f):
    if f["none_eq"]:
        return f"None is compared with == or != ({_lines_txt(f['none_eq'])}).", None
    if f["none_is"]:
        return None, "None is compared with is / is not."
    return None, None

def r_bool_cmp(f):
    if f["bool_eq"]:
        return f"A boolean is compared with == True / False ({_lines_txt(f['bool_eq'])}).", None
    return None, None

def r_bare_except(f):
    if f["bare_except"]:
        return f"A bare except: clause ({_lines_txt(f['bare_except'])}).", None
    if f["n_handlers"]:
        return None, "Exceptions are caught by specific type."
    return None, None

def r_mutable_default(f):
    if f["mutable_defaults"]:
        n, ln = f["mutable_defaults"][0]
        return f"A mutable default argument in {n}() (line {ln}).", None
    if f["n_defaults"]:
        return None, "Default argument values are immutable."
    return None, None

def r_open_with(f):
    if f["open_bare"]:
        return f"A file is opened without a with block ({_lines_txt(f['open_bare'])}).", None
    if f["open_with"]:
        return None, "Files are opened with a with block."
    return None, None

def r_type_cmp(f):
    if f["type_cmp"]:
        return f"A type is compared directly ({_lines_txt(f['type_cmp'])}).", None
    return None, None

def r_lambda(f):
    if f["lambda_assign"]:
        return f"A lambda is assigned to a name ({_lines_txt(f['lambda_assign'])}).", None
    return None, None

def r_returns(f):
    if f["ret_inconsistent"]:
        n, ln = f["ret_inconsistent"][0]
        return f"{n}() mixes a bare return with returns that give a value (line {ln}).", None
    if f["n_returns"] >= 2:
        return None, "Return statements are consistent."
    return None, None

def r_hints(f):
    return None, ("Type hints are used (optional in Python)." if f["has_hints"] else None)


# id, priority (1 = look first), guidance key, review question, caveat, function
PRACTICE = [
    ("MUTABLE_DEFAULT", 1, "tut_default", "Could the default be None, with the list or dict created inside the function?", "A shared default is occasionally intended, but it is rarely obvious to the next reader.", r_mutable_default),
    ("BARE_EXCEPT", 1, "bare_except", "Which exception types can the try block really raise? Name those.", "A deliberate catch-all at a program boundary can be acceptable; it should be a conscious choice.", r_bare_except),
    ("DOCSTRING", 2, "pep257_all", "Would a one-line summary of what the function returns help the next reader?", "Short private helpers may reasonably omit a docstring.", r_docstring),
    ("NONE_COMPARE", 2, "none_cmp", "Can the comparison use is None / is not None?", "The two forms behave the same for most values, but is makes the intent explicit.", r_none_cmp),
    ("OPEN_WITH", 2, "tut_with", "Could a with block close the file even if an error occurs?", "A snippet may close the file elsewhere; a with block makes that automatic.", r_open_with),
    ("LINE_LENGTH", 3, "line_len", "Could the long line be split, or part of the expression be given a name?", "Check whether your project or team agreed a different limit.", r_line_length),
    ("NAMING", 3, "name_func", "Can the names be renamed to lowercase_with_underscores?", "Names imposed by an external library or API may have to stay as they are.", r_naming),
    ("BOOL_COMPARE", 3, "bool_cmp", "Can the condition use the value directly (if flag:)?", "Comparing to True can be intentional when the value might not be a real bool.", r_bool_cmp),
    ("TYPE_COMPARE", 3, "isinstance", "Would isinstance() express the same check?", "Exact type checks are sometimes intended; isinstance also accepts subclasses.", r_type_cmp),
    ("LAMBDA_ASSIGN", 3, "lambda", "Would a def give the function a name in tracebacks?", "A lambda passed directly as an argument is fine; the issue is binding it to a name.", r_lambda),
    ("RETURN_CONSISTENT", 3, "ret_consistent", "Should the bare return say return None, so every path is explicit?", "Early exits that return nothing are common in functions that only have side effects.", r_returns),
    ("DOCSTRING_PERIOD", 4, "pep257_oneline", "Does the summary read as one complete phrase ending in a period?", "This is a small style detail.", r_docstring_period),
    ("TYPE_HINTS", 9, "pep484_nongoal", "", "", r_hints),   # good part only
]


def _than(p):
    """'nearly all' or 'about N% of' (a mid-rank of 0.998 should not read as 100%)."""
    return "nearly all" if p >= 0.995 else f"about {p*100:.0f}% of"


def c_nesting(c):
    v, p = c["feats"]["max_nesting_depth"], c["pct"]["max_nesting_depth"]
    if v >= 3 and p >= 0.95:
        return f"Nesting depth {int(v)} is deeper than {_than(p)} corpus solutions."

def c_complexity(c):
    v, p = c["feats"]["cyclomatic_complexity"], c["pct"]["cyclomatic_complexity"]
    if v >= 6 and p >= 0.95:
        return f"{int(v)} decision paths is more than {_than(p)} corpus solutions."

def c_helpers(c):
    v, p = c["feats"]["function_count"], c["pct"]["function_count"]
    if v >= 3 and p >= 0.95:
        return f"{int(v)} functions are defined, more than {_than(p)} corpus solutions."

def c_long_function(c):
    v, p = c["feats"]["avg_function_length"], c["pct"]["avg_function_length"]
    if v is not None and v == v and v >= 20 and p >= 0.95:
        return f"The average function is {v:.0f} lines, longer than {_than(p)} corpus solutions."

def c_comments(c):
    v, p = c["feats"]["comment_density"], c["pct"]["comment_density"]
    if v is not None and v == v and v >= 0.2 and p >= 0.90:
        return f"About {v*100:.0f}% of lines carry a comment, more than {_than(p)} corpus solutions."


# id, priority, guidance key, review question, caveat, function
CORPUS = [
    ("NESTING_HIGH", 2, "flat", "Could guard clauses (early return / continue) or a helper function flatten the deepest block?", "Deep nesting is not incorrect, and some tasks need it. The cut-off comes from our corpus, not from an official threshold.", c_nesting),
    ("COMPLEXITY_HIGH", 2, "simple", "Which branches could be merged, simplified or moved into a named helper?", "Complexity can reflect a genuinely complex task. The cut-off comes from our corpus, not from an official threshold.", c_complexity),
    ("MANY_HELPERS", 3, "readability", "Does each helper have a clear, separate responsibility, or could some be merged?", "Splitting into helpers can improve readability or just add indirection. The cut-off comes from our corpus.", c_helpers),
    ("LONG_FUNCTION", 3, "readability", "Is there a natural place to split this function into named steps?", "Long functions are sometimes the clearest option. The cut-off comes from our corpus.", c_long_function),
    ("COMMENT_HEAVY", 4, "inline_comment", "Does each comment say why, or does it repeat what the code already says?", "Comments that explain intent are valuable. The cut-off comes from our corpus.", c_comments),
]

# Replicated patterns mined by the project

STUDY_QUESTIONS = {
    "loc":
        "Is the amount of code appropriate for this task, or could part of the solution be simplified or separated into clearer steps?",

    "avg_line_length":
        "Are the longer or shorter lines helping readability, or making the logic harder to scan?",

    "blank_line_density":
        "Do the blank lines separate meaningful stages of the solution?",

    "comment_density":
        "Do the comments explain intent and reasoning, rather than simply restating the code?",

    "avg_identifier_length":
        "Are the names descriptive enough for someone else to understand the solution without excessive verbosity?",

    "branch_density":
        "Is the conditional structure the clearest way to express the decisions in this task?",

    "loop_density":
        "Is the amount of iteration appropriate for the task, or could part of the logic be expressed more directly?",

    "max_nesting_depth":
        "Could guard clauses, early exits or helper functions make the control flow easier to follow?",
}


def _rule_items(feats, bundle):
    """Convert one pasted solution into the exact section 11 items."""
    items = set()

    for feat, spec in bundle["bins"].items():
        value = feats.get(feat)
        label = rule_bin_label(spec, value)

        if label is not None:
            items.add(f"{feat}={label}")

    return items


def matched_mined_patterns(feats, bundle, max_show=3):
    """Return holdout-replicated study rules instantiated by this code."""
    items = _rule_items(feats, bundle)
    matches = []

    for r in bundle.get("mined_rules", []):
        antecedent = set(r["antecedent"])
        consequent = r["consequent"]

        # The pasted code must contain the full observed pattern:
        # antecedent AND consequent.
        if antecedent.issubset(items) and consequent in items:
            consequence_feature = consequent.split("=", 1)[0]

            matches.append({
                **r,
                "question": STUDY_QUESTIONS.get(
                    consequence_feature,
                    "Does this combination of structural choices make sense for the task in front of you?"
                ),
                "caveat": (
                    "This is a recurring co-occurrence pattern, not a causal or quality claim. "
                    "It was discovered in one Python benchmark and then confirmed on its untouched holdout."
                ),
            })

    # If several overlapping rules match, show only the strongest few.
    matches.sort(
        key=lambda r: (r["holdout_lift"], r["holdout_support"]),
        reverse=True,
    )

    return matches[:max_show]

# Archetype
def _zvec(feats, bundle):
    p = bundle["preproc"]
    out = []
    for name in p["features"]:
        v = feats.get(name)
        if v is None or v != v:
            out.append(np.nan)
            continue
        if name in p["log1p"]:
            v = np.log1p(v)
        v = min(max(v, p["clip_lo"][name]), p["clip_hi"][name])
        out.append((v - p["mean"][name]) / p["std"][name])
    return np.array(out, dtype=float)


def nearest_archetypes(feats, bundle):
    x = _zvec(feats, bundle)
    mask = ~np.isnan(x)
    C = np.asarray(bundle["centers"], dtype=float)
    d = np.sqrt(np.mean((C[:, mask] - x[mask]) ** 2, axis=1))
    order = np.argsort(d)
    i1, i2 = int(order[0]), int(order[1])
    margin = float((d[i2] - d[i1]) / d[i2]) if d[i2] > 0 else 0.0
    ids = bundle["arch_ids"]
    return {"id": ids[i1], "name": bundle["arch_names"][ids[i1]], "second_id": ids[i2], "second_name": bundle["arch_names"][ids[i2]],
            "margin": margin, "ambiguous": margin < 0.10, "n_dims": int(mask.sum()), "of_dims": int(len(mask)),
            "typical": {k: bundle["arch_medians"][ids[i1]].get(k) for k in ("loc", "max_nesting_depth", "cyclomatic_complexity", "function_count")},
            "pct_rows": bundle["arch_pct_rows"][ids[i1]]}


def source_context(arch_id, bundle):
    enr = bundle["enrichment"][arch_id]
    over = sorted([(s, v) for s, v in enr.items() if v >= 1.5], key=lambda t: -t[1])
    under = sorted([(s, v) for s, v in enr.items() if v <= 0.5], key=lambda t: t[1])
    parts = []
    if over:
        parts.append("over-represented among " + ", ".join(f"{LABEL[s]} (×{v:.1f})" for s, v in over))
    if under:
        parts.append("rare among " + ", ".join(f"{LABEL[s]} (×{v:.2f})" for s, v in under))
    sentence = ("In our corpus, solutions in this archetype were " + "; ".join(parts) + ".") if parts else \
               "In our corpus, this archetype showed no strong source association (every source between ×0.5 and ×1.5)."
    return {"enrichment": enr, "sentence": sentence}


# Main entry point
PROFILE = [("loc", "Lines of code", "pct"), ("max_nesting_depth", "Nesting depth", "pct"), ("cyclomatic_complexity", "Decision paths", "pct"),
           ("function_count", "Functions defined", "pct"), ("function_call_density", "Calls per line", "pct"),
           ("branch_density", "Conditionals", "bin"), ("comment_density", "Comments", "bin"), ("blank_line_density", "Blank lines", "bin"),
           ("avg_identifier_length", "Name length", "pct")]


def select_prompts(prompts, k=SHOW_PROMPTS, corpus_slots=2):
    """Top-k prompts by priority, but reserve up to `corpus_slots` for corpus-relative prompts when they fired,
    so the learner sees both evidence types (official guidance and 'unusual for the corpus')."""
    practice = [p for p in prompts if p["kind"] == "practice"]
    corpus = [p for p in prompts if p["kind"] == "corpus"]
    take_c = corpus[:corpus_slots]
    take_p = practice[: k - len(take_c)]
    chosen = take_p + take_c
    if len(chosen) < k:                                    # fill any spare slots from what is left
        spare = [p for p in prompts if p not in chosen]
        chosen += spare[: k - len(chosen)]
    return sorted(chosen, key=lambda r: (r["priority"], r["order"]))


def analyze(code, bundle):
    if not isinstance(code, str) or not code.strip():
        return {"ok": False, "error": "Paste some Python code on the left."}
    feats = fe.extract_features(code)
    text = "\n".join(fe.clean(code))
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return {"ok": False, "error": f"The code does not parse (line {e.lineno}: {e.msg}). Fix the syntax and try again."}
    except Exception as e:                      # noqa: BLE001
        return {"ok": False, "error": f"The code could not be analysed ({type(e).__name__})."}
    if not any(not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)) for n in tree.body):
        return {"ok": False, "error": "There is no executable code to analyse (only comments or docstrings)."}
    facts = collect_facts(tree, text)

    notes = []
    if facts["n_funcs"] != 1 or facts["n_classes"] or facts["toplevel_other"]:
        notes.append("Our corpus consists of single-function solutions, so comparisons are rougher for scripts, classes or several functions.")

    pct = {f: corpus_percentile(bundle, f, feats[f]) for f in bundle["features"] if feats.get(f) is not None and feats[f] == feats[f]}
    ctx = {"feats": feats, "pct": {f: pct.get(f, 0.0) for f in bundle["features"]}}
    study_patterns = matched_mined_patterns(feats, bundle)

    profile = []
    for name, label, kind in PROFILE:
        v = feats.get(name)
        if v is None or v != v:
            profile.append({"label": label, "value": "n/a", "band": "undefined for this code", "pct": None})
            continue
        if kind == "bin" and name in bundle["bins"] and bin_label(bundle["bins"][name], v):
            b = bin_label(bundle["bins"][name], v)
            profile.append({"label": label, "value": f"{v:.2f}", "band": {"none": "none", "light": "some, light", "heavy": "some, heavy"}.get(b, b), "pct": None})
        else:
            shown = f"{v:.2f}" if isinstance(v, float) and abs(v - round(v)) > 1e-9 else str(int(round(v)))
            profile.append({"label": label, "value": shown, "band": band(pct[name]), "pct": pct[name]})

    good, prompts = [], []
    order = 0
    for rid, prio, gkey, question, caveat, fn in PRACTICE:
        obs, ok = fn(facts)
        order += 1
        if ok:
            good.append({"id": rid, "text": ok, **guidance(gkey)})
        if obs:
            prompts.append({"id": rid, "kind": "practice", "priority": prio, "order": order, "observation": obs,
                            "guidance": guidance(gkey), "question": question, "caveat": caveat})
    for rid, prio, gkey, question, caveat, fn in CORPUS:
        obs = fn(ctx)
        order += 1
        if obs:
            prompts.append({"id": rid, "kind": "corpus", "priority": prio, "order": order, "observation": obs,
                            "guidance": guidance(gkey), "question": question, "caveat": caveat})
    prompts.sort(key=lambda r: (r["priority"], r["order"]))
    shown = select_prompts(prompts)
    rest = [p for p in prompts if p not in shown]

    arch = nearest_archetypes(feats, bundle)
    context = source_context(arch["id"], bundle)
    return {"ok": True, "notes": notes, "features": feats, "profile": profile, "good_parts": good[:6],
            "prompts": shown, "more_prompts": rest, "study_patterns": study_patterns, "archetype": arch, "context": context,
            "source_medians": bundle["source_medians"], "fired": [p["id"] for p in prompts]}
