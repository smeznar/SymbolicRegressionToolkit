"""Check the test maps in ``tests/maps/`` and write dated copies to ``notes/test_maps/``.

A test map (``tests/maps/<dotted.module>.md``) says, per public function, what its tests check. Each
``## `` heading names one or more functions of the module (``SymbolLibrary.add_symbol``; for a package,
the names in its ``__all__``; a heading ending in a note in brackets, ``_repack (internal)``, is not
checked against the public names); each bullet
ends with ``→`` and the tests that check it, without the ``test_`` prefix (``add_symbol_invalid_raises``,
or one parametrized case: ``add_symbol_invalid_raises[bad-type]``, each in backticks). The line
``Tests: <path in backticks>`` names the test file. See CONTRIBUTING.md, "Writing tests".

The check reports references to tests or cases that don't exist, tests no bullet references, and
public functions without a section. The dated copy adds to each heading the date its code and its
newest test last changed (``git blame``), with ⚠ when the code changed later. ``index.md`` lists all
test files, problems and stale sections first.

Usage:
    python scripts/test_view.py [tests/maps/SRToolkit.utils.symbol_library.md ...] [--out notes/test_maps]

Exits with status 1 if a map has problems.
"""

import ast
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAPS = ROOT / "tests" / "maps"
UNCOMMITTED = date.max  # sorts after every real date
REF = re.compile(r"`([A-Za-z_]\w*)(?:\[([^\]]+)\])?`")
BUILDERS = ("__init__", "__post_init__")


def blame_dates(path: Path) -> dict[int, date]:
    """Map each line number of a file to the date it last changed (UNCOMMITTED if not committed)."""
    result = subprocess.run(["git", "blame", "--porcelain", "--", str(path)], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:  # untracked file
        return {}
    dates, times, line, sha = {}, {}, 0, ""
    for row in result.stdout.splitlines():
        if row.startswith("\t"):
            dates[line] = UNCOMMITTED if set(sha) == {"0"} else date.fromtimestamp(times[sha])
        elif row.startswith("author-time "):
            times[sha] = int(row.split()[1])
        else:
            parts = row.split()
            if len(parts) >= 3 and len(parts[0]) == 40:
                sha, line = parts[0], int(parts[2])
    return dates


def span_date(dates: dict[int, date], spans: list[tuple[int, int]]) -> date:
    """Newest date over line ranges; UNCOMMITTED for lines git does not know."""
    return max(dates.get(n, UNCOMMITTED) for s, e in spans for n in range(s, e + 1))


def module_spans(map_file: Path) -> tuple[Path, dict[str, list[tuple[Path, int, int]]]] | None:
    """The module a map is for, and each public name's ``(file, start, end)`` ranges; None if missing.

    For a package (``SRToolkit.bundle``), the public names are those in ``__init__.py``'s ``__all__``
    (and their methods), wherever in the package's files they are defined.
    """
    base = ROOT / map_file.stem.replace(".", "/")
    if base.with_suffix(".py").exists():
        file = base.with_suffix(".py")
        return file, {n: [(file, a, b) for a, b in r] for n, r in code_spans(file).items()}
    init = base / "__init__.py"
    if not init.exists():
        return None
    exported = next(
        (
            set(ast.literal_eval(node.value))
            for node in ast.parse(init.read_text()).body
            if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets)
        ),
        set(),
    )
    spans: dict[str, list[tuple[Path, int, int]]] = {}
    for file in sorted(base.glob("*.py")):
        for name, ranges in code_spans(file).items():
            if name.split(".")[0] in exported:
                spans.setdefault(name, []).extend((file, a, b) for a, b in ranges)
    return base, spans


def show(d: date) -> str:
    return "uncommitted" if d == UNCOMMITTED else d.isoformat()


def code_spans(module: Path) -> dict[str, list[tuple[int, int]]]:
    """Line ranges of each public function, method (``Class.method``) and class.

    A class covers its body without its methods, plus ``__init__`` and ``__post_init__``, which
    define how it is built and get no section of their own.
    """
    spans: dict[str, list[tuple[int, int]]] = {}

    def public(name: str) -> bool:
        return not name.startswith("_") or (name.endswith("__") and name not in BUILDERS)

    for node in ast.parse(module.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and public(node.name):
            spans[node.name] = [(node.lineno, node.end_lineno)]
        elif isinstance(node, ast.ClassDef) and public(node.name):
            own = [(node.lineno, node.end_lineno)]
            for m in node.body:
                if not isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) or m.name in BUILDERS:
                    continue
                if public(m.name):
                    spans[f"{node.name}.{m.name}"] = [(m.lineno, m.end_lineno)]
                own = [p for s, e in own for p in ((s, m.lineno - 1), (m.end_lineno + 1, e)) if p[0] <= p[1]]
            spans[node.name] = own
    return spans


def tests_of(test_file: Path) -> tuple[dict[str, tuple[tuple[int, int], set[str] | None]], set[str]]:
    """Each test (name without ``test_``) with its line range and case ids (None if unknown), and the
    names defined more than once (in different classes), which a map can't tell apart."""
    found, duplicates = {}, set()
    for node in ast.walk(ast.parse(test_file.read_text())):
        if not (isinstance(node, ast.FunctionDef) and node.name.startswith("test_")):
            continue
        ids: set[str] | None = set()
        for deco in node.decorator_list:
            if not (isinstance(deco, ast.Call) and ast.unparse(deco.func).endswith("parametrize")):
                continue
            listed = [kw.value for kw in deco.keywords if kw.arg == "ids"]
            values = deco.args[1] if len(deco.args) > 1 else None
            if listed and isinstance(listed[0], ast.List) and all(isinstance(e, ast.Constant) for e in listed[0].elts):
                ids |= {str(e.value) for e in listed[0].elts}
            elif (
                not listed
                and isinstance(values, ast.List)
                and all(isinstance(e, ast.Call) and ast.unparse(e.func).endswith("param") for e in values.elts)
            ):
                ids |= {str(ast.literal_eval(k.value)) for e in values.elts for k in e.keywords if k.arg == "id"}
            else:
                ids = None  # generated or default ids: cases can't be checked
                break
        start = min([d.lineno for d in node.decorator_list] + [node.lineno])
        name = node.name.removeprefix("test_")
        if name in found:
            duplicates.add(name)
        found[name] = ((start, node.end_lineno), ids)
    return found, duplicates


def check(map_file: Path) -> tuple[str, list[str], int, int]:
    """Return (dated copy, problems, number of tests, number of stale sections) for one map."""
    text = map_file.read_text()
    found = module_spans(map_file)
    named = re.search(r"^Tests: `([^`]+)`", text, re.M)
    problems = []
    if found is None:
        problems.append(f"no module or package {map_file.stem}")
    if not named or not (ROOT / named.group(1)).exists():
        return text, [*problems, "no 'Tests:' line naming an existing test file"], 0, 0
    test_file = ROOT / named.group(1)
    tests, duplicates = tests_of(test_file)
    problems += [
        f"test_{t} is defined more than once; rename one so the map can tell them apart" for t in sorted(duplicates)
    ]
    spans = found[1] if found else {}
    test_dates = blame_dates(test_file)
    code_dates = {f: blame_dates(f) for f in {f for ranges in spans.values() for f, _, _ in ranges}}

    sections = re.split(r"^(## .*)$", text, flags=re.M)
    out, referenced, covered, n_stale = [sections[0]], set(), set(), 0
    for heading, body in zip(sections[1::2], sections[2::2]):
        title = heading[3:].strip()
        noted = re.fullmatch(r"(.*?)\s*\(([^()]*)\)", title)  # "_repack (internal)": not checked
        names = [n.strip() for n in (noted.group(1) if noted else title).split(",")]
        covered |= set(names)
        section_tests = set()
        for line in body.splitlines():
            if "→" not in line:
                continue
            for name, case in REF.findall(line.rsplit("→", 1)[1]):
                if name not in tests:
                    problems.append(f"{title}: no test 'test_{name}'")
                    continue
                ids = tests[name][1]
                if case and ids is not None and case not in ids:
                    problems.append(f"{title}: test_{name} has no case '{case}'")
                referenced.add(name)
                section_tests.add(name)
        if spans and not noted:
            problems += [f"{title}: '{n}' is not a public name of the module" for n in names if n not in spans]
        dated = heading
        known = [r for n in names for r in spans.get(n, [])]
        if known and section_tests:
            code_date = max(span_date(code_dates[f], [(a, b)]) for f, a, b in known)
            test_date = max(span_date(test_dates, [tests[t][0]]) for t in section_tests)
            dated += f" · code {show(code_date)} · tests {show(test_date)}"
            if code_date > test_date:
                dated, n_stale = dated + " ⚠", n_stale + 1
        out += [dated, body]
    problems += [f"test_{t} is not referenced" for t in sorted(set(tests) - referenced)]
    problems += [f"{n} has no section" for n in sorted(set(spans) - covered)]
    return "".join(out), problems, len(tests), n_stale


def main() -> int:
    args = sys.argv[1:]
    out_dir = ROOT / "notes" / "test_maps"
    if "--out" in args:
        i = args.index("--out")
        out_dir = (Path.cwd() / args[i + 1]).resolve()
        del args[i : i + 2]
    maps = [(Path.cwd() / a).resolve() for a in args] or sorted(MAPS.glob("*.md"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, failed = [], False
    for m in maps:
        dated, problems, n_tests, n_stale = check(m)
        (out_dir / m.name).write_text(dated)
        failed |= bool(problems)
        rows.append((len(problems), n_stale, m.stem, n_tests, f"[{m.stem}]({m.name})"))
        print(f"{m.stem}: {n_tests} tests, {n_stale} stale sections, {len(problems)} problems")
        for p in problems:
            print(f"  - {p}")
    if not args:
        mapped = {r[2] for r in rows}
        for f in sorted((ROOT / "tests").rglob("test_*.py")):
            rel = f.relative_to(ROOT / "tests")
            name = ".".join(("SRToolkit", *rel.parent.parts, rel.stem.removeprefix("test_")))
            if name not in mapped:
                rows.append((0, 0, name, len(tests_of(f)[0]), f"{rel} (no map yet)"))
        rows.sort(key=lambda r: (-r[0], -r[1], "no map" in r[4], r[2]))
        index = [
            "# Test maps",
            "",
            f"Generated {date.today().isoformat()} from `tests/maps/`. Problems and stale sections first.",
            "",
            "| module | tests | problems | stale sections |",
            "|---|---|---|---|",
        ]
        index += [f"| {link} | {t} | {p or ''} | {s or ''} |" for p, s, _, t, link in rows]
        (out_dir / "index.md").write_text("\n".join(index) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
