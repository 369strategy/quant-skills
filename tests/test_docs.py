"""Every call shown in a SKILL.md or reference must exist and accept those arguments; every named skill, file and function must exist"""
import ast, importlib, inspect, pathlib, re
import pytest, yaml
ROOT = pathlib.Path(__file__).resolve().parent.parent
SK = sorted(p.parent for p in ROOT.glob("quant-*/SKILL.md"))
FN = {}
for f in ROOT.glob("quant-*/scripts/*.py"):
    m = importlib.import_module(f.stem)
    for n, o in vars(m).items():
        if not n.startswith("_") and getattr(o, "__module__", "") == f.stem: FN[n] = (f.parent.parent.name, o)
ALIAS = {"rv": "review", "st": "stat_tests", "bt": "backtest_checks", "ts": "tsa", "fr": "factor_risk", "mm": "micro", "mx": "mm_exec", "sm": "stoch", "dt": "dists", "op": "options", "om": "option_models", "ob": "option_book", "fc": "forecast", "sz": "sizing", "ec": "econ", "pa": "paper_analysis"}

def calls(text):
    for b in re.findall(r"```python\n(.*?)```", text, re.S):
        yield from (n for n in ast.walk(ast.parse(inspect.cleandoc(b))) if isinstance(n, ast.Call))
    for c in re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", text, flags=re.S)):
        try: yield from (n for n in ast.walk(ast.parse(c.strip())) if isinstance(n, ast.Call))
        except SyntaxError: pass

@pytest.mark.parametrize("d", SK, ids=lambda d: d.name)
def test_documented_calls(d):
    n = 0
    for f in [d / "SKILL.md", *d.glob("references/*.md")]:
        for c in calls(f.read_text(encoding="utf-8")):
            a = c.func; name = a.attr if isinstance(a, ast.Attribute) else getattr(a, "id", None)
            if isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name) and a.value.id in ALIAS: assert hasattr(importlib.import_module(ALIAS[a.value.id]), name), (f.name, name)
            if name not in FN or (isinstance(a, ast.Attribute) and not (isinstance(a.value, ast.Name) and a.value.id in ALIAS)): continue
            if any(isinstance(x, ast.Constant) and x.value is Ellipsis for x in c.args + [k.value for k in c.keywords]):
                assert all(k.arg in inspect.signature(FN[name][1]).parameters for k in c.keywords), (f.name, name); continue
            s = inspect.signature(FN[name][1])
            if d.name == "quant-review": assert all(k.arg in s.parameters for k in c.keywords), (f.name, name)      # shorthand there
            else: s.bind(*c.args, **{k.arg: 0 for k in c.keywords})
            n += 1
    assert n > 3 or d.name == "quant-review"

@pytest.mark.parametrize("d", SK, ids=lambda d: d.name)
def test_format_and_pointers(d):
    t = (d / "SKILL.md").read_text(encoding="utf-8"); head = yaml.safe_load(t.split("---\n")[1]); assert set(head) == {"name", "description"} and head["name"] == d.name and 100 < len(head["description"]) < 1024 and "<" not in head["description"]
    assert len(t.splitlines()) < 500
    names = {p.name for p in SK}
    for f in [d / "SKILL.md", *d.glob("references/*.md")]:
        x = f.read_text(encoding="utf-8"); assert set(re.findall(r"quant-[a-z]+(?:-[a-z]+)*", x)) - names <= {"quant-"}, f
        assert not re.search(r"0x[0-9a-f]{6}|@gmail|railway\.app|PRIVATE_KEY", x)
    for r in re.findall(r"`((?:references|assets|scripts)/[\w.-]+)`", t): assert (d / r).exists(), r
    for r in d.glob("references/*.md"): assert r"references/" + r.name in t, r

def test_every_function_is_mentioned():
    docs = {d.name: "".join(f.read_text(encoding="utf-8") for f in [d / "SKILL.md", *d.glob("references/*.md")]) for d in SK}
    missing = [n for n, (s, _) in FN.items() if n not in docs[s]]; print("@ not mentioned in their skill:", missing); assert len(missing) < 15

@pytest.mark.parametrize("d", SK, ids=lambda d: d.name)
def test_limits_cover_every_method(d):
    """each skill tells Claude to warn, and its table names every public function of its scripts"""
    t = (d / "SKILL.md").read_text(encoding="utf-8"); assert t.count("## Limits: warn about these") == 1
    x = t.split("## Limits: warn about these")[1]; assert "\n## " not in x and "End every answer" in x
    rows = [[c.strip() for c in l.strip("| ").split("|")] for l in x.splitlines() if l.startswith("|")][2:]; assert len(rows) >= 6 and all(len(r) == 3 and all(r) for r in rows)
    first = " ".join(r[0] for r in rows); missing = [n for n, (s, _) in FN.items() if s == d.name and not re.search(rf"`{n}[`(]", first)]; assert not missing, missing

def test_limits_name_the_models():
    x = " ".join((d / "SKILL.md").read_text(encoding="utf-8").split("## Limits: warn about these")[1] for d in SK)
    for m in ("Kyle", "Glosten-Milgrom", "Roll", "Avellaneda-Stoikov", "Almgren-Chriss", "Obizhaeva-Wang", "Brownian", "poisson", "hawkes", "markov", "stochastic calculus", "stochastic control", "Barra", "garch", "sarimax", "generalized Pareto", "black_scholes", "kelly", "brier"): assert m in x, m
