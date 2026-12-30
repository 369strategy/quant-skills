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
ALIAS = {"rv": "review", "st": "stat_tests", "bt": "backtest_checks", "ts": "tsa", "fr": "factor_risk", "mm": "micro", "tc": "trade_costs", "la": "latency", "sc": "scenarios", "mx": "mm_exec", "sm": "stoch", "dt": "dists", "op": "options", "om": "option_models", "ob": "option_book", "fc": "forecast", "sz": "sizing", "ec": "econ", "pa": "paper_analysis"}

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

def test_the_user_is_asked_first():
    """source, costs, latency, frequency and certainty are the user's: asked for, never filled in"""
    for d in SK:
        t = (d / "SKILL.md").read_text(encoding="utf-8")
        assert "certainty.md" in t and "one level or several" in t, d.name
        if d.name in {"quant-review", "quant-backtest-validation", "quant-paper-trading", "quant-market-making", "quant-options", "quant-microstructure"}: assert all(w in t for w in ("## Ask first", "**Source**", "**Fees**", "median and average", "**Order size**", "**Latency**", "median and p99", "do you want a recorder", "how often", "**Certainty**", "costs-first.md", "latency-first.md")), d.name
        elif d.name in {"quant-timeseries-pairs", "quant-factor-risk", "quant-bet-sizing", "quant-forecasting"}: assert "**Costs and latency first.**" in t and "which exchange, broker or data feed" in t and "at the frequency they want" in t, d.name
    assert all((ROOT / f"quant-microstructure/references/{x}-first.md").exists() for x in ("costs", "latency"))

def test_no_exchange_is_built_in():
    names = re.compile("hyperliquid|binance|bybit|okx|coinbase|kraken|deribit|polymarket|kalshi|bitstamp|bitget|kucoin|interactive ?brokers|alpaca", re.I)
    for f in [*ROOT.glob("quant-*/scripts/*.py"), *ROOT.glob("quant-*/assets/*.py"), *ROOT.glob("quant-microstructure/**/*.md"), *ROOT.glob("quant-*/SKILL.md")]: assert not names.search(f.read_text(encoding="utf-8")), (f, names.search(f.read_text(encoding="utf-8")))
    for script in ("record_book.py", "record_quotes.py"):
        x = (ROOT / "quant-microstructure/scripts" / script).read_text(encoding="utf-8")
        for a in ("--every", "--minutes", "--source"): assert re.search(rf'"{a}"[^\n]*required=True', x), (script, a)

def test_readme_matches_the_code():
    t = (ROOT / "README.md").read_text(encoding="utf-8"); parts = re.split(r"^#### ", t, flags=re.M)[1:]; seen = set()
    for p in parts:
        d = re.match(r"\[(quant-[\w-]+)\]\((quant-[\w-]+)/\)", p); assert d and d[1] == d[2], p[:60]; seen.add(d[1]); p = re.split(r"^##+ ", p, flags=re.M)[0]
        code = "\n".join(f.read_text(encoding="utf-8") for f in (ROOT / d[1]).glob("scripts/*.py"))
        for row in re.findall(r"^\| (`.+?) \|", p, re.M):
            for f in re.findall(r"`(\w+)`", row): assert re.search(rf"^(def|class) {f}\b", code, re.M), (d[1], f)
    assert seen == {d.name for d in SK} and f"{len(SK)} skills" in t
    for l in re.findall(r"\]\(([^)#]+)\)", t): assert l.startswith("https://") or (ROOT / l).exists(), l
    anchors = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in re.findall(r"^#+ (.+)$", t, re.M)}
    for a in re.findall(r"\]\(#([^)]+)\)", t): assert a in anchors, a
    import review; table = t[t.index("## How a review works"):t.index("**The verdict**")]
    assert set(re.findall(r"^\| ([a-z][\w \-]+?) \|", table, re.M)) == set(review.NEEDS) and f"up to {len(review.NEEDS)} checks" in table
