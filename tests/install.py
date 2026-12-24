"""Copy the skills (without tests) to ~/.claude/skills. Replaces only folders of the same names."""
import filecmp, pathlib, shutil
src, dst = pathlib.Path(__file__).resolve().parent.parent, pathlib.Path.home() / ".claude" / "skills"
for d in sorted(p.parent for p in src.glob("quant-*/SKILL.md")):
    t = dst / d.name
    if t.exists(): shutil.rmtree(t)
    shutil.copytree(d, t, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.db*"))
    n = [p.relative_to(t) for p in t.rglob("*") if p.is_file()]
    assert all(filecmp.cmp(d / p, t / p, shallow=False) for p in n); print(f"{d.name}: {len(n)} files")
