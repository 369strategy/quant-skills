"""Run every test over parallel processes. python tests/run_all.py [workers] [name filter]"""
import os, pathlib, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
here = pathlib.Path(__file__).resolve().parent
env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
pt = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(2, (os.cpu_count() or 4) // 2)
flt = ["-k", sys.argv[2]] if len(sys.argv) > 2 else []
c = subprocess.run(pt + ["--collect-only", str(here)] + flt, capture_output=True, text=True, env=env, cwd=here)
ids = [l for l in c.stdout.splitlines() if "::" in l]
if c.returncode: print(c.stdout[-3000:])
SLOW = ("reality_check", "half_life", "random_walk", "bootstrap", "hawkes", "mixture", "tail_risk", "event_study", "ou_bands", "false_positive", "sarimax")
slow = [i for i in ids if any(s in i for s in SLOW)]
fast = [i for i in ids if i not in slow]
n = max(len(fast) // 6, 1)
chunks = [[i] for i in slow] + [fast[i::n] for i in range(n) if fast[i::n]]
t = time.time()
def run(c): return subprocess.run(pt + ["-s", "--tb=short", "--durations=1"] + c, capture_output=True, text=True, env=env, cwd=here)
with ThreadPoolExecutor(workers) as ex: res = list(ex.map(run, chunks))
passed = sum(int(m) for r in res for m in re.findall(r"(\d+) passed", r.stdout))
for r in res:
    if r.returncode: print(f"GROUP FAILED, exit code {r.returncode}: {' '.join(r.args[8:])}\n{r.stdout}\n{r.stderr[-2000:]}")
    else: print("\n".join(l.lstrip(".") for l in r.stdout.splitlines() if l.lstrip(".").startswith("@") and "-v" in sys.argv))
print("slowest:", sorted((float(a), b) for r in res for a, b in re.findall(r"([\d.]+)s call\s+\S+::(\S+)", r.stdout))[-4:])
print(f"\n{passed} of {len(ids)} tests passed in {time.time() - t:.0f}s")
sys.exit(0 if passed == len(ids) and ids else 1)
