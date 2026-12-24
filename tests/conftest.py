import os, sys, pathlib
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
root = pathlib.Path(__file__).resolve().parent.parent
for d in root.glob("*/scripts"):
    sys.path.insert(0, str(d))
