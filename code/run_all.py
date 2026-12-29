"""run_all.py --- regenerate every saved output in this directory.

Code packet of "Pair channels, polar transport, and the generic compact stratum on
the Albert algebra".  Runs each script below with the current Python, from this
directory, and writes its standard output and standard error to
<script>_output.txt.  fig_plates.py also rewrites the four plates in ../figs (it
needs LuaLaTeX and the etch-and-sketch kit).  Prints one line per script with its
exit status, wall time and the number of PASS and FAIL lines it printed.
Run from this directory:  python run_all.py
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    # exact rational arithmetic
    "battery.py", "returns.py", "witnesses.py", "w3_general.py", "w3_single_point.py",
    "flag_blocks.py", "saturation.py", "compiler.py", "exact_rows.py", "h3k_family.py",
    "second_model.py", "exact_polar_pair.py", "arity_rank.py", "commutant_exact.py",
    # floating-point regression and rank checks (p1checks.py also has exact sympy checks)
    "p1checks.py", "p1checks_gaps.py", "covariant_rank_check.py", "regression_checks.py",
    "polar_rows.py", "effects_check.py", "polar_timing.py",
    # figures
    "fig_plates.py",
]

status = 0
for name in SCRIPTS:
    t0 = time.time()
    with open(os.path.join(HERE, name[:-3] + "_output.txt"), "w", encoding="utf-8") as out:
        rc = subprocess.call([sys.executable, os.path.basename(name)],
                             cwd=os.path.join(HERE, os.path.dirname(name)), stdout=out,
                             stderr=subprocess.STDOUT)
    text = open(os.path.join(HERE, name[:-3] + "_output.txt"), encoding="utf-8").read()
    n_pass = sum(line.startswith("PASS") for line in text.splitlines())
    n_fail = sum(line.startswith("FAIL") for line in text.splitlines())
    print("%-26s exit %d  %6.1f s  PASS %3d  FAIL %d" % (name, rc, time.time() - t0, n_pass, n_fail),
          flush=True)
    status |= rc != 0 or n_fail > 0
sys.exit(status)
