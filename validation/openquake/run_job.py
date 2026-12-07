"""Run one of the bundled OpenQuake jobs with the DouglasPJS GSIM registered.

Usage (OpenQuake 3.25.1 environment):  python run_job.py runs/<name>/job.ini

Prints the wall time and the calculation id; the hazard curves are in the datastore
(`oq export hcurves <calc_id>`), and `curves.csv` / `hcurves_stats.npy` in each run directory
hold the curves the paper used.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pjs_douglas  # noqa: F401,E402  (registers DouglasPJS before the GSIM logic tree is parsed)
from openquake.calculators import base  # noqa: E402
from openquake.commonlib import logs  # noqa: E402

job_ini = os.path.abspath(sys.argv[1])
t0 = time.perf_counter()
with logs.init(job_ini, log_level="warn") as log:
    calc = base.calculators(log.get_oqparam(), log.calc_id)
    calc.run()
print(f"{job_ini}: calc_id {log.calc_id}, wall {time.perf_counter() - t0:.1f} s")
