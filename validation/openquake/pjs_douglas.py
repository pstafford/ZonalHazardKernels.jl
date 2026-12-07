"""
Douglas et al. (2024) Rrup 5-branch with the coefficients and σ used by
ZonalHazardKernels.jl, as an OpenQuake GSIM (the paper's like-for-like comparison).

OpenQuake 3.25.1's Douglas_Et_Al_2024Rrup_5branch differs from the Julia package in two
ways, both isolated here:

1. Coefficients. OpenQuake ships its own Coeffs_5_branch_rrup.csv (citing the 2024
   errata); the package reads the authors' FinalCoefficients CSV
   (DATDT24_Coefficients5_Rrup.csv). The two fits agree to ~0.01 ln units beyond
   50 km but differ near the source (up to 0.4 ln at M4, R = 1 km).
2. Al Atik (2015) σ magnitude interpolation. OpenQuake divides the 5.5–6.5 segment by
   0.5 instead of 1.0, so σ reaches the M6.5 value at M6.0 and undershoots it for
   6.0 < M < 6.5.

`DouglasPJS(branch, coeffs="package"|"oq", sigma_fix=True|False)` selects either
choice independently, so the hazard effect of each can be measured.
"""
import csv
import os

import numpy as np
from openquake.hazardlib.gsim.base import CoeffsTable
from openquake.hazardlib.gsim.douglas_et_al_2024 import (
    Douglas_Et_Al_2024Rrup_5branch, _compute_mean, _compute_std)

PKG_COEFFS = os.environ.get(
    "PJS_DOUGLAS_CSV",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "douglas2024",
                 "DATDT24_Coefficients5_Rrup.csv"))

# Al Atik (2015) central σ, as tabulated in the OpenQuake module (columns s1..s4 at
# magnitude breaks 4.5, 5.0, 5.5, 6.5)
_SIG = """\
IMT    s1      s2      s3       s4
pga    0.8435  0.8304  0.7676  0.6744
0.025  0.8451  0.832  0.7699  0.678
0.05   0.8772  0.8646  0.8059  0.72
0.075  0.9094  0.8972  0.8417  0.7611
0.1    0.9159  0.9039  0.8495  0.771
0.15   0.8985  0.8862  0.833  0.7562
0.2    0.8733  0.8606  0.8095  0.7361
0.3    0.8328  0.8194  0.773  0.7076
0.4    0.8056  0.7918  0.7503  0.6942
0.5    0.7863  0.7721  0.7341  0.6851
0.75   0.7544  0.7396  0.7075  0.671
1      0.7338  0.7186  0.6892  0.6594
1.5    0.707  0.6912  0.6645  0.642
2      0.6903  0.674  0.6485  0.6295
3      0.6712  0.6544  0.6281  0.6085
4      0.6617  0.6447  0.6179  0.598
5      0.6567  0.6395  0.6126  0.5924
7.5    0.6517  0.6344  0.6073  0.587
10     0.6502  0.6329  0.6057  0.5853
"""
SIG_COEFFS = CoeffsTable(sa_damping=5, table=_SIG)


def _std_fixed(mag, imt):
    C = SIG_COEFFS[imt]
    return np.interp(mag, [4.5, 5.0, 5.5, 6.5], [C["s1"], C["s2"], C["s3"], C["s4"]])


def _package_table(branch):
    rows = []
    with open(PKG_COEFFS, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["Weighting Option"] == "original" and int(r["Branch"]) == branch:
                rows.append(r)
    lines = ["IMT b1 b2 b3 b4 b5 b6 b7 b8 b9 b10"]
    for r in rows:
        p = float(r["Period (s)"])
        name = "pga" if p == 0.01 else f"{p:g}"
        lines.append(name + " " + " ".join(r[f"b{k}"] for k in range(1, 11)))
    return CoeffsTable(sa_damping=5, table="\n".join(lines))


class DouglasPJS(Douglas_Et_Al_2024Rrup_5branch):
    def __init__(self, branch, coeffs="package", sigma_fix=True):
        super().__init__(branch=branch)
        self.kwargs = dict(branch=branch, coeffs=coeffs, sigma_fix=sigma_fix)
        self.coeffs = coeffs
        self.sigma_fix = sigma_fix
        if coeffs == "package":
            self.COEFFS = _package_table(branch)
        elif coeffs != "oq":
            raise ValueError("coeffs must be 'package' or 'oq'")

    def compute(self, ctx: np.recarray, imts, mean, sig, tau, phi):
        for m, imt in enumerate(imts):
            C = self.COEFFS[imt]
            mean[m] = _compute_mean(C, ctx.mag, ctx.rrup)
            sig[m] = _std_fixed(ctx.mag, imt) if self.sigma_fix else _compute_std(ctx.mag, imt)
