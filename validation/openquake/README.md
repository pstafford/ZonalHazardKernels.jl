# OpenQuake inputs for the comparisons in the paper

These are the OpenQuake engine (version 3.25.1) inputs behind the paper's comparisons with
OpenQuake, together with the hazard curves each run produced. Every run directory holds a
`job.ini`, the source-model logic tree `smlt.xml`, the GSIM logic tree `gmlt.xml`, the source
model(s), and the output (`curves.csv`, or `hcurves_stats.npy` for the B4 runs).

The source models are derived from the seismic source characterisation model of the 2020 UK
national seismic hazard model (Mosca et al. 2022, Bull Earthquake Eng 20:633–675), distributed by
the British Geological Survey at https://www.earthquakes.bgs.ac.uk/hazard/UKhazard2020.html.
Each zone is an `areaSource`. Except in the B4 runs with logic-tree sampling, its
`incrementalMFD` holds the branch- and Mmax-weighted mean binned rates, so each GSIM realisation
is the exact mean hazard of the whole recurrence tree for that GMM branch.

## The ground-motion model

`pjs_douglas.py` defines the GSIM `DouglasPJS`, which evaluates the Douglas et al. (2024) Rrup
5-branch backbone with the coefficients used by this package (`data/douglas2024`) and the Al Atik
(2015) σ, so that both codes evaluate the same GMM. Its docstring describes how it differs from
OpenQuake's built-in `Douglas_Et_Al_2024Rrup_5branch`.

`run_job.py` registers `DouglasPJS` and runs a job in-process, as the paper's runs were made:

```sh
cd validation/openquake
python run_job.py runs/S_pjs_d5_ps1000_ar1.5_ct2048/job.ini
```

The paper's timings used 4 worker processes (`OQ_NUM_CORES=4`, 2 for C6) and
`OQ_DISTRIBUTE=processpool`.

## Runs

Sites: s1 Hinkley Point (−3.13, 51.21), s2 Sizewell (1.62, 52.21), s3 Heysham (−2.92, 54.03),
s4 Torness (−2.41, 55.97). All runs use untruncated σ, a 500 km maximum distance and 45 IM levels
from 1e-4 to 10 g.

| Directory | Paper result |
|---|---|
| `S_pjs_d5_ps1000_ar1.5_ct2048` | Configuration S (depth 10 km, PGA, Douglas 5-branch), four sites; 5 km area-source discretisation, `pointsource_distance` 1000 km, 2,048 tasks |
| `HP_disc2.5`, `HP_disc1.25` | Configuration S at Hinkley Point with 2.5 and 1.25 km discretisation (convergence of OpenQuake's area-source grid) |
| `C1c_pjs_d5_ps1000_s{1..4}_ct2048` | Configuration C1 kinematics (five depths), PGA, SA(0.2 s), SA(1.0 s), one site each |
| `C1c_pjs_d2.5_ps1000_s1_ct2048` | As above at Hinkley Point with 2.5 km discretisation |
| `B4_s{1..4}_single_d5_ps100_ct2048` | Baseline B4: OpenQuake classical, one source model, `pointsource_distance` 100 km |
| `B4_s1_K{10,100,1000}_d5_ps100_ct2048` | Baseline B4 with 10, 100 and 1,000 logic-tree samples at Hinkley Point |
| `B4_s{1..4}_single_d5_ps1000` | B4 with `pointsource_distance` 1000 km (its effect on time and hazard) |
| `C6_L{0,2,3,5,6,7}_s{1..4}_c2` | Configuration C6 stress-test levels, one site each, run on 2 cores |

C6 level L1 is contained in L2 (its depth distributions), and L4 needs a second scaling relation
that OpenQuake does not provide, so neither has its own run.
