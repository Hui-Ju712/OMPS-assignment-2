# OMPS Assignment 2 — Energy Community as a Flexibility Provider

Python implementation for DTU course 46750. The assignment instructions define
the required models; this README explains how to install the code, run its
experiments, and locate their outputs.

## Setup

Use Python 3.11 and install the dependencies from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

The optimization models use Gurobi. Questions 2 and 3 need an academic license;
the restricted license is too small for these models. See
[Gurobi’s academic program](https://www.gurobi.com/academia/academic-program-and-licenses/)
for a license key, then activate it with `grbgetkey <your-license-key>` while
connected to the DTU network or VPN. Question 1 and exporting the Q2 cap model
can be run without solving the full Q2/Q3 models.

## Run experiments

Run commands from the repository root. The default community is `base`, and the
default day is `d1`.

### Question 1

```bash
python main.py                                  # R, I, C base comparison
python main.py --sensitivity                   # discount, penalty, and cap sweeps
```

The base comparison is saved under `results/<community>/`. Sensitivity outputs
are saved under `results/<community>/Q1_sensitivity/`.

### Question 2

```bash
python main.py --question 2 --variant all      # R, I, C; DP cap, BB, soft IR (uniform and individual)
python main.py --question 2 --variant ir        # hard IR with individual prices
python main.py --question 2 --sensitivity --time-limit 60
```

`all` runs the listed variants in that order. Soft IR minimizes total member
shortfall first, then community cost at that minimum. Hard IR is available with
`--variant ir`; its default benchmark is the lower member cost under R and I.
Use `--ir-reference R` or `I` to select one benchmark. Individual-price
variants enforce a nonnegative price floor. Daily energy defaults to the
Assignment 1 minimum-energy constraint; use `--daily-energy-rule fixed` to run
the equality version.

The Q2 sweep varies the contract discount and cap factor for cap-only,
budget-balanced, and soft-IR models with uniform prices. `--time-limit` sets the
limit for each dynamic-pricing solve. Outputs go to
`results/<community>/Q2_uniform_sensitivity/`.

Q2 run CSVs are saved under `results/<community>/Q2_<day>_<variant>/`; plots and
report tables are in its `report/` subfolder. Rebuild the `all` report from
saved CSVs without solving again with
`python main.py --question 2 --variant all --report-only`. Add `--diagnose-ir`
to run the fixed-dispatch pricing diagnostic. To save one variant’s optimization
model, for example:

```bash
python main.py --question 2 --variant cap --export-model results/Q2_cap.lp
```

### Question 3

```bash
python main.py --question 3 --model det
python main.py --question 3 --model sdp_e --n-scenarios 5
python main.py --question 3 --model sdp_cvar --n-scenarios 5 --cvar-alpha 0.80 --cvar-weight 0.50
python main.py --question 3 --model sdp_cc --n-scenarios 5 --cc-target bb --cc-epsilon 0.20
python main.py --question 3 --model compare --n-scenarios 5 --n-oos 100 --seed 42
```

The models are the expected-value deterministic baseline (`det`), expected-cost
stochastic pricing (`sdp_e`), CVaR pricing (`sdp_cvar`), and chance-constrained
pricing (`sdp_cc`). The comparison runs all four and evaluates their prices on
the same out-of-sample scenarios. Defaults are 5 in-sample scenarios, 100
out-of-sample scenarios, seed 42 (out-of-sample seed 43), uncertain reference
profiles, and individual prices. Use `--uncertainty profile cL` to make both
profiles and disutility slopes uncertain. Results are saved as JSON under
`results/<community>/`.

Q3 batch studies and the flagship report are available with:

```bash
python main.py --question 3 --study study1       # scenario-count scaling and convergence
python main.py --question 3 --study study2a      # CVaR risk-weight sweep
python main.py --question 3 --study study2b      # chance-constraint sweep
python main.py --question 3 --study report       # four-model comparison and tie-break check
python main.py --question 3 --study all          # all studies; reuses matching cached solves
```

Use `--force` with a study to ignore cached solves. Study results are saved under
`results/<community>/Q3_studies/`.

## Data and code

- `data/` contains the shared appliance and grid parameters, seven daily
  profiles, the base 16-member community, the DSO contract, and Q3 uncertainty
  rules. Time series have 24 hourly values. Q3 scenarios use the specified
  scaled-Beta rules and are reproducible from the recorded seeds.
- `src/data_loader.py` loads community and day data. `src/model.py` implements
  Q1/Q2 models; `src/stochastic_model.py` implements Q3. Scenario generation,
  sensitivity analyses, plotting, and Q2 reporting are in the correspondingly
  named modules under `src/`.
- `results/` contains generated outputs and is excluded from version control.
  Use `--community NAME`, `--day d1` through `d7`, and `--output-dir PATH` to
  select input cases or an output location.

The base case contains one member for each combination of four load-flexibility
slopes and four asset mixes (none, PV, battery, PV plus battery). Sensitivity
experiments change model parameters in code; keep the supplied JSON inputs
unchanged. If you add data or scenarios, document their format and seed here.
