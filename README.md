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

## Assignment setting and assumptions

All questions use the same 24-hour, one-day community case and contract data.
The DSO observes the community at one connection point. The hourly import cap
is soft: imports above it are allowed and penalized per kWh; the contract
discount applies to grid tariffs on metered imports and exports. The community
has no internal network model: member exchanges behind the meter enter only
through the hourly energy balance and incur no grid tariff.

- **Q1 — Direct dispatch, perfect information.** Preferences, constraints, and
  PV availability are known before the day-ahead schedule. Compare independent
  operation without a contract (`R`, full grid tariffs and no peer exchange),
  individual contracts (`I`), and a shared community contract with centralized
  dispatch (`C`), an ideal upper bound on community welfare under the contract.
  In the base split, each individual cap is proportional to that member’s
  reference-case net imports. Duals of the internal balance define the
  settlement price. Include a contract-term sensitivity with stated metrics and
  reference points from both the community’s and DSO’s perspectives. For C,
  examine the dual settlement, member-level gains against R and I, and budget
  balance.
- **Q2 — Price-based dispatch, perfect information.** The manager cannot control
  devices directly. After day-ahead prices and the cap are known, it posts one
  24-hour internal price vector, common to every member. Members then optimize
  their own devices, and the manager anticipates their responses exactly. The
  manager pays the external bill; members pay or receive the posted price on
  net energy. Compare cap-only, budget balance, then individual rationality
  (each member is no worse off than the chosen outside option). State how tied
  member responses are handled and discuss the practical implication; this
  implementation uses the optimistic solution concept. If uniform prices make
  requirements infeasible, justify any relaxation or price discrimination.
  Include a contract-term sensitivity that reports feasibility, efficiency
  cost, and blocking members at each requirement step.
- **Q3 — Price-based dispatch, uncertain preferences.** Prices are posted before
  uncertain preferences are realized; all uncertain parameters are realized
  together before members respond. In the base uncertainty model, each member’s
  reference profile follows `reference_load[t] = max_load * rho_t^theta`, with
  one scaled-Beta draw of `theta` per member shared across the day (defaults:
  bounds `[0.8, 1.2]`, mean `1`, concentration `2`). Draws are independent
  across members and uncertain quantities, then merged into joint scenarios.
  Daily minimum energy and hourly bounds follow the scenario profile. Uncertain
  disutility slopes (`cL`, scaling-factor bounds `[0.6, 1.4]`) are an optional
  variation, not part of the base case. Use one price vector across scenarios,
  with scenario-specific member responses, grid exchanges, and settlements.
  Compare a deterministic expected-parameter baseline with the
  risk-neutral stochastic model and at least two justified alternatives. Report
  in-sample and out-of-sample constraint satisfaction, cost distributions, and
  solution times; use at least 100 out-of-sample scenarios, common scenarios
  across model comparisons, and report all seeds. Include a study of how
  in-sample scenario count affects accuracy and runtime, using nested or
  common-random-number samples and the same out-of-sample set throughout.

### Chosen model extensions

- **Q2 infeasibility.** Soft IR keeps the common-price assumption and exact
  budget balance, then minimizes total member shortfall before minimizing
  community cost. This measures the smallest aggregate participation
  compromise and shows which members bear it. The individual-price soft-IR
  run adds member-specific prices with a nonnegative price floor, testing
  whether price discrimination reduces that shortfall. Hard IR with individual
  prices is available to test whether exact participation constraints can be
  met. A time limit without a proven lower bound is not treated as proof of
  infeasibility.
- **Q3 uncertainty.** The base study varies reference profiles because this
  directly changes members’ preferred demand, daily minimum energy, and hourly
  bounds. It keeps disutility slopes fixed so the base results isolate profile
  uncertainty; slope uncertainty is a separate option. The provided profile
  multiplier has bounds `[0.8, 1.2]`, mean `1`, and concentration `2` (a
  uniform distribution over the bounds). These are transparent design values
  centered on the nominal parameter, not estimates calibrated from observed
  forecast errors. Five in-sample scenarios are used for the main comparison
  to limit the size of the scenario-replicated optimization model; Study 1
  checks the accuracy/runtime trade-off over several sample sizes. One hundred
  independent out-of-sample scenarios check performance on unseen draws.
- **Q3 risk and constraint handling.** The risk-neutral model minimizes
  expected community cost and enforces budget balance and IR in expectation;
  this is the reference formulation. CVaR uses `alpha=0.80` and weight `0.50`,
  giving equal weight to expected cost and the upper-tail cost measure. It
  tests whether reducing exposure to expensive scenarios is worth the added
  expected cost. The chance-constrained model targets budget-balance deficits,
  the manager’s direct risk of unrecovered external costs: with `epsilon=0.20`
  and a `1 DKK` tolerance, it allows the deficit to exceed that tolerance in
  at most 20% of in-sample scenarios, while retaining the expected balance and
  IR constraints. This makes the protection level explicit; the out-of-sample
  evaluation checks how well it generalizes. These risk settings are study
  choices, not guarantees about unseen scenarios.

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
