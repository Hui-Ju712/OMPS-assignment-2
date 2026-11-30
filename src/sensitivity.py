"""Contract sensitivity analysis for community value and DSO congestion."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import CommunityData
from src.model import EnergyCommunityModel
from src.plotting import _finish, plot_sensitivity

REFERENCE_COST_TOLERANCE_DKK = 0.02
BASE_VALUE_TOLERANCE_DKK = 0.1
COMPARISON_TOLERANCE_DKK = 1e-6
MODEL_LABELS = {
    "R": "Model R (Reference)",
    "I": "Model I (Individual)",
    "C": "Model C (Community)",
}


def _solve_model(
    com_data: CommunityData,
    mode: str,
    config: dict[str, float] | None = None,
) -> tuple[EnergyCommunityModel, dict]:
    """Build and solve one model for the supplied mode and contract terms."""
    model = EnergyCommunityModel(com_data, mode=mode, config=config, verbose=False)
    model.build_model()
    return model, model.solve()


def _hourly_imports(model: EnergyCommunityModel) -> list[float]:
    """Return the connection-point import profile under the common comparison rule."""
    if model.mode == "C":
        return [model.var["P_imp"][t].X for t in model.T]
    return [
        sum(model.var["q_imp"][i, t].X for i in range(len(model.members)))
        for t in model.T
    ]


def _total_exceedance(imports: list[float], cap: np.ndarray) -> float:
    """Return daily energy imported above the given hourly cap, in kWh."""
    return float(sum(max(imported - limit, 0.0) for imported, limit in zip(imports, cap)))


def _validate_reference(com_data: CommunityData, reference_cost: float, reference_imports: list[float]) -> None:
    """Check the starter package's reference cost and congestion hours for base d1."""
    if com_data.community != "base" or com_data.day != "d1":
        return

    starter_cost = com_data.contract.reference_model_R.get("cost_DKK")
    if starter_cost is not None and abs(reference_cost - starter_cost) > REFERENCE_COST_TOLERANCE_DKK:
        raise RuntimeError(
            f"Base-case Model R cost {reference_cost:.6f} DKK does not match "
            f"the starter value {starter_cost:.2f} DKK."
        )

    cap = com_data.contract.capacity_limit_kW
    above_cap_hours = sum(imported > limit + COMPARISON_TOLERANCE_DKK for imported, limit in zip(reference_imports, cap))
    if above_cap_hours != 9:
        raise RuntimeError(f"Expected base-case Model R to exceed the cap in 9 hours, got {above_cap_hours}.")
    print(f"Verified Model R base case: {reference_cost:.2f} DKK and {above_cap_hours} hours above cap.")


def _evaluate_sweep(
    com_data: CommunityData,
    parameter: str,
    parameter_values: list[float],
    config_key: str,
    baseline_config: dict[str, float],
    reference_cost: float,
    reference_imports: list[float],
) -> tuple[dict[str, list[float]], dict[str, list[float]], list[dict[str, float | str]]]:
    """Solve I and C across a sweep; return community value, congestion, and CSV rows."""
    values = {label: [] for label in MODEL_LABELS.values()}
    exceedances = {label: [] for label in MODEL_LABELS.values()}
    rows: list[dict[str, float | str]] = []

    for parameter_value in parameter_values:
        config = {**baseline_config, config_key: parameter_value}
        cap = com_data.contract.capacity_limit_kW * config["cap_factor"]
        r_exceedance = _total_exceedance(reference_imports, cap)
        values[MODEL_LABELS["R"]].append(0.0)
        exceedances[MODEL_LABELS["R"]].append(r_exceedance)
        rows.append({
            "parameter": parameter,
            "parameter_value": parameter_value,
            "model": MODEL_LABELS["R"],
            "objective_value_DKK": reference_cost,
            "value_vs_R_DKK": 0.0,
            "import_exceedance_kWh": r_exceedance,
        })

        costs: dict[str, float] = {}
        for mode in ("I", "C"):
            model, result = _solve_model(com_data, mode, config)
            cost = float(result["objective_value"])
            excess = _total_exceedance(_hourly_imports(model), cap)
            costs[mode] = cost
            values[MODEL_LABELS[mode]].append(reference_cost - cost)
            exceedances[MODEL_LABELS[mode]].append(excess)
            rows.append({
                "parameter": parameter,
                "parameter_value": parameter_value,
                "model": MODEL_LABELS[mode],
                "objective_value_DKK": cost,
                "value_vs_R_DKK": reference_cost - cost,
                "import_exceedance_kWh": excess,
            })

        if costs["C"] > costs["I"] + COMPARISON_TOLERANCE_DKK:
            raise RuntimeError(
                f"Model C costs more than Model I at {parameter}={parameter_value:g}: "
                f"{costs['C']:.6f} > {costs['I']:.6f} DKK."
            )

    return values, exceedances, rows


def _check_base_values(
    com_data: CommunityData,
    rows: list[dict[str, float | str]],
    baseline_parameter: float,
    parameter: str,
) -> None:
    """Check the requested I/C community-value results at the base contract terms."""
    if com_data.community != "base" or com_data.day != "d1":
        return
    baseline_rows = [
        row for row in rows
        if row["parameter"] == parameter
        and abs(float(row["parameter_value"]) - baseline_parameter) < 1e-9
    ]
    results = {str(row["model"]): float(row["value_vs_R_DKK"]) for row in baseline_rows}
    expected = {
        MODEL_LABELS["I"]: -81.89170709087108,
        MODEL_LABELS["C"]: 26.07925970914207,
    }
    if len(baseline_rows) == 0:
        raise RuntimeError(f"The {parameter} sweep does not include its base-case value {baseline_parameter:g}.")
    for model, expected_value in expected.items():
        if model not in results or abs(results[model] - expected_value) > BASE_VALUE_TOLERANCE_DKK:
            raise RuntimeError(
                f"Base-case {model} value against R is {results.get(model)!r} DKK; "
                f"expected about {expected_value:+.2f} DKK."
            )
    print(
        f"Verified base {parameter}: I value {results[MODEL_LABELS['I']]:+.2f} DKK, "
        f"C value {results[MODEL_LABELS['C']]:+.2f} DKK."
    )


def _print_interesting_terms(
    parameter: str,
    parameter_values: list[float],
    values: dict[str, list[float]],
    exceedances: dict[str, list[float]],
) -> None:
    """Print sampled contract terms where community value is positive and congestion falls."""
    print(f"\n{parameter}: terms where the community gains and DSO exceedance is below R:")
    found = False
    for mode in ("I", "C"):
        label = MODEL_LABELS[mode]
        terms = [
            f"{value:g}"
            for value, gain, excess, r_excess in zip(
                parameter_values,
                values[label],
                exceedances[label],
                exceedances[MODEL_LABELS["R"]],
            )
            if gain > COMPARISON_TOLERANCE_DKK and excess < r_excess - COMPARISON_TOLERANCE_DKK
        ]
        if terms:
            found = True
            print(f"  {mode}: {', '.join(terms)}")
    if not found:
        print("  None at the sampled parameter values.")


def run_sensitivity_study(
    com_data: CommunityData,
    out_dir: Path,
    reference_model: EnergyCommunityModel | None = None,
    reference_result: dict | None = None,
) -> None:
    """Compare I and C with one shared R reference over beta, alpha, and cap factor."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if (reference_model is None) != (reference_result is None):
        raise ValueError("Provide both reference_model and reference_result, or neither.")
    if reference_model is None:
        print("Solving Model R reference...")
        reference_model, reference_result = _solve_model(com_data, "R")
    else:
        print("Reusing the base-case Model R reference...")
    if reference_result is None:
        raise RuntimeError("Model R did not produce a reference result.")
    reference_cost = float(reference_result["objective_value"])
    reference_imports = _hourly_imports(reference_model)
    _validate_reference(com_data, reference_cost, reference_imports)

    contract = com_data.contract
    baseline_config = {
        "discount": contract.tariff_discount_ratio,
        "penalty": contract.penalty_DKK_per_kWh,
        "cap_factor": 1.0,
    }
    maximum_cap_factor = max(
        imported / cap
        for imported, cap in zip(reference_imports, contract.capacity_limit_kW)
        if cap > 0
    )

    discount_values = sorted(set(np.linspace(0.0, 1.0, 21).tolist() + [baseline_config["discount"]]))
    penalty_minimum = (1.0 - baseline_config["discount"]) * com_data.import_tariff
    penalty_values = sorted({
        *(
            penalty_minimum * factor
            for factor in (1, 2, 4, 8, 16, 32, 64)
            if penalty_minimum * factor <= baseline_config["penalty"]
        ),
        baseline_config["penalty"],
    })
    cap_values = sorted(set(
        np.linspace(0.25, maximum_cap_factor, 12).tolist()
        + [1.0]
    ))

    sweeps = [
        ("discount", "discount", discount_values, "Tariff Discount Ratio (β)", "Sensitivity: Community Value and DSO Congestion vs Discount", "Sensitivity_Discount.png", baseline_config["discount"]),
        ("penalty", "penalty", penalty_values, "Penalty Price (α) [DKK/kWh]", "Sensitivity: Community Value and DSO Congestion vs Penalty", "Sensitivity_Penalty.png", baseline_config["penalty"]),
        ("cap_factor", "cap_factor", cap_values, "Cap Factor (f)", "Sensitivity: Community Value and DSO Congestion vs Cap Factor", "Sensitivity_Cap.png", 1.0),
    ]

    all_rows: list[dict[str, float | str]] = []
    for parameter, config_key, parameter_values, xlabel, title, filename, baseline_value in sweeps:
        print(f"Running {parameter} sensitivity...")
        values, exceedances, rows = _evaluate_sweep(
            com_data,
            parameter,
            parameter_values,
            config_key,
            baseline_config,
            reference_cost,
            reference_imports,
        )
        _check_base_values(com_data, rows, baseline_value, parameter)
        figure = plot_sensitivity(
            parameter_values,
            values,
            exceedances,
            xlabel=xlabel,
            title=title,
            save_to=out_dir / filename,
        )
        plt.close(figure)
        all_rows.extend(rows)
        _print_interesting_terms(parameter, parameter_values, values, exceedances)

    csv_path = out_dir / "Sensitivity_Results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        fieldnames = [
            "parameter",
            "parameter_value",
            "model",
            "objective_value_DKK",
            "value_vs_R_DKK",
            "import_exceedance_kWh",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nModel R base cost: {reference_cost:.2f} DKK")
    print(f"Reference peak import: {max(reference_imports):.2f} kW")
    print(f"Cap factor where R is entirely below the cap: {maximum_cap_factor:.3f}")
    print(f"Sensitivity values saved to {csv_path}")


# ---------------------------------------------------------------------------
# Question 2: can a uniform price meet BB and IR? Sweep over discount x cap.
# BB+IR is assessed with the soft-IR variant of DP (src/model.py): budget balance
# hard, one IR shortfall per member, dispatch free; phase 1 minimises the total
# shortfall, phase 2 the community cost at that minimum.
# ---------------------------------------------------------------------------
Q2_BETAS = [0.0, 0.25, 0.5, 0.75, 1.0]
Q2_CAP_FACTORS = [0.6, 0.8, 1.0, 1.5, 2.0, 3.0]
Q2_TOLERANCE_DKK = 1e-3
ROOM_COLOR, SHORTFALL_COLOR = "tab:green", "tab:red"  # matplotlib defaults, as in the Q1 sensitivity plots
IMPOSSIBLE = "impossible for any pricing"         # room < 0
FEASIBLE = "uniform BB+IR feasible"               # soft-IR found a zero-shortfall solution
PROVEN_INFEASIBLE = "uniform BB+IR infeasible"    # soft-IR lower bound > 0
UNPROVEN = "uniform BB+IR not found, unproven"     # shortfall > 0 found, lower bound 0
UNRESOLVED = "unresolved"                         # soft-IR found no solution (feedback 1.4: not infeasible)


def _short_status(result):
    """Compact solver outcome for the table."""
    if result is None:
        return "not run"
    if result.get("objective_value") is not None:
        return "optimal" if result["status"] == "Optimal" else "incumbent"
    return "infeasible" if "Infeasible" in result["status"] else "time limit"


def _q2_uniform_point(com_data, config, time_limit):
    """One contract: R, I, C, then uniform DP cap, +BB and soft BB+IR."""
    models, results = {}, {}
    for mode in ("R", "I", "C"):
        models[mode], results[mode] = _solve_model(com_data, mode, config)
    outside = {cid: min(results["R"]["consumer_costs"][cid], results["I"]["consumer_costs"][cid])
               for cid in results["R"]["consumer_costs"]}
    dp = {**config, "price_scope": "uniform", "time_limit": time_limit}
    _, results["DP_cap"] = _solve_model(com_data, "DP", dp)
    _, results["DP_bb"] = _solve_model(com_data, "DP", {**dp, "budget_balance": True})
    # Room for compensation, against the cost of DP^BB (budget balance can cost a little).
    # If DP^BB has no solution, C's cost is used: C is never more expensive than DP^BB,
    # so a negative room against C remains a valid proof that IR cannot hold.
    room_reference = "DP_bb" if results["DP_bb"].get("objective_value") is not None else "C"
    room = sum(outside.values()) - results[room_reference]["objective_value"]

    soft = EnergyCommunityModel(com_data, mode="DP", config={
        **dp, "budget_balance": True, "soft_individual_rationality": True, "benchmark_costs": outside})
    soft.build_model()
    soft.warm_start_from_central(models["C"])  # MIP start, as in main.py's soft-ir run
    results["DP_soft_ir"] = soft = soft.solve()
    shortfall = soft.get("soft_ir_shortfall_incumbent_DKK")    # best total shortfall found
    bound = soft.get("soft_ir_shortfall_lower_bound_DKK")       # proven lower bound
    blockers = {cid: value for cid, value in soft.get("ir_shortfalls", {}).items()
                if value > Q2_TOLERANCE_DKK}

    if room < -Q2_TOLERANCE_DKK:
        verdict = IMPOSSIBLE
    elif shortfall is not None and shortfall <= Q2_TOLERANCE_DKK:
        verdict = FEASIBLE
    elif bound is not None and bound > Q2_TOLERANCE_DKK:
        verdict = PROVEN_INFEASIBLE
    elif shortfall is not None:
        verdict = UNPROVEN
    else:
        verdict = UNRESOLVED
    central = results["C"]["objective_value"]
    above_c = lambda r: (r["objective_value"] - central) if r.get("objective_value") is not None else None
    return {
        "beta": config["discount"], "cap_factor": config["cap_factor"],
        "R_cost_DKK": results["R"]["objective_value"], "I_cost_DKK": results["I"]["objective_value"],
        "C_cost_DKK": central, "sum_outside_DKK": sum(outside.values()), "room_DKK": room,
        "room_reference": room_reference,
        "status_cap": _short_status(results["DP_cap"]), "status_bb": _short_status(results["DP_bb"]),
        "status_soft_ir": ("optimal" if soft.get("minimum_ir_shortfall_DKK") is not None
                           else "time limit" if shortfall is not None else "unresolved"),
        "cost_above_C_cap_DKK": above_c(results["DP_cap"]), "cost_above_C_bb_DKK": above_c(results["DP_bb"]),
        "cost_above_C_soft_ir_DKK": above_c(soft),
        "ir_shortfall_DKK": shortfall, "ir_shortfall_bound_DKK": bound,
        "blockers": " ".join(f"{cid}:{value:.2f}" for cid, value in blockers.items()),
        "ir_verdict": verdict, "soft_ir_runtime_seconds": soft.get("runtime_seconds"),
    }


def _plot_room_and_shortfall(rows, base_beta, save_to):
    """Line plot over each parameter: room for compensation vs uniform-price BB+IR shortfall."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    slices = [
        (axes[0], "beta", [r for r in rows if r["cap_factor"] == 1.0], "Discount β (cap at base)"),
        (axes[1], "cap_factor", [r for r in rows if r["beta"] == base_beta], f"Cap factor f (× base cap, β = {base_beta:g})"),
    ]
    for ax, key, points, xlabel in slices:
        points = sorted(points, key=lambda r: r[key])
        x = [r[key] for r in points]
        room = [r["room_DKK"] for r in points]
        ax.axhline(0, color="black", linewidth=1, linestyle="--")
        ax.fill_between(x, room, 0, where=[v < 0 for v in room], color="grey", alpha=0.2,
                        interpolate=True, label="Ω < 0: BB+IR impossible for any pricing")
        ax.plot(x, room, marker="s", color=ROOM_COLOR, label="Room Ω = Σ min(R, I) − cost of DP^BB")
        known = [(r[key], r["ir_shortfall_DKK"]) for r in points if r["ir_shortfall_DKK"] is not None]
        if known:
            ax.plot(*zip(*known), marker="o", color=SHORTFALL_COLOR,
                    label="BB+IR shortfall S, uniform prices (soft-IR)")
        for r in points:
            if r["ir_verdict"] == FEASIBLE:
                ax.annotate("uniform BB+IR\nfeasible", (r[key], 0), xytext=(0, 18), textcoords="offset points",
                            ha="center", fontsize=8, arrowprops={"arrowstyle": "-", "lw": 0.8})
        ax.set_xlabel(xlabel)
        ax.set_title("Discount" if key == "beta" else "Cap")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("DKK per day")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Ω > 0 is needed, but only a loose cap lets a uniform price share it")
    plt.close(_finish(fig, save_to))


def _plot_shortfall_heatmap(rows, save_to):
    """β × cap map of the uniform-price BB+IR shortfall; Ω < 0 cells marked impossible."""
    grid = np.full((len(Q2_BETAS), len(Q2_CAP_FACTORS)), np.nan)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for r in rows:
        i, j = Q2_BETAS.index(r["beta"]), Q2_CAP_FACTORS.index(r["cap_factor"])
        shortfall = r["ir_shortfall_DKK"]
        if r["ir_verdict"] == IMPOSSIBLE:
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#e8e8e8", hatch="///", edgecolor="#9a9a9a"))
            text = "Ω<0"
        elif r["ir_verdict"] == FEASIBLE:
            grid[i, j], text = 0.0, "feasible"
        elif shortfall is not None:
            grid[i, j] = shortfall
            text = f"{shortfall:.1f}" + ("*" if r["ir_verdict"] == PROVEN_INFEASIBLE else "")
        else:
            text = "unresolved"
        ax.text(j, i, text, ha="center", va="center", fontsize=8,
                color="white" if not np.isnan(grid[i, j]) and grid[i, j] < 50 else "black")
    image = ax.imshow(np.ma.masked_invalid(grid), cmap="viridis", vmin=0, aspect="auto")
    ax.set_xticks(range(len(Q2_CAP_FACTORS)), [f"{f:g}" for f in Q2_CAP_FACTORS])
    ax.set_yticks(range(len(Q2_BETAS)), [f"{b:g}" for b in Q2_BETAS])
    ax.set_xlabel("Cap factor f (× base cap)")
    ax.set_ylabel("Discount β")
    fig.colorbar(image, ax=ax, label="BB+IR shortfall S with uniform prices (DKK)")
    ax.set_title("Where can one uniform price meet BB+IR?  (hatched: Ω < 0, impossible for any pricing;\n"
                 "* infeasibility proven; other values: best shortfall found)", fontsize=9)
    plt.close(_finish(fig, save_to))


def _write_latex_table(rows, base_beta, save_to):
    """The two one-at-a-time slices as a LaTeX table: feasibility, efficiency cost, shortfall, blockers."""
    fmt = lambda v: "--" if v is None else f"{0.0 if abs(v) < 0.005 else v:.2f}"
    label = {IMPOSSIBLE: "impossible", FEASIBLE: "feasible", PROVEN_INFEASIBLE: "infeasible",
             UNPROVEN: "unproven", UNRESOLVED: "unresolved"}
    lines = [r"\begin{tabular}{llrlllrrrl}", r"\toprule",
             r"Sweep & Value & $\Omega$ (DKK) & cap & +BB & +BB+IR & Eff. cost (DKK) & $S$ (DKK) "
             r"& Bound on $S$ (DKK) & Blocking members \\",
             r"\midrule"]
    slices = [("$\\beta^{DSO}$", "beta", [r for r in rows if r["cap_factor"] == 1.0]),
              ("$f$", "cap_factor", [r for r in rows if r["beta"] == base_beta])]
    for name, key, points in slices:
        for r in sorted(points, key=lambda r: r[key]):
            costs = [r[k] for k in ("cost_above_C_cap_DKK", "cost_above_C_bb_DKK", "cost_above_C_soft_ir_DKK")
                     if r[k] is not None]
            blockers = ", ".join(b.split(":")[0] for b in r["blockers"].split()) or "--"
            lines.append(f"{name} & {r[key]:g} & {fmt(r['room_DKK'])} & {r['status_cap']} & {r['status_bb']} & "
                         f"{label[r['ir_verdict']]} & {fmt(max(costs) if costs else None)} & "
                         f"{fmt(r['ir_shortfall_DKK'])} & {fmt(r['ir_shortfall_bound_DKK'])} & "
                         f"{blockers.replace('_', chr(92) + '_')} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    Path(save_to).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_q2_uniform_sensitivity(com_data: CommunityData, out_dir: Path, time_limit: float = 60.0,
                               daily_energy_rule: str = "minimum") -> None:
    """Q2 sensitivity: uniform-price cap, +BB and soft BB+IR over a discount x cap grid."""
    out_dir.mkdir(parents=True, exist_ok=True)
    contract = com_data.contract
    base_beta = contract.tariff_discount_ratio
    rows = []
    for beta in Q2_BETAS:
        for cap_factor in Q2_CAP_FACTORS:
            config = {"discount": beta, "penalty": contract.penalty_DKK_per_kWh,
                      "cap_factor": cap_factor, "daily_energy_rule": daily_energy_rule}
            row = _q2_uniform_point(com_data, config, time_limit)
            rows.append(row)
            show = lambda v: "--" if v is None else f"{v:.2f}"
            print(f"β={beta:<4g} f={cap_factor:<4g} Ω={row['room_DKK']:+8.2f}  BB={row['status_bb']:<10} "
                  f"S={show(row['ir_shortfall_DKK'])} (bound {show(row['ir_shortfall_bound_DKK'])})"
                  f"  -> {row['ir_verdict']}", flush=True)

    csv_path = out_dir / "Q2_uniform_sensitivity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _write_latex_table(rows, base_beta, out_dir / "Q2_uniform_sensitivity_table.tex")
    _plot_room_and_shortfall(rows, base_beta, out_dir / "Q2_uniform_room_shortfall.png")
    _plot_shortfall_heatmap(rows, out_dir / "Q2_uniform_shortfall_heatmap.png")
    print(f"Q2 uniform-price sensitivity saved to {out_dir}")
