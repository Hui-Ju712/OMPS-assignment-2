"""Run Assignment 2 experiments from one entry point.

    python main.py                                  # Q1 base comparison (R, I, C)
    python main.py --sensitivity                    # Q1 plus contract sensitivity studies
    python main.py --question 2                     # Q2 pricing model, cap-only variant
    python main.py --question 2 --variant all       # R, I, C, DP cap, DP-BB, soft-IR uniform, soft-IR individual
    python main.py --question 2 --variant bb        # Q2 with budget balance
    python main.py --question 2 --variant soft-ir   # Q2 with uniform prices, exact BB and lexicographic soft IR
    python main.py --question 2 --variant ir        # Q2 with exact BB and hard IR using individual prices
    python main.py --question 2 --sensitivity       # Q2 uniform prices (cap, +BB, +BB+IR) over cap and discount
    python main.py --community my_mix --day d4      # select community and day
    python main.py --members                        # also print all members' summaries
    python main.py --demo                           # also run the Q3 scenario demonstration

# Question 3: Single-model runs and side-by-side comparison
    python main.py --question 3 --model det                                                      # Q3 deterministic expected-value baseline (DP_det)
    python main.py --question 3 --model sdp_e --n-scenarios 5                                    # Q3 risk-neutral expected-cost stochastic model (SDP_E)
    python main.py --question 3 --model sdp_cvar --n-scenarios 5 --cvar-alpha 0.80 --cvar-weight 0.50
                                                                                                 # Q3 risk-averse CVaR stochastic model (SDP_CVaR)
    python main.py --question 3 --model sdp_cc --n-scenarios 5 --cc-target bb --cc-epsilon 0.20 --cc-tolerance 1.0
                                                                                                 # Q3 chance-constrained stochastic model (SDP_CC; target: bb|cap|ir)
    python main.py --question 3 --model compare --n-scenarios 5 --n-oos 100 --seed 42            # run all 4 Q3 models (DP_det, SDP_E, SDP_CVaR, SDP_CC) and compare OOS

    # Question 3: Sensitivity studies
    python main.py --question 3 --study study1                                                   # Study 1: N-scaling (N=1,2,3,5,8,10), VSS, runtime & convergence figure
    python main.py --question 3 --study study2a                                                  # Study 2a: CVaR risk-weight sweep (lambda=0..1 at N=5, alpha=0.80)
    python main.py --question 3 --study study2b                                                  # Study 2b: BB chance-constraint sweep (epsilon=0,0.2,0.4,0.6,1; delta=1 DKK at N=5)
    python main.py --question 3 --study report                                                   # Flagship 4-model summary CSV, optimistic vs. independent tie-break check & boxplots
    python main.py --question 3 --study all                                                      # run Study 1, Study 2a, Study 2b, and flagship report (reuses cached Optimal runs)
    python main.py --question 3 --study all --force                                              # force re-solving all study runs, ignoring existing cache

    # Optional Q3 modifiers (work with --model and --study)
    #   --uncertainty profile cL        include disutility cL uncertainty alongside load profile (default: profile)
    #   --oos-seed 43 --n-oos 100       override out-of-sample seed (default: seed + 1) and OOS sample count
    #   --time-limit 240 --mip-gap 1e-4 set Gurobi solver time limit (s) and relative MIP gap
    #   --daily-energy-rule minimum     daily energy constraint: minimum (>= E_min, default) or fixed (== E_min)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gurobipy as gp

from src.data_loader import load_community, list_communities
from src.model import EnergyCommunityModel
from src.plotting import plot_community_schedule
from src.sensitivity import run_q2_uniform_sensitivity, run_sensitivity_study

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def write_cost_breakdown_csv(results_by_mode, output_path):
    """Write consumer costs and model-level settlement values to a CSV file."""
    fieldnames = [
        "model",
        "row_type",
        "consumer_id",
        "consumer_cost_DKK",
        "objective_value_DKK",
        "external_grid_cost_DKK",
        "manager_balance_DKK",
        "system_cost_check_DKK",
    ]
    with output_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for mode, result in results_by_mode.items():
            for consumer_id, cost in result["consumer_costs"].items():
                writer.writerow({
                    "model": mode,
                    "row_type": "CONSUMER",
                    "consumer_id": consumer_id,
                    "consumer_cost_DKK": f"{cost:.6f}",
                })
            writer.writerow({
                "model": mode,
                "row_type": "SUMMARY",
                "objective_value_DKK": f"{result['objective_value']:.6f}",
                "external_grid_cost_DKK": f"{result['external_grid_cost']:.6f}",
                "manager_balance_DKK": f"{result['manager_balance']:.6f}",
                "system_cost_check_DKK": f"{result['system_cost_check']:.6f}",
            })

def run_q1_base_comparison(com_data, results_dir=RESULTS_DIR):
    """Experiment 1: Compare R, I, and C models on the base case data."""
    print("\n--- Running Question 1: Base Case Comparison ---")
    
    # Model R: No contract
    print("Solving Model R (Reference)...")
    model_r = EnergyCommunityModel(data=com_data, mode="R", verbose=False)
    model_r.build_model()
    res_r = model_r.solve()
    plot_community_schedule(model_r, res_r, title="Base Case", save_to=results_dir / "Q1_Model_R_Schedule.png")
    
    # Model I: Individual contracts
    print("Solving Model I (Individual Contracts)...")
    model_i = EnergyCommunityModel(data=com_data, mode="I", verbose=False)
    model_i.build_model()
    res_i = model_i.solve()
    plot_community_schedule(model_i, res_i, title="Base Case", save_to=results_dir / "Q1_Model_I_Schedule.png")
    
    # Model C: Community contract (Central Dispatch)
    print("Solving Model C (Community Contract)...")
    model_c = EnergyCommunityModel(data=com_data, mode="C", verbose=False)
    model_c.build_model()
    res_c = model_c.solve()
    plot_community_schedule(model_c, res_c, title="Base Case", save_to=results_dir / "Q1_Model_C_Schedule.png")

    cost_results = {"R": res_r, "I": res_i, "C": res_c}
    cost_csv = results_dir / "Q1_cost_breakdown.csv"
    write_cost_breakdown_csv(cost_results, cost_csv)
    print(f"Cost breakdown CSV: {cost_csv}")
    
    # Print the cost comparison
    print("\n--- Results Summary (Total Cost) ---")
    print(f"Model R: {res_r['objective_value']:.2f} DKK")
    print(f"Model I: {res_i['objective_value']:.2f} DKK")
    print(f"Model C: {res_c['objective_value']:.2f} DKK")
    
    # Display the extracted dual variables (internal prices) from Model C
    print("Model C Internal Prices:")
    for hour, price in enumerate(res_c["internal_prices"]):
        print(f"Hour {hour:02d}: {price:.3f} DKK/kWh")
    return model_r, res_r

def _solve_model(data, mode, config, verbose):
    model = EnergyCommunityModel(data, mode=mode, config=config, verbose=verbose)
    model.build_model()
    return model, model.solve()


def save_q2_results(models, results, output, args):
    """Save actual solver results as four CSVs; never read precomputed results."""
    output.mkdir(parents=True, exist_ok=True)
    reference_r = results["R"]["consumer_costs"]
    reference_i = results["I"]["consumer_costs"]
    central_cost = results["C"]["objective_value"]
    summaries, member_costs, schedules, member_schedules, soft_ir_shortfalls = [], [], [], [], []

    for label, result in results.items():
        model = models[label]
        solved = result.get("objective_value") is not None
        summary = {
            "model": label, "status": result["status"],
            "solver_status": result.get("solver_status"), "solver": "Gurobi",
            "cost_DKK": result.get("objective_value"),
            "objective_bound_DKK": result.get("objective_bound",
                                              result.get("objective_value")),
            "mip_gap": result.get("mip_gap"),
            "runtime_seconds": result.get("runtime_seconds"),
            "external_grid_cost_DKK": result.get("external_grid_cost"),
            "manager_balance_DKK": result.get("manager_balance"),
            "cost_above_C_DKK": result["objective_value"] - central_cost if solved else None,
            "saving_against_R_DKK": results["R"]["objective_value"] - result["objective_value"] if solved else None,
            "peak_import_kW": None, "daily_import_kWh": None, "daily_export_kWh": None,
            "cap_exceedance_kWh": None, "max_cap_exceedance_kW": None,
            "hours_above_cap": None, "members_worse_off_vs_R": None,
            "members_worse_off_vs_I": None, "members_worse_off_vs_best": None,
            "worst_gain_vs_best_DKK": None,
            "kkt_primal_residual": result.get("kkt_primal_residual"),
            "kkt_stationarity_residual": result.get("kkt_stationarity_residual"),
            "kkt_complementarity_residual": result.get("kkt_complementarity_residual"),
            "payment_identity_residual": result.get("payment_identity_residual"),
            "minimum_ir_shortfall_DKK": result.get("minimum_ir_shortfall_DKK"),
            "soft_ir_shortfall_incumbent_DKK": result.get("soft_ir_shortfall_incumbent_DKK"),
            "soft_ir_shortfall_lower_bound_DKK": result.get("soft_ir_shortfall_lower_bound_DKK"),
            "soft_ir_phase1_status": result.get("soft_ir_phase1_status"),
            "soft_ir_phase1_runtime_seconds": result.get("soft_ir_phase1_runtime_seconds"),
            "soft_ir_phase2_runtime_seconds": result.get("soft_ir_phase2_runtime_seconds"),
            "system_cost_check_DKK": result.get("system_cost_check"),
            "day": args.day, "daily_energy_rule": args.daily_energy_rule,
            "price_scope": model.config.get("price_scope", "uniform"),
            "discount": model.discount, "penalty_DKK_per_kWh": model.penalty,
            "cap_factor": model.cap_factor, "IR_reference": args.ir_reference,
            "price_min": model.config.get("price_bounds", (args.price_min, args.price_max))[0],
            "price_max": model.config.get("price_bounds", (args.price_min, args.price_max))[1],
            "time_limit_seconds": args.time_limit, "target_mip_gap": args.mip_gap,
        }
        benchmarks = model.config.get("benchmark_costs", {})
        for consumer_id, shortfall in result.get("ir_shortfalls", {}).items():
            soft_ir_shortfalls.append({
                "model": label, "consumer_id": consumer_id,
                "outside_cost_DKK": benchmarks.get(consumer_id),
                "shortfall_incumbent_DKK": shortfall,
                "phase1_status": result.get("soft_ir_phase1_status"),
                "minimum_proven": result.get("minimum_ir_shortfall_DKK") is not None,
            })
        if solved:
            imports, exports = [], []
            for t in model.T:
                if model.mode in {"R", "I"}:
                    imp = sum(model.var["q_imp"][i, t].X for i in range(len(model.members)))
                    exp = sum(model.var["q_exp"][i, t].X for i in range(len(model.members)))
                else:
                    imp, exp = model.var["P_imp"][t].X, model.var["P_exp"][t].X
                imports.append(imp)
                exports.append(exp)
                schedules.append({
                    "model": label, "hour": t,
                    "internal_price_DKK_per_kWh": result.get("internal_prices", [None] * 24)[t],
                    "import_kW": imp, "export_kW": exp,
                    "cap_kW": float(model.cap_limit[t]),
                    "exceedance_kW": max(0, imp - model.cap_limit[t]),
                })
            exceedance = [max(0, imp-model.cap_limit[t]) for t, imp in enumerate(imports)]
            gains_r, gains_i, gains_best = [], [], []
            for i, member in enumerate(model.members):
                cid = member.consumer_id
                cost = result["consumer_costs"][cid]
                gain_r, gain_i = reference_r[cid]-cost, reference_i[cid]-cost
                gain_best = min(reference_r[cid], reference_i[cid])-cost
                gains_r.append(gain_r)
                gains_i.append(gain_i)
                gains_best.append(gain_best)
                member_costs.append({
                    "model": label, "consumer_id": cid, "archetype": member.archetype,
                    "cost_DKK": cost, "R_cost_DKK": reference_r[cid],
                    "I_cost_DKK": reference_i[cid], "gain_vs_R_DKK": gain_r,
                    "gain_vs_I_DKK": gain_i, "gain_vs_best_DKK": gain_best,
                    "internal_payment_DKK": result.get("member_payments", {}).get(cid),
                    "IR_shortfall_DKK": result.get("ir_shortfalls", {}).get(cid),
                })
                for t in model.T:
                    row = {"model": label, "consumer_id": cid,
                           "archetype": member.archetype, "hour": t}
                    for key in ("load", "pv", "p_ch", "p_dis", "soc", "dev"):
                        row[key] = model.var[key][i, t].X
                    row["net_consumption_kWh"] = row["load"] + row["p_ch"] - row["pv"] - row["p_dis"]
                    prices = result.get("internal_prices_by_member", {}).get(
                        cid, result.get("internal_prices", [None] * 24)
                    )
                    row["internal_price_DKK_per_kWh"] = prices[t]
                    member_schedules.append(row)
            summary.update(
                peak_import_kW=max(imports), daily_import_kWh=sum(imports),
                daily_export_kWh=sum(exports), cap_exceedance_kWh=sum(exceedance),
                max_cap_exceedance_kW=max(exceedance),
                hours_above_cap=sum(value > 1e-6 for value in exceedance),
                members_worse_off_vs_R=sum(value < -1e-6 for value in gains_r),
                members_worse_off_vs_I=sum(value < -1e-6 for value in gains_i),
                members_worse_off_vs_best=sum(value < -1e-6 for value in gains_best),
                worst_gain_vs_best_DKK=min(gains_best),
            )
        summaries.append(summary)

    outputs = (("summary.csv", summaries), ("member_costs.csv", member_costs),
               ("schedule.csv", schedules), ("members_schedule.csv", member_schedules),
               ("soft_ir_shortfalls.csv", soft_ir_shortfalls))
    for filename, rows in outputs:
        with (output / filename).open("w", newline="") as stream:
            fields = list(rows[0]) if rows else [
                "model", "consumer_id", "outside_cost_DKK", "shortfall_incumbent_DKK",
                "phase1_status", "minimum_proven",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def q2_output_directory(args, results_dir=RESULTS_DIR):
    scope = ("individual" if args.variant in {"ir", "soft-ir-individual"} else
             "uniform" if args.variant == "soft-ir" else (args.price_scope or "uniform"))
    if args.variant == "soft-ir-individual":
        variant_folder = "soft-ir_individual"
    else:
        suffix = "_individual" if scope == "individual" else ""
        variant_folder = f"{args.variant}{suffix}"
    return args.output_dir or results_dir / args.community / f"Q2_{args.day}_{variant_folder}"


def run_q2_pricing(data, args, results_dir=RESULTS_DIR):
    """Solve Q2 and save CSVs directly from the returned results and model variables."""
    common = {"cap_factor": args.cap_factor, "daily_energy_rule": args.daily_energy_rule}
    if args.discount is not None:
        common["discount"] = args.discount
    if args.penalty is not None:
        common["penalty"] = args.penalty
    # Preserve the requested comparison order: R/I/C, cap, BB, then soft IR
    # under uniform and individual prices. Hard IR individual pricing is separate.
    variants = ("cap", "bb", "soft-ir", "soft-ir-individual") if args.variant == "all" else (args.variant,)
    models, results = {}, {}

    def configuration(variant):
        price_scope = ("individual" if variant in {"ir", "soft-ir-individual"} else
                       "uniform" if variant == "soft-ir" or args.variant == "all"
                       else (args.price_scope or "uniform"))
        price_min = 0.0 if price_scope == "individual" else args.price_min
        config = dict(common, budget_balance=variant in {"bb", "soft-ir", "soft-ir-individual", "ir"},
                      individual_rationality=variant == "ir",
                      soft_individual_rationality=variant in {"soft-ir", "soft-ir-individual"},
                      price_bounds=(price_min, args.price_max),
                      price_scope=price_scope,
                      time_limit=args.time_limit, mip_gap=args.mip_gap)
        if variant in {"ir", "soft-ir", "soft-ir-individual"}:
            references = ("R", "I") if args.ir_reference == "both" else (args.ir_reference,)
            config["benchmark_costs"] = {
                member.consumer_id: min(results[mode]["consumer_costs"][member.consumer_id]
                                        for mode in references)
                for member in data.members
            }
        return config

    # Export the single-model cap/BB/soft-IR formulation without solving.
    if args.export_model and args.variant not in {"ir", "soft-ir", "soft-ir-individual"}:
        model = EnergyCommunityModel(data, mode="DP", config=configuration(args.variant),
                                     verbose=args.verbose)
        model.build_model()
        args.export_model.parent.mkdir(parents=True, exist_ok=True)
        model.m.write(str(args.export_model))
        print(f"Exported model to {args.export_model}")
        return

    for mode in ("R", "I", "C"):
        models[mode], results[mode] = _solve_model(data, mode, common, args.verbose)
    output = q2_output_directory(args, results_dir)
    if not args.export_model:
        save_q2_results(models, results, output, args)
    for variant in variants:
        label = {"ir": "DP_ir_individual", "soft-ir": "DP_soft_ir_uniform",
                 "soft-ir-individual": "DP_soft_ir_individual"}.get(
            variant, f"DP_{variant}"
        )
        model = EnergyCommunityModel(data, mode="DP", config=configuration(variant),
                                     verbose=args.verbose)
        model.build_model()
        if args.export_model:
            args.export_model.parent.mkdir(parents=True, exist_ok=True)
            model.m.write(str(args.export_model))
            print(f"Exported model to {args.export_model}")
            return
        models[label] = model
        if model.config.get("price_scope") == "individual" or variant in {"soft-ir", "soft-ir-individual"}:
            supported = model.warm_start_from_central(models["C"])
            print(f"{label}: central-dispatch start {'found' if supported else 'not found'}")
        results[label] = model.solve()
        # Checkpoint each solve, including infeasible/time-limit runs with no incumbent.
        save_q2_results(models, results, output, args)
        cost = results[label].get("objective_value")
        if cost is not None:
            cost_text = f"{cost:.6f} DKK"
        elif results[label].get("soft_ir_shortfall_incumbent_DKK") is not None:
            cost_text = (f"phase 1 shortfall incumbent {results[label]['soft_ir_shortfall_incumbent_DKK']:.6f} DKK; "
                         "minimum not proven")
        else:
            cost_text = "no feasible solution found"
        print(f"{label}: {cost_text} ({results[label]['status']})")
    print(f"CSV results saved by save_q2_results(): {output}")
    from src.q2_reporting import generate_q2_report
    generate_q2_report(output, args.compare_results, args.diagnose_ir, args.community)


def run_q3_pricing(data, args, results_dir=RESULTS_DIR):
    """Solve Q3 pricing variants and evaluate their fixed prices out of sample."""
    import json

    from src.stochastic_model import (
        StochasticPricingModel,
        draw_scenario_sets,
        evaluate_prices_on_scenarios,
        expected_value_scenario,
        make_model_config,
    )

    config = make_model_config(
        data, price_min=0.0 if args.price_min is None else args.price_min,
        price_max=args.price_max,
        daily_energy_rule=args.daily_energy_rule, cap_factor=args.cap_factor,
        ir_reference=args.ir_reference, time_limit=args.time_limit, mip_gap=args.mip_gap,
        discount=args.discount, penalty=args.penalty,
        cvar_alpha=args.cvar_alpha, cvar_weight=args.cvar_weight,
        cc_epsilon=args.cc_epsilon, cc_tolerance=args.cc_tolerance,
    )
    config = {key: value for key, value in config.items() if value is not None}
    expected = expected_value_scenario(data, quantities=tuple(args.uncertainty))
    effective_n = 1 if args.model == "det" else args.n_scenarios
    in_sample, oos_scenarios, seed_metadata = draw_scenario_sets(
        data, effective_n, args.n_oos, args.seed, args.oos_seed,
        quantities=tuple(args.uncertainty),
    )
    expected_manifest = [{"id": "expected", "probability": 1.0,
                          "theta": expected["theta"], "index": {}}]
    in_manifest = expected_manifest if args.model == "det" else [{"id": scenario["id"], "probability": scenario["probability"],
                    "theta": scenario["theta"],
                    "index": {f"{quantity}:{cid}": index
                              for (quantity, cid), index in scenario["index"].items()}}
                   for scenario in in_sample]
    oos_manifest = [{"id": scenario["id"], "probability": scenario["probability"],
                     "theta": scenario["theta"],
                     "index": {f"{quantity}:{cid}": index
                               for (quantity, cid), index in scenario["index"].items()}}
                    for scenario in oos_scenarios]

    def solve(scenarios, model_config=config, price_start=None):
        model = StochasticPricingModel(data, scenarios, model_config,
                                       verbose=args.verbose, price_start=price_start)
        try:
            result = model.solve()
            return result
        finally:
            model.dispose()

    results = {}
    if args.model in {"det", "compare"}:
        deterministic = solve([expected])
        deterministic["oos"] = evaluate_prices_on_scenarios(
            deterministic["prices_x_it"], oos_scenarios, data, config)
        results["DP_det"] = deterministic

    if args.model in {"sdp_e", "compare"}:
        # Explicit cross-check: the expected-value singleton and DP_det use this same class.
        consistency = solve([expected])
        if args.model == "compare":
            reference = results["DP_det"]
        else:
            reference = solve([expected])
        consistency_error = max(
            abs(consistency["objective_value_DKK"] - reference["objective_value_DKK"]),
            max(abs(consistency["prices_x_it"][cid][t] - reference["prices_x_it"][cid][t])
                for cid in data.member_ids for t in range(24)),
        )
        if consistency_error >= 1e-6:
            raise RuntimeError(f"DP_det / expected-scenario SDP_E consistency failed: {consistency_error:g}")
        residuals_ok = all(
            value < 1e-6 for key, value in consistency["diagnostics"].items()
            if key in {"kkt_primal_residual", "kkt_stationarity_residual",
                       "kkt_complementarity_residual", "payment_identity_residual"})
        if not residuals_ok:
            raise RuntimeError(f"Expected-scenario KKT/payment residual check failed: {consistency['diagnostics']}")
        stochastic = solve(in_sample, price_start=results["DP_det"]["prices_x_it"]
                   if args.model == "compare" else None)
        stochastic["oos"] = evaluate_prices_on_scenarios(
            stochastic["prices_x_it"], oos_scenarios, data, config)
        stochastic["consistency_check"] = {
            "expected_singleton_objective_difference_DKK": abs(
                consistency["objective_value_DKK"] - reference["objective_value_DKK"]),
            "expected_singleton_max_price_difference": max(
                abs(consistency["prices_x_it"][cid][t] - reference["prices_x_it"][cid][t])
                for cid in data.member_ids for t in range(24)),
            "residuals_below_1e-6": residuals_ok,
        }
        results["SDP_E"] = stochastic

    if args.model in {"sdp_cvar", "compare"}:
        cvar_config = {**config, "objective_type": "cvar"}
        cvar_result = solve(in_sample, cvar_config,
                    results.get("SDP_E", results.get("DP_det", {})).get("prices_x_it"))
        cvar_result["oos"] = evaluate_prices_on_scenarios(
            cvar_result["prices_x_it"], oos_scenarios, data, config)
        results["SDP_CVaR"] = cvar_result

    if args.model in {"sdp_cc", "compare"}:
        cc_config = {**config, "cc_target": args.cc_target}
        cc_result = solve(in_sample, cc_config,
                  results.get("SDP_E", results.get("DP_det", {})).get("prices_x_it"))
        cc_result["oos"] = evaluate_prices_on_scenarios(
            cc_result["prices_x_it"], oos_scenarios, data, config)
        results["SDP_CC"] = cc_result

    if args.model == "compare":
        print("\nQ3 side-by-side comparison")
        print(f"{'Model':<10} {'IS objective':>13} {'IS expected':>13} {'IS CVaR':>11} "
              f"{'OOS mean':>13} {'OOS CVaR95':>13} {'Cap rate':>9} "
              f"{f'BB < -{args.cc_tolerance:g}':>11} {'BB mean':>11} {'BB worst':>11} "
              f"{'max E[IR]':>11} {'V/L/SOS1':>18} {'Runtime s':>11}")
        for label, result in results.items():
            oos = result["oos"]["summary"]
            cap_rate = oos["cap_exceedance"]["scenario_frequency"]
            bb_beyond_tolerance = sum(
                row["budget_balance_DKK"] < -args.cc_tolerance
                for row in result["oos"]["scenarios"])
            bb_beyond_tolerance /= len(result["oos"]["scenarios"])
            in_sample_cvar = result.get("in_sample_cvar_DKK", float("nan"))
            print(f"{label:<10} {result['objective_value_DKK']:>13.3f} "
                  f"{result['expected_cost_DKK']:>13.3f} {in_sample_cvar:>11.3f} "
                  f"{oos['community_cost_DKK']['mean']:>13.3f} "
                  f"{oos['community_cost_DKK']['cvar_95']:>13.3f} "
                  f"{cap_rate:>9.3f} {bb_beyond_tolerance:>11.3f} "
                  f"{oos['bb_mean_DKK']:>11.3f} {oos['bb_min_DKK']:>11.3f} "
                  f"{oos['ir']['max_expected_ir_violation_DKK']:>11.3f} "
                  f"{result['model_size']['variables_continuous']:>5d}/"
                  f"{result['model_size']['linear_constraints']:>5d}/"
                  f"{result['model_size']['sos1_constraints']:>4d} "
                  f"{result['runtime_seconds']:>11.2f}")
        residual_keys = ("kkt_primal_residual", "kkt_stationarity_residual",
                         "kkt_complementarity_residual", "payment_identity_residual")
        print("\nQ3 price and optimality diagnostics")
        for label, result in results.items():
            all_prices = [price for member_prices in result["prices_x_it"].values()
                          for price in member_prices]
            diagnostic = result["diagnostics"]
            residuals = [diagnostic[key] for key in residual_keys]
            residual_text = "/".join(f"{value:.2e}" for value in residuals)
            residual_status = "PASS" if all(value < 1e-6 for value in residuals) else "FAIL"
            print(f"{label:<10} min(x_it)={min(all_prices):.6f} "
                  f"max(x_it)={max(all_prices):.6f} "
                  f"max_simultaneous_battery_kW="
                  f"{diagnostic['max_simultaneous_battery_kW']:.3e} "
                  f"KKT/primal/stationarity/complementarity/payment="
                  f"{residual_text} {residual_status}")

    output = args.output_dir or results_dir / args.community
    output.mkdir(parents=True, exist_ok=True)
    output_file = output / f"Q3_{args.model}_N{effective_n}_seed{args.seed}.json"
    payload = {
        "question": 3, "community": args.community, "day": args.day,
        "model": args.model, "configuration": config, "seeds": seed_metadata,
        "expected_scenario": expected_manifest,
        "in_sample_scenarios": in_manifest, "oos_scenarios": oos_manifest,
        "results": results,
    }
    with output_file.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
    print(f"Q3 structured results saved to {output_file}")

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--community", default="base", help=f"base (shipped) or your own params_community_<name>.json; available: {list_communities()}")
    ap.add_argument("--day", default="d1", help="d1 (base case) ... d7")
    ap.add_argument("--members", action="store_true", help="print the Assignment 1 summary of every member")
    ap.add_argument("--demo", action="store_true", help="run the scenario-generation demonstration")
    ap.add_argument("--sensitivity", action="store_true",
                    help="run Q1 tariff/penalty/cap or Q2 discount/cap sensitivity analyses")
    ap.add_argument("--question", type=int, choices=(1, 2, 3), default=1,
                    help="experiment to run (default: 1, the existing Q1 comparison)")
    q2 = ap.add_argument_group("Question 2 options (use with --question 2)")
    q2.add_argument("--variant", choices=("cap", "bb", "soft-ir", "soft-ir-individual", "ir", "all"), default="cap")
    q2.add_argument("--price-scope", choices=("uniform", "individual"), default=None,
                    help="cap/BB pricing scope (default: uniform); soft-ir-individual and ir use individual prices")
    q2.add_argument("--ir-reference", choices=("R", "I", "both"), default="both")
    q2.add_argument("--discount", type=float)
    q2.add_argument("--penalty", type=float)
    q2.add_argument("--cap-factor", type=float, default=1.0)
    q2.add_argument("--price-min", type=float,
                    help="minimum for uniform prices; individual-price models always use a 0 lower bound")
    q2.add_argument("--price-max", type=float)
    q2.add_argument("--daily-energy-rule", choices=("fixed", "minimum"), default="minimum",
                    help="daily load constraint for Q2 and its R/I/C benchmarks (default: minimum-energy inequality)")
    q2.add_argument("--time-limit", type=float, default=300.0)
    q2.add_argument("--mip-gap", type=float, default=1e-4)
    q2.add_argument("--export-model", type=Path, help="write the DP LP/SOS model without solving")
    q2.add_argument("--output-dir", type=Path)
    q2.add_argument("--verbose", action="store_true")
    q2.add_argument("--report-only", action="store_true",
                    help="create plots and tables from saved CSVs without rerunning DP")
    q2.add_argument("--compare-results", type=Path, action="append", default=[],
                    help="also compare an existing Q2 result folder; repeat for several folders")
    q2.add_argument("--diagnose-ir", action="store_true",
                    help="minimize participation shortfalls by repricing the saved fixed BB/C dispatch")
    q3 = ap.add_argument_group("Question 3 options (use with --question 3)")
    q3.add_argument("--study", choices=("none", "study1", "study2a", "study2b", "report", "all"),
                    default="none", help="run a cached Q3 batch study or flagship report")
    q3.add_argument("--force", action="store_true",
                    help="re-solve Q3 study runs even when matching cache entries exist")
    q3.add_argument("--model", choices=("det", "sdp_e", "sdp_cvar", "sdp_cc", "compare"), default="sdp_e",
                    help="DP_det, SDP_E, SDP_CVaR, SDP_CC, or all four with a comparison table")
    q3.add_argument("--cvar-alpha", type=float, default=0.80)
    q3.add_argument("--cvar-weight", type=float, default=0.50)
    q3.add_argument("--cc-target", choices=("bb", "cap", "ir"), default="bb")
    q3.add_argument("--cc-epsilon", type=float, default=0.20)
    q3.add_argument("--cc-tolerance", type=float, default=1.0)
    q3.add_argument("--n-scenarios", type=int, default=5,
                    help="number of nested in-sample scenarios for SDP_E")
    q3.add_argument("--n-oos", type=int, default=100,
                    help="number of independent out-of-sample scenarios")
    q3.add_argument("--seed", type=int, default=42, help="in-sample scenario seed")
    q3.add_argument("--oos-seed", type=int,
                    help="OOS seed (default: in-sample seed + 1)")
    q3.add_argument("--uncertainty", choices=("profile", "cL"), nargs="+",
                    default=("profile",), help="uncertain preference quantities")
    args = ap.parse_args(argv)
    if args.variant in {"ir", "soft-ir-individual"} and args.price_scope == "uniform":
        ap.error(f"The {args.variant} variant uses individual prices; omit --price-scope or use individual")
    if args.variant == "all" and args.price_scope is not None:
        ap.error("--variant all uses its specified pricing scopes; omit --price-scope")
    if args.report_only:
        if args.question != 2 or args.export_model:
            ap.error("--report-only requires --question 2 and cannot be combined with --export-model")
        from src.q2_reporting import generate_q2_report
        generate_q2_report(q2_output_directory(args), args.compare_results,
                           args.diagnose_ir, args.community)
        return
    if args.variant == "all" and args.export_model:
        ap.error("--export-model needs a single variant")
    if args.question == 3 and args.sensitivity:
        ap.error("--sensitivity is for Q1 or Q2; use --study for Q3 sensitivity studies")
    if args.question == 1 and args.export_model:
        ap.error("--export-model requires --question 2")

    com = load_community(args.community, day=args.day)
    if args.question == 3 and args.study != "none":
        from src.q3_experiments import run_q3_study
        run_q3_study(
            com, args.study, force=args.force,
            output_root=args.output_dir or RESULTS_DIR / args.community / "Q3_studies",
            price_bounds=(0.0 if args.price_min is None else args.price_min,
                          args.price_max),
            daily_energy_rule=args.daily_energy_rule,
            mip_gap=args.mip_gap, time_limit=args.time_limit, seed=args.seed,
            oos_seed=args.oos_seed or (args.seed + 1), n_oos=args.n_oos,
            quantities=tuple(args.uncertainty),
        )
        return
    print(com.summary(), "\n")
    if args.members:
        for m in com.members:
            print(m.summary(), "\n")
    print("Cap profile (kW):", " ".join(f"{x:.1f}" for x in com.contract.capacity_limit_kW))
    ic = com.contract.individual_capacity_limit_kW
    print("Individual caps in model I (kW), hour 0 / hour 11:",
          "  ".join(f"{cid} ({com.member(cid).archetype}) {ic[cid][0]:.2f}/{ic[cid][11]:.2f}" for cid in ("C1", "C1_PVB", "C4", "C4_PVB") if cid in com.member_ids))
    if args.question == 1:
        out_dir = RESULTS_DIR / args.community
        out_dir.mkdir(parents=True, exist_ok=True)
        model_r, res_r = run_q1_base_comparison(com, out_dir)
    elif args.sensitivity:
        run_q2_uniform_sensitivity(com, RESULTS_DIR / args.community / "Q2_uniform_sensitivity",
                                   time_limit=args.time_limit,
                                   daily_energy_rule=args.daily_energy_rule)
    elif args.question == 2:
        run_q2_pricing(com, args, RESULTS_DIR)
    if args.sensitivity and args.question == 1:
        sensitivity_dir = RESULTS_DIR / args.community / "Q1_sensitivity"
        sensitivity_dir.mkdir(parents=True, exist_ok=True)
        run_sensitivity_study(com, sensitivity_dir, reference_model=model_r, reference_result=res_r)
        print(f"Sensitivity analysis complete. Check the '{sensitivity_dir.relative_to(Path.cwd())}' folder for plots.")
    elif args.question == 3:
        run_q3_pricing(com, args, RESULTS_DIR)
    if args.demo:
        import runpy
        runpy.run_module("src.scenario_generation", run_name="__main__")


if __name__ == "__main__":
    try:
        main()
    except gp.GurobiError as error:
        if error.errno == 10010:
            raise SystemExit(
                "The model exceeds the restricted Gurobi licence. Activate an academic licence. "
                "To inspect Q2 without solving, run: python main.py --question 2 "
                "--variant cap --export-model results/Q2_DP.lp"
            ) from error
        raise
