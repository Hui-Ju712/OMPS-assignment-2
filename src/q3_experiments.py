"""Cached Question 3 batch experiments, tables, and publication figures."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import gurobipy as gp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.stochastic_model import (
    StochasticPricingModel,
    draw_scenario_sets,
    evaluate_prices_on_scenarios,
    expected_value_scenario,
    make_model_config,
    _prepare_scenarios,
)


DEFAULTS = {
    "price_bounds": (0.0, None),
    "daily_energy_rule": "minimum",
    "mip_gap": 1e-4,
    "time_limit": 240.0,
    "seed": 42,
    "oos_seed": 43,
    "n_oos": 100,
    "quantities": ("profile",),
}
STUDY1_N = (1, 2, 3, 5, 8, 10)
STUDY2A_WEIGHTS = (0.0, 0.25, 0.50, 0.75, 1.0)
STUDY2B_EPSILONS = (0.0, 0.2, 0.4, 0.6, 1.0)
RESIDUAL_KEYS = (
    "kkt_primal_residual", "kkt_stationarity_residual",
    "kkt_complementarity_residual", "payment_identity_residual",
)


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} to JSON")


def _canonical_json(value: Any) -> str:
    return json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"),
                      default=_json_default, allow_nan=False)


def _json_safe(value: Any):
    if isinstance(value, dict):
        return {str(key) if isinstance(key, (str, int, float, bool)) or key is None
                else repr(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, set):
        return sorted((_json_safe(item) for item in value), key=repr)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _weighted_cvar(costs: list[float], probabilities: list[float], alpha: float) -> float:
    candidates = sorted(set(float(value) for value in costs))
    return min(eta + sum(probability * max(cost - eta, 0.0)
                         for cost, probability in zip(costs, probabilities)) / (1.0 - alpha)
               for eta in candidates)


def _compact_oos(evaluation: dict) -> tuple[dict, list[dict]]:
    summary = evaluation["summary"]
    costs = summary["community_cost_DKK"]
    balance = summary["budget_balance_DKK"]
    ir = summary["ir"]
    scenarios = [{
        "scenario_id": row["scenario_id"],
        "probability": row["probability"],
        "community_cost_DKK": float(row["community_cost_DKK"]),
        "external_grid_DKK": float(row["external_grid_cost_DKK"]),
        "operating_cost_DKK": float(row["total_operating_cost_DKK"]),
        "budget_balance_DKK": float(row["budget_balance_DKK"]),
        "exceedance_kWh": float(row["exceedance_kWh"]),
        "disutility_DKK": float(sum(
            member["disutility_DKK"] for member in row["members"].values())),
        "pv_cost_DKK": float(sum(
            member["pv_cost_DKK"] for member in row["members"].values())),
    } for row in evaluation["scenarios"]]
    metrics = {
        "oos_mean_DKK": float(costs["mean"]),
        "oos_std_DKK": float(costs["std"]),
        "oos_cvar90_DKK": float(costs["cvar_90"]),
        "oos_cvar95_DKK": float(costs["cvar_95"]),
        "oos_cap_rate": float(summary["cap_exceedance"]["scenario_frequency"]),
        "oos_bb_deficit_rate": float(summary["bb_deficit_frequency"]),
        "oos_bb_lt_neg1_rate": float(np.mean([
            row["budget_balance_DKK"] < -1.0 for row in evaluation["scenarios"]])),
        "oos_bb_mean_DKK": float(balance["mean"]),
        "oos_bb_worst_DKK": float(balance["min"]),
        "oos_max_expected_ir_DKK": float(ir["max_expected_ir_violation_DKK"]),
        "oos_ir_scenario_rate": float(ir["scenario_violation_frequency"]),
    }
    return metrics, scenarios


def _objective_component_frame(component_samples: dict, penalty: float) -> pd.DataFrame:
    """Summarize objective components from the flagship report's shared scenarios."""
    components = (
        "total_cost_DKK", "external_grid_DKK", "operating_cost_DKK",
        "disutility_DKK", "pv_cost_DKK", "cap_penalty_DKK", "exceedance_kWh",
    )
    rows = []
    for model, scopes in component_samples.items():
        for scope in ("IS", "OOS"):
            values_by_component = {component: [] for component in components}
            for sample in scopes.get(scope, []):
                total = float(sample["community_cost_DKK"])
                external_value = sample.get("external_grid_DKK")
                if external_value is None:
                    external_value = sample["external_grid_cost_DKK"]
                external = float(external_value)
                if "exceedance_kWh" in sample:
                    exceedance = float(sample["exceedance_kWh"])
                else:
                    exceedance = float(sum(sample.get("exceedance_kW", [])))
                values = {
                    "total_cost_DKK": total,
                    "external_grid_DKK": external,
                    "operating_cost_DKK": float(sample.get(
                        "operating_cost_DKK",
                        sample.get("total_operating_cost_DKK", total - external))),
                    "cap_penalty_DKK": penalty * exceedance,
                    "exceedance_kWh": exceedance,
                }
                if scope == "OOS":
                    values["disutility_DKK"] = float(sample["disutility_DKK"])
                    values["pv_cost_DKK"] = float(sample["pv_cost_DKK"])
                for component, value in values.items():
                    values_by_component[component].append(value)

            for component, values in values_by_component.items():
                if not values:
                    continue
                ordered = sorted(values)
                tail_count = max(1, math.ceil(0.05 * len(values)))
                rows.append({
                    "model": model, "scope": scope, "component": component,
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=0)),
                    "min": min(values),
                    "p50": float(np.percentile(values, 50)),
                    "p95": float(np.percentile(values, 95)),
                    "cvar95": float(np.mean(ordered[-tail_count:])),
                    "max": max(values),
                })
    return pd.DataFrame(rows, columns=(
        "model", "scope", "component", "mean", "std", "min", "p50",
        "p95", "cvar95", "max"))


def _record_result(model_result: dict, oos_eval: dict, run_parameters: dict) -> dict:
    oos_metrics, oos_scenarios = _compact_oos(oos_eval)
    in_sample = model_result["in_sample"]
    costs = [float(row["community_cost_DKK"]) for row in in_sample]
    probabilities = [float(row["probability"]) for row in in_sample]
    is_cvar = model_result.get("in_sample_cvar_DKK")
    if is_cvar is None:
        is_cvar = _weighted_cvar(costs, probabilities, 0.80)
    diagnostics = model_result["diagnostics"]
    max_kkt = max(float(diagnostics[key]) for key in RESIDUAL_KEYS)
    prices = [float(value) for member_prices in model_result["prices_x_it"].values()
              for value in member_prices]
    size = model_result["model_size"]
    record = {
        "status": model_result["status"],
        "is_objective_DKK": float(model_result["objective_value_DKK"]),
        "is_expected_cost_DKK": float(model_result["expected_cost_DKK"]),
        "is_cvar_DKK": float(is_cvar),
        "mip_gap": float(model_result["mip_gap"]),
        "runtime_seconds": float(model_result["runtime_seconds"]),
        "vars_continuous": int(size["variables_continuous"]),
        "vars_binary": int(size["variables_binary"]),
        "linear_constraints": int(size["linear_constraints"]),
        "sos1_constraints": int(size["sos1_constraints"]),
        "max_price_DKK": max(prices),
        "min_price_DKK": min(prices),
        "max_simultaneous_battery_kW": float(diagnostics["max_simultaneous_battery_kW"]),
        "max_kkt_residual": max_kkt,
        **oos_metrics,
        "prices_x_it": model_result["prices_x_it"],
        "in_sample": in_sample,
        "oos_scenarios": oos_scenarios,
        "diagnostics": diagnostics,
        "run_parameters": run_parameters,
    }
    for key in ("eta_var_DKK", "cc_violated_scenarios", "cc_in_sample_violation_prob"):
        if key in model_result:
            record[key] = model_result[key]
    return record


def _base_config(data, *, price_bounds, daily_energy_rule, mip_gap, time_limit):
    return make_model_config(
        data, price_min=price_bounds[0], price_max=price_bounds[1],
        daily_energy_rule=daily_energy_rule, mip_gap=mip_gap, time_limit=time_limit,
        cvar_alpha=0.80, cvar_weight=0.50, cc_target="none",
        cc_epsilon=0.20, cc_tolerance=1.0,
    )


def _attach_cached_benchmarks(data, scenarios: list[dict], config: dict,
                              cache_dir: Path, data_fingerprint: str, tag: str):
    signature = [{"id": scenario.get("id"), "theta": scenario.get("theta"),
                  "index": scenario.get("index")} for scenario in scenarios]
    digest = hashlib.sha256(_canonical_json({
        "data": data_fingerprint, "tag": tag, "scenarios": signature,
        "ir_reference": config.get("ir_reference", "both"),
        "daily_energy_rule": config.get("daily_energy_rule", "minimum"),
        "cap_factor": config.get("cap_factor", 1.0),
        "discount": config.get("discount"), "penalty": config.get("penalty"),
    }).encode("utf-8")).hexdigest()[:16]
    path = cache_dir / f"benchmarks_{tag}_{digest}.json"
    scenario_ids = [scenario.get("id") for scenario in scenarios]
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("scenario_ids") == scenario_ids:
            benchmark_rows = saved["benchmark_costs"]
        else:
            benchmark_rows = None
    else:
        benchmark_rows = None
    if benchmark_rows is None:
        prepared = _prepare_scenarios(data, scenarios, config, compute_benchmarks=True)
        benchmark_rows = [item["benchmark_costs"] for item in prepared]
        path.write_text(json.dumps({"scenario_ids": scenario_ids,
                                    "benchmark_costs": benchmark_rows},
                                   indent=2, allow_nan=False, default=_json_default),
                        encoding="utf-8")
        print(f"Cached {tag} scenario benchmarks: {path}")
    for scenario, benchmark in zip(scenarios, benchmark_rows):
        scenario["benchmark_costs"] = benchmark


def _context(data, *, output_root=None, price_bounds=DEFAULTS["price_bounds"],
             daily_energy_rule=DEFAULTS["daily_energy_rule"],
             mip_gap=DEFAULTS["mip_gap"], time_limit=DEFAULTS["time_limit"],
             seed=DEFAULTS["seed"], oos_seed=DEFAULTS["oos_seed"],
             n_oos=DEFAULTS["n_oos"], quantities=DEFAULTS["quantities"],
             force=False):
    if output_root is None:
        community_slug = str(data.community_id).removeprefix("EC_").lower()
        output_root = Path(__file__).resolve().parents[1] / "results" / community_slug / "Q3_studies"
    output_root = Path(output_root)
    cache_dir = output_root / "cache"
    figure_dir = output_root / "figures"
    cache_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    all_in_sample, oos, metadata = draw_scenario_sets(
        data, 10, n_oos, seed, oos_seed, quantities=tuple(quantities))
    expected = expected_value_scenario(data, quantities=tuple(quantities))
    fingerprint = hashlib.sha256(_canonical_json(data.raw).encode("utf-8")).hexdigest()
    config = _base_config(data, price_bounds=price_bounds,
                          daily_energy_rule=daily_energy_rule,
                          mip_gap=mip_gap, time_limit=time_limit)
    _attach_cached_benchmarks(data, all_in_sample, config, cache_dir, fingerprint, "is")
    _attach_cached_benchmarks(data, oos, config, cache_dir, fingerprint, "oos")
    _attach_cached_benchmarks(data, [expected], config, cache_dir, fingerprint, "expected")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
        "savefig.dpi": 300,
    })
    return {
        "data": data, "output_root": output_root, "cache_dir": cache_dir,
        "figure_dir": figure_dir, "all_in_sample": all_in_sample,
        "oos": oos, "expected": expected, "metadata": metadata,
        "fingerprint": fingerprint, "config": config, "force": force,
        "memory_cache": {}, "base_parameters": {
            "community": data.community_id, "day": data.day,
            "data_fingerprint": fingerprint, "price_bounds": list(price_bounds),
            "daily_energy_rule": daily_energy_rule, "mip_gap": mip_gap,
            "time_limit": time_limit, "seed": seed, "oos_seed": oos_seed,
            "n_oos": n_oos, "quantities": list(quantities),
        },
    }


def _prefix(ctx: dict, n: int) -> list[dict]:
    if not 1 <= n <= len(ctx["all_in_sample"]):
        raise ValueError(f"n must be between 1 and {len(ctx['all_in_sample'])}")
    scenarios = [dict(scenario) for scenario in ctx["all_in_sample"][:n]]
    for scenario in scenarios:
        scenario["probability"] = 1.0 / n
    return scenarios


def _cache_value_matches(left, right) -> bool:
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _cache_value_matches(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _cache_value_matches(left[key], right[key]) for key in left)
    if (isinstance(left, (int, float)) and not isinstance(left, bool)
            and isinstance(right, (int, float)) and not isinstance(right, bool)):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
    return left == right


def _cache_problem_matches(record: dict, parameters: dict) -> bool:
    cached = record.get("run_parameters")
    if not isinstance(cached, dict):
        return False
    keys = ("label", "n_in_sample", "scenario_ids", "seed", "oos_seed", "n_oos",
            "quantities", "price_bounds", "daily_energy_rule", "mip_gap",
            "community", "day")
    if any(not _cache_value_matches(cached.get(key), parameters.get(key)) for key in keys):
        return False
    cached_fingerprint = cached.get("data_fingerprint")
    current_fingerprint = parameters.get("data_fingerprint")
    if cached_fingerprint is not None and current_fingerprint is not None:
        def normalized_fingerprint(value):
            if isinstance(value, str):
                return value.strip().lower()
            return _canonical_json(value)
        if normalized_fingerprint(cached_fingerprint) != normalized_fingerprint(current_fingerprint):
            return False
    cached_config = cached.get("model_config", {})
    current_config = parameters.get("model_config", {})
    model_keys = ("objective_type", "cvar_alpha", "cvar_weight", "cc_target",
                  "cc_epsilon", "cc_tolerance")
    return all(_cache_value_matches(cached_config.get(key), current_config.get(key))
               for key in model_keys)


def _cache_rank_value(record: dict, key: str) -> float:
    value = record.get(key)
    return (float(value) if value is not None and math.isfinite(float(value))
            else math.inf)


def _find_optimal_cache(ctx: dict, parameters: dict) -> tuple[dict, Path] | None:
    matches = []
    for path in sorted(ctx["cache_dir"].glob("*.json")):
        if path.name.startswith("benchmarks_"):
            continue
        try:
            with path.open(encoding="utf-8") as stream:
                record = json.load(stream)
        except (OSError, json.JSONDecodeError):
            continue
        if record.get("status") != "Optimal" or not _cache_problem_matches(record, parameters):
            continue

        matches.append(((_cache_rank_value(record, "mip_gap"),
                 _cache_rank_value(record, "is_objective_DKK"),
                 _cache_rank_value(record, "runtime_seconds"), path.name),
                record, path))
    if not matches:
        return None
    _, record, path = min(matches, key=lambda item: item[0])
    return record, path


def _safe_cached_solve(ctx: dict, label: str, scenarios: list[dict], config: dict,
                       *, n: int | None, force: bool | None = None,
                       retry_no_incumbent: bool = False,
                       primal_start: dict | None = None,
                       price_start: dict | None = None) -> dict:
    parameters = {**ctx["base_parameters"], "label": label, "n_in_sample": n,
                  "model_config": config,
                  "scenario_ids": [scenario.get("id") for scenario in scenarios]}
    key_parameters = {key: value for key, value in parameters.items() if key != "time_limit"}
    key_parameters["model_config"] = {
        key: value for key, value in config.items() if key != "time_limit"}
    digest = hashlib.sha256(_canonical_json(key_parameters).encode("utf-8")).hexdigest()[:16]
    run_key = f"{label.lower().replace(' ', '_')}_n{n or 1}_{digest}"
    cache_path = ctx["cache_dir"] / f"{run_key}.json"
    force = ctx["force"] if force is None else force
    if run_key in ctx["memory_cache"]:
        record = ctx["memory_cache"][run_key]
        if not (retry_no_incumbent and record.get("status") == "TimeLimitNoIncumbent"):
            return record
    if not force:
        optimal = _find_optimal_cache(ctx, parameters)
        if optimal is not None:
            record, source = optimal
            ctx["memory_cache"][run_key] = record
            print(f"Cache hit: {label} N={n or 1} ({source.name})")
            return record
    if cache_path.exists() and not force:
        with cache_path.open(encoding="utf-8") as stream:
            record = json.load(stream)
        if "Gurobi status 9" in record.get("error", ""):
            record["status"] = "TimeLimitNoIncumbent"
        if not (retry_no_incumbent and record.get("status") == "TimeLimitNoIncumbent"):
            ctx["memory_cache"][run_key] = record
            print(f"Cache hit: {label} N={n or 1}")
            return record
        print(f"Retrying {label} N={n or 1} after cached no-incumbent time limit")

    print(f"Solving {label} N={n or 1} ...", flush=True)
    failure_metadata = {}
    try:
        model = StochasticPricingModel(ctx["data"], scenarios, config,
                                       price_start=price_start,
                                       primal_start=primal_start)
        try:
            try:
                result = model.solve()
            except RuntimeError:
                failure_metadata = {
                    "solver_status": int(model.m.Status),
                    "runtime_seconds": float(model.m.Runtime),
                    "model_size": model.model_size(),
                }
                raise
        finally:
            model.dispose()
        evaluation = evaluate_prices_on_scenarios(
            result["prices_x_it"], ctx["oos"], ctx["data"], config,
            tie_breaking="optimistic")
        record = _record_result(result, evaluation, parameters)
    except (RuntimeError, ValueError, gp.GurobiError) as error:
        status = ("TimeLimitNoIncumbent"
                  if failure_metadata.get("solver_status") == gp.GRB.TIME_LIMIT
                  else "Infeasible")
        size = failure_metadata.get("model_size", {})
        record = {
            "status": status, "error": f"{type(error).__name__}: {error}",
            "is_objective_DKK": None, "is_expected_cost_DKK": None,
            "is_cvar_DKK": None, "mip_gap": None,
            "runtime_seconds": failure_metadata.get("runtime_seconds"),
            "vars_continuous": size.get("variables_continuous"),
            "vars_binary": size.get("variables_binary"),
            "linear_constraints": size.get("linear_constraints"),
            "sos1_constraints": size.get("sos1_constraints"),
            "max_price_DKK": None, "min_price_DKK": None,
            "max_simultaneous_battery_kW": None, "max_kkt_residual": None,
            "oos_mean_DKK": None, "oos_std_DKK": None,
            "oos_cvar90_DKK": None, "oos_cvar95_DKK": None,
            "oos_cap_rate": None, "oos_bb_deficit_rate": None,
            "oos_bb_lt_neg1_rate": None, "oos_bb_mean_DKK": None,
            "oos_bb_worst_DKK": None, "oos_max_expected_ir_DKK": None,
            "oos_ir_scenario_rate": None, "prices_x_it": None,
            "in_sample": [], "oos_scenarios": [], "run_parameters": parameters,
        }
    temporary = cache_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False,
                                    default=_json_default), encoding="utf-8")
    temporary.replace(cache_path)
    ctx["memory_cache"][run_key] = record
    return record


def _expected_record(ctx: dict, *, force=None) -> dict:
    config = {**ctx["config"], "objective_type": "expected", "cc_target": "none"}
    return _safe_cached_solve(ctx, "DP_det", [ctx["expected"]], config,
                              n=None, force=force)


def _expected_sdp_record(ctx: dict, n: int, *, force=None) -> dict:
    config = {**ctx["config"], "objective_type": "expected", "cc_target": "none"}
    return _safe_cached_solve(ctx, "SDP_E", _prefix(ctx, n), config,
                              n=n, force=force)


def _build_cvar_warm_start(ctx: dict, base_record: dict,
                           scenarios: list[dict], alpha: float) -> dict:
    """Build a feasible dispatch start by evaluating the SDP_E prices in sample."""
    prices = base_record.get("prices_x_it")
    if prices is None:
        return {}
    evaluation = evaluate_prices_on_scenarios(
        prices, scenarios, ctx["data"], ctx["config"], tie_breaking="optimistic")
    scenario_starts = []
    costs = []
    probabilities = []
    for row in evaluation["scenarios"]:
        members = {}
        for consumer_id, response in row["members"].items():
            member = ctx["data"].member(consumer_id)
            if member.has_battery:
                soc = []
                state = float(member.battery_initial_soc_kWh)
                for charge, discharge in zip(response["charge_kWh"], response["discharge_kWh"]):
                    state += charge * member.battery_charging_efficiency
                    state -= discharge / member.battery_discharging_efficiency
                    soc.append(state)
            else:
                soc = [0.0] * 24
            members[consumer_id] = {
                "load": response["load_kWh"],
                "pv": response["pv_kWh"],
                "dev": response["deviation_kWh"],
                "p_ch": response["charge_kWh"],
                "p_dis": response["discharge_kWh"],
                "soc": soc,
            }
        imports = row["imports_kW"]
        exports = row["exports_kW"]
        exceedance = row["exceedance_kW"]
        below_values = [max(0.0, imp - exc) for imp, exc in zip(imports, exceedance)]
        cap_values = (ctx["data"].contract.capacity_limit_kW
                      * float(ctx["config"].get("cap_factor", 1.0)))
        scenario_starts.append({
            "members": members,
            "P_imp": imports,
            "P_exp": exports,
            "P_below": below_values,
            "P_exc": exceedance,
            "cap_slack": [max(0.0, cap - below)
                          for cap, below in zip(cap_values, below_values)],
        })
        costs.append(float(row["community_cost_DKK"]))
        probabilities.append(float(row["probability"]))
    eta = _weighted_cvar(costs, probabilities, alpha)
    return {"prices_x_it": prices, "scenarios": scenario_starts,
            "eta": eta, "u_cvar": [max(0.0, cost - eta) for cost in costs]}


def _table(rows: list[dict], title: str):
    frame = pd.DataFrame(rows)
    print(f"\n{title}")
    if frame.empty:
        print("No result rows")
    else:
        print(frame.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return frame


def _export(frame: pd.DataFrame, path: Path):
    frame.to_csv(path, index=False)
    print(f"Saved {path}")


def _save_figure(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def run_study1_convergence(ctx: dict) -> pd.DataFrame:
    """Run nested N-scaling and out-of-sample VSS convergence."""
    baseline = _expected_record(ctx)
    rows = []
    for n in STUDY1_N:
        price_start = None
        retry_no_incumbent = False
        if n == 4:
            previous = _expected_sdp_record(ctx, 3)
            price_start = previous.get("prices_x_it")
            retry_no_incumbent = True
        config = {**ctx["config"], "objective_type": "expected", "cc_target": "none"}
        result = _safe_cached_solve(
            ctx, "SDP_E", _prefix(ctx, n), config, n=n,
            retry_no_incumbent=retry_no_incumbent, price_start=price_start)
        rows.append({"N": n, "status": result["status"],
                     "is_expected_cost_DKK": result["is_expected_cost_DKK"],
                     "is_cvar80_DKK": result["is_cvar_DKK"],
                     "oos_mean_DKK": result["oos_mean_DKK"],
                     "oos_cvar95_DKK": result["oos_cvar95_DKK"],
                     "runtime_seconds": result["runtime_seconds"],
                     "mip_gap": result["mip_gap"],
                     "sos1_constraints": result["sos1_constraints"],
                     "vars_continuous": result["vars_continuous"],
                     "linear_constraints": result["linear_constraints"],
                     "DP_det_oos_mean_DKK": baseline["oos_mean_DKK"],
                     "DP_det_oos_cvar95_DKK": baseline["oos_cvar95_DKK"],
                     "VSS_DKK": baseline["oos_mean_DKK"] - result["oos_mean_DKK"]
                     if baseline["oos_mean_DKK"] is not None and result["oos_mean_DKK"] is not None else None,
                     "VSS_cvar95_DKK": baseline["oos_cvar95_DKK"] - result["oos_cvar95_DKK"]
                     if baseline["oos_cvar95_DKK"] is not None and result["oos_cvar95_DKK"] is not None else None})
    frame = _table(rows, "Study 1: N-scaling and VSS")
    _export(frame, ctx["output_root"] / "study1_convergence.csv")

    n_values = frame["N"].to_numpy()
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    left.plot(n_values, frame["is_expected_cost_DKK"], "o-", label="In-sample expected cost")
    left.plot(n_values, frame["oos_mean_DKK"], "s-", label="OOS mean cost")
    left.plot(n_values, frame["oos_cvar95_DKK"], "^-", label="OOS CVaR95 cost")
    if baseline["oos_mean_DKK"] is not None:
        left.axhline(baseline["oos_mean_DKK"], color="C1", linestyle="--",
                     label="DP_det OOS mean")
    if baseline["oos_cvar95_DKK"] is not None:
        left.axhline(baseline["oos_cvar95_DKK"], color="C2", linestyle="--",
                     label="DP_det OOS CVaR95")
    left.set(xlabel="In-sample scenario count N", ylabel="Community cost (DKK)",
             title="Cost convergence")
    left.legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2, frameon=False)
    runtime_axis = right
    sos_axis = right.twinx()
    runtime_axis.plot(n_values, frame["runtime_seconds"], "o-", color="C0", label="Runtime")
    sos_axis.plot(n_values, frame["sos1_constraints"], "s--", color="C3", label="SOS1 constraints")
    runtime_axis.set(xlabel="In-sample scenario count N", ylabel="Runtime (s)",
                     title="Solve time and model size")
    sos_axis.set_ylabel("SOS1 constraint count")
    for axis in (left, runtime_axis, sos_axis):
        axis.set_xticks(list(STUDY1_N))
        axis.margins(x=0.08, y=0.15)
    lines = runtime_axis.lines + sos_axis.lines
    runtime_axis.legend(lines, [line.get_label() for line in lines],
                        loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2, frameon=False)
    for _, row in frame.iterrows():
        if (row["status"] != "Optimal" and pd.notna(row["runtime_seconds"])
            and row["runtime_seconds"] >= 0.98 * ctx["base_parameters"]["time_limit"]):
            annotation = ("time limit\n(no incumbent)" if pd.isna(row["mip_gap"])
                          else f"time limit\ngap={row['mip_gap']:.2g}")
            right.annotate(annotation,
                           (row["N"], row["runtime_seconds"]), xytext=(3, 7),
                           textcoords="offset points", fontsize=8)
    _save_figure(fig, ctx["figure_dir"] / "Q3_study1_convergence.png")
    return frame


def run_study2a_cvar(ctx: dict) -> pd.DataFrame:
    """Sweep the CVaR risk weight at fixed alpha and sample size."""
    rows = []
    base_record = _expected_sdp_record(ctx, 5)
    scenarios = _prefix(ctx, 5)
    warm_start_record = base_record
    for weight in STUDY2A_WEIGHTS:
        if weight == 0.0:
            result = base_record
        else:
            config = {**ctx["config"], "objective_type": "cvar", "cc_target": "none",
                      "cvar_alpha": 0.80, "cvar_weight": weight,
                      "time_limit": 120.0 if weight == 1.0
                      else ctx["base_parameters"]["time_limit"]}
            warm_start = (_build_cvar_warm_start(ctx, warm_start_record, scenarios, 0.80)
                          if weight >= 0.75 else None)
            result = _safe_cached_solve(
                ctx, "SDP_CVaR", scenarios, config, n=5,
                retry_no_incumbent=weight == 1.0, primal_start=warm_start)
            if weight == 0.75 and result.get("prices_x_it") is not None:
                warm_start_record = result
        rows.append({"cvar_weight": weight, "cvar_alpha": 0.80,
                     "status": result["status"],
                     "is_objective_DKK": result["is_objective_DKK"],
                     "is_expected_cost_DKK": result["is_expected_cost_DKK"],
                     "is_cvar80_DKK": result["is_cvar_DKK"],
                     "oos_mean_DKK": result["oos_mean_DKK"],
                     "oos_cvar95_DKK": result["oos_cvar95_DKK"],
                     "runtime_seconds": result["runtime_seconds"],
                     "mip_gap": result["mip_gap"]})
    frame = _table(rows, "Study 2a: CVaR risk frontier")
    _export(frame, ctx["output_root"] / "study2a_cvar.csv")
    baseline = _expected_record(ctx)

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    valid = frame.dropna(subset=["is_expected_cost_DKK", "is_cvar80_DKK"])
    lambdas = valid["cvar_weight"].to_numpy()

    left.plot(lambdas, valid["is_expected_cost_DKK"], "o-", color="C0",
              label="In-sample expected cost")
    left.plot(lambdas, valid["is_cvar80_DKK"], "s-", color="C2",
              label="In-sample CVaR80")
    left.set(xlabel="CVaR risk weight $\\lambda$", ylabel="Community cost (DKK)",
             title="In-sample cost invariance across $\\lambda$",
             xticks=lambdas, ylim=(372.0, 386.0))
    left.legend(loc="upper left", bbox_to_anchor=(0, -0.20), ncol=2, frameon=False)

    right.plot(lambdas, valid["oos_mean_DKK"], "o-", color="C1",
               label="OOS mean cost")
    right.plot(lambdas, valid["oos_cvar95_DKK"], "^-", color="C2",
               label="OOS CVaR95 cost")
    if baseline["oos_mean_DKK"] is not None:
        right.axhline(baseline["oos_mean_DKK"], color="C1", linestyle="--",
                      label="DP_det OOS mean")
    if baseline["oos_cvar95_DKK"] is not None:
        right.axhline(baseline["oos_cvar95_DKK"], color="C2", linestyle="--",
                      label="DP_det OOS CVaR95")
    right.set(xlabel="CVaR risk weight $\\lambda$", ylabel="Community cost (DKK)",
              title="Out-of-sample cost vs. DP_det", xticks=lambdas)
    right.legend(loc="upper left", bbox_to_anchor=(0, -0.20), ncol=2, frameon=False)
    _save_figure(fig, ctx["figure_dir"] / "Q3_study2a_cvar_frontier.png")
    return frame


def run_study2b_cc(ctx: dict) -> pd.DataFrame:
    """Sweep the allowed probability of a protected BB deficit."""
    rows = []
    for epsilon in STUDY2B_EPSILONS:
        if epsilon == 1.0:
            result = _expected_sdp_record(ctx, 5)
        else:
            config = {**ctx["config"], "objective_type": "expected", "cc_target": "bb",
                      "cc_epsilon": epsilon, "cc_tolerance": 1.0}
            result = _safe_cached_solve(ctx, "SDP_CC", _prefix(ctx, 5), config,
                                        n=5)
        in_sample_violation_probability = None
        if result.get("in_sample"):
            in_sample_violation_probability = sum(
                row["probability"] for row in result["in_sample"]
                if row["budget_balance_DKK"] < -1.0 - 1e-6)
        rows.append({"cc_epsilon": epsilon, "cc_target": "bb", "cc_tolerance_DKK": 1.0,
                     "status": result["status"],
                     "is_objective_DKK": result["is_objective_DKK"],
                     "oos_mean_DKK": result["oos_mean_DKK"],
                     "oos_cvar95_DKK": result["oos_cvar95_DKK"],
                     "oos_bb_lt_neg1_rate": result["oos_bb_lt_neg1_rate"],
                     "oos_bb_worst_DKK": result["oos_bb_worst_DKK"],
                     "oos_bb_mean_DKK": result["oos_bb_mean_DKK"],
                     "cc_in_sample_violation_prob": in_sample_violation_probability,
                     "runtime_seconds": result["runtime_seconds"],
                     "mip_gap": result["mip_gap"]})
    frame = _table(rows, "Study 2b: BB chance-constraint trade-off")
    _export(frame, ctx["output_root"] / "study2b_cc.csv")
    baseline = _expected_record(ctx)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    left.plot(frame["cc_epsilon"], frame["oos_bb_lt_neg1_rate"], "o-",
              color="C0", label="OOS P(BB < -1 DKK)")
    left.axhline(baseline["oos_bb_lt_neg1_rate"], color="C0", linestyle="--",
                 label="DP_det deficit probability")
    left.set(xlabel="Allowed violation probability $\\epsilon$",
             ylabel="OOS violation probability", ylim=(0.0, 1.0),
             title="Budget-balance protection")
    deficit_axis = left.twinx()
    deficit_axis.plot(frame["cc_epsilon"], -frame["oos_bb_worst_DKK"], "s-",
                      color="C1", label="Worst OOS deficit magnitude")
    deficit_axis.axhline(-baseline["oos_bb_worst_DKK"], color="C1", linestyle="--",
                 label="DP_det worst deficit")
    deficit_axis.set_ylabel("Worst OOS deficit magnitude (DKK)")
    left_lines = left.lines + deficit_axis.lines
    left.legend(left_lines, [line.get_label() for line in left_lines],
                loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2, frameon=False)
    right.plot(frame["cc_epsilon"], frame["oos_mean_DKK"], "o-", label="OOS mean cost")
    right.plot(frame["cc_epsilon"], frame["oos_cvar95_DKK"], "s-", label="OOS CVaR95 cost")
    right.set(xlabel="Allowed violation probability $\\epsilon$",
              ylabel="Community cost (DKK)", title="Cost of BB protection")
    right.legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2, frameon=False)
    _save_figure(fig, ctx["figure_dir"] / "Q3_study2b_cc_tradeoff.png")
    return frame


def run_q3_flagship_report(ctx: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build flagship comparison, tie-break check, and objective components."""
    records = [
        ("DP_det", _expected_record(ctx)),
        ("SDP_E", _expected_sdp_record(ctx, 5)),
        ("SDP_CVaR", _safe_cached_solve(
            ctx, "SDP_CVaR", _prefix(ctx, 5),
            {**ctx["config"], "objective_type": "cvar", "cc_target": "none",
             "cvar_alpha": 0.80, "cvar_weight": 0.50}, n=5)),
        ("SDP_CC", _safe_cached_solve(
            ctx, "SDP_CC", _prefix(ctx, 5),
            {**ctx["config"], "objective_type": "expected", "cc_target": "bb",
             "cc_epsilon": 0.20, "cc_tolerance": 1.0}, n=5)),
    ]
    comparison_rows = []
    tie_rows = []
    component_samples = {}
    for label, record in records:
        comparison_metrics = {
            key: record.get(key) for key in (
                "status", "is_objective_DKK", "is_expected_cost_DKK", "is_cvar_DKK",
                "mip_gap", "runtime_seconds", "vars_continuous", "vars_binary",
                "linear_constraints", "sos1_constraints", "min_price_DKK",
                "max_price_DKK", "max_simultaneous_battery_kW", "max_kkt_residual",
                "oos_mean_DKK", "oos_std_DKK", "oos_cvar90_DKK", "oos_cvar95_DKK",
                "oos_cap_rate", "oos_bb_deficit_rate", "oos_bb_lt_neg1_rate",
                "oos_bb_mean_DKK", "oos_bb_worst_DKK", "oos_max_expected_ir_DKK",
                "oos_ir_scenario_rate")}
        in_sample = record.get("in_sample", [])
        comparison_metrics["cc_in_sample_violation_prob"] = sum(
            float(row["probability"]) for row in in_sample
            if float(row["budget_balance_DKK"]) < -1.0 - 1e-6)
        comparison_rows.append({"model": label, **comparison_metrics})
        independent_metrics = {key: None for key in (
            "oos_mean_DKK", "oos_cvar95_DKK", "oos_cap_rate")}
        if record.get("prices_x_it") is not None:
            evaluation = evaluate_prices_on_scenarios(
                record["prices_x_it"], ctx["oos"], ctx["data"], ctx["config"],
                tie_breaking="independent")
            independent_metrics, _ = _compact_oos(evaluation)
            independent_metrics = {
                "oos_mean_DKK": independent_metrics["oos_mean_DKK"],
                "oos_cvar95_DKK": independent_metrics["oos_cvar95_DKK"],
                "oos_cap_rate": independent_metrics["oos_cap_rate"],
            }
            component_oos = record.get("oos_scenarios", [])
            required_component_fields = {
                "external_grid_DKK", "operating_cost_DKK", "disutility_DKK", "pv_cost_DKK",
            }
            if not component_oos or any(
                    not required_component_fields.issubset(sample)
                    for sample in component_oos):
                optimistic_evaluation = evaluate_prices_on_scenarios(
                    record["prices_x_it"], ctx["oos"], ctx["data"], ctx["config"],
                    tie_breaking="optimistic")
                _, component_oos = _compact_oos(optimistic_evaluation)
            component_samples[label] = {
                "IS": record.get("in_sample", []), "OOS": component_oos,
            }
        tie_rows.append({"model": label,
                         "optimistic_oos_mean_DKK": record.get("oos_mean_DKK"),
                         "independent_oos_mean_DKK": independent_metrics["oos_mean_DKK"],
                         "optimistic_oos_cvar95_DKK": record.get("oos_cvar95_DKK"),
                         "independent_oos_cvar95_DKK": independent_metrics["oos_cvar95_DKK"],
                         "optimistic_oos_cap_rate": record.get("oos_cap_rate"),
                         "independent_oos_cap_rate": independent_metrics["oos_cap_rate"]})

    comparison = _table(comparison_rows, "Q3 flagship comparison")
    tie_check = _table(tie_rows, "Q3 tie-breaking check: optimistic vs independent")
    _export(comparison, ctx["output_root"] / "q3_flagship_comparison.csv")
    _export(tie_check, ctx["output_root"] / "q3_tie_breaking_check.csv")
    component_frame = _objective_component_frame(
        component_samples,
        penalty=float(ctx["config"].get(
            "penalty", ctx["data"].contract.penalty_DKK_per_kWh)),
    )
    for label, record in records:
        if record.get("oos_mean_DKK") is None:
            continue
        total_rows = component_frame[
            (component_frame["model"] == label)
            & (component_frame["scope"] == "OOS")
            & (component_frame["component"] == "total_cost_DKK")
        ]
        if total_rows.empty or not math.isclose(
                float(total_rows.iloc[0]["mean"]), float(record["oos_mean_DKK"]),
                rel_tol=0.0, abs_tol=1e-8):
            raise RuntimeError(
                f"{label} objective-component OOS mean does not match flagship comparison")
    _export(component_frame, ctx["output_root"] / "q3_objective_components.csv")

    labels = [label for label, _ in records]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    cost_data = [[row["community_cost_DKK"] for row in record.get("oos_scenarios", [])]
                 for _, record in records]
    balance_data = [[row["budget_balance_DKK"] for row in record.get("oos_scenarios", [])]
                    for _, record in records]
    positions = np.arange(1, len(labels) + 1)
    valid_cost = [(position, label, values)
                  for position, label, values in zip(positions, labels, cost_data) if values]
    if valid_cost:
        cost_positions, cost_labels, plotted_costs = map(list, zip(*valid_cost))
        left.boxplot(plotted_costs, positions=cost_positions, tick_labels=cost_labels,
                     showfliers=True)
        left.scatter(cost_positions, [np.mean(values) for values in plotted_costs],
                     marker="D", color="C3", label="Mean", zorder=3)
    left.set(ylabel="OOS community cost (DKK)", title="OOS community cost distributions")
    left.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    valid_balance = [(position, label, values)
                     for position, label, values in zip(positions, labels, balance_data) if values]
    if valid_balance:
        balance_positions, balance_labels, plotted_balances = map(list, zip(*valid_balance))
        right.boxplot(plotted_balances, positions=balance_positions, tick_labels=balance_labels,
                      showfliers=True)
        right.scatter(balance_positions, [np.mean(values) for values in plotted_balances],
                      marker="D", color="C3", label="Mean", zorder=3)
    right.axhline(0.0, color="black", linestyle="--", linewidth=1, label="BB = 0 DKK")
    right.axhline(-1.0, color="C3", linestyle="--", linewidth=1, label="BB = -1 DKK")
    right.set(ylabel="OOS manager budget balance (DKK)", title="OOS budget-balance distributions")
    right.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    _save_figure(fig, ctx["figure_dir"] / "Q3_flagship_oos_distributions.png")
    return comparison, tie_check


def run_q3_study(data, study: str, *, force: bool = False,
                 output_root: Path | None = None,
                 price_bounds=DEFAULTS["price_bounds"],
                 daily_energy_rule=DEFAULTS["daily_energy_rule"],
                 mip_gap=DEFAULTS["mip_gap"], time_limit=DEFAULTS["time_limit"],
                 seed=DEFAULTS["seed"], oos_seed=DEFAULTS["oos_seed"],
                 n_oos=DEFAULTS["n_oos"], quantities=DEFAULTS["quantities"]):
    """Run one requested study (or all studies) with shared scenarios and disk caching."""
    if study not in {"study1", "study2a", "study2b", "report", "all"}:
        raise ValueError("study must be study1, study2a, study2b, report, or all")
    ctx = _context(data, output_root=output_root, price_bounds=price_bounds,
                   daily_energy_rule=daily_energy_rule, mip_gap=mip_gap,
                   time_limit=time_limit, seed=seed, oos_seed=oos_seed,
                   n_oos=n_oos, quantities=quantities, force=force)
    actions = {
        "study1": lambda: run_study1_convergence(ctx),
        "study2a": lambda: run_study2a_cvar(ctx),
        "study2b": lambda: run_study2b_cc(ctx),
        "report": lambda: run_q3_flagship_report(ctx),
    }
    selected = ("study1", "study2a", "study2b", "report") if study == "all" else (study,)
    outputs = {name: actions[name]() for name in selected}
    print(f"\nQ3 study artifacts: {ctx['output_root']}")
    return outputs