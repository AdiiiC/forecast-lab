from __future__ import annotations
import argparse
import json
from pathlib import Path
import yaml
from rich.console import Console

from .data import load_series
from .models import requires_torch
from .report import aggregate, print_table, plot_folds
from .runner import (ModelProcessError, run_model, run_model_isolated, safe_streams,
                     seed_torch, set_seed)
from .tracking import run as tracking_run, repro_hash
from .calibration import plot_diagnostics


def main():
    ap = argparse.ArgumentParser("forecast-lab")
    ap.add_argument("--config", required=True)
    ap.add_argument("--tune", action="store_true",
                    help="Run Optuna HPO for models whose spec includes `search`.")
    ap.add_argument("--track", action="store_true", help="Log to MLflow.")
    ap.add_argument("--experiment", default="forecast-lab")
    ap.add_argument("--no-cache", action="store_true",
                    help="Ignore cached fold results and re-run all models.")
    ap.add_argument("--only", nargs="+", metavar="MODEL",
                    help="Run only these model names (others load from cache if available).")
    args = ap.parse_args()
    safe_streams()

    cfg = yaml.safe_load(Path(args.config).read_text())
    set_seed(cfg.get("seed", 0))

    from .device import adapt_config, configure_torch
    profile = adapt_config(cfg)

    console = Console()
    console.rule(f"[bold]forecast-lab[/]  run={repro_hash(cfg)}")
    _gpu = f"{profile.gpu_name} {profile.gpu_memory_gb:g}GB" if profile.gpu_name else "none"
    console.print(
        f"[cyan]host[/] device={profile.device}  cpu={profile.cpu_count}  "
        f"ram={profile.total_ram_gb:g}GB  gpu={_gpu}"
    )
    console.print(
        f"[cyan]runtime[/] os={profile.os_name}  torch_threads={profile.torch_threads}  "
        f"torch_models={'separate process' if profile.isolate_torch else 'same process'}"
    )

    # ─── Data ──────────────────────────────────────────────────────────────
    y, cov = load_series(cfg["dataset"])
    season = cfg["dataset"]["season_length"]
    console.print(f"series n={len(y):,}  freq={y.index.freqstr}  "
                  f"range=[{y.index.min()} → {y.index.max()}]")
    if cov.has_any:
        console.print(f"covariates: known_future={list(cov.known_future.columns)}  "
                      f"observed={list(cov.observed.columns)}")

    # ─── Optional preprocessing (Milestone 5) ──────────────────────────────
    pp_cfg = cfg.get("preprocess", {})
    if pp_cfg.get("enabled", False):
        from .preprocessing import preprocess
        y, flags, pp_report = preprocess(
            y, season=season,
            do_kalman=pp_cfg.get("kalman", True),
            outlier_method=pp_cfg.get("outliers", "stl"),
            find_changepoints=pp_cfg.get("changepoints", True),
        )
        console.print(f"[yellow]preprocess[/] missing→{pp_report.n_missing_filled}  "
                      f"outliers→{pp_report.n_outliers}  "
                      f"changepoints→{len(pp_report.changepoints)}")

    bt = cfg["backtest"]
    iv = cfg["intervals"]
    par = cfg.get("parallel", {})
    results: dict = {}

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / ".cache"
    cache_dir.mkdir(exist_ok=True)

    with tracking_run(args.experiment, run_name=repro_hash(cfg),
                      cfg=cfg, enabled=args.track) as mlrun:

        # ─── Model loop ────────────────────────────────────────────────────
        torch_configured = False
        for spec in cfg["models"]:
            search = spec.pop("search", None) if isinstance(spec, dict) else None
            job = dict(spec=spec, y=y, cov=cov, season=season, bt=bt, iv=iv, par=par,
                       search=search, tune=args.tune, seed=cfg.get("seed", 0),
                       cache_dir=cache_dir, no_cache=args.no_cache, only=args.only)
            uses_torch = requires_torch(spec)
            # Folds that run in parallel threads share the PyTorch thread budget.
            workers = (par.get("n_workers") or 1) if par.get("enabled") else 1
            threads = max(1, profile.torch_threads // workers)

            if uses_torch and profile.isolate_torch:
                try:
                    name, fold_results, spec_used = run_model_isolated(
                        job, device=profile.device, threads=threads)
                except ModelProcessError as err:
                    console.print(f"[bold red]✗ {err.name} crashed (exit code "
                                  f"{err.exitcode}); left out of this run[/]")
                    continue
                if args.tune and search:
                    mlrun.log_dict(spec_used, f"hpo_best_{name}.json")
            else:
                if uses_torch and not torch_configured:
                    configure_torch(profile.device, threads)
                    seed_torch(cfg.get("seed", 0))
                    torch_configured = True
                name, fold_results, _ = run_model(**job, mlflow_run=mlrun, console=console)
            results[name] = fold_results

        # ─── Aggregate + report ────────────────────────────────────────────
        df = aggregate(results, season=season, alpha=iv["alpha"])
        print_table(df, alpha=iv["alpha"])

        df.to_csv(out / "metrics.csv")
        plot_folds(results, out / "plots", alpha=iv["alpha"])
        plot_diagnostics(results, out / "diagnostics")

        # MLflow metrics + artifacts
        for name, row in df.iterrows():
            mlrun.log_metrics({f"{name}.{k}": v for k, v in row.items()
                               if isinstance(v, (int, float)) and v == v})
        mlrun.log_artifact(out / "metrics.csv")

        # ─── Decision-rule artifacts (Milestone 5) ─────────────────────────
        dec_cfg = cfg.get("decisions")
        if dec_cfg:
            from .decision import newsvendor_order, safety_stock, dispatch_threshold
            from .models.base import Forecast

            best = df.index[0]
            last = results[best][-1]
            proxy = Forecast(mean=last.y_pred, lo=last.lo, hi=last.hi,
                             samples=last.samples, quantiles=last.quantiles,
                             q_levels=last.q_levels)
            decisions: dict = {}
            if "newsvendor" in dec_cfg:
                decisions["newsvendor_order"] = newsvendor_order(
                    proxy, **dec_cfg["newsvendor"]).tolist()
            if "safety_stock" in dec_cfg:
                decisions["safety_stock"] = safety_stock(
                    proxy, **dec_cfg["safety_stock"])
            if "dispatch" in dec_cfg:
                plan = dispatch_threshold(proxy, **dec_cfg["dispatch"])
                decisions["dispatch_triggered_steps"] = plan.triggered_steps.tolist()
                decisions["dispatch_expected_overage"] = plan.expected_overage.tolist()

            (out / "decisions.json").write_text(
                json.dumps(decisions, indent=2, default=str))
            mlrun.log_artifact(out / "decisions.json")
            console.print(f"[bold]decisions[/] for best model "
                          f"[cyan]{best}[/] → {list(decisions.keys())}")

        # ─── Verdict line ──────────────────────────────────────────────────
        base = "seasonal_naive"
        if base in df.index:
            winners = df[(df["MAE"] < df.loc[base, "MAE"]) &
                         (df.get("DM_p_vs_naive", 1.0) < 0.05)].index.tolist()
            if winners:
                console.print(f"\n[bold]Beat seasonal-naive at p<0.05:[/] "
                              f"{', '.join(winners)}")
            else:
                console.print("\n[bold red]Nothing beats seasonal-naive at p<0.05. "
                              "That's the honest answer.[/]")
        console.print(f"\n[dim]artifacts → {out}[/]")


if __name__ == "__main__":
    main()