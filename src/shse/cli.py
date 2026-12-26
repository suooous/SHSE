"""One public entry point for assets, evaluation, results and video export."""
import argparse
import json
import os
from pathlib import Path
import sys


def task_ids(text):
    try:
        values = list(range(*map(int, text.split(":")))) if ":" in text else [int(x) for x in text.split(",")]
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("Tasks must be comma-separated IDs or a start:stop range.") from None
    if not values or len(values) != len(set(values)) or any(v < 0 or v >= 50 for v in values):
        raise argparse.ArgumentTypeError("Choose unique task IDs between 0 and 49.")
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(prog="shse", description="SHSE: frozen-model planning, evaluation and visualization")
    parser.add_argument("--version", action="version", version="SHSE 1.0.0")
    commands = parser.add_subparsers(dest="command", required=True)
    asset = commands.add_parser("assets", help="Download or check SHA256-pinned public assets")
    asset.add_argument("action", choices=("fetch", "check"))
    asset.add_argument("--environment", choices=("antmaze", "fourroom", "pusht"), required=True)
    asset.add_argument("--checkpoint-seeds", type=int, nargs="+", choices=(42, 43, 44), default=[42])
    asset.add_argument("--assets", type=Path, default=Path(os.getenv("SHSE_ASSETS", "data")))
    asset.add_argument("--from-local", type=Path, help="Copy an existing asset tree with the same layout")
    evaluation = commands.add_parser("evaluate", help="Run a bounded evaluation from public assets")
    evaluation.add_argument("--config", type=Path)
    evaluation.add_argument("--environment", choices=("antmaze", "fourroom", "pusht"))
    evaluation.add_argument("--method", choices=("native", "shse_p", "shse_r"))
    evaluation.add_argument("--checkpoint-seed", type=int, choices=(42, 43, 44))
    evaluation.add_argument("--tasks", type=task_ids)
    evaluation.add_argument("--assets", type=Path, default=Path(os.getenv("SHSE_ASSETS", "data")))
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--max-steps", type=int, help="Engineering smoke endpoint; excluded from full results")
    evaluation.add_argument("--max-seconds", type=int, default=3600, help="Per-task wall-clock limit")
    evaluation.add_argument("--record-video", action="store_true")
    evaluation.add_argument("--dry-run", action="store_true", help="Print the plan without importing a model")
    result = commands.add_parser("results", help="Inspect saved results or summarize a fresh run")
    result.add_argument("--directory", type=Path)
    video = commands.add_parser("video", help="Render an existing trajectory; no policy calls or simulation steps")
    video.add_argument("--trajectory", type=Path, required=True)
    video.add_argument("--output", type=Path, required=True)
    video.add_argument("--case", choices=("rescue", "loss"), default="rescue")
    video.add_argument("--fps", type=int, default=20)
    args = parser.parse_args(argv)
    try:
        if args.command == "assets":
            from .assets import fetch, check
            if args.action == "fetch":
                fetch(args.assets, args.environment, args.checkpoint_seeds, args.from_local)
            else:
                check(args.assets, args.environment, args.checkpoint_seeds)
                print("Asset SHA256 checks passed.")
        elif args.command == "results":
            from .results import saved, summarize
            summarize(args.directory) if args.directory else saved()
        elif args.command == "video":
            if not 1 <= args.fps <= 120:
                parser.error("--fps must be between 1 and 120")
            from .graphics import configure
            configure(sys.argv[1:] if argv is None else argv)
            from .visualization.video import export
            export(args.trajectory, args.output, args.case, args.fps)
        else:
            cfg = json.loads(args.config.read_text()) if args.config else {}
            for key in ("environment", "method", "checkpoint_seed", "tasks"):
                value = getattr(args, key)
                if value is not None:
                    cfg[key] = value
            cfg.setdefault("environment", "antmaze")
            cfg.setdefault("method", "shse_p")
            cfg.setdefault("checkpoint_seed", 42)
            cfg.setdefault("tasks", [0])
            if isinstance(cfg["tasks"], str):
                cfg["tasks"] = task_ids(cfg["tasks"])
            if cfg["environment"] not in ("antmaze", "fourroom", "pusht") or cfg["method"] not in ("native", "shse_p", "shse_r"):
                parser.error("Invalid environment or method in config")
            if cfg["checkpoint_seed"] not in (42, 43, 44):
                parser.error("Unsupported checkpoint seed")
            cfg["tasks"] = task_ids(",".join(map(str, cfg["tasks"])))
            budget = {"antmaze": 350, "fourroom": 210, "pusht": 90}[cfg["environment"]]
            if args.max_steps is not None and not 1 <= args.max_steps < budget:
                parser.error(f"Smoke --max-steps must be between 1 and {budget - 1}")
            if args.max_seconds <= 0:
                parser.error("--max-seconds must be positive")
            cfg.update(assets=str(args.assets.expanduser().resolve()), output=str(args.output.resolve()),
                       max_steps=args.max_steps, max_seconds=args.max_seconds, record_video=args.record_video,
                       protocol="paired-v41", episode_budget=budget)
            if args.dry_run:
                print(json.dumps(cfg, indent=2))
            else:
                from .graphics import configure
                configure(sys.argv[1:] if argv is None else argv)
                from .evaluation.runner import evaluate
                return evaluate(cfg)
    except (ValueError, FileNotFoundError, ImportError, OSError, RuntimeError) as error:
        print(f"SHSE: {error}", file=sys.stderr)
        return 1
    return 0
