"""Command line interface.

    python -m datum ask --dataset titanic "What was the survival rate for women?"
    python -m datum eval --mode none
    python -m datum eval --mode no-profile --no-judge
    python -m datum datasets
    python -m datum doctor
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from .agent import DEGRADE_MODES, Degrade, answer_question
from .cache import CacheLayer
from .config import ROOT, ConfigError, load_settings
from .dataset import available_datasets, load_dataset
from .llm import LLMClient
from .logging_setup import new_run_id, setup_logging


def _cmd_datasets(_: argparse.Namespace) -> int:
    settings = load_settings(require_api_key=False)
    profile_cache = CacheLayer(settings.cache_dir, "profile")
    for name in available_datasets():
        dataset = load_dataset(name, profile_cache)
        sheet = dataset.factsheet
        print(f"{name:18s} {sheet.row_count:>7,} rows x {sheet.column_count:>2} cols")
        print(f"{'':18s} queryable: {sheet.column_count - len(sheet.pii_columns)}, "
              f"withheld as PII: {len(sheet.pii_columns)} ({', '.join(sheet.pii_columns) or 'none'})")
        dataset.close()
    profile_cache.close()
    return 0


def _looks_like_a_secret(value: str) -> bool:
    """Heuristic: long, non-placeholder values in a template file."""
    if len(value) < 24:
        return False
    return not value.rstrip(".").endswith(("...", "xxx", "changeme", "your-key-here"))


def _cmd_doctor(_: argparse.Namespace) -> int:
    """Check configuration and confirm the secrets file is not tracked."""
    ok = True

    gitignore = ROOT / ".gitignore"
    ignored = gitignore.exists() and any(
        line.strip() == ".env" for line in gitignore.read_text(encoding="utf-8").splitlines()
    )
    print(f"[{'ok ' if ignored else 'FAIL'}] .env listed in .gitignore")
    ok &= ignored

    env_file = ROOT / ".env"
    print(f"[{'ok ' if env_file.exists() else 'warn'}] .env present "
          f"({'found' if env_file.exists() else 'missing, copy .env.example'})")

    # .env.example is committed by design, so a real key placed there would be
    # published on the first push.
    example = ROOT / ".env.example"
    if example.exists():
        leaked = [
            line.split("=", 1)[0]
            for line in example.read_text(encoding="utf-8").splitlines()
            if "=" in line
            and not line.lstrip().startswith("#")
            and _looks_like_a_secret(line.split("=", 1)[1].strip())
        ]
        if leaked:
            print(f"[FAIL] .env.example contains what looks like a real value for: "
                  f"{', '.join(leaked)}. That file is committed. Replace it with a "
                  f"placeholder and rotate the credential.")
            ok = False
        else:
            print("[ok ] .env.example holds placeholders only")

    try:
        settings = load_settings()
        print(f"[ok ] ANTHROPIC_API_KEY loaded ({len(settings.api_key)} chars, not echoed)")
        print(f"       system={settings.system_model}  tiny={settings.tiny_model}  judge={settings.judge_model}")
    except ConfigError as exc:
        print(f"[FAIL] {exc}")
        ok = False

    # A missing repo is not a failure; there is nothing to check yet.
    if not (ROOT / ".git").exists():
        print("[warn] no git repo yet — `git init` before relying on the ignore rule")
    else:
        try:
            proc = subprocess.run(
                ["git", "check-ignore", "-q", ".env"],
                cwd=ROOT, capture_output=True, timeout=10,
            )
            print(f"[{'ok ' if proc.returncode == 0 else 'FAIL'}] git agrees .env is ignored")
            ok &= proc.returncode == 0
        except (FileNotFoundError, subprocess.SubprocessError):
            print("[warn] git unavailable — skipped")

    tracked = ROOT / ".env"
    if tracked.exists():
        try:
            proc = subprocess.run(
                ["git", "ls-files", "--error-unmatch", ".env"],
                cwd=ROOT, capture_output=True, timeout=10,
            )
            if proc.returncode == 0:
                print("[FAIL] .env is TRACKED by git — remove it from the index immediately")
                ok = False
        except (FileNotFoundError, subprocess.SubprocessError):
            pass

    return 0 if ok else 1


def _cmd_ask(args: argparse.Namespace) -> int:
    settings = load_settings()
    profile_cache = CacheLayer(settings.cache_dir, "profile")
    answer_cache = CacheLayer(settings.cache_dir, "answer", enabled=not args.no_cache)

    dataset = load_dataset(args.dataset, profile_cache)
    llm = LLMClient(settings)

    result = answer_question(
        args.question,
        dataset,
        llm,
        settings,
        degrade=Degrade(args.mode),
        answer_cache=answer_cache,
    )
    answer = result.answer

    print()
    print(answer.answer_text)
    print()

    if answer.refused:
        print(f"[declined] {answer.refusal_reason or '(no reason given)'}")
        print()

    if answer.claims:
        print("Claims and provenance:")
        for claim in answer.claims:
            reference = claim.derived_from
            if reference.source == "profile":
                where = f"profile:{reference.path}"
            else:
                where = f"{reference.query_id}[{reference.row}].{reference.column}"
            print(f"  - {claim.text}: {claim.value} ({claim.unit})   <- {where}")
        print()

    if result.queries:
        print("SQL executed:")
        for record in result.queries.values():
            status = f"ERROR {record.error}" if record.error else f"{len(record.rows)} row(s)"
            print(f"  [{record.query_id}] {record.sql}")
            print(f"        -> {status}")
        print()

    print(
        f"model={result.model}  tools={result.tool_calls}  "
        f"repairs={result.repair_attempts}  "
        f"{'CACHED' if result.cached else f'{result.elapsed_ms:.0f} ms'}  "
        f"tokens={result.input_tokens}in/{result.output_tokens}out"
    )

    dataset.close()
    profile_cache.close()
    answer_cache.close()
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from eval.harness import format_report, run_eval, save_run

    settings = load_settings()
    run = run_eval(
        settings,
        mode=args.mode,
        only=args.only,
        categories=args.categories,
        use_judge=not args.no_judge,
        use_cache=not args.no_cache,
    )
    print()
    print(format_report(run))
    path = save_run(run)
    print(f"\nsaved: {path.relative_to(ROOT)}")
    return 0 if run.passed == run.total else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="datum", description="Question-driven data analyst agent")
    parser.add_argument("--log-level", default=None, help="DEBUG shows every tool call and cache access")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="ask one question about a dataset")
    ask.add_argument("question")
    ask.add_argument("--dataset", "-d", default="titanic")
    ask.add_argument("--mode", default="none", choices=DEGRADE_MODES)
    ask.add_argument("--no-cache", action="store_true")
    ask.set_defaults(func=_cmd_ask)

    evaluate = sub.add_parser("eval", help="run the evaluation harness")
    evaluate.add_argument("--mode", default="none", choices=DEGRADE_MODES)
    evaluate.add_argument("--only", nargs="*", help="case ids")
    evaluate.add_argument("--categories", nargs="*", help="category names")
    evaluate.add_argument("--no-judge", action="store_true")
    evaluate.add_argument("--no-cache", action="store_true")
    evaluate.set_defaults(func=_cmd_eval)

    datasets = sub.add_parser("datasets", help="list pinned datasets")
    datasets.set_defaults(func=_cmd_datasets)

    doctor = sub.add_parser("doctor", help="check configuration and secrets hygiene")
    doctor.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        level = args.log_level or load_settings(require_api_key=False).log_level
    except ConfigError:
        level = "INFO"
    setup_logging(level)
    new_run_id()

    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"\nConfiguration error:\n{exc}\n", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
