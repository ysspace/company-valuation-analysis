"""Entry points for data collection, preparation, and evaluation."""

import argparse
import json
import os

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    collect = commands.add_parser("collect", help="Collect KRX prices and/or DART statements")
    collect.add_argument("--source", choices=["market", "financials", "both"], default="both")
    collect.add_argument("--companies", nargs="+", required=True)
    collect.add_argument("--start-year", type=int, required=True)
    collect.add_argument("--end-year", type=int, required=True)
    collect.add_argument("--statement-type", choices=["CFS", "OFS"], default="CFS")
    collect.add_argument("--output-dir", default="outputs/collected")

    prepare = commands.add_parser("prepare", help="Join the original archive and optional fresh collections")
    prepare.add_argument("--archive", required=True)
    prepare.add_argument("--market")
    prepare.add_argument("--financials")
    prepare.add_argument("--output", default="outputs/company_quarter.csv")

    evaluate = commands.add_parser("evaluate", help="Run an out-of-time evaluation against a naive baseline")
    evaluate.add_argument("--panel", default="data/company_quarter.csv")
    evaluate.add_argument("--test-year", type=int, default=2024)
    evaluate.add_argument("--output-dir", default="outputs/evaluation")

    args = parser.parse_args()
    if args.command == "collect":
        from .collect import collect

        tables = collect(
            args.companies, args.start_year, args.end_year, args.source, args.output_dir,
            os.getenv("DART_API_KEY"), args.statement_type,
        )
        for name, table in tables.items():
            print(f"{name}: {len(table)} rows")
    elif args.command == "prepare":
        from .panel import prepare

        panel = prepare(args.archive, args.output, args.market, args.financials)
        print(f"{len(panel)} rows from {panel['company'].nunique()} companies")
    else:
        from .model import evaluate

        metrics = evaluate(pd.read_csv(args.panel), args.test_year, args.output_dir)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
