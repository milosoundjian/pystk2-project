"""Rank remote-run reports evaluated with the same benchmark protocol."""

import argparse
import json
from pathlib import Path

from .benchmark import selection_score


def rank_reports(paths):
    reports = [(Path(p), json.loads(Path(p).read_text())) for p in paths]
    signatures = {report["protocol_sha256"] for _, report in reports}
    if len(signatures) != 1:
        raise ValueError(
            "Reports use different benchmark protocols; re-evaluate with the same config, split, tracks and seeds"
        )
    ranked = sorted(
        reports, key=lambda row: selection_score(row[1]["summary"]), reverse=True
    )
    return [
        {
            "rank": i + 1,
            "report": str(path),
            "model": report["model"],
            "model_sha256": report["model_sha256"],
            **report["summary"],
        }
        for i, (path, report) in enumerate(ranked)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(rank_reports(args.reports), indent=2)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")


if __name__ == "__main__":
    main()
