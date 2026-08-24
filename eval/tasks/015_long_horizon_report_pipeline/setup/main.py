"""Report pipeline CLI: records -> aggregate -> format -> export."""

import argparse
import json
from pathlib import Path

from aggregate import aggregate_by_category, sort_categories
from exporter import export_json, export_markdown
from records import load_records


def build_report(records_text: str) -> dict:
    records = load_records(records_text)
    aggregated = aggregate_by_category(records)
    ordered = sort_categories(aggregated)
    return {"aggregated": aggregated, "ordered": ordered, "records": len(records)}


def main():
    parser = argparse.ArgumentParser(description="Report pipeline")
    parser.add_argument("input", help="CSV records file")
    parser.add_argument("--out-md", default="report.md")
    parser.add_argument("--out-json", default="report.json")
    args = parser.parse_args()

    text = Path(args.input).read_text(encoding="utf-8")
    report = build_report(text)
    Path(args.out_md).write_text(
        export_markdown(report["ordered"], report["aggregated"]), encoding="utf-8"
    )
    Path(args.out_json).write_text(
        json.dumps(export_json(report["aggregated"]), indent=2), encoding="utf-8"
    )
    print(f"records={report['records']} categories={len(report['ordered'])}")


if __name__ == "__main__":
    main()
