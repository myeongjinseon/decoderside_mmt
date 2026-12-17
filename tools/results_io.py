"""metrics.json, the result format shared by the evaluation tools."""

import json
from pathlib import Path


def add_output_arguments(parser):
    parser.add_argument("--dir", type=Path, required=True, help="directory for metrics.json")
    parser.add_argument(
        "--info",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="description of the evaluated model, stored with the metrics",
    )


def write_metrics(args, metrics, **details):
    """Write ``{"info": ..., "metrics": {name: number}, ...}`` and print the metrics."""
    result = {
        "info": dict(item.split("=", 1) for item in args.info),
        "metrics": metrics,
        **details,
    }
    args.dir.mkdir(parents=True, exist_ok=True)
    path = args.dir / "metrics.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, value in metrics.items():
        print("{:24s} {:.2f}".format(name, value))
    print("saved", path)


def read_metrics(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
