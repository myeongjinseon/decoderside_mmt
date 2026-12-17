"""Print all scores of test.sh: BLEU, METEOR and the accuracy on colour and person words.

The accuracy follows cal_acc.py from fairseq_mmt. For every colour or person word of
the source, the resource files name its translation in the reference:

    restricted: exactly that word must occur in the hypothesis;
    relaxed:    any word of a "/"-separated list of accepted forms may occur.

Hypothesis words are also split at hyphens, a hypothesis word can match only once,
"-1" means that the sentence has no such word, and "-" (no counterpart in the
reference) counts as correct. The words are masked in the source only for maskc
(colour) and maskp (person).
"""

import argparse
import json
from pathlib import Path

from results_io import read_metrics


def count_matches(hypotheses, answers):
    """Return (recovered, total) over all sentences."""
    recovered = total = 0
    for hypothesis, answer in zip(hypotheses, answers):
        words = [w for token in hypothesis.split() for w in token.split("-")]
        for expected in answer.split():
            if expected == "-1":
                break
            total += 1
            if expected == "-":
                recovered += 1
                continue
            # relaxed entries end with "/", so the last field is empty
            accepted = expected.split("/")[:-1] if "/" in expected else [expected]
            match = next((i for i, w in enumerate(words) if w in accepted), None)
            if match is not None:
                del words[match]
                recovered += 1
    return recovered, total


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, nargs="+", required=True,
                        help="directories with <split>/metrics.json; their scores are averaged")
    parser.add_argument("--splits", nargs="+", required=True)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scores = {}  # name -> split -> one value for each results directory
    for directory in args.results:
        for split in args.splits:
            result = read_metrics(directory / split / "metrics.json")
            values = {name: result["metrics"][name] for name in ("BLEU", "METEOR")}
            hypotheses = read_lines(directory / split / "hypotheses.txt")
            for kind in ("color", "people"):
                for mode in ("restricted", "relaxed"):
                    answers = read_lines(args.resources / split / "{}.{}".format(mode, kind))
                    assert len(hypotheses) == len(answers), split
                    recovered, total = count_matches(hypotheses, answers)
                    values[kind + " " + mode] = round(100 * recovered / total, 2)
            for name, value in values.items():
                scores.setdefault(name, {}).setdefault(split, []).append(value)

    print("\n{:20s}".format("") + "".join("{:>10s}".format(c) for c in [*args.splits, "average"]))
    table = {}
    for name, by_split in scores.items():
        row = {split: sum(values) / len(values) for split, values in by_split.items()}
        row["average"] = sum(row.values()) / len(row)  # unweighted mean of the test sets
        table[name] = row
        print("{:20s}".format(name) + "".join("{:10.2f}".format(v) for v in row.values()))

    info = {k: v for k, v in result["info"].items() if k not in ("split", "image_order")}
    info["results"] = [str(d) for d in args.results]
    args.output.write_text(json.dumps({"info": info, "metrics": table}, indent=2) + "\n", encoding="utf-8")
    print("saved", args.output)


if __name__ == "__main__":
    main()
