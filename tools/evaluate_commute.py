"""CoMMuTE accuracy and the extended metrics TC, IC, GTC and GIC.

The scores come from generate.py --score-reference. Every ``H-<id>`` line holds the mean
log2-probability per target token of the given translation, end-of-sentence included and
padding excluded, so the perplexity is ``2 ** -score``.

CoMMuTE accuracy: how often the correct translation has the lower perplexity.

For a source sentence X with images I1, I2 and translations T1, T2, where Tk is
correct for Ik, let Pij = PPL(Tj | X, Ii):

    TC   image-wise choice of the translation:  P11 < P12  and  P22 < P21
    IC   translation-wise choice of the image:  P11 < P21  and  P22 < P12
    GTC  both TC comparisons of X are right
    GIC  both IC comparisons of X are right

TC and IC are averaged over the 2N comparisons, GTC and GIC over the N source
sentences. Comparisons are strict, so ties count as errors. TC equals the CoMMuTE
accuracy.

CoMMuTE items 2k and 2k+1 share X; item 2k shows I1 (correct T1, incorrect T2) and
item 2k+1 shows I2 (correct T2, incorrect T1).
"""

import argparse
import csv

from results_io import add_output_arguments, write_metrics


def read_scores(path):
    """Return the list of scores in item order."""
    scores = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("H-"):
                index, score = line.split("\t")[:2]
                scores[int(index[2:])] = float(score)
    if not scores or sorted(scores) != list(range(len(scores))):
        raise ValueError("{} does not hold a score for every CoMMuTE item".format(path))
    return [scores[i] for i in range(len(scores))]


def accuracy(correct, incorrect):
    """Percentage of items whose correct translation scores strictly higher (ties are errors)."""
    wins = sum(c > i for c, i in zip(correct, incorrect))
    return 100 * wins / len(correct)


def perplexity_matrices(correct, incorrect):
    """Scores in item order -> one (P11, P12, P21, P22) per source sentence."""
    if len(correct) % 2:
        raise ValueError("CoMMuTE items must come in pairs")
    ppl = [(2 ** -c, 2 ** -i) for c, i in zip(correct, incorrect)]
    return [
        (ppl[k][0], ppl[k][1], ppl[k + 1][1], ppl[k + 1][0])
        for k in range(0, len(ppl), 2)
    ]


def extended_metrics(matrices):
    text = [(p11 < p12, p22 < p21) for p11, p12, p21, p22 in matrices]
    image = [(p11 < p21, p22 < p12) for p11, p12, p21, p22 in matrices]
    n = len(matrices)
    return {
        "TC": 100 * sum(a + b for a, b in text) / (2 * n),
        "IC": 100 * sum(a + b for a, b in image) / (2 * n),
        "GTC": 100 * sum(a and b for a, b in text) / n,
        "GIC": 100 * sum(a and b for a, b in image) / n,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_output_arguments(parser)
    args = parser.parse_args()

    correct = read_scores(args.dir / "correct.log")
    incorrect = read_scores(args.dir / "incorrect.log")
    if len(correct) != len(incorrect):
        raise ValueError("different numbers of correct and incorrect translations")
    matrices = perplexity_matrices(correct, incorrect)
    with open(args.dir / "perplexities.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "P11", "P12", "P21", "P22"])
        writer.writerows([k, *row] for k, row in enumerate(matrices))
    print()
    write_metrics(args, {"CoMMuTE": accuracy(correct, incorrect), **extended_metrics(matrices)})


if __name__ == "__main__":
    main()
