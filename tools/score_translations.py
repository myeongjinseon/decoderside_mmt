"""Sort the hypotheses of one fairseq run by sentence and compute BLEU and METEOR.

BLEU is the BLEU-4 that fairseq's generate.py prints, computed on the tokenized,
lowercased text after removing BPE (not sacreBLEU on detokenized text). METEOR is vizseq's corpus-level score against
the tokenized reference, times 100.
"""

import argparse
import re
import shutil
from pathlib import Path

from results_io import add_output_arguments, write_metrics


def parse_bleu(log):
    """BLEU from the last 'Generate ... BLEU4 = ' line; fails if decoding did not finish."""
    matches = re.findall(r"^Generate .*BLEU4 = ([\d.]+)", log, flags=re.M)
    if not matches:
        raise ValueError("no BLEU line found; generation did not finish")
    return float(matches[-1])


def sort_hypotheses(lines):
    """'<id>\\t<text>' lines in decoding order -> texts in sentence order."""
    texts = {}
    for line in lines:
        index, text = line.rstrip("\n").split("\t", 1)
        texts[int(index)] = text.strip()
    if sorted(texts) != list(range(len(texts))):
        raise ValueError("hypotheses are missing for some sentences")
    return [texts[i] for i in range(len(texts))]


def meteor(hypotheses, references):
    from vizseq.scorers.meteor import METEORScorer

    scorer = METEORScorer(sent_level=False, corpus_level=True)
    return 100 * scorer.score(hypotheses, [references]).corpus_score


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reference", type=Path, required=True)
    add_output_arguments(parser)
    args = parser.parse_args()

    bleu = parse_bleu((args.dir / "generate.log").read_text(encoding="utf-8"))
    with open(args.dir / "hypotheses.raw", encoding="utf-8") as f:
        hypotheses = sort_hypotheses(f)
    with open(args.reference, encoding="utf-8") as f:
        references = [line.strip() for line in f]
    assert len(hypotheses) == len(references), "hypotheses and references do not match"

    with open(args.dir / "hypotheses.txt", "w", encoding="utf-8") as f:
        f.writelines(h + "\n" for h in hypotheses)
    shutil.copyfile(args.reference, args.dir / "reference.txt")
    write_metrics(
        args,
        {"BLEU": bleu, "METEOR": meteor(hypotheses, references)},
        config="see the Namespace line in generate.log",
    )


if __name__ == "__main__":
    main()
