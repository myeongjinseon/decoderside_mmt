"""Create the source-masked versions of Multi30K (mask1-4, maskc, maskp).

Port of the masking scripts of fairseq_mmt (match_origin2bpe_position.py,
record_color_people_position.py, create_masking_multi30k.py); it writes the
same files. mask1-4 replace up to N randomly chosen Flickr30K Entities nouns
per sentence by [MASK_N] (singular) / [MASK_NS] (plural), maskc replaces colour
words by [MASK_C] and maskp person words by [MASK_P]. Every BPE piece of a
masked word becomes one mask token. Only the source side changes.
"""

import argparse
import random
import shutil
from pathlib import Path

SPLITS = ["train", "valid", "test.2016", "test.2017", "test.coco"]
PEOPLE = {"man", "woman", "boy", "girl", "people", "men"}
COLORS = {
    "orange", "green", "red", "white", "black", "pink", "blue", "purple", "tan",
    "grey", "gray", "yellow", "gold", "golden", "dark", "brown", "silver",
}  # fmt: skip
DICT_TOKENS = {
    "maskc": ["[MASK_C]"],
    "maskp": ["[MASK_P]"],
    # [MASK_C] never occurs in mask1-4, but it is in the dictionaries used for the paper
    **{"mask%d" % n: ["[MASK_C]", "[MASK_N]", "[MASK_NS]"] for n in range(1, 5)},
}
# The En-Fr masks used in the paper came from a noun tagging that differs from the
# released multi30k.noun.position in two training sentences (0-based sentence ->
# noun indices). Index 17 was never sampled, so it is inferred; it has no effect.
EN_FR_NOUNS = {16753: [4, 8, 10], 20943: [3, 10, 14, 17, 19, 20]}


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.split() for line in f]


def bpe_positions(words, pieces):
    """Map every word index to the indices of its BPE pieces."""
    result, i = [], 0
    for word in words:
        start, text = i, ""
        while text != word:
            if i == len(pieces):
                raise ValueError("BPE text does not match: " + " ".join(words))
            piece = pieces[i]
            text += piece[:-2] if piece.endswith("@@") else piece
            i += 1
        result.append(range(start, i))
    return result


def extend_dictionary(lines, tokens):
    """Put the mask tokens over fairseq's padding entries; append when there are none."""
    lines = list(lines)
    for token in tokens:
        pad = next((i for i, l in enumerate(lines) if l.startswith("madeupword")), None)
        if pad is None:
            lines.append(token + " 0")
        else:
            lines[pad] = token + " 0"
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--text-dir", type=Path, required=True, help="tokenized Multi30K, <split>.en")
    parser.add_argument("--bpe-dir", type=Path, required=True, help="unmasked BPE data; output goes to <bpe-dir>.<mask>")
    parser.add_argument("--tgt-lang", required=True, choices=["de", "fr"])
    parser.add_argument("--dict", type=Path, required=True, help="joined dictionary of the unmasked data")
    parser.add_argument("--noun-positions", type=Path, required=True, help="directory with multi30k.{noun,nouns}.position")
    args = parser.parse_args()

    sizes, words, pieces = [], [], []
    for split in SPLITS:
        w = read_lines(args.text_dir / (split + ".en"))
        p = read_lines(args.bpe_dir / (split + ".en"))
        assert len(w) == len(p), split
        sizes.append(len(w))
        words += w
        pieces += p
    word2bpe = [bpe_positions(w, p) for w, p in zip(words, pieces)]

    def positions(name):
        rows = read_lines(args.noun_positions / ("multi30k.%s.position" % name))
        assert len(rows) == len(words), "noun positions do not match the text"
        return [[] if r[0] == "-1" else [int(i) for i in r] for r in rows]

    singular = positions("noun")
    if args.tgt_lang == "fr":
        for k, indices in EN_FR_NOUNS.items():
            singular[k] = indices
    nouns = [
        [(i, "[MASK_N]") for i in n] + [(i, "[MASK_NS]") for i in ns]
        for n, ns in zip(singular, positions("nouns"))
    ]
    selected = {}
    random.seed(0)  # one stream for mask1-4 in this order, as in the original script
    for n in range(1, 5):
        selected["mask%d" % n] = [
            random.sample(s, n) if len(s) > n else s for s in nouns
        ]
    for mask, token, vocab in (("maskc", "[MASK_C]", COLORS), ("maskp", "[MASK_P]", PEOPLE)):
        selected[mask] = [[(i, token) for i, w in enumerate(ws) if w in vocab] for ws in words]

    dict_lines = args.dict.read_text(encoding="utf-8").splitlines()
    for mask, masked_words in selected.items():
        out = Path("%s.%s" % (args.bpe_dir, mask))
        out.mkdir(parents=True, exist_ok=True)
        start = 0
        for split, size in zip(SPLITS, sizes):
            with open(out / (split + ".en"), "w", encoding="utf-8") as f:
                for k in range(start, start + size):
                    line = list(pieces[k])
                    for i, token in masked_words[k]:
                        for j in word2bpe[k][i]:
                            line[j] = token
                    f.write(" ".join(line) + "\n")
            start += size
            tgt = "%s.%s" % (split, args.tgt_lang)
            shutil.copyfile(args.bpe_dir / tgt, out / tgt)
        (out / "dict.txt").write_text(
            "\n".join(extend_dictionary(dict_lines, DICT_TOKENS[mask])) + "\n", encoding="utf-8"
        )
        print("wrote", out)


if __name__ == "__main__":
    main()
