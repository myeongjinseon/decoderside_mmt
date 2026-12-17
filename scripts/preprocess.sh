#! /usr/bin/bash
# Apply BPE to Multi30K and CoMMuTE and binarize them.
# The BPE codes and the dictionary come from the Multi30K training set only.
set -euo pipefail

task=multi30k-en2de         # multi30k-en2de, multi30k-en2fr
bpe_merges=10000

if [ $task == 'multi30k-en2de' ]; then
    src_lang=en
    tgt_lang=de
elif [ $task == 'multi30k-en2fr' ]; then
    src_lang=en
    tgt_lang=fr
fi

pair=$src_lang-$tgt_lang
text=data/multi30k
bpe=data/multi30k-$pair
commute=data/commute/$pair

# BPE, learned on both languages
mkdir -p $bpe
cat $text/train.$src_lang $text/train.$tgt_lang > $bpe/train.both
python3 -m subword_nmt.learn_bpe -s $bpe_merges < $bpe/train.both > $bpe/code
for lang in $src_lang $tgt_lang; do
    for split in train valid test.2016 test.2017 test.coco; do
        python3 -m subword_nmt.apply_bpe -c $bpe/code < $text/$split.$lang > $bpe/$split.$lang
    done
done

# Multi30K; the test sets become test, test1 and test2
fairseq-preprocess -s $src_lang -t $tgt_lang \
  --trainpref $bpe/train --validpref $bpe/valid \
  --testpref $bpe/test.2016,$bpe/test.2017,$bpe/test.coco \
  --destdir data-bin/multi30k.$pair --workers 8 --joined-dictionary

# CoMMuTE: tokenize, lowercase, then use the BPE codes and dictionary from above
for kind in correct incorrect; do
    python3 tools/tokenize_commute.py $src_lang < $commute/src.$src_lang |
      python3 -m subword_nmt.apply_bpe -c $bpe/code > $commute/bpe.$kind.$src_lang
    python3 tools/tokenize_commute.py $tgt_lang < $commute/$kind.$tgt_lang |
      python3 -m subword_nmt.apply_bpe -c $bpe/code > $commute/bpe.$kind.$tgt_lang
    fairseq-preprocess -s $src_lang -t $tgt_lang \
      --testpref $commute/bpe.$kind \
      --destdir data-bin/commute.$pair/$kind --workers 1 \
      --srcdict data-bin/multi30k.$pair/dict.$src_lang.txt --tgtdict data-bin/multi30k.$pair/dict.$tgt_lang.txt
done
