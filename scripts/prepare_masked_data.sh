#! /usr/bin/bash
# Create and binarize the source-masked versions of Multi30K.
# Run preprocess.sh for the same task first.
set -euo pipefail

task=multi30k-en2de         # multi30k-en2de, multi30k-en2fr
masks="mask1 mask2 mask3 mask4 maskc maskp"

if [ $task == 'multi30k-en2de' ]; then
    src_lang=en
    tgt_lang=de
elif [ $task == 'multi30k-en2fr' ]; then
    src_lang=en
    tgt_lang=fr
fi

pair=$src_lang-$tgt_lang
commute=data/commute/$pair

# writes data/multi30k-$pair.<mask>
python3 tools/prepare_masked_data.py --text-dir data/multi30k --bpe-dir data/multi30k-$pair \
  --tgt-lang $tgt_lang --dict data-bin/multi30k.$pair/dict.$src_lang.txt --noun-positions resources/masking

for mask in $masks; do
    bpe=data/multi30k-$pair.$mask
    fairseq-preprocess -s $src_lang -t $tgt_lang \
      --trainpref $bpe/train --validpref $bpe/valid \
      --testpref $bpe/test.2016,$bpe/test.2017,$bpe/test.coco \
      --destdir data-bin/multi30k.$pair.$mask --workers 8 --joined-dictionary --srcdict $bpe/dict.txt

    # unmasked CoMMuTE with the dictionary of this mask
    for kind in correct incorrect; do
        fairseq-preprocess -s $src_lang -t $tgt_lang \
          --testpref $commute/bpe.$kind \
          --destdir data-bin/commute.$pair.$mask/$kind --workers 1 \
          --srcdict data-bin/multi30k.$pair.$mask/dict.$src_lang.txt --tgtdict data-bin/multi30k.$pair.$mask/dict.$tgt_lang.txt
    done
done
