#! /usr/bin/bash
# Draw the decoder's attention over the image patches for CoMMuTE examples.
set -euo pipefail

device=0
model=jca                   # dca, jca, dca_double (double residual), jca_noseg (no segment embedding)
task=multi30k-en2de         # multi30k-en2de, multi30k-en2fr
mask_data=mask0             # mask0 (original text), mask1, mask2, mask3, mask4, maskc, maskp
image_feat=vit_base_patch16_384
seed=1                      # the paper uses 1 2 3 4 5
items="16 52"               # CoMMuTE sentence numbers, starting at 0; both images are drawn
layer=all                   # 0, 1, 2, 3 or all (mean)
head=all                    # 0, 1, 2, 3 or all (mean)
target=hyp                  # hyp (the model's translation) or ref (the correct translation)
tag=$task/$model/$image_feat/$mask_data/seed$seed
save_dir=checkpoints/$tag
checkpoint=$save_dir/last10.ensemble.pt

if [ $task == 'multi30k-en2de' ]; then
    src_lang=en
    tgt_lang=de
elif [ $task == 'multi30k-en2fr' ]; then
    src_lang=en
    tgt_lang=fr
fi

if [ $mask_data == "mask0" ]; then
    data_dir=commute.$src_lang-$tgt_lang
else
    data_dir=commute.$src_lang-$tgt_lang.$mask_data
fi

export CUDA_VISIBLE_DEVICES=$device
export MMT_MODEL=$model    # fairseq loads the files of this model only

# average the checkpoints of the last 10 epochs
if [ ! -f $checkpoint ]; then
    python3 tools/average_checkpoints.py --inputs $save_dir --num-epoch-checkpoints 10 --output $checkpoint
fi

python3 tools/visualize_attention.py --checkpoint $checkpoint \
  --data data-bin/$data_dir/correct \
  --features data/features/$image_feat/commute/$src_lang-$tgt_lang \
  --image-list data/commute/$src_lang-$tgt_lang/img.order --image-dir data/commute/images \
  --items $items --layer $layer --head $head --target $target \
  --output-dir results/$tag/attention
