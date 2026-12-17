#! /usr/bin/bash
# CoMMuTE accuracy (how often does the correct translation get the lower perplexity?) and TC, IC, GTC, GIC.
# mask_data is the mask of the training data. The CoMMuTE sentences are never masked.
set -euo pipefail

device=0
model=dca                   # dca, jca, dca_double (double residual), jca_noseg (no segment embedding)
task=multi30k-en2de         # multi30k-en2de, multi30k-en2fr
mask_data=mask0             # mask0 (original text), mask1, mask2, mask3, mask4, maskc, maskp
image_feat=vit_base_patch16_384
seed=1                      # the paper uses 1 2 3 4 5
tag=$task/$model/$image_feat/$mask_data/seed$seed
save_dir=checkpoints/$tag
checkpoint=$save_dir/last10.ensemble.pt
output=results/$tag/commute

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

image_feat_path=data/features/$image_feat/commute/$src_lang-$tgt_lang
if [ $image_feat == "vit_tiny_patch16_384" ]; then
    image_feat_dim=192
elif [ $image_feat == "vit_small_patch16_384" ]; then
    image_feat_dim=384
elif [ $image_feat == "vit_base_patch16_384" ]; then
    image_feat_dim=768
elif [ $image_feat == "vit_large_patch16_384" ]; then
    image_feat_dim=1024
fi

export CUDA_VISIBLE_DEVICES=$device
export MMT_MODEL=$model    # fairseq loads the files of this model only

# average the checkpoints of the last 10 epochs
if [ ! -f $checkpoint ]; then
    python3 tools/average_checkpoints.py --inputs $save_dir --num-epoch-checkpoints 10 --output $checkpoint
fi

info="model=$model lang_pair=$src_lang-$tgt_lang train_mask=$mask_data image_feature=$image_feat seed=$seed checkpoint=$checkpoint"

mkdir -p $output
for kind in correct incorrect; do
    fairseq-generate data-bin/$data_dir/$kind \
      -s $src_lang -t $tgt_lang \
      --path $checkpoint \
      --task image_mmt --image-feat-path $image_feat_path --image-feat-dim $image_feat_dim \
      --gen-subset test --batch-size 64 \
      --score-reference 2>&1 | tee $output/$kind.log
done

python3 tools/evaluate_commute.py --dir $output --info $info split=commute
