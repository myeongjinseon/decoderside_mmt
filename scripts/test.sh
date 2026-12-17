#! /usr/bin/bash
# Translate the Multi30K test sets. Prints BLEU, METEOR and the accuracy on colour and person words.
set -euo pipefail

device=0
model=dca                   # dca, jca, dca_double (double residual), jca_noseg (no segment embedding)
task=multi30k-en2de         # multi30k-en2de, multi30k-en2fr
mask_data=mask0             # mask0 (original text), mask1, mask2, mask3, mask4, maskc, maskp
image_feat=vit_base_patch16_384
seed=1                      # the paper uses 1 2 3 4 5
splits="test2016 test2017 mscoco"
random_image_translation=0  # 1: translate every sentence with the image of another sentence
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
    data_dir=multi30k.$src_lang-$tgt_lang
else
    data_dir=multi30k.$src_lang-$tgt_lang.$mask_data
fi

image_feat_path=data/features/$image_feat
if [ $image_feat == "vit_tiny_patch16_384" ]; then
    image_feat_dim=192
elif [ $image_feat == "vit_small_patch16_384" ]; then
    image_feat_dim=384
elif [ $image_feat == "vit_base_patch16_384" ]; then
    image_feat_dim=768
elif [ $image_feat == "vit_large_patch16_384" ]; then
    image_feat_dim=1024
fi

batch_size=128
beam=5
lenpen=0.8

export CUDA_VISIBLE_DEVICES=$device
export MMT_MODEL=$model    # fairseq loads the files of this model only

# average the checkpoints of the last 10 epochs
if [ ! -f $checkpoint ]; then
    python3 tools/average_checkpoints.py --inputs $save_dir --num-epoch-checkpoints 10 --output $checkpoint
fi

# Image orders of the paper runs: the average of three random orders (numpy seeds 1 2 3)
# for DCA, and the fixed order of fairseq_mmt (resources/image_order) for JCA.
if [ $random_image_translation -eq 0 ]; then
    image_orders="original"
    result_dir=results/$tag
elif [ $model == "dca" ] || [ $model == "dca_double" ]; then
    image_orders="1 2 3"
    result_dir=results/$tag/random_image
else
    image_orders="fixed"
    result_dir=results/$tag/random_image
fi

info="model=$model lang_pair=$src_lang-$tgt_lang train_mask=$mask_data image_feature=$image_feat seed=$seed checkpoint=$checkpoint"

order_dirs=""
for order in $image_orders; do
    if [ $order == "original" ]; then
        order_dir=$result_dir
    else
        order_dir=$result_dir/order_$order
    fi
    order_dirs="$order_dirs $order_dir"

    for split in $splits; do
        if [ $split == "test2016" ]; then
            subset=test
            reference=data/multi30k/test.2016.$tgt_lang
        elif [ $split == "test2017" ]; then
            subset=test1
            reference=data/multi30k/test.2017.$tgt_lang
        elif [ $split == "mscoco" ]; then
            subset=test2
            reference=data/multi30k/test.coco.$tgt_lang
        fi
        output=$order_dir/$split
        mkdir -p $output

        if [ $order == "original" ]; then
            image_order=""
        elif [ $order == "fixed" ]; then
            image_order="--image-order-file resources/image_order/$split.txt"
        else
            python3 tools/make_image_order.py --features $image_feat_path/$subset.npy \
              --seed $order --output $output/image_order.txt
            image_order="--image-order-file $output/image_order.txt"
        fi

        fairseq-generate data-bin/$data_dir \
          -s $src_lang -t $tgt_lang \
          --path $checkpoint \
          --task image_mmt --image-feat-path $image_feat_path --image-feat-dim $image_feat_dim $image_order \
          --gen-subset $subset \
          --batch-size $batch_size --beam $beam --lenpen $lenpen \
          --remove-bpe --quiet --output $output/hypotheses.raw 2>&1 | tee $output/generate.log

        python3 tools/score_translations.py --dir $output --reference $reference \
          --info $info split=$split image_order=$order
    done
done

# all scores in one table; restricted and relaxed accuracy as in cal_acc.py of fairseq_mmt
python3 tools/summarize_test.py --results $order_dirs --splits $splits \
  --resources resources/masked_words/$src_lang-$tgt_lang --output $result_dir/metrics.json
