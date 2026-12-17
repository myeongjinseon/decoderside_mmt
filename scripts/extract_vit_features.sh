#! /usr/bin/bash
# Extract the frozen ViT features (vit_base_patch16_384: 577 tokens x 768 per image).
# The training features take about 48 GiB. timm downloads the ViT weights on first use.
set -euo pipefail

device=0
image_feat=vit_base_patch16_384
splits="train valid test2016 test2017 mscoco commute-en-de commute-en-fr"

flickr30k=data/flickr30k
commute=data/commute

export CUDA_VISIBLE_DEVICES=$device

for split in $splits; do
    if [ $split == "train" ]; then
        image_list=$flickr30k/train.txt
        image_dir=$flickr30k/flickr30k-images
        name=train
    elif [ $split == "valid" ]; then
        image_list=$flickr30k/val.txt
        image_dir=$flickr30k/flickr30k-images
        name=valid
    elif [ $split == "test2016" ]; then
        image_list=$flickr30k/test_2016_flickr.txt
        image_dir=$flickr30k/flickr30k-images
        name=test
    elif [ $split == "test2017" ]; then
        image_list=$flickr30k/test_2017_flickr.txt
        image_dir=$flickr30k/test2017-images
        name=test1
    elif [ $split == "mscoco" ]; then
        image_list=$flickr30k/test_2017_mscoco.txt
        image_dir=$flickr30k/testcoco-images
        name=test2
    elif [ $split == "commute-en-de" ]; then
        image_list=$commute/en-de/img.order
        image_dir=$commute/images
        name=commute/en-de/test
    elif [ $split == "commute-en-fr" ]; then
        image_list=$commute/en-fr/img.order
        image_dir=$commute/images
        name=commute/en-fr/test
    fi

    # skip features that already exist
    if [ ! -f data/features/$image_feat/$name.npy ]; then
        python3 tools/extract_vit_features.py --model $image_feat \
          --image-list $image_list --image-dir $image_dir \
          --output data/features/$image_feat/$name.npy
    fi
done
