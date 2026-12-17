#! /usr/bin/bash
# Train DCA or JCA on Multi30K.
set -euo pipefail

device=0
model=dca                   # dca, jca, dca_double (double residual), jca_noseg (no segment embedding)
task=multi30k-en2de         # multi30k-en2de, multi30k-en2fr
mask_data=mask0             # mask0 (original text), mask1, mask2, mask3, mask4, maskc, maskp
image_feat=vit_base_patch16_384
seed=1                      # the paper uses 1 2 3 4 5
tag=$task/$model/$image_feat/$mask_data/seed$seed
save_dir=checkpoints/$tag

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

# fairseq loads the files of this model only (see fairseq/mmt_model.py):
#   dca         models/dca.py         modules/transformer_layer_dca.py
#   dca_double  models/dca.py         modules/transformer_layer_dca_double.py
#   jca         models/jca.py         modules/transformer_layer_jca.py
#   jca_noseg   models/jca_noseg.py   modules/transformer_layer_jca.py
export MMT_MODEL=$model
arch=image_multimodal_transformer_SA_top

if [ $model == "dca" ] || [ $model == "dca_double" ]; then
    weight_decay=0.1
else
    weight_decay=0.0
fi

criterion=label_smoothed_cross_entropy
fp16=0
lr=0.005
warmup=2000
max_tokens=4096
update_freq=2
keep_last_epochs=10
patience=10
max_update=8000
dropout=0.3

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

# keep a copy of this script with the checkpoints
mkdir -p $save_dir
cp ${BASH_SOURCE[0]} $save_dir/train.sh

gpu_num=`echo "$device" | awk '{split($0,arr,",");print length(arr)}'`

cmd="fairseq-train data-bin/$data_dir
  --save-dir $save_dir
  --distributed-world-size $gpu_num -s $src_lang -t $tgt_lang
  --arch $arch --mask-name $mask_data
  --dropout $dropout
  --criterion $criterion --label-smoothing 0.1
  --task image_mmt --image-feat-path $image_feat_path --image-feat-dim $image_feat_dim
  --optimizer adam --adam-betas '(0.9, 0.98)' --weight-decay $weight_decay
  --lr $lr --min-lr 1e-09 --lr-scheduler inverse_sqrt --warmup-init-lr 1e-07 --warmup-updates $warmup
  --max-tokens $max_tokens --update-freq $update_freq --max-update $max_update
  --eval-bleu --eval-tokenized-bleu
  --find-unused-parameters
  --share-all-embeddings
  --patience $patience
  --keep-last-epochs $keep_last_epochs
  --num-workers 8
  --seed $seed"

if [ $fp16 -eq 1 ]; then
    cmd=${cmd}" --fp16"
fi

# Training runs in the background and continues if you close the terminal.
# If save_dir already holds a checkpoint_last.pt, fairseq resumes from it.
export CUDA_VISIBLE_DEVICES=$device
touch $save_dir/train.log
cmd="nohup "${cmd}" >> $save_dir/train.log 2>&1 &"
eval $cmd
tail -f --pid=$! $save_dir/train.log
wait $!
