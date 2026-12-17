# Decoder-Side Image Attention for Multimodal Machine Translation

## Overview

Official code of the paper *Decoder-Side Image Attention for Multimodal Machine Translation*
by Sehyuk Jang, Byungju Seo, Myeongjin Seon and Heeyoul Choi
(School of Artificial Intelligence, Computer and Electrical Engineering, Handong Global University).

Both models keep the text encoder of a Transformer-Tiny unchanged and let the **decoder** attend to the
577 output tokens of a frozen ViT-B/16 (384 px), projected from 768 to 128 dimensions.

| `model` | Decoder cross-attention | Files in `fairseq/` |
|---|---|---|
| `dca` (decoder-side cross-attention) | Two parallel attentions, one over the text encoder output and one over the image tokens: `h = LN(x + 0.5·Attn_text(x) + 0.5·Attn_img(x))` | `models/dca.py`, `modules/transformer_layer_dca.py` |
| `jca` (joint cross-attention) | One attention (one softmax) over the concatenation `[image ; text]`, with a learned segment embedding for each modality | `models/jca.py`, `modules/transformer_layer_jca.py` |
| `dca_double` (ablation) | DCA in which each branch has its own residual connection and its own LayerNorm before the two are averaged | `models/dca.py`, `modules/transformer_layer_dca_double.py` |
| `jca_noseg` (ablation) | JCA without the segment embedding | `models/jca_noseg.py`, `modules/transformer_layer_jca.py` |

The model files are those of our experiments. They define the same class and architecture names, so a process
loads the files of one model only, selected by the environment variable `MMT_MODEL`
(`fairseq/mmt_model.py`). The scripts set it from `model`.

The code is based on fairseq 0.10.2 and the [fairseq_mmt](https://github.com/libeineu/fairseq_mmt) fork, reduced to
the parts these models need. Other fairseq models, tasks and optimizers are not included.

## Repository Structure

```
fairseq/                 fairseq 0.10.2 with
  models/dca.py, jca.py, jca_noseg.py   encoder and decoder of each model
  modules/transformer_layer_*.py        decoder layer of each model
  mmt_model.py                          selects the files of one model
  tasks/image_multimodal_translation.py task image_mmt: text + image features
  data/image_dataset.py                 memory-mapped .npy features
fairseq_cli/             fairseq-train, fairseq-generate, fairseq-preprocess
scripts/                 entry points; the settings are at the top of each script
  preprocess.sh, prepare_masked_data.sh, extract_vit_features.sh
  train.sh, test.sh, evaluate_commute.sh, visualize_attention.sh
tools/                   Python programs called by the scripts
resources/               masking/       noun positions for mask1-mask4
                         masked_words/  expected translations of masked words
                         image_order/   fixed image orders for random_image_translation=1
tests/                   unit tests (no data or GPU needed)
```

## Installation

Python 3.9, Linux, one CUDA GPU.

```bash
conda create -n decoderside_mmt python=3.9 && conda activate decoderside_mmt
pip install -r requirements.txt
pip install --editable .    # needs a C++ compiler
python -m unittest discover -s tests
```

`requirements.txt` lists the versions used for DCA. The JCA models were trained with PyTorch 1.13.1 and
numpy 1.23.5; the JCA scores we checked are the same in both environments. Install a build of PyTorch that
fits your GPU if the default one does not. METEOR (vizseq) downloads the NLTK WordNet data on first use.

**Using the scripts.** Open a script, change the settings at the top (`device`, `model`, `task`, `mask_data`,
`seed`, ...), and run it from the root of the repository with `bash scripts/<name>.sh`. Use the same settings
in the training and the evaluation scripts. Evaluation scripts overwrite earlier results of the same settings.

| Setting | Values |
|---|---|
| `model` | `dca`, `jca`, `dca_double`, `jca_noseg` |
| `task` | `multi30k-en2de`, `multi30k-en2fr` |
| `mask_data` | `mask0` (original text), `mask1` ... `mask4`, `maskc`, `maskp` |
| `seed` | the paper uses 1-5 |

## Data Preparation

Nothing below is redistributed here. **You have to obtain the data yourself and follow its terms**; the
Flickr30K images in particular are available only on request.

| Data | Source |
|---|---|
| Multi30K text, tokenized and lowercased | `data/multi30k/` of [fairseq_mmt](https://github.com/libeineu/fairseq_mmt). These are exactly the files we used. (Raw text: [multi30k/dataset](https://github.com/multi30k/dataset)) |
| Image lists of all splits | `data/task1/image_splits/` of [multi30k/dataset](https://github.com/multi30k/dataset) |
| Flickr30K images (train, val, test2016) | access request and test2017 download: see the README of [multi30k/dataset](https://github.com/multi30k/dataset) |
| Test2017 images | as above, or the [WMT17 multimodal task](https://www.statmt.org/wmt17/multimodal-task.html) |
| Ambiguous COCO images (`mscoco`) | [MS COCO](https://cocodataset.org/) train2014/val2014, or the WMT17 page |
| CoMMuTE text and images | [MatthieuFP/CoMMuTE](https://github.com/MatthieuFP/CoMMuTE) (CC BY-NC-SA 4.0) |

Arrange them as follows (symbolic links work too):

```
data/
  multi30k/    {train,valid,test.2016,test.2017,test.coco}.{en,de,fr}
  flickr30k/   flickr30k-images/  test2017-images/  testcoco-images/
               train.txt  val.txt  test_2016_flickr.txt  test_2017_flickr.txt  test_2017_mscoco.txt
  commute/     images/
               en-de/{src.en,correct.de,incorrect.de,img.order}
               en-fr/{src.en,correct.fr,incorrect.fr,img.order}
```

Line *i* of an image list (for CoMMuTE, `img.order`) names the image of sentence *i*. In
`test_2017_mscoco.txt` the part after `#` is a caption number and is ignored.

| Split | Sentences | Text files | fairseq subset | Image list | Feature file |
|---|---|---|---|---|---|
| train | 29,000 | `train` | `train` | `train.txt` | `train.npy` |
| validation | 1,014 | `valid` | `valid` | `val.txt` | `valid.npy` |
| `test2016` | 1,000 | `test.2016` | `test` | `test_2016_flickr.txt` | `test.npy` |
| `test2017` | 1,000 | `test.2017` | `test1` | `test_2017_flickr.txt` | `test1.npy` |
| `mscoco` | 461 | `test.coco` | `test2` | `test_2017_mscoco.txt` | `test2.npy` |
| CoMMuTE | 300 / 308 | `src`, `correct`, `incorrect` | `test` | `img.order` | `commute/en-{de,fr}/test.npy` |

**Text.** For each `task`,

```bash
bash scripts/preprocess.sh
bash scripts/prepare_masked_data.sh    # mask1-mask4, maskc, maskp
```

`preprocess.sh` learns 10,000 BPE merges on the training text of both languages, applies them, and binarizes
with a shared dictionary. CoMMuTE is Moses-tokenized, lowercased and encoded with the *same* merges and
dictionary; it never contributes to either. Output: `data-bin/multi30k.<pair>[.<mask>]` and
`data-bin/commute.<pair>[.<mask>]`.

**Masking.** Only the English side is masked: `mask1`-`mask4` replace one to four nouns per sentence, `maskc`
colour words, `maskp` person words; `mask0` is the original text. The noun positions come from the
annotations of [Flickr30K Entities](https://github.com/BryanPlummer/flickr30k_entities) and are included in
`resources/masking`. Every masked version has its own dictionary.

## Visual Feature Extraction

```bash
bash scripts/extract_vit_features.sh
```

This stores all 577 output tokens (CLS + 24×24 patches) of timm's `vit_base_patch16_384` after the final
LayerNorm as `data/features/vit_base_patch16_384/<subset>.npy` (float32, sentences × 577 × 768). The
training features take 48 GiB. The installed timm does not need to be modified. Images are resized to 384 on
the short side and center-cropped.

## Training

```bash
bash scripts/train.sh
```

Training runs in the background with `nohup`, and the script shows its log until it ends. Checkpoints go to
`checkpoints/<task>/<model>/<image_feat>/<mask_data>/seed<N>` together with `train.log` and a copy of the script
(`train.sh`). If that directory already holds a `checkpoint_last.pt`, training resumes from it.

| Hyperparameter | Value |
|---|---|
| Encoder / decoder layers, width, FFN, heads | 4 / 4, 128, 256, 4 (post-norm, shared embeddings) |
| Dropout / label smoothing | 0.3 / 0.1 |
| Optimizer | Adam (0.9, 0.98), weight decay 0.1 (DCA) or 0.0 (JCA), no gradient clipping |
| Learning rate | 0.005, inverse square root, 2,000 warm-up updates |
| Batch | 4,096 tokens × 2 accumulation steps, one GPU, full precision |
| Stopping | 8,000 updates, or 10 epochs without a better validation loss |

The script chooses the weight decay from `model`; the other values are the same for all models.

## Translation and Evaluation

```bash
bash scripts/test.sh
```

The script averages the checkpoints of the last 10 epochs into `last10.ensemble.pt` unless that file exists,
decodes `test2016`, `test2017` and `mscoco` with beam 5 and length penalty 0.8, and prints all scores in one
table. The translations and scores are saved in `results/<task>/<model>/<image_feat>/<mask_data>/seed<N>`. Delete `last10.ensemble.pt` if you train the
model further.

BLEU is the BLEU-4 printed by fairseq on tokenized, lowercased text, not sacreBLEU on detokenized text. METEOR
is vizseq's corpus score × 100.

The table also shows the percentage of colour (`color`) and person (`people`) words that are translated
correctly, either exactly as in the reference (*restricted*) or in an accepted form (*relaxed*). Read `color` for
models trained on `maskc` and `people` for `maskp`: only there are these words masked in the source. The average
is the unweighted mean of the three test sets.

To evaluate another checkpoint, set `checkpoint` in the script and `model` to the model it was trained with.
Checkpoints of our experiments can be used directly.

## CoMMuTE Evaluation

```bash
bash scripts/evaluate_commute.sh
```

Scores the correct and the incorrect translation of each item by forced decoding and reports how often the
correct one has the lower perplexity. The perplexity is normalised by the number of target tokens including
end-of-sentence. `mask_data` is the mask of the *training* data; the CoMMuTE sentences are
never masked.

The script also prints four extended metrics. A CoMMuTE source sentence `X` has two images and two translations. With `Pij = PPL(Tj | X, Ii)`:

| Metric | Counted as correct | Unit |
|---|---|---|
| **TC** | for an image, its translation beats the other one: `P11 < P12`, `P22 < P21` | 2 per sentence |
| **IC** | for a translation, its image beats the other one: `P11 < P21`, `P22 < P12` | 2 per sentence |
| **GTC** | both TC comparisons of the sentence | 1 per sentence |
| **GIC** | both IC comparisons of the sentence | 1 per sentence |

TC equals the CoMMuTE accuracy. All comparisons are strict: a model that ignores the image produces ties and gets
an IC near 0, not 50.

## Additional Experiments

**Random images.** Set `random_image_translation=1` in `test.sh` to translate every sentence with the image of
another sentence, using the same checkpoint. The table has the same form as with the original images; the results
go to `random_image/`. Our DCA runs average three random orders (`image_orders="1 2 3"`), our JCA runs use the
fixed order of fairseq_mmt (`image_orders="fixed"`, the files in `resources/image_order`). The script chooses them
from `model`; set the same `image_orders` for both models to compare them under identical conditions.

**Source degradation.** Train with `mask_data=mask1` ... `mask4`, then run `evaluate_commute.sh` with the same
`mask_data`. It always evaluates on the unmasked CoMMuTE sentences.

**Masked words.** Train with `mask_data=maskc` or `maskp`, then run `test.sh` with the same `mask_data`.

**Ablations.** Set `model=dca_double` or `model=jca_noseg` in the training and the evaluation scripts.

**Attention maps** for CoMMuTE examples, one per target token on the 24×24 patch grid:

```bash
bash scripts/visualize_attention.sh
```

`items` selects the sentences, `layer` and `head` one layer or head (default: mean over all). Each map is scaled to its own
maximum. For JCA the share of attention that goes to the image is printed above each map, because the image
competes with the text in one softmax.

## Reproducibility

What was checked for this release against the original research code and its logs:

- Preprocessing reproduces the binarized training, test and CoMMuTE data of both language pairs and all
  masks byte for byte.
- `models/dca.py`, `models/jca.py` and their `modules/transformer_layer_*.py` are the files of our experiments;
  only comments were translated. `jca_noseg` and `dca_double` differ from them in the lines of the ablation only.
- With the original checkpoints of seed 1, the translations of all three test sets are identical to the
  original ones for DCA and JCA (both pairs) and for `jca_noseg` (En-De).
- 40 training updates from the same seed give bitwise identical weights in the original and the released code
  (DCA, JCA).
- The full training runs were **not** repeated with the released code.

Expect small differences when you start from the images: our stored test2017 features differ slightly from
those extracted from the public images, which changed 2-3 of 1,000 translations and BLEU by at most 0.04 in
our check. The PyTorch build matters as well: with the original checkpoints, 1.9.1+cu102 changed one of 4,000
translations compared with the 1.9.1+cu111 we used. Training results can differ more.

## Acknowledgments

This repository builds on [fairseq_mmt](https://github.com/libeineu/fairseq_mmt)
([On Vision Features in Multimodal Machine Translation](https://arxiv.org/abs/2203.09173)), which is itself based
on [fairseq](https://github.com/pytorch/fairseq). The contrastive evaluation
uses [CoMMuTE](https://github.com/MatthieuFP/CoMMuTE)
([Tackling Ambiguity with Images](https://aclanthology.org/2023.acl-long.295/)). We also thank the authors of
[Assessing the Role of Imagery in Multimodal Machine Translation](https://aclanthology.org/2024.wmt-1.130/).

## Citation

Publication details will be added when they are available.

```bibtex
@misc{jang-decoder-side-image-attention,
  title  = {Decoder-Side Image Attention for Multimodal Machine Translation},
  author = {Jang, Sehyuk and Seo, Byungju and Seon, Myeongjin and Choi, Heeyoul}
}
```

## License

MIT, see [LICENSE](LICENSE). fairseq is Copyright (c) Facebook, Inc. and its affiliates. The datasets have their
own licenses.
