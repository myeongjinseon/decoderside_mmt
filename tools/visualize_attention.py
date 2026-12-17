"""Cross-attention of the decoder over the image patches, one heat map per target token.

The translation is fed back to the decoder (teacher forcing), and the attention weights
that were used to predict each token are drawn over the image crop seen by the ViT.

Where the image weights come from:
    DCA  image_encoder_attn attends to the image only: every column is an image token.
    JCA  encoder_attn attends to [image ; text]: the first I columns are image tokens.
         They sum to the share of attention on the image, printed above each map.
Column 0 is the CLS token and is not drawn. Each map is scaled by its own maximum.
"""

import argparse
import ast
import html
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from fairseq import checkpoint_utils, utils
from PIL import Image


def image_attention(weights, num_image_tokens):
    """(layers, heads, target, memory) -> (layers, heads, target, image tokens)."""
    return weights[..., :num_image_tokens]


def record_attention(module, store):
    """Make a MultiheadAttention module append its per-head weights to ``store``."""
    forward = module.forward

    def recording_forward(*args, **kwargs):
        kwargs.update(need_weights=True, need_head_weights=True)
        output, weights = forward(*args, **kwargs)  # weights: heads x B x T x S
        store.append(weights)
        return output, weights.mean(dim=0)  # the decoder expects the mean over the heads

    module.forward = recording_forward


def vit_crop(path, size=384):
    """The part of the image the ViT sees: short side to ``size``, then center crop."""
    image = Image.open(path).convert("RGB")
    w, h = image.size
    scale = size / min(w, h)
    image = image.resize((int(w * scale), int(h * scale)), Image.BICUBIC)
    left, top = round((image.size[0] - size) / 2), round((image.size[1] - size) / 2)
    return image.crop((left, top, left + size, top + size))


def index_or_all(value):
    return None if value == "all" else int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-overrides", default="{}")
    parser.add_argument("--data", required=True, help="binarized CoMMuTE (correct translations)")
    parser.add_argument("--features", required=True, help="directory with test.npy")
    parser.add_argument("--image-list", required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--items", type=int, nargs="+", required=True)
    parser.add_argument("--layer", type=index_or_all, default=None, help="0-based, or all (mean)")
    parser.add_argument("--head", type=index_or_all, default=None, help="0-based, or all (mean)")
    parser.add_argument("--target", choices=["hyp", "ref"], default="hyp")
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    overrides = ast.literal_eval(args.model_overrides)
    overrides.update(data=args.data, image_feat_path=[args.features], beam=5, lenpen=0.8)
    models, model_args, task = checkpoint_utils.load_model_ensemble_and_task(
        [args.checkpoint], arg_overrides=overrides
    )
    model = models[0].eval()
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        model.cuda()
    task.load_dataset("test")
    dataset, target_dict = task.dataset("test"), task.target_dictionary
    generator = task.build_generator(models, model_args)

    is_dca = hasattr(model.decoder.layers[0], "image_encoder_attn")
    store = []
    for layer in model.decoder.layers:
        record_attention(layer.image_encoder_attn if is_dca else layer.encoder_attn, store)

    with open(args.image_list) as f:
        image_names = f.read().split()
    assert len(image_names) == len(dataset), "image list does not match the data"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pairs = sorted({i - i % 2 for i in args.items})
    for item in (i for pair in pairs for i in (pair, pair + 1)):
        sample = dataset.collater([dataset[item]])
        if use_cuda:
            sample = utils.move_to_cuda(sample)
        if args.target == "hyp":
            tokens = task.inference_step(generator, models, sample)[0][0]["tokens"]
        else:
            tokens = sample["target"][0]

        eos = target_dict.eos()
        net_input = dict(sample["net_input"])
        net_input["prev_output_tokens"] = torch.cat([tokens.new([eos]), tokens[:-1]])[None]
        store.clear()
        with torch.no_grad():
            model(**net_input)
        num_image_tokens = net_input["imgs_list"][0].size(1)
        weights = torch.stack(store)[:, :, 0].float().cpu()  # layers x heads x T x S
        weights = image_attention(weights, num_image_tokens)
        weights = weights.mean(0) if args.layer is None else weights[args.layer]
        weights = weights.mean(0) if args.head is None else weights[args.head]  # T x I

        source = task.source_dictionary.string(net_input["src_tokens"][0], "@@ ")
        output = target_dict.string(tokens, "@@ ")
        image = vit_crop(args.image_dir / image_names[item])
        shown = [(t, target_dict[w]) for t, w in enumerate(tokens.tolist()) if w != eos]
        rows = math.ceil((1 + len(shown)) / args.columns)
        figure, axes = plt.subplots(
            rows, args.columns, figsize=(2.4 * args.columns, 3 * rows), squeeze=False
        )
        axes = axes.flatten()
        for axis in axes:
            axis.axis("off")
        axes[0].imshow(image)
        axes[0].set_title(image_names[item], fontsize=9)
        grid = math.isqrt(num_image_tokens - 1)
        for axis, (t, word) in zip(axes[1:], shown):
            heat = weights[t, 1:].view(grid, grid)
            axis.imshow(image)
            axis.imshow(
                heat / heat.max(),
                cmap="jet",
                alpha=0.45,
                extent=(0, image.size[0], image.size[1], 0),
                interpolation="bilinear",
            )
            title = html.unescape(word)
            if not is_dca:
                title += " (image {:.0%})".format(weights[t].sum())
            axis.set_title(title, fontsize=9)
        layer = "all" if args.layer is None else args.layer
        head = "all" if args.head is None else args.head
        figure.suptitle(
            "#{} {}\n→ {}  [layer {}, head {}]".format(
                item, html.unescape(source), html.unescape(output), layer, head
            ),
            fontsize=10,
        )
        figure.tight_layout()
        path = args.output_dir / "item{}_{}_layer-{}_head-{}.png".format(item, args.target, layer, head)
        figure.savefig(path, dpi=110)
        plt.close(figure)
        print("saved", path)


if __name__ == "__main__":
    main()
