"""Extract frozen ViT features: all output tokens of the last layer, after the final
LayerNorm. For vit_base_patch16_384 that is 577 x 768 per image: the CLS token
followed by the 24 x 24 patches in row-major order.

The features of one split go to a single float32 .npy file, image i of the list in row i.
"""

import argparse
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform


def all_tokens(model, x):
    """VisionTransformer.forward_features of timm 0.4.12, but without dropping the patch
    tokens at the end (fairseq_mmt edits the installed timm for this)."""
    x = model.patch_embed(x)
    cls_token = model.cls_token.expand(x.shape[0], -1, -1)
    x = torch.cat((cls_token, x), dim=1)
    x = model.pos_drop(x + model.pos_embed)
    return model.norm(model.blocks(x))


def read_image_list(path):
    """One file name per line; the MSCOCO list appends '#<caption id>'."""
    with open(path) as f:
        return [line.split("#")[0].strip() for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--image-list", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help=".npy file to create")
    parser.add_argument("--model", default="vit_base_patch16_384", help="timm model name")
    args = parser.parse_args()

    images = [args.image_dir / name for name in read_image_list(args.image_list)]
    missing = [p for p in images if not p.exists()]
    if missing:
        raise SystemExit("error: {} images are missing, e.g. {}".format(len(missing), missing[0]))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(args.model, pretrained=True, num_classes=0).to(device).eval()
    # resize the short side to 384 (bicubic), center crop 384 x 384, mean = std = 0.5
    transform = create_transform(**resolve_data_config({}, model=model))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".part")
    features = None
    with torch.no_grad():
        for i, path in enumerate(images):
            x = transform(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            tokens = all_tokens(model, x)[0].cpu().numpy()
            if features is None:
                features = np.lib.format.open_memmap(
                    partial, mode="w+", dtype=np.float32, shape=(len(images), *tokens.shape)
                )
            features[i] = tokens
            if (i + 1) % 1000 == 0:
                print("{}/{}".format(i + 1, len(images)), flush=True)
    features.flush()
    partial.rename(args.output)  # the final name only ever holds a complete file
    print("saved", args.output, features.shape)


if __name__ == "__main__":
    main()
