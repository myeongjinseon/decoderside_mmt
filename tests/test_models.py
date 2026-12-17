"""Forward and backward passes of every model on synthetic data (CPU, no datasets needed).

One process can load only one model (see fairseq/mmt_model.py), so every model is
checked in a process of its own: ``MMT_MODEL=dca python tests/test_models.py``.
"""

import os
import subprocess
import sys
import unittest
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCH = "image_multimodal_transformer_SA_top"
PATCHES, IMAGE_DIM = 577, 768


def check(name):
    import torch
    from fairseq import registry
    from fairseq.data import Dictionary
    from fairseq.models import ARCH_CONFIG_REGISTRY, ARCH_MODEL_REGISTRY

    dictionary = Dictionary()
    for i in range(20):
        dictionary.add_symbol("word{}".format(i))
    args = Namespace(
        arch=ARCH, image_feat_dim=[IMAGE_DIM], mask_name=None, share_all_embeddings=True, dropout=0.3
    )
    registry.set_defaults(args, ARCH_MODEL_REGISTRY[ARCH])
    ARCH_CONFIG_REGISTRY[ARCH](args)
    torch.manual_seed(1)
    task = Namespace(source_dictionary=dictionary, target_dictionary=dictionary)
    model = ARCH_MODEL_REGISTRY[ARCH].build_model(args, task).eval()

    src = torch.randint(4, len(dictionary), (2, 7))
    src[1, :3] = dictionary.pad()  # left-padded, as in training
    inputs = {
        "src_tokens": src,
        "src_lengths": torch.tensor([7, 4]),
        "prev_output_tokens": torch.randint(4, len(dictionary), (2, 5)),
        "imgs_list": [torch.randn(2, PATCHES, IMAGE_DIM)],
        "img_masks_list": [None],
    }
    logits = model(**inputs)[0]
    assert tuple(logits.shape) == (2, 5, len(dictionary))

    # the image must reach the output, and only the image of the same sentence
    changed = dict(inputs, imgs_list=[inputs["imgs_list"][0].clone()])
    changed["imgs_list"][0][0] += 1
    other = model(**changed)[0]
    assert (logits[0] - other[0]).abs().max() > 1e-4
    assert (logits[1] - other[1]).abs().max() < 1e-4

    logits.sum().backward()
    layer = model.decoder.layers[0]
    cross_norm = layer.encoder_attn_layer_norm.weight.grad
    if name == "dca":
        assert cross_norm is None  # the fused output goes through self_attn_layer_norm
        assert not hasattr(layer, "image_attn_layer_norm")
    elif name == "dca_double":  # one LayerNorm for each branch
        assert not torch.equal(cross_norm, layer.image_attn_layer_norm.weight.grad)
    else:
        assert not hasattr(layer, "image_encoder_attn")
        assert (model.encoder.segment_embedding.weight.grad is None) == (name == "jca_noseg")


class TestModels(unittest.TestCase):
    def run_model(self, name):
        env = dict(os.environ, MMT_MODEL=name, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="")
        return subprocess.run(
            [sys.executable, __file__], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
        )

    def test_models(self):
        for name in ("dca", "dca_double", "jca", "jca_noseg"):
            with self.subTest(model=name):
                result = self.run_model(name)
                self.assertEqual(result.returncode, 0, result.stdout)

    def test_unknown_model(self):
        result = self.run_model("rnn")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MMT_MODEL must be one of", result.stdout)


if __name__ == "__main__":
    check(os.environ["MMT_MODEL"])
