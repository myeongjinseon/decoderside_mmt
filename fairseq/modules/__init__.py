# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""isort:skip_file"""

import importlib

from fairseq import mmt_model

from .adaptive_softmax import AdaptiveSoftmax
from .fairseq_dropout import FairseqDropout
from .gelu import gelu, gelu_accurate
from .layer_drop import LayerDropModuleList
from .layer_norm import Fp32LayerNorm, LayerNorm
from .learned_positional_embedding import LearnedPositionalEmbedding
from .multihead_attention import MultiheadAttention
from .positional_embedding import PositionalEmbedding
from .sinusoidal_positional_embedding import SinusoidalPositionalEmbedding
from .selective_attention import SelectiveAttention

__all__ = [
    "AdaptiveSoftmax",
    "FairseqDropout",
    "Fp32LayerNorm",
    "gelu",
    "gelu_accurate",
    "LayerDropModuleList",
    "LayerNorm",
    "LearnedPositionalEmbedding",
    "MultiheadAttention",
    "PositionalEmbedding",
    "SelectiveAttention",
    "SinusoidalPositionalEmbedding",
]

if mmt_model.layer_file is not None:
    _layers = importlib.import_module("fairseq.modules." + mmt_model.layer_file)
    TransformerDecoderLayer = _layers.TransformerDecoderLayer
    TransformerEncoderLayer = _layers.TransformerEncoderLayer
    __all__ += ["TransformerDecoderLayer", "TransformerEncoderLayer"]
