"""Which model files this process uses.

DCA and JCA were developed as two versions of the same two files, so their classes
and architectures have the same names and only one model can be loaded at a time.
The scripts select it with the environment variable MMT_MODEL.
"""

import os

# MMT_MODEL: (file in fairseq/models, file in fairseq/modules)
MODEL_FILES = {
    "dca": ("dca", "transformer_layer_dca"),
    "dca_double": ("dca", "transformer_layer_dca_double"),
    "jca": ("jca", "transformer_layer_jca"),
    "jca_noseg": ("jca_noseg", "transformer_layer_jca"),
}

name = os.environ.get("MMT_MODEL")
if name is None:  # enough for fairseq-preprocess
    model_file = layer_file = None
elif name in MODEL_FILES:
    model_file, layer_file = MODEL_FILES[name]
else:
    raise ValueError("MMT_MODEL must be one of {}, not {!r}".format(", ".join(MODEL_FILES), name))

# transformer_layer_dca*.py choose the fusion with this variable; the paper uses 0.5_sum
os.environ.setdefault("MODEL_VARIATION_ENV", "0.5_sum")
