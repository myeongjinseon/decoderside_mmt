"""The commands built by the shell scripts, with fake programs; nothing is trained or evaluated."""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAKE = '#!/bin/bash\necho "MMT_MODEL=$MMT_MODEL $(basename "$0") $*" >> "$COMMANDS"\n'


def run(script, **settings):
    """Run a copy of the script with other settings; return the commands it called."""
    text = (ROOT / "scripts" / script).read_text()
    for name, value in settings.items():
        text, n = re.subn(r"(?m)^{}=.*$".format(name), '{}="{}"'.format(name, value), text, count=1)
        assert n == 1, name
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for program in ("fairseq-train", "fairseq-generate", "fairseq-preprocess", "python3"):
            (tmp / program).write_text(FAKE)
            (tmp / program).chmod(0o755)
        (tmp / script).write_text(text)
        shutil.copytree(str(ROOT / "resources"), str(tmp / "resources"))
        env = dict(os.environ, PATH="{}:{}".format(tmp, os.environ["PATH"]), COMMANDS=str(tmp / "commands"))
        result = subprocess.run(
            ["bash", script], cwd=str(tmp), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
        )
        assert result.returncode == 0, result.stdout
        return (tmp / "commands").read_text()


class TestScripts(unittest.TestCase):
    def test_train(self):
        for settings, expected in [
            ({}, ["MMT_MODEL=dca ", "data-bin/multi30k.en-de ", "--weight-decay 0.1"]),
            ({"model": "dca_double"}, ["MMT_MODEL=dca_double ", "--weight-decay 0.1"]),
            ({"model": "jca"}, ["MMT_MODEL=jca ", "--weight-decay 0.0"]),
            ({"model": "jca_noseg"}, ["MMT_MODEL=jca_noseg ", "--weight-decay 0.0"]),
            (
                {"task": "multi30k-en2fr", "mask_data": "maskc", "seed": 3},
                ["data-bin/multi30k.en-fr.maskc ", "-s en -t fr", "maskc/seed3 ", "--seed 3"],
            ),
        ]:
            commands = run("train.sh", **settings)
            for text in expected:
                self.assertIn(text, commands)

    def test_unknown_task_stops_the_script(self):
        with self.assertRaises(AssertionError):
            run("train.sh", task="multi30k-de2en")

    def test_evaluation(self):
        for script, settings, expected in [
            ("test.sh", {"mask_data": "mask4"}, ["multi30k.en-de.mask4 ", "--gen-subset test2 ", "--splits test2016 test2017 mscoco"]),
            ("evaluate_commute.sh", {"model": "jca"}, ["MMT_MODEL=jca ", "commute.en-de/correct ", "commute.en-de/incorrect "]),
            ("test.sh", {"random_image_translation": 1}, ["--seed 3 ", "order_3/mscoco/image_order.txt --gen-subset test2 "]),
            (
                "test.sh",
                {"random_image_translation": 1, "model": "jca"},
                ["--image-order-file resources/image_order/mscoco.txt --gen-subset test2 "],
            ),
            ("visualize_attention.sh", {}, ["--items 16 52"]),
        ]:
            commands = run(script, **settings)
            for text in expected:
                self.assertIn(text, commands)

    def test_original_images_by_default(self):
        self.assertNotIn("--image-order-file", run("test.sh"))


if __name__ == "__main__":
    unittest.main()
