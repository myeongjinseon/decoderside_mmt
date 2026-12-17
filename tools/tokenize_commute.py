"""Bring CoMMuTE text (stdin) into the form of the Multi30K training text (stdout):
Moses tokenization with escaped special characters, then lowercasing."""

import sys

from sacremoses import MosesTokenizer

tokenizer = MosesTokenizer(lang=sys.argv[1])
for line in sys.stdin:
    print(tokenizer.tokenize(line.strip(), escape=True, return_str=True).lower())
