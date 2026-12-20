import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import BertTokenizerFast

FOLDER = Path("models/convo")
SHA256 = "a299b6726dbe7d7e082124e1260d1c7c94e8a2a3552712f66c141b25d4ba2fac"


def prepare(folder):
    weights = folder / "pytorch_model.bin"
    with weights.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == SHA256
    tokenizer = BertTokenizerFast(vocab_file=str(folder / "vocab.txt"), do_lower_case=False)
    tokenizer.backend_tokenizer.save(str(folder / "tokenizer.json"))

    original = torch.load(weights, map_location="cpu", weights_only=True)
    state = {}
    for key, tensor in original.items():
        if key.startswith("bert."):
            state[key.removeprefix("bert.")] = tensor.contiguous()
    save_file(state, str(folder / "model.safetensors"), metadata={"format": "pt"})


if __name__ == "__main__":
    prepare(FOLDER)
