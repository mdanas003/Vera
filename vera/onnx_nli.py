"""The NLI model as a quantised ONNX graph: no PyTorch, small enough for a web server."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import requests

from .models import Label

# Pinned so the live demo cannot change when the model repository does.
REPO = "cross-encoder/nli-deberta-v3-base"
REVISION = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"
FILES = {"model.onnx": "onnx/model_quint8_avx2.onnx", "tokenizer.json": "tokenizer.json"}


def download(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, remote in FILES.items():
        target = folder / name
        if target.exists():
            continue
        part = folder / f"{name}.{os.getpid()}.part"
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{remote}"
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(part, "wb") as file:
                for chunk in response.iter_content(1 << 20):
                    file.write(chunk)
        part.replace(target)  # a half-finished download is never used
    return folder


class OnnxNLI:
    LABELS = (Label.REFUTES, Label.SUPPORTS, Label.NOT_ENOUGH_INFO)

    def __init__(self, folder: Path | None = None, batch: int = 16):
        import onnxruntime
        from tokenizers import Tokenizer
        folder = download(folder or Path(tempfile.gettempdir()) / "vera-nli-base")
        self.name = f"{REPO} (ONNX, 8-bit)"
        self.batch = batch
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(512)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]") or 0,
                                      pad_token="[PAD]")
        self.session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[Label, float]]:
        out = []
        for start in range(0, len(pairs), self.batch):
            encoded = self.tokenizer.encode_batch(pairs[start:start + self.batch])
            feed = {
                "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
            }
            logits = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            out += [dict(zip(self.LABELS, map(float, row))) for row in probs]
        return out
