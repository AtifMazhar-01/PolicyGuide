"""Local MiniLM inference, batched on CPU. No remote code or model downloads."""

from functools import lru_cache
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
import config


@lru_cache(maxsize=2)
def load(name):
    base = config.MODELS / name
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(base.with_suffix(".onnx")), options, providers=["CPUExecutionProvider"]
    )
    return session, base.with_suffix(".json").read_text(encoding="utf8")


def predict(rows, pair=False):
    session, spec = load("cross-encoder" if pair else "sentence-transformers")
    tokenizer = Tokenizer.from_str(spec)
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=512 if pair else 256)
    output = []
    for i in range(0, len(rows), 16):
        batch = tokenizer.encode_batch(rows[i : i + 16])
        ids, mask, types = [
            np.array([getattr(x, key) for x in batch], dtype=np.int64)
            for key in ("ids", "attention_mask", "type_ids")
        ]
        pred = session.run(
            None, dict(input_ids=ids, attention_mask=mask, token_type_ids=types)
        )[0]
        if pair:
            output.append(pred.reshape(-1))
        else:
            pooled = (pred * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            output.append(
                pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
            )
    return np.concatenate(output).astype("float32")
