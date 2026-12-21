"""Local cross-encoder for query/passage pairs. Only model assets are downloaded."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Lock

import numpy as np

REVISION = "280bcc27a84e0b898c251e06fddb25171bd9b101"
_lock = Lock()


@lru_cache(maxsize=1)
def load_model():
    from huggingface_hub import hf_hub_download
    from onnxruntime import InferenceSession, SessionOptions
    from tokenizers import Padding, Tokenizer, Truncation

    def asset(name):
        local = Path.home() / ".cache" / "docuquery" / REVISION / name
        if local.is_file():
            digest = (
                "48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c"
                if name == "tokenizer.json"
                else "dd98f3e67837d23210a6b7550c08cced4f61845b940ac45be3565840a10f3244"
            )
            if sha256(local.read_bytes()).hexdigest() != digest:
                raise ValueError("Incomplete reranker download")
            return str(local)
        return hf_hub_download(
            "Xenova/bge-reranker-base", name, revision=REVISION, token=False
        )

    tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
    tokenizer.truncation = Truncation(max_length=512)
    tokenizer.padding = Padding(pad_id=1, pad_token="<pad>")
    options = SessionOptions()
    options.intra_op_num_threads = 4
    session = InferenceSession(
        asset("onnx/model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return tokenizer.compile(), session


def score_pairs(query, texts):
    scores = []
    with _lock:
        tokenizer, session = load_model()
        for i in range(0, len(texts), 4):
            batch = tokenizer.encode_batch([(query, t) for t in texts[i : i + 4]])
            features = {
                "input_ids": "ids",
                "attention_mask": "attention_mask",
                "token_type_ids": "type_ids",
            }
            inputs = {
                x.name: np.asarray(
                    [getattr(row, features[x.name]) for row in batch], dtype=np.int64
                )
                for x in session.get_inputs()
            }
            scores.extend(session.run(None, inputs)[0].reshape(-1).tolist())
    return scores


def rerank(query, docs, limit=5):
    if len(docs) < 2:
        return docs
    scores = score_pairs(query, [d.page_content for d in docs])
    order = sorted(range(len(docs)), key=scores.__getitem__, reverse=True)
    return [docs[i] for i in order[:limit]]


if __name__ == "__main__":
    print(score_pairs("Which city?", ["The venue is in Madrid.", "Tickets are free."]))
