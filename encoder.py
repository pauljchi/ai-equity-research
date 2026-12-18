from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_REVISION = "10dbd2f06a8baf40ad285b037edda610c1b9a57c"
MAX_TOKENS = 256
VECTOR_SIZE = 384


class TextEncoder:
    def __init__(self) -> None:
        self.tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        self.session = ort.InferenceSession(
            str(MODEL_DIR / "model.onnx"),
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Provide at least one text and leave out blank entries.")

        batch = self.tokenizer.encode_batch(texts)
        if len(batch[0].ids) > MAX_TOKENS:
            raise ValueError(f"Each text must fit within {MAX_TOKENS} tokens.")

        inputs = {
            "input_ids": np.array([item.ids for item in batch], dtype=np.int64),
            "attention_mask": np.array(
                [item.attention_mask for item in batch], dtype=np.int64
            ),
            "token_type_ids": np.array(
                [item.type_ids for item in batch], dtype=np.int64
            ),
        }

        token_vectors = self.session.run(["last_hidden_state"], inputs)[0]

        # Average the real token vectors and exclude padding.
        mask = inputs["attention_mask"][..., None].astype(np.float32)
        vectors = (token_vectors * mask).sum(axis=1) / mask.sum(axis=1)

        # Scale each vector to unit length for cosine similarity search.
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


if __name__ == "__main__":
    encoder = TextEncoder()
    vectors = encoder.encode([
        "Which foundries does NVIDIA use?",
        "NVIDIA uses external foundries to manufacture its chips.",
        "The restaurant serves breakfast until noon.",
    ])

    if vectors.shape != (3, VECTOR_SIZE):
        raise ValueError(f"Unexpected vector shape: {vectors.shape}")

    np.testing.assert_allclose(
        np.linalg.norm(vectors, axis=1), np.ones(3), atol=1e-6
    )

    related_score, unrelated_score = vectors[1:] @ vectors[0]
    if related_score <= unrelated_score:
        raise ValueError("The related passage should rank above the unrelated one.")

    print(f"Embedding shape: {vectors.shape}")
    print("Encoder check passed.")