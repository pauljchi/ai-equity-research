from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


# Resolve the model files relative to this script, so the encoder works
# from a different PowerShell folder and inside the Lambda image.
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_REVISION = "10dbd2f06a8baf40ad285b037edda610c1b9a57c"
MAX_TOKENS = 256
VECTOR_SIZE = 384


class TextEncoder:
    def __init__(self) -> None:
        # The tokenizer turns text into the integer IDs expected by MiniLM.
        # We check the length ourselves so oversized text fails visibly.
        self.tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        # Create the model session once per encoder instance. Both ingestion
        # and retrieval use the same model and preprocessing.
        self.session = ort.InferenceSession(
            str(MODEL_DIR / "model.onnx"),
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Provide at least one text and leave out blank entries.")

        # Padding makes every row in this batch the same length, so the
        # first row's length also tells us the size of the longest input.
        batch = self.tokenizer.encode_batch(texts)
        if len(batch[0].ids) > MAX_TOKENS:
            raise ValueError(f"Each text must fit within {MAX_TOKENS} tokens.")

        # ONNX expects three integer arrays. The attention mask tells the
        # model which positions are real tokens and which are padding.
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

        # The model returns one vector per token. Average the real tokens
        # to get one vector per input text.
        mask = inputs["attention_mask"][..., None].astype(np.float32)
        vectors = (token_vectors * mask).sum(axis=1) / mask.sum(axis=1)

        # With unit-length vectors, a dot product gives cosine similarity.
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


if __name__ == "__main__":
    # Running encoder.py directly checks the model files and verifies that
    # a related sentence scores higher than an unrelated sentence.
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