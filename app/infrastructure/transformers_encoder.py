"""The cross-encoder on torch/transformers. The only module of the service that imports them."""

from collections.abc import Sequence

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class TransformersCrossEncoder:
    """Reads the query and each text together and returns the relevance logit the model gives the pair."""

    def __init__(
        self,
        model_name: str,
        revision: str | None,
        batch_size: int,
        max_tokens: int,
        torch_threads: int = 0,
    ):
        if torch_threads:
            torch.set_num_threads(torch_threads)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_name, revision=revision)
        self._model.eval()
        if self._model.config.num_labels != 1:
            raise ValueError("a cross-encoder with a single relevance output is required")
        self._batch_size = batch_size
        self._max_tokens = max_tokens
        self._model_id = f"{model_name}@{revision}" if revision else model_name

    @property
    def model_id(self) -> str:
        return self._model_id

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        # Shortest first: a batch is padded to its longest text, so one long fragment among short ones would make the
        # whole batch pay for it. The scores are put back in the order the texts came in.
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        scores = [0.0] * len(texts)
        with torch.inference_mode():
            for start in range(0, len(order), self._batch_size):
                indexes = order[start : start + self._batch_size]
                batch = [texts[index] for index in indexes]
                # longest_first: whichever of the two is longer is cut, so a long query never makes the call fail.
                inputs = self._tokenizer(
                    [query] * len(batch),
                    batch,
                    truncation="longest_first",
                    max_length=self._max_tokens,
                    padding=True,
                    return_tensors="pt",
                )
                logits = self._model(**inputs).logits.reshape(-1)
                for index, value in zip(indexes, logits.tolist(), strict=True):
                    scores[index] = float(value)
        return scores
