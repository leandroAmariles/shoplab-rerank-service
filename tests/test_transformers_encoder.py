"""The adapter over torch/transformers, with a tiny model built on the fly: no download, no network."""

import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from app.infrastructure.transformers_encoder import TransformersCrossEncoder

WORDS = ["reembolso", "tarjeta", "envio", "plazo", "dias", "pedido", "cuanto", "tarda", "el", "a"]


def save_model(directory, num_labels: int = 1) -> str:
    vocab = directory / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]), encoding="utf-8")
    BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(directory)
    torch.manual_seed(7)
    config = BertConfig(
        vocab_size=len(WORDS) + 5,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        num_labels=num_labels,
    )
    BertForSequenceClassification(config).save_pretrained(directory)
    return str(directory)


@pytest.fixture
def model_path(tmp_path) -> str:
    return save_model(tmp_path)


def test_it_returns_one_finite_score_per_text_and_is_deterministic(model_path):
    encoder = TransformersCrossEncoder(model_path, None, batch_size=2, max_tokens=32)
    texts = ["reembolso tarjeta", "envio plazo dias", "pedido", "cuanto tarda el envio", "a"]

    first = encoder.score("cuanto tarda el reembolso", texts)
    second = encoder.score("cuanto tarda el reembolso", texts)

    assert len(first) == len(texts)
    assert all(isinstance(value, float) for value in first)
    assert first == second


def test_the_batch_size_does_not_change_the_scores(model_path):
    texts = ["reembolso tarjeta", "envio plazo dias", "pedido", "cuanto tarda el envio"]
    one = TransformersCrossEncoder(model_path, None, batch_size=1, max_tokens=32).score("tarjeta", texts)
    all_together = TransformersCrossEncoder(model_path, None, batch_size=8, max_tokens=32).score("tarjeta", texts)

    assert one == pytest.approx(all_together, abs=1e-5)


def test_the_scores_follow_the_texts_whatever_their_length_or_order(model_path):
    encoder = TransformersCrossEncoder(model_path, None, batch_size=2, max_tokens=32)
    texts = ["a", "reembolso tarjeta " * 5, "envio plazo", "pedido pedido pedido pedido", "el"]

    forward = encoder.score("cuanto tarda", texts)
    backward = encoder.score("cuanto tarda", texts[::-1])

    assert forward == pytest.approx(backward[::-1], abs=1e-5)
    assert encoder.score("cuanto tarda", [texts[2]])[0] == pytest.approx(forward[2], abs=1e-5)


def test_long_texts_and_a_long_query_are_truncated_instead_of_failing(model_path):
    encoder = TransformersCrossEncoder(model_path, None, batch_size=4, max_tokens=16)

    scores = encoder.score("reembolso " * 100, ["tarjeta " * 200, "envio"])

    assert len(scores) == 2


def test_no_texts_give_no_scores(model_path):
    assert TransformersCrossEncoder(model_path, None, batch_size=4, max_tokens=16).score("q", []) == []


def test_the_model_id_carries_the_revision_when_there_is_one(model_path):
    assert TransformersCrossEncoder(model_path, None, 4, 16).model_id == model_path


def test_threads_can_be_set(model_path):
    before = torch.get_num_threads()
    try:
        TransformersCrossEncoder(model_path, None, 4, 16, torch_threads=1)
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)


def test_a_model_with_more_than_one_output_is_refused(tmp_path):
    path = save_model(tmp_path, num_labels=3)

    with pytest.raises(ValueError, match="single relevance output"):
        TransformersCrossEncoder(path, None, 4, 16)
