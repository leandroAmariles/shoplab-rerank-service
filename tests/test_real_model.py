"""Loads the real, pinned cross-encoder. Off by default: `RERANK_REAL_MODEL=1 uv run pytest -m real_model --no-cov`."""

import os
import time

import pytest

from app.core.config import Settings

pytestmark = [
    pytest.mark.real_model,
    pytest.mark.skipif(os.environ.get("RERANK_REAL_MODEL") != "1", reason="RERANK_REAL_MODEL=1 is not set"),
]

# Wording of the knowledge base (data/kb): the passage that answers must beat the ones that only share the topic.
CASES = [
    (
        "¿Cuánto tarda el reembolso a mi tarjeta?",
        "El reembolso a tarjeta de crédito se acredita entre 5 y 10 días hábiles después de aprobada la devolución.",
        "Los envíos a zonas remotas pueden tardar hasta 12 días hábiles en llegar a la dirección del cliente.",
    ),
    (
        "Mi boleto venció sin que lo pagara, ¿qué puedo hacer?",
        "Si el boleto vence sin pago, el pedido pasa a cancelado y puedes volver a hacerlo con otro método de pago.",
        "El pago con tarjeta de crédito puede dividirse en cuotas sin interés en compras de más de 100 reales.",
    ),
    (
        "¿Cómo borro mis datos personales?",
        "Puedes pedir borrar tus datos personales escribiendo al canal de privacidad; respondemos en 15 días hábiles.",
        "La garantía legal de los productos es de 90 días contados desde la fecha de recepción del pedido.",
    ),
]


@pytest.fixture(scope="module")
def encoder():
    from app.infrastructure.transformers_encoder import TransformersCrossEncoder

    settings = Settings()
    return TransformersCrossEncoder(
        settings.model_name, settings.model_revision, settings.batch_size, settings.max_tokens
    )


@pytest.mark.parametrize("query,answer,distractor", CASES)
def test_the_passage_that_answers_ranks_first(encoder, query, answer, distractor):
    answering, other = encoder.score(query, [answer, distractor])

    assert answering > other


def test_twenty_candidates_are_scored_in_one_call_within_the_chat_timeout(encoder):
    query, answer, distractor = CASES[0]
    texts = [answer] + [distractor + f" Variante {index}." for index in range(19)]

    began = time.perf_counter()
    scores = encoder.score(query, texts)
    elapsed = time.perf_counter() - began

    assert len(scores) == 20
    assert max(range(20), key=scores.__getitem__) == 0
    assert elapsed < 2.0
