import numpy as np

from clap_repro.retrieval_eval import compute_similarity, evaluate_audio_to_text, evaluate_text_to_audio


def test_retrieval_metrics_perfect_match():
    audio_embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    text_embeddings = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])

    similarity = compute_similarity(audio_embeddings, text_embeddings)

    text_to_audio = evaluate_text_to_audio(similarity, [0, 0, 1, 1])
    audio_to_text = evaluate_audio_to_text(similarity, [[0, 1], [2, 3]])

    assert text_to_audio["R@1"] == 1.0
    assert audio_to_text["R@1"] == 1.0
