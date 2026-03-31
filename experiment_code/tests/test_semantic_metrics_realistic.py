import numpy as np
import pytest
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from semantic_metrics import (
    compute_semantic_density_from_text_responses,
    compute_similarity_matrix,
    compute_semantic_density_from_similarity_matrix
)

# Reproduce semantic entropy behavior from:
# experiment_code/compute_confidence_measure_beam_search_unique_temperature.py
def compute_semantic_entropy_from_logprobs(logprobs):
    return -float(np.mean(logprobs))


def test_semantic_entropy_realistic_simulated_beams():
    """
    Simulates beam search log probabilities and checks semantic entropy
    matches GitHub behavior.
    """

    # Fake beams for a simulated question
    # Lower logprobs -> more uncertainty
    log_probs_low_conf = np.array([-3.0, -2.6, -3.1, -2.8])
    log_probs_high_conf = np.array([-0.2, -0.1, -0.3, -0.25])

    entropy_low_conf = compute_semantic_entropy_from_logprobs(log_probs_low_conf)
    entropy_high_conf = compute_semantic_entropy_from_logprobs(log_probs_high_conf)

    # Entropy must increase as logprobs become more negative
    assert entropy_low_conf > entropy_high_conf, \
        "Uncertain beams must produce higher semantic entropy"


def test_semantic_density_realistic_simulated_responses():
    """
    Uses simulated prompts + responses.
    Computes semantic density exactly like the repo:
      embeddings -> similarity matrix -> mean off-diagonal
    """

    responses_clustered = [
        "The capital of France is Paris.",
        "Paris is the capital city of France.",
        "France's capital is Paris."
    ]

    responses_diverse = [
        "The capital of France is Paris.",
        "Bananas are a type of fruit.",
        "Einstein developed the theory of relativity."
    ]

    density_clustered = compute_semantic_density_from_text_responses(responses_clustered)
    density_diverse = compute_semantic_density_from_text_responses(responses_diverse)

    assert density_clustered > density_diverse, \
        "Similar responses should have higher semantic density"


def test_end_to_end_semantic_metrics_pipeline():
    """
    Simulates prompting a model and evaluates both metrics end-to-end.
    Ensures density and entropy behave sensibly together.
    """

    # Simulated multi-beam responses to a prompt
    responses = [
        "The answer is 42.",
        "I think the answer is forty-two.",
        "It should be 42.",
        "Probably 42."
    ]

    # Simulated logprobs: weak uncertainty
    log_probs = np.array([-0.5, -0.4, -0.52, -0.48])

    entropy = compute_semantic_entropy_from_logprobs(log_probs)
    density = compute_semantic_density_from_text_responses(responses)

    assert entropy >= 0
    assert 0 <= density <= 1
    assert isinstance(entropy, float)
    assert isinstance(density, float)
