# # experiment_code/test_semantic_metrics.py

# import numpy as np
# import os
# import sys

# sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# from semantic_metrics import (
#     compute_semantic_entropy,
#     compute_semantic_density
# )


# def test_semantic_entropy_basic():
#     """
#     For logits [2.0, 1.0, 0.0], verify entropy is positive
#     and verify entropy decreases if one class becomes more dominant.
#     """
#     logits1 = np.array([2.0, 1.0, 0.0])
#     logits2 = np.array([5.0, 1.0, 0.0])  # more peaked distribution

#     H1 = compute_semantic_entropy(logits1)
#     H2 = compute_semantic_entropy(logits2)

#     assert H1 > 0
#     assert H2 < H1, "Entropy should decrease when distribution becomes more peaked"


# def test_semantic_entropy_uniform():
#     """
#     Uniform logits should produce maximum entropy.
#     """
#     logits = np.array([0.0, 0.0, 0.0, 0.0])
#     H = compute_semantic_entropy(logits)
#     # The actual value should be ln(4)
#     assert np.isclose(H, np.log(4), atol=1e-3)


# def test_semantic_density_increases_with_similarity():
#     """
#     Test density behavior: identical vectors -> density ≈ 1
#     orthogonal vectors -> density ≈ 0
#     """
#     # identical vectors
#     emb_identical = np.array([[1, 0, 0], [1, 0, 0]])
#     d_identical = compute_semantic_density(emb_identical)
#     assert d_identical > 0.99

#     # orthogonal vectors
#     emb_ortho = np.array([
#         [1, 0, 0],
#         [0, 1, 0]
#     ])
#     d_ortho = compute_semantic_density(emb_ortho)
#     assert np.isclose(d_ortho, 0.0, atol=1e-3)


# def test_semantic_density_three_vectors():
#     """
#     Test with 3 vectors to confirm average pairwise cosine computation.
#     """
#     vecs = np.array([
#         [1, 0, 0],
#         [1, 0, 0],
#         [0, 1, 0]
#     ])
#     # Manually:
#     # sim(0,1) = 1
#     # sim(0,2) = 0
#     # sim(1,2) = 0
#     # avg = 1/3
#     expected = 1 / 3
#     d = compute_semantic_density(vecs)
#     assert np.isclose(d, expected, atol=1e-3)
