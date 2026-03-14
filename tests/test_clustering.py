import numpy as np

from src.clustering import cluster_embeddings


def test_small_dataset_trivial_clustering():
    embeddings = np.random.rand(3, 5)
    labels, meta = cluster_embeddings(embeddings)
    assert len(labels) == 3
    assert meta.get("method") == "trivial"
