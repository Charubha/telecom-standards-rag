"""Unit tests for Weaviate backend configuration and URL normalization."""

import pytest

from app.vector_store import WeaviateVectorStore, normalize_weaviate_url


def test_normalize_weaviate_url_adds_https_and_strips_slash():
    assert (
        normalize_weaviate_url("ca6p35o3qrjfnre7s5depvu7lci.c0.eu-central-1.aws.weaviate.cloud/")
        == "https://ca6p35o3qrjfnre7s5depvu7lci.c0.eu-central-1.aws.weaviate.cloud"
    )
    assert (
        normalize_weaviate_url("https://example.weaviate.cloud/")
        == "https://example.weaviate.cloud"
    )
    assert normalize_weaviate_url("") == ""


def test_weaviate_store_validates_required_credentials():
    with pytest.raises(ValueError, match="WEAVIATE_URL"):
        WeaviateVectorStore(cluster_url="", api_key="key")
    with pytest.raises(ValueError, match="WEAVIATE_API_KEY"):
        WeaviateVectorStore(cluster_url="example.weaviate.cloud", api_key="   ")
