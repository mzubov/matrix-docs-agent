"""Skeleton smoke test: the agent package imports cleanly."""

import matrix_docs_agent


def test_package_importable() -> None:
    assert matrix_docs_agent.__name__ == "matrix_docs_agent"
