"""Skeleton smoke test: the UI package imports cleanly."""

import matrix_docs_ui


def test_package_importable() -> None:
    assert matrix_docs_ui.__name__ == "matrix_docs_ui"
