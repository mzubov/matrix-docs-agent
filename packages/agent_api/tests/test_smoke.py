"""Skeleton smoke test: the shared API package imports cleanly."""

import matrix_agent_api


def test_package_importable() -> None:
    assert matrix_agent_api.__name__ == "matrix_agent_api"
