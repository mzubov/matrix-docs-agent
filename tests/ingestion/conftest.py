"""Shared fixtures for the ingestion tests.

``cs_api_html`` is a small hand-written page that mirrors the real ``spec.matrix.org``
structure — ``main div.td-content`` with a prose heading tree plus two
``section.rendered-data`` blocks (one endpoint with a ``basic-info`` table and a
fenced-code example, one event). Reused by the extract / normalize / chunk tests.
"""

from __future__ import annotations

import hashlib

import pytest
from langchain_core.embeddings import Embeddings


class FakeEmbeddings(Embeddings):
    """Deterministic, offline embeddings for tests.

    Produces a fixed-dimension vector from a hash of the text — no Ollama required,
    stable across runs, and just varied enough for nearest-neighbour queries.
    """

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[i % len(digest)] / 255.0 for i in range(self.dim)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture
def fake_embeddings() -> FakeEmbeddings:
    return FakeEmbeddings()


_CS_API_HTML = """
<html><body>
<nav>table of contents — boilerplate</nav>
<main class="col-12">
  <nav>in-page toc — boilerplate</nav>
  <div class="td-content">
    <h1>Client-Server API</h1>
    <p>Intro paragraph for the whole page.</p>

    <h2 id="api-standards">API Standards</h2>
    <h3 id="server-discovery">Server Discovery</h3>
    <p>Homeservers publish discovery information.</p>

    <section class="rendered-data">
      <details>
        <summary><h1 id="getwell-knownmatrixclient">GET /.well-known/matrix/client</h1></summary>
        <hr/>
        <p>Gets discovery information about the domain.</p>
        <table class="basic-info"><tbody>
          <tr><th>Rate-limited:</th><td>No</td></tr>
          <tr><th>Requires authentication:</th><td>No</td></tr>
        </tbody></table>
        <h2>Responses</h2>
        <div class="highlight"><pre><code>{"m.homeserver": {"base_url": "https://matrix.example.com"}}</code></pre></div>
      </details>
    </section>

    <h2 id="events">Events</h2>
    <p>Rooms contain events.</p>

    <section class="rendered-data">
      <details>
        <summary><h1 id="mroommessage">m.room.message</h1></summary>
        <p>This event is used when sending messages in a room.</p>
        <table class="object-table"><tbody>
          <tr><th>Name</th><th>Type</th></tr>
          <tr><td><code>body</code></td><td><code>string</code></td></tr>
        </tbody></table>
      </details>
    </section>
  </div>
</main>
</body></html>
"""


@pytest.fixture
def cs_api_html() -> str:
    """A small Client-Server-API-shaped HTML page."""
    return _CS_API_HTML
