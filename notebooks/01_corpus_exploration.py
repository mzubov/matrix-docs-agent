# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Corpus exploration — Client-Server API
#
# Goal: understand how the rendered Matrix spec is organized and how it splits into the
# **smallest natural pieces** that will later become retrieval chunks. We work on the
# first and largest page — the Client-Server API — and drive the real parser in
# `ingestion.html_extract` rather than reimplementing it.
#
# Run `uv run jupytext --sync notebooks/01_corpus_exploration.py` to (re)generate the
# paired `.ipynb`, then open it in Jupyter.

# %%
import yaml
import requests
from pathlib import Path
from collections import Counter
from bs4 import BeautifulSoup
from markdownify import markdownify
from langchain_text_splitters import RecursiveCharacterTextSplitter

# %%
MANIFEST_PATH = Path("../data/sources.yaml")

# %% [markdown]
# ## Get the page data from manifest

# %%
manifest_yaml = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))

# %%
ref = manifest_yaml["spec"]["git_ref"]
first_page = manifest_yaml["pages"][1]
page_path = first_page["path"]
filename = first_page["path"].strip("/")
base_url = manifest_yaml["spec"]["base_url"]

# %% [markdown]
# ## Get the raw page

# %%
HTML_PATH = Path(f"../data/raw/matrix-spec-{ref}/{filename}.html")
page_url = f"{base_url}/{page_path}"

# %%
page_url

# %%
response = requests.get(page_url)
assert response.status_code == 200
page_html = response.content
page_bytes = HTML_PATH.write_bytes(page_html)
print(f"{page_bytes / 1_000_000} MB")

# %% [markdown]
# ## Investigate content

# %%
soup = BeautifulSoup(page_html, "lxml")

# %%
content = soup.select("main div.td-content")
print(len(content))

Counter(c.name for c in content[0].find_all(recursive=False) if c.name)

# %%
sections = content[0].select("section")
print(len(sections))
sections = content[0].select("section.rendered-data")
print(len(sections))
# print(sections[0]) - endpoint description

# %% [markdown]
# ### Check if there is a particular order in blocks or not

# %%
HEADINGS = [f"h{i}" for i in range(1, 7)]

text_blocks = 0
text_in_block = True
endpoint_found = False
endpoint = None


def endpoint_title(tag) -> str:
    return tag.find("summary").find("h1").get_text(" ", strip=True)


for c in content[0].find_all(recursive=False):
    if not c.name:
        continue
    if c.name in HEADINGS:
        endpoint_found = False
        endpoint = None
        if not text_in_block:
            print("nested block without intro")
        text_in_block = False
    else:
        if c.name == "section" and "rendered-data" in c["class"]:
            endpoint_found = True
            endpoint = c
            if not text_in_block:
                c.select("summary h1 span")
                print("endpoint description right after heading: ", endpoint_title(endpoint))
        else:
            if endpoint_found:
                print("text block at the end after endpoints: ", endpoint_title(endpoint))
        text_in_block = True

# %% [markdown]
# ### How endpoint is structured

# %%
endpoint = content[0].select("section")[113]  # some event

title = endpoint.find("summary").find("h1").get_text(" ", strip=True)
print(title)
body = endpoint.find("details").find_all(recursive=False)
endpoint_html = "".join(str(t) for t in body)
print(markdownify(endpoint_html, heading_style="ATX"))

# %%
endpoint = content[0].select("section")[123]  # some edpoint

title = endpoint.find("summary").find("h1").get_text(" ", strip=True)
print(title)
body = endpoint.find("details").find_all(recursive=False)
endpoint_html = "".join(str(t) for t in body)
print(markdownify(endpoint_html, heading_style="ATX"))

# %% [markdown]
# ## Extract data

# %%
sections = []
current_text = ""
current_title = ""

for child in content[0].find_all(recursive=False):
    if not child.name:
        continue
    if child.name in HEADINGS:
        if current_text:
            sections.append((current_title, markdownify(current_text, heading_style="ATX")))
        current_text = ""
        current_title = child.get_text(" ", strip=True)
    elif child.name == "section":
        if current_text:
            sections.append((current_title, markdownify(current_text, heading_style="ATX")))
        current_text = ""
        body = child.find("details").find_all(recursive=False)
        endpoint_html = "".join(str(t) for t in body)
        sections.append((current_title, markdownify(endpoint_html, heading_style="ATX")))
    else:
        current_text = current_text + str(child)

# %%
print(len(sections))

# %% [markdown]
# ### Check length distribution

# %%
by_len = sorted(len(s[1]) for s in sections)
print(f"min - {by_len[0]}")
print(f"max - {by_len[-1]}")
print(f"p90 - {by_len[int(len(by_len) * 0.9)]}")
print(f"p50 - {by_len[int(len(by_len) * 0.5)]}")

import statistics

print(f"p50 - {int(statistics.median(by_len))}")

# %% [markdown]
# ### Try chunking

# %%
SEPARATORS = ["\n\n", "\n", " ", ""]
splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300, separators=SEPARATORS)

# %%
chunks = []
for s in sections:
    if len(s[1]) <= 2000:
        chunks.append(s[1])
    else:
        chunks += splitter.split_text(s[1])

# %%
print(len(chunks))

# %%
sorted_chunks = sorted(chunks, key=lambda c: len(c))

# %%
for i in range(10):
    print(sorted_chunks[i])

# %%
