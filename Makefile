.PHONY: setup demo demo-full eval test mcp

PYTHON ?= python

setup:
	$(PYTHON) -m pip install -e ".[dev]"
	$(PYTHON) -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

demo:
	$(PYTHON) -m specproof.cli demo --quick

demo-full:
	$(PYTHON) -m specproof.cli demo --full

eval:
	$(PYTHON) -m specproof.cli eval --split test

test:
	$(PYTHON) -m pytest -q

mcp:
	$(PYTHON) -m specproof.mcp_server --transport stdio
