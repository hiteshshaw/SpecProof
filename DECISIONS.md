# Architecture & Engineering Decisions Log (`DECISIONS.md`)

Every non-obvious engineering decision, rationale, and rejected alternative is recorded here.

---

## D-001: Repository root as package root
- **Decision:** Place `pyproject.toml`, `src/specproof/`, `data/`, `eval/`, `tests/`, and `docs/` directly at the workspace root (`d:\Track3`).
- **Why:** Allows `git clone ... && make setup && make demo` to run cleanly from the root without nested subdirectories.
- **Rejected:** Nesting everything under a `specproof/` subfolder inside the repo root, which creates awkward path duplication (`repo/specproof/src/specproof`).

## D-002: Direct `httpx` OpenAI-compatible client over `openai` SDK
- **Decision:** Use `httpx` directly against OpenAI-compatible `/chat/completions` endpoints across all providers (`gemini`, `groq`, `openrouter`, `nvidia`, `cerebras`, `mistral`, `github`, `local`), plus an in-process `mock` provider for deterministic offline testing.
- **Why:** Lighter dependency footprint, full control over per-provider timeouts, 429 Retry-After headers, JSON-schema vs `json_object` fallback, token usage extraction, and zero SDK version drift across providers.
- **Rejected:** Mixing provider-specific SDKs (`google-genai`, `groq`, `openai`), which complicates failover and uniform telemetry.

## D-003: Cross-platform CLI/Makefile support on Windows + Linux
- **Decision:** Keep the `Makefile` (`make setup`, `make demo`, `make eval`, `make test`, `make mcp`) as specified, and mirror `demo` as a first-class subcommand (`specproof demo`) so Windows environments without GNU `make` can run the exact same pipeline with `python -m specproof.cli demo`.
- **Why:** Target judges may run Linux/macOS (`make`) or Windows PowerShell (`python -m specproof.cli ...`).
- **Rejected:** Relying solely on bash scripts or GNU Make macros.

## D-004: Embedding fallback if offline / model unavailable
- **Decision:** Default to `BAAI/bge-small-en-v1.5` via `sentence-transformers` for dense retrieval, with an automatic graceful fallback to TF-IDF / character-ngram dense cosine vectors (via `scikit-learn`) if the HuggingFace model cannot be downloaded (e.g., offline sandbox) — always recording which retriever ran in telemetry/warnings.
- **Why:** Guarantees `specproof` never crashes in offline or restricted test environments while using real dense embeddings whenever available.
- **Rejected:** Hard-failing if HuggingFace Hub is unreachable.

## D-005: `pint` custom electrical & procurement unit definitions
- **Decision:** Initialize a dedicated `pint.UnitRegistry` with explicit aliases for electrical engineering and procurement terms (`kA`, `kV`, `kVA`, `MVA`, `BIL`, `wks`/`weeks`, `mos`/`months`, `degC`/`°C`, `in`/`inch`/`inches`).
- **Why:** Standard `pint` treats `kA` and `kV` natively as SI prefixes, while abbreviations like `wks`, `VDC`, `VAC`, `MVA` or `kcmil` need explicit handling to avoid silent parse failures.
- **Rejected:** Hand-rolled unit multiplication tables, which break on compound units or edge cases.

## D-006: Placeholder & editor-note isolation in Guide Specifications
- **Decision:** Public UFGS/VA guide specifications include `//---//` conditional blocks, asterisk-fenced `NOTE:` blocks, and unresolved `[option A][option B]` brackets. Our spec parser strips editor notes (logging count in warnings) and flags unresolved `[...]` placeholders on any requirement as `unresolved_placeholder` -> `needs_human_review`.
- **Why:** Converting guide-spec editor notes into mandatory requirements or guessing which bracketed option applies violates Trust Rule #1 and #8.
- **Rejected:** Silently stripping brackets or picking the first option.

