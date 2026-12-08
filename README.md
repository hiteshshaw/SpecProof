# SpecProof

**Simple, verifiable spec checking and bid comparison for electrical equipment procurement (built for Kaya Amber over CLI and MCP).**

Instead of letting an AI guess or silently miss risks, SpecProof checks supplier PDFs against project specs using **real page quotes**, **Python unit math**, and a **`needs_human_review` safety stop** whenever evidence is missing or unclear.

### What an Output Looks Like
```text
Decision: recommend_with_conditions (conf=0.80)
Rule: Leading award-ready bid B3 passed all blocking checks (float=41d, valid quote, verified price).

Rank | Bid | Vendor                  | Base     | Adjusted | Float | Blockers
1    | B3  | MERIDIAN ELECTRICAL MFG.| $445,000 | $451,000 |  41d  | None (award_ready=true)
2    | B2  | ARCGUARD POWER SYSTEMS  | $435,000 | $435,000 | -45d  | Late delivery (-45 days float)
3    | B1  | Northwind Switchgear Co.| $420,000 | $459,000 |  55d  | 4 spec deviations; expired quote
```

---

## Quick Start

Requires **Python 3.11+** and one free-tier LLM API key (`NVIDIA_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, or `OPENROUTER_API_KEY`).

```bash
cp .env.example .env            # Add at least one API key
make setup                      # Install packages (~8-10 min first time) + embedding model
make demo                       # Run quick smoke demo (~1-2 min, no leveling)
```

**On Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env      # Add your API key inside .env
python -m specproof.cli demo     # Quick demo (add --full for full 3-bid leveling, ~12 min)
```

**No API key yet?**
- Running `specproof demo` without a key prints setup instructions and exits cleanly with code `2`.
- Run offline unit tests anytime with `python -m pytest -q`.
- Run an offline mock demo with `LLM_PROVIDERS=mock python -m specproof.cli demo --quick`.

### Live Web App (`examples/web_demo.py`)

Run the browser UI (landing overview, held-out benchmark charts, PDF upload compliance & multi-bid leveling):

```bash
pip install -e ".[web]"
python examples/web_demo.py --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` (supports `.env` keys or offline **Mock** mode).

---

## Common Commands

```bash
# 1. Split a spec into individual conditions
python -m specproof.cli requirements data/synthetic/demo_spec_mv_switchgear.pdf --out out/reqs.json

# 2. Check one supplier bid against a spec
python -m specproof.cli comply data/synthetic/demo_spec_mv_switchgear.pdf data/synthetic/bid_northwind_synthetic.pdf --out out/comply_northwind --pin-provider nvidia

# 3. Compare multiple bids (price + scope allowances + schedule float)
python -m specproof.cli level data/synthetic/demo_spec_mv_switchgear.pdf data/synthetic/bid_northwind_synthetic.pdf data/synthetic/bid_arcguard_synthetic.pdf data/synthetic/bid_meridian_synthetic.pdf --need-by 2027-07-01 --assumed-award 2027-01-15 --approval-days 30 --allowance commissioning_startup=25000 --allowance delivery_freight=8000 --allowance offloading_setting=6000 --out out/level_dev_scenario2 --pin-provider nvidia
```

---

## How SpecProof Works

1. **Break down the spec:** Turns long specification paragraphs into single, testable conditions (and logs skipped/duplicate text so nothing vanishes silently).
2. **Search the supplier PDF:** Uses hybrid keyword + semantic search (`top-5` chunks) plus a full-document scan before calling anything `missing`.
3. **Double-check in Python:**
   - Every `complies` or `deviates` answer must carry a **verbatim quote** verified against the PDF page text.
   - Units and numbers (`A` vs `kA`, `weeks` vs `days`) are converted and compared in Python (`pint`), not by the LLM.
   - Partial matches, brand swaps, low-quality scans, or conflicting numbers trigger `needs_human_review`.
4. **Compare all bids fairly:** Adds user-supplied scope allowances to base prices, calculates delivery dates including submittal approval time, and picks `recommend_award`, `recommend_with_conditions`, or `no_recommendation_human_review`.

---

## Using SpecProof over MCP

Start the MCP server over `stdio` or `streamable-http`:

```bash
python -m specproof.mcp_server --transport stdio
```

- **Quick tools:** `health`, `list_requirements`, `explain_finding`
- **Background jobs (recommended for full PDFs to avoid 60s timeouts):** `start_compliance` or `start_leveling` -> poll `get_job_status` -> fetch `get_job_result`
- **Small smoke checks only:** `check_spec_compliance`, `level_bids`

---

## Held-Out Test Results (`test_real`, `N = 41` Verified Conditions)

Evaluated on a real 64-page catalog (`data/test_real/siemens_gm_sg.pdf`) against a public spec (`uh_26_13_13_instantiated.pdf`) using `nvidia/nemotron-3-ultra-550b-a55b` (`196` calls, `0` HTTP `429` errors, `$0.00` actual spend / `$0.2564` paid-equivalent). Run command: `python -m specproof.cli eval --split test_real --pin-provider nvidia`.

| System | Exact Correct | Acceptable Abstain | Unsafe Wrong | Answered Exact Acc. | Macro-F1 | Citation Validity | Hallucinated Evidence | Brier / 5-bin ECE |
|---|---|---|---|---|---|---|---|---|
| **Majority-Class** (`missing`) | `68.29%` (`28/41`) | `0.00%` (`0`) | `26.83%` (`11`) | `68.29%` | `0.2705` | `100.0%` | `0.00%` | `0.3171` / `0.3171` |
| **Plain-LLM** | `73.17%` (`30/41`) | `0.00%` (`0`) | `19.51%` (`8`) | `73.17%` | `0.4103` | `100.0%` | `0.00%` | `0.2437` / `0.2227` |
| **Naive-RAG** | `65.85%` (`27/41`) | `2.44%` (`1`) | `21.95%` (`9`) | `67.50%` | `0.3522` | `100.0%` | `0.00%` | `0.2989` / `0.2854` |
| **SpecProof (Frozen)** | `39.02%` (`16/41`) | `24.39%` (`10`) | **`4.88%` (`2`)** | **`82.35%`** | `0.3416` | `100.0%` | `0.00%` | `0.4677` / `0.5238` |

**Plain summary of what these numbers mean:**
- **Lowest exact accuracy:** SpecProof gets `39.02%` (`16/41`) exact matches, lower than all three baselines (`65.85%–73.17%`).
- **High abstention:** SpecProof abstains (`needs_human_review`) on `58.54%` (`24/41` total: `2` exact `needs_human_review` + `22` non-exact abstentions — `10` acceptable under the labels and `12` over-cautious).
- **Lowest unsafe errors:** SpecProof makes the fewest confident dangerous mistakes (**`2 of 41`**, `4.88%`, vs `8–11` for baselines) and reaches `82.35%` exact accuracy on items it answers.
- **No held-out `deviates` cases:** `deviates` has `support=0` in `test_real` (`complies: 11`, `missing: 28`, `needs_human_review: 2`), so deviation detection is only measured on synthetic dev fixtures.
- **Dev fixtures are easier:** Synthetic dev cases score `7/7` exact matches with `0` unsafe errors (`out/retrieval_exp/experiment_summary.json`), whereas the real 64-page multi-voltage catalog triggers far more abstentions.
- **Full failure audit:** See [`eval/results/FAILURES.md`](eval/results/FAILURES.md) and charts in [`eval/results/`](eval/results/).

---

## Limits & Data

- **Data:** Only public reference PDFs (`data/SOURCES.md`) and generated fictional-vendor PDFs (`data/synthetic/`) are used; no private customer files exist in the repo.
- **What `missing` means:** It only means *not found in the supplied PDF* after search and full-text scan, not that the vendor cannot supply it.
- **Scans & multi-voltage catalogs:** Scanned pages without Tesseract OCR (`pip install -e ".[ocr]"`) and multi-voltage design guides (e.g., `5 kV` + `15 kV` in one PDF) are flagged as `needs_human_review` instead of guessing.
- **Models & settings:** Uses `nvidia,groq,gemini` failover by default (`SPECPROOF_ABSTAIN_THRESHOLD=0.65`, `SPECPROOF_TOP_K=5`, `SPECPROOF_MAX_CONCURRENCY=1`; config in `src/specproof/config.py`).

---

## Team

| Member | Role | Affiliation | Division |
|---|---|---|---|
| Hitesh Kumar Shaw | Team Lead | Chaibasa Engineering College | Student |
| Shravan Giri | Team Member | Chaibasa Engineering College | Student |
| Sachin Kumar | Team Member | Chaibasa Engineering College | Student |
| Priyanshu Pradhan | Team Member | Chaibasa Engineering College | Student |
