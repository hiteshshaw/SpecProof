# Synthetic Test Fixtures (`data/synthetic/README.md`)

Every synthetic bid, submittal, or modified specification in `data/synthetic/` is **clearly labeled `SYNTHETIC TEST FIXTURE`** inside the document header/watermark and uses **clearly fictional vendor names and model codes** (e.g., `Northwind Switchgear Co. (SYNTHETIC)`, `ArcGuard Power Systems (SYNTHETIC)`, `Meridian Electrical Mfg. (SYNTHETIC)`).

## Purpose
Synthetic fixtures are constructed solely to exercise specific, verifiable procurement and compliance traps (Section 7.3) without fabricating real-world manufacturer claims or using confidential bid data.

## Generation
All synthetic PDFs/DOCX fixtures are generated deterministically by `data/synthetic/generate_fixtures.py` with documented trap IDs mapped in `eval/cases/`.

