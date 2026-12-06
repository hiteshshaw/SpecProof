# Public Data Sources (`data/SOURCES.md`)

All external public documents used in SpecProof are recorded below with URL, title, retrieval date, and license/terms note. No confidential or proprietary client data is used.

| File | Title | Source URL | Date Retrieved | License / Terms Note |
|---|---|---|---|---|
| `data/specs/txst_26_13_13.pdf` | Texas State University Construction Standard Section 26 13 13 — 15 kV Medium-Voltage Circuit Breaker Switchgear | https://docs.gato.txst.edu/141374/26_13_13%20-15KV%20Med-Volt-Circuit-Breaker-Switchgear.pdf | 2026-12-06 | Public university design/construction standard PDF. |
| `data/suppliers/eaton_vacclad_w_dg022001en.pdf` | Eaton VacClad-W 5–15 kV Metal-Clad Medium-Voltage Switchgear Design Guide (DG022001EN) | https://www.eaton.com/content/dam/eaton/products/design-guides---consultant-audience/eaton-vacclad-w-5-15kv-metal-clad-medium-voltage-switchgear-design-guide-dg022001en.pdf | 2026-12-06 | Public manufacturer consultant design guide PDF. |
| (reference only) | UFGS 26 13 13 — Metal-Clad Switchgear (structure reference for `demo_spec_mv_switchgear.pdf`) | https://www.wbdg.org/ffc/dod/unified-facilities-guide-specifications-ufgs/ufgs-26-13-13 | 2026-12-06 | U.S. DoD public domain guide spec. |
| `data/test_real/uh_26_13_13.pdf` | University of Houston Master Construction Specifications — Section 26 13 13 Medium Voltage Switchgear (held-out test spec) | https://www.uh.edu/facilities-services/departments/fpc/master-specs/26-13-13-medium-voltage-switchgear.pdf | 2026-12-06 | Public university master construction specification PDF. |
| `data/test_real/uh_26_13_13_instantiated.pdf` | Instantiated copy of `uh_26_13_13.pdf` with all 29 master-spec brackets/blanks/editor notes resolved for a typical 15 kV data center setup (without opening supplier PDF) | Derived locally from `data/test_real/uh_26_13_13.pdf` | 2026-12-06 | Deterministic PyMuPDF text-rebuild instantiation (choices & normalizations recorded below). |
| `data/test_real/siemens_gm_sg.pdf` | Siemens Selection & Application Guide: GM-SG and GM-SG-AR Metal-Clad Switchgear 5 kV–27 kV (`ANSI-MV-AIS-SGSA-EN.pdf`, held-out test supplier) | https://cache.industry.siemens.com/dl/files/935/109973935/att_1295080/v1/ANSI-MV-AIS-SGSA-EN.pdf | 2026-12-06 | Public manufacturer selection & application guide PDF. |

## Held-Out Test Spec Instantiation (`uh_26_13_13_instantiated.pdf`)

- **Method:** Extracted all 29 brackets, blanks, and editor notes from `data/test_real/uh_26_13_13.pdf` prior to opening or inspecting `siemens_gm_sg.pdf`. Resolved all options for a typical 15 kV indoor data-center switchgear installation and regenerated the 6-page PDF via PyMuPDF (`fitz`, Helvetica 9.2pt, preserving original page boundaries `26 13 13-1` through `26 13 13-6`, section numbering, and wording).
- **29 Resolved Choices:**
  1. Project name: `"SpecProof Held-out Test Project"`
  2. AE Project Number: `"TEST-001"`
  3. `1.2 A.` Power Company submittal sentence: deleted
  4. `1.3 A.9.` `[UL1670 ...]`: kept (brackets removed)
  5. `1.4 C.` `[VERIFY IF AVAILABLE]`: note deleted, requirement kept
  6. `1.4 D.` `[UL Labels: ... service entrance.]`: deleted
  7. `2.2 A.1.` Metering location: `"main bus"`
  8. `2.2 A.1.b.4)` `[A "waveform capture" function ...]`: kept (brackets removed)
  9. `2.2 A.1.f.` External contact monitoring: kept, chose `eight` digital contact inputs
  10–11. `2.2 A.1.g.` BCAS monitoring item + blank `[___]`: deleted entire item
  12. `2.2 A.2–5` & note `[2, 3, 4 and 5 not required with electronic metering device.]`: deleted items `2`–`5` and note (kept original `6. Watthour Meter` numbering)
  13. `2.2 C.` Interlocks: chose `electrical`
  14. `2.2 C.` `[Provide one key for locks.]`: deleted
  15. `2.2 C.` `[Use auxiliary contacts located on circuit breakers for interlock.]`: kept (brackets removed)
  16. `2.2 E.` `[Space Heaters: ...]`: deleted (indoor switchgear)
  17. `2.4` `[insert detailed listing ...]`: deleted editor note only
  18. `2.4 A.1.` Breaker voltage: `13,800 volt`
  19. `2.4 A.1.` Interrupter type: `vacuum`
  20. `2.4 A.1.` Breaker continuous current: `2000 amperes`
  21. `2.4 A.1.` Impulse rating: `95 kV BIL`
  22. `2.4 A.1.` Interrupting capacity: `750 MVA`
  23. `2.4 A.2.` Insulated bus continuous current: `2000 amperes`
  24. `2.4 A.3.` Relays: `"General Electric Type IFC, Westinghouse Type CO-9, or Basler solid state, or equal approved by the Engineer"` (missing closing bracket fixed, `"and Power Company"` dropped)
  25. `2.4 A.4.` Secondary CTs: `multi-ratio`, `rated current 2000:5 ratio`
  26–28. `2.4 A.16–18` (`voltage/current circuit monitor`, `ammeter transfer switch`, `ammeter`): deleted (electronic metering selected; kept original numbering for `19.`)
  29. `2.4 A.19.` `[One electronic metering device.]`: kept (brackets removed)
- **PDF Extraction Artifact Normalizations Applied:**
  - `þ` (`0xfe`, Symbol font glyph on p.3 `2.2 A.1.e.`) → `±` (`±1%`, `±2%`, `±0.5%`, `±4%`)
  - `(5 60 minutes)` (missing dash on p.3 `2.2 A.1.b.2)`) → `(5-60 minutes)`
  - `#14ÿAWG` (`0xff` glyph on p.4 `2.2 D.`) → `#14 AWG`
  - Non-breaking space `\xa0` (`0xa0`) → ASCII space `' '`; Unicode hyphen `‐` (`0x2010`) and smart quotes `“”` → ASCII `'-'` and `'\"'` for clean Helvetica font rendering
