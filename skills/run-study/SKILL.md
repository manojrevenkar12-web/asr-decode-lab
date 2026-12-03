---
name: run-study
description: Train, measure every decoder and the server, regenerate the reports.
---

1. `adl fetch`, then `pytest -q`.
2. `adl train` if `models/` has no checkpoint for the current config (the file name carries a config hash).
3. `adl run dev`, then `adl report`. Read the gate table first: every optimisation must keep 100% of transcripts and be faster than the step before.
4. Never run `adl run heldout` to check a change.
