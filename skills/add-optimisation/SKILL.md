---
name: add-optimisation
description: Add an inference optimisation and prove it changes nothing.
---

1. Implement it behind a flag in `decode/search.py` or `model/net.py`.
2. Add a row under `decoders:` in `config/serve.yml`.
3. Add a test in `tests/test_model.py` that the new path gives the plain decoder's transcripts on a random model.
4. Run the `run-study` skill. If transcripts change, the gate says so; the report keeps the row either way.
