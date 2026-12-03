# AGENTS.md

A small transformer speech recogniser for spoken digit strings, and a lab that measures every inference optimisation for two things at once: speed, and whether the transcript stays exactly the same as the plain decoder's.

## Invariants

1. **The plain decoder is the reference.** `decode/search.py::greedy(use_cache=False)` with explicit attention defines the transcript. Every faster decoder (KV cache, fused attention, speculative decoding, batching) is judged against it, utterance by utterance.
2. **Speculative decoding verifies with the model's own argmax.** The CTC draft only proposes; the decoder accepts the longest agreeing prefix and continues greedily. It must never change a transcript.
3. **Real speech, honest splits.** Audio is the Free Spoken Digit Dataset at a pinned commit (`config/data.yml`), fetched, never vendored, its scripts never run. Training uses FSDD's training takes of five speakers; development uses their test takes; the sixth speaker is held out and runs once (`reports/heldout.lock`).
4. **Same luck everywhere.** Utterances are keyed by `(seed, split, index)`; training order and augmentation by `(seed, epoch, step, position)`, dropout masks by step, so a resumed run is bit-identical. Each data-parallel rank's loss is its share of the global-batch loss, so ranks add up to one process.
5. **Gates are config, fixed before held-out** (`config/serve.yml: gates`). A gate changed on development results gets an ADR (see 0005).
6. **Reports are generated** by `adl report`: `REPORT.md`, the README block between `<!-- results:start -->` and `<!-- results:end -->`, and `web/public/data/report.json`.
7. **Model checkpoints stay out of git** (`models/`); `adl train` rebuilds them from config, bit-identically on the same machine and thread count.

## Commands

```bash
pip install -e ".[dev]"
adl fetch                 # clone the dataset at the pinned commit
pytest -q
ruff check src tests && ruff format --check src tests && mypy src
adl train                 # MHA and GQA variants, about 15 minutes each on 2 CPU cores
adl run dev && adl report
adl run heldout           # once
cd web && npm ci && npm run dev
```

## Conventions

- Settings in `config/*.yml`. Python 3.12+, ruff line length 200, mypy clean.
- Timing runs on one CPU thread; numbers belong to the machine named in the report.
- Commits authored by Manoj Kumar Prakash.
