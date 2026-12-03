# 4. Real recordings, a held-out speaker, run once

## Context
Public speech corpora (LibriSpeech on Hugging Face and openslr.org) were not reachable from the build environment. The Free Spoken Digit Dataset is on GitHub: 3,000 recordings by 6 speakers.

## Decision
Build digit-string utterances (3 to 7 digits, pauses, background noise, speed perturbation for training) from FSDD. Train on five speakers' training takes; develop on their test takes; hold out the sixth speaker and run it once.

## Consequences
Six speakers is very few. Error rates on an unseen speaker say more about the data than about the architecture; the lab's claims are about decoding speed and exactness.

## Disclosure
Before the formal held-out run, the multi-head model was checked once on 120 utterances from the held-out speaker (a different seed from the held-out run) to confirm training had worked. The check informed no change. Later, on development results alone, three things changed: the loss was rewritten so two DDP ranks add up to one process; dropout masks were seeded per step so a resumed run is bit-identical; and the KV-cache gate moved (ADR 0005). Both models were retrained after these changes, so the model checked then is not the model that ran on the held-out speaker.
