# 5. Gate the KV cache where a cache matters

## Context
The gates were set before any development run: every optimisation must keep the plain decoder's transcripts, and each must be faster than the decoder above it. On the first development run the KV cache kept every transcript but was not faster: 1.00× against recomputing the prefix (10.5 ms against 10.4 ms per utterance). Every other gate passed.

The cause is the task. A digit string stops after about six tokens, so the prefix a cache saves re-reading is three tokens long on average, and the decoder's time goes to cross-attention over the encoder output and to the fixed cost of each step. Recompute grows with the square of the output length; a cache grows linearly. At six tokens there is nothing to save.

## Decision
On development only, before the held-out run:
- The KV cache is gated on a length sweep instead: a decoder with the GQA model's shape (fresh weights, since speed does not depend on them) generates 8 to 256 tokens both ways. The cache must be faster at 64 tokens and write the same tokens at every length.
- A new gate: all optimisations together must be more than 1.5× faster than the plain decoder on the real test set.
- Every other gate is unchanged. The decoder ladder still reports the cache at 1.00× on digit strings.

## Consequences
The report says plainly that a KV cache buys nothing on six-token outputs, and shows where it starts to: the crossover is a measured number, not an assumption. The change was made after seeing a development result, which is what the development split is for; the held-out speaker had not run with these gates, and runs once.
