# 2. Speculative decoding with the CTC head as the draft

## Context
Speculative decoding needs a cheap draft. A separate draft model costs training and memory. A joint CTC + attention recogniser already has a draft: the CTC head's greedy transcript, computed from the encoder output in one matrix multiply.

## Decision
Decode the CTC transcript, feed it to the attention decoder in one pass, accept the longest prefix the decoder agrees with, and continue greedily from the first disagreement, reusing the cache from the verification pass.

## Consequences
When CTC and the decoder agree, a whole utterance costs one decoder pass instead of one per digit. Speculative decoding is measured at batch size 1, where latency matters; throughput under load is measured with dynamic batching.
