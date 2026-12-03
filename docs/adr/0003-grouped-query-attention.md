# 3. Grouped-query attention in the decoder

## Context
The decoder's KV cache grows with every generated token and every concurrent request. Multi-query and grouped-query attention share key/value heads across query heads.

## Decision
Train two variants on the same data from the same seed: 4 KV heads (multi-head) and 1 (all query heads share one). Ship GQA only if its digit error rate is within 1 point of MHA.

## Consequences
The report shows the cache size per token and the error rate for both.
