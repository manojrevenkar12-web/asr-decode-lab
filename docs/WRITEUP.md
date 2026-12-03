# Six tokens is too short for a KV cache

*Notes from building a small speech recogniser and measuring every inference optimisation on it. Timing numbers below are from the development split; the held-out speaker's are in the [report](../REPORT.md).*

The usual list of inference optimisations for transformer decoders (KV cache, grouped-query attention, fused attention, speculative decoding, dynamic batching) is easy to recite and easy to get subtly wrong. I wanted to know two things about each one on a real model: how much faster it makes decoding, and whether it changes a single transcript. A speed-up that changes the output is not an optimisation; it is a different model, and it should be evaluated as one.

## The setup

The recogniser reads spoken digit strings, the kind of thing a contact centre hears when someone reads out an account number. Audio is real: the Free Spoken Digit Dataset, six speakers, 8 kHz. I join single digits into strings of three to seven with pauses, background noise and, for training only, speed perturbation. Five speakers train; their unseen recordings are the development set; the sixth speaker is held out and runs once, behind a lock file.

The model is deliberately ordinary. Log-mel features go through two strided convolutions (four times fewer frames) and four pre-norm transformer layers. A CTC head sits on the encoder; a two-layer attention decoder generates the digits. Training uses a joint loss, 0.3 CTC and 0.7 cross-entropy. I trained two variants from the same seed: multi-head attention with four key/value heads, and grouped-query attention with one shared key/value head.

One rule decides what counts: the plain decoder, which recomputes the whole prefix at every step, is the reference. Every other decoder must write exactly its transcript, on every utterance, and the study checks that on all 600 development utterances rather than on a sample.

## Finding 1: on digit strings, a KV cache buys nothing

The first development run failed one of my own gates. The KV cache kept every transcript, but it was not faster: 8.9 ms per utterance either way (1.01×).

That looked like a bug until I counted. A digit string ends after about six tokens, so the decoder runs about six passes, and the prefix a cache saves it from re-reading is three tokens long on average. Most of each pass goes to cross-attention over a hundred-odd encoder frames and to the fixed cost of a step. Recomputing the prefix grows with the square of the output length; a cache grows linearly. At six tokens there is almost nothing to save.

So I measured where it starts to pay: the same decoder shape generating longer outputs, both ways.

| Generated tokens | Recompute | KV cache | Speed-up |
|---:|---:|---:|---:|
| 8 | 9.3 ms | 8.2 ms | 1.13× |
| 32 | 50.5 ms | 32.6 ms | 1.55× |
| 128 | 264.0 ms | 100.4 ms | 2.63× |
| 256 | 830.7 ms | 214.3 ms | 3.88× |

The gate now checks the cache at 64 tokens, where a cache should matter, and the report still shows 1.01× on real digit strings. I changed the gate after seeing a development result, which is what a development split is for; [ADR 0005](adr/0005-gate-the-kv-cache-where-it-matters.md) records the original gate and why it moved. For long-form transcription the cache matters a great deal; for short utterances, the next optimisation is the one that counts.

## Finding 2: the CTC head is a free draft model

Speculative decoding needs a draft that is cheap and usually right. A joint CTC and attention model already has one: the CTC head's greedy transcript costs one matrix multiply over the encoder output.

The decoder reads `[BOS] + draft` in a single pass, which gives its own prediction after every prefix of the draft. It keeps the longest prefix where its prediction equals the draft, takes its own token at the first disagreement, and continues greedily from there. Because acceptance is the decoder's own argmax, the output is exactly the greedy transcript. The one detail that is easy to get wrong is the cache: after the verification pass it holds keys and values for the whole draft, and it has to be cut back to BOS plus the accepted tokens before generation continues.

On the development set the decoder accepted 93.9% of draft tokens. Decoder passes fell from 6.13 per utterance to 1.29, decoder time from 4.7 ms to 1.4 ms, and the whole utterance, encoder included, from 8.9 ms with the plain decoder to 5.1 ms: 1.76× faster with the same transcript on all 600 utterances. Most of what is left is the encoder.

## Finding 3: fused attention helps a little on a CPU

`scaled_dot_product_attention` in place of a hand-written softmax(QKᵀ)V gave 1.07× on top of the cache in the committed run, again with identical transcripts. Across three development runs on the same shared machine it ranged from 1.07× to 1.19×, so the second decimal is noise; I report the run as it came out rather than the best of three. On one CPU thread this is a fused kernel, not FlashAttention's tiling on a GPU, and the ranking of these optimisations can change on other hardware. I would not quote this number for a GPU.

## Finding 4: one key/value head is nearly free here

Grouped-query attention with one key/value head shrinks the decoder's cache from 2,304 to 576 bytes per token. The digit error rate went from 2.04% to 2.59% on known speakers' unseen recordings, inside the one-point budget I set before running. With six speakers I would not read much into the 0.55-point gap; the point is that the memory saving is exact and the quality cost is measured, not assumed.

## Finding 5: dynamic batching is a trade, not a free win

Requests arrive at random. One policy decodes each as it arrives; the other waits up to 15 ms to collect up to 16. Compute time is measured, not modelled. At light load batching only adds its waiting time to the median. Near and past the rate one-at-a-time serving can keep up with, the queue is what hurts. At 160 requests a second, one at a time manages 120 a second and its p99 climbs to 642 ms; dynamic batching keeps up (157 a second, batches of 4.5 on average) with a p99 of 84 ms. Batched decoding is supposed to write the same transcripts as batch size 1. On development it did. On the held-out speaker it did not, which is the next finding.

## Finding 6: the held-out run caught a padding bug

The held-out speaker ran once, and three gates failed: under dynamic batching, 1 transcript in 300 differed from batch size 1. Alone, the decoder preferred a final "7" over end-of-sequence by 0.08 in logit; padded next to a longer utterance, it preferred to stop. That is a near-tie, but the encoder output had moved by 0.095 at the last real frame, which is far more than rounding.

The cause was the convolutional front end. Padding is zeros, but the first strided convolution turns zeros into ReLU(bias), which is not zero. The second convolution's kernel reaches one frame past the end of an utterance. At batch size 1 it reads zero padding; in a padded batch it read those values, and self-attention spread the change. On 200 development utterances the encoder output moved by up to 0.37 when padded. Development passed only because no near-tie happened to sit at the end of a string.

The fix is two lines: zero every frame past the end after each convolution. The same 200 utterances now encode identically, with a difference of exactly 0.0, and a test pads a short utterance next to a long one and requires the same encoding. The held-out report keeps its three failures; running it again after a fix would make it a second development set. The lesson I would take to a production batching server is to test padding invariance directly rather than infer it from transcripts. Transcripts only show the bug when a near-tie happens to fall in the wrong place.

## Training that can be checked

Two checks run with the study, because a model you cannot retrain exactly is hard to compare against.

**Resume.** Stop after three steps, save, resume, finish: the weights must be bit-identical to an uninterrupted run. They were not, at first. Batch order and SpecAugment were seeded per step, but dropout drew from the global random generator, so a resumed run drew different masks. Seeding dropout from the step fixed it.

**Data parallel.** Two DDP ranks over gloo, each with half of every batch, against one process with the whole batch. My first version averaged per-rank mean losses, which is not the full-batch loss when the halves hold different numbers of tokens. Each rank now divides its summed loss by the token and utterance counts of the whole global batch, so the gradients add up to the single-process gradient. With dropout off, the largest weight difference after six steps is 5.4e-6, against weights that moved up to 1.1e-4. It is not zero: the two ranks add their gradients in a different order, and Adam turns tiny differences in near-zero gradients into full-size steps of either sign. I gate it at 1e-5 and say why in the report rather than calling it exact.

## What this does not show

Six speakers and ten words are a toy vocabulary for a real recogniser, and no public large corpus was reachable from where I built this, so there is no self-supervised pre-training here. Everything ran on CPU. What I would expect to carry over is the method: a reference decoder, exact-match checks on every utterance, speed measured per component, and gates written down before the held-out run.
