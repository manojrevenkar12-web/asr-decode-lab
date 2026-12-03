# 6. Mask padding between the convolutions

## Context
The held-out speaker ran once. Every decoder kept every transcript at batch size 1, but three gates failed: under dynamic batching, 1 of 300 transcripts differed from batch size 1 at 60, 120 and 160 requests/s. Development had passed the same gate.

The utterance was a five-digit string whose last step was a near-tie: alone, the decoder preferred another "7" over end-of-sequence by 0.08 in logit; padded next to a longer utterance, it preferred end-of-sequence by 0.09. The difference was not floating-point noise. The encoder output for the last real frame moved by 0.095 when the utterance was padded.

The cause was the convolutional front end. The first strided convolution turns padded zeros into ReLU(bias), which is not zero. The second convolution's kernel reaches one frame past the end of an utterance; at batch size 1 it reads zero padding, in a batch it read those non-zero values. Self-attention then spread the change to other frames. On 200 development utterances padded next to the longest one, the encoder output differed by up to 0.37.

## Decision
After each convolution, zero every frame past the utterance's end. A test pads a short utterance next to a long one and requires the same encoding (tolerance 1e-5); it fails without the fix. With the fix, the same 200 development utterances encode identically, difference 0.0.

The held-out speaker is not re-run. Its report stays as it came out, with the three failed gates.

## Consequences
At batch size 1 there are no frames past the end, so every batch-1 number in the reports is unchanged by the fix. The models behind the reports were trained before it, with the leak present in padded training batches; retraining now gives slightly different weights. The development serving gate passed by luck, which is why the test now checks padding directly instead of relying on a sample of transcripts.
