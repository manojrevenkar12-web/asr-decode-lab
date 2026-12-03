# 1. The plain decoder is the reference; an optimisation may not change a transcript

## Context
Inference optimisations are usually reported as speed-ups with a quality number nearby. A small change in word error rate hides which utterances changed and why.

## Decision
Every decoder runs on every development utterance. The report counts transcripts that differ from the plain greedy decoder (no cache, explicit attention), and the gate requires 100% identical transcripts plus a speed-up over the step before.

## Consequences
An optimisation that changes numerics (fused attention, batching with padding, verifying many draft tokens in one pass) is tested where it matters: whether the argmax flips.
