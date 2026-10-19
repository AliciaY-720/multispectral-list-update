# Research Idea: Gradient-Guided Traversal for Multispectral Compression

**Date:** October 18, 2026  
**Status:** Exploratory idea — not implemented or experimentally validated

## 1. Motivation

The 2019 paper *Lossless Image Compression Using List Update Algorithms* studies fixed image traversals, especially Hilbert curves, and relates spatial locality to Move-to-Front (MTF) encoding through the Max-Model of locality.

A possible extension is to investigate **content-adaptive traversal** based on image gradients. In computer vision, horizontal and vertical gradients identify the directions in which image intensities change. This raises the question:

> Can a traversal that favors locally low-gradient directions improve symbol recurrence and MTF rank distributions compared with fixed traversals?

The motivation is that low-gradient regions may contain repeated or nearly repeated values. This could be particularly relevant to reversible high-byte/low-byte representations of `uint16` data: nearby 16-bit values sometimes share an identical high byte, even when the full 16-bit values differ.

## 2. Proposed Hypothesis

**Hypothesis (unverified):** Spatial regions with smaller intensity gradients may have fewer distinct symbols within local windows, especially after converting `uint16` samples to high-byte symbols. A traversal that keeps such regions together may improve MTF locality and reduce the zero-order entropy of MTF ranks.

This is not guaranteed:

- Small numerical differences do **not** imply exact equality for direct `uint16` MTF.
- Even high-byte equality is not guaranteed for nearby values that cross a multiple-of-256 boundary (e.g., 255 and 256).
- Low average gradient does not, by itself, establish a bound on the number of distinct symbols in every local window.
- Smaller MTF ranks do not necessarily imply lower zero-order rank entropy or smaller compressed files.

## 3. Connection to Max-Model Locality

The Max-Model characterizes locality by bounding the **maximum number of distinct symbols** in any window of a given length; the 2019 paper extends this perspective to square image regions.

Gradient magnitude measures numerical change rather than distinct-symbol count. An interesting preliminary question is whether gradient statistics can serve as a useful *empirical predictor* of Max-Model-style locality in this dataset. Any theoretical relationship would require additional assumptions and proof.

## 4. Low-Cost Preliminary Experiment (Before Designing a Traversal)

Rather than immediately implementing an adaptive path, first evaluate fixed spatial blocks (for example, `32 × 32`) sampled across multiple scenes.

For each block and for each chosen channel or representation, measure:

1. **Gradient statistic:** mean absolute horizontal and vertical finite differences, or mean gradient magnitude, using a signed integer type to avoid `uint16` subtraction wraparound.
2. **Symbol diversity:** number of distinct direct `uint16` symbols and high-byte symbols.
3. **Local recurrence:** distinct-symbol counts in fixed-length request windows and/or exact repeat rates.
4. **MTF behavior:** rank distributions and zero-order empirical entropy under a fixed, specified traversal.

Then investigate whether lower-gradient blocks tend to have lower symbol diversity or lower MTF rank entropy. Repeat across scenes rather than drawing conclusions from one crop.

**Interpretation:** Correlation would motivate further exploration, but would not show that a gradient-guided traversal improves compression.

## 5. Possible Traversal Designs (Future Work)

If the preliminary association is promising, explore restricted adaptive schemes rather than a completely arbitrary path. For example, partition the image into blocks and select one of a small number of predetermined scan orientations within each block based on measured gradients.

An actual lossless encoder must ensure:

- Every sample is visited **exactly once**.
- The decoder can reproduce the same traversal, either from explicitly transmitted choices or from a deterministic rule using already decoded information.
- The cost of transmitting traversal decisions, block boundaries, and other metadata is included.
- The original channel locations and `uint16` samples are reconstructed exactly.
- Comparisons use the same entropy coder and account for total compressed size, not just MTF rank entropy.

Saving full gradient maps is unnecessary if only a small traversal choice per block must be transmitted. However, the metadata cost could still outweigh any coding benefit.

## 6. Relevant Baselines and Scope

Potential comparisons include fixed BIP and BSQ traversal, a 2D Hilbert traversal applied independently per channel, and any proposed gradient-guided traversal. Direct `uint16` and reversible high-byte representations should be evaluated separately.

This remains **a possible longer-term research direction**, not a committed feature of the EECS 6111 project. The immediate course focus remains on online list-update algorithms and their evaluation. Before implementation, review related work on content-adaptive scanning and gradient-guided image coding.

## 7. Open Questions

- How strongly do local gradient statistics correlate with distinct-symbol counts in the processed 16-channel dataset?
- Is the relationship substantially stronger for high bytes than for direct `uint16` symbols?
- Does a content-adaptive traversal improve MTF rank entropy **after** accounting for path metadata?
- Can a decoder reproduce the adaptive path without transmitting a large permutation?
- Does the approach offer any advantage over fixed Hilbert traversal, rather than only over BIP or BSQ?

**Next action:** Preserve this idea for later. No implementation is needed until the existing experiments and project scope have been reviewed.
