# Preliminary Experimental Report

**Evaluating List-Update Transformations for Lossless Multispectral Image Compression**

*EECS 6111 — Advanced Algorithms*  
*Preliminary results · October 18, 2026*

## 1. Objective

This project investigates how data traversal, symbol representation, and online list-update transformations affect the compressibility of multispectral image data.

The current experiments focus on Move-to-Front (MTF), with particular attention to three questions:

1. How does the traversal order affect MTF performance?
2. Does splitting 16-bit samples into high-byte and low-byte streams improve compressibility?
3. Can channel reordering or hybrid coding improve the results?

The broader project aims to compare online list-update algorithms under consistent experimental conditions.

## 2. Dataset and Experimental Setup

The experiments use processed 16-channel multispectral image cubes stored as `uint16` arrays. Each full image has dimensions of 1440 × 2160 × 16.

The channels originate from different illumination and RGB camera responses. Therefore, neighboring channel indices do not necessarily correspond to neighboring spectral wavelengths.

Five scenes were selected for the current preliminary comparison: **03, 13, 14, 21, and 23**.

For each scene, we extracted a single center crop of size 32 × 32 × 16, containing 16,384 original samples.

### Traversal Methods

- **BIP (Band Interleaved by Pixel):** All 16 channel values of each pixel are visited consecutively.
- **BSQ (Band Sequential):** All spatial samples of one channel are visited before proceeding to the next channel.

### Coding Models

| Method | Description |
|---|---|
| Direct16-Raw | Zero-order entropy of the original 16-bit symbols |
| Direct16-MTF | Apply MTF to 16-bit symbols |
| RawBytes | Independently evaluate the original high-byte and low-byte streams |
| SplitBytes-MTF | Apply MTF independently to both byte streams |
| Hybrid | Apply MTF to the high-byte stream only |

All methods preserve the original 16-bit sample values. MTF encoding and decoding were checked for exact reconstruction in the experiments.

### Evaluation Metrics

Two logarithmic MTF rank-cost proxies were initially evaluated:

$$
C_1=\frac{1}{N}\sum_{i=1}^{N}\log_2(r_i+1)
$$

$$
C_2=\frac{1}{N}\sum_{i=1}^{N}\log_2(r_i+2)
$$

where \(r_i\) is the zero-based MTF rank.

Subsequent experiments used zero-order empirical Shannon entropy:

$$
H_0=-\sum_x p(x)\log_2 p(x)
$$

This metric estimates the coding cost from the observed symbol frequencies without modeling dependencies between consecutive symbols.

All entropy results below are expressed in **estimated bits per original 16-bit sample**. They are not actual compressed bitstream sizes.

## 3. Results

### 3.1 Baseline Comparison: BIP versus BSQ

The following table reports the lowest zero-order entropy estimate among the five coding models for each traversal.

| Scene | BIP Original | BSQ Original | Best BSQ Method |
|---|---:|---:|---|
| 03 | 12.3458 | **11.0163** | SplitBytes-MTF |
| 13 | 8.0028 | **6.3835** | SplitBytes-MTF |
| 14 | 13.3297 | **13.1035** | SplitBytes-MTF |
| 21 | 7.3536 | **6.8182** | Direct16-MTF |
| 23 | 12.9590 | **12.1401** | Hybrid |

**Observation 1 — Traversal has a substantial effect.**

Across all five tested center crops, the best BSQ configuration achieved a lower zero-order entropy estimate than the best BIP configuration.

For the original BIP ordering, Direct16-Raw was the lowest-cost method in all five cases. In contrast, all five BSQ configurations benefited from an MTF-based method.

This suggests that spatially grouping samples within the same channel may produce more favorable MTF rank distributions than visiting all channels at each pixel.

However, the mechanism requires further analysis of symbol recurrence and rank distributions.

### 3.2 Effects of Byte Splitting and Hybrid Coding

The relative performance of 16-bit and split-byte representations varied across scenes.

In Scene21, BSQ with Direct16-MTF achieved the lowest estimate:

- Direct16-MTF: 6.8182
- SplitBytes-MTF: 7.4194
- Hybrid: 7.9234

In Scene23, BSQ with Hybrid coding produced the lowest estimate:

- Direct16-MTF: 12.8831
- SplitBytes-MTF: 12.1414
- Hybrid: 12.1401

**Observation 2 — No single representation consistently performs best.**

Hybrid coding was competitive in some configurations, but it did not consistently outperform applying MTF to both byte streams.

In particular, Scene13 showed a substantial advantage for SplitBytes-MTF over Hybrid under BSQ (6.3835 versus 7.6769).

This indicates that MTF can also improve the low-byte rank distribution, depending on the scene and traversal.

### 3.3 Effects of Channel Reordering

A preliminary channel-reordering heuristic was evaluated for BIP.

Channel similarity was defined as the fraction of spatial pixels having identical high-byte values in two channels:

$$
S(i,j)=\frac{1}{N}\sum_{p=1}^{N}
\mathbf{1}[H_i(p)=H_j(p)]
$$

A greedy ordering starts from channel 0 and repeatedly selects the unused channel with the highest agreement with the current channel.

The resulting BIP estimates were:

| Scene | Original BIP | Reordered BIP | Original BSQ |
|---|---:|---:|---:|
| 03 | 12.3458 | **12.1711** | 11.0163 |
| 13 | 8.0028 | 8.0028 | 6.3835 |
| 14 | 13.3297 | 13.3297 | 13.1035 |
| 21 | 7.3536 | 7.3536 | 6.8182 |
| 23 | 12.9590 | 12.9590 | 12.1401 |

Each value represents the lowest entropy estimate among the five coding models.

**Observation 3 — Channel ordering can improve high-byte MTF, but the overall gain is limited.**

High-byte agreement ordering reduced the BIP MTF entropy estimates in all five tested crops. However, it changed the lowest-cost coding method only in Scene03, where Hybrid achieved 12.1711 bits/sample compared with 12.3458 for Direct16-Raw.

Original BSQ remained better than the reordered BIP configurations in all five cases.

Channel reordering was calculated from the crop being evaluated. Therefore, these results are exploratory and do not include the overhead required to communicate the permutation to a decoder.

### 3.4 Logarithmic Cost versus Empirical Entropy

The experiments also revealed that logarithmic rank-cost proxies and zero-order entropy do not always support the same conclusions.

For example, in Scene21, the initial logarithmic-cost experiments frequently favored byte splitting. However, all 18 combinations of nine spatial crops and two traversal methods showed increased zero-order entropy after splitting.

This occurs because logarithmic rank cost depends directly on rank magnitude, whereas zero-order entropy depends on the frequency distribution of ranks.

**Observation 4 — Smaller MTF ranks do not necessarily imply lower zero-order entropy.**

This distinction is important when interpreting the relationship between list-update costs, transformed symbol distributions, and actual compression performance.

## 4. Limitations

The current experiments have several important limitations.

**Small experimental sample.** Only five scenes and one 32 × 32 center crop per scene were included in the unified baseline comparison. The results should not yet be generalized to complete images.

**Estimated rather than actual compression.** Zero-order entropy excludes entropy-coder overhead, symbol models, headers, and other necessary metadata.

**Image-adaptive channel ordering.** Similarity-based permutations were computed from the evaluation crop. Their transmission cost and generalization to other spatial regions have not been measured.

**Limited list-update comparison.** MTF is currently the only implemented algorithm in the reported baseline experiments. Comparisons with TIMESTAMP or other online list-update algorithms remain future work.

**Coding-model assumptions.** The byte-based models treat high-byte and low-byte streams separately and do not explicitly exploit statistical dependencies between them.

## 5. Preliminary Conclusions

The current results suggest that:

1. **Traversal order is an important experimental variable** and can substantially influence MTF rank entropy.
2. **BSQ appears promising** for the five tested center crops, although more extensive evaluation is required.
3. **Byte splitting and hybrid coding are data-dependent.** Neither consistently dominates across the tested scenes.
4. **High-byte similarity ordering can improve BIP MTF performance**, but it has not eliminated the observed advantage of BSQ.
5. **List-update access costs and compression-oriented entropy metrics must be distinguished** when evaluating the algorithms.

These observations motivate a more systematic investigation of how image statistics and traversal choices interact with online list-update transformations.

## 6. Proposed Next Steps

The next stage should prioritize:

1. Comparing MTF with TIMESTAMP or another course-relevant online list-update algorithm.
2. Measuring actual compressed sizes using a lossless entropy coder.
3. Extending the evaluation across multiple spatial crops and complete images.
4. Testing whether channel orderings determined from separate data generalize to unseen regions or scenes.

The immediate priority is to confirm which evaluation criteria should receive the most emphasis in the course project.

## 7. Questions for the Instructor

**Q1 — Project scope**

Should the project primarily compare online list-update algorithms using their theoretical access costs, or should actual lossless compression performance be the main evaluation objective?

**Q2 — Experimental variables**

Would it be appropriate to treat traversal order, symbol representation, and channel ordering as experimental variables while keeping the main algorithmic comparison focused on MTF and TIMESTAMP?

**Q3 — Compression implementation**

Would a Huffman entropy-coding baseline be sufficient for the course project, or would another coding method be more appropriate?

---

*Status: Preliminary exploratory experiments. The results are intended to guide the next stage of investigation and are not yet claims about full-image compression performance.*