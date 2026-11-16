# Spectral information of the 16 channels

Recovered on 2026-11-15 from the computer used for the ICCV 2025 dataset
(Tedla et al., "Multispectral Demosaicing via Dual Cameras").

| File | Content |
|---|---|
| `interpolated_results.npy` | Array of shape (16, 36): the 16 channel response curves, read from `c00.csv` … `c15.csv` and interpolated onto 380–730 nm in 10 nm steps. Each curve is normalized to a maximum of ≈ 1. |
| `channel_spectral_curves.png` | Plot of the 16 curves in `interpolated_results.npy`. |
| `light_sources_original_vs_interpolated.png` | The 7 light-source spectra (original vs. interpolated onto 380–730 nm). |

How the channels arise: candidate channels are products of one of the 7 light
sources and one of the camera's RGB sensitivities; 16 were selected.

Notes:
- The "original" light-source curves contain a linear ramp from 1 to 0 over
  0–300 nm, which looks like a file-format artefact. It lies outside the
  380–730 nm interpolation range and does not affect the interpolated curves.
- The mapping between these curves and the channel indices of the published
  `.npy` dataset files has **not** been verified against the final
  image-generation code. Use them for qualitative statements only.

Analysis: `notes/experiment_findings_2026-11-15.md`, Section 6.
