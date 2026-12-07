# Multi-View Surgical Phase Recognition for Vitrectomy

Surgical phase recognition in an ophthalmic operating room, recorded by **five
ceiling/room cameras**. The pipeline builds on
[TeCNO](https://github.com/tobiascz/TeCNO) (Czempiel et al., MICCAI 2020), a
ResNet-50 frame encoder followed by a causal multi-stage temporal convolutional
network. It extends it with a **label-free multi-camera ensemble** that picks
the most reliable views at inference time.

## What this repo adds on top of TeCNO

- **Vitrectomy dataset adaptation.** Five OR workflow phases (Room_Prep, Patient_Entry,
  Sterile_Draping, Microsurgery, Emergence), 9 recorded runs × 5 cameras, 1 fps.
- **Leakage-free evaluation protocol.** Deterministic leave-one-out splits
  shared by both stages (`datasets/loo_splits.py`).
  - *Experiment A:* 8-fold in-domain LOO on Runs 1–8 (plastic phantom eye). Per fold:
    6 runs train, 1 run validation (the next run, cyclically), 1 run test.
  - *Experiment B:* zero-shot out-of-distribution test on Run 9 (porcine eye), which is
    never used for training or validation. Each of the 8 fold models is applied to it.
- **Multi-camera ensembling** (`evaluation/loo_voting.py`):
  - static hard / soft voting over all camera subsets
  - **dynamic top-k voting**: cameras are ranked by softmax entropy (no labels
    needed), and the k most confident ones vote, weighted by 1/entropy. Ranking can be
    per frame, over a sliding window, or once per video.
  - sensor-dropout robustness analysis and per-frame vs. per-video diagnostics
    (boundary vs. interior accuracy)
- **Segmental metrics** (Lea et al., 2017): Edit score and F1@{10,25,50} alongside
  frame accuracy (`evaluation/loo_aggregate.py`).
- **Compute-free analysis.** Inference writes one small `{y_true, y_pred, y_soft}`
  pickle per camera and fold. Every ensemble experiment runs on these files in seconds,
  without a GPU.
- Port to PyTorch Lightning 1.9 / PyTorch 2.x.

## Results

All numbers come from the shipped `predictions/` and can be reproduced in seconds with the
commands in [Analysis](#analysis). They use the **timestamp-exact labels** (November 2026
re-run, see [Labels and frame timing](#labels-and-frame-timing)). Frame accuracy and macro F1
are pooled over all frames of all folds; Edit and F1@k are means over the 8 folds.

> **Note on labels vs. paper numbers:** The tables below are computed directly from the
> shipped `predictions/` pickles (`loo_summary.txt` / `loo_voting.py`), whose stored `y_true`
> uses the pre-conversion 7.5-fps mp4-clock phase boundaries (16,517 in-domain / 2,569 OOD
> samples; `camera03` 0.890 ± 0.013, dynamic top-3 per-video 0.882 ± 0.033). In the
> Bifocal-OR IEEE Access paper, the same predictions are re-evaluated against the published
> real-clock Hugging Face annotations (`annotations/phases/runNN.csv`, 0–6 s boundary
> conversion) via `code/phase_recognition/phase_results.py`, giving `camera03` **0.892 ± 0.014**
> and dynamic top-3 per-video **0.885 ± 0.033** in-domain (**0.933 ± 0.012** / **0.917 ± 0.024**
> on held-out Run 9).

Protocol: the whole pipeline (Stage 1 + Stage 2, `run_expAB.sh`) was trained **three times**
per camera and fold, with Stage-1 / Stage-2 base seeds fixed in advance: 1234 / 5678 (run 1),
2234 / 6678 (run 2) and 3234 / 7678 (run 3); the per-fold seed is base + fold. **± SD** is the
sample standard deviation over these three full runs. Ensemble = dynamic top-3 voting, cameras
ranked by softmax entropy (no labels used). In addition, Stage 2 alone was re-trained twice on
the Stage-1 features of run 1 (seeds 6678 and 7678) to separate the spread of the two stages.

### Headline: mean ± SD over three full training runs

| Setting | Method | Frame acc. | Macro F1 | Edit | F1@10 | F1@25 | F1@50 |
|---|---|---|---|---|---|---|---|
| In-domain (Exp. A) | best single camera (camera03) | 0.890 ± 0.013 | 0.886 ± 0.014 | 25.0 ± 6.3 | 37.0 ± 6.6 | 36.4 ± 6.4 | 35.3 ± 6.9 |
| In-domain (Exp. A) | dynamic top-3, per video | 0.882 ± 0.033 | 0.876 ± 0.036 | 44.8 ± 11.1 | 56.3 ± 9.9 | 55.5 ± 9.1 | 54.9 ± 9.7 |
| OOD zero-shot (Exp. B) | best single camera (camera03) | 0.933 ± 0.011 | 0.927 ± 0.011 | 30.5 ± 5.1 | 44.2 ± 6.4 | 44.1 ± 6.5 | 43.6 ± 6.8 |
| OOD zero-shot (Exp. B) | dynamic top-3, per video | 0.917 ± 0.024 | 0.907 ± 0.021 | 40.5 ± 7.2 | 54.2 ± 6.6 | 53.7 ± 7.2 | 53.1 ± 7.2 |

Main observations:

- **Ensemble vs. single cameras.** Ranked per video, the ensemble reaches 0.882 in-domain and
  0.917 zero-shot. It stays 0.8 (in-domain) and 1.6 (zero-shot) points below the best single
  camera, camera03, in both cases within one standard deviation, and without knowing in advance
  which camera is best.
- **Segments.** Every ranking that is not strictly per frame gives cleaner segments than the best
  single camera (per video: Edit 44.8 vs. 25.0 in-domain, 40.5 vs. 30.5 zero-shot). The smoothed
  per-frame ranking (Δ = ±5 s) gives the cleanest phase blocks: Edit 62.3 / F1@50 70.2 in-domain
  and 53.9 / 62.2 zero-shot, at 1.9 / 2.6 points lower frame accuracy than per-video ranking.
- **Most of the spread comes from Stage 1.** With the same Stage-1 features, re-training Stage 2
  changes single-camera accuracy by at most ±0.011. Re-training both stages changes it by up to
  ±0.051 (camera01 zero-shot) and ±0.046 (camera05 in-domain). The per-video ensemble also varies
  by about ±3 points between full runs (in-domain 0.918 / 0.854 / 0.873).
- **Weak camera.** camera02 is the weakest camera in-domain (0.713). The per-video ensemble gives it
  0–12 % of the votes in-domain, against 20 % for a uniform choice.
- **Zero-shot failures depend on the Stage-1 training.** Single folds of camera01 and camera02 drop
  to 0.44–0.55 on Run 9, mostly by predicting Microsurgery as Emergence. Which folds fail changes
  from run to run (e.g. folds 5 and 6 in run 1, fold 4 in run 2), so it is not tied to particular
  folds.
- **Against the previous release** (constant-rate labels, one run; last table below): in-domain
  accuracy is slightly lower (ensemble −0.016, single cameras −0.008 to −0.029). Zero-shot accuracy
  is clearly lower in all three runs, for every camera (−0.032 to −0.131) and for the ensemble
  (0.917 vs. 0.965). Segmental metrics are lower throughout, because predictions flicker more
  between neighbouring phases (per-video ensemble, in-domain: Edit 44.8 ± 11.1 vs. 66.5).

### In-domain (Exp. A): every camera and every ensemble mode (mean ± SD over the three full runs)

| Method | Mean fold acc. | Frame acc. | Macro F1 | Edit | F1@10 | F1@25 | F1@50 |
|---|---|---|---|---|---|---|---|
| camera01 | 0.845 ± 0.010 | 0.840 ± 0.011 | 0.837 ± 0.009 | 39.4 ± 3.0 | 50.4 ± 2.8 | 48.9 ± 3.3 | 47.7 ± 3.4 |
| camera02 | 0.708 ± 0.011 | 0.713 ± 0.006 | 0.684 ± 0.006 | 24.5 ± 4.8 | 32.2 ± 5.0 | 28.9 ± 4.7 | 27.1 ± 5.5 |
| camera03 | 0.889 ± 0.013 | 0.890 ± 0.013 | 0.886 ± 0.014 | 25.0 ± 6.3 | 37.0 ± 6.6 | 36.4 ± 6.4 | 35.3 ± 6.9 |
| camera04 | 0.854 ± 0.017 | 0.855 ± 0.018 | 0.848 ± 0.016 | 26.4 ± 6.0 | 39.7 ± 6.4 | 39.1 ± 7.0 | 37.7 ± 8.2 |
| camera05 | 0.879 ± 0.046 | 0.880 ± 0.046 | 0.874 ± 0.051 | 33.7 ± 7.1 | 46.2 ± 6.3 | 45.6 ± 6.1 | 44.1 ± 6.6 |
| top-3 per frame (Δ=0) | 0.866 ± 0.011 | 0.863 ± 0.011 | 0.854 ± 0.013 | 41.8 ± 2.7 | 55.4 ± 3.3 | 54.2 ± 3.0 | 53.1 ± 3.1 |
| top-3 ±5 s window (Δ=5) | 0.865 ± 0.011 | 0.863 ± 0.011 | 0.854 ± 0.013 | 62.3 ± 5.6 | 73.4 ± 5.0 | 72.0 ± 5.5 | 70.2 ± 7.2 |
| top-3 per video (Δ=∞) | 0.884 ± 0.029 | 0.882 ± 0.033 | 0.876 ± 0.036 | 44.8 ± 11.1 | 56.3 ± 9.9 | 55.5 ± 9.1 | 54.9 ± 9.7 |

### OOD zero-shot (Exp. B): every camera and every ensemble mode (mean ± SD over the three full runs)

| Method | Mean fold acc. | Frame acc. | Macro F1 | Edit | F1@10 | F1@25 | F1@50 |
|---|---|---|---|---|---|---|---|
| camera01 | 0.805 ± 0.051 | 0.805 ± 0.051 | 0.803 ± 0.041 | 21.7 ± 7.4 | 32.7 ± 7.2 | 31.5 ± 6.7 | 26.4 ± 5.2 |
| camera02 | 0.812 ± 0.006 | 0.812 ± 0.006 | 0.823 ± 0.003 | 22.4 ± 1.4 | 33.4 ± 0.7 | 32.2 ± 1.2 | 29.8 ± 3.0 |
| camera03 | 0.933 ± 0.011 | 0.933 ± 0.011 | 0.927 ± 0.011 | 30.5 ± 5.1 | 44.2 ± 6.4 | 44.1 ± 6.5 | 43.6 ± 6.8 |
| camera04 | 0.852 ± 0.005 | 0.852 ± 0.005 | 0.823 ± 0.010 | 13.5 ± 3.9 | 22.5 ± 5.2 | 21.7 ± 5.4 | 17.9 ± 3.3 |
| camera05 | 0.844 ± 0.036 | 0.844 ± 0.036 | 0.817 ± 0.044 | 19.4 ± 4.0 | 31.2 ± 5.0 | 29.6 ± 5.3 | 25.6 ± 5.4 |
| top-3 per frame (Δ=0) | 0.891 ± 0.013 | 0.891 ± 0.013 | 0.884 ± 0.013 | 29.3 ± 6.0 | 41.9 ± 7.7 | 41.5 ± 7.9 | 40.1 ± 8.3 |
| top-3 ±5 s window (Δ=5) | 0.891 ± 0.013 | 0.891 ± 0.013 | 0.884 ± 0.014 | 53.9 ± 9.1 | 65.8 ± 8.3 | 65.0 ± 8.7 | 62.2 ± 10.1 |
| top-3 per video (Δ=∞) | 0.917 ± 0.024 | 0.917 ± 0.024 | 0.907 ± 0.021 | 40.5 ± 7.2 | 54.2 ± 6.6 | 53.7 ± 7.2 | 53.1 ± 7.2 |

<details>
<summary><b>Every full run separately</b></summary>

**In-domain (Exp. A)**

| Run (Stage 1 / Stage 2 seed) | Method | Mean fold acc. ± SD | Frame acc. | Macro F1 | Edit | F1@10 | F1@25 | F1@50 |
|---|---|---|---|---|---|---|---|---|
| run 1 (1234 / 5678) | camera01 | 0.847 ± 0.102 | 0.842 | 0.838 | 37.9 | 49.4 | 47.7 | 46.5 |
| run 1 (1234 / 5678) | camera02 | 0.712 ± 0.161 | 0.715 | 0.678 | 20.8 | 29.5 | 25.5 | 22.2 |
| run 1 (1234 / 5678) | camera03 | 0.896 ± 0.046 | 0.897 | 0.896 | 17.8 | 29.4 | 29.4 | 27.6 |
| run 1 (1234 / 5678) | camera04 | 0.874 ± 0.090 | 0.876 | 0.865 | 25.3 | 38.9 | 38.4 | 36.5 |
| run 1 (1234 / 5678) | camera05 | 0.924 ± 0.035 | 0.926 | 0.925 | 25.9 | 39.4 | 39.4 | 37.9 |
| run 1 (1234 / 5678) | top-3 per frame (Δ=0) | 0.876 ± 0.063 | 0.876 | 0.868 | 40.9 | 55.5 | 55.1 | 55.1 |
| run 1 (1234 / 5678) | top-3 ±5 s window (Δ=5) | 0.876 ± 0.063 | 0.876 | 0.868 | 68.8 | 79.1 | 78.3 | 78.3 |
| run 1 (1234 / 5678) | top-3 per video (Δ=∞) | 0.917 ± 0.056 | 0.918 | 0.916 | 32.7 | 45.3 | 45.3 | 43.9 |
| run 2 (2234 / 6678) | camera01 | 0.835 ± 0.135 | 0.828 | 0.827 | 42.9 | 53.6 | 52.6 | 51.6 |
| run 2 (2234 / 6678) | camera02 | 0.696 ± 0.167 | 0.705 | 0.685 | 22.8 | 29.0 | 27.0 | 25.8 |
| run 2 (2234 / 6678) | camera03 | 0.897 ± 0.048 | 0.897 | 0.893 | 29.3 | 41.9 | 41.9 | 40.9 |
| run 2 (2234 / 6678) | camera04 | 0.845 ± 0.127 | 0.843 | 0.840 | 33.0 | 46.5 | 46.5 | 46.5 |
| run 2 (2234 / 6678) | camera05 | 0.832 ± 0.116 | 0.833 | 0.822 | 35.7 | 47.0 | 45.7 | 43.6 |
| run 2 (2234 / 6678) | top-3 per frame (Δ=0) | 0.866 ± 0.109 | 0.859 | 0.849 | 44.9 | 58.6 | 56.7 | 54.7 |
| run 2 (2234 / 6678) | top-3 ±5 s window (Δ=5) | 0.867 ± 0.109 | 0.859 | 0.850 | 58.9 | 71.8 | 69.9 | 68.0 |
| run 2 (2234 / 6678) | top-3 per video (Δ=∞) | 0.863 ± 0.123 | 0.854 | 0.845 | 54.5 | 64.4 | 62.8 | 62.2 |
| run 3 (3234 / 7678) | camera01 | 0.854 ± 0.079 | 0.849 | 0.846 | 37.5 | 48.2 | 46.3 | 45.2 |
| run 3 (3234 / 7678) | camera02 | 0.715 ± 0.172 | 0.717 | 0.689 | 29.9 | 38.0 | 34.3 | 33.1 |
| run 3 (3234 / 7678) | camera03 | 0.873 ± 0.084 | 0.874 | 0.870 | 27.8 | 39.6 | 37.9 | 37.4 |
| run 3 (3234 / 7678) | camera04 | 0.844 ± 0.070 | 0.847 | 0.837 | 21.1 | 33.8 | 32.5 | 30.3 |
| run 3 (3234 / 7678) | camera05 | 0.879 ± 0.101 | 0.883 | 0.875 | 39.6 | 52.0 | 51.6 | 50.9 |
| run 3 (3234 / 7678) | top-3 per frame (Δ=0) | 0.854 ± 0.130 | 0.855 | 0.845 | 39.7 | 52.1 | 50.9 | 49.5 |
| run 3 (3234 / 7678) | top-3 ±5 s window (Δ=5) | 0.853 ± 0.130 | 0.855 | 0.844 | 59.3 | 69.4 | 67.9 | 64.5 |
| run 3 (3234 / 7678) | top-3 per video (Δ=∞) | 0.872 ± 0.113 | 0.873 | 0.866 | 47.3 | 59.2 | 58.5 | 58.5 |

**OOD zero-shot (Exp. B)**

| Run (Stage 1 / Stage 2 seed) | Method | Mean fold acc. ± SD | Frame acc. | Macro F1 | Edit | F1@10 | F1@25 | F1@50 |
|---|---|---|---|---|---|---|---|---|
| run 1 (1234 / 5678) | camera01 | 0.794 ± 0.173 | 0.794 | 0.801 | 17.9 | 29.8 | 28.2 | 22.2 |
| run 1 (1234 / 5678) | camera02 | 0.805 ± 0.162 | 0.805 | 0.827 | 20.9 | 32.7 | 30.7 | 26.4 |
| run 1 (1234 / 5678) | camera03 | 0.920 ± 0.050 | 0.920 | 0.915 | 26.8 | 39.7 | 39.7 | 39.3 |
| run 1 (1234 / 5678) | camera04 | 0.847 ± 0.077 | 0.847 | 0.815 | 10.4 | 18.2 | 17.1 | 15.9 |
| run 1 (1234 / 5678) | camera05 | 0.876 ± 0.034 | 0.876 | 0.858 | 20.0 | 32.1 | 31.0 | 28.1 |
| run 1 (1234 / 5678) | top-3 per frame (Δ=0) | 0.878 ± 0.058 | 0.878 | 0.869 | 23.0 | 33.7 | 33.1 | 31.0 |
| run 1 (1234 / 5678) | top-3 ±5 s window (Δ=5) | 0.877 ± 0.058 | 0.877 | 0.868 | 43.4 | 56.3 | 54.9 | 50.6 |
| run 1 (1234 / 5678) | top-3 per video (Δ=∞) | 0.894 ± 0.101 | 0.894 | 0.888 | 33.7 | 48.1 | 46.7 | 45.9 |
| run 2 (2234 / 6678) | camera01 | 0.860 ± 0.101 | 0.860 | 0.845 | 17.1 | 27.4 | 27.1 | 24.7 |
| run 2 (2234 / 6678) | camera02 | 0.816 ± 0.191 | 0.816 | 0.821 | 23.5 | 33.9 | 33.0 | 31.2 |
| run 2 (2234 / 6678) | camera03 | 0.936 ± 0.038 | 0.936 | 0.931 | 28.5 | 41.4 | 40.9 | 40.1 |
| run 2 (2234 / 6678) | camera04 | 0.857 ± 0.076 | 0.857 | 0.818 | 17.8 | 28.2 | 27.7 | 21.8 |
| run 2 (2234 / 6678) | camera05 | 0.805 ± 0.079 | 0.805 | 0.771 | 15.0 | 25.8 | 23.7 | 19.4 |
| run 2 (2234 / 6678) | top-3 per frame (Δ=0) | 0.902 ± 0.093 | 0.902 | 0.887 | 30.0 | 42.8 | 42.8 | 42.0 |
| run 2 (2234 / 6678) | top-3 ±5 s window (Δ=5) | 0.902 ± 0.093 | 0.902 | 0.887 | 59.8 | 69.4 | 69.4 | 67.5 |
| run 2 (2234 / 6678) | top-3 per video (Δ=∞) | 0.914 ± 0.097 | 0.914 | 0.903 | 39.8 | 53.2 | 53.2 | 53.2 |
| run 3 (3234 / 7678) | camera01 | 0.760 ± 0.128 | 0.760 | 0.762 | 30.2 | 40.8 | 39.1 | 32.2 |
| run 3 (3234 / 7678) | camera02 | 0.813 ± 0.137 | 0.813 | 0.822 | 22.9 | 33.6 | 32.7 | 31.9 |
| run 3 (3234 / 7678) | camera03 | 0.942 ± 0.022 | 0.942 | 0.935 | 36.3 | 51.5 | 51.5 | 51.5 |
| run 3 (3234 / 7678) | camera04 | 0.851 ± 0.099 | 0.851 | 0.835 | 12.3 | 20.9 | 20.3 | 16.1 |
| run 3 (3234 / 7678) | camera05 | 0.852 ± 0.068 | 0.852 | 0.821 | 23.0 | 35.6 | 34.0 | 29.2 |
| run 3 (3234 / 7678) | top-3 per frame (Δ=0) | 0.894 ± 0.107 | 0.894 | 0.895 | 35.0 | 49.1 | 48.7 | 47.2 |
| run 3 (3234 / 7678) | top-3 ±5 s window (Δ=5) | 0.895 ± 0.105 | 0.895 | 0.895 | 58.5 | 71.6 | 70.6 | 68.6 |
| run 3 (3234 / 7678) | top-3 per video (Δ=∞) | 0.942 ± 0.024 | 0.942 | 0.929 | 48.1 | 61.2 | 61.2 | 60.3 |


</details>

<details>
<summary><b>Stage-2-only refits: how much of the spread comes from Stage 2 alone</b></summary>

Stage 2 re-trained with seeds 6678 and 7678 on the Stage-1 features of run 1 (`run_stage2_refit.sh`), compared with the three full runs. With the same Stage-1 features, single-camera accuracy varies by at most ±0.011; with Stage 1 re-trained as well, by up to ±0.051.

**In-domain (Exp. A)**: frame accuracy, mean ± SD

| Method | 3 full runs | Stage 2 only (run 1 features) | Edit, 3 full runs | Edit, Stage 2 only |
|---|---|---|---|---|
| camera01 | 0.840 ± 0.011 | 0.844 ± 0.002 | 39.4 ± 3.0 | 43.5 ± 10.5 |
| camera02 | 0.713 ± 0.006 | 0.717 ± 0.005 | 24.5 ± 4.8 | 22.4 ± 3.6 |
| camera03 | 0.890 ± 0.013 | 0.896 ± 0.009 | 25.0 ± 6.3 | 27.3 ± 8.3 |
| camera04 | 0.855 ± 0.018 | 0.874 ± 0.002 | 26.4 ± 6.0 | 30.4 ± 4.8 |
| camera05 | 0.880 ± 0.046 | 0.916 ± 0.010 | 33.7 ± 7.1 | 24.9 ± 3.2 |
| top-3 per frame (Δ=0) | 0.863 ± 0.011 | 0.874 ± 0.012 | 41.8 ± 2.7 | 41.7 ± 5.9 |
| top-3 ±5 s window (Δ=5) | 0.863 ± 0.011 | 0.874 ± 0.012 | 62.3 ± 5.6 | 69.7 ± 3.8 |
| top-3 per video (Δ=∞) | 0.882 ± 0.033 | 0.902 ± 0.033 | 44.8 ± 11.1 | 38.9 ± 5.3 |

**OOD zero-shot (Exp. B)**: frame accuracy, mean ± SD

| Method | 3 full runs | Stage 2 only (run 1 features) | Edit, 3 full runs | Edit, Stage 2 only |
|---|---|---|---|---|
| camera01 | 0.805 ± 0.051 | 0.791 ± 0.004 | 21.7 ± 7.4 | 18.0 ± 1.0 |
| camera02 | 0.812 ± 0.006 | 0.793 ± 0.011 | 22.4 ± 1.4 | 17.2 ± 4.4 |
| camera03 | 0.933 ± 0.011 | 0.920 ± 0.005 | 30.5 ± 5.1 | 26.5 ± 1.7 |
| camera04 | 0.852 ± 0.005 | 0.856 ± 0.008 | 13.5 ± 3.9 | 12.1 ± 2.1 |
| camera05 | 0.844 ± 0.036 | 0.871 ± 0.006 | 19.4 ± 4.0 | 18.3 ± 4.2 |
| top-3 per frame (Δ=0) | 0.891 ± 0.013 | 0.902 ± 0.024 | 29.3 ± 6.0 | 23.1 ± 4.6 |
| top-3 ±5 s window (Δ=5) | 0.891 ± 0.013 | 0.902 ± 0.025 | 53.9 ± 9.1 | 43.2 ± 8.5 |
| top-3 per video (Δ=∞) | 0.917 ± 0.024 | 0.919 ± 0.023 | 40.5 ± 7.2 | 32.0 ± 1.6 |

**Every Stage-2-only refit separately** (run 1 features)

*In-domain (Exp. A)*

| Refit | Method | Mean fold acc. ± SD | Frame acc. | Macro F1 | Edit | F1@10 | F1@25 | F1@50 |
|---|---|---|---|---|---|---|---|---|
| run 1 features, Stage 2 seed 6678 | camera01 | 0.850 ± 0.119 | 0.843 | 0.838 | 55.6 | 66.8 | 65.2 | 65.2 |
| run 1 features, Stage 2 seed 6678 | camera02 | 0.721 ± 0.154 | 0.723 | 0.693 | 26.5 | 37.3 | 32.1 | 28.6 |
| run 1 features, Stage 2 seed 6678 | camera03 | 0.887 ± 0.050 | 0.888 | 0.883 | 33.1 | 44.7 | 44.7 | 43.7 |
| run 1 features, Stage 2 seed 6678 | camera04 | 0.873 ± 0.085 | 0.872 | 0.863 | 31.2 | 44.6 | 44.1 | 43.1 |
| run 1 features, Stage 2 seed 6678 | camera05 | 0.907 ± 0.045 | 0.906 | 0.901 | 27.6 | 37.7 | 37.7 | 35.7 |
| run 1 features, Stage 2 seed 6678 | top-3 per frame (Δ=0) | 0.868 ± 0.099 | 0.862 | 0.854 | 48.0 | 61.2 | 59.7 | 59.7 |
| run 1 features, Stage 2 seed 6678 | top-3 ±5 s window (Δ=5) | 0.868 ± 0.099 | 0.862 | 0.854 | 73.9 | 82.1 | 80.1 | 80.1 |
| run 1 features, Stage 2 seed 6678 | top-3 per video (Δ=∞) | 0.871 ± 0.114 | 0.863 | 0.855 | 42.3 | 54.6 | 53.3 | 52.1 |
| run 1 features, Stage 2 seed 7678 | camera01 | 0.850 ± 0.109 | 0.846 | 0.843 | 37.0 | 50.8 | 48.6 | 48.1 |
| run 1 features, Stage 2 seed 7678 | camera02 | 0.706 ± 0.147 | 0.712 | 0.671 | 19.9 | 26.7 | 22.7 | 19.5 |
| run 1 features, Stage 2 seed 7678 | camera03 | 0.904 ± 0.043 | 0.905 | 0.901 | 30.9 | 45.5 | 45.5 | 43.6 |
| run 1 features, Stage 2 seed 7678 | camera04 | 0.871 ± 0.120 | 0.875 | 0.859 | 34.7 | 47.3 | 46.9 | 45.5 |
| run 1 features, Stage 2 seed 7678 | camera05 | 0.914 ± 0.043 | 0.915 | 0.910 | 21.4 | 34.0 | 33.6 | 32.6 |
| run 1 features, Stage 2 seed 7678 | top-3 per frame (Δ=0) | 0.884 ± 0.077 | 0.885 | 0.874 | 36.3 | 49.6 | 49.2 | 46.3 |
| run 1 features, Stage 2 seed 7678 | top-3 ±5 s window (Δ=5) | 0.884 ± 0.075 | 0.885 | 0.874 | 66.4 | 76.3 | 75.6 | 73.9 |
| run 1 features, Stage 2 seed 7678 | top-3 per video (Δ=∞) | 0.923 ± 0.044 | 0.923 | 0.919 | 41.6 | 55.7 | 55.7 | 54.2 |

*OOD zero-shot (Exp. B)*

| Refit | Method | Mean fold acc. ± SD | Frame acc. | Macro F1 | Edit | F1@10 | F1@25 | F1@50 |
|---|---|---|---|---|---|---|---|---|
| run 1 features, Stage 2 seed 6678 | camera01 | 0.791 ± 0.167 | 0.791 | 0.795 | 19.1 | 30.3 | 29.7 | 25.8 |
| run 1 features, Stage 2 seed 6678 | camera02 | 0.791 ± 0.166 | 0.791 | 0.813 | 18.6 | 28.7 | 28.5 | 24.9 |
| run 1 features, Stage 2 seed 6678 | camera03 | 0.915 ± 0.035 | 0.915 | 0.911 | 24.6 | 37.8 | 37.8 | 37.2 |
| run 1 features, Stage 2 seed 6678 | camera04 | 0.861 ± 0.080 | 0.861 | 0.830 | 14.5 | 24.5 | 24.5 | 23.6 |
| run 1 features, Stage 2 seed 6678 | camera05 | 0.873 ± 0.028 | 0.873 | 0.851 | 13.5 | 23.5 | 22.8 | 19.3 |
| run 1 features, Stage 2 seed 6678 | top-3 per frame (Δ=0) | 0.904 ± 0.066 | 0.904 | 0.891 | 18.6 | 30.4 | 30.4 | 28.9 |
| run 1 features, Stage 2 seed 6678 | top-3 ±5 s window (Δ=5) | 0.905 ± 0.066 | 0.905 | 0.893 | 34.6 | 50.2 | 49.3 | 47.7 |
| run 1 features, Stage 2 seed 6678 | top-3 per video (Δ=∞) | 0.923 ± 0.047 | 0.923 | 0.908 | 32.0 | 43.4 | 42.9 | 42.4 |
| run 1 features, Stage 2 seed 7678 | camera01 | 0.786 ± 0.145 | 0.786 | 0.783 | 17.2 | 27.1 | 26.1 | 21.2 |
| run 1 features, Stage 2 seed 7678 | camera02 | 0.783 ± 0.165 | 0.783 | 0.801 | 12.3 | 20.9 | 20.2 | 17.6 |
| run 1 features, Stage 2 seed 7678 | camera03 | 0.925 ± 0.038 | 0.925 | 0.916 | 28.1 | 41.0 | 41.0 | 39.4 |
| run 1 features, Stage 2 seed 7678 | camera04 | 0.861 ± 0.050 | 0.861 | 0.824 | 11.5 | 20.5 | 19.5 | 17.5 |
| run 1 features, Stage 2 seed 7678 | camera05 | 0.864 ± 0.072 | 0.864 | 0.837 | 21.4 | 31.7 | 31.7 | 26.3 |
| run 1 features, Stage 2 seed 7678 | top-3 per frame (Δ=0) | 0.925 ± 0.047 | 0.925 | 0.911 | 27.8 | 40.4 | 39.8 | 39.1 |
| run 1 features, Stage 2 seed 7678 | top-3 ±5 s window (Δ=5) | 0.926 ± 0.047 | 0.926 | 0.913 | 51.5 | 64.5 | 63.1 | 60.7 |
| run 1 features, Stage 2 seed 7678 | top-3 per video (Δ=∞) | 0.940 ± 0.039 | 0.940 | 0.928 | 30.5 | 43.1 | 43.1 | 42.3 |


</details>

<details>
<summary><b>Camera selection rate of the dynamic ensemble</b></summary>

Share of all votes per camera, in %. A uniform choice would give every camera 20 %.

| Setting | Mode | Run | camera01 | camera02 | camera03 | camera04 | camera05 |
|---|---|---|---|---|---|---|---|
| In-domain (Exp. A) | per frame (Δ=0) | run 1 (1234 / 5678) | 19.6 | 15.7 | 18.2 | 22.8 | 23.6 |
| In-domain (Exp. A) | per frame (Δ=0) | run 2 (2234 / 6678) | 20.7 | 13.0 | 20.1 | 23.6 | 22.7 |
| In-domain (Exp. A) | per frame (Δ=0) | run 3 (3234 / 7678) | 20.6 | 16.1 | 20.8 | 21.5 | 21.1 |
| In-domain (Exp. A) | per frame (Δ=0) | run 1 features, Stage 2 seed 6678 | 18.3 | 16.2 | 20.2 | 22.0 | 23.2 |
| In-domain (Exp. A) | per frame (Δ=0) | run 1 features, Stage 2 seed 7678 | 21.1 | 12.9 | 19.1 | 24.3 | 22.6 |
| In-domain (Exp. A) | ±5 s window (Δ=5) | run 1 (1234 / 5678) | 19.6 | 15.6 | 18.2 | 23.0 | 23.6 |
| In-domain (Exp. A) | ±5 s window (Δ=5) | run 2 (2234 / 6678) | 20.6 | 12.9 | 20.2 | 23.6 | 22.7 |
| In-domain (Exp. A) | ±5 s window (Δ=5) | run 3 (3234 / 7678) | 20.6 | 16.1 | 20.9 | 21.4 | 21.0 |
| In-domain (Exp. A) | ±5 s window (Δ=5) | run 1 features, Stage 2 seed 6678 | 18.3 | 16.2 | 20.2 | 22.1 | 23.2 |
| In-domain (Exp. A) | ±5 s window (Δ=5) | run 1 features, Stage 2 seed 7678 | 21.0 | 12.9 | 19.1 | 24.5 | 22.5 |
| In-domain (Exp. A) | per video (Δ=∞) | run 1 (1234 / 5678) | 24.5 | 0.0 | 29.8 | 28.7 | 16.9 |
| In-domain (Exp. A) | per video (Δ=∞) | run 2 (2234 / 6678) | 29.4 | 8.8 | 19.1 | 16.6 | 26.1 |
| In-domain (Exp. A) | per video (Δ=∞) | run 3 (3234 / 7678) | 25.8 | 11.9 | 16.9 | 16.6 | 28.7 |
| In-domain (Exp. A) | per video (Δ=∞) | run 1 features, Stage 2 seed 6678 | 29.4 | 13.4 | 15.1 | 29.8 | 12.3 |
| In-domain (Exp. A) | per video (Δ=∞) | run 1 features, Stage 2 seed 7678 | 24.5 | 8.3 | 28.6 | 25.2 | 13.4 |
| OOD zero-shot (Exp. B) | per frame (Δ=0) | run 1 (1234 / 5678) | 14.8 | 18.2 | 23.9 | 19.7 | 23.5 |
| OOD zero-shot (Exp. B) | per frame (Δ=0) | run 2 (2234 / 6678) | 12.3 | 16.6 | 27.3 | 21.6 | 22.3 |
| OOD zero-shot (Exp. B) | per frame (Δ=0) | run 3 (3234 / 7678) | 14.9 | 16.5 | 27.5 | 20.8 | 20.2 |
| OOD zero-shot (Exp. B) | per frame (Δ=0) | run 1 features, Stage 2 seed 6678 | 16.6 | 18.3 | 22.4 | 21.5 | 21.2 |
| OOD zero-shot (Exp. B) | per frame (Δ=0) | run 1 features, Stage 2 seed 7678 | 15.0 | 16.7 | 25.0 | 20.7 | 22.6 |
| OOD zero-shot (Exp. B) | ±5 s window (Δ=5) | run 1 (1234 / 5678) | 14.8 | 18.1 | 23.9 | 19.7 | 23.4 |
| OOD zero-shot (Exp. B) | ±5 s window (Δ=5) | run 2 (2234 / 6678) | 12.3 | 16.6 | 27.3 | 21.5 | 22.2 |
| OOD zero-shot (Exp. B) | ±5 s window (Δ=5) | run 3 (3234 / 7678) | 14.9 | 16.5 | 27.5 | 20.8 | 20.2 |
| OOD zero-shot (Exp. B) | ±5 s window (Δ=5) | run 1 features, Stage 2 seed 6678 | 16.6 | 18.3 | 22.3 | 21.6 | 21.1 |
| OOD zero-shot (Exp. B) | ±5 s window (Δ=5) | run 1 features, Stage 2 seed 7678 | 15.0 | 16.7 | 25.0 | 20.7 | 22.5 |
| OOD zero-shot (Exp. B) | per video (Δ=∞) | run 1 (1234 / 5678) | 8.3 | 20.8 | 29.2 | 16.7 | 25.0 |
| OOD zero-shot (Exp. B) | per video (Δ=∞) | run 2 (2234 / 6678) | 20.8 | 16.7 | 33.3 | 12.5 | 16.7 |
| OOD zero-shot (Exp. B) | per video (Δ=∞) | run 3 (3234 / 7678) | 16.7 | 20.8 | 33.3 | 8.3 | 20.8 |
| OOD zero-shot (Exp. B) | per video (Δ=∞) | run 1 features, Stage 2 seed 6678 | 12.5 | 20.8 | 29.2 | 20.8 | 16.7 |
| OOD zero-shot (Exp. B) | per video (Δ=∞) | run 1 features, Stage 2 seed 7678 | 16.7 | 25.0 | 29.2 | 4.2 | 25.0 |

</details>

<details>
<summary><b>Per-class F1, precision and recall</b></summary>

**Per-class F1, In-domain (Exp. A), mean ± SD over the three full runs**

| Method | Room_Prep | Patient_Entry | Sterile_Draping | Microsurgery | Emergence |
|---|---|---|---|---|---|
| camera01 | 0.963 ± 0.003 | 0.846 ± 0.027 | 0.760 ± 0.016 | 0.924 ± 0.017 | 0.691 ± 0.022 |
| camera02 | 0.800 ± 0.050 | 0.583 ± 0.005 | 0.613 ± 0.031 | 0.940 ± 0.035 | 0.485 ± 0.015 |
| camera03 | 0.958 ± 0.008 | 0.868 ± 0.020 | 0.836 ± 0.005 | 0.941 ± 0.018 | 0.828 ± 0.065 |
| camera04 | 0.950 ± 0.012 | 0.854 ± 0.009 | 0.788 ± 0.018 | 0.936 ± 0.024 | 0.710 ± 0.038 |
| camera05 | 0.964 ± 0.009 | 0.882 ± 0.040 | 0.796 ± 0.086 | 0.958 ± 0.003 | 0.770 ± 0.126 |
| top-3 per frame (Δ=0) | 0.954 ± 0.017 | 0.844 ± 0.019 | 0.768 ± 0.019 | 0.963 ± 0.003 | 0.741 ± 0.036 |
| top-3 ±5 s window (Δ=5) | 0.954 ± 0.018 | 0.844 ± 0.018 | 0.768 ± 0.018 | 0.963 ± 0.003 | 0.741 ± 0.036 |
| top-3 per video (Δ=∞) | 0.966 ± 0.003 | 0.877 ± 0.032 | 0.797 ± 0.061 | 0.962 ± 0.003 | 0.778 ± 0.099 |

Per-class precision / recall, In-domain (Exp. A), mean over the three full runs:

| Method | Room_Prep P / R | Patient_Entry P / R | Sterile_Draping P / R | Microsurgery P / R | Emergence P / R |
|---|---|---|---|---|---|
| camera01 | 0.928 / 1.000 | 0.924 / 0.781 | 0.816 / 0.712 | 0.976 / 0.879 | 0.551 / 0.929 |
| camera02 | 0.891 / 0.728 | 0.891 / 0.434 | 0.673 / 0.566 | 0.967 / 0.915 | 0.345 / 0.815 |
| camera03 | 0.920 / 0.998 | 0.926 / 0.816 | 0.843 / 0.830 | 0.961 / 0.924 | 0.754 / 0.922 |
| camera04 | 0.907 / 0.998 | 0.941 / 0.781 | 0.837 / 0.745 | 0.961 / 0.913 | 0.593 / 0.892 |
| camera05 | 0.932 / 0.999 | 0.942 / 0.831 | 0.861 / 0.745 | 0.967 / 0.950 | 0.677 / 0.920 |
| top-3 per frame (Δ=0) | 0.929 / 0.981 | 0.945 / 0.762 | 0.828 / 0.717 | 0.977 / 0.950 | 0.607 / 0.952 |
| top-3 ±5 s window (Δ=5) | 0.929 / 0.981 | 0.945 / 0.763 | 0.826 / 0.717 | 0.976 / 0.950 | 0.608 / 0.951 |
| top-3 per video (Δ=∞) | 0.934 / 1.000 | 0.961 / 0.808 | 0.837 / 0.765 | 0.977 / 0.948 | 0.684 / 0.931 |

**Per-class F1, OOD zero-shot (Exp. B), mean ± SD over the three full runs**

| Method | Room_Prep | Patient_Entry | Sterile_Draping | Microsurgery | Emergence |
|---|---|---|---|---|---|
| camera01 | 0.951 ± 0.019 | 0.801 ± 0.033 | 0.749 ± 0.100 | 0.908 ± 0.053 | 0.604 ± 0.101 |
| camera02 | 0.904 ± 0.009 | 0.843 ± 0.024 | 0.857 ± 0.030 | 0.835 ± 0.027 | 0.678 ± 0.020 |
| camera03 | 0.956 ± 0.006 | 0.898 ± 0.023 | 0.888 ± 0.019 | 0.960 ± 0.009 | 0.932 ± 0.022 |
| camera04 | 0.937 ± 0.016 | 0.720 ± 0.060 | 0.816 ± 0.051 | 0.953 ± 0.025 | 0.688 ± 0.016 |
| camera05 | 0.933 ± 0.027 | 0.796 ± 0.055 | 0.691 ± 0.083 | 0.983 ± 0.002 | 0.679 ± 0.074 |
| top-3 per frame (Δ=0) | 0.950 ± 0.008 | 0.884 ± 0.036 | 0.843 ± 0.044 | 0.950 ± 0.025 | 0.793 ± 0.026 |
| top-3 ±5 s window (Δ=5) | 0.950 ± 0.008 | 0.883 ± 0.036 | 0.842 ± 0.044 | 0.950 ± 0.025 | 0.794 ± 0.027 |
| top-3 per video (Δ=∞) | 0.945 ± 0.012 | 0.884 ± 0.033 | 0.890 ± 0.050 | 0.960 ± 0.023 | 0.854 ± 0.057 |

Per-class precision / recall, OOD zero-shot (Exp. B), mean over the three full runs:

| Method | Room_Prep P / R | Patient_Entry P / R | Sterile_Draping P / R | Microsurgery P / R | Emergence P / R |
|---|---|---|---|---|---|
| camera01 | 0.908 / 1.000 | 0.753 / 0.861 | 0.898 / 0.651 | 0.992 / 0.840 | 0.491 / 0.792 |
| camera02 | 0.851 / 0.964 | 0.906 / 0.790 | 0.874 / 0.841 | 0.987 / 0.724 | 0.526 / 0.952 |
| camera03 | 0.915 / 1.000 | 0.867 / 0.932 | 0.942 / 0.841 | 0.954 / 0.966 | 0.925 / 0.940 |
| camera04 | 0.883 / 0.997 | 0.711 / 0.730 | 0.869 / 0.775 | 0.961 / 0.946 | 0.659 / 0.724 |
| camera05 | 0.876 / 1.000 | 0.877 / 0.734 | 0.857 / 0.581 | 0.991 / 0.976 | 0.559 / 0.863 |
| top-3 per frame (Δ=0) | 0.904 / 1.000 | 0.900 / 0.871 | 0.924 / 0.776 | 0.987 / 0.917 | 0.683 / 0.946 |
| top-3 ±5 s window (Δ=5) | 0.906 / 1.000 | 0.899 / 0.870 | 0.923 / 0.776 | 0.986 / 0.917 | 0.684 / 0.946 |
| top-3 per video (Δ=∞) | 0.896 / 1.000 | 0.896 / 0.875 | 0.935 / 0.853 | 0.985 / 0.936 | 0.781 / 0.946 |


</details>

<details>
<summary><b>Per fold: accuracy, Edit, F1@50 and number of predicted segments</b></summary>

Fold k tests Run k+1 (in-domain) or applies the fold-k model to Run 9 (OOD).

**In-domain (Exp. A), frame accuracy**

| Run | Method | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | fold 6 | fold 7 |
|---|---|---|---|---|---|---|---|---|---|
| run 1 (1234 / 5678) | camera01 | 0.786 | 0.779 | 0.930 | 0.920 | 0.959 | 0.710 | 0.949 | 0.744 |
| run 1 (1234 / 5678) | camera02 | 0.710 | 0.882 | 0.725 | 0.445 | 0.915 | 0.566 | 0.824 | 0.631 |
| run 1 (1234 / 5678) | camera03 | 0.815 | 0.871 | 0.955 | 0.906 | 0.915 | 0.924 | 0.851 | 0.930 |
| run 1 (1234 / 5678) | camera04 | 0.782 | 0.959 | 0.941 | 0.734 | 0.966 | 0.795 | 0.913 | 0.899 |
| run 1 (1234 / 5678) | camera05 | 0.888 | 0.967 | 0.902 | 0.934 | 0.954 | 0.920 | 0.872 | 0.956 |
| run 1 (1234 / 5678) | top-3 per frame (Δ=0) | 0.849 | 0.918 | 0.924 | 0.832 | 0.955 | 0.755 | 0.896 | 0.881 |
| run 1 (1234 / 5678) | top-3 ±5 s window (Δ=5) | 0.850 | 0.916 | 0.925 | 0.830 | 0.954 | 0.754 | 0.894 | 0.883 |
| run 1 (1234 / 5678) | top-3 per video (Δ=∞) | 0.787 | 0.959 | 0.944 | 0.911 | 0.961 | 0.929 | 0.909 | 0.938 |
| run 2 (2234 / 6678) | camera01 | 0.854 | 0.677 | 0.953 | 0.923 | 0.961 | 0.701 | 0.955 | 0.654 |
| run 2 (2234 / 6678) | camera02 | 0.746 | 0.741 | 0.507 | 0.416 | 0.927 | 0.705 | 0.844 | 0.678 |
| run 2 (2234 / 6678) | camera03 | 0.858 | 0.895 | 0.954 | 0.907 | 0.948 | 0.833 | 0.840 | 0.938 |
| run 2 (2234 / 6678) | camera04 | 0.878 | 0.617 | 0.962 | 0.904 | 0.945 | 0.680 | 0.920 | 0.854 |
| run 2 (2234 / 6678) | camera05 | 0.871 | 0.778 | 0.919 | 0.703 | 0.927 | 0.633 | 0.950 | 0.878 |
| run 2 (2234 / 6678) | top-3 per frame (Δ=0) | 0.855 | 0.892 | 0.960 | 0.937 | 0.939 | 0.677 | 0.949 | 0.723 |
| run 2 (2234 / 6678) | top-3 ±5 s window (Δ=5) | 0.854 | 0.895 | 0.959 | 0.938 | 0.939 | 0.677 | 0.950 | 0.724 |
| run 2 (2234 / 6678) | top-3 per video (Δ=∞) | 0.862 | 0.885 | 0.963 | 0.938 | 0.956 | 0.676 | 0.954 | 0.669 |
| run 3 (3234 / 7678) | camera01 | 0.859 | 0.881 | 0.899 | 0.929 | 0.936 | 0.712 | 0.854 | 0.761 |
| run 3 (3234 / 7678) | camera02 | 0.760 | 0.727 | 0.850 | 0.415 | 0.934 | 0.592 | 0.851 | 0.590 |
| run 3 (3234 / 7678) | camera03 | 0.872 | 0.731 | 0.961 | 0.797 | 0.941 | 0.903 | 0.958 | 0.822 |
| run 3 (3234 / 7678) | camera04 | 0.833 | 0.941 | 0.841 | 0.765 | 0.936 | 0.761 | 0.795 | 0.879 |
| run 3 (3234 / 7678) | camera05 | 0.876 | 0.899 | 0.948 | 0.678 | 0.952 | 0.779 | 0.967 | 0.936 |
| run 3 (3234 / 7678) | top-3 per frame (Δ=0) | 0.849 | 0.933 | 0.958 | 0.613 | 0.967 | 0.717 | 0.959 | 0.835 |
| run 3 (3234 / 7678) | top-3 ±5 s window (Δ=5) | 0.849 | 0.929 | 0.958 | 0.608 | 0.966 | 0.719 | 0.959 | 0.837 |
| run 3 (3234 / 7678) | top-3 per video (Δ=∞) | 0.852 | 0.950 | 0.963 | 0.691 | 0.962 | 0.710 | 0.955 | 0.897 |
| run 1 features, Stage 2 seed 6678 | camera01 | 0.844 | 0.770 | 0.951 | 0.940 | 0.958 | 0.651 | 0.951 | 0.734 |
| run 1 features, Stage 2 seed 6678 | camera02 | 0.774 | 0.869 | 0.729 | 0.526 | 0.946 | 0.525 | 0.780 | 0.619 |
| run 1 features, Stage 2 seed 6678 | camera03 | 0.849 | 0.798 | 0.950 | 0.912 | 0.947 | 0.888 | 0.884 | 0.872 |
| run 1 features, Stage 2 seed 6678 | camera04 | 0.867 | 0.931 | 0.966 | 0.778 | 0.970 | 0.746 | 0.908 | 0.820 |
| run 1 features, Stage 2 seed 6678 | camera05 | 0.909 | 0.946 | 0.918 | 0.950 | 0.952 | 0.900 | 0.837 | 0.847 |
| run 1 features, Stage 2 seed 6678 | top-3 per frame (Δ=0) | 0.856 | 0.910 | 0.950 | 0.936 | 0.951 | 0.690 | 0.908 | 0.746 |
| run 1 features, Stage 2 seed 6678 | top-3 ±5 s window (Δ=5) | 0.855 | 0.910 | 0.951 | 0.936 | 0.950 | 0.690 | 0.906 | 0.746 |
| run 1 features, Stage 2 seed 6678 | top-3 per video (Δ=∞) | 0.855 | 0.919 | 0.962 | 0.953 | 0.960 | 0.660 | 0.923 | 0.735 |
| run 1 features, Stage 2 seed 7678 | camera01 | 0.845 | 0.709 | 0.934 | 0.935 | 0.956 | 0.710 | 0.951 | 0.762 |
| run 1 features, Stage 2 seed 7678 | camera02 | 0.754 | 0.780 | 0.728 | 0.406 | 0.897 | 0.623 | 0.795 | 0.668 |
| run 1 features, Stage 2 seed 7678 | camera03 | 0.853 | 0.852 | 0.961 | 0.869 | 0.929 | 0.942 | 0.930 | 0.896 |
| run 1 features, Stage 2 seed 7678 | camera04 | 0.832 | 0.969 | 0.949 | 0.615 | 0.968 | 0.806 | 0.934 | 0.892 |
| run 1 features, Stage 2 seed 7678 | camera05 | 0.865 | 0.945 | 0.904 | 0.866 | 0.955 | 0.947 | 0.962 | 0.869 |
| run 1 features, Stage 2 seed 7678 | top-3 per frame (Δ=0) | 0.852 | 0.950 | 0.919 | 0.743 | 0.949 | 0.839 | 0.969 | 0.851 |
| run 1 features, Stage 2 seed 7678 | top-3 ±5 s window (Δ=5) | 0.851 | 0.948 | 0.914 | 0.746 | 0.949 | 0.843 | 0.970 | 0.852 |
| run 1 features, Stage 2 seed 7678 | top-3 per video (Δ=∞) | 0.852 | 0.959 | 0.956 | 0.875 | 0.952 | 0.939 | 0.962 | 0.888 |

**In-domain (Exp. A), Edit score**

| Run | Method | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | fold 6 | fold 7 |
|---|---|---|---|---|---|---|---|---|---|
| run 1 (1234 / 5678) | camera01 | 11.6 | 14.3 | 55.6 | 100.0 | 29.4 | 22.7 | 38.5 | 31.2 |
| run 1 (1234 / 5678) | camera02 | 9.3 | 9.6 | 29.4 | 14.3 | 13.5 | 23.8 | 41.7 | 25.0 |
| run 1 (1234 / 5678) | camera03 | 10.6 | 16.1 | 26.3 | 14.3 | 10.2 | 17.2 | 35.7 | 11.9 |
| run 1 (1234 / 5678) | camera04 | 27.8 | 21.7 | 55.6 | 19.2 | 23.8 | 10.6 | 15.6 | 27.8 |
| run 1 (1234 / 5678) | camera05 | 9.4 | 38.5 | 38.5 | 21.7 | 27.8 | 14.3 | 11.4 | 45.5 |
| run 1 (1234 / 5678) | top-3 per frame (Δ=0) | 55.6 | 55.6 | 71.4 | 33.3 | 38.5 | 8.8 | 22.7 | 41.7 |
| run 1 (1234 / 5678) | top-3 ±5 s window (Δ=5) | 71.4 | 100.0 | 71.4 | 71.4 | 71.4 | 18.5 | 83.3 | 62.5 |
| run 1 (1234 / 5678) | top-3 per video (Δ=∞) | 20.8 | 71.4 | 55.6 | 17.2 | 55.6 | 12.2 | 16.7 | 12.2 |
| run 2 (2234 / 6678) | camera01 | 100.0 | 26.3 | 45.5 | 25.0 | 55.6 | 18.5 | 55.6 | 16.7 |
| run 2 (2234 / 6678) | camera02 | 29.4 | 5.9 | 16.0 | 42.9 | 27.8 | 6.3 | 10.0 | 44.4 |
| run 2 (2234 / 6678) | camera03 | 71.4 | 11.1 | 45.5 | 18.5 | 21.7 | 11.6 | 41.7 | 12.8 |
| run 2 (2234 / 6678) | camera04 | 45.5 | 6.1 | 55.6 | 25.0 | 38.5 | 40.0 | 11.6 | 41.7 |
| run 2 (2234 / 6678) | camera05 | 29.4 | 9.3 | 18.5 | 35.7 | 100.0 | 18.5 | 38.5 | 35.7 |
| run 2 (2234 / 6678) | top-3 per frame (Δ=0) | 100.0 | 33.3 | 38.5 | 27.8 | 45.5 | 22.2 | 29.4 | 62.5 |
| run 2 (2234 / 6678) | top-3 ±5 s window (Δ=5) | 100.0 | 71.4 | 45.5 | 41.7 | 71.4 | 33.3 | 45.5 | 62.5 |
| run 2 (2234 / 6678) | top-3 per video (Δ=∞) | 26.3 | 14.3 | 100.0 | 83.3 | 71.4 | 50.0 | 45.5 | 45.5 |
| run 3 (3234 / 7678) | camera01 | 45.5 | 8.1 | 17.2 | 100.0 | 29.4 | 17.9 | 19.2 | 62.5 |
| run 3 (3234 / 7678) | camera02 | 31.2 | 25.0 | 21.7 | 29.4 | 21.7 | 14.7 | 35.7 | 60.0 |
| run 3 (3234 / 7678) | camera03 | 17.9 | 7.2 | 71.4 | 7.6 | 45.5 | 9.4 | 35.7 | 27.8 |
| run 3 (3234 / 7678) | camera04 | 27.8 | 19.2 | 20.0 | 16.7 | 41.7 | 10.0 | 8.3 | 25.0 |
| run 3 (3234 / 7678) | camera05 | 45.5 | 14.3 | 38.5 | 40.0 | 100.0 | 10.4 | 38.5 | 29.4 |
| run 3 (3234 / 7678) | top-3 per frame (Δ=0) | 71.4 | 26.3 | 38.5 | 9.4 | 45.5 | 31.2 | 83.3 | 11.9 |
| run 3 (3234 / 7678) | top-3 ±5 s window (Δ=5) | 100.0 | 33.3 | 55.6 | 29.4 | 100.0 | 41.7 | 83.3 | 31.2 |
| run 3 (3234 / 7678) | top-3 per video (Δ=∞) | 33.3 | 41.7 | 38.5 | 62.5 | 100.0 | 16.7 | 35.7 | 50.0 |
| run 1 features, Stage 2 seed 6678 | camera01 | 55.6 | 10.2 | 55.6 | 83.3 | 71.4 | 23.5 | 100.0 | 45.5 |
| run 1 features, Stage 2 seed 6678 | camera02 | 35.7 | 20.0 | 62.5 | 8.8 | 23.8 | 25.0 | 14.3 | 22.2 |
| run 1 features, Stage 2 seed 6678 | camera03 | 100.0 | 9.4 | 38.5 | 35.7 | 26.3 | 11.4 | 31.2 | 12.5 |
| run 1 features, Stage 2 seed 6678 | camera04 | 29.4 | 38.5 | 55.6 | 27.8 | 55.6 | 10.9 | 22.7 | 8.9 |
| run 1 features, Stage 2 seed 6678 | camera05 | 9.4 | 29.4 | 23.8 | 22.7 | 100.0 | 9.4 | 12.8 | 13.2 |
| run 1 features, Stage 2 seed 6678 | top-3 per frame (Δ=0) | 71.4 | 55.6 | 55.6 | 29.4 | 55.6 | 55.6 | 15.6 | 45.5 |
| run 1 features, Stage 2 seed 6678 | top-3 ±5 s window (Δ=5) | 100.0 | 100.0 | 71.4 | 71.4 | 71.4 | 55.6 | 50.0 | 71.4 |
| run 1 features, Stage 2 seed 6678 | top-3 per video (Δ=∞) | 100.0 | 23.8 | 45.5 | 55.6 | 55.6 | 12.1 | 12.2 | 33.3 |
| run 1 features, Stage 2 seed 7678 | camera01 | 71.4 | 10.9 | 25.0 | 38.5 | 45.5 | 16.7 | 38.5 | 50.0 |
| run 1 features, Stage 2 seed 7678 | camera02 | 18.5 | 8.2 | 41.7 | 20.8 | 15.2 | 8.1 | 7.9 | 38.5 |
| run 1 features, Stage 2 seed 7678 | camera03 | 71.4 | 29.4 | 23.8 | 23.8 | 29.4 | 23.8 | 25.0 | 20.8 |
| run 1 features, Stage 2 seed 7678 | camera04 | 19.2 | 55.6 | 55.6 | 8.8 | 71.4 | 15.6 | 35.7 | 15.6 |
| run 1 features, Stage 2 seed 7678 | camera05 | 8.8 | 23.8 | 29.4 | 8.5 | 21.7 | 23.8 | 41.7 | 13.2 |
| run 1 features, Stage 2 seed 7678 | top-3 per frame (Δ=0) | 71.4 | 38.5 | 21.7 | 19.2 | 23.8 | 8.5 | 71.4 | 35.7 |
| run 1 features, Stage 2 seed 7678 | top-3 ±5 s window (Δ=5) | 100.0 | 71.4 | 55.6 | 50.0 | 55.6 | 15.2 | 100.0 | 83.3 |
| run 1 features, Stage 2 seed 7678 | top-3 per video (Δ=∞) | 71.4 | 71.4 | 45.5 | 16.7 | 26.3 | 18.5 | 55.6 | 27.8 |

**In-domain (Exp. A), F1@50**

| Run | Method | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | fold 6 | fold 7 |
|---|---|---|---|---|---|---|---|---|---|
| run 1 (1234 / 5678) | camera01 | 16.7 | 15.0 | 71.4 | 100.0 | 45.5 | 29.6 | 55.6 | 38.1 |
| run 1 (1234 / 5678) | camera02 | 10.2 | 14.0 | 36.4 | 12.1 | 23.8 | 15.4 | 47.1 | 19.0 |
| run 1 (1234 / 5678) | camera03 | 15.4 | 22.2 | 41.7 | 20.0 | 18.5 | 29.4 | 52.6 | 21.3 |
| run 1 (1234 / 5678) | camera04 | 34.8 | 35.7 | 71.4 | 25.8 | 38.5 | 15.4 | 27.0 | 43.5 |
| run 1 (1234 / 5678) | camera05 | 13.8 | 55.6 | 55.6 | 35.7 | 43.5 | 20.0 | 16.3 | 62.5 |
| run 1 (1234 / 5678) | top-3 per frame (Δ=0) | 71.4 | 71.4 | 83.3 | 50.0 | 55.6 | 12.9 | 37.0 | 58.8 |
| run 1 (1234 / 5678) | top-3 ±5 s window (Δ=5) | 83.3 | 100.0 | 83.3 | 83.3 | 83.3 | 25.0 | 90.9 | 76.9 |
| run 1 (1234 / 5678) | top-3 per video (Δ=∞) | 27.6 | 83.3 | 71.4 | 29.4 | 71.4 | 17.4 | 28.6 | 21.7 |
| run 2 (2234 / 6678) | camera01 | 100.0 | 25.0 | 62.5 | 40.0 | 71.4 | 25.0 | 71.4 | 17.1 |
| run 2 (2234 / 6678) | camera02 | 36.4 | 6.7 | 20.0 | 33.3 | 43.5 | 9.5 | 14.5 | 42.9 |
| run 2 (2234 / 6678) | camera03 | 83.3 | 16.0 | 62.5 | 31.3 | 35.7 | 16.7 | 58.8 | 22.7 |
| run 2 (2234 / 6678) | camera04 | 62.5 | 9.2 | 71.4 | 40.0 | 55.6 | 53.3 | 20.8 | 58.8 |
| run 2 (2234 / 6678) | camera05 | 45.5 | 13.6 | 31.3 | 42.1 | 100.0 | 18.8 | 55.6 | 42.1 |
| run 2 (2234 / 6678) | top-3 per frame (Δ=0) | 100.0 | 50.0 | 55.6 | 43.5 | 62.5 | 34.8 | 45.5 | 46.2 |
| run 2 (2234 / 6678) | top-3 ±5 s window (Δ=5) | 100.0 | 83.3 | 62.5 | 58.8 | 83.3 | 47.1 | 62.5 | 46.2 |
| run 2 (2234 / 6678) | top-3 per video (Δ=∞) | 41.7 | 20.0 | 100.0 | 90.9 | 83.3 | 61.5 | 62.5 | 37.5 |
| run 3 (3234 / 7678) | camera01 | 62.5 | 11.9 | 23.5 | 100.0 | 45.5 | 24.2 | 32.3 | 61.5 |
| run 3 (3234 / 7678) | camera02 | 38.1 | 32.0 | 28.6 | 18.2 | 35.7 | 15.4 | 52.6 | 44.4 |
| run 3 (3234 / 7678) | camera03 | 30.3 | 10.8 | 83.3 | 11.3 | 62.5 | 13.8 | 52.6 | 34.8 |
| run 3 (3234 / 7678) | camera04 | 43.5 | 32.3 | 26.7 | 17.1 | 58.8 | 14.5 | 9.2 | 40.0 |
| run 3 (3234 / 7678) | camera05 | 62.5 | 20.0 | 55.6 | 53.3 | 100.0 | 15.1 | 55.6 | 45.5 |
| run 3 (3234 / 7678) | top-3 per frame (Δ=0) | 83.3 | 41.7 | 55.6 | 6.9 | 62.5 | 38.1 | 90.9 | 17.0 |
| run 3 (3234 / 7678) | top-3 ±5 s window (Δ=5) | 100.0 | 50.0 | 71.4 | 18.2 | 100.0 | 47.1 | 90.9 | 38.1 |
| run 3 (3234 / 7678) | top-3 per video (Δ=∞) | 50.0 | 58.8 | 55.6 | 61.5 | 100.0 | 22.9 | 52.6 | 66.7 |
| run 1 features, Stage 2 seed 6678 | camera01 | 71.4 | 18.5 | 71.4 | 90.9 | 83.3 | 36.4 | 100.0 | 50.0 |
| run 1 features, Stage 2 seed 6678 | camera02 | 42.1 | 26.7 | 61.5 | 6.5 | 38.5 | 16.0 | 20.0 | 17.4 |
| run 1 features, Stage 2 seed 6678 | camera03 | 100.0 | 13.8 | 55.6 | 52.6 | 41.7 | 16.3 | 47.6 | 22.2 |
| run 1 features, Stage 2 seed 6678 | camera04 | 45.5 | 55.6 | 71.4 | 34.8 | 71.4 | 15.7 | 37.0 | 13.1 |
| run 1 features, Stage 2 seed 6678 | camera05 | 13.8 | 45.5 | 38.5 | 37.0 | 100.0 | 13.8 | 18.2 | 18.6 |
| run 1 features, Stage 2 seed 6678 | top-3 per frame (Δ=0) | 83.3 | 71.4 | 71.4 | 45.5 | 71.4 | 57.1 | 27.0 | 50.0 |
| run 1 features, Stage 2 seed 6678 | top-3 ±5 s window (Δ=5) | 100.0 | 100.0 | 83.3 | 83.3 | 83.3 | 57.1 | 66.7 | 66.7 |
| run 1 features, Stage 2 seed 6678 | top-3 per video (Δ=∞) | 100.0 | 38.5 | 62.5 | 71.4 | 71.4 | 21.1 | 21.7 | 30.0 |
| run 1 features, Stage 2 seed 7678 | camera01 | 83.3 | 11.8 | 40.0 | 55.6 | 62.5 | 22.9 | 55.6 | 53.3 |
| run 1 features, Stage 2 seed 7678 | camera02 | 25.0 | 9.1 | 47.1 | 13.8 | 21.1 | 6.0 | 11.8 | 22.2 |
| run 1 features, Stage 2 seed 7678 | camera03 | 83.3 | 45.5 | 38.5 | 30.8 | 45.5 | 30.8 | 40.0 | 34.5 |
| run 1 features, Stage 2 seed 7678 | camera04 | 32.3 | 71.4 | 71.4 | 9.7 | 83.3 | 21.6 | 52.6 | 21.6 |
| run 1 features, Stage 2 seed 7678 | camera05 | 12.9 | 38.5 | 45.5 | 12.5 | 35.7 | 38.5 | 58.8 | 18.6 |
| run 1 features, Stage 2 seed 7678 | top-3 per frame (Δ=0) | 83.3 | 55.6 | 35.7 | 19.4 | 38.5 | 12.5 | 83.3 | 42.1 |
| run 1 features, Stage 2 seed 7678 | top-3 ±5 s window (Δ=5) | 100.0 | 83.3 | 71.4 | 53.3 | 71.4 | 21.1 | 100.0 | 90.9 |
| run 1 features, Stage 2 seed 7678 | top-3 per video (Δ=∞) | 83.3 | 83.3 | 62.5 | 22.9 | 41.7 | 25.0 | 71.4 | 43.5 |

**In-domain (Exp. A), number of predicted segments (ground truth: 5)**

| Run | Method | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | fold 6 | fold 7 |
|---|---|---|---|---|---|---|---|---|---|
| run 1 (1234 / 5678) | camera01 | 43 | 35 | 9 | 5 | 17 | 22 | 13 | 16 |
| run 1 (1234 / 5678) | camera02 | 54 | 52 | 17 | 28 | 37 | 21 | 12 | 16 |
| run 1 (1234 / 5678) | camera03 | 47 | 31 | 19 | 35 | 49 | 29 | 14 | 42 |
| run 1 (1234 / 5678) | camera04 | 18 | 23 | 9 | 26 | 21 | 47 | 32 | 18 |
| run 1 (1234 / 5678) | camera05 | 53 | 13 | 13 | 23 | 18 | 35 | 44 | 11 |
| run 1 (1234 / 5678) | top-3 per frame (Δ=0) | 9 | 9 | 7 | 15 | 13 | 57 | 22 | 12 |
| run 1 (1234 / 5678) | top-3 ±5 s window (Δ=5) | 7 | 5 | 7 | 7 | 7 | 27 | 6 | 8 |
| run 1 (1234 / 5678) | top-3 per video (Δ=∞) | 24 | 7 | 9 | 29 | 9 | 41 | 30 | 41 |
| run 2 (2234 / 6678) | camera01 | 5 | 19 | 11 | 20 | 9 | 27 | 9 | 30 |
| run 2 (2234 / 6678) | camera02 | 17 | 85 | 25 | 7 | 18 | 79 | 50 | 9 |
| run 2 (2234 / 6678) | camera03 | 7 | 45 | 11 | 27 | 23 | 43 | 12 | 39 |
| run 2 (2234 / 6678) | camera04 | 11 | 82 | 9 | 20 | 13 | 10 | 43 | 12 |
| run 2 (2234 / 6678) | camera05 | 17 | 54 | 27 | 14 | 5 | 27 | 13 | 14 |
| run 2 (2234 / 6678) | top-3 per frame (Δ=0) | 5 | 15 | 13 | 18 | 11 | 18 | 17 | 8 |
| run 2 (2234 / 6678) | top-3 ±5 s window (Δ=5) | 5 | 7 | 11 | 12 | 7 | 12 | 11 | 8 |
| run 2 (2234 / 6678) | top-3 per video (Δ=∞) | 19 | 35 | 5 | 6 | 7 | 8 | 11 | 11 |
| run 3 (3234 / 7678) | camera01 | 11 | 62 | 29 | 5 | 17 | 28 | 26 | 8 |
| run 3 (3234 / 7678) | camera02 | 16 | 20 | 23 | 17 | 23 | 34 | 14 | 4 |
| run 3 (3234 / 7678) | camera03 | 28 | 69 | 7 | 66 | 11 | 53 | 14 | 18 |
| run 3 (3234 / 7678) | camera04 | 18 | 26 | 25 | 30 | 12 | 50 | 60 | 20 |
| run 3 (3234 / 7678) | camera05 | 11 | 35 | 13 | 10 | 5 | 48 | 13 | 17 |
| run 3 (3234 / 7678) | top-3 per frame (Δ=0) | 7 | 19 | 13 | 53 | 11 | 16 | 6 | 42 |
| run 3 (3234 / 7678) | top-3 ±5 s window (Δ=5) | 5 | 15 | 9 | 17 | 5 | 12 | 6 | 16 |
| run 3 (3234 / 7678) | top-3 per video (Δ=∞) | 15 | 12 | 13 | 8 | 5 | 30 | 14 | 10 |
| run 1 features, Stage 2 seed 6678 | camera01 | 9 | 49 | 9 | 6 | 7 | 17 | 5 | 11 |
| run 1 features, Stage 2 seed 6678 | camera02 | 14 | 25 | 8 | 57 | 21 | 20 | 35 | 18 |
| run 1 features, Stage 2 seed 6678 | camera03 | 5 | 53 | 13 | 14 | 19 | 44 | 16 | 40 |
| run 1 features, Stage 2 seed 6678 | camera04 | 17 | 13 | 9 | 18 | 9 | 46 | 22 | 56 |
| run 1 features, Stage 2 seed 6678 | camera05 | 53 | 17 | 21 | 22 | 5 | 53 | 39 | 38 |
| run 1 features, Stage 2 seed 6678 | top-3 per frame (Δ=0) | 7 | 9 | 9 | 17 | 9 | 9 | 32 | 11 |
| run 1 features, Stage 2 seed 6678 | top-3 ±5 s window (Δ=5) | 5 | 5 | 7 | 7 | 7 | 9 | 10 | 7 |
| run 1 features, Stage 2 seed 6678 | top-3 per video (Δ=∞) | 5 | 21 | 11 | 9 | 9 | 33 | 41 | 15 |
| run 1 features, Stage 2 seed 7678 | camera01 | 7 | 46 | 20 | 13 | 11 | 30 | 13 | 10 |
| run 1 features, Stage 2 seed 7678 | camera02 | 27 | 61 | 12 | 24 | 33 | 62 | 63 | 13 |
| run 1 features, Stage 2 seed 7678 | camera03 | 7 | 17 | 21 | 21 | 17 | 21 | 20 | 24 |
| run 1 features, Stage 2 seed 7678 | camera04 | 26 | 9 | 9 | 57 | 7 | 32 | 14 | 32 |
| run 1 features, Stage 2 seed 7678 | camera05 | 57 | 21 | 17 | 59 | 23 | 21 | 12 | 38 |
| run 1 features, Stage 2 seed 7678 | top-3 per frame (Δ=0) | 7 | 13 | 23 | 26 | 21 | 59 | 7 | 14 |
| run 1 features, Stage 2 seed 7678 | top-3 ±5 s window (Δ=5) | 5 | 7 | 9 | 10 | 9 | 33 | 5 | 6 |
| run 1 features, Stage 2 seed 7678 | top-3 per video (Δ=∞) | 7 | 7 | 11 | 30 | 19 | 27 | 9 | 18 |

**OOD zero-shot (Exp. B), frame accuracy**

| Run | Method | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | fold 6 | fold 7 |
|---|---|---|---|---|---|---|---|---|---|
| run 1 (1234 / 5678) | camera01 | 0.903 | 0.940 | 0.834 | 0.911 | 0.841 | 0.477 | 0.569 | 0.879 |
| run 1 (1234 / 5678) | camera02 | 0.951 | 0.909 | 0.761 | 0.855 | 0.910 | 0.593 | 0.530 | 0.932 |
| run 1 (1234 / 5678) | camera03 | 0.934 | 0.974 | 0.904 | 0.915 | 0.810 | 0.958 | 0.945 | 0.921 |
| run 1 (1234 / 5678) | camera04 | 0.730 | 0.964 | 0.828 | 0.920 | 0.822 | 0.779 | 0.905 | 0.830 |
| run 1 (1234 / 5678) | camera05 | 0.828 | 0.884 | 0.842 | 0.844 | 0.879 | 0.900 | 0.919 | 0.909 |
| run 1 (1234 / 5678) | top-3 per frame (Δ=0) | 0.868 | 0.944 | 0.882 | 0.945 | 0.877 | 0.819 | 0.777 | 0.907 |
| run 1 (1234 / 5678) | top-3 ±5 s window (Δ=5) | 0.868 | 0.944 | 0.882 | 0.940 | 0.875 | 0.821 | 0.773 | 0.907 |
| run 1 (1234 / 5678) | top-3 per video (Δ=∞) | 0.964 | 0.947 | 0.888 | 0.954 | 0.862 | 0.661 | 0.958 | 0.917 |
| run 2 (2234 / 6678) | camera01 | 0.967 | 0.866 | 0.917 | 0.828 | 0.922 | 0.720 | 0.955 | 0.707 |
| run 2 (2234 / 6678) | camera02 | 0.959 | 0.918 | 0.592 | 0.942 | 0.445 | 0.858 | 0.947 | 0.868 |
| run 2 (2234 / 6678) | camera03 | 0.974 | 0.874 | 0.953 | 0.922 | 0.969 | 0.890 | 0.971 | 0.933 |
| run 2 (2234 / 6678) | camera04 | 0.911 | 0.841 | 0.946 | 0.866 | 0.831 | 0.696 | 0.857 | 0.908 |
| run 2 (2234 / 6678) | camera05 | 0.961 | 0.684 | 0.749 | 0.786 | 0.799 | 0.810 | 0.828 | 0.820 |
| run 2 (2234 / 6678) | top-3 per frame (Δ=0) | 0.956 | 0.965 | 0.878 | 0.972 | 0.957 | 0.789 | 0.967 | 0.733 |
| run 2 (2234 / 6678) | top-3 ±5 s window (Δ=5) | 0.956 | 0.962 | 0.875 | 0.973 | 0.960 | 0.788 | 0.967 | 0.734 |
| run 2 (2234 / 6678) | top-3 per video (Δ=∞) | 0.972 | 0.947 | 0.966 | 0.977 | 0.965 | 0.766 | 0.972 | 0.750 |
| run 3 (3234 / 7678) | camera01 | 0.795 | 0.867 | 0.885 | 0.778 | 0.844 | 0.721 | 0.487 | 0.706 |
| run 3 (3234 / 7678) | camera02 | 0.940 | 0.917 | 0.548 | 0.813 | 0.916 | 0.742 | 0.721 | 0.909 |
| run 3 (3234 / 7678) | camera03 | 0.908 | 0.963 | 0.931 | 0.955 | 0.953 | 0.970 | 0.937 | 0.921 |
| run 3 (3234 / 7678) | camera04 | 0.917 | 0.847 | 0.861 | 0.849 | 0.919 | 0.887 | 0.616 | 0.910 |
| run 3 (3234 / 7678) | camera05 | 0.871 | 0.875 | 0.808 | 0.746 | 0.913 | 0.784 | 0.949 | 0.871 |
| run 3 (3234 / 7678) | top-3 per frame (Δ=0) | 0.940 | 0.972 | 0.925 | 0.929 | 0.962 | 0.814 | 0.659 | 0.951 |
| run 3 (3234 / 7678) | top-3 ±5 s window (Δ=5) | 0.940 | 0.974 | 0.924 | 0.931 | 0.962 | 0.815 | 0.665 | 0.948 |
| run 3 (3234 / 7678) | top-3 per video (Δ=∞) | 0.970 | 0.971 | 0.910 | 0.946 | 0.965 | 0.919 | 0.931 | 0.922 |
| run 1 features, Stage 2 seed 6678 | camera01 | 0.955 | 0.891 | 0.912 | 0.921 | 0.784 | 0.510 | 0.573 | 0.784 |
| run 1 features, Stage 2 seed 6678 | camera02 | 0.922 | 0.922 | 0.661 | 0.895 | 0.901 | 0.600 | 0.527 | 0.900 |
| run 1 features, Stage 2 seed 6678 | camera03 | 0.928 | 0.969 | 0.923 | 0.876 | 0.867 | 0.898 | 0.952 | 0.903 |
| run 1 features, Stage 2 seed 6678 | camera04 | 0.870 | 0.906 | 0.876 | 0.961 | 0.841 | 0.698 | 0.922 | 0.815 |
| run 1 features, Stage 2 seed 6678 | camera05 | 0.840 | 0.877 | 0.862 | 0.831 | 0.891 | 0.910 | 0.902 | 0.867 |
| run 1 features, Stage 2 seed 6678 | top-3 per frame (Δ=0) | 0.952 | 0.953 | 0.920 | 0.952 | 0.958 | 0.796 | 0.885 | 0.812 |
| run 1 features, Stage 2 seed 6678 | top-3 ±5 s window (Δ=5) | 0.953 | 0.951 | 0.928 | 0.953 | 0.959 | 0.799 | 0.885 | 0.810 |
| run 1 features, Stage 2 seed 6678 | top-3 per video (Δ=∞) | 0.962 | 0.972 | 0.921 | 0.953 | 0.936 | 0.860 | 0.935 | 0.842 |
| run 1 features, Stage 2 seed 7678 | camera01 | 0.902 | 0.847 | 0.852 | 0.809 | 0.939 | 0.546 | 0.580 | 0.816 |
| run 1 features, Stage 2 seed 7678 | camera02 | 0.930 | 0.917 | 0.609 | 0.803 | 0.892 | 0.693 | 0.500 | 0.923 |
| run 1 features, Stage 2 seed 7678 | camera03 | 0.940 | 0.974 | 0.903 | 0.863 | 0.897 | 0.974 | 0.926 | 0.923 |
| run 1 features, Stage 2 seed 7678 | camera04 | 0.851 | 0.894 | 0.816 | 0.909 | 0.855 | 0.803 | 0.944 | 0.815 |
| run 1 features, Stage 2 seed 7678 | camera05 | 0.784 | 0.817 | 0.807 | 0.791 | 0.940 | 0.908 | 0.967 | 0.897 |
| run 1 features, Stage 2 seed 7678 | top-3 per frame (Δ=0) | 0.919 | 0.959 | 0.950 | 0.835 | 0.968 | 0.878 | 0.965 | 0.922 |
| run 1 features, Stage 2 seed 7678 | top-3 ±5 s window (Δ=5) | 0.924 | 0.960 | 0.949 | 0.837 | 0.971 | 0.880 | 0.965 | 0.922 |
| run 1 features, Stage 2 seed 7678 | top-3 per video (Δ=∞) | 0.964 | 0.975 | 0.959 | 0.933 | 0.960 | 0.854 | 0.955 | 0.918 |

**OOD zero-shot (Exp. B), Edit score**

| Run | Method | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | fold 6 | fold 7 |
|---|---|---|---|---|---|---|---|---|---|
| run 1 (1234 / 5678) | camera01 | 6.4 | 22.7 | 25.0 | 23.8 | 7.7 | 20.0 | 16.7 | 20.8 |
| run 1 (1234 / 5678) | camera02 | 35.7 | 27.8 | 7.6 | 10.6 | 14.3 | 45.5 | 13.8 | 11.6 |
| run 1 (1234 / 5678) | camera03 | 22.7 | 26.3 | 26.3 | 41.7 | 4.5 | 12.2 | 18.5 | 62.5 |
| run 1 (1234 / 5678) | camera04 | 4.8 | 15.2 | 12.8 | 14.7 | 7.9 | 5.7 | 7.7 | 14.3 |
| run 1 (1234 / 5678) | camera05 | 27.8 | 16.7 | 13.9 | 26.3 | 10.6 | 5.6 | 41.7 | 17.9 |
| run 1 (1234 / 5678) | top-3 per frame (Δ=0) | 10.0 | 50.0 | 15.2 | 13.2 | 9.3 | 19.2 | 4.8 | 62.5 |
| run 1 (1234 / 5678) | top-3 ±5 s window (Δ=5) | 25.0 | 83.3 | 41.7 | 31.2 | 16.7 | 50.0 | 15.6 | 83.3 |
| run 1 (1234 / 5678) | top-3 per video (Δ=∞) | 62.5 | 50.0 | 22.7 | 25.0 | 12.2 | 19.2 | 27.8 | 50.0 |
| run 2 (2234 / 6678) | camera01 | 35.7 | 20.8 | 16.7 | 6.8 | 20.0 | 7.1 | 17.2 | 12.2 |
| run 2 (2234 / 6678) | camera02 | 55.6 | 55.6 | 15.6 | 19.2 | 10.2 | 6.0 | 20.0 | 6.1 |
| run 2 (2234 / 6678) | camera03 | 71.4 | 20.0 | 20.8 | 15.6 | 26.3 | 10.2 | 17.9 | 45.5 |
| run 2 (2234 / 6678) | camera04 | 31.2 | 8.3 | 15.2 | 7.4 | 11.6 | 29.4 | 16.7 | 22.7 |
| run 2 (2234 / 6678) | camera05 | 19.2 | 12.8 | 10.2 | 15.6 | 4.5 | 20.8 | 18.5 | 18.5 |
| run 2 (2234 / 6678) | top-3 per frame (Δ=0) | 62.5 | 41.7 | 20.8 | 31.2 | 17.9 | 15.6 | 38.5 | 12.2 |
| run 2 (2234 / 6678) | top-3 ±5 s window (Δ=5) | 83.3 | 83.3 | 62.5 | 50.0 | 41.7 | 27.8 | 100.0 | 29.4 |
| run 2 (2234 / 6678) | top-3 per video (Δ=∞) | 55.6 | 41.7 | 71.4 | 35.7 | 38.5 | 33.3 | 26.3 | 16.1 |
| run 3 (3234 / 7678) | camera01 | 33.3 | 55.6 | 25.0 | 5.0 | 83.3 | 9.6 | 17.4 | 12.5 |
| run 3 (3234 / 7678) | camera02 | 20.8 | 22.7 | 12.8 | 11.9 | 71.4 | 12.8 | 7.2 | 23.8 |
| run 3 (3234 / 7678) | camera03 | 17.2 | 38.5 | 20.0 | 25.0 | 33.3 | 55.6 | 38.5 | 62.5 |
| run 3 (3234 / 7678) | camera04 | 20.8 | 7.8 | 11.4 | 26.3 | 8.5 | 5.3 | 8.5 | 10.0 |
| run 3 (3234 / 7678) | camera05 | 15.2 | 18.5 | 21.7 | 17.2 | 50.0 | 18.5 | 26.3 | 16.7 |
| run 3 (3234 / 7678) | top-3 per frame (Δ=0) | 41.7 | 71.4 | 33.3 | 16.7 | 45.5 | 41.7 | 7.9 | 21.7 |
| run 3 (3234 / 7678) | top-3 ±5 s window (Δ=5) | 45.5 | 71.4 | 45.5 | 71.4 | 100.0 | 62.5 | 26.3 | 45.5 |
| run 3 (3234 / 7678) | top-3 per video (Δ=∞) | 38.5 | 71.4 | 22.7 | 15.6 | 100.0 | 55.6 | 45.5 | 35.7 |
| run 1 features, Stage 2 seed 6678 | camera01 | 27.8 | 22.7 | 10.9 | 33.3 | 10.6 | 12.8 | 22.7 | 11.6 |
| run 1 features, Stage 2 seed 6678 | camera02 | 29.4 | 21.7 | 7.0 | 25.0 | 14.3 | 4.1 | 40.0 | 6.9 |
| run 1 features, Stage 2 seed 6678 | camera03 | 19.2 | 55.6 | 16.1 | 13.5 | 13.9 | 35.7 | 15.2 | 27.8 |
| run 1 features, Stage 2 seed 6678 | camera04 | 9.8 | 20.0 | 18.5 | 15.2 | 8.8 | 10.0 | 9.8 | 23.8 |
| run 1 features, Stage 2 seed 6678 | camera05 | 23.8 | 12.5 | 15.6 | 13.2 | 11.9 | 7.1 | 13.2 | 10.6 |
| run 1 features, Stage 2 seed 6678 | top-3 per frame (Δ=0) | 19.2 | 13.9 | 13.2 | 20.8 | 29.4 | 15.6 | 15.2 | 21.7 |
| run 1 features, Stage 2 seed 6678 | top-3 ±5 s window (Δ=5) | 20.8 | 21.7 | 35.7 | 31.2 | 55.6 | 20.8 | 45.5 | 45.5 |
| run 1 features, Stage 2 seed 6678 | top-3 per video (Δ=∞) | 41.7 | 100.0 | 25.0 | 27.8 | 11.1 | 10.2 | 23.8 | 16.1 |
| run 1 features, Stage 2 seed 7678 | camera01 | 19.2 | 9.1 | 19.2 | 7.0 | 11.1 | 23.8 | 35.7 | 12.2 |
| run 1 features, Stage 2 seed 7678 | camera02 | 11.6 | 15.2 | 7.6 | 7.4 | 9.4 | 8.5 | 25.0 | 13.9 |
| run 1 features, Stage 2 seed 7678 | camera03 | 31.2 | 38.5 | 16.1 | 13.9 | 11.6 | 71.4 | 16.7 | 25.0 |
| run 1 features, Stage 2 seed 7678 | camera04 | 11.9 | 14.7 | 9.1 | 8.6 | 12.5 | 10.6 | 10.4 | 13.9 |
| run 1 features, Stage 2 seed 7678 | camera05 | 55.6 | 15.2 | 6.1 | 15.6 | 9.6 | 8.8 | 50.0 | 10.6 |
| run 1 features, Stage 2 seed 7678 | top-3 per frame (Δ=0) | 16.7 | 27.8 | 41.7 | 13.2 | 15.6 | 8.3 | 71.4 | 27.8 |
| run 1 features, Stage 2 seed 7678 | top-3 ±5 s window (Δ=5) | 31.2 | 35.7 | 83.3 | 41.7 | 26.3 | 31.2 | 100.0 | 62.5 |
| run 1 features, Stage 2 seed 7678 | top-3 per video (Δ=∞) | 22.7 | 71.4 | 45.5 | 8.9 | 27.8 | 7.9 | 45.5 | 14.3 |

**OOD zero-shot (Exp. B), F1@50**

| Run | Method | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | fold 6 | fold 7 |
|---|---|---|---|---|---|---|---|---|---|
| run 1 (1234 / 5678) | camera01 | 9.6 | 29.6 | 32.0 | 30.8 | 11.4 | 13.3 | 22.9 | 27.6 |
| run 1 (1234 / 5678) | camera02 | 52.6 | 43.5 | 8.5 | 15.4 | 15.0 | 37.5 | 17.6 | 20.8 |
| run 1 (1234 / 5678) | camera03 | 37.0 | 41.7 | 41.7 | 58.8 | 5.2 | 21.7 | 31.3 | 76.9 |
| run 1 (1234 / 5678) | camera04 | 7.3 | 26.3 | 18.2 | 20.5 | 11.8 | 6.5 | 11.4 | 25.0 |
| run 1 (1234 / 5678) | camera05 | 34.8 | 28.6 | 19.5 | 33.3 | 15.4 | 10.5 | 58.8 | 24.2 |
| run 1 (1234 / 5678) | top-3 per frame (Δ=0) | 14.5 | 66.7 | 26.3 | 23.3 | 13.6 | 19.4 | 7.3 | 76.9 |
| run 1 (1234 / 5678) | top-3 ±5 s window (Δ=5) | 32.0 | 90.9 | 58.8 | 47.6 | 22.9 | 40.0 | 21.6 | 90.9 |
| run 1 (1234 / 5678) | top-3 per video (Δ=∞) | 76.9 | 66.7 | 37.0 | 40.0 | 17.4 | 19.4 | 43.5 | 66.7 |
| run 2 (2234 / 6678) | camera01 | 52.6 | 27.6 | 28.6 | 7.6 | 26.7 | 8.0 | 29.4 | 17.4 |
| run 2 (2234 / 6678) | camera02 | 71.4 | 71.4 | 21.6 | 32.3 | 3.7 | 6.7 | 33.3 | 9.2 |
| run 2 (2234 / 6678) | camera03 | 83.3 | 26.7 | 34.5 | 27.0 | 41.7 | 14.8 | 30.3 | 62.5 |
| run 2 (2234 / 6678) | camera04 | 38.1 | 12.3 | 15.8 | 8.2 | 12.5 | 27.3 | 22.9 | 37.0 |
| run 2 (2234 / 6678) | camera05 | 25.8 | 13.6 | 11.1 | 21.6 | 5.2 | 27.6 | 25.0 | 25.0 |
| run 2 (2234 / 6678) | top-3 per frame (Δ=0) | 76.9 | 58.8 | 27.6 | 47.6 | 30.3 | 21.6 | 55.6 | 17.4 |
| run 2 (2234 / 6678) | top-3 ±5 s window (Δ=5) | 90.9 | 90.9 | 61.5 | 66.7 | 58.8 | 34.8 | 100.0 | 36.4 |
| run 2 (2234 / 6678) | top-3 per video (Δ=∞) | 71.4 | 58.8 | 83.3 | 52.6 | 55.6 | 40.0 | 41.7 | 22.2 |
| run 3 (3234 / 7678) | camera01 | 40.0 | 57.1 | 32.0 | 5.7 | 72.7 | 10.5 | 21.4 | 17.8 |
| run 3 (3234 / 7678) | camera02 | 34.5 | 37.0 | 18.2 | 17.0 | 83.3 | 18.2 | 8.1 | 38.5 |
| run 3 (3234 / 7678) | camera03 | 29.4 | 55.6 | 33.3 | 40.0 | 50.0 | 71.4 | 55.6 | 76.9 |
| run 3 (3234 / 7678) | camera04 | 27.6 | 8.7 | 16.3 | 33.3 | 9.4 | 6.1 | 12.5 | 14.5 |
| run 3 (3234 / 7678) | camera05 | 21.1 | 25.0 | 28.6 | 17.6 | 66.7 | 18.8 | 33.3 | 22.9 |
| run 3 (3234 / 7678) | top-3 per frame (Δ=0) | 58.8 | 83.3 | 50.0 | 28.6 | 62.5 | 47.1 | 11.8 | 35.7 |
| run 3 (3234 / 7678) | top-3 ±5 s window (Δ=5) | 62.5 | 83.3 | 62.5 | 83.3 | 100.0 | 61.5 | 33.3 | 62.5 |
| run 3 (3234 / 7678) | top-3 per video (Δ=∞) | 55.6 | 83.3 | 29.6 | 27.0 | 100.0 | 71.4 | 62.5 | 52.6 |
| run 1 features, Stage 2 seed 6678 | camera01 | 43.5 | 29.6 | 19.6 | 50.0 | 15.4 | 9.1 | 22.2 | 16.7 |
| run 1 features, Stage 2 seed 6678 | camera02 | 45.5 | 35.7 | 7.9 | 32.0 | 20.0 | 4.8 | 40.0 | 13.0 |
| run 1 features, Stage 2 seed 6678 | camera03 | 32.3 | 71.4 | 27.8 | 23.8 | 19.5 | 52.6 | 26.3 | 43.5 |
| run 1 features, Stage 2 seed 6678 | camera04 | 14.3 | 33.3 | 31.3 | 26.3 | 12.9 | 14.5 | 17.9 | 38.5 |
| run 1 features, Stage 2 seed 6678 | camera05 | 30.8 | 17.8 | 21.6 | 14.0 | 17.0 | 10.7 | 23.3 | 19.2 |
| run 1 features, Stage 2 seed 6678 | top-3 per frame (Δ=0) | 32.3 | 24.4 | 23.3 | 34.5 | 45.5 | 21.6 | 21.1 | 28.6 |
| run 1 features, Stage 2 seed 6678 | top-3 ±5 s window (Δ=5) | 34.5 | 35.7 | 52.6 | 47.6 | 71.4 | 27.6 | 62.5 | 50.0 |
| run 1 features, Stage 2 seed 6678 | top-3 per video (Δ=∞) | 58.8 | 100.0 | 40.0 | 43.5 | 16.0 | 14.8 | 38.5 | 27.8 |
| run 1 features, Stage 2 seed 7678 | camera01 | 32.3 | 10.0 | 32.3 | 10.5 | 20.0 | 15.4 | 31.6 | 17.4 |
| run 1 features, Stage 2 seed 7678 | camera02 | 20.8 | 26.3 | 8.5 | 11.0 | 13.8 | 12.5 | 28.6 | 19.5 |
| run 1 features, Stage 2 seed 7678 | camera03 | 47.6 | 55.6 | 27.8 | 19.5 | 12.5 | 83.3 | 28.6 | 40.0 |
| run 1 features, Stage 2 seed 7678 | camera04 | 17.0 | 25.6 | 13.3 | 12.7 | 17.8 | 15.4 | 18.9 | 19.5 |
| run 1 features, Stage 2 seed 7678 | camera05 | 57.1 | 15.8 | 9.2 | 16.2 | 14.0 | 16.1 | 66.7 | 15.4 |
| run 1 features, Stage 2 seed 7678 | top-3 per frame (Δ=0) | 28.6 | 43.5 | 58.8 | 18.6 | 27.0 | 9.2 | 83.3 | 43.5 |
| run 1 features, Stage 2 seed 7678 | top-3 ±5 s window (Δ=5) | 47.6 | 52.6 | 90.9 | 47.1 | 41.7 | 28.6 | 100.0 | 76.9 |
| run 1 features, Stage 2 seed 7678 | top-3 per video (Δ=∞) | 37.0 | 83.3 | 62.5 | 13.1 | 43.5 | 11.8 | 62.5 | 25.0 |

**OOD zero-shot (Exp. B), number of predicted segments (ground truth: 5)**

| Run | Method | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | fold 6 | fold 7 |
|---|---|---|---|---|---|---|---|---|---|
| run 1 (1234 / 5678) | camera01 | 78 | 22 | 20 | 21 | 65 | 25 | 30 | 24 |
| run 1 (1234 / 5678) | camera02 | 14 | 18 | 66 | 47 | 35 | 11 | 29 | 43 |
| run 1 (1234 / 5678) | camera03 | 22 | 19 | 19 | 12 | 111 | 41 | 27 | 8 |
| run 1 (1234 / 5678) | camera04 | 105 | 33 | 39 | 34 | 63 | 87 | 65 | 35 |
| run 1 (1234 / 5678) | camera05 | 18 | 30 | 36 | 19 | 47 | 90 | 12 | 28 |
| run 1 (1234 / 5678) | top-3 per frame (Δ=0) | 50 | 10 | 33 | 38 | 54 | 26 | 104 | 8 |
| run 1 (1234 / 5678) | top-3 ±5 s window (Δ=5) | 20 | 6 | 12 | 16 | 30 | 10 | 32 | 6 |
| run 1 (1234 / 5678) | top-3 per video (Δ=∞) | 8 | 10 | 22 | 20 | 41 | 26 | 18 | 10 |
| run 2 (2234 / 6678) | camera01 | 14 | 24 | 30 | 74 | 25 | 70 | 29 | 41 |
| run 2 (2234 / 6678) | camera02 | 9 | 9 | 32 | 26 | 49 | 84 | 25 | 82 |
| run 2 (2234 / 6678) | camera03 | 7 | 25 | 24 | 32 | 19 | 49 | 28 | 11 |
| run 2 (2234 / 6678) | camera04 | 16 | 60 | 33 | 68 | 43 | 17 | 30 | 22 |
| run 2 (2234 / 6678) | camera05 | 26 | 39 | 49 | 32 | 111 | 24 | 27 | 27 |
| run 2 (2234 / 6678) | top-3 per frame (Δ=0) | 8 | 12 | 24 | 16 | 28 | 32 | 13 | 41 |
| run 2 (2234 / 6678) | top-3 ±5 s window (Δ=5) | 6 | 6 | 8 | 10 | 12 | 18 | 5 | 17 |
| run 2 (2234 / 6678) | top-3 per video (Δ=∞) | 9 | 12 | 7 | 14 | 13 | 15 | 19 | 31 |
| run 3 (3234 / 7678) | camera01 | 15 | 9 | 20 | 100 | 6 | 52 | 23 | 40 |
| run 3 (3234 / 7678) | camera02 | 24 | 22 | 39 | 42 | 7 | 39 | 69 | 21 |
| run 3 (3234 / 7678) | camera03 | 29 | 13 | 25 | 20 | 15 | 9 | 13 | 8 |
| run 3 (3234 / 7678) | camera04 | 24 | 64 | 44 | 19 | 59 | 94 | 59 | 50 |
| run 3 (3234 / 7678) | camera05 | 33 | 27 | 23 | 29 | 10 | 27 | 19 | 30 |
| run 3 (3234 / 7678) | top-3 per frame (Δ=0) | 12 | 7 | 15 | 30 | 11 | 12 | 63 | 23 |
| run 3 (3234 / 7678) | top-3 ±5 s window (Δ=5) | 11 | 7 | 11 | 7 | 5 | 8 | 19 | 11 |
| run 3 (3234 / 7678) | top-3 per video (Δ=∞) | 13 | 7 | 22 | 32 | 5 | 9 | 11 | 14 |
| run 1 features, Stage 2 seed 6678 | camera01 | 18 | 22 | 46 | 15 | 47 | 39 | 22 | 43 |
| run 1 features, Stage 2 seed 6678 | camera02 | 17 | 23 | 71 | 20 | 35 | 121 | 10 | 72 |
| run 1 features, Stage 2 seed 6678 | camera03 | 26 | 9 | 31 | 37 | 36 | 14 | 33 | 18 |
| run 1 features, Stage 2 seed 6678 | camera04 | 51 | 25 | 27 | 33 | 57 | 50 | 51 | 21 |
| run 1 features, Stage 2 seed 6678 | camera05 | 21 | 40 | 32 | 38 | 42 | 70 | 38 | 47 |
| run 1 features, Stage 2 seed 6678 | top-3 per frame (Δ=0) | 26 | 36 | 38 | 24 | 17 | 32 | 33 | 23 |
| run 1 features, Stage 2 seed 6678 | top-3 ±5 s window (Δ=5) | 24 | 23 | 14 | 16 | 9 | 24 | 11 | 11 |
| run 1 features, Stage 2 seed 6678 | top-3 per video (Δ=∞) | 12 | 5 | 20 | 18 | 45 | 49 | 21 | 31 |
| run 1 features, Stage 2 seed 7678 | camera01 | 26 | 55 | 26 | 71 | 45 | 21 | 14 | 41 |
| run 1 features, Stage 2 seed 7678 | camera02 | 43 | 33 | 66 | 68 | 53 | 59 | 16 | 36 |
| run 1 features, Stage 2 seed 7678 | camera03 | 16 | 13 | 31 | 36 | 43 | 7 | 30 | 20 |
| run 1 features, Stage 2 seed 7678 | camera04 | 42 | 34 | 55 | 58 | 40 | 47 | 48 | 36 |
| run 1 features, Stage 2 seed 7678 | camera05 | 9 | 33 | 82 | 32 | 52 | 57 | 10 | 47 |
| run 1 features, Stage 2 seed 7678 | top-3 per frame (Δ=0) | 30 | 18 | 12 | 38 | 32 | 60 | 7 | 18 |
| run 1 features, Stage 2 seed 7678 | top-3 ±5 s window (Δ=5) | 16 | 14 | 6 | 12 | 19 | 16 | 5 | 8 |
| run 1 features, Stage 2 seed 7678 | top-3 per video (Δ=∞) | 22 | 7 | 11 | 56 | 18 | 63 | 11 | 35 |


</details>

<details>
<summary><b>Stage-2 best validation accuracy per fold (collapse check)</b></summary>

A collapsed fold sits at ~0.2.

| Run | Camera | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | fold 6 | fold 7 |
|---|---|---|---|---|---|---|---|---|---|
| run 1 (1234 / 5678) | camera01 | 0.57 | 0.80 | 0.71 | 0.66 | 0.73 | 0.53 | 0.63 | 0.74 |
| run 1 (1234 / 5678) | camera02 | 0.44 | 0.74 | 0.71 | 0.62 | 0.69 | 0.53 | 0.63 | 0.71 |
| run 1 (1234 / 5678) | camera03 | 0.56 | 0.81 | 0.67 | 0.62 | 0.75 | 0.53 | 0.69 | 0.72 |
| run 1 (1234 / 5678) | camera04 | 0.58 | 0.78 | 0.73 | 0.66 | 0.70 | 0.58 | 0.69 | 0.77 |
| run 1 (1234 / 5678) | camera05 | 0.58 | 0.79 | 0.73 | 0.65 | 0.70 | 0.54 | 0.67 | 0.76 |
| run 2 (2234 / 6678) | camera01 | 0.70 | 0.77 | 0.57 | 0.69 | 0.79 | 0.70 | 0.49 | 0.64 |
| run 2 (2234 / 6678) | camera02 | 0.63 | 0.71 | 0.53 | 0.69 | 0.74 | 0.70 | 0.51 | 0.55 |
| run 2 (2234 / 6678) | camera03 | 0.73 | 0.80 | 0.55 | 0.69 | 0.78 | 0.70 | 0.62 | 0.58 |
| run 2 (2234 / 6678) | camera04 | 0.72 | 0.79 | 0.57 | 0.72 | 0.76 | 0.71 | 0.62 | 0.59 |
| run 2 (2234 / 6678) | camera05 | 0.71 | 0.80 | 0.57 | 0.66 | 0.78 | 0.70 | 0.59 | 0.61 |
| run 3 (3234 / 7678) | camera01 | 0.77 | 0.78 | 0.61 | 0.73 | 0.72 | 0.54 | 0.63 | 0.66 |
| run 3 (3234 / 7678) | camera02 | 0.69 | 0.76 | 0.53 | 0.69 | 0.73 | 0.53 | 0.74 | 0.61 |
| run 3 (3234 / 7678) | camera03 | 0.78 | 0.78 | 0.56 | 0.68 | 0.74 | 0.55 | 0.80 | 0.65 |
| run 3 (3234 / 7678) | camera04 | 0.77 | 0.77 | 0.59 | 0.70 | 0.70 | 0.54 | 0.82 | 0.62 |
| run 3 (3234 / 7678) | camera05 | 0.78 | 0.79 | 0.60 | 0.72 | 0.71 | 0.54 | 0.83 | 0.68 |
| run 1 features, Stage 2 seed 6678 | camera01 | 0.72 | 0.80 | 0.56 | 0.66 | 0.79 | 0.70 | 0.42 | 0.70 |
| run 1 features, Stage 2 seed 6678 | camera02 | 0.64 | 0.73 | 0.55 | 0.66 | 0.75 | 0.69 | 0.47 | 0.57 |
| run 1 features, Stage 2 seed 6678 | camera03 | 0.72 | 0.82 | 0.55 | 0.65 | 0.80 | 0.71 | 0.54 | 0.67 |
| run 1 features, Stage 2 seed 6678 | camera04 | 0.72 | 0.78 | 0.56 | 0.68 | 0.77 | 0.73 | 0.58 | 0.67 |
| run 1 features, Stage 2 seed 6678 | camera05 | 0.71 | 0.79 | 0.57 | 0.66 | 0.80 | 0.70 | 0.49 | 0.70 |
| run 1 features, Stage 2 seed 7678 | camera01 | 0.75 | 0.80 | 0.61 | 0.70 | 0.72 | 0.55 | 0.68 | 0.65 |
| run 1 features, Stage 2 seed 7678 | camera02 | 0.66 | 0.76 | 0.58 | 0.71 | 0.69 | 0.53 | 0.72 | 0.59 |
| run 1 features, Stage 2 seed 7678 | camera03 | 0.77 | 0.81 | 0.57 | 0.67 | 0.72 | 0.55 | 0.82 | 0.62 |
| run 1 features, Stage 2 seed 7678 | camera04 | 0.76 | 0.77 | 0.63 | 0.71 | 0.70 | 0.58 | 0.85 | 0.65 |
| run 1 features, Stage 2 seed 7678 | camera05 | 0.77 | 0.80 | 0.64 | 0.70 | 0.74 | 0.56 | 0.79 | 0.67 |

Minimum over all 200 folds: 0.42.

</details>

<details>
<summary><b>Previous release: constant-rate labels (superseded)</b></summary>

First release: labels mapped with the constant-rate estimate (≈ 7.73 fps), every 8th frame, one run, Stage 2 seed 5678 re-fitted on Stage-1 features of an earlier run. The last column is the change in frame accuracy from these numbers to the new mean over the three full runs.

**In-domain (Exp. A)**

| Method | Mean fold acc. ± SD | Frame acc. | Macro F1 | Edit | F1@10 | F1@25 | F1@50 | Δ acc. vs. new mean |
|---|---|---|---|---|---|---|---|---|
| camera01 | 0.874 ± 0.090 | 0.869 | 0.857 | 47.8 | 58.9 | 56.6 | 55.9 | -0.029 |
| camera02 | 0.735 ± 0.158 | 0.740 | 0.691 | 25.3 | 32.3 | 29.2 | 28.6 | -0.028 |
| camera03 | 0.899 ± 0.051 | 0.900 | 0.889 | 39.6 | 54.1 | 54.1 | 53.5 | -0.010 |
| camera04 | 0.868 ± 0.108 | 0.870 | 0.854 | 38.0 | 50.0 | 48.5 | 48.5 | -0.015 |
| camera05 | 0.892 ± 0.105 | 0.888 | 0.877 | 44.6 | 57.8 | 56.9 | 54.8 | -0.008 |
| top-3 per frame (Δ=0) | 0.891 ± 0.070 | 0.891 | 0.880 | 50.4 | 63.9 | 62.1 | 62.1 | -0.027 |
| top-3 ±5 s window (Δ=5) | 0.891 ± 0.071 | 0.891 | 0.881 | 75.5 | 84.5 | 82.4 | 82.4 | -0.028 |
| top-3 per video (Δ=∞) | 0.900 ± 0.080 | 0.898 | 0.889 | 66.5 | 75.8 | 74.8 | 74.8 | -0.016 |

**OOD zero-shot (Exp. B)**

| Method | Mean fold acc. ± SD | Frame acc. | Macro F1 | Edit | F1@10 | F1@25 | F1@50 | Δ acc. vs. new mean |
|---|---|---|---|---|---|---|---|---|
| camera01 | 0.936 ± 0.032 | 0.936 | 0.916 | 23.0 | 36.0 | 36.0 | 33.1 | -0.131 |
| camera02 | 0.939 ± 0.031 | 0.939 | 0.909 | 36.0 | 48.4 | 48.4 | 47.7 | -0.127 |
| camera03 | 0.965 ± 0.018 | 0.965 | 0.956 | 66.4 | 76.2 | 76.2 | 76.2 | -0.032 |
| camera04 | 0.902 ± 0.054 | 0.902 | 0.869 | 12.4 | 20.9 | 20.9 | 19.1 | -0.050 |
| camera05 | 0.886 ± 0.080 | 0.886 | 0.863 | 20.6 | 32.2 | 31.7 | 30.6 | -0.041 |
| top-3 per frame (Δ=0) | 0.956 ± 0.026 | 0.956 | 0.944 | 36.9 | 51.5 | 51.5 | 51.5 | -0.065 |
| top-3 ±5 s window (Δ=5) | 0.956 ± 0.027 | 0.956 | 0.945 | 61.0 | 74.3 | 74.3 | 74.3 | -0.065 |
| top-3 per video (Δ=∞) | 0.965 ± 0.020 | 0.965 | 0.956 | 57.0 | 69.8 | 69.8 | 69.8 | -0.048 |


</details>

### Labels and frame timing

The exports run at **7.48 fps** (one capture timestamp per frame in
`export_full/tables_timestamps.arrow`, identical for all five cameras), and the recordings continue
50–80 s after the last annotated second. The first release estimated the frame rate as
`n_frames / last annotated second` (≈ 7.73 fps), which placed every phase boundary late, by up to
~35 s at the start of Microsurgery. `vitrectomy/build_dataframe.py` now assigns each frame the label
at its real capture time and samples the frame nearest to each integer second (true 1 Hz; the
first release took every 8th frame, ≈ 1.07 s). Example, Run 3: Microsurgery starts at 1107 s in the
annotation; the old mapping put it at ≈ 1144 s, the new one at 1108 s (first sample ≥ 1107 s).

Dataset after the timestamp-exact build (identical for all five cameras; samples at 1 Hz;
-1 = before the first / after the last annotated second):

| Run | video_idx | fps (timestamps) | Recording [s] | Annotated [s] | Samples | Room_Prep | Patient_Entry | Sterile_Draping | Microsurgery | Emergence | Unlabeled | Labeled | Labeled, old build | Samples, old build |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 7.484 | 2212.8 | 116–2143 | 2213 | 214 | 527 | 524 | 527 | 236 | 185 | 2028 | 1959 | 2071 |
| 2 | 1 | 7.484 | 2179.8 | 142–2109 | 2180 | 214 | 406 | 417 | 688 | 242 | 213 | 1967 | 1902 | 2040 |
| 3 | 2 | 7.483 | 2029.0 | 127–1964 | 2030 | 227 | 363 | 391 | 601 | 255 | 193 | 1837 | 1775 | 1898 |
| 4 | 3 | 7.486 | 1926.6 | 105–1854 | 1927 | 220 | 343 | 403 | 567 | 216 | 178 | 1749 | 1700 | 1803 |
| 5 | 4 | 7.484 | 2513.1 | 82–2445 | 2514 | 230 | 360 | 708 | 759 | 307 | 150 | 2364 | 2273 | 2352 |
| 6 | 5 | 7.482 | 2513.0 | 167–2443 | 2514 | 243 | 307 | 645 | 797 | 284 | 238 | 2276 | 2190 | 2351 |
| 7 | 6 | 7.485 | 2036.9 | 95–1986 | 2037 | 206 | 282 | 461 | 718 | 224 | 146 | 1891 | 1814 | 1906 |
| 8 | 7 | 7.484 | 2573.0 | 88–2492 | 2574 | 198 | 318 | 497 | 1134 | 258 | 169 | 2405 | 2323 | 2408 |
| 9 (OOD) | 8 | 7.485 | 2764.2 | 128–2698 | 2765 | 191 | 301 | 569 | 1104 | 404 | 196 | 2569 | 2464 | 2587 |
| **Total** | | | | | **20754** | **1943** | **3207** | **4615** | **6895** | **2426** | **1668** | **19086** | **18400** | **19416** |

### Compute

One NVIDIA RTX PRO 6000 (Blackwell) per process. One fold of `run_expAB.sh` takes about 7 min
(Stage 1 incl. feature export ≈ 6.5 min, Stage 2 + evaluation ≈ 30 s). The full Experiment A + B
(5 cameras × 8 folds) took 2 h 41 min with two processes on two GPUs (cameras 01–02 and 03–05).
Runs 2 and 3 together took 9 h 43 min on the same two GPUs, slowed down by other jobs on the
shared CPUs (the feature export decodes JPEGs on the CPU). One extra Stage-2 seed over all
40 folds takes about 15 min on one GPU (≈ 20 s per fold).

## Pipeline

```
raw frames ──► build_dataframe ──► Stage 1: ResNet-50 ──► 2048-d features ──► Stage 2: MS-TCN ──► fold<k>_preds.pkl ──► voting / metrics
               (1 fps, labels)     (per frame)           (per video)          (causal, per video)   (y_true, y_pred, y_soft)
```

Training protocol:

| | Stage 1 (ResNet-50) | Stage 2 (MS-TCN) |
|---|---|---|
| Config | `modules/cnn/config/config_feature_extract_vitrectomy.yml` | `modules/mstcn/config/config_tcn_vitrectomy.yml` |
| Seed (run 1 / 2 / 3) | 1234 / 2234 / 3234 + fold | 5678 / 6678 / 7678 + fold |
| Early-stopping patience | 3 (default) | 30 |
| Epochs | 5 – 15 | 10 – 30 |
| Learning rate | 1e-4 | 7e-5 |

Stage 1 and Stage 2 use different seeds. `predictions/full_s1234_5678/` (run 1),
`predictions/full_s2234_6678/` (run 2) and `predictions/full_s3234_7678/` (run 3) each come from
one end-to-end `run_expAB.sh` run with these settings (both stages trained, all 8 folds × 5
cameras). `predictions/stage2only_s6678_on_s1234/` and `predictions/stage2only_s7678_on_s1234/`
re-train only Stage 2 on the
Stage-1 features of run 1 (`run_stage2_refit.sh`, see [Run](#run-training-from-raw-frames)).

### Setup

```bash
bash setup_env.sh              # creates venv_tecno/ and installs requirements.txt
source venv_tecno/bin/activate
```

### Data layout

The frames are not part of this repository. They are in the Bifocal-OR dataset on
[Hugging Face](https://huggingface.co/datasets/AngeloHenriques/Bifocal-OR) (gated access,
CC BY-NC 4.0). The phase annotations are included here (`annotations/`). The code expects the
layout of the raw capture:

```
data/raw/rec_*_Run_<n>/export_full/color/color_<frame>_<camera>.jpg
data/raw/rec_*_Run_<n>/export_full/tables_timestamps.arrow   # capture time of every frame
annotations/run01.csv..run09.csv        # phase_id,phase,start_s,end_s,duration_s (published HF labels)
```

The dataset stores the RGB frames of each run and room camera as one `.tar`
(`runs/runNN/room/color/cameraXX.tar`) and the frame timestamps as
`runs/runNN/room/timestamps.arrow`. This unpacks a local copy of the dataset into the layout
above. The folder names are the ones in the run list of `vitrectomy/build_dataframe.py`:

```bash
HF=/path/to/Bifocal-OR    # local copy of the Hugging Face dataset
RUNS=(rec_12-03-2026_11-25_Run_1 rec_12-03-2026_12-40_Run_2 rec_12-03-2026_14-02_Run_3
      rec_12-03-2026_14-52_Run_4 rec_13-03-2026_09-32_Run_5 rec_13-03-2026_10-42_Run_6
      rec_13-03-2026_13-26_Run_7 rec_13-03-2026_14-19_Run_8 rec_13-03-2026_15-37_Run_9)
for i in "${!RUNS[@]}"; do
  n=$(printf %02d $((i + 1)))
  dst=data/raw/${RUNS[$i]}/export_full
  mkdir -p "$dst/color"
  for c in 01 02 03 04 05; do
    tar -xf "$HF/runs/run$n/room/color/camera$c.tar" -C "$dst/color"
  done
  cp "$HF/runs/run$n/room/timestamps.arrow" "$dst/tables_timestamps.arrow"
done
```

Camera and phase names are defined in a single place, `utils/vitrectomy_constants.py`.
To adapt the pipeline to another multi-view dataset, edit that file and the run list in
`vitrectomy/build_dataframe.py`.

### Run (training from raw frames)

```bash
bash build_all_dataframes.sh        # -> data/vitrectomy/dataframes/vitrectomy_1fps_<camera>.pkl
bash run_expAB.sh                   # all cameras × 8 folds, in-domain + OOD (resumable)
bash run_expAB.sh camera03 -- 0 3   # camera / fold subset
```

`run_stage2_refit.sh` re-trains only Stage 2 on the Stage-1 features of an earlier
`run_expAB.sh` run (found via its `fold<k>_stage1.log`) and writes the same pickles. `SEED`
overrides the Stage-2 base seed on the command line, so the config file is never edited and
several seeds can run at the same time. In the same way, `SEED1` and `SEED2` set the Stage-1
and Stage-2 base seeds of `run_expAB.sh` / `run_loo_cv.sh`. The shipped predictions were
produced with:

```bash
bash build_all_dataframes.sh                       # needs pyarrow (requirements.txt)
OUTPUTS=outputs_exact bash run_expAB.sh            # run 1: seeds 1234 / 5678 (configs)
for P in "2234 6678" "3234 7678"; do               # runs 2 and 3: both stages re-trained
  read S1 S2 <<< "$P"
  SEED1=$S1 SEED2=$S2 OUTPUTS=outputs_exact/full_s${S1}_${S2} bash run_expAB.sh
done
for S in 6678 7678; do                             # Stage 2 only, on the features of run 1
  SEED=$S OUTPUTS=outputs_exact REFIT_DIR=outputs_exact/seed$S bash run_stage2_refit.sh
done
```

Two runs of `run_expAB.sh` must not train the same camera at the same time: Stage-1 output
folders are named by start time and camera. Split the cameras between processes instead.

With seed 5678 on the same features, `run_stage2_refit.sh` reproduces the `run_expAB.sh`
predictions (checked on camera03 / fold 0: identical labels, max. softmax difference 4e-4).

`run_loo_cv.sh` runs Stage 1 → Stage 2 → evaluation for a single camera. It passes the
Stage 1 feature directory to Stage 2 automatically. Results go to
`outputs/expAB_loo_cv_<camera>/`.

### Analysis

Works directly on the shipped predictions, no GPU and no data needed. Use
`--folds 0 1 2 3 4 5 6 7` (Experiment A has 8 folds; the default is 9).

```bash
R=predictions/full_s1234_5678     # or full_s2234_6678, full_s3234_7678, stage2only_s6678_on_s1234, ...
F="--root $R --pattern camera* --folds 0 1 2 3 4 5 6 7"

python evaluation/loo_voting.py compare-cameras --root $R --pattern 'camera*'
python evaluation/loo_voting.py dynamic  $F --windows 0 5 inf --out results
python evaluation/loo_voting.py pf-vs-pv $F
python evaluation/loo_voting.py dropout  $F
# add --ood to dynamic / pf-vs-pv / dropout for Experiment B

python evaluation/loo_aggregate.py --results_dir $R/camera03        # one camera, pooled metrics
python evaluation/loo_aggregate.py --results_dir $R/camera03 --ood
```

`pf-vs-pv` and `dropout` write their reports into `--root`, i.e. into `predictions/<run>/`.
Point `--root` to a copy if you want to keep that folder untouched.

`static` (hard vs. soft voting over all camera subsets) reads the single-camera
`run_loo_cv.sh` layout (`outputs/loo_cv_<camera>/`), not `predictions/`.

## Repository structure

```
train.py                 entry point; model/dataset/module classes are loaded from the YAML config
models/                  ResNet-50 encoder, multi-stage TCN
modules/                 Lightning modules + configs for Stage 1 and Stage 2
datasets/                vitrectomy datasets and LOO split logic
vitrectomy/              dataframe builder (frames + annotations -> 1 fps labels)
annotations/             phase annotations, Runs 1-9 (start/end second per phase)
evaluation/              inference, aggregation, segmental metrics, camera ensembling
utils/                   config parsing, metrics, dataset constants
predictions/             per-frame predictions: 3 full runs + 2 Stage-2-only refits (see below)
run_expAB.sh             Experiment A + B for all cameras
run_loo_cv.sh            Stage 1 -> Stage 2 -> evaluation for one camera
run_stage2_refit.sh      Stage 2 only, on existing Stage-1 features
build_all_dataframes.sh  frames + annotations -> dataframes
```

### `predictions/`

```
predictions/full_s1234_5678/camera0{1..5}/      run 1 (seeds 1234 / 5678)
    fold{0..7}_preds.pkl       Experiment A: held-out run of fold k (fold k = Run k+1)
    fold{0..7}_preds_ood.pkl   Experiment B: the model of fold k applied to Run 9
    loo_summary.txt            pooled metrics + confusion matrix, Experiment A
    loo_summary_ood.txt        same for Experiment B
predictions/full_s2234_6678/camera0{1..5}/      run 2 (seeds 2234 / 6678), same files
predictions/full_s3234_7678/camera0{1..5}/      run 3 (seeds 3234 / 7678), same files
predictions/stage2only_s6678_on_s1234/camera0{1..5}/   Stage 2 only (seed 6678) on the features of run 1
predictions/stage2only_s7678_on_s1234/camera0{1..5}/   Stage 2 only (seed 7678) on the features of run 1
```

Each pickle is a dict with `test_fold`, `y_true` `[N]` (labels 0–4, labeled frames only),
`y_pred` `[N]` (argmax of the last MS-TCN stage) and `y_soft` `[N, 5]` (softmax per frame).
Frames are at 1 fps. Phase indices: 0 Room_Prep, 1 Patient_Entry, 2 Sterile_Draping,
3 Microsurgery, 4 Emergence.

```python
import pickle
d = pickle.load(open("predictions/full_s1234_5678/camera03/fold0_preds.pkl", "rb"))
d["y_true"], d["y_pred"], d["y_soft"]
```

## Acknowledgements

Built on [TeCNO](https://github.com/tobiascz/TeCNO) by Czempiel et al. and distributed
under the same GPL-3.0 license. If you use this code, please cite the original work:

```bibtex
@inproceedings{czempiel2020,
  author    = {Tobias Czempiel and Magdalini Paschali and Matthias Keicher and
               Walter Simson and Hubertus Feussner and Seong Tae Kim and Nassir Navab},
  title     = {TeCNO: Surgical Phase Recognition with Multi-Stage Temporal Convolutional Networks},
  booktitle = {MICCAI 2020},
  series    = {LNCS},
  volume    = {12263},
  pages     = {343--352},
  publisher = {Springer},
  year      = {2020},
}
```
