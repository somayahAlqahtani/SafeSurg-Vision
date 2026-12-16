# SafeSurg-Vision

**Reliable Temporal and Evidential Critical View of Safety Verification**

SafeSurg-Vision studies automatic verification of the Critical View of Safety (CVS) in laparoscopic cholecystectomy from a *reliability* perspective. Instead of focusing only on classification accuracy, it asks three questions:

1. **Temporal stability** — does using short video context make predictions more stable across consecutive frames?
2. **Uncertainty reliability** — can evidential uncertainty flag wrong predictions better than standard confidence, including under smoke and blur?
3. **Computational efficiency** — how much do these reliability mechanisms cost at inference time?

<p align="center">
  <img src="assets/inference_workflow.png" width="90%" alt="SafeSurg-Vision inference workflow">
</p>

---

## Highlights

- Temporal modelling reduced frame-to-frame **flip rate by 14.5%** and **probability variation by 31.0%** compared with a frame-based baseline.
- Class-balanced Evidential Deep Learning raised **error-detection AUROC from 0.627 to 0.707** and reduced **AURC by 32.7%** relative to standard confidence.
- The evidential head adds **negligible overhead** once temporal modelling is in place.

## Models

Four configurations are compared to separate the effect of temporal context from the effect of evidential uncertainty.

| Model | Description |
|---|---|
| **A** – Frame baseline | Pretrained ResNet18 on the target frame only |
| **B** – Temporal | ResNet18 features from 5 consecutive frames → GRU (hidden 128) |
| **C** – Temporal + EDL | Model B backbone with an Evidential Deep Learning head |
| **D** – Temporal + Class-Balanced EDL | Model C with class-pooling loss and a learned adaptive Dirichlet prior |

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="Model architectures">
</p>

## Dataset

Experiments use [Endoscapes2023](https://github.com/CAMMA-public/Endoscapes) (201 laparoscopic cholecystectomy videos with CVS annotations), with the official video-level split:

| Split | Videos | 5-frame sequences |
|---|---|---|
| Train | 120 | 6,951 |
| Validation | 41 | 2,331 |
| Test | 40 | 1,796 |

CVS labels are the majority vote of three surgeon assessments. Each sample is a 5-frame sequence at 1 fps; the target is the label of the last frame.

<p align="center">
  <img src="assets/temporal_sequence.png" width="100%" alt="Example 5-frame input sequence">
</p>

> The dataset is **not** included in this repository. Please download it from the official source and follow its license.

## Results

Held-out test set, 1,796 matched target frames, threshold 0.5, macro-averaged over C1–C3.

| Model | mAP | Balanced Acc. | F1 | AUROC |
|---|---|---|---|---|
| A – Frame baseline | **0.490** | 0.678 | 0.493 | 0.753 |
| B – Temporal | 0.482 | **0.697** | **0.504** | **0.760** |
| C – Temporal + Vanilla EDL | 0.359 | 0.558 | 0.272 | 0.661 |
| D – Temporal + Class-Pooled EDL | 0.389 | 0.614 | 0.393 | 0.697 |

**Temporal stability (A → B):** flip rate 0.238 → 0.204, probability variation 0.207 → 0.143.

**Uncertainty reliability (B confidence → D evidential uncertainty):** error-detection AUROC 0.627 → 0.707, AURC 0.235 → 0.158.

**Efficiency (single NVIDIA T4):**

| Model | Params (M) | Latency (ms) | Throughput (FPS) | Peak GPU Mem (MB) |
|---|---|---|---|---|
| A | 11.31 | 6.66 | 150.2 | 437.7 |
| B | 11.44 | 42.62 | 23.5 | 522.0 |
| C | 11.44 | 42.87 | 23.3 | 522.0 |
| D | 11.44 | 42.72 | 23.4 | 522.0 |

**Robustness:** Model D's uncertainty advantage holds under Gaussian blur but reverses under moderate-to-heavy synthetic smoke, which points to smoke-aware calibration as future work.

<p align="center">
  <img src="assets/qualitative_results.png" width="100%" alt="Qualitative comparison of Model B and Model D">
</p>

### Limitations

Model D trades some classification performance (mAP 0.389 vs 0.482 for Model B) for better uncertainty. The CVS criteria are highly imbalanced (11–18% positive), the EDL prior weight and annealing schedule were not systematically tuned, and results come from a single dataset.

## Repository Structure

```
SafeSurg-Vision/
├── notebooks/
│   ├── 01_training_and_experiments.ipynb   # Data pipeline, training of Models A–D, RQ1–RQ3, degradation suite
│   └── 02_final_evaluation.ipynb           # Clean held-out test evaluation from saved checkpoints
├── results/                                 # Final test-set metrics (CSV)
├── assets/                                  # Figures used in this README
├── docs/
│   ├── SafeSurg_Vision_Report.pdf
│   └── SafeSurg_Vision_Poster.pdf
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

- **`01_training_and_experiments.ipynb`** — dataset checks, temporal sequence construction, model definitions, BCE / EDL / class-pooled EDL losses, training with early stopping, temporal stability, uncertainty analysis, blur and smoke degradation, and the efficiency benchmark.
- **`02_final_evaluation.ipynb`** — a cleaned, reproducible pipeline that loads the four trained checkpoints and produces the final test-set results, risk–coverage analysis and qualitative figures.

## Getting Started

The notebook was developed on **Google Colab** with an NVIDIA T4 GPU.

1. Download Endoscapes2023 and upload the zip to your Google Drive.
2. **To train from scratch:** open `notebooks/01_training_and_experiments.ipynb` in Colab, set the dataset path, and run the cells.
3. **To reproduce the final results:** download the trained checkpoints from the [Releases](https://github.com/somayahAlqahtani/SafeSurg-Vision/releases) page, place them in `OUTPUT_DIR`, then open `notebooks/02_final_evaluation.ipynb` and update `ZIP_PATH` and `OUTPUT_DIR` in section **2. Paths & Configuration**.

| Checkpoint | Model |
|---|---|
| `ModelA_Frame_best.pt` | A – Frame baseline |
| `ModelB_Temporal_best.pt` | B – Temporal |
| `ModelC_TemporalEDL_best.pt` | C – Temporal + EDL |
| `ModelD_ClassPooledEDL_v2_best.pt` | D – Temporal + Class-Balanced EDL |

To run locally:

```bash
git clone https://github.com/somayahAlqahtani/SafeSurg-Vision.git
cd SafeSurg-Vision
pip install -r requirements.txt
jupyter notebook notebooks/SafeSurg_Vision.ipynb
```

(Remove the `google.colab` drive-mount lines and set the paths to your local folders.)

**Training setup:** AdamW, lr 3×10⁻⁴, weight decay 10⁻⁴, up to 20 epochs, early stopping with patience 4, best checkpoint chosen by validation mAP, seed 42.

## Future Work

- Stronger visual backbones and alternative temporal aggregation
- Systematic tuning of the class-balanced EDL prior and annealing
- Evaluation on larger and more diverse surgical video datasets
- Visual interpretability (e.g. Grad-CAM)
- Degradation-aware uncertainty calibration, especially under smoke

## Team

- **Leen Hassan Alshahrani**
- **Somayah Mohammed Alqahtani**

**Supervisor:** Hasan Kamal

College of Computer Science, King Khalid University — AI Community, Giftedness and Talent Unit

## References

1. P. Mascagni et al., "Artificial intelligence for surgical safety: Automatic assessment of the critical view of safety in laparoscopic cholecystectomy using deep learning," *Annals of Surgery*, 2022.
2. G. Leifman et al., "Real-time artificial intelligence validation of critical view of safety in laparoscopic cholecystectomy," *Intelligence-Based Medicine*, 2024.
3. A. Murali et al., "Encoding surgical videos as latent spatiotemporal graphs for object and anatomy-driven reasoning," *MICCAI*, 2023.
4. F. M. Nowak et al., "SwinCVS: a unified approach to classifying critical view of safety structures in laparoscopic cholecystectomy," *IJCARS*, 2025.
5. M. Sensoy, L. Kaplan, M. Kandemir, "Evidential deep learning to quantify classification uncertainty," *NeurIPS*, 2018.
6. T. Xia et al., "Uncertainty-aware health diagnostics via class-balanced evidential deep learning," *IEEE JBHI*, 2024.
7. P. Mascagni et al., "Endoscapes: A dataset of laparoscopic cholecystectomy videos for surgical scene segmentation and critical view of safety assessment," *Medical Image Analysis*, 2025.

## License

The code is released under the [MIT License](LICENSE). The Endoscapes2023 dataset and the video frames shown in the figures are subject to the dataset's own license.

> This is a research prototype and is not intended for clinical use.
