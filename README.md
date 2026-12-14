<div align="center">

# Cross-Dataset Generalization in PCB Defect Detection

### A train-on-A, test-on-B benchmark for YOLO detectors, and a modality-robust YOLOv11 to close the gap

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv11-111F68)
![W&B](https://img.shields.io/badge/Tracked%20with-W%26B-FFBE00?logo=weightsandbiases&logoColor=black)
![Status](https://img.shields.io/badge/Status-Active%20Research-2ea44f)

**Abdullah Ashfaq**

</div>

---

## TL;DR

| | Result |
|---|---|
| **0.993 mAP@50** | YOLOv11n in-domain on the Kaggle PCB set. Looks solved. |
| **0.000 mAP@50** | The same model on DeepPCB, a dataset with the same 6 defect classes. Total collapse. |
| **0.358 mAP@50 gap** | Between the two transfer directions of the color datasets (0.826 vs 0.468). Transfer is strongly asymmetric. |
| **+15 pp** | Gained on the color domain in joint training just by matching image appearance (binarization), with no loss on DeepPCB. |
| **100% accuracy at 1.5M params** | Bare PCB vs assembled PCBA pre-filter, 2.7 ms per image on CPU. |

**The core finding:** PCB defect detectors that score near-perfect in-domain fail completely when the imaging modality changes. The failure is caused by low-level appearance (color vs binarized scans), not by differences in the defects themselves.

---

## Why This Matters

PCB defect detection papers almost always train and test on the same dataset, usually with incremental YOLO modifications. Reported mAP@50 is often above 0.95. These numbers say nothing about what happens when a model meets a new factory, camera or preprocessing pipeline.

This project runs the evaluation the literature skips: **every model against every dataset**. It then diagnoses why transfer fails and proposes an architecture designed to survive the shift.

```mermaid
flowchart LR
    A[Benchmark<br/>train on A, test on B] --> B[Diagnosis<br/>appearance, not semantics]
    B --> C[Controlled experiments<br/>joint, equal-data, binarized]
    C --> D[MR-YOLOv11<br/>modality-robust detector]
    D --> E[Ablation grid<br/>zero-shot evaluation]
```

---

## Datasets

All datasets are mapped to one unified 6-class space: `mouse_bite`, `spur`, `missing_hole`, `short`, `open_circuit`, `spurious_copper`.

| Dataset | Modality | Train / Val / Test images | Source |
|---|---|---|---|
| **PKU-PCB (HRIPCB)** | Color | 483 / 138 / 72 | [Ironbrotherstyle/PCB-DATASET](https://github.com/Ironbrotherstyle/PCB-DATASET) |
| **Kaggle PCB Defect** | Color, pre-augmented | 8,534 / 1,066 / 1,068 | [norbertelter/pcb-defect-dataset](https://www.kaggle.com/datasets/norbertelter/pcb-defect-dataset) |
| **DeepPCB** | Binarized black and white | official trainval / test split | [tangsanli5201/DeepPCB](https://github.com/tangsanli5201/DeepPCB) |

> **Taxonomy note:** DeepPCB's `pin_hole` and PKU's `missing_hole` are physically different defects. They are merged into one class for the 6-class matrix, and a stricter 5-class version that excludes `missing_hole` is also reported in the evaluation notebook.
>
> **Overlap note:** The Kaggle set is an augmented derivative of HRIPCB boards, so the two color datasets share source imagery. Keep this in mind when reading the Kaggle to PKU transfer number.

---

## Results

All detection runs use YOLOv11n, 200 epochs, image size 640, batch 16 and seed 42.

### 1. In-Domain Baselines

| Run | Train | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---:|---:|---:|---:|
| `exp_001` | PKU-PCB | 0.956 | 0.876 | 0.924 | 0.472 |
| `exp_002` | Kaggle | 0.987 | 0.991 | **0.993** | 0.635 |

### 2. Cross-Dataset Generalization Matrix (mAP@50)

Rows are training data, columns are test sets. Off-diagonal cells are the contribution.

| Train \ Test | PKU-PCB | Kaggle | DeepPCB |
|---|---:|---:|---:|
| **PKU-PCB** | *0.924* | 0.468 | **0.000** |
| **Kaggle** | 0.826 | *0.993* | **0.000** |
| **Joint (Kaggle + DeepPCB)** | 0.847 | 0.804 | 0.979 |

**What this shows:**
- **Modality collapse.** Both color-trained models score exactly 0.000 on binarized DeepPCB, across all 6 classes.
- **Asymmetric transfer.** Kaggle to PKU holds at 0.826, while PKU to Kaggle drops to 0.468. `mouse_bite` (0.338) and `spur` (0.336) are the most transfer-fragile classes.
- **Joint training is an oracle, not a fix.** Training on both domains recovers DeepPCB (0.979) but costs the color domain (Kaggle 0.993 to 0.804) and requires labeled target data.

### 3. What Actually Causes the Gap? (Controlled Joint-Training Study)

Each run changes one variable against the Run 6 joint baseline.

| Run | Variable changed | Kaggle test | DeepPCB test |
|---|---|---:|---:|
| **Run 6** | Baseline: Kaggle color + DeepPCB (x4 oversampled) | 0.805 | 0.979 |
| **Run 7** | Equal data: 900 Kaggle + 900 DeepPCB | 0.785 (−2.0 pp) | 0.971 |
| **Run 8** | Appearance matched: Kaggle binarized to DeepPCB style | **0.955 (+15.0 pp)** | **0.980** |

- **Data quantity is not the problem.** Balancing domain sizes (Run 7) slightly hurts both columns.
- **Appearance is the problem.** Converting Kaggle images with DeepPCB's own preprocessing (grayscale, then a global Otsu threshold calibrated to DeepPCB's foreground ratio) lifts every Kaggle class by 10 to 20 pp, with DeepPCB unchanged. In Run 8 the Kaggle test set is binarized the same way.
- **`short` is the hardest DeepPCB class** across all joint runs (0.948 in Run 6).

A full PDF report of Runs 6 to 8, with per-class radar charts and training curves, is in [`results/report_run6_7_8.pdf`](results/report_run6_7_8.pdf).

### 4. Bare PCB vs PCBA Pre-Filter (Run 9)

A binary classifier that routes each image to the right inspection path: trace-defect detection for bare boards, or component-level inspection for assembled ones.

| Model | Params | Size | Accuracy | CPU latency | GPU latency |
|---|---:|---:|---:|---:|---:|
| **YOLOv11n-cls** | 1.53M | **3.0 MB** | 100% | 2.74 ms | **1.05 ms** |
| EfficientNet-B0 | 4.01M | 15.6 MB | 100% | 6.89 ms | 2.06 ms |
| MobileNetV3-Small | **1.52M** | 5.9 MB | 100% | **2.43 ms** | 1.36 ms |

Data: 594 images (297 bare boards from PKU-PCB and DeepPCB, 297 PCBA boards from Roboflow), split 70/15/15. Because the two classes are visually very distinct, all models hit 100%. The meaningful comparison is size and speed: **YOLOv11n-cls is the smallest on disk and fastest on GPU.**

---

## MR-YOLOv11: Modality-Robust YOLOv11

The diagnosis says the detector is overfitting to low-level image statistics. MR-YOLOv11 attacks that directly, with three changes to stock YOLOv11n:

| Component | What it does | Why |
|---|---|---|
| **IBN backbone** | Split-channel Instance-Batch Norm (IBN-a style) in backbone layers 0 to 4 | Instance Norm strips per-image style statistics; Batch Norm keeps content features |
| **Edge-Prior Stem** | Parallel branch on grayscale input, initialised with Sobel and Laplacian kernels, fused into the stem with a 1x1 conv | Anchors the network on gradient structure, which survives binarization |
| **Modality randomization** | Training-time Otsu or adaptive binarization, grayscale, polarity inversion and Fourier amplitude swapping | Forces invariance to the exact shifts that caused the collapse |

**Evaluation protocol: strict zero-shot domain generalization.** DeepPCB images never appear in training for the PKU and Kaggle rows. The key metric is the **fraction of the single-domain to joint-training gap recovered without any target data**.

### Ablation Grid

| Run | Train data | Architecture |
|---|---|---|
| A | PKU-PCB | Stock YOLOv11n |
| B | PKU-PCB + ModRand | Stock |
| C | PKU-PCB | IBN only |
| D | PKU-PCB | Edge stem only |
| E | PKU-PCB | IBN + Edge |
| **F (full)** | PKU-PCB + ModRand | IBN + Edge |
| G | Kaggle + ModRand | IBN + Edge |
| H / I | DeepPCB / + ModRand | Stock / IBN + Edge |
| J (oracle) | Kaggle + DeepPCB joint | Stock (upper bound) |

> **Status:** MR-YOLOv11, the dataset builder and the training and evaluation notebooks are implemented. Grid results will be added to this README when the runs complete.

---

## Repository Structure

```
PCB_Defect_Dectection/
├── experiments/
│   ├── run1.ipynb                                  # exp_001  PKU-PCB baseline
│   ├── run2.ipynb                                  # exp_002  Kaggle baseline
│   ├── run3_crossdataset_benchmark_deeppcb_1.ipynb # Kaggle model on DeepPCB
│   ├── run4_generalization_matrix.ipynb            # every model x every test set
│   ├── run5_joint_multidomain_benchmark.ipynb      # first joint run
│   ├── run6_joint_multidomain_benchmark_clean.ipynb# joint run, leak-free validation
│   ├── run7_joint_equaldata.ipynb                  # equal per-domain data
│   ├── run8_joint_kaggle_bw.ipynb                  # Kaggle binarized to DeepPCB style
│   ├── run9_bare_vs_pcba_classification.ipynb      # pre-filter classifier benchmark
│   ├── mr_yolo11.py                                # MR-YOLOv11 model + ablation trainers
│   ├── make_modrand_dataset.py                     # modality-randomized dataset builder
│   ├── 1_prepare_data.ipynb                        # MR-YOLOv11 grid: data prep
│   ├── 2_train_grid.ipynb                          # MR-YOLOv11 grid: Runs A to J
│   └── 3_eval_matrix.ipynb                         # MR-YOLOv11 grid: full evaluation
├── results/                                        # CSV summaries, per-class tables, PDF report
├── generate_report.py                              # builds the Run 6/7/8 PDF report
├── RUN1_vs_RUN2_COMPARISON.md                      # detailed baseline comparison
└── data_pcb_github.yaml                            # YOLO config for PKU-PCB
```

---

## Quick Start

```bash
git clone https://github.com/paradox-prx/PCB_Defect_Dectection.git
cd PCB_Defect_Dectection
pip install ultralytics timm wandb kagglehub opencv-python pandas matplotlib roboflow
```

1. Run the notebooks in `experiments/` in order. Each one resolves `PROJECT_ROOT` at runtime, so they work from the repo root or from `experiments/`, on Linux or Windows.
2. Log in to W&B with `wandb login` before training. Run 9 also needs a `ROBOFLOW_API_KEY` environment variable for the PCBA images.
3. To train MR-YOLOv11:

```python
from ultralytics import YOLO
from mr_yolo11 import MRTrainer

model = YOLO("yolo11n.pt")
model.train(trainer=MRTrainer, data="data.yaml", epochs=200, imgsz=640, seed=42)
```

Always `import mr_yolo11` before loading an MR checkpoint, otherwise the custom layers cannot be unpickled.

Datasets, checkpoints and W&B logs are not committed. The notebooks download or clone each dataset automatically.

---

## Hardware and Tracking

- **GPU:** NVIDIA RTX 3090
- **Framework:** Ultralytics YOLOv11, PyTorch, timm
- **Tracking:** Weights & Biases, with every run logged and every result CSV kept under `results/`

---

## Acknowledgements

- **PKU-PCB / HRIPCB:** Huang and Wei, *A PCB Dataset for Defects Detection and Classification*
- **DeepPCB:** Tang et al., *Online PCB Defect Detector on a New PCB Defect Dataset*
- **IBN-Net:** Pan et al., *Two at Once: Enhancing Learning and Generalization Capacities via IBN-Net*, ECCV 2018
- **Kaggle PCB Defect Dataset:** norbertelter
