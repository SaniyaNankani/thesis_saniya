# Analysing In- and Out-of-Sample Distribution within the Latent Space of Chimeric U-Net for Explainability in Skin Cancer Diagnosis

Master's thesis, M.Sc. Data Science
Department of Mathematics and Computer Science, Freie Universität Berlin

---

## Abstract

Deep learning models for medical imaging often perform well, but they are hard to interpret. This thesis studies the **Chimeric U-Net** [1], a hybrid architecture that pairs a standard (non-invertible) encoder with a mathematically **invertible decoder**. The model is trained for skin lesion segmentation on ISIC 2018 [2]. Its latent space is then analysed with UMAP projections and with MLP linear probing on an independent dataset of nine skin cancer pathologies [3].

The Chimeric U-Net segments lesions about as well as the non-invertible baselines. Its latent representations, however, are organised mainly by **morphology** (shape, colour, contrast) rather than by **pathology**. Invertibility makes the model globally transparent, but the features learned for segmentation are structural rather than diagnostic.

---

## Research questions

1. Can the latent space of a Chimeric U-Net trained only on binary lesion masks (in-sample) encode and structure features from a completely independent dataset (out-of-sample)?
2. Can this segmentation feature space separate clinically distinct malignant lesions from their benign look-alikes without multi-class supervision?

---

## Method overview

```
ISIC 2018 (binary masks)                     9-class skin cancer dataset
        │                                              │
        ▼                                              ▼
 ┌───────────────┐   compare   ┌───────────────┐   frozen model
 │ Chimeric U-Net│◄──────────► │ Standard U-Net│        │
 │ (invertible   │             │ nnU-Net       │        │
 │  decoder)     │             └───────────────┘        │
 └──────┬────────┘                                      │
        │ pull-back through invertible decoder          │
        ▼                                               ▼
 Bottleneck activations ──► lesion-channel masking ──► k-th max pooling
        ──► L2 normalisation ──► PCA (50) ──► UMAP (fit on train only)
                                                        │
                       ┌────────────────────────────────┴───────────┐
                       ▼                                            ▼
           Qualitative: IoU-coloured manifold,         Quantitative: MLP probe on
           per-class projection (fixed map)            frozen embeddings (9-class,
                                                       binary, subsets)
```

### 1. Segmentation models

All three models are trained on ISIC 2018 images resized to 256 × 256. An 80/20 train/validation split of the official training set is used, because the official validation masks were inconsistent.

| Model | Role | Key settings |
|---|---|---|
| **Chimeric U-Net** [1] | Proposed model | Non-invertible encoder, invertible decoder (affine coupling layers + Discrete Wavelet Transform), 2-channel output, Cross-Entropy loss |
| **Standard U-Net** [1] | Non-invertible baseline | Matched feature depth (DWT-equivalent ×4 channel expansion) for a fair comparison |
| **nnU-Net** [4] | State-of-the-art benchmark | Self-configuring `2d` configuration, 5-fold cross-validation ensemble |

Shared training protocol (Chimeric and Standard U-Net): AdamW (lr = 1e-4), gradient clipping (max norm 1.0), up to 100 epochs, early stopping (patience = 10, min delta = 1e-4). Augmentation uses Albumentations (horizontal flip, rotation ±15°, perspective distortion, brightness/contrast).

### 2. In-sample latent space analysis

- Activations are pulled back through the invertible decoder to the **bottleneck layer**.
- The lesion output channel is detected automatically by IoU (channel 0 ≈ 0.75 mIoU vs. channel 1 ≈ 0.03).
- Embeddings are vectorised with **k-th max pooling**, L2-normalised and reduced with PCA (50 components), then projected with **UMAP** [5].
- Per-image IoU is mapped onto the manifold to relate latent topology to segmentation quality.

### 3. Out-of-sample latent space analysis

- **Qualitative:** nine pathologies (Melanoma, Nevus, BCC, SCC, Actinic Keratosis, Pigmented Benign Keratosis, Seborrheic Keratosis, Dermatofibroma, Vascular Lesion) are projected onto the frozen training UMAP.
- **Quantitative:** an MLP probe (two hidden layers, ReLU) is trained on frozen, z-scored bottleneck embeddings. It is evaluated with accuracy, F1-score and confusion matrices.

---

## Key results

### Segmentation (mean IoU)

| Model | Train mIoU | Validation mIoU |
|---|---|---|
| Standard U-Net (baseline) | 0.7311 | 0.7249 |
| **Chimeric U-Net (proposed)** | **0.7520** | **0.7414** |
| nnU-Net (benchmark) | – | 0.7221 |

The invertibility constraint did not reduce segmentation accuracy. The Chimeric U-Net needed longer optimisation (best validation loss at epoch 96, vs. epoch 66 for the Standard U-Net).

Note: the nnU-Net figure comes from a 5-fold cross-validation ensemble, while the U-Net figures come from a single train/validation split, so the comparison is indicative rather than exact.

### Latent space probing (MLP on frozen embeddings)

| Probe setting | Accuracy | Chance level |
|---|---|---|
| 9-class pathology | 24.58 % | ≈ 11 % |
| Melanoma vs. Nevus | 47 % | ≈ 50 % |
| Benign vs. Malignant | 61 % | ≈ 54 % |
| Pigmented "mimic" subset (Melanoma, Nevus, BCC, PBK) | 35.94 % | – |
| Morphologically distinct subset (AK, SCC, DF, Vascular, SK) | 44.0 % | – |

### Main findings

- **Segmentation quality is topologically organised.** Low- and high-IoU images occupy distinct regions of the latent manifold.
- **Morphology over pathology.** Pigmented, round lesions (Melanoma, Nevus, BCC, PBK) fall into one entangled cluster. Visually distinct classes such as Vascular Lesions separate more clearly.
- **Malignancy is not encoded.** Melanoma recall was 0.12 in the 9-class probe and 0.19 in the Melanoma-vs-Nevus probe.
- **Explainability works as an audit tool.** The invertible decoder makes these limitations visible, which moves interpretation from post-hoc approximation towards architectural transparency.

---

## Repository structure

```
thesis_saniya/
├── README.md
├── main.py                          # Generic multi-dataset training entry point (inherited; not used for the thesis)
├── utils.py                         # Helpers for main.py: config loading, result folders, dataloaders
├── embedding_iou_paper_style.png    # Exploratory t-SNE of lesion embeddings coloured by IoU
│
├── unet/                            # U-Net package (Chimeric, invertible and standard variants)
│   ├── __init__.py                  #   make_unet(): builds model, loss and optimiser
│   ├── unet.py                      #   UNetConfig (chimeric / non_invertible / invertible) and UNet
│   ├── invertible.py                #   Invertible blocks (InvBlock, ZeroConcat)
│   ├── non_invertible.py            #   Standard conv blocks, strided/transposed conv, MaxPool
│   ├── layers.py                    #   Encoder, Decoder, Up- and Down-layers
│   ├── util.py                      #   DWT up- and downsampling (lossless resolution change)
│   ├── standardUnet.py              #   Classic standard U-Net
│   └── iunet/                       #   Third-party iUNets library (Etmann et al., MIT licence)
│       ├── LICENSE
│       ├── README.rst
│       ├── __init__.py
│       ├── baseline_networks.py
│       ├── cayley.py
│       ├── expm.py
│       ├── householder.py
│       ├── layers.py
│       ├── networks.py
│       └── utils.py
│
├── losses/
│   └── loss.py                      # Soft-IoU and Jaccard losses
│
├── train_unets/                     # Segmentation training (Chimeric and Standard U-Net)
│   ├── chimeric_train.py            #   Chimeric U-Net: training, early stopping, mIoU, visualisation
│   ├── sunet_script.py              #   Standard U-Net: same pipeline
│   ├── chimeric.ipynb               #   Chimeric U-Net development notebook
│   ├── s_unet.ipynb                 #   Standard U-Net development notebook
│   ├── chimeric_run.sbatch          #   SLURM job for chimeric_train.py
│   ├── python_run.sbatch            #   SLURM job for sunet_script.py
│   └── *.png                        #   60 figures: loss curves, prediction grids, two-channel masks
│
├── nnUnet/                          # nnU-Net v2 benchmark
│   ├── nnUnet_prep.sbatch           #   nnUNetv2_plan_and_preprocess
│   ├── nnUnet_train.sbatch          #   nnUNetv2_train (2d configuration, fold 0)
│   ├── nnUnet_predict.sbatch        #   nnUNetv2_predict
│   ├── nnUnet_eval.sbatch           #   nnUNetv2_evaluate_folder
│   ├── nnUnet_viz.ipynb             #   Visualisation of nnU-Net predictions
│   ├── nnUNet_raw/
│   │   └── Dataset001_ISIC2018/
│   │       └── dataset_raw.json     #   Dataset descriptor
│   ├── nnUNet_preprocessed/
│   │   └── Dataset001_ISIC2018/
│   │       ├── dataset_fingerprint_pre.json
│   │       ├── dataset_pre.json
│   │       ├── nnUNetPlans_pre.json
│   │       └── splits_final_pre.json
│   └── nnUNet_results/
│       └── Dataset001_ISIC2018/
│           └── nnUNetTrainer__nnUNetPlans__2d/
│               ├── dataset_fingerprint_results.json
│               ├── dataset_results.json
│               ├── plans_results.json
│               └── fold_0/
│                   ├── progress.png                     # Training curves
│                   ├── validation/summary_val.json      # Validation metrics (Dice, IoU)
│                   └── inference/summary_inference.json # Metrics on all predicted cases
│
└── xai/                             # Explainability and latent space analysis
    ├── __init__.py
    ├── gradients.py                 #   WrapExp: pull-back through the invertible decoder, saliency maps
    ├── xai_utils.py                 #   Helpers (logit → prediction, IoU, gradient collapsing)
    ├── embeddings.ipynb             #   First experiments: t-SNE of vectorised activations
    ├── new_embed.ipynb              #   Main analysis: lesion-channel detection, UMAP + IoU,
    │                                #     train/test projection, 9-class out-of-sample projection
    └── MLP.ipynb                    #   MLP probing of frozen embeddings (9 classes)
```

---

## Getting started

### Requirements

- Python 3.x
- [PyTorch](https://pytorch.org/)
- [Albumentations](https://albumentations.ai/)
- [umap-learn](https://umap-learn.readthedocs.io/)
- scikit-learn, NumPy, Matplotlib
- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (benchmark only)

```bash
git clone https://github.com/SaniyaNankani/thesis_saniya.git
cd thesis_saniya
pip install -r requirements.txt
```

### Datasets

The datasets are not included in this repository. Download them from the original sources:

1. **ISIC 2018, Task 1 (Lesion Segmentation)** [2]: [challenge.isic-archive.com](https://challenge.isic-archive.com/data/#2018). Used for segmentation training and in-sample analysis.
2. **Skin Cancer 9 Classes (ISIC)** [3]: [Kaggle](https://www.kaggle.com/datasets/nodoubttome/skin-cancer9-classesisic). Used for out-of-sample analysis and linear probing.

---

## Limitations

- Class imbalance: rare classes (e.g. Vascular Lesion, Seborrheic Keratosis) had fewer than 50 test samples, which limits the statistical power of the probe for these classes.
- Only 2D dermoscopic images were studied. The findings may not transfer to volumetric (CT/MRI) architectures.
- The MLP probe may miss pathological information that is encoded in a highly non-linear way.

## Future work

- Multi-class segmentation of dermoscopic structures (pigment networks, globules, streaks) so that the latent space encodes diagnostic features.
- Disentanglement objectives (e.g. β-VAE or FactorVAE regularisation) in the Chimeric bottleneck.
- Counterfactual explanations that use the bijective decoder (e.g. moving a benign embedding along a "malignant" latent direction and inverting it).

---

## Citation

If you use this work, please cite the thesis:

```bibtex
@mastersthesis{nankani2026chimeric,
  author  = {Nankani, Saniya Umesh},
  title   = {Analysing In- and Out-of-Sample Distribution within the Latent Space
             of Chimeric U-Net for Explainability in Skin Cancer Diagnosis},
  school  = {Freie Universit{\"a}t Berlin},
  year    = {2026},
  type    = {Master's thesis}
}
```

## References

1. K. Schulze, F. Peppert, C. Schütte, V. Sunkara. *Chimeric U-Net – Modifying the standard U-Net towards explainability.* Artificial Intelligence, 338:104240, 2024. [doi:10.1016/j.artint.2024.104240](https://doi.org/10.1016/j.artint.2024.104240)
2. N. Codella et al. *Skin lesion analysis toward melanoma detection 2018: A challenge hosted by the International Skin Imaging Collaboration (ISIC).* 2019. [arXiv:1902.03368](https://arxiv.org/abs/1902.03368)
3. nodoubttome. *Skin Cancer 9 Classes (ISIC).* Kaggle, 2020. Derived from the ISIC archive / HAM10000 (P. Tschandl, C. Rosendahl, H. Kittler, *Scientific Data*, 5, 2018).
4. F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, K. H. Maier-Hein. *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.* Nature Methods, 18(2):203–211, 2021. [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z)
5. L. McInnes, J. Healy, J. Melville. *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction.* JOSS, 3(29):861, 2018. [doi:10.21105/joss.00861](https://doi.org/10.21105/joss.00861)
6. 
