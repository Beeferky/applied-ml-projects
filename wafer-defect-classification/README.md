# Wafer-Map Defect Classification

Multi-class classification of semiconductor wafer-map failure patterns from the **WM-811K** dataset. Five labeled failure types are detected from a binary "pass/fail" map of dice on a wafer.

| Class | Visual pattern |
|---|---|
| Center | Cluster of failing dice around the wafer center |
| Edge-Loc | Localized failure on the wafer edge |
| Scratch | Long, thin streak of failing dice |
| Donut | Ring of failing dice with a passing core |
| Near-full | Most of the wafer fails |

## What's in this project

A classical-ML approach: rather than feeding raw wafer images into a neural net, the project hand-engineers ten morphological features from the largest 8-connected component of failing dice (the **salient region**), then trains Decision Tree and SVC classifiers on those features.

### Pipeline

1. **Inspect & visualize** — load 2,746 real wafers from `wafermap_train.npy` (pandas DataFrame), display one example per class, dump every wafer to a per-class directory for manual quality review.
2. **Standardize size** — wafer maps vary in physical resolution. Each map is nearest-neighbor resized to **64×64** so all maps live in the same coordinate space without smoothing the discrete dice labels.
3. **Salient-region extraction** — `skimage.measure.label` on a binary mask of failing dice, then the largest connected component is kept as the salient region.
4. **Feature engineering** — 10 hand-designed features:
   | Feature | Captures |
   |---|---|
   | Area ratio | Fraction of failing dice in the salient region |
   | Perimeter ratio | Boundary length / wafer radius |
   | Max / Min distance from center | Where the defect sits |
   | Major / Minor axis ratio | Shape elongation |
   | Solidity | How "convex" the defect is |
   | Eccentricity | Roundness (0 = circle, 1 = line) |
   | Yield loss | Overall fraction of failing dice |
   | Edge yield loss | Failing dice within the outermost 2 rings of the wafer (8-connected erosion) |
5. **Train + evaluate** — 80/20 stratified split, then:
   - `DecisionTreeClassifier(max_depth=8)`
   - `SVC(kernel='rbf', C=10)` wrapped in a `StandardScaler` pipeline (SVMs need scaled inputs; trees don't)
6. **Predict on hold-out** — generate `predictions/dt_scores.csv` and `predictions/svc_scores.csv` from `wafermap_test.npy` (2,026 unlabeled wafers).

## Results

| Model | Train acc | Val acc |
|---|---|---|
| Decision Tree (depth=8) | 98.1% | 92.7% |
| SVC (RBF, C=10) | 98.2% | **96.0%** |

Per-class validation accuracy (SVC):

| Class | Acc |
|---|---|
| Center | 99.4% |
| Edge-Loc | 97.8% |
| Scratch | 94.0% |
| Donut | 85.9% |
| Near-full | 100% |

SVC outperforms the decision tree by ~3.3 points on validation — most of the gain on Scratch and Center. Decision tree remains useful for *interpretation*: the extracted rules along the tree's branches surface which feature thresholds discriminate each class, which is valuable feedback for the engineers in the wafer fab.

## Layout

```
wafer-defect-classification/
├── wafer_map_classification.ipynb
├── data/
│   ├── wafermap_train.npy           (~9 MB, 2746 labeled wafers)
│   └── wafermap_test.npy            (~3 MB, 2026 unlabeled wafers)
└── predictions/
    ├── dt_scores.csv                Decision Tree predictions
    └── svc_scores.csv               SVC predictions
```

## Running

```bash
pip install -r requirements.txt
jupyter notebook wafer_map_classification.ipynb
```

The notebook also dumps every wafer as a PNG into `defect_types/<class_name>/`, which is useful for manual label QA but takes a minute or two and produces ~2,700 small images; that directory is gitignored.
