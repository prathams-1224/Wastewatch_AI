# Model Evaluation Protocol

## Primary & Secondary Metrics (`configs/evaluation.yaml`)
- **Primary:** Waste IoU, Waste Dice/F1, Leachate IoU, Leachate Dice/F1, Foreground mIoU, Per-class Precision & Recall.
- **Secondary:** All-class mIoU, Overall Pixel Accuracy, Confusion Matrix, Background FPR, Background-only FP Area (`m2`), and stratification by site, year, pixel spacing, and object size.
- **Absent-Class Rule:** Aggregate dataset-level confusion matrices; return `None`/`NaN` for undefined precision (`TP + FP == 0`) or absent classes rather than assigning perfect `1.0` IoU on background-only images.

## All-Background Baseline (`spatial_test`)
Predicting `Background (0)` for every pixel yields:
- **Overall Pixel Accuracy:** `99.18%` (`0.991817`)
- **All-Class mIoU:** `0.3306`
- **Foreground mIoU:** `0.0`
- **Waste IoU / Recall / Precision:** `0.0` / `0.0` / `undefined (null)`
- **Leachate IoU / Recall / Precision:** `0.0` / `0.0` / `undefined (null)`

This demonstrates why overall pixel accuracy alone is meaningless under 98.87% background dominance.
