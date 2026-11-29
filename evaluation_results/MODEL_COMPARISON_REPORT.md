# Model Comparison Report - Waste Classification

*Generated automatically by the notebook on 2026-11-29 17:16. All numbers come from the actual run.*


## Setup
- **Dataset:** `TrashBusters/combined` - official splits: train = 20894, validation = 4477, test = 4478 images used
  (skipped as unreadable: 0).
- **Classes:** cardboard, glass, metal, paper, plastic, trash
- **Features:** (A) HOG + HSV colour histogram (1812 values); (B) frozen `facebook/deit-tiny-patch16-224` embeddings (384 values).
- **Classifiers:** Linear SVM, Logistic Regression, Random Forest (scikit-learn). The Transformer is never fine-tuned.
- **Evaluation strategy:** models fitted on *train*; `C` and the best experiment chosen by Macro-F1 on *validation*; final scores on *test*.
- **Timing machine:** CUDA (Tesla T4); inference time = feature extraction + classifier, per image.

## Results on the test split (sorted by validation Macro-F1)
| Rank | Experiment | Val Macro-F1 | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 | Training Time (s) | Total Inference (ms/img) | Model Size (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | DeiT-Tiny + Random Forest | 0.8367 | 0.8285 | 0.8281 | 0.8288 | 0.8281 | 91.1063 | 8.4203 | 110.0631 |
| 2 | DeiT-Tiny + Logistic Regression | 0.8166 | 0.8097 | 0.8102 | 0.8101 | 0.8100 | 8.4011 | 8.3835 | 0.0291 |
| 3 | DeiT-Tiny + Linear SVM | 0.8160 | 0.8075 | 0.8072 | 0.8079 | 0.8072 | 12.2421 | 8.3833 | 0.0289 |
| 4 | HOG+Colour + Linear SVM | 0.5504 | 0.5509 | 0.5476 | 0.5517 | 0.5481 | 140.2132 | 8.9161 | 0.1317 |

## Best model
**DeiT-Tiny + Random Forest** (validation Macro-F1 = 0.8367; test Macro-F1 = 0.8281; test accuracy = 0.8285).
Selection criterion: highest Macro-F1 on the validation split, because Macro-F1 balances precision and recall and gives every waste class equal weight.

## Per-class report of the best model (test split)
```
              precision    recall  f1-score   support

   cardboard     0.8784    0.8832    0.8808       728
       glass     0.8848    0.9013    0.8930       750
       metal     0.8353    0.8520    0.8436       750
       paper     0.7736    0.7973    0.7853       750
     plastic     0.7792    0.7107    0.7434       750
       trash     0.8171    0.8280    0.8225       750

    accuracy                         0.8285      4478
   macro avg     0.8281    0.8288    0.8281      4478
weighted avg     0.8278    0.8285    0.8278      4478

```

## Most frequent mistakes of the best model (actual -> predicted)
- plastic -> paper: 58 images
- paper -> cardboard: 53 images
- plastic -> glass: 52 images
- plastic -> metal: 50 images
- trash -> plastic: 50 images

## Accuracy per image source (best model, test split)
| Source | Test images | Accuracy |
| --- | --- | --- |
| garbage_dataset | 808 | 0.8280 |
| household_garbage | 1608 | 0.8364 |
| trashnet | 269 | 0.9182 |
| tricascade | 1793 | 0.8081 |

## Figures
`confusion_matrices.png`, `metrics_comparison.png`, `cost_comparison.png` (same folder).
