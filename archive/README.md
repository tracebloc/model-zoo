Not offered on tracebloc. Each template keeps the path it had under `model_zoo/`.

| Templates | Why |
|---|---|
| `tabular_classification`, and `knn.py` and `svm.py` in `tabular_regression` | A trained model of each stores its raw training rows, which the platform's upload checks refuse. |
| `tabular_regression` (`tweedie_regressor.py`) | It needs a target that is never negative. Training standardizes the target by default, which makes some values negative, so the fit fails. |
| `image_classification`, `keypoint_detection`, `semantic_segmentation` | The authors' licence for the pretrained weights does not allow commercial use. Each file names the licence in `license`. |
