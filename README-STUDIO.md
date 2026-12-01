# UGB-SegNet Studio — research prototype

Copy the `studio/`, `tests/`, and `requirements-studio.txt` files into a separate branch of the original repository, https://github.com/taukiralam007/UGB-SegNet. Original experimental code is not modified. From the repository root, in a clean Python 3.11 environment:

```
python -m pip install -r requirements-studio.txt
python -m pytest tests/test_metrics.py
python -m streamlit run studio/app.py
```

Install matching torch/torchvision builds for your hardware if needed. Select the repository root and a trusted checkpoint matching `UGBSegNetImproved` exactly. The constructor may require Internet access to fetch ImageNet weights. The checkpoint can be a raw state dict or contain `model_state_dict`. Only tensor-safe loading is used. Do not use untrusted model files. Upload only de-identified PNG/JPEG images and matching binary masks (white foreground). No original checkpoint or data are bundled. No clinical claims or reproduced results are made. The app runs locally; protect the deployment and do not expose it publicly with patient data.

## Scope and limitations
- Actual model inference, overlay, attention-derived entropy, feature maps, FPN weights, grid-space morphology, paired patient-level analysis from supplied CSV, and case export are implemented.
- Surface metrics use deterministic 2D boundary pixels with equal pixel weights; HD95 is the maximum of directional 95th percentiles. One-empty HD95/ASSD are undefined (reported separately), not zero. Surface Dice is boundary-pixel based, not area-weighted surfel Dice. Both-empty overlap is defined as 1. Metrics use the 224 grid and a default tolerance of 2 grid pixels. This is a new evaluation protocol, not the original reported protocol.
- The original verify script uses PIL default RGB resizing (bicubic); compare outputs to original environment. No DICOM, physical calibration, annotation editor, batch dataset runner, external validation, reader study, or multi-comparison correction is implemented yet. The validation screen consumes actual CSV results, not a training pipeline. Never infer patient IDs from filenames without verification.
- For journal work: freeze split manifests, verify patient independence and pretraining overlap, record versions and seeds, reproduce original metrics separately, then rerun all models with a standardized protocol. Validate entropy against patient-level failure and independent cohorts. Obtain appropriate approvals before reader studies.
- Requirements are compatibility ranges, not the original environment lock. Record an exact lock after validating on the target GPU.
