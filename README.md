# Explanation stability of differentially private federated ECG models

Code, figures and supplementary data for a pilot study comparing three models:
- **No DP:** FedAvg without differential privacy
- **DP-FedAvg:** record-level DP-SGD at each client (epsilon 5, delta 1e-5)
- **Proposed:** DP-FedAvg plus an attribution-consistency (CAM) loss and modality dropout

## Contents
| Folder | What it holds |
|---|---|
| `src/` | Data download, preprocessing, training, evaluation, tables and figures |
| `figures/` | All eight figures, as 300 dpi PNG and as PDF |
| `supplementary/tables/` | Result tables R1 to R11 as CSV |
| `runs/` | Final model weights, settings and training logs for seeds 1 to 3; result files (JSON); per-record test predictions and stability (`extra/`) |

| Figure in the text | File |
|---|---|
| R1 Framework | `fig8_framework` |
| R2 Signal changes | `fig2_perturbations` |
| R3 Saliency example | `fig4_saliency` |
| R4 AUROC against stability | `fig1_tradeoff` |
| R5 Stability by site | `fig6_site_heatmap` |
| R6 Missing leads | `fig3_leads` |
| R7 Age and sex | `fig7_subgroups` |
| R8 Convergence | `fig5_convergence` |

## Data
The ECG recordings are not included. They are open access on PhysioNet under CC BY 4.0; please cite the original sources:
- PTB-XL v1.0.3
- A large-scale 12-lead ECG database for arrhythmia study v1.0.0 (Chapman-Shaoxing and Ningbo)
- PhysioNet/CinC Challenge 2021 v1.0.3 (Georgia; a random sample of 2,407 of 10,344 records was used)

## How to reproduce
Run from `src/`, after creating the folders `../data` and `../cache`:
```
pip install -r ../requirements.txt
python dl_s3.py
python dl_cinc.py            # Georgia, file by file; stop it when enough records are in
python prep.py ptbxl arr georgia
bash run_all.sh              # skips runs whose 40-round weights are already in ../runs
python evaluate.py full_dpfedavg,full_cam ptbxl,chapman,ningbo,georgia
python eval_cpu.py nodp_s1 full_dpfedavg full_cam
python quick_check.py; python stab_check.py; python extra.py; python class_seeds.py; python miss_stab.py
python tables_figs.py; python figs2.py
```
The Georgia sample depends on when the download is stopped, so external-test numbers will differ slightly unless the record IDs in `runs/extra` are matched.

## Limits
- Pilot study: most results use seed 1; AUROC and stability were repeated with three seeds.
- The proposed method gives more stable explanations, not more faithful ones, and loses 0.086 to 0.163 AUROC on first-degree AV block.
- The privacy guarantee covers one ECG record, not all records of a patient. Hyperparameter tuning is not counted in epsilon.
- The consistency loss and modality dropout were not tested separately.
- Chapman, Ningbo and Georgia carry no patient identifiers, so Chapman and Ningbo were split by record.
