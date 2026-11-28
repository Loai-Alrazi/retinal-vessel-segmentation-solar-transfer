# Retinal vessel segmentation with solar-filament transfer: a pre-registered study

- **Question.** Can a DenseNet121 encoder pretrained on solar-filament segmentation (SOL) replace an ImageNet encoder (IN) for retinal vessel segmentation? Tested on HRF at three training-label budgets, with a matched decoder and paired replicates.
- **HRF results.** SOL was HARMFUL at a 1/16-image window (Δ Dice −6.22 pp), NOT SUPPORTED at 1 image (+0.17 pp; an exploratory pilot, not commit-evidenced as pre-registered), and NOT SUPPORTED but NON-INFERIOR (δ = 1 pp) at 12 images (+0.02 pp). The deliverable (IN ensemble, flip4) passed AC2: Dice 0.8149, full-FOV AUC 0.9847.
- **FIVES (external, 200 images, no retraining).**
  - None of the four pre-registered external claims was confirmed (Holm p ≥ 0.29), so the external test is inconclusive.
  - The deliverable reached Dice 0.402 and full-FOV AUC 0.874, far below its HRF result.
  - The external result is strongly sensitive to the scale normalization (diagnostic only; report §6.5). See report §6.3–§6.5.

Full report: [`reports/research/capstone_pilot/CAPSTONE_REPORT.md`](reports/research/capstone_pilot/CAPSTONE_REPORT.md).

> **Not a diagnostic device.** This is a research vessel-segmentation model. It has no clinical validation and must not be used for diagnosis or treatment. No clinical, biomarker or state-of-the-art claim is made.

## Repository map

| Path | Contents |
|---|---|
| `src/` | 5 modules vendored byte-exact and frozen from the owner's solar project: `models/segmenter.py`, `models/losses.py`, `inference/predictor.py`, `data/preprocessor.py`, `utils/sliding_window.py` |
| `scripts/research/capstone_pilot/` | `pilot_hrf.py` (training, `analyze`), `eval_external.py` (AC2 deliverable, FIVES), `c1c2_tables.py`, `fives_tables.py`, `figures.py`, `stage1_diagnostics.py` |
| `scripts/capstone/` | `predict_vessels.py` (inference CLI), `artifacts.py` + `artifacts.json` (hash manifest), `check_provenance.py` |
| `reports/research/capstone_pilot/` | Pre-registrations (`C1_C2_SPEC.md`, `FIVES_SPEC.md`), reports, run records (`runs/`, `fives/`), summaries, `figures/`, `demo/` |
| `docs/` | Decision record DR-001 (`CAPSTONE_DECISION_RECORD.md`) with amendments A1–A4, research workflow, session handoffs |
| `tests/` | Unit tests |

## Install

Every result was produced on Windows with Python 3.11.17, CUDA 12.4 and an RTX 4050 Laptop GPU (6 GB); `requirements.txt` pins that environment's package versions. Inference needs no ImageNet weights.

```
python -m venv .venv
.venv\Scripts\activate              # Linux/macOS: source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # GPU only; skip for CPU
pip install -r requirements.txt
```

On Windows the PyPI `torch` wheel is CPU-only, so install the CUDA build first. The CLI also runs on CPU with `--device cpu`.

## Data

Both datasets are downloaded from their official sources and are not redistributed here. `data/` is git-ignored.

**HRF** (https://www5.cs.fau.de/research/data/fundus-images/). Save the nine archives under these exact names: `healthy.zip`, `glaucoma.zip`, `diabetic_retinopathy.zip`, each with a `_fovmask.zip` and a `_manualsegm.zip` variant, in `data/external/hrf/zips/`. Then extract them flat so that the code finds:

```
data/external/hrf/images/<stem>.<ext>     e.g. 06_h (stems 01–15 × {dr, g, h})
data/external/hrf/manual/<stem>.tif
data/external/hrf/fov/<stem>_mask.tif
```

**FIVES** (figshare 19688169). Download `FIVES.rar` (1.76 GB, md5 `789c80dd5376a82063e27fa49192bac9`) to `data/external/fives_download/FIVES.rar`, then extract it into the new, empty folder `data/external/fives/`. The result must be:

```
data/external/fives/FIVES A Fundus Image Dataset for AI-based Vessel Segmentation/{train,test}/{Original,Ground truth}/<n>_<A|D|G|N>.png
```

**Check the archives:** `python scripts/capstone/artifacts.py verify --tier data`. FIVES labels are read only by `eval_external.py fives-run`.

## Weights

The weights are not in git. Their sha256 values and sources are in `scripts/capstone/artifacts.json`.

| Tier | Files | Size | Needed for |
|---|---|---|---|
| `deliverable` | `data/interim/capstone_pilot/weights/IN_b12_r{0,1,2}.pth` | ≈ 165 MB | the CLI |
| `audit` | the 13 other run weights in the same folder, plus `models/best_model_densenet_fold{0-4}.pth` (solar checkpoints) | ≈ 1.54 GB | `pilot_hrf.py analyze` (it re-hashes all 16 run weights and the 5 checkpoints) |
| `data` | HRF archives and `FIVES.rar` | — | see Data |

**Distribution (DR-001 §12.5):**
- **`deliverable`:** published as release [`v1.0.0`](https://github.com/Loai-Alrazi/retinal-vessel-segmentation-solar-transfer/releases/tag/v1.0.0), for non-commercial research and educational use under the weights notice in Licences. Download with:

  ```
  gh release download v1.0.0 --repo Loai-Alrazi/retinal-vessel-segmentation-solar-transfer --pattern "IN_b12_r*.pth" --dir data/interim/capstone_pilot/weights
  ```

  Or download the three files from the release page into `data/interim/capstone_pilot/weights/`.
- **`audit`:** not distributed. The SOL weights and solar checkpoints are subject to MAGFiLO's CC BY-NC terms and to Kaggle competition rules that have not been verified. The tables regenerate from the committed records without these files; only `pilot_hrf.py analyze`'s re-hash of the weights needs them.

Place the files at the paths above, then:

```
python scripts/capstone/artifacts.py verify --tier deliverable     # or: audit | data | all
```

It exits with status 1 on any missing or mismatched file.

## Run the CLI on one image

**HRF image at native resolution**, with ground truth and FOV mask. This reproduces the scored deliverable exactly for `06_h` (Dice 0.884916369; 10.2 s, peak 2.0 GB on a 6 GB GPU). `06_h` is the *best* of the 30 HRF test images, so it serves as a reproduction check, not a representative example. The report's demo figure uses images chosen by rule (median and minimum Dice).

```
python scripts/capstone/predict_vessels.py data/external/hrf/images/06_h.jpg --native \
  --gt data/external/hrf/manual/06_h.tif --fov data/external/hrf/fov/06_h_mask.tif \
  --out reports/research/capstone_pilot/demo
```

**Any other fundus image.** By default the CLI finds the FOV (largest bright component), rescales the image so the FOV diameter is 3263 px, as for HRF, predicts, and resizes back.

```
python scripts/capstone/predict_vessels.py path/to/fundus.png --out outputs/
```

**Treat performance on other cameras as unvalidated.**
- **Default rescaling:** on FIVES this pre-registered default gave Dice 0.40.
- **`--native`:** a DIAGNOSTIC ONLY run with `--native` gave 0.65 on 100 paired images.
- **Why the default stays:** the protocol forbids using FIVES results to choose preprocessing (report §6.5).
- **Neither mode is validated on other cameras.** The FIVES evidence covers one camera and one scale ratio (about 1.6×). Images much smaller than HRF, such as DRIVE at about 565 px, lie far outside it in either mode.
- **Runtime note:** when the default rescales an image by more than 5 %, the CLI prints a note to stderr. Outputs are unchanged.

**Outputs** per image: `<stem>_prob.png`, `<stem>_mask.png`, `<stem>_overlay.png` and `<stem>.json`, which holds timing, peak memory, FOV diameter, scale and threshold. With `--gt`, the JSON adds Dice, full-FOV AUC, AP and clDice, and the overlay colours TP yellow, FP red and FN blue.

**Options:**
- `--device cpu`;
- `--tta none` (default `flip4`);
- `--threshold T` (default 0.600, selected on HRF validation);
- `--fov MASK`;
- several images at once, with one `--gt`/`--fov` per image.

## Reproduce the tables and figures

Each step rewrites a committed file. Check it with `git diff --exit-code reports/`.

| Command | Writes | Needs |
|---|---|---|
| `python scripts/research/capstone_pilot/pilot_hrf.py analyze` | `summary.json` (Stage 1), `capstone_summary.json` | `deliverable` + `audit` tiers |
| `python scripts/research/capstone_pilot/c1c2_tables.py` | `c1c2_tables.md` | records only |
| `python scripts/research/capstone_pilot/eval_external.py fives-analyze` | `fives_summary.json` | FIVES extracted (file listing only; no label is read) |
| `python scripts/research/capstone_pilot/fives_tables.py` | `fives_tables.md` | a COMPLETE `fives_summary.json` |
| `python scripts/research/capstone_pilot/figures.py --demo-stems 12_g 09_dr 115_G 136_G` | `figures/fig1`–`fig4` | `fig3` and the FIVES panels need a COMPLETE `fives_summary.json`; `fig4` needs the demo overlays from the CLI step (they are git-ignored) |

All paths are under `reports/research/capstone_pilot/`.

**Line endings.** Git stores text with LF line endings, and `.gitattributes` (`* text=auto`) compares the working tree after normalization. A regenerated output therefore shows no diff on any OS, even though Python on Windows writes CRLF. One exception: `fives-analyze` stamps the analysing script's hash into `fives_summary.json`. In a fresh checkout that stamp is the LF form of the same script, so it differs from the committed CRLF-form stamp, while every value is identical (`PROVENANCE.md`).

**Not rerun.** Training (`pilot_hrf.py run`), the AC2 scoring (`eval_external.py deliverable`) and `fives-run` are completed, write-once runs and are not part of reproduction. HRF test was scored once; rerunning them would create post-hoc results.

## Tests

```
python -m pytest -q
```

The tests run on CPU with synthetic inputs. The provenance test needs the git history.

## Provenance

Every run record stores the sha256 prefix of the script that wrote it (`script_sha`, `pilot_script_sha`, `eval_sha`).

```
python scripts/capstone/check_provenance.py
```

This checks that each recorded hash matches a committed version of its script. At the end of the study it matched 418/418 recorded hashes.

`PROVENANCE.md` maps this repository's commits to the source (solar) repository. This history was extracted with `git filter-repo`, which keeps commit dates and order, so the pre-registration timeline is preserved. `.gitattributes` (`*.py -text`) checks scripts out byte-for-byte, so a fresh clone's `pilot_hrf.py` hashes to the `script_sha` in the records. Some records were written by a script whose working copy had CRLF line endings, so `check_provenance.py` accepts either line-ending form of a committed version and reports which one matched.

## AI assistance

This project was developed with AI assistance, under the author's direction:
- **Who did what.** AI assistants planned, implemented, analysed and documented the work. The role called "lead" in the project documents was performed by an AI assistant. The author approved resources, data use and publication.
- **What the reviews were.** The "critic", "review" and "verification" rounds cited in the reports and the decision record were performed by AI models, read-only and without the lead's conclusions. They are not independent human peer reviews.
- **How results are checked.** Every reported number is regenerated from the run records, and every record is bound to the exact script that wrote it (see Provenance).

## Licences

- **HRF:** CC BY 4.0. **FIVES:** CC BY 4.0. Neither dataset is redistributed.
- **ImageNet initialization:** all weights in this project derive from torchvision's DenseNet121 ImageNet parameters (`densenet121-a639ec97.pth`).
  - **Evidence:** the training code, the configuration embedded in the solar checkpoints, and a layer-by-layer weight comparison (DR-001 §12.5).
  - **Licence status:** torchvision's BSD-3-Clause licence covers its code, not its weights. torchvision states that pretrained weights "may have their own licenses or terms and conditions derived from the dataset used for training". ImageNet's Terms of Access cover use of the database (non-commercial research and education) and say nothing about trained models.
  - **What that means:** no explicit prohibition on redistributing models has been found, and no explicit grant either.
- **Solar checkpoints:** the author's own models, trained by the author from that ImageNet initialization on solar data from a Kaggle competition (MAGFiLO, CC BY-NC 4.0). They are not distributed, and neither are the SOL run weights derived from them, until the competition rules have been checked.
- **Weights notice (deliverable `IN_b12_r{0,1,2}.pth`):**
  - Provided for non-commercial research and educational use only.
  - They were trained on HRF (CC BY 4.0; please cite it, below) from the torchvision ImageNet DenseNet121 initialization.
  - The author offers their own contributions only to the extent the author holds rights in them. No rights in third-party components are granted or warranted; users must determine whether their use is permitted.
  - No warranty, and no clinical use. Contact the author for removal requests.
- **Code and documentation:** MIT (`LICENSE`). The 5 vendored `src/` modules are the author's own code. No third-party code is vendored; dependencies are installed from `requirements.txt` under their own licences.

## Datasets: please cite

- **HRF:** Budai A., Bock R., Maier A., Hornegger J., Michelson G. *Robust vessel segmentation in fundus images.* International Journal of Biomedical Imaging, 2013.
- **FIVES:** Jin K. et al. *FIVES: a fundus image dataset for artificial intelligence based vessel segmentation.* Scientific Data, 2022 (PMC9352679). Data: figshare 19688169.
