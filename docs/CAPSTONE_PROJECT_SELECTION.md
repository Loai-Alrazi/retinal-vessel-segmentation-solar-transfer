# CV Capstone — Project Selection and Solar-to-Retina Feasibility

Date: 2026-11-27. Research and planning only: no training was run, no model was modified, nothing was committed or pushed.

> **Superseded in part by `docs/CAPSTONE_DECISION_MEMO.md` (same date).**
> - The final selection in §0 and §7 is replaced by a conditional recommendation gated on a ≈ 3 GPU-h pilot.
> - ARCADE labels cover only named SYNTAX segments: a label-scope conflict with the solar prior.
> - Retina's scale mismatch holds at DRIVE scale only.
> - The scorer-defect scope is narrower than first stated.
> - The Kukačka result compares SSL against random init, not ImageNet.
> - The 31 GPU-h plan under-counted inference and is withdrawn.

**Evidence labels**
- **V**: verified. Either read in source code or a primary page, or measured locally.
- **R**: reported. Claimed by a paper or repo; not reproduced by us.
- **E**: estimate or judgement.
- **H**: hypothesis to be tested.

**Who verified what**
- Local facts: measured on this machine, on branch `audit/comprehensive-remediation`. GitHub `origin/main` is still the first commit `b15f274`, so the remote does not reflect this work.
- Third-party code: read directly. An independent read-only review was run; its inferred items were then re-checked by us (§8).

---

## 0. Executive summary

1. **Final selection.** "Solar-to-Vessel Transfer": a controlled study of curvilinear pretraining.
   - Primary benchmark: **X-ray coronary angiography (ARCADE)**.
   - Replication: **retinal fundus vessels** (FIVES first; DRIVE, CHASE_DB1 and HRF as external test sets).
   - One pipeline, one research question, two vessel modalities.
2. **Why not retina alone (your preferred candidate).** On the evidence it is a weaker primary:
   - The benchmark is saturated. Self-reported DRIVE F1 is about 0.83, while the second human observer scores 0.79 (R).
   - Pretraining shows no significant full-data gain for vessels (R).
   - DRIVE and STARE have no licence, and DRIVE's test labels are withheld (V).
   - Our most distinctive tooling (instance extraction, candidate scoring, PQ) would sit idle.

   Retina stays in the project as the replication arm. A retina-only variant is in §7.
3. **`DIAGNijmegen/drive-vessels-unet` is not a research base.** It is a 2021 Grand Challenge deployment tutorial (V). Defects found:
   - It trains on 10 images.
   - A weight map is computed but never used.
   - It has no metrics, no augmentation and no FOV mask.
   - Its deployed inference double-scales the input, so the network sees values 255× smaller than in training.
   - It does not run on current MONAI.

   Nothing in it is worth reusing except as a weak baseline and a packaging example.
4. **The genuine gap: solar → medical transfer has no precedent.** We found none (searches in §3.4).
   - The closest non-retinal sources transferred to retina are cracks (LIOT) and synthetic curves (FreeCOS).
   - Our checkpoints were verified to be **ImageNet → solar**, with the dense blocks moved 64–81 % away from ImageNet.
   - So "solar init vs ImageNet init" is a meaningful, testable comparison. It is **not** an expected win.
5. **A contribution that does not depend on the transfer result.** The official ARCADE segmentation scorer has code-level flaws (V, §2.2). Auditing it is measurable and original whatever the transfer outcome.
6. **Cost.** ≈ 30–35 GPU-h on the RTX 4050 6 GB (E, derived from measured throughput), in five phases with pre-registered gates.

---

## 1. What we actually have (verified locally)

| Item | Fact | Source |
|---|---|---|
| Architecture | `TimmUNet`: timm `densenet121` features_only encoder + custom bilinear U-Net decoder (256/128/64/32/32). **Not** `smp.Unet` | `src/models/segmenter.py` (V) |
| Size | 13.61 M params: encoder 6.95 M, decoder + head 6.67 M. 1-channel input; stem `conv0` is (64, 1, 7, 7) | loaded checkpoint (V) |
| Initialisation | ImageNet DenseNet121 with conv0 averaged over channels. The log confirms "Successfully loaded". Stem cosine to ImageNet ≈ 0.983 in all 5 folds | B1 logs; weight comparison (V) |
| What solar training changed | Relative conv-weight change from ImageNet: stem 0.19, transitions 0.38–0.70, **dense blocks 0.58–0.81**. AdamW decay explains < 0.1 % | measured on folds 0, 2, 4 (V) |
| Recipe | 10 epochs, 512² grid patches, batch 8, AdamW 5e-4, cosine, AMP. Hard majority target. Epoch chosen by patch-level PQ (fold 2: epoch 8) | `scripts/train_densenet.py` (V) |
| Loss | BCE 1.0 + Dice 1.0 + soft-clDice 0.5, with 5 skeleton iterations. The clDice code **deviates from the reference** (§4.2) | `src/models/losses.py` (V) |
| Preprocessing | Solar-disk detection (Otsu + enclosing circle), limb-darkening correction, CLAHE; normalisation (x/255 − 0.5)/0.5 | `src/data/preprocessor.py` (V) |
| Inference | 512/384 sliding window with Hann blending, flip4 TTA, 5-fold mean | `src/inference/predictor.py` (V) |
| Post-processing | Threshold 0.90, closing 9, 4-connected components, optional proximity grouping, LightGBM Stage-2 candidate filter | `src/inference/postprocess.py` (V) |
| Evaluation machinery | Official PQ (all pairs IoU > 0.5) and legacy one-to-one PQ. Nested OOF with date-clustered paired bootstrap. Pre-registered B1 protocol with identical crops per (seed, epoch, index) across arms | `src/metrics/`, `scripts/research/b1/` (V) |
| Results | Nested OOF PQ 0.390. Kaggle 0.34 public / 0.33 private (E01); the leaderboard top was 0.42 | `reports/experiments/EXPERIMENT_LOG.md` (V) |
| Training cost | One 10-epoch fold ≈ 0.37 s/update × 757 × 10 ≈ 47 min (49–53 min wall with evaluation). Peak 5.2 GB with clDice | B1 `summary.json` (V) |

**What this means for "maximising reuse" (E).** At the measured B1 throughput, the five weights could be rebuilt in ≈ 4–5 GPU-h. The value that is hard to replace is the pipeline, the evaluation protocol and the diagnostic know-how. The ranking below therefore weights pipeline reuse as heavily as weight reuse.

### 1.1 Corrections to `docs/archive/PROJECT_HANDOFF_RETINAL_VESSEL_AI.md`

| Handoff claim | Evidence |
|---|---|
| `smp.Unet(encoder_name="densenet121")` | False. It is a custom `TimmUNet` (V) |
| "Rank 2 worldwide, 0.41 PQ" | Unsupported. The 0.41 file is external, with unverified provenance. Our own best is 0.34 / 0.33 (V, README and experiment log) |
| "clDice gave the model topological understanding" | clDice was in the loss (V). But the implementation deviates from the reference, and no topology metric was ever measured |
| "5–10 min fine-tune → F1 > 0.82, AUC > 0.97" | No evidence. F1 0.82 is about the SOTA level (R). The short runtime is plausible; the score is an assumption |
| "Training from scratch needs 3–5 h" | Contradicted. LWNet (68 k params, trained from scratch) reaches DRIVE Dice 0.828 (R) |
| Use `lee-zq/VesselSeg-Pytorch` | It ships no weights (`best_model.pth` is 0 bytes) and was last pushed in 2021 (V) |

---

## 2. Ranked candidate projects (Task 1)

**Criteria and weights:**
- reuse of weights and pipeline: 25 %
- measurable originality: 25 %
- data access and licence: 15 %
- feasibility on 6 GB: 10 %
- capstone value (application, clarity): 15 %
- low risk: 10 %

Scores are judgements (E) from the evidence below.

| # | Candidate | Reuse | Orig. | Data | Feas. | Value | Risk | **Score** |
|---|---|---|---|---|---|---|---|---|
| 1 | **ARCADE coronary angiography** (+ XCAD/DCA1 external) | 5 | 4 | 5 | 4 | 4 | 3 | **4.30** |
| 2 | **Filament segmentation across instruments**: GONG → CHASE solar satellite (MHAS) + BBSO | 5 | 4 | 3 | 5 | 3 | 3 | **3.95** |
| 3 | **Retinal fundus vessels**, FIVES-led (+ DRIVE/CHASE_DB1/HRF) | 3.5 | 3 | 4 | 4 | 5 | 3 | **3.68** |
| 4 | Pavement/concrete cracks (CrackSeg9k) | 4 | 3 | 4 | 3 | 3 | 3 | 3.40 |
| 5 | Corneal confocal nerves (CORN-1) | 3 | 3 | 2 | 5 | 3 | 2 | 2.95 |
| 6 | Power-line instances (TTPLA) | 3 | 3 | 4 | 2 | 3 | 2 | 2.95 |
| 7 | Glacier calving fronts (CaFFe) | 2 | 2 | 5 | 3 | 3 | 2 | 2.70 |

Dropped after a first look:
- **Roads.** DeepGlobe has restrictive terms; clDice is already benchmarked on roads; images are RGB with bright-on-dark roads.
- **OCTA (ROSE, OCTA-500).** Gated access; bright-on-dark vessels; a crowded field.
- **ISBI-2012 EM.** The scoring server is decommissioned.
- **AutoKary2022, BBBC010.** Objects touch or are not curvilinear; BBBC010 is saturated.
- **Coronal holes, sunspots.** Blob-shaped, multi-channel EUV.

### 2.1 Candidate evidence (condensed)

#### 1 · ARCADE — X-ray coronary angiography
- **Data.**
  - Zenodo 10390295, **CC0**, open access, 451.6 MB (V).
  - 1,500 images per task, split 1000/200/300, 512², COCO polygons with 26 SYNTAX segment classes; test labels included (R/V).
  - Code repo `cmctec/ARCADE`: MIT, 52★ (V).
- **Similarity.** Grayscale; dark contrast-filled vessels on a brighter background; low contrast; 512² images, the same size as our training tile (V/R).
- **Reuse.**
  - Unchanged: encoder/decoder, CLAHE, TTA, fold training, B1 paired sampler, bootstrap.
  - Modified: a 27-channel head; per-class connected components plus a learned single-candidate-per-class selection (the Stage-2 idea); one-to-one PQ per class (`src/metrics/panoptic_quality.py`).
  - Dropped: limb correction, Hann blending (each image is one tile).
- **Baselines (R).** Residual U-Net binary Dice 0.75; YOLOv8x multi-class Dice 0.49; leaderboard F1 ≈ 0.38–0.43.
- **Prior art.** VasoMIM pretrains on 171 k angiograms (R) — in-domain self-supervised learning, not cross-domain.
- **External test sets.** XCAD has 126 labelled test images, with FreeCOS Dice 0.661 and supervised 0.724 (R). It has **no licence**, so use it locally only.
- **Original contribution.**
  - (a) A metric audit (§2.2).
  - (b) Solar vs ImageNet initialisation, measured as label-efficiency.
- **Risks.**
  - Segment labelling needs anatomical context that a curvilinear prior cannot supply.
  - ARCADE labels are reported to be incomplete (R).
  - A 25 vs 26 class ambiguity (R).

#### 2.2 ARCADE scorer audit (V — read in `evaluation/evaluate_segmentation.py`)

The official scorer:
- scores only `segmentation[0]` of each annotation (`calculate_f1_score(k['segmentation'][0], z['segmentation'][0])`);
- keeps only the **first** matched prediction per class (the `continue` once a class has a score);
- when the intersection is a MultiPolygon, keeps only its **largest piece** as TP area;
- sets **every** GT class's score in an image to 0 if the image contains **any** predicted class absent from that image's GT (the `else: temp_dict_class_f1_score[k['category_id']] = 0` branch runs for every GT annotation);
- averages per-image means, so images with few segments weigh as much as complex ones.

We have not verified that the live leaderboard ran exactly this file. We found no published audit (agent search, E). The audit is measurable:
- unit cases that show each behaviour;
- re-scoring the same predictions with and without each rule;
- rank agreement (Kendall τ) between official F1, per-class PQ and pixel Dice across the ≥ 12 models the transfer study produces anyway.

#### 2 · Filament segmentation across instruments (heliophysics continuity)
- **Data.**
  - CHASE (Chinese Hα Solar Explorer — not CHASE_DB1): Zenodo 21582245, **CC BY 4.0**, 1.2 GB, published 2026-07 (V).
  - Its MHAS subset has 120 images, labelled by k-means and then manually corrected, split 4:1:1, so about 20 test images (R).
  - BBSO: NADC DOI 10.12149/101545, 2048², labels from traditional methods; **no licence stated** (V/R).
- **Baselines (R).** Flat U-Net Dice 0.79–0.82; MORDEN F1 0.819 on MHAS. Earlier cross-instrument tests were **visual only** (V).
- **Reuse.** Almost total. Zero-shot inference is possible immediately.
- **Risks.**
  - Each dataset follows different labelling rules, which get confounded with the instrument effect.
  - The test set is small.
  - Same domain, so it may read as an extension of the previous project rather than a new capstone.
- **Best use.** A low-cost companion (an appendix or a short paper), not the capstone itself.

#### 3 · Retinal fundus vessels
Full analysis in §3. Score drivers:
- **For it.** High recognisability and clinical relevance; FIVES has 800 images under CC BY 4.0 (V) at 2048² (R), the same size as our full-disk engine.
- **Against it.** A saturated benchmark; messy licences for DRIVE, STARE and CHASE_DB1 (V); a binary task where our instance tooling is idle.

#### 4 · Cracks
- **Data.** CrackSeg9k: 9,255 images at 400², Dataverse **CC0** (V).
- **Prior work.**
  - OmniCrack30k (code GPL-3.0, nnU-Net weights; data non-commercial on request) reaches clIoU 64 % (R).
  - Topology metrics for cracks and crack↔retina evaluation (LIOT) already exist (R).
- **Fit.** Thin and dark, but RGB and textured.
- **Contribution.** A solar-init label-efficiency study: feasible, but in a crowded field.

#### 5–7 · CORN-1, TTPLA, CaFFe
- **CORN-1.** CC BY 4.0, but access is by request; bright-on-dark nerves 2–5 px wide (V/R).
- **TTPLA.** Apache-2.0, 1,100 images at 4K, 8,083 cable instances; YOLACT mask AP 15.7 (R). The 1–3 px wires strain 6 GB at 4K.
- **CaFFe.** 681 SAR images, CC BY 4.0 (V). A calving front is a region edge, not a dark ridge, so the instance tools are idle and SOTA (353 m) is hard to beat (R).

---

## 3. Retinal vessel segmentation — deep dive (Task 2)

### 3.1 `DIAGNijmegen/drive-vessels-unet` — verified implementation

Repo facts (V):
- Apache-2.0, 7★, 1 fork; last code commit 2022-05-20; about 600 lines.
- A MONAI U-Net (16–256 channels, 2 residual units) with **3-channel RGB** input and 1.63 M params (counted).
- Weights are included in the repo.

| Aspect | Verified behaviour (file:line from the independent review, re-checked) |
|---|---|
| Split | Unsorted `glob` for images and for labels, independently: the first 10 train, the last 10 validate. Pairing and split depend on filesystem order. The DRIVE test set is unused (`train.py:25-36`) |
| Preprocessing / augmentation | Resized to 512² (aspect distorted), /255. **No augmentation** (`dataloader.py:83-116`, `train.py:28-33`) |
| Loss | Unweighted BCE. The Canny boundary weight map is computed and moved to the GPU but **never used** (`dataloader.py:50-67`, `train.py:75-82`) |
| Selection / metrics | Lowest validation BCE over 1,000 epochs. **No Dice, AUC, sensitivity or specificity anywhere.** The Docker test only checks Dice = 1.0 against a stored output (`train.py:93-122`, `test.sh:23-35`) |
| FOV | Never loaded or applied |
| Inference | `skimage.transform.resize` already maps uint8 to [0, 1], then the code divides by 255 again. **The network sees inputs ≈ 255× smaller than in training** (V: 200 → 0.784 → 0.0031 with skimage 0.26). Fixed sigmoid > 0.99 threshold. `inference.py` points to a non-existent `vesselSegmentor/test/1000.0.mha` |
| Dependencies | MONAI 0.4.0 pin. Current MONAI 1.6.2 has no `dimensions=` argument, so the scripts fail on it. The Docker base image is untagged (V) |

**Verdict.** It is a deployment template. Its only uses for us:
- a reference for Grand Challenge packaging (the current GC template may differ; not checked);
- a deliberately weak baseline.

### 3.2 Competing implementations (licence and weights verified by `gh api`)

| Repo | Licence / weights | Reported in-domain | Cross-dataset |
|---|---|---|---|
| agaldran/lwnet (W-Net, 68 k params) | MIT; DRIVE + A/V weights | Dice/AUC: DRIVE 82.8/98.1, CHASE 81.7/98.5, HRF 81.0/98.3 (R) | Yes, 10 sets |
| lseventeen/FR-UNet | MIT; DRIVE, CHASE, DCA1, CHUAC | F1/AUC: DRIVE 0.832/0.989 (R2) | No |
| clguo/SA-UNet | **No licence**; Keras | DRIVE F1 0.826 (R) | No |
| conscienceli/IterNet | MIT; the universal weights **saw the test images** | DRIVE F1 0.821 (R) | No |
| rmaphoh/AutoMorph | Apache-2.0; weights **trained on DRIVE test images** | External F1 0.73–0.78 (R) | External only |
| TY-Shi/LIOT | MIT; DRIVE weights | See §3.4 | Yes |
| ZombaSY/FSG-Net | **No licence** | DRIVE F1 0.832 (R) | — |
| Eyened VascX / RETFound / vesselFM | CC BY-NC / CC BY-NC / non-commercial; vesselFM is **3D only** | — | — |

We found no 2D fundus foundation model with permissive weights. Usable permissive baselines: **LWNet and FR-UNet**. AutoMorph and IterNet weights must **never** be scored on DRIVE.

### 3.3 State of the art, noise ceiling, evaluation pitfalls
- **SOTA (R).** DRIVE F1 ≈ 0.83 and CHASE F1 ≈ 0.81–0.82, with AUC 0.98–0.99.
- **Second observer on DRIVE (R).** F1 0.793; FOV accuracy 0.947. SOTA already "beats" the second human by about 4 F1 points, i.e. models learn annotator 1's style. Differences under 1 point are not meaningful (E).
- **Inconsistent evaluation regions.** Kovács & Fazekas, *MedIA* 75:102300, 2022 (R): of 100 papers, 36 are consistent with FOV evaluation, 28 with all-pixel, and 36 with neither. Only 29 state their evaluation region. Leaving out the FOV inflates accuracy by more than 1.5 %.
- **DRIVE access (V).** DRIVE test labels are withheld on Grand Challenge and scored by submission (mean per-image Dice inside the mask). Copies of the test labels circulate on Kaggle and GitHub. **Use the official submission route**, as with the MAGFiLO rule.

### 3.4 Transfer, pretraining and cross-dataset evidence

**Cross-dataset drops** (R; W-Net trained on DRIVE):

| Test set | Dice | In-domain Dice |
|---|---|---|
| STARE | 79.5 | — |
| CHASE | 75.1 | 81.7 |
| HRF | 70.4 | 81.0 |
| UoA-DR | 38.3 | — |

These values were read from a garbled PDF table; re-check them before citing.

**Pretraining evidence:**
- **ImageNet / SSL vs random init.**
  - Transfusion (NeurIPS 2019, classification): little benefit beyond faster convergence (R).
  - Kukačka 2021, contrastive SSL for vessels: DRIVE +0.21 pp, not significant, at full data; better few-shot performance (abstract V, numbers R).
- **Non-retinal curvilinear sources transferred to retina.**
  - LIOT: CrackTree → DRIVE F1 0.191 → 0.585 with LIOT, against 0.821 in-domain (R).
  - FreeCOS: synthetic curves, zero labels, DRIVE AUC 0.941 (R).
- **Solar/astronomy → medical: none found.** Searches: three web queries (solar filament or astronomy pretraining → vessel or medical transfer) and Europe PMC (`solar AND (retinal vessel OR medical image) AND transfer learning AND (filament OR H-alpha OR sunspot)`): no relevant hits.

### 3.5 Established techniques vs genuine additions

| Established (no credit as novelty) | Genuine, testable additions |
|---|---|
| U-Net with a pretrained encoder; green channel + CLAHE; sliding window + TTA | **H1. Solar-filament intermediate pretraining as initialisation** (no precedent found) |
| clDice / Skeleton Recall / cbDice on DRIVE: Dice gains ≤ 1 pt; β0 error −16 to −70 % (R) | **H2. Where transfer helps**: label-efficiency curves (2–32 images) and cross-dataset shift, not full-data Dice |
| Cross-dataset evaluation itself; domain generalisation (LIOT, VesselMorph) | **H3. Topology losses under domain shift**: reported only in-domain; the one cross-dataset check (Hu's loss in LIOT) showed no gain (R) |
| Biomarkers: tortuosity, fractal dimension, CRAE/CRVE/AVR (AutoMorph, VascX) | **H4. Topology noise ceiling**: second-observer clDice and β0/β1 against observer 1 (not found reported) |

### 3.6 Verdict on Solar-to-Retina

**Feasible and worth testing:**
- The input matches with one channel: the fundus green channel shows vessels dark-on-bright, like Hα filaments.
- The odd image sizes work: 584×565, 960×999 and 605×700 inputs give same-size outputs (V).
- The solar encoder genuinely differs from ImageNet (V).

**Main mismatches:**
- **Scale.** Filament median width is 11 px (p25 8.3) (V); capillaries are 1–2 px. Resampling the retina to match widths is therefore an explicit factor (H).
- **Modality.** RGB → one channel.

**Expected effect (E).** Near zero on full-data in-domain Dice. A detectable effect is plausible only in low-label and shifted regimes. Treat it as a hypothesis with a stop rule (§5), never as a selling point.

---

## 4. Component-level reuse and compatibility

### 4.1 Reuse map (classification cross-checked with the independent review)

| Component | Retina | ARCADE | Note |
|---|---|---|---|
| `TimmUNet` encoder/decoder | Unchanged (1-ch green) | Unchanged (1-ch); 27-ch head for segments | Encoder-only loading = filter `encoder.*` keys (no loader exists yet) |
| Checkpoints | Fold ckpts: full dict incl. optimizer. B1 ckpts: weights only | Same | B1 files need `torch.serialization.safe_globals([TorchVersion])` to load with `weights_only=True` (V) |
| Local ImageNet loader | Keep, but **fail loudly** if the cache file is missing (today it silently trains from random) | Same | `segmenter.py:20-47` |
| BCE / Dice / clDice | Keep after fixing clDice (§4.2) | Same; multi-class Dice | Combo weights re-validated |
| Disk detection | Candidate FOV estimator for sets without masks (H) | Not needed | Must be validated against the provided masks |
| Limb-darkening correction | **Drop** | **Drop** | Solar physics model |
| CLAHE | Keep (single channel) | Keep | Validate the clip limit |
| Annotator merge (`soft`/`majority`) | Useful for 2-observer sets (STARE, CHASE_DB1) | — | Feeds H4 |
| Sliding window + Hann | Unchanged for FIVES/HRF; DRIVE gets overlapping edge windows; error if a side < tile | Not needed (512²) | |
| TTA flip4/D4 | Unchanged, but measure it | Same | |
| Threshold → closing 9 → CC → min area 500 | **Drop**: closing and area filtering delete thin branches. Use an FOV-masked threshold chosen on validation | Per-class CC kept | |
| LightGBM Stage-2 | H: learned filter for spurious fragments, scored by β0 error | **Reused**: choose one candidate per class (the official scorer counts only the first) | |
| Official solar PQ | Not applicable | Use one-to-one PQ per class (`panoptic_quality.py`) | |
| B1 protocol (identical crops per seed, run binding, clustered paired bootstrap, gates) | **Reused, the core of the study** | Same | Cluster = image (no dates) |

### 4.2 Our soft-clDice vs the reference `jocpae/clDice` (V, both sources read; the independent review concurs)

| Aspect | Ours | Reference | Effect |
|---|---|---|---|
| Erosion | 3×1 / 1×3 min pooling | Same | None |
| Dilation | Max of 3×1 and 1×3 (a cross) | 3×3 square | Different opening → different skeleton and gradients, mostly at diagonals and branches |
| Accumulation | `skel += relu(img − open(img))`, then clamp to [0, 1] | Soft union `skel + relu(δ − skel·δ)` | Different overlap handling; the clamp saturates gradients |
| Iterations | 5 | Loss hard-codes 10 | 5 suffices for width ≤ 12 px (floor((w−1)/2)). FIVES at 2048² likely needs more (E) |
| Smoothing | 1e-5 | 1 | Differs for sparse or empty crops |

**Action.** Port the reference skeleton (MIT) with unit tests before any clDice claim. Otherwise "clDice" results are not comparable to the literature.

---

## 5. Proposed original contribution and its validation

**Title (working).** *Does curvilinear pretraining from solar Hα filaments transfer to vessel segmentation? A controlled, label-efficiency and cross-dataset study on coronary angiography and retinal fundus images, with an audit of the ARCADE segmentation metric.*

**Contributions:**
- **C1 (H1/H2).** First controlled test of solar → medical transfer: four initialisations, label budgets, two modalities, cross-dataset shift.
- **C2.** ARCADE scorer audit: code-proven behaviours, their measured effect on scores and on model rankings, and per-class PQ as an alternative.
- **C3 (H3).** Topology loss (reference clDice) vs BCE + Dice under domain shift (ARCADE → XCAD; FIVES → DRIVE/CHASE_DB1/HRF).
- **C4 (optional, H4).** Second-observer topology ceiling on two-observer sets, subject to licence (§6).
- **Engineering deliverable.** A reproducible pipeline and a Streamlit demo (segmentation, uncertainty, error overlays).

**Pre-registered design** (adapted from `docs/B1_PROTOCOL.md`):
- **Arms**, all with the same 1-channel `TimmUNet` and normalisation:
  - random init;
  - ImageNet (conv0 channel-mean);
  - solar encoder with a random decoder;
  - solar full model.
- **Source replicates** for the solar arms: three last-epoch, unselected B1 checkpoints (`b1_base_f0_s2026`, `b1_base_f0_s2027`, `b1_base_f3_s2026`) instead of the epoch-selected E01 folds.
- **Budgets.**
  - ARCADE: 10 %, 25 %, 100 % of the 1000 training images.
  - FIVES: 2, 8, 32 images, and all 600.
  - Fixed update budget per run; ≥ 3 seeds.
  - Within a seed, every arm sees identical crops and augmentations (B1 sampler).
- **Metrics.**
  - Pixel: Dice/F1, AUC, PR-AUC (FOV-masked on retina; per image and pooled).
  - Topology: clDice, β0/β1 error.
  - ARCADE: official F1 (their script, verbatim) plus per-class PQ.
  - Thresholds are chosen on validation only.
- **Decision rule for H1.** "Solar > ImageNet" requires all of:
  - the paired, image-clustered bootstrap 95 % CI of ΔDice excludes 0 on ≥ 2 of 3 low budgets on ARCADE;
  - the same sign in the retinal replication;
  - Δ larger than 2× the seed SD.

  Otherwise report "not supported". That is still a publishable negative finding, because C2/C3 carry the capstone.
- **Threats and controls.**
  - Source-checkpoint variance: covered by the three replicates.
  - Decoder vs encoder transfer: separated by the two solar arms.
  - Scale: a ×1 / ×2 resampling factor at the gate.
  - Test-label hygiene: no circulating DRIVE test labels; AutoMorph and IterNet are not scored on DRIVE; XCAD stays local.

---

## 6. Recommended architecture, datasets, phased plan

```mermaid
flowchart LR
  A[Image: X-ray gray / fundus green] --> B[CLAHE + (x/255-0.5)/0.5 + scale factor s]
  B --> C[TimmUNet DenseNet121, 1-ch<br/>init ∈ {random, ImageNet, solar-enc, solar-full}]
  C --> D1[Vessel head: binary]
  C --> D2[ARCADE head: 27-class segments]
  D1 --> E1[Sliding window + Hann, TTA, FOV-masked threshold]
  D2 --> E2[Per-class CC → learned single-candidate selection]
  E1 --> F[Metrics: Dice/AUC/PR-AUC, clDice, β0/β1, bootstrap CIs]
  E2 --> F2[Official ARCADE F1 (verbatim) + per-class PQ + audit]
```

| Dataset | Role | Licence / access |
|---|---|---|
| ARCADE (syntax task; binary = union of segments) | Primary train/test (1000/200/300) | **CC0**, open (V) |
| XCAD (126 labelled), DCA1 | External test (angiography) | XCAD: no licence, local only (V); DCA1 licence unverified |
| FIVES (800; 600/200) | Retinal primary | **CC BY 4.0** (V); 2048² (R) |
| HRF (45) | Retinal external | CC BY 4.0 (V, agent) |
| DRIVE (40) | Retinal external | No licence; test labels only through the GC submission (V) |
| CHASE_DB1 (28 × 2 observers) | External; H4 | CC BY 4.0 files vs a site notice reserving "AI training" — **ask Kingston first** (V) |
| STARE (20 × 2 observers) | Optional | No licence statement (V) |

**Cost model (E).** 0.37 s per 8×512² update with clDice (measured in B1) ≈ 5.7 Mpx/s.
- ARCADE epoch (1000 × 512²) ≈ 46 s.
- FIVES epoch at native 2048² ≈ 7.4 min.

| Phase | Work | GPU-h (E) | Gate / output |
|---|---|---|---|
| P0 Foundations (2–3 days) | Data and licence log. Reference clDice port + unit tests. Encoder-only loader with loud ImageNet failure. Reproduce LWNet/FR-UNet published weights on DRIVE-train/HRF (inference). Re-run the ARCADE scorer verbatim | ≈ 1 | Baselines reproduce within ±1 pt of reported |
| P1 Gate G0 (1 day) | Zero-shot solar 5-fold ensemble on ARCADE-val and FIVES-val at s ∈ {1, 1.5, 2}, vs a Frangi filter (AUC, PR-AUC, clDice). Few-shot probe: solar vs ImageNet, 2 budgets × 2 seeds | ≈ 2 | Decides whether H1 is the headline or a secondary result; pick s |
| P2 ARCADE study (1 week) | 4 arms × 3 budgets × 3 seeds (binary), plus the segment head for 2 arms × 3 seeds | ≈ 14 | C1 on ARCADE; ≥ 40 models for C2 |
| P3 Retinal replication (4–5 days) | 4 arms × 4 FIVES budgets × 3 seeds; external DRIVE (GC), CHASE_DB1, HRF; clDice vs BCE + Dice under shift | ≈ 13 | C1 replication, C3 |
| P4 Audit + external (3 days) | Scorer unit cases; with/without-rule re-scoring; Kendall τ (official F1 vs PQ vs Dice); XCAD/DCA1 | ≈ 1 | C2 |
| P5 Delivery (1 week) | Streamlit demo, report, reproducibility package (hashes, configs, one-command evaluation) | 0 | Capstone deliverables |
| **Total** | | **≈ 31** | About 4 overnight sessions on the RTX 4050 |

---

## 7. Final selection and justification

**Selected: Solar-to-Vessel Transfer, with ARCADE as the primary benchmark and FIVES-led retina as the replication.**

1. **Maximum reuse.**
   - Grayscale, dark, low-contrast vessels in 512² images match the weights' input regime more closely than RGB fundus does.
   - ARCADE's instance/segment structure is where our instance extraction, candidate scoring and PQ tooling earn their keep. On retina, that tooling would be dropped.
2. **Measurable originality that survives a null transfer result.** Three independent contributions, each with a pre-declared metric:
   - C2 is grounded in code we read;
   - C1 has no precedent we could find;
   - C3 is reported only in-domain.
3. **Clean data and statistical power.** CC0 data with 300 labelled test images, plus a CC BY 4.0 retinal set with a 200-image test split. DRIVE has 20 test images, which cannot resolve sub-1-point effects.
4. **Your retinal interest is kept**, as the replication of the central hypothesis. It is cheap and makes the finding cross-modal instead of anecdotal.

**Alternative A — retina-only (if the preference is firm).**
- Datasets: FIVES primary; DRIVE (GC) / CHASE_DB1 / HRF external.
- Contributions: C1, C3 and C4 on retina.
- Expected: same originality on paper, higher null-result risk, idle instance tooling, more licence friction.
- Score ≈ 3.7 vs 4.3.

**Alternative B — lowest risk, same domain.** GONG → CHASE/BBSO zero-shot and few-shot generalisation benchmark (score 3.95). Excellent as a companion appendix; weak as a stand-alone "new" capstone.

**Do not start from `drive-vessels-unet`.** Use it only as a weak baseline: fix its input scaling or report it as-is with that caveat.

---

## 8. Verification log and key sources

**Locally verified (this session):**
- Checkpoint structure and parameter counts.
- ImageNet init and per-stage drift.
- Forward-pass shape compatibility on CPU.
- DIAG model parameters (1.63 M).
- MONAI 1.6.2 signature.
- skimage scaling.
- DIAG expected output (5.75 % foreground; not scorable without GT).
- ARCADE scorer code and Zenodo licence.
- CHASE solar-satellite Zenodo licence.
- FIVES licence.
- Titles and abstracts of LIOT and Kukačka et al.

**Independent review (read-only, not given our conclusions):**
- DIAG audit with file:line references.
- Reuse classification.
- clDice comparison.
- Transfer-claim risks.
- Its two inferred items (ImageNet loading; double scaling) were then verified by us.

**Research agents:** three parallel, disjoint scopes (retinal landscape; medical/biological candidates; non-medical/solar candidates). Their R and E items are labelled as such above.

**Sources:**
- DIAG repo: https://github.com/DIAGNijmegen/drive-vessels-unet
- clDice: https://github.com/jocpae/clDice
- ARCADE: https://github.com/cmctec/ARCADE · https://zenodo.org/records/10390295 · paper https://europepmc.org/articles/PMC10764944
- XCAD/FreeCOS: https://arxiv.org/abs/2307.07245
- VasoMIM: https://github.com/Dxhuang-CASIA/XA-SSL
- CHASE filaments: https://zenodo.org/records/21582245
- Flat U-Net: https://zenodo.org/records/14610155 · https://arxiv.org/abs/2502.07259
- LWNet: https://github.com/agaldran/lwnet · https://doi.org/10.1038/s41598-022-09675-y
- FR-UNet: https://github.com/lseventeen/FR-UNet
- AutoMorph: https://github.com/rmaphoh/AutoMorph
- LIOT: https://arxiv.org/abs/2202.12587
- Kukačka et al.: https://arxiv.org/abs/2108.02798
- Transfusion: https://arxiv.org/abs/1902.07208
- Kovács & Fazekas 2022: https://dblp.org/rec/journals/mia/KovacsF22.html · https://github.com/gykovacs/retina_vessel_segmentation
- Skeleton Recall: https://arxiv.org/abs/2404.03010
- cbDice: https://arxiv.org/abs/2407.01517
- FIVES: https://figshare.com/articles/figure/FIVES_A_Fundus_Image_Dataset_for_AI-based_Vessel_Segmentation/19688169
- HRF: https://www5.cs.fau.de/research/data/fundus-images/
- DRIVE: https://drive.grand-challenge.org/
- CHASE_DB1: https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/
- CrackSeg9k: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/EGIEBY
- OmniCrack30k: https://github.com/ben-z-original/omnicrack30k
- TTPLA: https://github.com/R3ab/ttpla_dataset
- CaFFe: https://essd.copernicus.org/articles/14/4287/2022/
- CORN: https://zenodo.org/records/19689814
