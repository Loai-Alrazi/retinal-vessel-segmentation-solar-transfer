# Decision Memo — ARCADE vs Retinal Vessel Segmentation

> **Update 2026-11-27: HRF pilot Stage 1 is complete.** Details are in `reports/research/capstone_pilot/STAGE1_REPORT.md`.
>
> **Result at a one-image budget:**
> - The solar encoder is **NOT SUPPORTED** on Dice: Δ +0.17 pp, CI [−0.27, +0.53].
> - It is non-inferior.
> - It gives a consistent exploratory AP gain of +1.07 pp (5/5 replicates).
>
> **Next steps:**
> - Stage 2 at 12 images is no-go.
> - A label-scarce probe (Stage 2-LS, ≈1.1 GPU-h) is proposed, pending approval.
> - §7's "fail → ARCADE" branch should be re-weighed against the measured retina pipeline before it is applied.

Date: 2026-11-27. This revisits `docs/CAPSTONE_PROJECT_SELECTION.md`. Where the two documents differ, this memo applies.

**Constraints observed while writing it:**
- No training was run and no checkpoint was touched.
- No image dataset was downloaded. We fetched only:
  - the ARCADE syntax annotation JSONs and 30 test images (≈ 29 MB, by HTTP range reads from the 451 MB archive);
  - 15 HRF healthy masks, 15 FOV masks and 8 images (≈ 16 MB).

  All of it is in the session scratchpad, not in the project.

**Labels:**
- **V**: verified in this session (code read, data measured, paper read).
- **R**: reported by others, not reproduced.
- **E**: estimate or judgement.
- **H**: hypothesis to be tested.

---

## Bottom line

1. **Do not commit to 31 GPU-h.** The figure was arithmetically consistent, but it funded two full studies and omitted ≈ 8–10 GPU-h of high-resolution retinal inference. A **≈ 3 GPU-h pilot** resolves the one uncertainty that decides the "reuse of training investment" priority (§4).
2. **The comparison is closer than the selection report said. One fact was missing there.**
   - **Image statistics:** ARCADE's at native 512² match the solar data best (V).
   - **Labels:** ARCADE's cover only the named SYNTAX segments. Visible side branches, the catheter and the sternal wires are left unlabelled (V, visual).
   - **Consequence:** a generic "dark curvilinear structure" prior — what the solar checkpoints learned — is partly *penalised* by ARCADE's target.
   - **Retina:** retinal masks label the whole visible tree, the same concept the solar model learned. At native high resolution (HRF), vessel widths overlap the solar ones (V).
3. **Q1 answer.**
   - **Checkpoint reuse (expected):** higher for **high-resolution retina** (HRF, FIVES), lower for ARCADE.
   - **Pipeline reuse:** comparable, but in different parts:
     - retina uses the full-disk sliding-window/Hann engine;
     - ARCADE uses the instance and candidate-scoring tools.
   - **Not demonstrated:** neither checkpoint reuse is shown yet.
4. **Originality.**
   - **ARCADE** has a contribution that does not depend on transfer (a scorer audit). Its scope is narrower than first stated (§6.1) but real.
   - **Retina's** contributions depend more on the transfer and topology experiments.
5. **Conditional recommendation (§7).**
   - First, run the HRF pilot (solar vs ImageNet initialisation).
   - **If it passes:** high-resolution retina, with the transfer study as the headline. This gives the maximum checkpoint reuse and matches your preference.
   - **If it fails:** ARCADE with ImageNet initialisation, led by the scorer audit and per-segment PQ. The solar checkpoints then cannot be the selling point of either medical project.

---

## What this memo corrects in the selection report

| Selection report said | Now |
|---|---|
| ARCADE matches the weights' input regime best, so maximum reuse | True for images (width, channel, contrast) but **false for the target**: labels are selected SYNTAX segments, not all vessels (V) |
| Retina has a scale mismatch (filaments ≥ 8 px vs 1–2 px capillaries) | True **at DRIVE scale only**: 89 % of vessel skeleton length is ≤ 3 px. At native HRF resolution the distribution overlaps solar (V, §2) |
| Scorer audit: "only `segmentation[0]`", "first match", "largest piece", "zeroing" | All present in code (V), but the first two **never affect the ground truth**, which has 1 polygon per annotation; repeats occur in 2/300 test images. They bite only on predictions (§6.1) |
| "Pretraining shows no significant full-data gain for vessels" | One preprint; in-domain SSL **vs random**, not vs ImageNet; 4 runs. Gains appear at 1–2 training images only (§6.2) |
| 31 GPU-h | Arithmetic OK, scope wrong, inference under-counted (§6.3) |

---

## 1. Which project gives the most meaningful checkpoint reuse? (Q1)

"Meaningful" checkpoint reuse requires one of three outcomes, each measurable:
- **(a)** solar-init beats ImageNet-init after fine-tuning;
- **(b)** zero-shot solar predictions are useful (e.g. pseudo-labels);
- **(c)** convergence is faster at equal final quality.

Architecture and code reuse do not count here.

| | ARCADE | Retina (high-res: HRF native, FIVES) |
|---|---|---|
| What the solar model learned | All dark, thin, elongated low-contrast structures in an image, as one class (V: class-agnostic MAGFiLO polygons) | Same |
| What the target asks for | Only named SYNTAX segments. Unlabelled visible branches, catheter and wires count as FP (V, visual, 3 test images; R: labels incomplete) | The whole visible vessel tree (V: HRF manual masks) |
| Input regime | Native grayscale, 512² = the solar training tile; widths match (V) | Green channel of RGB; widths match only at native high resolution (V) |
| Zero-shot usefulness (H) | Likely high recall on all vessels, low precision against SYNTAX labels | Plausible partial vessel maps (untested) |
| All five checkpoints usable as source replicates | Yes | Yes |
| **Expected checkpoint reuse (E)** | **Medium-low**: image match, but the target conflicts with the prior | **Medium**: target and scale match, but higher contrast and an RGB→1-channel loss |
| Pipeline reuse beyond checkpoints (V) | Instance tooling (per-class CC, LightGBM candidate selection, PQ), B1 protocol | Sliding window + Hann + TTA on 2–8 Mpx images, B1 protocol |

**Answer.** Neither project has demonstrated checkpoint reuse. On the evidence, high-resolution retina is the better testbed for reusing the checkpoints, and ARCADE is the better home for the instance tooling.

---

## 2. Is solar → ARCADE transfer more plausible than solar → retina? (Q2)

### 2.1 Demonstrated facts (V, measured the same way on all three datasets)

Method: skeleton-weighted local diameter 2·EDT − 1; contrast (ring − in)/ring with the solar forensics ring (15×15 ellipse). Script: `scratchpad/scripts/characterize.py`.

| | Solar (30 imgs, 2048², one pass) | ARCADE test (300 masks; 30 imgs for contrast) | HRF healthy (15 masks; 8 imgs for contrast) |
|---|---|---|---|
| Channel / polarity | Gray, dark-on-bright (0 % negative contrast, forensics) | Gray, dark-on-bright (0 % of 159 annotations negative) | Green channel, dark-on-bright |
| Local width p10 / p50 / p90 (px) | 5.0 / 9.8 / 19.9 | 4.7 / 7.9 / 15.0 | native 3.0 / 7.5 / 19 · at DRIVE scale 0.5 / 1.2 / 3.2 |
| Skeleton length ≤ 3 px | 3.8 % | 6 % | native 11 % · **DRIVE scale 89 %** |
| Width per object (area / centreline) | 11.1 (spine, forensics) | 11.1 (skeleton) | — |
| Raw contrast, per image (median) | 0.10 | 0.17 | 0.19 |
| After CLAHE | 0.20 (no limb correction) | 0.26 | 0.33 |
| Annotation format | COCO polygons per instance, multi-annotator | COCO polygons, 1 per segment, 25 classes used (V) | Pixel masks of the full tree |
| Annotation scope | All filaments an annotator saw | **Named SYNTAX segments only** | All visible vessels |
| Distractors | Sunspots, plage, limb (negligible FP, forensics) | Catheter, sternal wires, ribs, diaphragm (seen in 3/3 viewed images) | Optic disc, fovea, lesions |

### 2.2 Published evidence
- **Direct evidence: none in either direction.** No solar/astronomy → medical transfer was found (searches in the selection report §3.4).
- **Indirect evidence:**
  - LIOT: a crack → retina model drops to F1 0.19 without adaptation (R). Curvilinear features do not transfer zero-shot across domains for free.
  - FreeCOS: synthetic curves plus *unlabelled target images* work on XCAD and DRIVE (R). Adaptation is what helps.
  - Kukačka: even *in-domain* SSL helps vessels only at 1–2 training images (V, §6.2).
  - VasoMIM: in-domain angiography SSL helps ARCADE (R).

### 2.3 Hypotheses (H, untested)
- **H-A.** Solar-init beats ImageNet-init on ARCADE-binary at low label budgets. *Against:* the label-scope conflict. *For:* the best image match.
- **H-R.** Solar-init beats ImageNet-init on HRF at native resolution at 1–12 training images. *For:* target concept and scale match. *Against:* retinal contrast is ~2× solar, so the low-contrast prior matters less.

**Verdict (E).** Neither is clearly more plausible. ARCADE wins on image statistics, retina on what is labelled. The deciding experiment is cheap (§4). It should be run on the testbed whose labels match the learned concept (HRF): a negative result there is the most informative.

---

## 3. What would distinguish each project from existing GitHub implementations? (Q3)

| | ARCADE | Retina |
|---|---|---|
| Existing implementations | Challenge solutions (YOLOv8-seg, U-Nets; leaderboard F1 ≈ 0.38–0.43, R), VasoMIM SSL (R). Repo `cmctec/ARCADE`: baseline + scorer, no weights (V) | Hundreds of DRIVE U-Nets. Permissive SOTA baselines with weights: LWNet (68 k params), FR-UNet (V). Biomarker tools exist (AutoMorph, VascX) |
| Contribution that holds whatever the transfer result | **Scorer audit**: behaviours shown from code (V); impact on scores and model rankings (to be measured). Per-segment one-to-one PQ with CIs and learned single-candidate selection | Topology loss (reference clDice) **under domain shift** (only in-domain results published, R). Second-observer topology ceiling (not found, E; licence-limited) |
| Contribution that depends on transfer | Solar vs ImageNet label-efficiency on angiography | Solar vs ImageNet label-efficiency + cross-dataset (FIVES → HRF / DRIVE-GC) |
| Measurable by | Score change and Kendall τ of rankings with/without each scorer rule; PQ CIs | Paired ΔDice / ΔclDice / Δβ0 with bootstrap CIs over seeds and images |
| Novelty risk | Medium-low: no audit found (agent search, E). Organisers' docs were never posted (V) | Medium: crowded field; contributions are study-type, not model-type |

---

## 4. Minimal pilot — solar vs ImageNet initialisation under identical conditions (Q4)

**Question.** Does starting from your solar checkpoint improve vessel segmentation over the standard ImageNet start, on real annotated data, when only initialisation differs?

| Item | Specification (pre-register before running) |
|---|---|
| Data | **HRF** (CC BY 4.0, 45 images, native 3504×2336, manual masks + FOV masks). Download ≈ 70 MB in total, at pilot time |
| Split | The LWNet split, which Kukačka states they followed. Verified in `agaldran/lwnet/get_public_data.py`: sorted names, first 15 for training (images 01–05 of each category), remaining **30 for test** (06–15); validation = last 20 % of training = **image 05 of each category** (3), used **only** to choose the threshold. Training pool = images 01–04 of each category (12) |
| Budgets | **1 image** (where an effect is plausible) and **12 images** (the whole remaining pool) |
| Arms (2) | **IN**: ImageNet DenseNet121 encoder (conv0 channel-mean, local cache; must load or abort) + random decoder. **SOL**: full solar checkpoint (encoder + decoder) |
| Replicates | Budget 1: **5 seeds**, where seed *s* pairs ImageNet seed *s* with **solar fold-*s* checkpoint**, so all five checkpoints are used. Budget 12: 3 seeds (folds 0–2) |
| Held identical | `TimmUNet`; green channel → CLAHE(2.0, 8×8) → (x/255 − 0.5)/0.5; native resolution; 512² random crops (≥ 50 % FOV); B1 seeded sampler and augmentation (mild noise); BCE + Dice (no clDice, to avoid the implementation question); AdamW 3e-4, wd 1e-4, cosine with 5 % warmup, AMP, batch 8; updates: 800 (budget 1) / 2000 (budget 12); last checkpoint, no epoch selection; sliding window 512/384 + Hann + flip4 |
| Metrics | Primary: mean per-image **Dice inside the FOV** on the 30 test images, at the threshold chosen on validation. Secondary: AUC, PR-AUC (threshold-free), clDice and β0 error on hard masks (metrics only), validation Dice at 25/50/75/100 % of updates (convergence) |
| Zero-shot diagnostic (not decisive) | 5-fold solar ensemble, no training, on the HRF test set and the ARCADE val set: PR-AUC against labels and against a Frangi-filter baseline |
| Statistics | Paired per (seed, image). Δ = SOL − IN. Report the mean Δ over seeds, the seed SD, and a two-level bootstrap 95 % CI (resample seeds, then images) |
| Decision rule | **Supported** iff at budget 1: Δ̄ ≥ +1.0 Dice pp, CI lower bound > 0, and ≥ 4/5 seeds positive. **Harmful** iff the CI upper bound < 0. Otherwise **not supported**. Budget 12 is reported, not decisive (expected ≈ 0) |
| Known threats | One shared learning rate may favour one arm: if Δ̄ falls within ±0.5 pp of the bar, run an LR check {1e-4, 3e-4, 1e-3} per arm on validation before concluding. 30 test images: the image-level CI is wide, which the seed bootstrap reflects. The SOL arm has a pretrained decoder; that is the practical question, and encoder-only attribution is deferred |
| Cost (E) | 0.34 s/update (measured, 8×512², no clDice). Budget 1: 10 runs × ≈ 6 min. Budget 12: 6 runs × ≈ 13 min. Zero-shot ≈ 10 min. **≈ 2.5–3 GPU-h**. The absolute minimum (budget 1 only) is ≈ 1.2 GPU-h |
| ARCADE variant (only if ARCADE is chosen) | Same spec, binary = union of SYNTAX polygons; budgets 50 / 1000 images; val 200 / test 300 (official); no FOV; ≈ 3 GPU-h. Interpret against the label-scope caveat |

---

## 5. Costs, risks, evaluation limits and acceptance criteria (Q5)

| | ARCADE (single project) | Retina, high-res (single project) |
|---|---|---|
| Engineering (E) | 6–9 days. COCO polygon loader and rasteriser; binary + 27-class heads; per-class CC and candidate selection; **mask → COCO polygon export** (multi-part masks must be handled, given the scorer); scorer harness; per-class PQ; audit cases | 4–6 days. HRF/FIVES loaders with FOV; green-channel preprocessing; FOV-masked sliding-window inference (existing engine); vessel metrics (Dice, AUC, PR-AUC, clDice, β0); DRIVE Grand Challenge submission |
| GPU-h (E) | Pilot ≈ 3. Main ≈ 4–6 (binary + segment models × 3 seeds; ARCADE transfer arm only if the pilot passes). **Total ≈ 7–9** | Pilot ≈ 3. Main ≈ 10–15 (3 arms × 2–3 FIVES budgets × 3 seeds; FIVES 2048² inference ≈ 7 min/run; topology factor ≈ 3). **Total ≈ 13–18** |
| Main risks | Label scope confounds binary-vessel metrics and transfer; low absolute segment scores; the audit needs the official scorer **executed** (currently blocked by the session's permission policy); no confirmation that the file was the leaderboard scorer | Null transfer result; saturated full-data benchmark; DRIVE/STARE without licence and CHASE_DB1 licence conflict (external tests limited to HRF, FIVES, DRIVE-GC); FIVES width scale unmeasured (may need ×1.5 upsampling, ≈ 2.25× cost) |
| Evaluation limits | Binary Dice measures "SYNTAX-segment selection", not vesselness; the official F1 has the quirks in §6.1; complete-label external sets have licence problems (XCAD: none; DCA1: unverified) | HRF test 30 images; DRIVE test 20 images, scored only through Grand Challenge; second observer F1 0.79 vs SOTA 0.83, so full-data deltas < 1 pp are uninterpretable; FOV conventions must be stated |
| Acceptance | (1) Each scorer behaviour reproduced on constructed cases with the official file. (2) Impact on ≥ 2 trained models (score with/without each rule; ranking change across ≥ 6 models). (3) Binary baseline ≥ 0.75 Dice (paper's residual U-Net, R). (4) Segment model official F1 in the leaderboard range, plus PQ with CIs | (1) Reproduce LWNet's published HRF/DRIVE weights within ±1 pp of reported Dice (inference only). (2) Our HRF Dice within 2 pp of LWNet's 81.0. (3) The transfer claim passes the pilot rule and replicates on FIVES with the same sign. (4) Topology claim: β0 error reduced with CI > 0, Dice drop ≤ 0.5 pp |

---

## 6. Requested verifications

### 6.1 ARCADE scorer — exact scope

Our reading of `evaluation/evaluate_segmentation.py` was checked against an independent AI-assisted read; the scope column uses the real test GT.

| Behaviour (code) | Scope on real GT (V) | Practical effect |
|---|---|---|
| Uses only `segmentation[0]` of GT and of predictions | GT: 7,816/7,816 annotations have exactly one polygon, so **no GT effect** | A multi-part predicted annotation is scored on its first part only, so exporters must merge or choose parts |
| Per class, only the first GT annotation and the first same-class prediction are paired (`continue` once scored) | GT repeats a class in 2/300 test images (2/1,672 annotations), so negligible | Extra predictions of a present class are **ignored** (no FP penalty). If a wrong one is listed first, it is the one scored (order-dependent) |
| A prediction whose class is absent from the image's GT sets **every** GT class of that image to 0 (the `else` branch runs for each GT annotation and overwrites; order-independent) | Applies to any image | One tiny spurious-class polygon zeroes the whole image. A strong incentive to under-predict classes |
| MultiPolygon intersection → only the largest piece kept as TP; FP and FN then computed against that piece | Depends on prediction shapes (unmeasured) | F1 understated when a prediction overlaps GT in several pieces |
| Mean over images of the per-image mean over GT classes | — | Images with few segments weigh the same as complex ones |
| Invalid polygon → `buffer(0)` repair; if it splits into pieces, an identical copy scores largest / total | Invalid GT polygons: test 13/1,672, val 7/1,168, train 79/4,976. Only 1 (test) and 1 (train) split into pieces; the self-score loss is < 10⁻⁴ (V, own shapely check, `scripts/polygon_validity.py`) | **Negligible on real GT**. Degenerate (zero-area) first polygons score 0; malformed annotations and images without GT crash the scorer (`mean([])`) |

**Independent confirmation.** An AI reviewer was given only the code and our questions, not our conclusions (a session file). It confirms every row with line citations. It adds: the last piece wins on MultiPolygon area ties; duplicate filenames can mix scores across images; the asserts compare only the counts of images and categories.

**Net scope.** The GT-side quirks are negligible. The substantive behaviours all act on **predictions**: the image-zeroing rule, first-only selection, MultiPolygon under-counting and macro averaging. Their practical size can only be measured on model outputs. The audit is therefore a real contribution, but its **magnitude is unknown** until models exist.
| Leaderboard provenance | README: "evaluation… mean F1 on 300 images"; the evaluation README is a stub ("Will be updated on 02.06.2023"). The script reads `/opt/app/ground-truth/…` and `/input/…`, the Grand Challenge container paths | Very likely, **not confirmed**, that this is the leaderboard scorer |

**Not yet shown.** Numeric demonstrations of these behaviours on the real test GT (e.g. "spurious class in 10 % of images → score 0.90") are scripted (`scratchpad/scripts/eval_scope.py`) but **not executed**: the session's permission policy blocked running the downloaded scorer. Running it needs your explicit approval. It uses CPU only and takes seconds.

### 6.2 Kukačka et al. 2021 (arXiv 2108.02798v1, preprint) — read from the PDF (V)

**What was compared:** contrastive SSL on EyePACS fundus images (in-domain) vs **random initialisation**. **Not** vs ImageNet, and not cross-domain.

| Setting | Δ Dice (SSL − random) | Runs | Significant? |
|---|---|---|---|
| Full data, DRIVE | +0.21 pp [−0.21, 0.63] | 4 splits | No |
| Full data, CHASE-DB | −0.25 pp [−1.13, 0.64] | 4 | No |
| Full data, HRF | −0.11 pp [−0.40, 0.19] | 4 | No |
| Few-shot DRIVE, 1 image | +2.98 pp, one-sided CI [0.11, ∞) | 4 | Yes |
| Few-shot DRIVE, 2 images | +0.42 pp [0.01, ∞) | 4 | Yes (barely) |
| Few-shot HRF, 1 image | +4.12 pp [0.90, ∞) | 4 | Yes |
| Few-shot HRF, 8 images | +0.28 pp [−0.03, ∞) | 4 | No (the paper calls it significant; its own CI includes 0) |
| Few-shot CHASE-DB | No difference, even at 1 image | 4 | — |
| Cross-dataset (trained on DRIVE) | Better in 4 of 6 targets | 12 | Only DR HAGIS (+0.62) and AV-WIDE (+1.89) |
| Convergence | Fewer epochs to the best validation score | — | Yes for vessels |

**Correct use in this project:** a benchmark for the effect size we may hope for (≈ +3–4 pp at 1 image, vanishing by about 8 images). It is **not** evidence about solar or ImageNet initialisation.

### 6.3 Is 31 GPU-h justified?
- **Arithmetic: consistent** with the measured 0.37 s/update (8×512² with clDice, B1).
  - ARCADE: 36 runs × 3000 updates ≈ 11.1 h, plus segment runs ≈ 3.1 h.
  - Retina: 60 runs × 2000 updates ≈ 12.3 h.
  - Other phases ≈ 4 h.
- **Not justified as a commitment:**
  - (a) ≈ 13 h funded a second full study, which you have ruled out.
  - (b) **≈ 8–10 h of FIVES 2048² test inference was omitted.** 60 runs × ≈ 7–10 min; B1 measured ≈ 15 min to evaluate 199 images at 2048².
  - (c) Update budgets were assumed, not derived from learning curves. The full-data FIVES arm, at ≈ 1.7 epochs, was likely under-trained.
  - (d) It front-loaded 96 runs before any evidence that solar initialisation matters.
- **Replacement:** pilot ≈ 3 GPU-h, then one project at ≈ 7–9 (ARCADE) or ≈ 13–18 (high-res retina) GPU-h in total, as estimated in §5.

---

## 7. Conditional recommendation

```text
Step 0 (no training, approval needed): run the scorer demonstrations (CPU, seconds) + zero-shot diagnostics (≈10 min GPU).
Step 1: HRF pilot, solar vs ImageNet (≈3 GPU-h, §4).
  ├─ SUPPORTED   → Retina, high-resolution (HRF + FIVES; DRIVE via Grand Challenge).
  │                Headline: solar-init label-efficiency and cross-dataset transfer.
  │                Second: topology loss under shift. Maximum checkpoint reuse + your preference.
  ├─ NOT SUPPORTED / HARMFUL → ARCADE, ImageNet-init.
  │                Headline: scorer audit + per-segment PQ with learned candidate selection.
  │                Report the HRF null as motivation. Checkpoints are not the selling point.
  │                If checkpoint reuse is non-negotiable, the only guaranteed route is the
  │                same-domain project (GONG → CHASE/BBSO filaments, selection report Alt. B).
  └─ BORDERLINE (within ±0.5 pp of the bar) → LR check per arm, then decide by the same rule.
```

**If you must decide without the pilot (E):**
- For **maximum reuse of the checkpoints**, choose high-resolution retina.
- For **guaranteed originality with reliable data**, choose ARCADE.

The pilot costs ≈ 3 GPU-h and tells you which priority you can actually satisfy, so we recommend running it first.

---

## Appendix — new measurements and files (scratchpad; not in the repo)
- `scripts/httpzip.py`: zip member extraction by HTTP range (Zenodo honours `Range`; FAU serves HRF zips).
- `scripts/characterize.py`, `characterize_out.json`: width and contrast table (§2.1).
- `scripts/eval_scope.py`: scorer demonstrations (**not run**, permission).
- `papers/kukacka2021.pdf` / `.txt`: source for §6.2.
- `arcade_overlay.png`: label-scope visual check (test images 3, 11, 24).
