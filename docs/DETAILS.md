# TRACE: details

Technical reference for TRACE (TEM Root-cause Attribution of Change Events), Machine Learning for Microscopy Hackathon 3, problem 1.10. The [README](../README.md) is the one-page overview. This file gathers the method, the clues the classifier uses, the training data (including our simulator runs), all results with their source files, the explained failure, the limits and the commands to reproduce everything. Every number here comes from a file in `results/` or from the scripts named next to it.

Team: Jonathan Hadji-Minaglou, Benjamin Rotonnelli, Mohamed Lahouij, Heba Elmaghrabi.

## Contents
1. Task and data
2. Method and clues (features)
3. Training: kit dev cases and our simulated series
4. Results on the 30 labelled kit cases
5. One failure explained (case-031)
6. Source dimming and dose
7. Limits
8. Reproduce
9. Files

## 1. Task and data
- Kit: [Advanced-EM/TEM-view-hackathon-2026](https://github.com/Advanced-EM/TEM-view-hackathon-2026), challenge 05. The kit is "All Rights Reserved", so it is not copied here.
- Size: 90 simulated series, each 5 frames of 112 x 112 Poisson counts taken 2 s apart, plus the logged stage position (~0.02 nm error).
- Labels: 30 dev cases are labelled, 60 test cases are unlabelled, and the classes are balanced.
- Score: macro-F1 x 100 over all test cases, averaged with the macro-F1 on the contested specimens (graphene and apoferritin in ice, which occur in all three classes).

## 2. Method and clues (features)
`tem_origin/features.py` computes one feature group per technique. `scripts/evaluate.py` runs leave-one-out on the dev cases, writes the ablation, and predicts the test set.

1. **Registration:**
   - Shift every frame back by the logged stage position (image shift = -stage / pixel size; the sign was checked with phase correlation).
   - Refine with phase correlation, keeping only corrections within ±2.5 px, because a lattice repeats and larger answers are aliases.
   - Refine again with one large IC-GN subset.
   - The correction, in units of the 0.2 Å stage error, measures drift the stage log does not show.
2. **Poisson change:** with counts, (a - b) / sqrt(a + b) has variance 1 when only noise differs. Both frames are smoothed with σ = 1 px and the smoothing's variance factor is applied. The excess over 1 measures real change, computed between consecutive frames and against frame 0.
3. **Step vs ramp (CUSUM):** from the consecutive change series:
   - the share of the largest step (1 = one jump = a knob);
   - the number of steps above 25 % of the largest;
   - the onset;
   - the slope.

   The rule underneath is "a knob changes things once, dose keeps changing them".
4. **IC-GN residual field** (8 px grid): rigid residual, spatial spread, non-affine part, affine scale and rotation (focus or magnification), and subset ZNCC with its drop over time.
5. **Power spectrum:** it does not depend on where the specimen sits. Features: band ratios (focus), ellipticity (astigmatism), lattice-peak strength (loss of crystalline order under the beam), and step vs ramp of the spectrum change.
6. **Detector:** the rise, relative to frame 0, of the largest robust pixel z-score and of the column/row-mean z-scores. The rise is used rather than the level, because SrTiO3 lattice rows give large column scores in every frame.
7. **Other techniques**, each its own group: DIS flow, PIV, Fourier-Mellin, dot tracking, Canny edges, CLAHE + ZNCC, a per-pixel Kalman filter, a GP fit to the residual field, row/column offsets, and the uncertainty predicted by a small displacement network (`models/displacement_net.pt`, see below).
8. **Classifier:**
   - Features are transformed with sign(x)·log(1+|x|) and standardised, then fed to a multinomial logistic regression (C = 0.3).
   - Specimen prior from the kit README: UiO-66 is always beam; Au, Si and SrTiO3 are never beam.

## 3. Training: kit dev cases and our simulated series
The submitted model is trained on the 30 labelled kit dev cases (`models/classifier_kit_dev.joblib`). To check it without kit labels, we also trained the same method only on series we generated with the kit's simulator.

The generator is documented as a tool of its own in [SIMULATOR.md](SIMULATOR.md) (options, output format, recipe, reproducibility).

Scripts: `scripts/simulate.py` (data), `scripts/cache_features.py`, `scripts/experiments.py`; outputs in `results/round2/`. All scores below are the kit's final score on the 30 labelled kit dev cases.

**1. We generated 800 labelled series ourselves with the kit's simulator (TEM-view, headless).**
- How they were made:
  - The specimen, kV, pixel size, dose rate, counts and stage steps are drawn from the kit's own metadata.
  - Defocus (and thickness for crystals and the metal-organic framework, MOF) is random per series.
  - Instrument cases get a focus step, an astigmatism step, unlogged drift, or a detector defect (hot pixels or a column) from a random frame on.
  - Beam cases get no specimen reset and 1-20x the dose rate.
  - This recipe is our own, because the organisers' generator is not public.
- **Trained only on these 800 series, the model scores 64.4 on the 30 kit dev cases.** No kit label was used, so this is a held-out score, against 51.2 for the kit baseline.
- Adding the 800 series to the 29 kit dev cases in leave-one-out does not help (55-60). The kit's own cases are closer to the hidden test than our simulations are, so for the submission we keep the model trained on the kit dev cases.

| setting | final |
|---|---|
| kit baseline | 51.2 |
| round 1: logistic regression on 29 kit dev cases, leave-one-out (optimistic, features designed on dev) | 76.5 |
| round 1, 5-fold x 20 | 67.2 |
| **trained on our 800 simulated series only (no kit labels)** | **64.4** |
| 29 kit dev + 800 simulated, leave-one-out (sim weight 0.1 / 0.3 / 1) | 59.4 / 55.4 / 60.2 |
| leave-one-specimen-out, kit dev only / + simulated | 57.0 / 54.4 |
| scaling with the 60 unlabelled test series + self-training (p > 0.8) | 64.8 |
| round 1 forced to 10/10/10 (the kit says the classes are balanced) | 65.3 |
| short rule tree, depth 2-3, kit dev only / kit dev + 800 simulated | 45.7-51.1 / 48.7 |

**2. Leave-one-specimen-out:** 57.0, i.e. training without a specimen and testing on it.
- The method still beats the baseline on a material it has never seen, but by less.
- Our simulated series do not close that gap (54.4).

**3. Unlabelled test series:** using them for scaling and self-training lowers the score (64.8), so they are not used.

**4. "Not sure":** abstaining when the top probability is below a threshold (submitted model, dev leave-one-out, `results/dev_loo_predictions.csv`):

| threshold | 0 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|
| dev cases kept | 30 | 24 | 17 | 13 |
| accuracy on kept cases | 0.83 | 0.88 | 0.94 | 1.00 |

We flag cases below 0.6 as "not sure": 11 of the 60 test cases. These flags come from the round-2 logistic regression on all feature groups (intensity included, `results/round2/test_predictions.csv`); `results/round2/not_sure.csv` gives the same table for that model (30 / 22 / 16 / 13 dev cases kept, accuracy 0.83 / 0.86 / 0.88 / 1.00).

**Polish:**
- **Artifact kind and onset frame:** trained on the simulated series, where both are known.
  - Kind (sample / focus / astigmatism / drift / detector / damage) is right in 76 % of simulated cases (5-fold).
  - The onset frame of an instrument change is exact in 71 % and within one frame in 93 %.
  - Both columns are in `results/round2/test_predictions.csv`.
- **Explainable rules:** a depth-2 or depth-3 decision tree scores only 46-51 on dev (`results/round2/rule_tree.txt`). Its first split, on the simulated data, reproduces the kit's own rule: a ZNCC drop concentrated in one step means instrument, spread over steps means beam. We do not submit the tree. The explanation we give instead is the ablation: step vs ramp and the IC-GN residual field carry the result.
- **Class balance:** forcing 20/20/20 lowered the dev score (76.5 -> 65.3), so the submitted predictions are not rebalanced. A rebalanced file is in `results/round2/predictions_balanced.csv`.

**Bonus on the kit's own series** (`python -m scripts.bonus_kit`, `results/bonus/`, `figures/bonus_onset_kit.png`). The kind and onset models above are trained only on our generated series. Here they are applied to the kit's series, which come from the organisers' own generator. The kit's series are simulations too: no real microscope series was available to us, so "real series" in the kit's bonus sense is still open.
- **Kind, scored through the origin it implies:** the kit labels give the origin, not the kind. Each predicted kind implies an origin: focus, astigmatism, drift and detector mean instrument, damage means beam, sample means sample. Scored this way, the kind model gives 66.4 on the 30 labelled kit cases (73 % right; kit baseline 51.2). Of the 10 kit instrument cases, 9 are called instrument: 3 focus, 4 astigmatism, 2 detector. Which of these kinds is right cannot be checked, because the kit gives no kinds.
- **Onset, unscored on kit series:** the kit gives no onset labels. The figure shows, for the 10 kit instrument cases, the change beyond shot noise at each step, with our predicted onset. In 4 of them, one step clearly holds most of the change (over 60 %). There, our predicted onset matches that step in 2 cases, is one frame early in 1 and two frames early in 1. On our own series with such a clear step, the same model is exact in 82 % and within one frame in 98 % (55 cases). Our reading: the onset model transfers less well to the organisers' generator than the origin and kind models do. A 4-case check cannot establish this.
- Kind and onset for the 60 test cases: `results/bonus/kit_test_kind_onset.csv`.

**Submitted file:** `results/predictions.csv` (round-1 model, unchanged: 16 sample, 25 instrument, 19 beam). `results/round2/test_predictions.csv` adds probabilities, "not sure", artifact kind and onset frame for the same predictions.

Re-run round 2:
```bash
# rebuild the submitted round-2 numbers from the saved feature table (seconds; needs the kit features from scripts.evaluate)
cp results/round2/sim_features.csv.gz sim_features_submitted.csv.gz
python -m scripts.experiments --sim-features sim_features_submitted.csv.gz
```
The submitted series were made with an earlier version of `scripts/simulate.py`, and simulating again does not give the same series twice (see `docs/SIMULATOR.md`, Reproducibility). Over three from-scratch runs (one by us, two by an independent tester), the model trained only on simulated series scored 54.2, 59.8 and 64.4. In two of them, the rule tree scored 58.0 and 64.3 and kit + simulated at weight 1 scored 61.3 and 59.8; leave-one-specimen-out with simulated series gave 49.4 both times. In one fresh run the kind model's origin score (66.4 with the submitted series) was 55.6. Treat the round-2 numbers as one draw with a spread of about 10 points.

Simulate from scratch:
```bash
git clone https://github.com/Advanced-EM/TEM-view.git /tmp/TEM-view && git -C /tmp/TEM-view checkout 54f8bba11a448ea0872020695580ede2923d27b8
export KIT=/tmp/TEM-view-hackathon-2026 TEMVIEW_ROOT=/tmp/TEM-view      # Node.js >= 20 needed
for s in 1 2 3 4; do python -m scripts.simulate --n 200 --seed $s --out data/sim/part$s & done; wait   # ~6 min; check that every part has cases.csv
for s in 1 2 3 4; do python -m scripts.cache_features data/sim/part$s; done                             # ~5 min each
python -m scripts.experiments
```

## 4. Results on the 30 labelled kit cases (leave-one-out unless stated)
| | final | all | contested |
|---|---|---|---|
| kit public baseline (its `baseline.py`, run by us) | 51.2 | 50.0 | 52.4 |
| ours: all techniques, logistic regression, specimen prior | **76.5** | 83.5 | 69.4 |
| ours: same, no specimen prior | 74.7 | 80.0 | 69.4 |
| ours: all techniques, random forest, specimen prior | 46.0 | 61.7 | 30.4 |

How far to trust the 76.5 (`results/stats.json`):
- **Bootstrap over the dev cases:** 90 % interval 59.5-90.4.
- **Permutation test:** with the labels shuffled, the same pipeline scores 28.4 on average (95th percentile 45.8), so p = 0.005 with 200 shuffles.
- **Repeated stratified 5-fold cross-validation:** 67.2 ± 6.3 (range 57.4-83.0, 20 repeats). Each model there trains on 24 cases instead of 29, so this is lower.
- **Model choice:** logistic regression (C = 0.3, fixed before running) was chosen over the random forest after seeing both scores. That choice is a small optimistic bias.
- **Feature design:** the features were designed while looking at the feature values of the dev cases (labels included). Treat 76.5 as optimistic and the 5-fold 67 as the more conservative dev estimate (our judgement).

Frames needed (the kit asks "how many frames do you need?"), using the first n frames only:

| frames | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| final (dev, leave-one-out) | 27.9 | 47.7 | 61.8 | 76.5 |

All five frames matter. A step and a ramp can only be told apart once several changes have been observed.

Per-technique ablation: see `results/ablation.md`.
- Strongest alone: CUSUM step-vs-ramp (65.4), IC-GN residual field (59.7), ZNCC (53.2), detector checks (52.2).
- Largest loss when removed: CUSUM (76.5 -> 50.4) and IC-GN (-> 61.8).
- Removing CLAHE, PIV or the displacement network changes nothing (76.5). The intensity features also changed nothing and are left out of the default model (see "Source dimming and dose").
- One dev case moves the score by 3-7 points, so smaller differences are noise.

"Not sure" output: split-conformal sets at 80 % target coverage.
- Dev: leave-one-out coverage 0.83 with a mean set size 1.03.
- Test: 1 of 60 cases gets a set with more than one origin and 1 gets an empty set (`results/test_predictions_with_sets.csv`). The separate "not sure" flag (top probability below 0.6, round 2) marks 11 of 60.

Test predictions (`results/predictions.csv`, the kit's submission format) come out as 25 instrument, 19 beam and 16 sample. The kit says the classes are balanced (20 each), so we probably over-call "instrument", the same failure the kit notes for its own baseline (our judgement).

Per-class confusion (dev, leave-one-out; `results/confusion.csv`, `figures/confusion.png`):

| true \ predicted | sample | instrument | beam | recall |
|---|---|---|---|---|
| sample | 8 | 1 | 1 | 80 % |
| instrument | 2 | 8 | 0 | 80 % |
| beam | 1 | 0 | 9 | 90 % |
| precision | 73 % | 89 % | 90 % | |

On dev, instrument is missed rather than over-called; on test, the model calls instrument 25 times. With 10 cases per class, both can be chance.

Dev errors (5 of 30): 3 apoferritin cases (`bio`, the low-contrast specimen), 1 Au instrument case called sample, 1 graphene sample case called beam.

**Local change maps per cause** (`python -m scripts.local_maps`, `figures/local_maps_sim.png`, `results/local_maps_sim.csv`; our own simulated series, never kit images): for one series per kind of change, frame 0, frame 4 after the stage log, the per-pixel Kalman surprise at the largest step, the rigid drift the stage log does not show, and the change per 2 s step. Focus, astigmatism and detector changes appear as one jump that stays; a detector defect is a single column. Sample change and beam damage are local and weak in single examples, which is why the classifier combines many measures and why graphene and apoferritin are the contested cases. The figure visualises existing features; the classifier is unchanged.

## 5. One failure explained (case-031)
**One failure explained** (`python -m scripts.failure_analysis`, `figures/failure_case-031.png`, `results/failure_case-031.csv`): case-031 is apoferritin whose specimen really changed; the model, refit without it, calls it instrument (p = 0.67 vs 0.22 for sample). The change sits in the power spectrum and is concentrated in one step, and the per-pixel Kalman surprise is largest in the last frame. A focus or astigmatism step looks like that. The CUSUM shape (still rising at the end, like a ramp) and the shot-noise test pushed back towards sample, but not enough. This is the confusion the kit warns about for real specimens.

## 6. Source dimming and dose (`python -m scripts.source_dose`, `results/source_dose.json`)
Would a slowly dimming electron source fool the classifier? In the kit, the mean counts of every series stay constant to about 0.01 %. Its "instrument" class also lists no source change. So the scores cannot depend on dimming. We tested robustness anyway: each labelled kit series was dimmed by 2 % or 5 % per frame, keeping the noise Poisson, then predicted by models trained on the other 29 unchanged cases.
- **With all feature groups:** 17 of 30 predictions flip to "instrument" and the score falls from 76.5 to 26.2. The intensity features see a mean change hundreds of times larger than anything in the kit's training cases.
- **Without the intensity group:** the score is the same 76.5 on unchanged data, and dimming flips only 1 (2 %) or 3 (5 %) of 30 predictions (72.2 / 68.2). The test predictions are identical to the submitted ones. The shot-noise test rescales each frame to the same mean, so a dimming does not count as structural change. The model without the intensity group is therefore the default (`DEFAULT_GROUPS` in `tem_origin/features.py`; `--groups` in `scripts/evaluate.py` still takes any list). The 5-fold, permutation, frames-needed and "not sure" numbers above are from this default model; the round-2 experiments used all groups.
- **Dose as a feature:** adding the dose rate and accumulated dose from `cases.csv` does not raise the score (76.5 without intensity; 70.1 with all groups). The images already show the damage the dose causes.

## 7. Limits
- **Simulated data only:** every number comes from simulated series (the kit's 90, plus 800 of our own in round 2). The bonus (kind, onset) is shown on the kit's series as well as ours, but onset cannot be scored there, and no real microscope series was tested. The kit warns that data from one simulator can teach that simulator's signature.
- **No test score:** the organisers hold the test labels.
- **Runtime:** timings are Python on a 4-core CPU.
- **Optimism:** the features were designed while looking at the dev cases, and the classifier type was chosen after seeing both scores, so 76.5 is optimistic; 5-fold 67.2 and the label-free 64.4 are the more conservative estimates.
- **Small dev set:** 30 cases, 10 per class; one case moves the score by 3-7 points.

## 8. Reproduce
Tested from a clean clone on Linux (Python 3.13, 4 CPU cores, 15 GB memory (RAM), no GPU) on 17 Dec 2026. No GPU is needed. RAM: 4 GB is enough. Disk: the kit is small (a few MB); the Python packages take about 6 GB on Linux because pip's default PyTorch includes GPU libraries. PyTorch is only used by one feature group that does not change the score: delete the `torch` line from `requirements.txt` to skip it (the group is then left out). Needs `git`.

**1. Set up** (about 1 min plus downloads)
```bash
git clone https://github.com/jonnyHM/mic-hackathon-2026-1-10.git
cd mic-hackathon-2026-1-10
python3 -m venv .venv && source .venv/bin/activate      # Windows: py -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Python 3.12 or 3.13 (the versions in `requirements.txt` were tested with 3.13).

**2. Get the data** (a few seconds). The kit is "All Rights Reserved", so it is fetched from its own repository, not copied here.
```bash
bash scripts/get_data.sh            # clones the kit to /tmp, copies challenge 05 data to data/kit, runs the kit's baseline
```
On Windows without bash (PowerShell; same three steps, not tested here):
```powershell
git clone --depth 1 https://github.com/Advanced-EM/TEM-view-hackathon-2026.git ..\TEM-view-hackathon-2026
mkdir data\kit; Copy-Item -Recurse ..\TEM-view-hackathon-2026\challenges\05-sample-instrument-beam\data\* data\kit\
python ..\TEM-view-hackathon-2026\challenges\05-sample-instrument-beam\baseline.py data\kit data\kit\baseline_pred.csv
```

**3. Quick start** (about 2 min on 4 cores)
```bash
python -m scripts.evaluate --quick --out results/quick
```
Expected: the printed table has `kit public baseline ... 'final': 51.2` and `ALL techniques + specimen prior, lr ... 'final': 76.5`; `results/quick/summary.json` holds `"dev_loo": {"all": 83.5, "contested": 69.4, "final": 76.5}`. `results/quick/test_predictions_with_sets.csv` holds the 60 test predictions with their "not sure" flags.

**All commands**
```bash
python -m scripts.evaluate          # full run with the ablation, ~12 min on 4 CPU cores; writes results/ and models/
python -m scripts.evaluate --frames 3 --quick --out results/frames3   # frames-needed runs (n = 2, 3, 4)
python -m scripts.evaluate --groups cusum,icgn,poisson --quick --out results/few   # only some feature groups
python -m scripts.stats             # bootstrap, permutation test, 5-fold x 20, frames-needed table
python -m scripts.tables            # results/ablation.md
python -m scripts.make_figures      # figures/
python -m scripts.failure_analysis  # confusion matrix + one failure explained
python -m scripts.bonus_kit         # bonus: kind and onset on the kit's series (needs data/sim features)
python -m scripts.local_maps        # local change maps per cause (needs data/sim series)
```
Run from the repo root as modules (`python -m scripts.<name>`); `python scripts/<name>.py` cannot import `tem_origin`.

**Trained models in `models/`:**
- `classifier_kit_dev.joblib`: the submitted model (logistic regression on all 30 kit dev cases), with its feature columns. Apply the sign-log transform and the specimen prior from `scripts/evaluate.py` before and after it.
- `classifier_sim_only.joblib`: the round-2 model trained only on our 800 simulated series (64.4 on kit dev).
- `displacement_net.pt`: a small displacement-and-uncertainty network (U-Net) trained on speckle and scanning electron microscope images, never on TEM images; used by the `unet` feature group (override with `TRACE_DISPLACEMENT_MODEL`). The ablation shows that removing this group does not change the score.

`results/round2/sim_features.csv.gz` holds the transformed features, labels, specimen, artifact kind and onset frame of our 800 simulated series, so round 2 can be checked without re-running the simulator. The simulated images themselves are not included (the simulator is "All Rights Reserved").

## 9. Files
| path | content |
|---|---|
| `tem_origin/features.py` | all feature groups, registration, specimen prior helpers |
| `scripts/evaluate.py` | leave-one-out, ablation, test predictions, trained models |
| `scripts/stats.py`, `scripts/tables.py` | bootstrap, permutation, 5-fold, frames-needed; ablation table |
| `scripts/make_figures.py`, `scripts/failure_analysis.py`, `scripts/local_maps.py`, `scripts/bonus_kit.py` | figures |
| `scripts/simulate.py`, `scripts/cache_features.py`, `scripts/experiments.py` | round 2 (own simulated data); see `docs/SIMULATOR.md` |
| `scripts/source_dose.py` | source dimming and dose check |
| `results/predictions.csv` | submitted test predictions (kit format) |
| `results/test_predictions_with_sets.csv`, `results/round2/test_predictions.csv` | test predictions with "not sure" sets, probabilities, kind and onset |
| `results/stats.json`, `results/ablation.md`, `results/confusion.csv`, `results/failure_case-031.csv` | numbers quoted above |
| `results/round2/` | round-2 scores, rule tree, simulated features (`sim_features.csv.gz`) |
| `results/bonus/` | kind and onset on the kit's series |
| `models/` | trained classifiers and the small displacement network |
| `figures/` | all figures |

AI use: Claude (Anthropic) assisted with coding and refined the texts.
