# Labelled change-origin series from TEM-view (`scripts/simulate.py`)

A generator of labelled 5-frame TEM series in the kit's own format: for every series it records **why** the image
changed (sample, instrument or beam), **what kind** of change it was (focus, astigmatism, unlogged drift, detector
defect, beam damage), **when** it started (onset frame) and **how large** it was (the exact simulator settings).
The kit gives 30 labelled cases; this script makes as many as needed. It drives the open TEM-view simulator
headlessly through the kit's Python bridge.

![Example series from the generator](../figures/example_series_sim.png)

## What it is good for
- **Training without kit labels.** Our classifier trained only on 800 generated series scores 64.4 on the 30
  labelled kit cases (kit baseline 51.2). No kit label was used (`results/round2/scores.csv`).
- **Ground truth the kit does not give.** Kind of instrument change and onset frame: on generated series our model
  names the kind correctly in 76 % of cases and the onset frame within one frame in 93 % (5-fold,
  `results/round2/summary.json`).
- **Stress tests.** Restrict specimens, classes or kinds of change, change the dose range or the series length,
  and see where a method breaks.

## Run it
Needs Node.js >= 20, the kit and TEM-view at the kit's pinned commit.
```bash
bash scripts/get_data.sh                     # kit -> /tmp/TEM-view-hackathon-2026, data -> data/kit
git clone https://github.com/Advanced-EM/TEM-view.git /tmp/TEM-view
git -C /tmp/TEM-view checkout $(cat /tmp/TEM-view-hackathon-2026/TEMVIEW_COMMIT)
export KIT=/tmp/TEM-view-hackathon-2026 TEMVIEW_ROOT=/tmp/TEM-view

python -m scripts.simulate --n 200 --seed 1 --out data/sim/part1                   # all classes, ~3 s per series
python -m scripts.simulate --n 60 --specimens gr,bio --out data/sim/contested      # only the hard specimens
python -m scripts.simulate --n 60 --origins instrument --kinds astigmatism --frames 8 --out data/sim/astig
python -m scripts.cache_features data/sim/part1                                     # our features, optional
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--n`, `--seed` | 300, 1 | number of series, random seed |
| `--origins` | `sample,instrument,beam` | classes, cycled in order (balanced by default) |
| `--specimens` | all | restrict to kit specimens (`au, si, sto, mof, gr, bio`); kit rules still apply |
| `--kinds` | `focus,astigmatism,drift,detector` | instrument changes to draw from |
| `--dose-max` | 20 | beam cases: dose rate multiplied by a log-uniform factor in [1, dose-max] |
| `--frames` | 5 | frames per series (2 s apart) |

## Output (same layout as the kit's `data/`, so kit code and ours run unchanged)
- `series/<case>.npz`: `frames` (n x 112 x 112, uint16 Poisson counts) and `stage_nm` (logged stage position).
- `cases.csv`: specimen, kV, pixel size, frame interval, dose rate, counts per pixel.
- `dev_labels.csv`: `origin`, `kind`, `onset` (frame index; -1 for sample, 0 for beam).
- `params.jsonl`: per series the drawn settings: defocus, thickness, dose factor, focus step, astigmatism
  magnitude and angle, drift per frame, detector defect type.
- `recipe.json`: the command-line options and the TEM-view commit.

## Recipe (our choice; the organisers' generator is not public)
- Metadata and stage steps are drawn from the kit's own cases of the same specimen (metadata and stage logs only,
  no labels). The logged stage gets 0.02 nm readout noise.
- **sample:** the stage moves as logged and the specimen is reset to pristine before every frame, so the beam
  leaves no trace; the image changes only by the logged motion and shot noise. This is a narrow reading of
  "sample" (no growth or reaction dynamics), and a reason the kit's sample cases are harder.
- **instrument:** as sample, plus one change from a random frame on: a focus step (8-40 nm; 150-600 nm for
  biological samples in thick ice), an astigmatism step (4-25 nm; 80-400 nm), drift the stage log does not show
  (0.05-0.3 nm per frame), or a detector defect (5-40 hot pixels, or one column with 30-100 % gain error).
- **beam:** no reset, and the dose rate raised 1-20x, so damage accumulates.
- **Specimen rules** from the kit README: UiO-66 (`mof`) only beam; Au, Si, SrTiO3 never beam.
- **Domain randomisation:** defocus (and thickness for crystals and the MOF) is drawn per series, because the
  organisers' values are unknown and simulator settings persist between calls.
- Frames are simulated at 224 px, binned 2x2 to 112 px, scaled to the case's counts per pixel, then Poisson noise.

## Reproducibility
Labels, `params.jsonl` and stage logs are identical for the same seed. The frames are not. Beam damage in TEM-view
is itself random, so beam series differ between runs. Sample and instrument series are not fully repeatable
either: in independent reruns with the same seeds, also on an idle machine, their features matched an earlier run
for only 76-81 % of series (409 and 434 of 536); the cause was not found. Poisson noise has its own generator per series, so a difference in one series cannot shift the
random stream of the following series.
The 800 series behind the submitted round-2 results were made with an earlier version of this script;
`results/round2/sim_features.csv.gz` keeps their features. Over three fresh runs of the current script, a model
trained only on simulated series scored 54.2, 59.8 and 64.4 on the kit dev cases (submitted series: 64.4).
Several `scripts.simulate` processes may start at once: the kit's TEM-view patch is applied under a lock, once.

## Limits
- A model can learn this generator's signature instead of physics; the kit warns about the same risk for its data.
  The 64.4 on kit cases (54-64 over fresh simulated sets) is the check against that, and it is lower than our 76.5 leave-one-out on kit cases.
- The ranges of the changes are our guesses, chosen to be visible but not trivial.
- TEM-view and the kit are "All Rights Reserved" (Roberto dos Reis). This script calls them; it does not copy
  them. We do not publish generated series as a dataset; `results/round2/sim_features.csv.gz` holds only our
  feature values for the 800 series we used.
