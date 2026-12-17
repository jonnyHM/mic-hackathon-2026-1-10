#!/usr/bin/env bash
# Fetch the TEM-view hackathon kit (challenge 5 = Miro problem 1.10) and copy its data to data/kit.
# Optional: run the kit's own public baseline so evaluate.py can score it on the dev cases.
set -euo pipefail
KIT=${KIT:-/tmp/TEM-view-hackathon-2026}
[ -d "$KIT" ] || git clone --depth 1 https://github.com/Advanced-EM/TEM-view-hackathon-2026.git "$KIT"
mkdir -p data/kit
cp -r "$KIT/challenges/05-sample-instrument-beam/data/." data/kit/
python "$KIT/challenges/05-sample-instrument-beam/baseline.py" data/kit data/kit/baseline_pred.csv
echo "data in data/kit; kit baseline predictions in data/kit/baseline_pred.csv"
