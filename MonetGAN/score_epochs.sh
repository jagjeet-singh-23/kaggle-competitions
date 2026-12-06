#!/bin/sh
# Score a run's G_pm epochs with local MiFID, then run fft_check on its best epoch.
#
#   sh score_epochs.sh <name> <epoch>...
#   caffeinate -ims sh score_epochs.sh diffaug 22 23 24 25 26 27 28 29
#
# For each epoch: generate.py --epoch writes runs/<name>/images_eNNN.zip (7,038 JPEGs),
# mifid.py scores it, and "eNNN MiFID x" is appended to runs/<name>/mifid_epochs.txt.
# ~7.5 min per epoch on the M4. Then only the best epoch's zip is kept, and
# fft_check.py compares base:28, pool:27 and <name>:<best> (runs/<name>/fft_spectra.png).
#
# Safe to rerun after a kill: epochs already in mifid_epochs.txt are skipped, and a
# complete zip left by an interrupted run is reused.
# guard.sh wraps each python call: guarding this sh instead would kill only the sh and
# leave its python child running as an orphan.
# Python: python3 from the activated venv (the main checkout's .venv), or set PY=...
set -eu
[ $# -ge 2 ] || { echo "usage: sh score_epochs.sh <name> <epoch>..." >&2; exit 2; }
D=$(cd "$(dirname "$0")" && pwd -P)
PY=${PY:-python3}
GUARD=$D/../guard.sh
name=$1; shift
cd "$D"
out=runs/$name/mifid_epochs.txt
for e in "$@"; do
    ee=$(printf %03d "$e")
    if [ -f "$out" ] && grep -q "^e$ee " "$out"; then
        echo "e$ee already in $out, skipped"
        continue
    fi
    zip=runs/$name/images_e$ee.zip
    if [ "$(unzip -l "$zip" 2>/dev/null | tail -1 | awk '{print $2}')" != 7038 ]; then
        $GUARD $PY generate.py --name "$name" --epoch "$e"
    fi
    # mifid.py's stderr (its progress and any guard message) stays visible: with it
    # sent to /dev/null, a guard kill stopped the script with no word of why.
    s=$($GUARD $PY mifid.py "$zip" | grep '^MiFID') || {
        echo "e$ee: no MiFID score from mifid.py (guard kill? see its stderr above)" >&2
        exit 1
    }
    echo "e$ee $s" | tee -a "$out"
done
best=$(sort -k3 -n "$out" | head -1 | cut -c2-4)
echo "best: e$best"
for z in runs/$name/images_e*.zip; do
    [ "$z" = "runs/$name/images_e$best.zip" ] || rm "$z"
done
$GUARD $PY fft_check.py base:28 pool:27 "$name:$(expr "$best" + 0)"
