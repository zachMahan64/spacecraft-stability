#!/usr/bin/env bash
# Rebuild exactly the figures the paper uses, into a clean figures/ directory.
#   ./make_figures.sh             everything, including the GIF animations (slow)
#   ./make_figures.sh --no-gifs   skip the GIFs
set -euo pipefail
cd "$(dirname "$0")"
P=.venv/bin/python
export MPLBACKEND=Agg
rm -rf figures
mkdir -p figures

# Torque-free, PBJ with the arm (Section 4 and 5)
$P nonlinear.py --out figures/nonlinear_phase.png
$P viz.py --model witharm --axis 2 --snapshots 0 15 22 26 30 40 --out figures/snapshots_witharm_axis2.pdf
$P phase.py --preset pbj-arm --out figures/ellipsoids.png

# Symmetric case, PBJ without the arm
$P sim.py --preset pbj --symmetric-combined --tend 60 --out figures/symmetric_combined.png
$P viz.py --model noarm --axis 1 --eps 0.3 --tend 30 --snapshots 0 3 6 9 12 \
    --out figures/snapshots_noarm_precession.pdf

# Damping, K = diag(0.05, 0.01, 0.03)
$P viz.py --model witharm --axis 2 --omega 5 --eps 0.3 --gains 0.05 0.01 0.03 --tend 10 \
    --snapshots 0 1 2 3 5 7 10 --out figures/snapshots_witharm_damped.pdf

# Animations (linked from the paper)
if [[ "${1:-}" != "--no-gifs" ]]; then
  $P viz.py --model witharm --axis 2 --title "PBJ with Arm" --out figures/anim_witharm_axis2.gif
  $P viz.py --model noarm --axis 1 --eps 0.3 --tend 30 --title "PBJ without Arm (Precession)" \
      --out figures/anim_noarm_precession.gif
  $P viz.py --model witharm --axis 2 --omega 5 --eps 0.3 --gains 0.05 0.01 0.03 --tend 10 \
      --title "PBJ with Arm (Detumbling)" --out figures/anim_witharm_axis2_damped.gif
fi
echo "done"
