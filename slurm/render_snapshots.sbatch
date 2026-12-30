#!/usr/bin/env bash
#SBATCH --job-name=quadros
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=quadros-slurm/%x_%j.out
#SBATCH --error=quadros-slurm/%x_%j.err

# Before sbatch, create quadros-slurm in the submission directory.
set -euo pipefail

: "${CASE_DIR:?set CASE_DIR to the snapshot directory}"
: "${RENDER_CONFIG:?set RENDER_CONFIG to the JSON scene file}"
pattern=${SNAPSHOT_PATTERN:-'*.f[0-9][0-9][0-9][0-9][0-9]'}
out=${OUT_DIR:-"$CASE_DIR/quadros"}
quadros=${QUADROS_BIN:-quadros}
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}"
export PYVISTA_OFF_SCREEN=true
export PYTHONUNBUFFERED=1

options=()
case "${QUADROS_RENDER_CHECK:-0}" in
    1|true|yes|on) options+=(--check) ;;
esac
"$quadros" doctor --render-only
"$quadros" render-many --case-dir "$CASE_DIR" --pattern "$pattern" \
    --config "$RENDER_CONFIG" --out "$out" "${options[@]}"
"$quadros" inspect "$out"
