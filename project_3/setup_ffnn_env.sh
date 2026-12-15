#!/usr/bin/env bash
# AI-assisted setup script (ChatGPT, December 2026).
# Run from project_3 using: source setup_ffnn_env.sh

export PROJ3_CACHE="$PWD/miniLUT_zenith_transmittance.npz"
export PROJ3_NOISE="$PWD/dark_noise_versions_transmittance_452bands.csv"
export PROJ3_RESULTS="$PWD/ffnn_results_v2"

echo "FFNN environment configured."
echo "Dataset: $PROJ3_CACHE"
echo "Noise:   $PROJ3_NOISE"
echo "Results: $PROJ3_RESULTS"
