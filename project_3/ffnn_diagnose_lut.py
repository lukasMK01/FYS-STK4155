# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented diagnostic checks of LUT structure and duplicate spectra.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

import numpy as np

path = "miniLUT_zenith_transmittance.npz"

# Load the dataset
with np.load(path) as f:
    print("ARRAYS IN FILE:")
    for key in f.files:
        print(key, f[key].shape, f[key].dtype)

    wl = f["wavelength"]
    T = f["transmittance"]
    tl = f["tau_liq"]
    ti = f["tau_ice"]
    rl = f["reff_liq"]
    ri = f["reff_ice"]

print("\nRAW DATASET")
print("Number of simulations:", len(T))
print("Number of wavelength channels:", len(wl))

parameters = {
    "reff_liq": rl,
    "reff_ice": ri,
    "tau_liq": tl,
    "tau_ice": ti,
}

print("\nDISTINCT VALUES PER PARAMETER")
for name, values in parameters.items():
    unique = np.unique(values)
    print(f"{name}: {len(unique)} distinct values")
    print("Values:", unique)

# Count distinct original parameter combinations
raw_combinations = np.column_stack([rl, ri, tl, ti])
n_raw = len(np.unique(raw_combinations, axis=0))

product_size = np.prod([
    len(np.unique(values)) for values in parameters.values()
])

print("\nORIGINAL PARAMETER COMBINATIONS")
print("Distinct combinations:", n_raw)
print("Possible combinations in a complete grid:", product_size)
print("Complete Cartesian grid?:", n_raw == product_size)

# Remove clear skies and invalid spectra
valid = (tl + ti > 0) & np.isfinite(T).all(axis=1)

# Give absent phases a placeholder radius of -1.
# This prevents meaningless absent-phase radii from
# making otherwise identical physical clouds look different.
physical_key = np.column_stack([
    tl[valid],
    ti[valid],
    np.where(tl[valid] > 0, rl[valid], -1),
    np.where(ti[valid] > 0, ri[valid], -1),
])

n_physical = len(np.unique(physical_key, axis=0))

print("\nAFTER CLEAR-SKY REMOVAL")
print("Non-clear simulations:", valid.sum())
print("Distinct physical combinations:", n_physical)
print("Duplicate physical combinations:", valid.sum() - n_physical)

# Count combinations in the target parameterisation
tau_total = tl[valid] + ti[valid]
f_ice = ti[valid] / tau_total

target_combinations = np.column_stack([
    rl[valid], ri[valid], tau_total, f_ice
])

print("\nTARGET-PARAMETER COMBINATIONS")
print("Distinct combinations:",
      len(np.unique(target_combinations, axis=0)))

print("\nDiagnostic complete. No training was performed.")
