# ===========================================================================
#    _   ___
#   /_\ |_ _|   AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Substantial AI assistance, directed by the author.
# ---------------------------------------------------------------------------
# Tool    : ChatGPT (OpenAI), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : Implemented condensed runtime summaries for the report.
# Author  : Esme Hookham: directed development, executed experiments, examined outputs and selected subsequent experiments.
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================

import contextlib
import io

with contextlib.redirect_stdout(io.StringIO()):
    import ffnn_runtimes as r

cv = r.final_cv
test = r.final_ffnn
all_ffnn = r.df[r.df["family"].isin(["ffnn", "ffnn_v2"])]

print("FFNN RUNTIME SUMMARY")
print("=" * 48)
print(f"Total FFNN jobs:                 {len(all_ffnn)}")
print(f"Total FFNN training time:        {all_ffnn.train_time_s.sum()/3600:.3f} hours")
print(f"Total jobs including baselines:  {len(r.df)}")
print(f"Total time including baselines:  {r.df.train_time_s.sum()/3600:.3f} hours")

print("\nSELECTED FFNN")
print("=" * 48)
print(f"Trainable parameters:            {int(cv.parameters.iloc[0]):,}")

for name, data in [
    ("Cross-validation", cv),
    ("Final holdout", test)
]:
    print(f"\n{name} ({len(data)} runs):")
    print(f"  Mean training time:    {data.train_time_s.mean():.2f} s")
    print(f"  Training time range:   {data.train_time_s.min():.1f}-{data.train_time_s.max():.1f} s")
    print(f"  Mean epochs trained:   {data.epochs_trained.mean():.1f}")
    print(f"  Mean best epoch:       {data.best_epoch.mean():.1f}")
    print(f"  Mean time per epoch:   {data.s_per_epoch.mean():.3f} s")
