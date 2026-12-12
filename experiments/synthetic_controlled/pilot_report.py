"""Apply the pre-registered pilot rules (config/protocol.json) to results/raw/main_pilot.csv:
number of initializations R and number of replicas B per family, plus cost per method.
Writes results/summaries/pilot_report.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "results" / "raw" / "main_pilot.csv", low_memory=False)
tasks = df.groupby(["cond", "rep"]).ngroups
print("rows", len(df), "tasks", tasks, "status:", df["status"].value_counts().to_dict())
main = ["FCM", "FCM_S", "FCM_D", "GK", "MFCM", "FCM_WD", "MFCM0", "RMFCM", "RMFCM_Upper", "Auto_RMFCM"]
d = df[df["method"].isin(main)]
share = d.groupby("method")["frac_best"].apply(lambda x: float(np.mean(x.astype(float) >= 0.25)))
print("share of cells with frac_best >= 0.25:\n", share.round(3).to_string())
ok20 = bool((share >= 0.95).all())
# extrapolated miss probability with R=50: (1 - f)^50 per cell; rule for R=100
miss50 = d.groupby("method")["frac_best"].apply(lambda x: float(np.mean((1 - x.astype(float).clip(1 / 20)) ** 50 > 0.003)))
R = 20 if ok20 else (50 if (miss50 <= 0.05).all() else 100)
W = df.pivot_table(index=["family", "cond", "rep"], columns="method", values="ARI", aggfunc="first")
diff = (W["Auto_RMFCM"] - W["MFCM0"]).groupby(level=["family", "cond"]).std(ddof=1)
sd_family = diff.groupby(level="family").max()
B = {f: int(min(200, max(100, np.ceil((s / 0.01) ** 2)))) if s > 0.10 else 100 for f, s in sd_family.items()}
cost = d.groupby("method")["time_cpu"].mean() / 20.0   # seconds per initialization
rep = {"R": R, "share_frac_best_ge_0.25": share.to_dict(), "B_by_family": B, "sd_diff_auto_mfcm0_max_by_family": sd_family.to_dict(),
       "sec_per_init_by_method": cost.to_dict(), "task_cpu_mean_s": float(df.groupby(["cond", "rep"])["task_cpu"].first().mean())}
(HERE / "results" / "summaries").mkdir(parents=True, exist_ok=True)
(HERE / "results" / "summaries" / "pilot_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
print(json.dumps(rep, indent=1))
