import json
import numpy as np
from model import config, data_prep, train

df = data_prep.prepare()
mv_cols = [c for c, _ in config.MULTIVARIATE_FEATURES]
out = {}
for name, cols in (("univariate", [config.TARGET_COL]), ("multivariate", mv_cols)):
    exp = train.run_experiment(df, cols, 2, seed=42)
    h = exp["history"]
    best = int(np.argmin(h["val_loss"])) + 1
    print(name, "epochs:", exp["epochs_run"], "best epoch:", best,
          "val loss:", round(h["val_loss"][best-1], 4),
          "train loss:", round(h["loss"][best-1], 4))
    out[name] = h
json.dump(out, open("training_history_seed42_L2.json", "w"))