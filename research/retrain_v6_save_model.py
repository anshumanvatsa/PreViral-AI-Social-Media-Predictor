# Run from repo root: python research/retrain_v6_save_model.py <dir with data.csv + feature_columns_v5.joblib> models/saved
# Reproduces research/retrain_v6_instagram.py on the saved 183K merged CSV, then SAVES the model.
import sys, json, time, numpy as np, pandas as pd, joblib, lightgbm as lgb, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
D = sys.argv[1]; OUT = sys.argv[2]
cols = list(joblib.load(f"{D}/feature_columns_v5.joblib"))
m = pd.read_csv(f"{D}/data.csv")
print(len(m), "rows", m.platform.value_counts().to_dict(), flush=True)
X = m[cols].values.astype("float32"); y = m["label"].values.astype(int); plat = m["platform"].values
Xtv, Xte, ytv, yte, ptv, pte = train_test_split(X, y, plat, test_size=0.15, random_state=42, stratify=y)
params = dict(objective="binary", metric="binary_logloss", n_estimators=3000, learning_rate=0.012,
    num_leaves=127, min_child_samples=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
    reg_alpha=0.1, reg_lambda=0.1, class_weight="balanced", n_jobs=-1, verbosity=-1)
res = {}
for seed in [42, 123, 456, 789, 2024]:
    t=time.time()
    Xtr, Xv, ytr, yv = train_test_split(Xtv, ytv, test_size=0.176, random_state=seed, stratify=ytv)
    base = lgb.LGBMClassifier(**params, random_state=seed)
    base.fit(Xtr, ytr, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(150, verbose=False)])
    cal = CalibratedClassifierCV(base, cv="prefit", method="isotonic").fit(Xv, yv)
    pc = cal.predict_proba(Xte)[:,1]; pb = base.predict_proba(Xte)[:,1]
    r = dict(f1_cal=f1_score(yte, pc>=0.5), auc_cal=roc_auc_score(yte, pc),
             f1_base=f1_score(yte, pb>=0.5), auc_base=roc_auc_score(yte, pb), iters=int(base.best_iteration_),
             per_platform={p: round(f1_score(yte[pte==p], (pc>=0.5)[pte==p]),4) for p in np.unique(pte)})
    res[seed] = r; print(seed, {k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()}, f"{time.time()-t:.0f}s", flush=True)
    if seed == 42:
        joblib.dump(base, f"{OUT}/previral_lgbm_v6_ig.joblib", compress=3)
        joblib.dump(cal,  f"{OUT}/previral_lgbm_v6_ig_cal.joblib", compress=3)
        joblib.dump(cols, f"{OUT}/feature_columns_v6_ig.joblib")
f = [r["f1_cal"] for r in res.values()]; a = [r["auc_cal"] for r in res.values()]
print(f"OVERALL cal F1={np.mean(f):.4f}+/-{np.std(f):.4f} AUC={np.mean(a):.4f}+/-{np.std(a):.4f}")
json.dump({str(k):v for k,v in res.items()}, open(f"{OUT}/v6_ig_retrain_results.json","w"), indent=2, default=float)
