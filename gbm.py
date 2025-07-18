import argparse
import numpy as np
import pyarrow.parquet as pq
import lightgbm as lgb
import pickle

psr = argparse.ArgumentParser()
psr.add_argument("-i", dest="ipt", nargs="+", type=str, help="input parquet files")
psr.add_argument("-o", dest="opt", type=str, help="output pkl file")
args = psr.parse_args()

table_s = pq.read_table(args.ipt[0])
x_s = table_s["x"].to_numpy()
y_s = table_s["y"].to_numpy()
nEV_s = table_s["nEV"].to_numpy()
nPE_s = table_s["nPE"].to_numpy()

log_nEV_s = np.log(nEV_s + 1e-8)
X_s = np.stack([x_s, y_s, log_nEV_s], axis=1)
target_s = nPE_s
gbm_s = lgb.LGBMRegressor(objective="poisson", n_estimators=100)
gbm_s.fit(X_s, target_s)
print(gbm_s)

table_t = pq.read_table(args.ipt[1])
x_t = table_t["x"].to_numpy()
y_t = table_t["y"].to_numpy()
t_t = table_t["t"].to_numpy()
nEV_t = table_t["nEV"].to_numpy()
nPE_t = table_t["nPE"].to_numpy()

t_bins = np.unique(t_t)
t_binwidth = t_bins[1] - t_bins[0]

log_nEV_t = np.log(nEV_t + 1e-8)
X_t = np.stack([x_t, y_t, t_t, log_nEV_t], axis=1)  
target_t = nPE_t
gbm_t = lgb.LGBMRegressor(objective="poisson", n_estimators=100)
gbm_t.fit(X_t, target_t)
print(gbm_t)

with open(args.opt, "wb") as fout:
    pickle.dump({"model_s": gbm_s, "model_t": gbm_t, "t_binwidth": t_binwidth}, fout)
