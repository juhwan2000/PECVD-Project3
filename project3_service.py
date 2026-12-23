# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, average_precision_score, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.inspection import permutation_importance

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGB = True
except ImportError:
    XGB = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    LGB = True
except ImportError:
    LGB = False


TARGETS = ["Depo_THK", "Particle"]
CAT = ["Chamber", "Precursor"]
NUM = ["SiO2 Under SiN depo THK", "SiO2 Under SiN CMP THK",
       "etch RF reflect power", "ashing time", "pre clean chemical flow rate",
       "Chuck center temp", "Chuck Edge temp", "Chamber pressure",
       "Precursor flow rate", "RF Power", "RF reflect Power Max",
       "Main process time", "PRE PC", "PRE THK AVG"]
POST = ["POST THK AVG", "POST PC", "EDGE CENTER"]
KEYS = ["LOT", "WF", "TKIN time"]

# 1. 데이터 로드 및 파생변수
def load_data(raw):
    d = raw.copy()
    d.columns = d.columns.str.strip()
    required = KEYS + CAT + NUM + POST
    missing = [c for c in required if c not in d.columns]
    if missing:
        raise ValueError("필수 컬럼 누락: " + ", ".join(missing))
    for c in ["WF", "TKIN time"] + NUM + POST:
        d[c] = pd.to_numeric(d[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=KEYS + ["PRE THK AVG", "PRE PC", "POST THK AVG", "POST PC"]).copy()
    d["Depo_THK"] = d["POST THK AVG"] - d["PRE THK AVG"]
    d["Particle_raw"] = d["POST PC"] - d["PRE PC"]
    d["Particle"] = d["Particle_raw"].clip(lower=0)
    d["Time"] = pd.to_datetime(d["TKIN time"], unit="D", origin="1899-12-30").dt.round("s")
    return d.sort_values(["Time", "LOT", "WF"]).reset_index(drop=True)

# 2. Lot 단위 시간순 분할: 60 / 20 / 20
def split_lots(d):
    lots = d.groupby("LOT")["Time"].min().sort_values().index.tolist()
    n = len(lots)
    a, b = int(n * 0.6), int(n * 0.8)
    return (d[d["LOT"].isin(lots[:a])].copy(),
            d[d["LOT"].isin(lots[a:b])].copy(),
            d[d["LOT"].isin(lots[b:])].copy())

# 3. 판정 및 평가
def is_ng(values, spec):
    lo, hi = spec
    result = np.asarray(values) > hi
    if lo is not None:
        result = result | (np.asarray(values) < lo)
    return result.astype(int)

def cls_scores(y, p, prob):
    return {"Accuracy": accuracy_score(y, p),
            "Precision": precision_score(y, p, zero_division=0),
            "Recall": recall_score(y, p, zero_division=0),
            "F1": f1_score(y, p, zero_division=0),
            "Average Precision": average_precision_score(y, prob)
            if len(np.unique(y)) == 2 else np.nan}

def reg_scores(y, p):
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": np.sqrt(mean_squared_error(y, p)),
            "R2": r2_score(y, p)}

def make_pipe(model, features):
    num = [c for c in features if c in NUM]
    cat = [c for c in features if c in CAT]
    pre = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                    sparse_output=False))]), cat)
    ])
    return Pipeline([("preprocess", pre), ("model", model)])

def reg_predict(model, X, target):
    p = model.predict(X)
    return np.maximum(p, 0) if target == "Particle" else p

# 4. 분류: Validation F1 기준 모델 선정
def train_cls(tr, va, te, features, target, balance, seed=42):
    ytr, yva, yte = [x[target + "_y"].astype(int) for x in [tr, va, te]]
    if ytr.nunique() < 2 or yva.nunique() < 2:
        raise ValueError(target + ": Train/Validation에 정상과 불량이 모두 필요합니다. SPEC을 검토하세요.")
    Xtr = tr[features]
    weight = "balanced"
    ratio = (ytr == 0).sum() / (ytr == 1).sum()
    if balance == "1:1 Undersampling":
        good = ytr[ytr == 0].index
        bad = ytr[ytr == 1].index
        n = min(len(good), len(bad))
        rng = np.random.default_rng(seed)
        idx = np.concatenate([rng.choice(good, n, replace=False),
                              rng.choice(bad, n, replace=False)])
        Xtr, ytr = tr.loc[idx, features], ytr.loc[idx]
        weight, ratio = None, 1.0
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=0.5, class_weight=weight),
        "KNN": KNeighborsClassifier(n_neighbors=min(5, len(ytr))),
        "RF depth=4": RandomForestClassifier(n_estimators=100, max_depth=4, min_samples_leaf=5, class_weight=weight, random_state=seed, n_jobs=2),
        "RF depth=8": RandomForestClassifier(n_estimators=100, max_depth=8, min_samples_leaf=5, class_weight=weight, random_state=seed, n_jobs=2),
    }
    if XGB:
        models["XGBoost"] = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, scale_pos_weight=ratio, eval_metric="logloss", random_state=seed, n_jobs=2)
    if LGB:
        models["LightGBM"] = LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=15, class_weight=weight, verbosity=-1, random_state=seed, n_jobs=2)
    fitted, rows = {}, []
    for name, model in models.items():
        pipe = make_pipe(model, features)
        pipe.fit(Xtr, ytr)
        p = pipe.predict(va[features])
        prob = pipe.predict_proba(va[features])[:, 1]
        rows.append({"Model": name, **cls_scores(yva, p, prob)})
        fitted[name] = pipe
    table = pd.DataFrame(rows).sort_values(["F1", "Recall", "Average Precision"], ascending=False)
    name = table.iloc[0]["Model"]
    model = fitted[name]
    prob = model.predict_proba(te[features])[:, 1]
    p = model.predict(te[features])
    imp = permutation_importance(model, va[features], yva, n_repeats=3, random_state=seed, scoring="f1")
    return {"name": name, "model": model, "table": table,
            "test": cls_scores(yte, p, prob), "pred": p, "prob": prob,
            "importance": pd.Series(imp.importances_mean, index=features).sort_values(ascending=False)}

# 5. 회귀: 실제 연속 Target 학습 / Validation RMSE 기준 선정
def train_reg(tr, va, te, features, target, seed=42):
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=10),
        "Lasso": Lasso(alpha=1, max_iter=5000),
        "ElasticNet": ElasticNet(alpha=1, l1_ratio=0.5, max_iter=5000),
        "RF depth=4": RandomForestRegressor(n_estimators=100, max_depth=4, min_samples_leaf=5, random_state=seed, n_jobs=2),
        "RF depth=8": RandomForestRegressor(n_estimators=100, max_depth=8, min_samples_leaf=5, random_state=seed, n_jobs=2),
    }
    if XGB:
        models["XGBoost"] = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=seed, n_jobs=2)
    if LGB:
        models["LightGBM"] = LGBMRegressor(n_estimators=100, learning_rate=0.05, num_leaves=15, verbosity=-1, random_state=seed, n_jobs=2)
    fitted, rows = {}, []
    for name, model in models.items():
        pipe = make_pipe(model, features)
        pipe.fit(tr[features], tr[target])
        p = reg_predict(pipe, va[features], target)
        rows.append({"Model": name, **reg_scores(va[target], p)})
        fitted[name] = pipe
    table = pd.DataFrame(rows).sort_values("RMSE")
    name = table.iloc[0]["Model"]
    model = fitted[name]
    p = reg_predict(model, te[features], target)
    imp = permutation_importance(model, va[features], va[target], n_repeats=3, random_state=seed, scoring=lambda m, X, y: -mean_absolute_error(y, reg_predict(m, X, target)))
    return {"name": name, "model": model, "table": table,
            "test": reg_scores(te[target], p), "pred": p,
            "importance": pd.Series(imp.importances_mean, index=features).sort_values(ascending=False)}


# 6. Labeling SPEC 설정 및 라벨 생성
def default_specs(train):
    mu = train["Depo_THK"].mean()
    sd = train["Depo_THK"].std()
    particle_u = train["Particle"].mean() + 3 * train["Particle"].std()
    return {"Depo_THK": (float(mu-3*sd), float(mu+3*sd)),
            "Particle": (None, float(particle_u))}

def label_data(d, specs):
    d = d.copy()
    for t in TARGETS:
        d[t + "_y"] = is_ng(d[t], specs[t])
    d["Total_y"] = d[[t + "_y" for t in TARGETS]].max(axis=1)
    return d

# 7. 공정능력
def spec_table(train, specs):
    rows = []
    for c in NUM + TARGETS:
        v = train[c]
        lo, hi = specs.get(c, (None, None))
        rows.append({"Feature": c, "Train mean": v.mean(),
                     "Train 3σ LCL": v.mean()-3*v.std(),
                     "Train 3σ UCL": v.mean()+3*v.std(),
                     "LSL": lo, "USL": hi})
    return pd.DataFrame(rows)

def calc_cpk(df, edited):
    rows = []
    for r in edited.to_dict("records"):
        c, lo, hi = r["Feature"], r["LSL"], r["USL"]
        x = df[c].dropna()
        g = df.groupby("LOT")[c].agg(["count", "var"])
        g = g[g["count"] > 1]
        dof = (g["count"]-1).sum()
        within = np.sqrt(((g["count"]-1)*g["var"]).sum()/dof) if dof > 0 else np.nan
        overall = x.std()
        valid = not (pd.notna(lo) and pd.notna(hi) and lo >= hi)
        distances = ([] if pd.isna(lo) else [x.mean()-lo]) + ([] if pd.isna(hi) else [hi-x.mean()])
        dist = min(distances) if distances and valid else np.nan
        rows.append({"Feature": c, "Mean": x.mean(), "Within σ": within,
                     "Overall σ": overall,
                     "Cpk (단측 CPU/CPL 포함)": dist/(3*within) if within > 0 else np.nan,
                     "Ppk": dist/(3*overall) if overall > 0 else np.nan})
    return pd.DataFrame(rows)

# 8. 분류 + VM 통합 예측
def predict_all(X, features, specs, classifiers, regressors):
    result = pd.DataFrame(index=X.index)
    for t in TARGETS:
        c, r = classifiers[t], regressors[t]
        result[t+"_prob"] = c["model"].predict_proba(X[features])[:,1]
        result[t+"_Class"] = c["model"].predict(X[features]).astype(int)
        result[t+"_VM"] = reg_predict(r["model"], X[features], t)
        result[t+"_VM_NG"] = is_ng(result[t+"_VM"], specs[t])
    flags = [t+s for t in TARGETS for s in ["_Class", "_VM_NG"]]
    result["Interlock"] = np.where(result[flags].max(axis=1)==1, "HOLD", "PASS")
    return result

# 9. FDC 센서 감시
def sensor_limits(train, monitor):
    return {c: (train[c].mean()-3*train[c].std(),
                train[c].mean()+3*train[c].std()) for c in monitor}

def sensor_status(row, limits):
    rows = []
    for v, (lo, hi) in limits.items():
        x = row[v]
        status = "MISSING" if pd.isna(x) else ("CHECK" if x<lo or x>hi else "NORMAL")
        rows.append({"Sensor": v, "Value": x,
                     "LCL": lo, "UCL": hi, "Status": status})
    return pd.DataFrame(rows)
