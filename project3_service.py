# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import (
    LogisticRegression, LinearRegression,
    Ridge, Lasso, ElasticNet
)

from sklearn.neighbors import KNeighborsClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, average_precision_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)

from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.base import clone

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


# ==================================================
# 1. 데이터 컬럼 설정
# ==================================================

TARGETS = ["Depo_THK", "Particle"]

CAT = ["Chamber", "Precursor"]

NUM = [
    "SiO2 Under SiN depo THK",
    "SiO2 Under SiN CMP THK",
    "etch RF reflect power",
    "ashing time",
    "pre clean chemical flow rate",
    "Chuck center temp",
    "Chuck Edge temp",
    "Chamber pressure",
    "Precursor flow rate",
    "RF Power",
    "RF reflect Power Max",
    "Main process time",
    "PRE PC",
    "PRE THK AVG"
]

POST = [
    "POST THK AVG",
    "POST PC",
    "EDGE CENTER"
]

KEYS = ["LOT", "WF", "TKIN time"]

PRE_METROLOGY = ["PRE PC", "PRE THK AVG"]

FLOW_FEATURE = "pre clean chemical flow rate"


# ==================================================
# 2. 데이터 불러오기 및 전처리
# ==================================================

def load_data(raw):

    d = raw.copy()
    d.columns = d.columns.str.strip()

    required = KEYS + CAT + NUM + POST
    missing = [c for c in required if c not in d.columns]

    if missing:
        raise ValueError("필수 컬럼 누락: " + ", ".join(missing))

    for c in ["WF", "TKIN time"] + NUM + POST:
        d[c] = pd.to_numeric(
            d[c], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    d = d.dropna(
        subset=KEYS + [
            "PRE THK AVG", "PRE PC",
            "POST THK AVG", "POST PC"
        ]
    ).copy()

    d["Depo_THK"] = d["POST THK AVG"] - d["PRE THK AVG"]

    d["Particle_raw"] = d["POST PC"] - d["PRE PC"]
    d["Particle"] = d["Particle_raw"].clip(lower=0)

    d["Time"] = pd.to_datetime(
        d["TKIN time"],
        unit="D",
        origin="1899-12-30"
    ).dt.round("s")

    return d.sort_values(
        ["Time", "LOT", "WF"]
    ).reset_index(drop=True)


# ==================================================
# 3. LOT 단위 Train / Validation / Test 분할
# ==================================================

def split_lots(d):

    lots = d.groupby("LOT")["Time"].min().sort_values().index.tolist()

    n = len(lots)
    a = int(n * 0.6)
    b = int(n * 0.8)

    train = d[d["LOT"].isin(lots[:a])].copy()
    val = d[d["LOT"].isin(lots[a:b])].copy()
    test = d[d["LOT"].isin(lots[b:])].copy()

    return train, val, test


# ==================================================
# 4. LOT 단위 시간순 교차검증
# ==================================================

def lot_folds(tr):

    lots = tr.groupby("LOT")["Time"].min().sort_values().index.tolist()

    if len(lots) < 8:
        return []

    folds = []

    for k, (i, j) in enumerate(
        TimeSeriesSplit(n_splits=3).split(lots), 1
    ):

        a = tr[tr["LOT"].isin([lots[x] for x in i])]
        b = tr[tr["LOT"].isin([lots[x] for x in j])]

        folds.append((k, a, b))

    return folds


# ==================================================
# 5. 정상 / 불량 판정 및 평가 지표
# ==================================================

def is_ng(values, spec):

    lo, hi = spec
    result = np.asarray(values) > hi

    if lo is not None:
        result = result | (np.asarray(values) < lo)

    return result.astype(int)


def cls_scores(y, p, prob):

    return {
        "Accuracy": accuracy_score(y, p),

        "Precision": precision_score(
            y, p, zero_division=0
        ),

        "Recall": recall_score(
            y, p, zero_division=0
        ),

        "F1": f1_score(
            y, p, zero_division=0
        ),

        "Average Precision":
            average_precision_score(y, prob)
            if len(np.unique(y)) == 2
            else np.nan
    }


def reg_scores(y, p):

    return {
        "MAE": mean_absolute_error(y, p),

        "RMSE": np.sqrt(
            mean_squared_error(y, p)
        ),

        "R2": r2_score(y, p)
    }


# ==================================================
# 6. 머신러닝 입력 전처리 Pipeline
# ==================================================

def make_pipe(model, features):

    num = [c for c in features if c in NUM]
    cat = [c for c in features if c in CAT]

    pre = ColumnTransformer([

        (
            "num",
            Pipeline([
                ("fill", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())
            ]),
            num
        ),

        (
            "cat",
            Pipeline([
                ("fill", SimpleImputer(strategy="most_frequent")),

                ("onehot", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ))
            ]),
            cat
        )
    ])

    return Pipeline([
        ("preprocess", pre),
        ("model", model)
    ])


def reg_predict(model, X, target):

    p = model.predict(X)

    if target == "Particle":
        p = np.maximum(p, 0)

    return p


# ==================================================
# 7. 실제 Train 불량률 기반 Class Weight
# ==================================================

def prepare_cls_training(tr, target, balance):

    y = tr[target + "_y"].astype(int)

    if y.nunique() < 2:
        raise ValueError(
            target + ": Train에 정상과 불량이 모두 필요합니다."
        )

    n_ok = int((y == 0).sum())
    n_ng = int((y == 1).sum())

    raw_ratio = n_ok / n_ng

    if balance == "Class Weight (균형)":

        ratio = float(raw_ratio)

    elif balance == "Class Weight (완화)":

        ratio = float(
            np.clip(np.sqrt(raw_ratio), 0.1, 10.0)
        )

    else:
        raise ValueError("분류 가중치 설정을 확인하세요.")

    weight = {
        0: 1.0,
        1: ratio
    }

    # 소수 클래스 데이터 수에 따른 최소 Leaf 표본 수
    # Leaf의 전체 표본 수를 제한하는 값
    min_leaf = int(
        np.clip(
            np.ceil(min(n_ok, n_ng) * 0.10),
            5,
            30
        )
    )

    return weight, ratio, min_leaf, n_ok, n_ng, raw_ratio


# ==================================================
# 8. 분류 모델 설정
# ==================================================

def classification_models(
    n_fit, weight, ratio, min_leaf, seed=42
):

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            C=0.1,
            class_weight=weight
        ),

        "KNN (k=11)": KNeighborsClassifier(
            n_neighbors=min(11, n_fit)
        ),

        "RF depth=2": RandomForestClassifier(
            n_estimators=100,
            max_depth=2,
            min_samples_leaf=min_leaf,
            min_samples_split=2 * min_leaf,
            max_features="sqrt",
            max_samples=0.8,
            class_weight=weight,
            random_state=seed,
            n_jobs=2
        ),

        "RF depth=4": RandomForestClassifier(
            n_estimators=100,
            max_depth=4,
            min_samples_leaf=min_leaf,
            min_samples_split=2 * min_leaf,
            max_features="sqrt",
            max_samples=0.8,
            class_weight=weight,
            random_state=seed,
            n_jobs=2
        )
    }

    if XGB:

        models["XGBoost"] = XGBClassifier(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.05,
            min_child_weight=5,
            gamma=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=5.0,
            scale_pos_weight=ratio,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=2
        )

    if LGB:

        models["LightGBM"] = LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            num_leaves=7,
            min_child_samples=min_leaf,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=5.0,
            class_weight=weight,
            verbosity=-1,
            random_state=seed,
            n_jobs=2
        )

    return models


# ==================================================
# 9. 분류 모델 학습 및 검증
# ==================================================

def train_cls(tr, va, te, features, target, balance, seed=42):

    ytr, yva, yte = [
        x[target + "_y"].astype(int)
        for x in [tr, va, te]
    ]

    if ytr.nunique() < 2 or yva.nunique() < 2:
        raise ValueError(
            target + ": Train/Validation에 정상과 불량이 "
            "모두 필요합니다. SPEC을 검토하세요."
        )

    if not features or any(c not in NUM + CAT for c in features):
        raise ValueError("사용 가능한 Feature만 선택하세요.")

    weight, ratio, min_leaf, n_ok, n_ng, raw_ratio = (
        prepare_cls_training(tr, target, balance)
    )

    models = classification_models(
        len(tr), weight, ratio, min_leaf, seed
    )

    fitted = {}
    rows = []
    fold_tables = {}

    fold_data = lot_folds(tr)

    for order, (name, model) in enumerate(models.items()):

        pipe = make_pipe(model, features)
        pipe.fit(tr[features], ytr)

        # 원본 Train 성능

        train_m = cls_scores(
            ytr,
            pipe.predict(tr[features]),
            pipe.predict_proba(tr[features])[:, 1]
        )

        # 별도 Validation 성능

        p = pipe.predict(va[features])
        prob = pipe.predict_proba(va[features])[:, 1]

        val_m = cls_scores(yva, p, prob)

        cv_y = []
        cv_p = []
        fold_rows = []

        # LOT 단위 시간순 교차검증

        for k, a, b in fold_data:

            ay = a[target + "_y"]
            by = b[target + "_y"]

            info = {
                "Fold": k,
                "Train LOT": a["LOT"].nunique(),
                "Validation LOT": b["LOT"].nunique(),
                "Train NG": int(ay.sum()),
                "Validation NG": int(by.sum())
            }

            if ay.nunique() < 2:

                fold_rows.append({
                    **info,
                    "F1": np.nan,
                    "Recall": np.nan,
                    "상태": "학습 클래스 부족 - 평가 제외"
                })

                continue

            # Fold별 Train 불량률 및 가중치 재계산

            aw, ar, aleaf, _, _, _ = (
                prepare_cls_training(a, target, balance)
            )

            fm = classification_models(
                len(a), aw, ar, aleaf, seed
            )[name]

            fp = make_pipe(fm, features)

            fp.fit(a[features], ay)

            bp = fp.predict(b[features])

            bs = cls_scores(
                by,
                bp,
                fp.predict_proba(b[features])[:, 1]
            )

            cv_y.extend(by.tolist())
            cv_p.extend(bp.tolist())

            fold_rows.append({
                **info,

                "F1": bs["F1"] if by.sum() else np.nan,

                "Recall": bs["Recall"] if by.sum() else np.nan,

                "상태": "평가 완료" if by.sum()
                else "NG 없음 - 오검출 통합 평가 반영"
            })

        fold_tables[name] = pd.DataFrame(fold_rows)

        cv_f1 = (
            f1_score(cv_y, cv_p, zero_division=0)
            if cv_y and sum(cv_y) > 0
            else np.nan
        )

        cv_recall = (
            recall_score(cv_y, cv_p, zero_division=0)
            if cv_y and sum(cv_y) > 0
            else np.nan
        )

        # 시간순 CV 평가와 별도 Validation 평가 통합

        all_y = cv_y + yva.tolist()
        all_p = cv_p + p.tolist()

        selection_f1 = f1_score(
            all_y, all_p, zero_division=0
        )

        selection_recall = recall_score(
            all_y, all_p, zero_division=0
        )

        rows.append({
            "Model": name,
            **val_m,

            "Train F1": train_m["F1"],
            "Train Recall": train_m["Recall"],

            "F1 Gap (Train-Val)":
                train_m["F1"] - val_m["F1"],

            "시간순 CV F1": cv_f1,
            "시간순 CV Recall": cv_recall,

            "통합 검증 F1": selection_f1,
            "통합 검증 Recall": selection_recall,

            "CV 평가 Wafer": len(cv_y),

            "_order": order
        })

        fitted[name] = pipe

    # Test를 사용하지 않고 통합 검증 성능으로 모델 선정

    table = pd.DataFrame(rows).sort_values(

        [
            "통합 검증 F1",
            "통합 검증 Recall",
            "F1",
            "Average Precision",
            "_order"
        ],

        ascending=[False, False, False, False, True]

    ).reset_index(drop=True)

    table = table.drop(columns="_order")

    name = table.iloc[0]["Model"]
    model = fitted[name]

    # Feature Importance

    imp = permutation_importance(
        model,
        va[features],
        yva,
        n_repeats=3,
        random_state=seed,
        scoring="f1"
    )

    # 특정 변수 의존성 검증

    audits = []

    def audit(label, cols, estimator):

        if not cols:
            return

        ap = make_pipe(estimator, cols)
        ap.fit(tr[cols], ytr)

        m1 = cls_scores(
            ytr,
            ap.predict(tr[cols]),
            ap.predict_proba(tr[cols])[:, 1]
        )

        m2 = cls_scores(
            yva,
            ap.predict(va[cols]),
            ap.predict_proba(va[cols])[:, 1]
        )

        audits.append({
            "진단": label,
            "Feature 수": len(cols),
            "Train F1": m1["F1"],
            "Validation F1": m2["F1"],
            "Validation Recall": m2["Recall"],
            "Validation Precision": m2["Precision"]
        })

    audit(
        "현재 선정 모델",
        features,
        clone(models[name])
    )

    if FLOW_FEATURE in features:

        audit(
            "Pre-clean 유량 제외",
            [c for c in features if c != FLOW_FEATURE],
            clone(models[name])
        )

        audit(
            "Pre-clean 유량만 (깊이 2 Tree, 참고 기준)",
            [FLOW_FEATURE],
            DecisionTreeClassifier(
                max_depth=2,
                min_samples_leaf=5,
                class_weight=weight,
                random_state=seed
            )
        )

    else:

        if tr[FLOW_FEATURE].nunique() > 1:

            audit(
                "Pre-clean 유량만 (깊이 2 Tree, 참고 기준)",
                [FLOW_FEATURE],
                DecisionTreeClassifier(
                    max_depth=2,
                    min_samples_leaf=5,
                    class_weight=weight,
                    random_state=seed
                )
            )

    pre_available = [
        c for c in PRE_METROLOGY
        if tr[c].nunique() > 1
    ]

    if any(c in features for c in PRE_METROLOGY):

        audit(
            "PRE 계측 제외",
            [c for c in features if c not in PRE_METROLOGY],
            clone(models[name])
        )

    elif pre_available:

        audit(
            "PRE 계측 추가 (진단 전용)",
            features + pre_available,
            clone(models[name])
        )

    # 선정된 모델에 대한 Test 성능

    prob = model.predict_proba(te[features])[:, 1]
    p = model.predict(te[features])

    return {
        "name": name,
        "model": model,
        "table": table,

        "test": cls_scores(yte, p, prob),
        "pred": p,
        "prob": prob,

        "importance": pd.Series(
            imp.importances_mean,
            index=features
        ).sort_values(ascending=False),

        "audit": pd.DataFrame(audits),

        "folds": fold_tables[name],

        "balance_info": {
            "Train 정상": n_ok,
            "Train NG": n_ng,
            "Train NG 비율(%)": 100 * n_ng / (n_ok + n_ng),
            "정상:NG 수 비율": raw_ratio,
            "적용 NG/정상 가중치": ratio,
            "RF 최소 leaf": min_leaf,
            "학습 사용 행 수": len(tr)
        }
    }


# ==================================================
# 10. 회귀 모델 설정
# ==================================================

def regression_models(n_fit, seed=42):

    leaf = int(
        np.clip(
            np.ceil(n_fit * 0.003),
            5,
            30
        )
    )

    rf_args = dict(
        n_estimators=100,
        min_samples_leaf=leaf,
        min_samples_split=2 * leaf,
        max_features=0.8,
        max_samples=0.8,
        random_state=seed,
        n_jobs=2
    )

    models = {

        "Linear Regression": LinearRegression(),

        "Ridge": Ridge(alpha=10),

        "Lasso": Lasso(
            alpha=1,
            max_iter=5000
        ),

        "ElasticNet": ElasticNet(
            alpha=1,
            l1_ratio=0.5,
            max_iter=5000
        ),

        "RF depth=4": RandomForestRegressor(
            max_depth=4,
            **rf_args
        ),

        "RF depth=8": RandomForestRegressor(
            max_depth=8,
            **rf_args
        )
    }

    if XGB:

        models["XGBoost"] = XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=2
        )

    if LGB:

        models["LightGBM"] = LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            min_child_samples=leaf,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=5.0,
            verbosity=-1,
            random_state=seed,
            n_jobs=2
        )

    return models


# ==================================================
# 11. 회귀 모델 학습 및 시간순 교차검증
# ==================================================

def train_reg(tr, va, te, features, target, seed=42):

    if not features or any(c not in NUM + CAT for c in features):
        raise ValueError("사용 가능한 Feature만 선택하세요.")

    models = regression_models(len(tr), seed)

    fold_data = lot_folds(tr)

    fitted = {}
    rows = []
    fold_tables = {}

    for order, (name, model) in enumerate(models.items()):

        pipe = make_pipe(model, features)

        pipe.fit(tr[features], tr[target])

        p = reg_predict(
            pipe, va[features], target
        )

        train_m = reg_scores(
            tr[target],
            reg_predict(pipe, tr[features], target)
        )

        val_m = reg_scores(va[target], p)

        cv_y = []
        cv_p = []
        fold_rows = []

        for k, a, b in fold_data:

            fm = regression_models(len(a), seed)[name]

            fp = make_pipe(fm, features)

            fp.fit(a[features], a[target])

            bp = reg_predict(
                fp, b[features], target
            )

            cv_y.extend(b[target].tolist())
            cv_p.extend(bp.tolist())

            fold_rows.append({
                "Fold": k,
                "Train LOT": a["LOT"].nunique(),
                "Validation LOT": b["LOT"].nunique(),
                **reg_scores(b[target], bp)
            })

        cv_m = (
            reg_scores(cv_y, cv_p)
            if cv_y
            else {"RMSE": np.nan}
        )

        joint_m = reg_scores(
            cv_y + va[target].tolist(),
            cv_p + p.tolist()
        )

        rows.append({
            "Model": name,

            **val_m,

            "Train RMSE": train_m["RMSE"],

            "RMSE Gap (Val-Train)":
                val_m["RMSE"] - train_m["RMSE"],

            "시간순 CV RMSE": cv_m["RMSE"],

            "통합 검증 RMSE": joint_m["RMSE"],

            "CV 평가 Wafer": len(cv_y),

            "_order": order
        })

        fitted[name] = pipe

        fold_tables[name] = pd.DataFrame(fold_rows)

    table = pd.DataFrame(rows).sort_values(
        ["통합 검증 RMSE", "RMSE", "_order"]
    ).drop(columns="_order").reset_index(drop=True)

    name = table.iloc[0]["Model"]
    model = fitted[name]

    p = reg_predict(model, te[features], target)

    imp = permutation_importance(
        model,
        va[features],
        va[target],
        n_repeats=3,
        random_state=seed,
        scoring=lambda m, X, y: -mean_absolute_error(
            y,
            reg_predict(m, X, target)
        )
    )

    return {
        "name": name,
        "model": model,
        "table": table,

        "test": reg_scores(te[target], p),

        "pred": p,

        "folds": fold_tables[name],

        "importance": pd.Series(
            imp.importances_mean,
            index=features
        ).sort_values(ascending=False)
    }


# ==================================================
# 12. Labeling SPEC
# ==================================================

def default_specs(train):

    mu = train["Depo_THK"].mean()
    sd = train["Depo_THK"].std()

    particle_u = (
        train["Particle"].mean()
        + 3 * train["Particle"].std()
    )

    return {
        "Depo_THK": (
            float(mu - 3 * sd),
            float(mu + 3 * sd)
        ),

        "Particle": (
            None,
            float(particle_u)
        )
    }


def label_data(d, specs):

    d = d.copy()

    for t in TARGETS:

        d[t + "_y"] = is_ng(
            d[t],
            specs[t]
        )

    d["Total_y"] = d[
        [t + "_y" for t in TARGETS]
    ].max(axis=1)

    return d


# ==================================================
# 13. SPEC 및 Cpk / Ppk
# ==================================================

def spec_table(train, specs):

    rows = []

    for c in NUM + TARGETS:

        v = train[c]
        lo, hi = specs.get(c, (None, None))

        rows.append({
            "Feature": c,
            "Train mean": v.mean(),
            "Train 3σ LCL": v.mean() - 3 * v.std(),
            "Train 3σ UCL": v.mean() + 3 * v.std(),
            "LSL": lo,
            "USL": hi
        })

    return pd.DataFrame(rows)


def calc_cpk(df, edited):

    rows = []

    for r in edited.to_dict("records"):

        c = r["Feature"]
        lo = r["LSL"]
        hi = r["USL"]

        x = df[c].dropna()

        g = df.groupby("LOT")[c].agg(["count", "var"])

        g = g[g["count"] > 1]

        dof = (g["count"] - 1).sum()

        within = (
            np.sqrt(
                ((g["count"] - 1) * g["var"]).sum() / dof
            )
            if dof > 0
            else np.nan
        )

        overall = x.std()

        valid = not (
            pd.notna(lo)
            and pd.notna(hi)
            and lo >= hi
        )

        distances = (
            [] if pd.isna(lo) else [x.mean() - lo]
        ) + (
            [] if pd.isna(hi) else [hi - x.mean()]
        )

        dist = (
            min(distances)
            if distances and valid
            else np.nan
        )

        rows.append({
            "Feature": c,
            "Mean": x.mean(),
            "Within σ": within,
            "Overall σ": overall,

            "Cpk (단측 CPU/CPL 포함)":
                dist / (3 * within)
                if within > 0
                else np.nan,

            "Ppk":
                dist / (3 * overall)
                if overall > 0
                else np.nan
        })

    return pd.DataFrame(rows)


# ==================================================
# 14. 분류 및 VM 통합 판정
# ==================================================

def predict_all(
    X, features, specs, classifiers, regressors
):

    result = pd.DataFrame(index=X.index)

    for t in TARGETS:

        c = classifiers[t]
        r = regressors[t]

        result[t + "_prob"] = (
            c["model"].predict_proba(
                X[features]
            )[:, 1]
        )

        result[t + "_Class"] = (
            c["model"].predict(
                X[features]
            ).astype(int)
        )

        result[t + "_VM"] = reg_predict(
            r["model"],
            X[features],
            t
        )

        result[t + "_VM_NG"] = is_ng(
            result[t + "_VM"],
            specs[t]
        )

    flags = [
        t + s
        for t in TARGETS
        for s in ["_Class", "_VM_NG"]
    ]

    result["Interlock"] = np.where(
        result[flags].max(axis=1) == 1,
        "HOLD",
        "PASS"
    )

    return result


# ==================================================
# 15. FDC Sensor Monitoring
# ==================================================

def sensor_limits(train, monitor):

    return {
        c: (
            train[c].mean() - 3 * train[c].std(),
            train[c].mean() + 3 * train[c].std()
        )
        for c in monitor
    }


def sensor_status(row, limits):

    rows = []

    for v, (lo, hi) in limits.items():

        x = row[v]

        if pd.isna(x):
            status = "MISSING"

        elif x < lo or x > hi:
            status = "CHECK"

        else:
            status = "NORMAL"

        rows.append({
            "Sensor": v,
            "Value": x,
            "LCL": lo,
            "UCL": hi,
            "Status": status
        })

    return pd.DataFrame(rows)
