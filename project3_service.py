# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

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
# 1. 기본 설정
# ==================================================

TARGETS = ["Depo_THK", "Particle"]

CAT = [
    "Chamber",
    "Precursor"
]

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

KEYS = [
    "LOT",
    "WF",
    "TKIN time"
]

PRE = [
    "PRE PC",
    "PRE THK AVG"
]

SEED = 42
THRESHOLD = 0.5

TIME_RATIO = "Recipe time ratio"

# 기존 SPEC 유지
THK_LSL = 3300.316154437136
THK_USL = 4663.433178896197
PARTICLE_USL = 445.881129063231


# ==================================================
# 2. 데이터 전처리
# ==================================================

def load_data(raw):

    d = raw.copy()

    d.columns = d.columns.str.strip()

    missing = [
        c for c in KEYS + CAT + NUM + POST
        if c not in d
    ]

    if missing:
        raise ValueError(
            "필수 컬럼 누락: " + ", ".join(missing)
        )

    for c in CAT:

        d[c] = d[c].map(
            lambda v: str(v).strip()
            if pd.notna(v) else np.nan
        ).replace("", np.nan)

    for c in ["WF", "TKIN time"] + NUM + POST:

        d[c] = pd.to_numeric(
            d[c],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    d = d.dropna(
        subset=KEYS + [
            "PRE THK AVG",
            "PRE PC",
            "POST THK AVG",
            "POST PC"
        ]
    ).copy()

    if d.duplicated(["LOT", "WF"]).any():

        raise ValueError(
            "중복 LOT / WF가 있습니다."
        )

    # 실제 증착 두께
    d["Depo_THK"] = (
        d["POST THK AVG"] - d["PRE THK AVG"]
    )

    # 실제 Particle 증가량
    d["Particle_raw"] = (
        d["POST PC"] - d["PRE PC"]
    )

    d["Particle"] = d["Particle_raw"].clip(lower=0)

    # Excel 날짜 형식 변환
    d["Time"] = pd.to_datetime(
        d["TKIN time"],
        unit="D",
        origin="1899-12-30"
    ).dt.round("s")

    d = d.sort_values(
        ["Time", "LOT", "WF"]
    ).reset_index(drop=True)

    return d


# ==================================================
# 3. 학습 Feature 선정
# ==================================================

def fixed_features(d):

    # POST 계측값, PRE 계측값, Wafer 식별 정보,
    # Target 및 실제 불량 판정값 제외
    excluded = PRE + ["Chuck Edge temp"]

    features = [
        c for c in NUM + CAT
        if c not in excluded
    ]

    return features


# ==================================================
# 4. SPEC 및 Labeling
# ==================================================

def default_specs():

    return {
        "Depo_THK": (THK_LSL, THK_USL),
        "Particle": (None, PARTICLE_USL)
    }


def is_ng(values, spec):

    lo, hi = spec

    v = np.asarray(values)

    high_ng = v > hi

    low_ng = (
        v < lo
        if lo is not None else False
    )

    return (high_ng | low_ng).astype(int)


def label_data(d, specs):

    d = d.copy()

    # 정상 = 0
    # 불량 = 1
    for t in TARGETS:

        d[t + "_y"] = is_ng(
            d[t],
            specs[t]
        )

    lo, hi = specs["Depo_THK"]

    d["THK_Label"] = np.select(
        [
            d["Depo_THK"] < lo,
            d["Depo_THK"] > hi
        ],
        [
            "LOW",
            "HIGH"
        ],
        default="OK"
    )

    # 두께 또는 Particle 불량이면 통합 불량
    d["Total_y"] = d[
        ["Depo_THK_y", "Particle_y"]
    ].max(axis=1)

    return d


# ==================================================
# 5. 모델 평가 지표
# ==================================================

def cls_scores(y, p):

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
        )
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
# 6. 공정 시간 보정
# ==================================================

class RecipeTimeRatio(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):

        # 학습 데이터에서만 전구체별
        # 대표 공정 시간 계산
        self.nominal_ = X.groupby(
            "Precursor"
        )["Main process time"].median()

        return self

    def transform(self, X):

        X = X.copy()

        nominal = X["Precursor"].map(
            self.nominal_
        )

        X[TIME_RATIO] = (
            X["Main process time"]
            / nominal.where(nominal > 0)
        )

        return X


# ==================================================
# 7. 전처리 Pipeline
# ==================================================

def pipe(model, cols, recipe=False):

    num = [c for c in cols if c in NUM]
    cat = [c for c in cols if c in CAT]

    steps = []

    if recipe and all(
        c in cols
        for c in ["Precursor", "Main process time"]
    ):

        steps.append(
            ("recipe", RecipeTimeRatio())
        )

        num.append(TIME_RATIO)

    # 정규화가 필요한 모델에만 적용
    scale = isinstance(
        model,
        (
            LogisticRegression,
            KNeighborsClassifier,
            LinearRegression,
            Ridge,
            Lasso,
            ElasticNet
        )
    )

    numeric_pipeline = Pipeline([

        (
            "fill",
            SimpleImputer(strategy="median")
        ),

        (
            "scale",
            StandardScaler()
            if scale else "passthrough"
        )

    ])

    categorical_pipeline = Pipeline([

        (
            "fill",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "encode",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )

    ])

    pre = ColumnTransformer([

        ("num", numeric_pipeline, num),

        ("cat", categorical_pipeline, cat)

    ])

    return Pipeline(

        steps + [

            ("preprocess", pre),

            ("model", model)

        ]

    )


def reg_predict(model, X, target):

    p = model.predict(X)

    if target == "Particle":

        p = np.maximum(p, 0)

    return p


# ==================================================
# 8. 분류 모델 설정
# ==================================================

def cls_models(a, target):

    y = a[target + "_y"]

    ng = int(y.sum())
    ok = int((y == 0).sum())

    if not ng or not ok:

        raise ValueError(
            target + ": 정상/불량 데이터가 모두 필요합니다."
        )

    # 정상/불량 데이터 불균형 반영
    # 과도한 불량 가중치를 방지하기 위해 제곱근 적용
    ratio = np.sqrt(ok / ng)

    weight = {
        0: 1.0,
        1: float(ratio)
    }

    rf = dict(
        n_estimators=150,
        min_samples_leaf=3,
        min_samples_split=6,
        max_features=0.8,
        class_weight=weight,
        random_state=SEED,
        n_jobs=2
    )

    models = {

        "Logistic": LogisticRegression(
            max_iter=2000,
            C=0.5,
            class_weight=weight
        ),

        "KNN (k=5)": KNeighborsClassifier(
            n_neighbors=min(5, len(a)),
            weights="distance"
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=4,
            min_samples_leaf=5,
            class_weight=weight,
            random_state=SEED
        ),

        "RF depth=2": RandomForestClassifier(
            max_depth=2,
            **rf
        ),

        "RF depth=4": RandomForestClassifier(
            max_depth=4,
            **rf
        ),

        "RF depth=8": RandomForestClassifier(
            max_depth=8,
            **rf
        )

    }

    if XGB:

        models["XGBoost"] = XGBClassifier(

            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,

            min_child_weight=2,
            subsample=0.8,
            colsample_bytree=0.8,

            reg_alpha=0.1,
            reg_lambda=3,

            scale_pos_weight=ratio,
            eval_metric="logloss",

            random_state=SEED,
            n_jobs=2

        )

    if LGB:

        models["LightGBM"] = LGBMClassifier(

            n_estimators=150,
            max_depth=4,
            num_leaves=15,

            learning_rate=0.05,
            min_child_samples=5,

            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,

            reg_alpha=0.1,
            reg_lambda=3,

            class_weight=weight,
            verbosity=-1,

            random_state=SEED,
            n_jobs=2

        )

    return models, ratio


def binary(scores, threshold):

    return (
        np.asarray(scores) >= threshold
    ).astype(int)


# ==================================================
# 9. 전체 5000장 LOT 단위 교차검증
# ==================================================

def grouped_folds(d):

    # 전구체 및 불량 유형 분포 고려
    strata = (

        d["Precursor"].fillna(
            "UNKNOWN"
        ).astype(str)

        + "_"

        + d["Depo_THK_y"].astype(str)

        + "_"

        + d["Particle_y"].astype(str)

    )

    if d["LOT"].nunique() < 5:

        raise ValueError(
            "5-fold 검증에 최소 5개 LOT가 필요합니다."
        )

    cv = StratifiedGroupKFold(

        n_splits=5,
        shuffle=True,
        random_state=SEED

    )

    folds = []

    for k, (a, b) in enumerate(

        cv.split(
            d,
            strata,
            groups=d["LOT"]
        ),

        1

    ):

        folds.append(
            (k, d.iloc[a], d.iloc[b])
        )

    return folds


def fold_summary(d):

    rows = []

    for k, a, b in grouped_folds(d):

        rows.append({

            "Fold": k,

            "학습 Wafer": len(a),

            "검증 Wafer": len(b),

            "검증 LOT": b["LOT"].nunique(),

            "THK NG": int(
                b["Depo_THK_y"].sum()
            ),

            "Particle NG": int(
                b["Particle_y"].sum()
            ),

            "THK LOW": int(
                b["THK_Label"].eq("LOW").sum()
            ),

            "THK HIGH": int(
                b["THK_Label"].eq("HIGH").sum()
            )

        })

    return pd.DataFrame(rows)


# ==================================================
# 10. 분류 모델 전체 데이터 평가
# ==================================================

def evaluate_cls(
    d,
    folds,
    name,
    features,
    target,
    importance=False
):

    ycol = target + "_y"

    scores = pd.Series(
        np.nan,
        index=d.index,
        dtype=float
    )

    detail = []
    imps = []
    weights = []

    for k, a, b in folds:

        models, _ = cls_models(a, target)

        model = pipe(

            models[name],
            features,
            recipe=True

        )

        # 해당 Fold의 4000장 학습
        model.fit(

            a[features],
            a[ycol]

        )

        # 학습에 사용하지 않은 1000장 예측
        score = model.predict_proba(
            b[features]
        )[:, 1]

        pred = binary(
            score,
            THRESHOLD
        )

        # 전체 5000장 예측 결과에 저장
        scores.loc[b.index] = score

        detail.append({

            "Fold": k,

            "Wafer": len(b),

            "실제 NG": int(
                b[ycol].sum()
            ),

            **cls_scores(
                b[ycol],
                pred
            )

        })

        if importance:

            imp = permutation_importance(

                model,

                b[features],

                b[ycol],

                n_repeats=3,

                random_state=SEED,

                scoring=lambda m, X, y: f1_score(

                    y,

                    binary(
                        m.predict_proba(X)[:, 1],
                        THRESHOLD
                    ),

                    zero_division=0

                )

            )

            imps.append(
                imp.importances_mean
            )

            weights.append(len(b))

    if scores.isna().any():

        raise ValueError(
            "OOF 분류 예측 누락"
        )

    # 전체 5000장 기준 최종 평가
    pred = binary(
        scores,
        THRESHOLD
    )

    imp = None

    if importance:

        imp = pd.Series(

            np.average(
                imps,
                axis=0,
                weights=weights
            ),

            index=features

        ).sort_values(
            ascending=False
        )

    return (

        cls_scores(d[ycol], pred),

        scores,

        pd.DataFrame(detail),

        imp

    )


# ==================================================
# 11. 분류 모델 비교 및 선정
# ==================================================

def train_cls(d, features, target):

    models, ratio = cls_models(
        d,
        target
    )

    folds = grouped_folds(d)

    rows = []

    for order, name in enumerate(models):

        m, _, _, _ = evaluate_cls(

            d,
            folds,
            name,
            features,
            target

        )

        rows.append({

            "Model": name,

            "Precision": m["Precision"],

            "Recall": m["Recall"],

            "F1": m["F1"],

            "_order": order

        })

    # F1 우선 선정
    # 동률이면 Recall, Precision 비교
    table = pd.DataFrame(rows).sort_values(

        [
            "F1",
            "Recall",
            "Precision",
            "_order"
        ],

        ascending=[
            False,
            False,
            False,
            True
        ]

    ).drop(
        columns="_order"
    ).reset_index(
        drop=True
    )

    name = table.iloc[0]["Model"]

    metrics, scores, detail, imp = evaluate_cls(

        d,

        folds,

        name,

        features,

        target,

        importance=True

    )

    # 최종 신규 데이터 예측용 모델
    # 선정 모델을 전체 5000장으로 재학습
    model = pipe(

        models[name],

        features,

        recipe=True

    ).fit(

        d[features],

        d[target + "_y"]

    )

    return {

        "name": name,

        "model": model,

        "features": features,

        "threshold": THRESHOLD,

        "ratio": ratio,

        "table": table,

        "metrics": metrics,

        "scores": scores,

        "pred": pd.Series(

            binary(
                scores,
                THRESHOLD
            ),

            index=d.index

        ),

        "folds": detail,

        "importance": imp

    }


# ==================================================
# 12. 회귀 모델 설정
# ==================================================

def reg_models(n):

    leaf = int(
        np.clip(
            np.ceil(n * 0.003),
            5,
            30
        )
    )

    rf = dict(

        n_estimators=100,

        min_samples_leaf=leaf,

        min_samples_split=2 * leaf,

        max_features=0.8,

        max_samples=0.8,

        random_state=SEED,

        n_jobs=2

    )

    models = {

        "Linear": LinearRegression(),

        "Ridge": Ridge(
            alpha=10
        ),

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
            **rf
        ),

        "RF depth=8": RandomForestRegressor(
            max_depth=8,
            **rf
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

            reg_lambda=5,

            random_state=SEED,

            n_jobs=2

        )

    if LGB:

        models["LightGBM"] = LGBMRegressor(

            n_estimators=100,

            max_depth=4,

            num_leaves=15,

            learning_rate=0.05,

            min_child_samples=leaf,

            subsample=0.8,

            subsample_freq=1,

            colsample_bytree=0.8,

            reg_alpha=0.1,

            reg_lambda=5,

            verbosity=-1,

            random_state=SEED,

            n_jobs=2

        )

    return models


# ==================================================
# 13. 회귀 모델 전체 데이터 평가
# ==================================================

def evaluate_reg(
    d,
    folds,
    name,
    features,
    target,
    importance=False
):

    preds = pd.Series(

        np.nan,

        index=d.index,

        dtype=float

    )

    detail = []
    imps = []
    weights = []

    for k, a, b in folds:

        model = pipe(

            reg_models(len(a))[name],

            features,

            recipe=True

        ).fit(

            a[features],

            a[target]

        )

        p = reg_predict(

            model,

            b[features],

            target

        )

        preds.loc[b.index] = p

        detail.append({

            "Fold": k,

            **reg_scores(
                b[target],
                p
            )

        })

        if importance:

            imp = permutation_importance(

                model,

                b[features],

                b[target],

                n_repeats=3,

                random_state=SEED,

                scoring=lambda m, X, y:

                    -mean_absolute_error(

                        y,

                        reg_predict(
                            m,
                            X,
                            target
                        )

                    )

            )

            imps.append(
                imp.importances_mean
            )

            weights.append(len(b))

    if preds.isna().any():

        raise ValueError(
            "OOF 회귀 예측 누락"
        )

    imp = None

    if importance:

        imp = pd.Series(

            np.average(
                imps,
                axis=0,
                weights=weights
            ),

            index=features

        ).sort_values(
            ascending=False
        )

    return (

        reg_scores(
            d[target],
            preds
        ),

        preds,

        pd.DataFrame(detail),

        imp

    )


# ==================================================
# 14. 회귀 모델 비교 및 선정
# ==================================================

def train_reg(d, features, target):

    folds = grouped_folds(d)

    models = reg_models(len(d))

    rows = []

    for order, name in enumerate(models):

        cv, _, _, _ = evaluate_reg(

            d,

            folds,

            name,

            features,

            target

        )

        rows.append({

            "Model": name,

            **cv,

            "_order": order

        })

    # RMSE가 가장 낮은 모델 선정
    table = pd.DataFrame(
        rows
    ).sort_values(

        ["RMSE", "_order"]

    ).drop(

        columns="_order"

    ).reset_index(

        drop=True

    )

    name = table.iloc[0]["Model"]

    metrics, pred, detail, imp = evaluate_reg(

        d,

        folds,

        name,

        features,

        target,

        importance=True

    )

    # 신규 데이터 VM 예측용
    # 전체 5000장 재학습
    model = pipe(

        models[name],

        features,

        recipe=True

    ).fit(

        d[features],

        d[target]

    )

    return {

        "name": name,

        "model": model,

        "features": features,

        "table": table,

        "metrics": metrics,

        "pred": pred,

        "folds": detail,

        "importance": imp

    }


# ==================================================
# 15. SPEC 및 Cpk 계산
# ==================================================

def spec_table(d, specs):

    rows = []

    for c in NUM + TARGETS:

        rows.append({

            "Feature": c,

            "Mean": d[c].mean(),

            "3σ LCL":
                d[c].mean() - 3 * d[c].std(),

            "3σ UCL":
                d[c].mean() + 3 * d[c].std(),

            "LSL":
                specs.get(c, (None, None))[0],

            "USL":
                specs.get(c, (None, None))[1]

        })

    return pd.DataFrame(rows)


def calc_cpk(d, edited):

    rows = []

    for r in edited.to_dict("records"):

        c = r["Feature"]

        lo = r["LSL"]
        hi = r["USL"]

        x = d[c].dropna()

        g = d.groupby("LOT")[c].agg(
            ["count", "var"]
        )

        g = g[g["count"] > 1]

        dof = (
            g["count"] - 1
        ).sum()

        if dof > 0:

            within = np.sqrt(

                (
                    (g["count"] - 1)
                    * g["var"]
                ).sum() / dof

            )

        else:

            within = np.nan

        overall = x.std()

        distances = []

        if pd.notna(lo):

            distances.append(
                x.mean() - lo
            )

        if pd.notna(hi):

            distances.append(
                hi - x.mean()
            )

        valid = not (

            pd.notna(lo)
            and pd.notna(hi)
            and lo >= hi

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

            "Cpk":
                dist / (3 * within)
                if within > 0 else np.nan,

            "Ppk":
                dist / (3 * overall)
                if overall > 0 else np.nan

        })

    return pd.DataFrame(rows)


# ==================================================
# 16. 신규 데이터 Target 예측
# ==================================================

def predict_all(
    X,
    specs,
    classifiers,
    regressors
):

    result = pd.DataFrame(
        index=X.index
    )

    for t in TARGETS:

        c = classifiers[t]
        r = regressors[t]

        score = c["model"].predict_proba(

            X[c["features"]]

        )[:, 1]

        p = reg_predict(

            r["model"],

            X[r["features"]],

            t

        )

        result[t + "_score"] = score

        result[t + "_Class"] = binary(

            score,

            c["threshold"]

        )

        result[t + "_VM"] = p

        result[t + "_VM_NG"] = is_ng(

            p,

            specs[t]

        )

    return final_judgment(result)


# ==================================================
# 17. 전체 5000장 OOF 예측값
# ==================================================

def predict_oof(
    d,
    specs,
    classifiers,
    regressors
):

    result = pd.DataFrame(
        index=d.index
    )

    for t in TARGETS:

        c = classifiers[t]
        r = regressors[t]

        score = c["scores"].reindex(
            d.index
        )

        p = r["pred"].reindex(
            d.index
        )

        if score.isna().any() or p.isna().any():

            raise ValueError(
                "OOF 예측값이 데이터와 일치하지 않습니다."
            )

        result[t + "_score"] = score

        result[t + "_Class"] = binary(

            score,

            c["threshold"]

        )

        result[t + "_VM"] = p

        result[t + "_VM_NG"] = is_ng(

            p,

            specs[t]

        )

    return final_judgment(result)


# ==================================================
# 18. FDC 통합 판정
# ==================================================

def final_judgment(result):

    flags = [

        t + s

        for t in TARGETS

        for s in [
            "_Class",
            "_VM_NG"
        ]

    ]

    # 분류 NG 또는 회귀 SPEC 이탈 시 HOLD
    result["Interlock"] = np.where(

        result[flags].max(axis=1) > 0,

        "HOLD",

        "PASS"

    )

    def reason(row):

        why = []

        for t in TARGETS:

            if row[t + "_Class"]:

                why.append(
                    t + " 분류 NG"
                )

            if row[t + "_VM_NG"]:

                why.append(
                    t + " VM SPEC 이탈"
                )

        return (

            " / ".join(why)

            if why else "-"

        )

    result["Reason"] = result.apply(

        reason,

        axis=1

    )

    return result


# ==================================================
# 19. Sensor Monitoring
# ==================================================

def sensor_limits(d, monitor):

    return {

        c: (

            d[c].mean() - 3 * d[c].std(),

            d[c].mean() + 3 * d[c].std()

        )

        for c in monitor

    }


def sensor_status(row, limits):

    rows = []

    for c, (lo, hi) in limits.items():

        value = row[c]

        if pd.isna(value):

            status = "MISSING"

        elif value < lo or value > hi:

            status = "CHECK"

        else:

            status = "NORMAL"

        rows.append({

            "Sensor": c,

            "Value": value,

            "LCL": lo,

            "UCL": hi,

            "Status": status

        })

    return pd.DataFrame(rows)
