# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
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
# 기본 변수 설정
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

POST = ["POST THK AVG", "POST PC", "EDGE CENTER"]
KEYS = ["LOT", "WF", "TKIN time"]
PRE = ["PRE PC", "PRE THK AVG"]
FLOW = "pre clean chemical flow rate"

SEED = 42

GRID = np.array([
    .01, .02, .05, .1, .2, .3, .4, .5,
    .6, .7, .8, .9, .95, .98, .99, 1.0
])


# ==================================================
# 1. 데이터 전처리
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

    for c in ["WF", "TKIN time"] + NUM + POST:

        d[c] = pd.to_numeric(
            d[c],
            errors="coerce"
        ).replace(
            [np.inf, -np.inf],
            np.nan
        )

    d = d.dropna(
        subset=KEYS + [
            "PRE THK AVG",
            "PRE PC",
            "POST THK AVG",
            "POST PC"
        ]
    ).copy()

    d["Depo_THK"] = (
        d["POST THK AVG"] - d["PRE THK AVG"]
    )

    d["Particle_raw"] = (
        d["POST PC"] - d["PRE PC"]
    )

    d["Particle"] = d["Particle_raw"].clip(lower=0)

    d["Time"] = pd.to_datetime(
        d["TKIN time"],
        unit="D",
        origin="1899-12-30"
    ).dt.round("s")

    return d.sort_values(
        ["Time", "LOT", "WF"]
    ).reset_index(drop=True)


# 고정 학습 변수
# PRE 계측, POST 계측, Target, ID, 상수 변수 제외

def fixed_features(train):

    return [
        c for c in NUM + CAT
        if c not in PRE
        and train[c].nunique() > 1
    ]


# ==================================================
# 2. LOT 단위 시간순 분할
# ==================================================

def split_lots(d):

    lots = (
        d.groupby("LOT")["Time"]
        .min()
        .sort_values()
        .index.tolist()
    )

    a = int(len(lots) * .6)
    b = int(len(lots) * .8)

    return tuple(
        d[d["LOT"].isin(x)].copy()
        for x in (
            lots[:a],
            lots[a:b],
            lots[b:]
        )
    )


def lot_folds(tr):

    lots = (
        tr.groupby("LOT")["Time"]
        .min()
        .sort_values()
        .index.tolist()
    )

    if len(lots) < 8:

        raise ValueError(
            "시간순 교차검증에 최소 8개 Train LOT가 필요합니다."
        )

    return [

        (
            k,

            tr[
                tr["LOT"].isin(
                    [lots[i] for i in a]
                )
            ],

            tr[
                tr["LOT"].isin(
                    [lots[i] for i in b]
                )
            ]
        )

        for k, (a, b) in enumerate(
            TimeSeriesSplit(n_splits=3).split(lots),
            1
        )
    ]


# ==================================================
# 3. SPEC 및 Label 설정
# ==================================================

def default_specs(tr):

    m = tr["Depo_THK"].mean()
    s = tr["Depo_THK"].std()

    return {

        "Depo_THK": (
            float(m - 3 * s),
            float(m + 3 * s)
        ),

        "Particle": (

            None,

            float(
                tr["Particle"].mean()
                + 3 * tr["Particle"].std()
            )
        )
    }


def is_ng(values, spec):

    lo, hi = spec

    v = np.asarray(values)

    return (

        (v > hi)

        | (
            (v < lo)
            if lo is not None
            else False
        )

    ).astype(int)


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
# 4. 평가 지표
# ==================================================

def cls_scores(y, p, score):

    return {

        "Accuracy":
            accuracy_score(y, p),

        "Precision":
            precision_score(
                y, p, zero_division=0
            ),

        "Recall":
            recall_score(
                y, p, zero_division=0
            ),

        "F1":
            f1_score(
                y, p, zero_division=0
            ),

        "AP":
            average_precision_score(y, score)
            if len(np.unique(y)) == 2
            else np.nan
    }


def reg_scores(y, p):

    return {

        "MAE":
            mean_absolute_error(y, p),

        "RMSE":
            np.sqrt(
                mean_squared_error(y, p)
            ),

        "R2":
            r2_score(y, p)
    }


# ==================================================
# 5. 전처리 Pipeline
# ==================================================

def pipe(model, cols):

    num = [
        c for c in cols
        if c in NUM
    ]

    cat = [
        c for c in cols
        if c in CAT
    ]

    pre = ColumnTransformer([

        (
            "num",

            Pipeline([

                (
                    "fill",
                    SimpleImputer(strategy="median")
                ),

                (
                    "scale",
                    StandardScaler()
                )
            ]),

            num
        ),

        (
            "cat",

            Pipeline([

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
            ]),

            cat
        )
    ])

    return Pipeline([

        ("preprocess", pre),

        ("model", model)
    ])


def reg_predict(model, X, t):

    p = model.predict(X)

    return (
        np.maximum(p, 0)
        if t == "Particle"
        else p
    )


# ==================================================
# 6. 분류 모델 설정
# ==================================================

def cls_models(a, t):

    y = a[t + "_y"]

    ng = int(y.sum())
    ok = int((y == 0).sum())

    if not ng or not ok:

        raise ValueError(
            t + ": 학습에 정상/불량 데이터가 모두 필요합니다."
        )

    # 정상 / 불량 비율에 따른 자동 가중치
    # 1:1 Undersampling 사용하지 않음

    ratio = ok / ng

    w = {
        0: 1.,
        1: ratio
    }

    leaf = int(
        np.clip(
            np.ceil(min(ok, ng) * .1),
            5,
            30
        )
    )

    rf = dict(

        n_estimators=100,

        min_samples_leaf=leaf,

        min_samples_split=2 * leaf,

        max_features="sqrt",

        max_samples=.8,

        class_weight=w,

        random_state=SEED,

        n_jobs=2
    )

    models = {

        "Dummy (기준)":

            DummyClassifier(
                strategy="prior"
            ),

        "Tree (유량만)":

            DecisionTreeClassifier(
                max_depth=2,
                min_samples_leaf=5,
                class_weight=w,
                random_state=SEED
            ),

        "Decision Tree":

            DecisionTreeClassifier(
                max_depth=2,
                min_samples_leaf=leaf,
                class_weight=w,
                random_state=SEED
            ),

        "Logistic":

            LogisticRegression(
                max_iter=2000,
                C=.1,
                class_weight=w
            ),

        "KNN":

            KNeighborsClassifier(
                n_neighbors=min(11, len(a))
            ),

        "RF depth=2":

            RandomForestClassifier(
                max_depth=2,
                **rf
            ),

        "RF depth=4":

            RandomForestClassifier(
                max_depth=4,
                **rf
            )
    }

    if XGB:

        models["XGBoost"] = XGBClassifier(

            n_estimators=100,

            max_depth=2,

            learning_rate=.05,

            min_child_weight=5,

            gamma=.1,

            subsample=.8,

            colsample_bytree=.8,

            reg_alpha=.1,

            reg_lambda=5,

            scale_pos_weight=ratio,

            eval_metric="logloss",

            random_state=SEED,

            n_jobs=2
        )

    if LGB:

        models["LightGBM"] = LGBMClassifier(

            n_estimators=100,

            max_depth=3,

            num_leaves=7,

            learning_rate=.05,

            min_child_samples=leaf,

            subsample=.8,

            subsample_freq=1,

            colsample_bytree=.8,

            reg_alpha=.1,

            reg_lambda=5,

            class_weight=w,

            verbosity=-1,

            random_state=SEED,

            n_jobs=2
        )

    return models, ratio


# ==================================================
# 7. 분류 임계값
# ==================================================

def binary(s, threshold):

    return (
        np.asarray(s) >= threshold
    ).astype(int)


def best_threshold(y, s):

    if len(np.unique(y)) != 2:

        return .5

    return float(

        max(

            GRID,

            key=lambda x: (

                f1_score(
                    y,
                    binary(s, x),
                    zero_division=0
                ),

                recall_score(
                    y,
                    binary(s, x),
                    zero_division=0
                ),

                -abs(x - .5)
            )
        )
    )


# ==================================================
# 8. 분류 모델 학습 및 선정
# ==================================================

def train_cls(tr, va, te, features, t):

    ycol = t + "_y"

    models, ratio = cls_models(tr, t)

    folds = lot_folds(tr)

    rows = []
    kept = {}

    for order, (name, est) in enumerate(
        models.items()
    ):

        # 단일 유량 모델과 전체 공정 변수 모델 비교

        cols = (

            [FLOW]

            if name == "Tree (유량만)"

            else features
        )

        if not all(
            c in features for c in cols
        ):

            continue

        ys = []
        ss = []
        ps = []
        detail = []

        for k, a, b in folds:

            if a[ycol].nunique() < 2:

                continue

            fm, _ = cls_models(a, t)

            fp = pipe(

                fm[name],

                cols

            ).fit(

                a[cols],

                a[ycol]
            )

            score = fp.predict_proba(
                b[cols]
            )[:, 1]

            # 해당 Fold보다 앞선 검증 예측만 이용
            # 첫 Fold는 임계값 0.5 적용

            threshold = best_threshold(
                ys,
                ss
            )

            pred = binary(
                score,
                threshold
            )

            m = cls_scores(
                b[ycol],
                pred,
                score
            )

            detail.append({

                "Fold": k,

                "검증 Wafer": len(b),

                "실제 NG": int(b[ycol].sum()),

                "임계값": threshold,

                "AP": m["AP"],

                "F1": m["F1"],

                "Recall": m["Recall"]
            })

            ys.extend(
                b[ycol].tolist()
            )

            ss.extend(
                score.tolist()
            )

            ps.extend(
                pred.tolist()
            )

        if len(np.unique(ys)) != 2:

            raise ValueError(
                t + ": 내부 검증에 정상/불량 데이터가 모두 필요합니다."
            )

        cv = cls_scores(
            ys,
            ps,
            ss
        )

        # 전체 Train 내부 검증 예측으로 최종 임계값 선정

        threshold = best_threshold(
            ys,
            ss
        )

        fitted = pipe(

            est,

            cols

        ).fit(

            tr[cols],

            tr[ycol]
        )

        vs = fitted.predict_proba(
            va[cols]
        )[:, 1]

        vp = binary(
            vs,
            threshold
        )

        vm = cls_scores(
            va[ycol],
            vp,
            vs
        )

        rows.append({

            "Model": name,

            "CV AP": cv["AP"],

            "CV F1": cv["F1"],

            "CV Recall": cv["Recall"],

            "Validation F1": vm["F1"],

            "_order": order
        })

        kept[name] = (

            fitted,

            cols,

            threshold,

            vm,

            vp,

            pd.DataFrame(detail)
        )

    # 시간순 CV AP 기준 모델 선정
    # 동률이면 CV F1, Recall 순으로 선정

    table = pd.DataFrame(rows).sort_values(

        [
            "CV AP",
            "CV F1",
            "CV Recall",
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
    ).reset_index(drop=True)

    # Dummy는 성능 비교용 기준

    name = table[
        table.Model != "Dummy (기준)"
    ].iloc[0]["Model"]

    model, cols, threshold, vm, vp, detail = kept[name]

    # 최종 Test 평가

    score = model.predict_proba(
        te[cols]
    )[:, 1]

    pred = binary(
        score,
        threshold
    )

    # Validation AP 감소량 기준 변수 중요도

    imp = permutation_importance(

        model,

        va[cols],

        va[ycol],

        n_repeats=3,

        random_state=SEED,

        scoring=lambda m, X, y:

            average_precision_score(
                y,
                m.predict_proba(X)[:, 1]
            )

            if len(np.unique(y)) == 2

            else 0.
    )

    return {

        "name": name,

        "model": model,

        "features": cols,

        "threshold": threshold,

        "ratio": ratio,

        "table": table,

        "val": vm,

        "val_pred": vp,

        "test": cls_scores(
            te[ycol],
            pred,
            score
        ),

        "pred": pred,

        "folds": detail,

        "importance": pd.Series(

            imp.importances_mean,

            index=cols

        ).sort_values(ascending=False)
    }


# ==================================================
# 9. 회귀 모델 설정
# ==================================================

def reg_models(n):

    leaf = int(

        np.clip(
            np.ceil(n * .003),
            5,
            30
        )
    )

    rf = dict(

        n_estimators=100,

        min_samples_leaf=leaf,

        min_samples_split=2 * leaf,

        max_features=.8,

        max_samples=.8,

        random_state=SEED,

        n_jobs=2
    )

    models = {

        "Linear":
            LinearRegression(),

        "Ridge":
            Ridge(alpha=10),

        "Lasso":
            Lasso(
                alpha=1,
                max_iter=5000
            ),

        "ElasticNet":
            ElasticNet(
                alpha=1,
                l1_ratio=.5,
                max_iter=5000
            ),

        "RF depth=4":
            RandomForestRegressor(
                max_depth=4,
                **rf
            ),

        "RF depth=8":
            RandomForestRegressor(
                max_depth=8,
                **rf
            )
    }

    if XGB:

        models["XGBoost"] = XGBRegressor(

            n_estimators=100,

            max_depth=3,

            learning_rate=.05,

            min_child_weight=5,

            subsample=.8,

            colsample_bytree=.8,

            reg_alpha=.1,

            reg_lambda=5,

            random_state=SEED,

            n_jobs=2
        )

    if LGB:

        models["LightGBM"] = LGBMRegressor(

            n_estimators=100,

            max_depth=4,

            num_leaves=15,

            learning_rate=.05,

            min_child_samples=leaf,

            subsample=.8,

            subsample_freq=1,

            colsample_bytree=.8,

            reg_alpha=.1,

            reg_lambda=5,

            verbosity=-1,

            random_state=SEED,

            n_jobs=2
        )

    return models


# ==================================================
# 10. 회귀 모델 학습 및 선정
# ==================================================

def train_reg(tr, va, te, features, t):

    folds = lot_folds(tr)

    rows = []
    kept = {}

    for order, (name, est) in enumerate(
        reg_models(len(tr)).items()
    ):

        model = pipe(

            est,

            features

        ).fit(

            tr[features],

            tr[t]
        )

        vp = reg_predict(

            model,

            va[features],

            t
        )

        vm = reg_scores(
            va[t],
            vp
        )

        ys = []
        ps = []
        detail = []

        for k, a, b in folds:

            fm = pipe(

                reg_models(len(a))[name],

                features

            ).fit(

                a[features],

                a[t]
            )

            p = reg_predict(

                fm,

                b[features],

                t
            )

            ys.extend(
                b[t].tolist()
            )

            ps.extend(
                p.tolist()
            )

            detail.append({

                "Fold": k,

                **reg_scores(b[t], p)
            })

        cv = reg_scores(
            ys,
            ps
        )

        rows.append({

            "Model": name,

            "CV RMSE": cv["RMSE"],

            "Validation MAE": vm["MAE"],

            "Validation RMSE": vm["RMSE"],

            "Validation R2": vm["R2"],

            "_order": order
        })

        kept[name] = (

            model,

            vm,

            pd.DataFrame(detail)
        )

    # 시간순 교차검증 RMSE가 가장 작은 모델 선정

    table = pd.DataFrame(rows).sort_values(

        ["CV RMSE", "_order"]

    ).drop(

        columns="_order"

    ).reset_index(drop=True)

    name = table.iloc[0]["Model"]

    model, vm, detail = kept[name]

    pred = reg_predict(

        model,

        te[features],

        t
    )

    imp = permutation_importance(

        model,

        va[features],

        va[t],

        n_repeats=3,

        random_state=SEED,

        scoring=lambda m, X, y:

            -mean_absolute_error(

                y,

                reg_predict(m, X, t)
            )
    )

    return {

        "name": name,

        "model": model,

        "features": features,

        "table": table,

        "val": vm,

        "test": reg_scores(
            te[t],
            pred
        ),

        "pred": pred,

        "folds": detail,

        "importance": pd.Series(

            imp.importances_mean,

            index=features

        ).sort_values(ascending=False)
    }


# ==================================================
# 11. Cpk / Ppk 계산
# ==================================================

def spec_table(tr, specs):

    return pd.DataFrame([

        {

            "Feature": c,

            "Train mean":
                tr[c].mean(),

            "3σ LCL":
                tr[c].mean() - 3 * tr[c].std(),

            "3σ UCL":
                tr[c].mean() + 3 * tr[c].std(),

            "LSL":
                specs.get(c, (None, None))[0],

            "USL":
                specs.get(c, (None, None))[1]
        }

        for c in NUM + TARGETS
    ])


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

        within = (

            np.sqrt(

                (
                    (g["count"] - 1)
                    * g["var"]
                ).sum() / dof
            )

            if dof > 0

            else np.nan
        )

        overall = x.std()

        distances = (

            [x.mean() - lo]

            if pd.notna(lo)

            else []

        ) + (

            [hi - x.mean()]

            if pd.notna(hi)

            else []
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

                if within > 0

                else np.nan,

            "Ppk":

                dist / (3 * overall)

                if overall > 0

                else np.nan
        })

    return pd.DataFrame(rows)


# ==================================================
# 12. 통합 VM / FDC 예측
# ==================================================

def predict_all(
    X, specs, classifiers, regressors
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

    flags = [

        t + s

        for t in TARGETS

        for s in [
            "_Class",
            "_VM_NG"
        ]
    ]

    # 분류 불량 또는 회귀 SPEC 이탈 발생 시 HOLD

    result["Interlock"] = np.where(

        result[flags].max(axis=1) > 0,

        "HOLD",

        "PASS"
    )

    # HOLD 상세 원인 기록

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

            if why

            else "-"
        )

    result["Reason"] = result.apply(

        reason,

        axis=1
    )

    return result


# ==================================================
# 13. FDC Sensor Monitoring
# ==================================================

def sensor_limits(tr, monitor):

    return {

        c: (

            tr[c].mean() - 3 * tr[c].std(),

            tr[c].mean() + 3 * tr[c].std()
        )

        for c in monitor
    }


def sensor_status(row, limits):

    return pd.DataFrame([

        {

            "Sensor": c,

            "Value": row[c],

            "LCL": lo,

            "UCL": hi,

            "Status":

                "MISSING"

                if pd.isna(row[c])

                else (

                    "CHECK"

                    if row[c] < lo or row[c] > hi

                    else "NORMAL"
                )
        }

        for c, (lo, hi) in limits.items()
    ])
