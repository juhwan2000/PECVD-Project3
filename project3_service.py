# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import (
    LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
)
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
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
# 1. 기본 변수 설정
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
# 2. 데이터 로드 및 전처리
# ==================================================

def load_data(raw):

    d = raw.copy()

    d.columns = d.columns.str.strip()

    required = KEYS + CAT + NUM + POST

    missing = [
        c for c in required
        if c not in d.columns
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


# ==================================================
# 3. LOT 단위 시간순 데이터 분할
# ==================================================

def split_lots(d):

    lots = (
        d.groupby("LOT")["Time"]
        .min()
        .sort_values()
        .index.tolist()
    )

    n = len(lots)

    a = int(n * 0.6)
    b = int(n * 0.8)

    train = d[d["LOT"].isin(lots[:a])].copy()
    val = d[d["LOT"].isin(lots[a:b])].copy()
    test = d[d["LOT"].isin(lots[b:])].copy()

    return train, val, test


def lot_folds(tr):

    lots = (
        tr.groupby("LOT")["Time"]
        .min()
        .sort_values()
        .index.tolist()
    )

    if len(lots) < 8:
        return []

    return [
        (
            k,
            tr[tr["LOT"].isin([lots[x] for x in i])],
            tr[tr["LOT"].isin([lots[x] for x in j])]
        )
        for k, (i, j) in enumerate(
            TimeSeriesSplit(n_splits=3).split(lots),
            1
        )
    ]


# ==================================================
# 4. SPEC 판정 및 모델 평가 지표
# ==================================================

def is_ng(values, spec):

    lo, hi = spec

    result = np.asarray(values) > hi

    if lo is not None:
        result = result | (
            np.asarray(values) < lo
        )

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
# 5. 전처리 Pipeline
# ==================================================

def make_pipe(model, features):

    num = [
        c for c in features
        if c in NUM
    ]

    cat = [
        c for c in features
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
                    "onehot",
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


def reg_predict(model, X, target):

    p = model.predict(X)

    if target == "Particle":
        p = np.maximum(p, 0)

    return p


# ==================================================
# 6. 불량률에 따른 Class Weight 설정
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
            np.clip(
                np.sqrt(raw_ratio),
                0.1,
                10.0
            )
        )

    else:
        raise ValueError(
            "분류 가중치 설정을 확인하세요."
        )

    # 정상 및 불량 데이터를 모두 사용
    # 1:1 Undersampling 사용하지 않음

    weight = {
        0: 1.0,
        1: ratio
    }

    min_leaf = int(
        np.clip(
            np.ceil(min(n_ok, n_ng) * 0.10),
            5,
            30
        )
    )

    return (
        weight,
        ratio,
        min_leaf,
        n_ok,
        n_ng,
        raw_ratio
    )


# ==================================================
# 7. 분류 모델 설정
# ==================================================

def classification_models(
    n_fit, weight, ratio, min_leaf, seed=42
):

    models = {

        "Logistic Regression":

            LogisticRegression(
                max_iter=2000,
                C=0.1,
                class_weight=weight
            ),

        "KNN (k=11)":

            KNeighborsClassifier(
                n_neighbors=min(11, n_fit)
            ),

        "RF depth=2":

            RandomForestClassifier(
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

        "RF depth=4":

            RandomForestClassifier(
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
# 8. 분류 임계값 선정
# ==================================================

SCORE_GRID = np.array([
    0.01, 0.02, 0.05,
    0.10, 0.20, 0.30, 0.40,
    0.50, 0.60, 0.70, 0.80,
    0.90, 0.95, 0.98, 0.99, 1.0
])

# 프로젝트 개발 목표이며 실제 양산 기준은 아님

MAX_MISS = 0.05
MIN_HOLD_PP = 0.90

MIN_PASS = 10
MIN_HOLD = 5


def binary_pred(score, threshold):

    return (
        np.asarray(score) >= threshold
    ).astype(int)


def choose_threshold(y, score):

    y = np.asarray(y)
    score = np.asarray(score)

    if len(np.unique(y)) != 2:
        return 0.5

    return float(

        max(
            SCORE_GRID,

            key=lambda t: (

                f1_score(
                    y,
                    binary_pred(score, t),
                    zero_division=0
                ),

                recall_score(
                    y,
                    binary_pred(score, t),
                    zero_division=0
                ),

                -abs(t - 0.5)
            )
        )
    )


def gate_stats(y, score, threshold, side):

    y = np.asarray(y)
    score = np.asarray(score)

    if threshold is None or not len(y):

        return 0, np.nan

    if side == "PASS":

        mask = score < threshold

    else:

        mask = score >= threshold

    n = int(mask.sum())
    ng = int(y[mask].sum())

    if side == "PASS":

        rate = (
            ng / y.sum()
            if y.sum()
            else np.nan
        )

    else:

        rate = (
            ng / n
            if n
            else np.nan
        )

    return n, rate


def make_policy(y, score, vy, vs, threshold):

    limits = {}
    rows = []

    for side in ["PASS", "HOLD"]:

        if side == "PASS":

            grid = SCORE_GRID[
                SCORE_GRID <= threshold
            ]

        else:

            grid = SCORE_GRID[
                SCORE_GRID >= threshold
            ]

        def acceptable(n, rate):

            if side == "PASS":

                return (
                    n >= MIN_PASS
                    and pd.notna(rate)
                    and rate <= MAX_MISS
                )

            return (
                n >= MIN_HOLD
                and pd.notna(rate)
                and rate >= MIN_HOLD_PP
            )

        candidates = [

            float(t)

            for t in grid

            if len(np.unique(y)) == 2

            and acceptable(
                *gate_stats(y, score, t, side)
            )
        ]

        if candidates:

            initial = (
                max(candidates)
                if side == "PASS"
                else min(candidates)
            )

        else:

            initial = None

        on, orate = gate_stats(
            y, score, initial, side
        )

        vn, vrate = gate_stats(
            vy, vs, initial, side
        )

        if (
            len(np.unique(vy)) == 2
            and acceptable(vn, vrate)
        ):

            active = initial

        else:

            active = None

        limits[side] = active

        rows.append({

            "판정": side,

            "OOF 후보 임계값": initial,

            "OOF 판정 수": on,

            "OOF NG 통과율 / HOLD 정밀도": orate,

            "Validation 판정 수": vn,

            "Validation NG 통과율 / HOLD 정밀도": vrate,

            "최종 임계값": active,

            "상태":
                "활성"
                if active is not None
                else (
                    "OOF 목표 미충족"
                    if initial is None
                    else "Validation 목표 미충족"
                )
        })

    return limits, pd.DataFrame(rows)


def score_status(score, policy):

    score = np.asarray(score)

    out = np.full(
        len(score),
        "REVIEW",
        dtype=object
    )

    if policy["PASS"] is not None:

        out[
            score < policy["PASS"]
        ] = "PASS"

    if policy["HOLD"] is not None:

        out[
            score >= policy["HOLD"]
        ] = "HOLD"

    return out


# ==================================================
# 9. 분류 점수 확률 보정
# ==================================================

def score_logit(score):

    x = np.clip(
        np.asarray(score),
        1e-6,
        1 - 1e-6
    )

    return np.log(
        x / (1 - x)
    ).reshape(-1, 1)


def calibrate_score(y, score, vy, vs):

    y = np.asarray(y)

    cal = None

    raw_brier = mean_squared_error(vy, vs)

    if (
        len(y)
        and min(
            int(y.sum()),
            int(len(y) - y.sum())
        ) >= 10
        and len(np.unique(score)) >= 2
    ):

        candidate = LogisticRegression(
            C=1.0,
            max_iter=2000
        ).fit(
            score_logit(score),
            y
        )

        if candidate.coef_[0, 0] > 0:

            cal = candidate

    brier = (
        mean_squared_error(
            vy,
            cal.predict_proba(
                score_logit(vs)
            )[:, 1]
        )
        if cal is not None
        else np.nan
    )

    active = (
        cal
        if cal is not None
        and brier <= raw_brier
        else None
    )

    return active, {

        "Validation 원점수 Brier": raw_brier,

        "Validation 보정 Brier": brier,

        "보정값 표시":
            "활성"
            if active is not None
            else "비활성"
    }


# ==================================================
# 10. 분류 모델 학습 및 검증
# ==================================================

def train_cls(
    tr, va, te, features, target, balance, seed=42
):

    ytr, yva, yte = [

        x[target + "_y"].astype(int)

        for x in [tr, va, te]
    ]

    if ytr.nunique() < 2 or yva.nunique() < 2:

        raise ValueError(
            target
            + ": Train/Validation에 정상과 불량이 "
            + "모두 필요합니다. SPEC을 검토하세요."
        )

    if not features or any(
        c not in NUM + CAT for c in features
    ):

        raise ValueError(
            "공정 종료 시점에 사용할 수 있는 "
            "Feature만 선택하세요."
        )

    (
        weight,
        ratio,
        min_leaf,
        n_ok,
        n_ng,
        raw_ratio
    ) = prepare_cls_training(
        tr, target, balance
    )

    models = classification_models(
        len(tr),
        weight,
        ratio,
        min_leaf,
        seed
    )

    fitted = {}
    rows = []

    fold_data = lot_folds(tr)

    fold_tables = {}
    oof = {}

    for order, (name, model) in enumerate(
        models.items()
    ):

        pipe = make_pipe(model, features)

        pipe.fit(
            tr[features],
            ytr
        )

        train_prob = pipe.predict_proba(
            tr[features]
        )[:, 1]

        prob = pipe.predict_proba(
            va[features]
        )[:, 1]

        cv_y = []
        cv_prob = []

        fold_rows = []
        fold_eval = []

        # 시간순 LOT 교차검증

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

                    "상태": "학습에 두 클래스 없음 - 평가 제외"
                })

                continue

            aw, ar, aleaf, _, _, _ = (
                prepare_cls_training(
                    a, target, balance
                )
            )

            fm = classification_models(
                len(a),
                aw,
                ar,
                aleaf,
                seed
            )[name]

            fp = make_pipe(fm, features)

            fp.fit(a[features], ay)

            bp = fp.predict_proba(
                b[features]
            )[:, 1]

            cv_y.extend(by.tolist())
            cv_prob.extend(bp.tolist())

            fold_eval.append(
                (info, by, bp)
            )

        threshold = choose_threshold(
            cv_y,
            cv_prob
        )

        cv_p = binary_pred(
            cv_prob,
            threshold
        )

        for info, by, bp in fold_eval:

            bs = cls_scores(

                by,

                binary_pred(bp, threshold),

                bp
            )

            fold_rows.append({

                **info,

                "F1":
                    bs["F1"]
                    if by.sum()
                    else np.nan,

                "Recall":
                    bs["Recall"]
                    if by.sum()
                    else np.nan,

                "상태":
                    "평가 완료"
                    if by.sum()
                    else "NG 없음 (오검출은 통합 평가 반영)"
            })

        fold_tables[name] = (

            pd.DataFrame(
                fold_rows
            ).sort_values("Fold")

            if fold_rows

            else pd.DataFrame()
        )

        oof[name] = (
            cv_y,
            cv_prob,
            threshold
        )

        train_m = cls_scores(

            ytr,

            binary_pred(
                train_prob,
                threshold
            ),

            train_prob
        )

        p = binary_pred(
            prob,
            threshold
        )

        val_m = cls_scores(
            yva, p, prob
        )

        cv_f1 = (

            f1_score(
                cv_y,
                cv_p,
                zero_division=0
            )

            if cv_y and sum(cv_y) > 0

            else np.nan
        )

        cv_recall = (

            recall_score(
                cv_y,
                cv_p,
                zero_division=0
            )

            if cv_y and sum(cv_y) > 0

            else np.nan
        )

        all_y = cv_y + yva.tolist()
        all_p = cv_p.tolist() + p.tolist()

        rows.append({

            "Model": name,

            **val_m,

            "분류 임계값": threshold,

            "Train F1": train_m["F1"],

            "Train Recall": train_m["Recall"],

            "F1 Gap (Train-Val)":
                train_m["F1"] - val_m["F1"],

            "기본 CV F1 (0.5)":

                f1_score(
                    cv_y,
                    binary_pred(cv_prob, 0.5),
                    zero_division=0
                )

                if cv_y and sum(cv_y) > 0

                else np.nan,

            "시간순 CV F1": cv_f1,

            "시간순 CV Recall": cv_recall,

            "통합 검증 F1":

                f1_score(
                    all_y,
                    all_p,
                    zero_division=0
                ),

            "통합 검증 Recall":

                recall_score(
                    all_y,
                    all_p,
                    zero_division=0
                ),

            "CV 평가 Wafer": len(cv_y),

            "_order": order
        })

        fitted[name] = pipe

    # Test는 모델 선정에 사용하지 않음

    table = pd.DataFrame(rows).sort_values(

        [
            "통합 검증 F1",
            "통합 검증 Recall",
            "F1",
            "Average Precision",
            "_order"
        ],

        ascending=[
            False,
            False,
            False,
            False,
            True
        ]

    ).reset_index(drop=True)

    table = table.drop(columns="_order")

    name = table.iloc[0]["Model"]

    model = fitted[name]

    cv_y, cv_prob, threshold = oof[name]

    val_prob = model.predict_proba(
        va[features]
    )[:, 1]

    policy, policy_table = make_policy(
        cv_y,
        cv_prob,
        yva,
        val_prob,
        threshold
    )

    calibration, calibration_info = calibrate_score(
        cv_y,
        cv_prob,
        yva,
        val_prob
    )

    imp = permutation_importance(

        model,

        va[features],

        yva,

        n_repeats=3,

        random_state=seed,

        scoring=lambda m, X, y: f1_score(

            y,

            binary_pred(
                m.predict_proba(X)[:, 1],
                threshold
            ),

            zero_division=0
        )
    )

    # Feature 의존성 검증

    audits = []

    def audit(label, cols, estimator):

        if not cols:
            return

        p = make_pipe(
            estimator,
            cols
        )

        p.fit(
            tr[cols],
            ytr
        )

        a_score = p.predict_proba(
            tr[cols]
        )[:, 1]

        b_score = p.predict_proba(
            va[cols]
        )[:, 1]

        m1 = cls_scores(

            ytr,

            binary_pred(a_score, 0.5),

            a_score
        )

        m2 = cls_scores(

            yva,

            binary_pred(b_score, 0.5),

            b_score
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

            [
                c for c in features
                if c != FLOW_FEATURE
            ],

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

    if any(
        c in features
        for c in PRE_METROLOGY
    ):

        audit(

            "PRE 계측 제외",

            [
                c for c in features
                if c not in PRE_METROLOGY
            ],

            clone(models[name])
        )

    elif pre_available:

        audit(

            "PRE 계측 추가 (진단 전용)",

            features + pre_available,

            clone(models[name])
        )

    folds = fold_tables[name]

    # 최종 Test 평가

    prob = model.predict_proba(
        te[features]
    )[:, 1]

    p = binary_pred(
        prob,
        threshold
    )

    return {

        "name": name,

        "model": model,

        "table": table,

        "threshold": threshold,

        "policy": policy,

        "policy_table": policy_table,

        "calibration": calibration,

        "calibration_info": calibration_info,

        "test": cls_scores(yte, p, prob),

        "pred": p,

        "prob": prob,

        "importance": pd.Series(

            imp.importances_mean,

            index=features

        ).sort_values(ascending=False),

        "audit": pd.DataFrame(audits),

        "folds": folds,

        "balance_info": {

            "Train 정상": n_ok,

            "Train NG": n_ng,

            "Train NG 비율(%)":
                100 * n_ng / (n_ok + n_ng),

            "정상:NG 수 비율": raw_ratio,

            "적용 NG/정상 가중치": ratio,

            "RF 최소 leaf": min_leaf,

            "학습 사용 행 수": len(tr)
        }
    }


# ==================================================
# 11. 회귀 모델 설정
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

        "Linear Regression":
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
                l1_ratio=0.5,
                max_iter=5000
            ),

        "RF depth=4":
            RandomForestRegressor(
                max_depth=4,
                **rf_args
            ),

        "RF depth=8":
            RandomForestRegressor(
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
# 12. 회귀 모델 학습 및 검증
# ==================================================

def train_reg(
    tr, va, te, features, target, seed=42
):

    if not features or any(
        c not in NUM + CAT
        for c in features
    ):

        raise ValueError(
            "사용 가능한 Feature만 선택하세요."
        )

    models = regression_models(
        len(tr),
        seed
    )

    fold_data = lot_folds(tr)

    fitted = {}
    rows = []
    fold_tables = {}
    residuals = {}

    for order, (name, model) in enumerate(
        models.items()
    ):

        pipe = make_pipe(
            model,
            features
        )

        pipe.fit(
            tr[features],
            tr[target]
        )

        p = reg_predict(
            pipe,
            va[features],
            target
        )

        train_m = reg_scores(

            tr[target],

            reg_predict(
                pipe,
                tr[features],
                target
            )
        )

        val_m = reg_scores(
            va[target],
            p
        )

        cv_y = []
        cv_p = []
        fold_rows = []

        for k, a, b in fold_data:

            fm = regression_models(
                len(a),
                seed
            )[name]

            fp = make_pipe(
                fm,
                features
            )

            fp.fit(
                a[features],
                a[target]
            )

            bp = reg_predict(
                fp,
                b[features],
                target
            )

            cv_y.extend(
                b[target].tolist()
            )

            cv_p.extend(
                bp.tolist()
            )

            fold_rows.append({

                "Fold": k,

                "Train LOT": a["LOT"].nunique(),

                "Validation LOT": b["LOT"].nunique(),

                **reg_scores(
                    b[target],
                    bp
                )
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

        fold_tables[name] = pd.DataFrame(
            fold_rows
        )

        residuals[name] = np.abs(

            np.asarray(cv_y)
            - np.asarray(cv_p)
        )

    table = pd.DataFrame(rows).sort_values(

        [
            "통합 검증 RMSE",
            "RMSE",
            "_order"
        ]

    ).drop(
        columns="_order"
    ).reset_index(
        drop=True
    )

    name = table.iloc[0]["Model"]

    model = fitted[name]

    p = reg_predict(
        model,
        te[features],
        target
    )

    errors = residuals[name]

    # 시간순 검증 절대오차의 90% 분위수

    q = (

        float(
            np.quantile(errors, 0.90)
        )

        if len(errors) >= 30

        else np.nan
    )

    err_val = np.abs(

        va[target].to_numpy()

        - reg_predict(
            model,
            va[features],
            target
        )
    )

    coverage = (

        float(np.mean(err_val <= q))

        if np.isfinite(q)

        else np.nan
    )

    ng_mask = (
        va[target + "_y"].to_numpy() == 1
    )

    ng_coverage = (

        float(
            np.mean(err_val[ng_mask] <= q)
        )

        if np.isfinite(q) and ng_mask.any()

        else np.nan
    )

    interval_active = bool(

        pd.notna(coverage)

        and coverage >= 0.90

        and pd.notna(ng_coverage)

        and ng_coverage >= 0.80
    )

    imp = permutation_importance(

        model,

        va[features],

        va[target],

        n_repeats=3,

        random_state=seed,

        scoring=lambda m, X, y:
            -mean_absolute_error(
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

        "error_margin": q,

        "interval_active": interval_active,

        "interval_info": {

            "OOF 오차 90% 분위수": q,

            "OOF Wafer": len(errors),

            "Validation 포함률": coverage,

            "Validation NG 포함률": ng_coverage,

            "자동 VM 판정":
                "활성"
                if interval_active
                else "비활성"
        },

        "folds": fold_tables[name],

        "importance": pd.Series(

            imp.importances_mean,

            index=features

        ).sort_values(ascending=False)
    }


# ==================================================
# 13. Labeling SPEC 설정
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

        [
            t + "_y"
            for t in TARGETS
        ]

    ].max(axis=1)

    return d


# ==================================================
# 14. Cpk / Ppk 계산
# ==================================================

def spec_table(train, specs):

    rows = []

    for c in NUM + TARGETS:

        v = train[c]

        lo, hi = specs.get(
            c,
            (None, None)
        )

        rows.append({

            "Feature": c,

            "Train mean": v.mean(),

            "Train 3σ LCL":
                v.mean() - 3 * v.std(),

            "Train 3σ UCL":
                v.mean() + 3 * v.std(),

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

        g = df.groupby("LOT")[c].agg(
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

        valid = not (

            pd.notna(lo)

            and pd.notna(hi)

            and lo >= hi
        )

        distances = (

            (
                []
                if pd.isna(lo)
                else [x.mean() - lo]
            )

            +

            (
                []
                if pd.isna(hi)
                else [hi - x.mean()]
            )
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
# 15. 입력 데이터 신뢰도 검사
# ==================================================

def clean_inputs(X, features):

    X = X.reindex(
        columns=features
    ).copy()

    for c in features:

        if c in NUM:

            X[c] = pd.to_numeric(

                X[c],

                errors="coerce"

            ).replace(

                [np.inf, -np.inf],

                np.nan
            )

        else:

            X[c] = X[c].astype(
                object
            ).where(
                X[c].notna(),
                np.nan
            )

    return X


def range_reasons(X, guard):

    reasons = [
        [] for _ in range(len(X))
    ]

    for c, (lo, hi) in guard["ranges"].items():

        for i, x in enumerate(X[c]):

            if pd.isna(x):

                reasons[i].append(
                    c + " 누락/비정상"
                )

            elif x < lo or x > hi:

                reasons[i].append(
                    c + " Train 범위 이탈"
                )

    for c, known in guard["categories"].items():

        for i, x in enumerate(X[c]):

            if pd.isna(x) or x not in known:

                reasons[i].append(
                    c + " 누락/미학습 범주"
                )

    return reasons


def fit_input_guard(tr, va, features):

    X = clean_inputs(
        tr,
        features
    )

    pre = make_pipe(

        LinearRegression(),

        features

    ).named_steps["preprocess"]

    z = pre.fit_transform(X)

    k = min(5, len(X) - 1)

    nn = NearestNeighbors(
        n_neighbors=k
    ).fit(z)

    guard = {

        "pre": pre,

        "nn": nn,

        "k": k,

        "ranges": {

            c: (
                X[c].min(),
                X[c].max()
            )

            for c in features

            if c in NUM
        },

        "categories": {

            c: set(X[c].dropna())

            for c in features

            if c in CAT
        }
    }

    V = clean_inputs(
        va,
        features
    )

    good = np.array([

        not r

        for r in range_reasons(
            V,
            guard
        )
    ])

    if good.any():

        dist = nn.kneighbors(

            pre.transform(
                V.loc[good]
            )

        )[0].mean(axis=1)

        source = "범위 내 Validation 거리 99% 분위수"

    else:

        dist = nn.kneighbors(

            z,

            n_neighbors=k + 1

        )[0][:, 1:].mean(axis=1)

        source = "Train 자기 자신 제외 거리 99% 분위수"

    guard.update(

        limit=float(
            np.quantile(dist, 0.99)
        ),

        source=source
    )

    return guard


def guard_inputs(X, guard):

    reasons = range_reasons(
        X,
        guard
    )

    distance = guard["nn"].kneighbors(

        guard["pre"].transform(X)

    )[0].mean(axis=1)

    for i, d in enumerate(distance):

        if d > guard["limit"] + 1e-12:

            reasons[i].append(
                "미학습에 가까운 변수 조합"
            )

    return pd.DataFrame({

        "Input_Status": [

            "REVIEW" if r else "NORMAL"

            for r in reasons
        ],

        "Input_Reason": [

            " / ".join(r)

            for r in reasons
        ],

        "OOD_Distance": distance,

        "OOD_Limit": guard["limit"]

    }, index=X.index)


# ==================================================
# 16. VM 예측 범위에 따른 판정
# ==================================================

def vm_policy(pred, margin, spec, active, target):

    lo, hi = spec

    lower = pred - margin

    upper = pred + margin

    if target == "Particle":

        lower = np.maximum(lower, 0)

    below = (

        upper < lo

        if lo is not None

        else np.zeros(
            len(pred),
            dtype=bool
        )
    )

    inside_low = (

        lower >= lo

        if lo is not None

        else np.ones(
            len(pred),
            dtype=bool
        )
    )

    status = np.where(

        below | (lower > hi),

        "HOLD",

        np.where(

            inside_low & (upper <= hi),

            "PASS",

            "REVIEW"
        )
    )

    if not active or not np.isfinite(margin):

        status = np.full(

            len(pred),

            "REVIEW",

            dtype=object
        )

    return lower, upper, status


# ==================================================
# 17. 분류 + 회귀 + 입력 검사 통합 예측
# ==================================================

def predict_all(
    X, features, specs, classifiers, regressors, guard
):

    X = clean_inputs(
        X,
        features
    )

    result = guard_inputs(
        X,
        guard
    )

    for t in TARGETS:

        c = classifiers[t]
        r = regressors[t]

        score = c["model"].predict_proba(
            X
        )[:, 1]

        pred = reg_predict(
            r["model"],
            X,
            t
        )

        result[t + "_prob"] = score

        result[t + "_Calibrated"] = (

            c["calibration"].predict_proba(
                score_logit(score)
            )[:, 1]

            if c["calibration"] is not None

            else np.nan
        )

        result[t + "_Class"] = binary_pred(

            score,

            c["threshold"]
        )

        result[t + "_VM"] = pred

        result[t + "_VM_NG"] = is_ng(

            pred,

            specs[t]
        )

        cs = score_status(

            score,

            c["policy"]
        )

        low, high, vs = vm_policy(

            pred,

            r["error_margin"],

            specs[t],

            r["interval_active"],

            t
        )

        result[t + "_ClassStatus"] = cs

        result[t + "_VM_Lower"] = low

        result[t + "_VM_Upper"] = high

        result[t + "_VMStatus"] = vs

        # 분류와 회귀 모두 PASS이면 PASS
        # HOLD 판단이 있고 반대 PASS가 없으면 HOLD
        # 나머지는 REVIEW

        result[t + "_Status"] = np.where(

            (cs == "PASS") & (vs == "PASS"),

            "PASS",

            np.where(

                (
                    (cs == "HOLD")
                    & (vs != "PASS")
                )

                |

                (
                    (vs == "HOLD")
                    & (cs != "PASS")
                ),

                "HOLD",

                "REVIEW"
            )
        )

    flags = [

        t + s

        for t in TARGETS

        for s in [
            "_Class",
            "_VM_NG"
        ]
    ]

    result["Binary_Interlock"] = np.where(

        result[flags].max(axis=1) == 1,

        "HOLD",

        "PASS"
    )

    states = result[

        [
            t + "_Status"
            for t in TARGETS
        ]
    ]

    result["Interlock"] = np.where(

        result["Input_Status"] == "REVIEW",

        "REVIEW",

        np.where(

            (states == "HOLD").any(axis=1),

            "HOLD",

            np.where(

                (states == "PASS").all(axis=1),

                "PASS",

                "REVIEW"
            )
        )
    )

    result["Reason"] = [

        (
            "입력: " + row["Input_Reason"] + " | "

            if row["Input_Reason"]

            else ""
        )

        +

        " | ".join(

            f'{t}: Class {row[t + "_ClassStatus"]}, '
            f'VM {row[t + "_VMStatus"]}'

            for t in TARGETS
        )

        for _, row in result.iterrows()
    ]

    return result


# ==================================================
# 18. FDC 센서 관리 기준 및 이상 감시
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

        status = (

            "MISSING"

            if pd.isna(x)

            else (

                "CHECK"

                if x < lo or x > hi

                else "NORMAL"
            )
        )

        rows.append({

            "Sensor": v,

            "Value": x,

            "LCL": lo,

            "UCL": hi,

            "Status": status
        })

    return pd.DataFrame(rows)
