# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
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
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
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


# ============================================================
# 0. 기본 설정
# ============================================================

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

PRE = ["PRE PC", "PRE THK AVG"]

FLOW = "pre clean chemical flow rate"

SEED = 42

THRESHOLD = 0.5


# 기존 SPEC 고정
# 최초 Train 3 Sigma로 산출했던 임시 SPEC
# 기존 프로젝트의 불량 판정 기준 유지

THK_LSL = 3300.316154437136
THK_USL = 4663.433178896197
PARTICLE_USL = 445.881129063231


# ============================================================
# 1. 데이터 전처리
# ============================================================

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

    # 범주형 데이터 정리
    for c in CAT:

        d[c] = d[c].map(
            lambda v: str(v).strip()
            if pd.notna(v)
            else np.nan
        ).replace("", np.nan)

    # 수치형 데이터 변환
    for c in ["WF", "TKIN time"] + NUM + POST:

        d[c] = pd.to_numeric(
            d[c],
            errors="coerce"
        ).replace(
            [np.inf, -np.inf],
            np.nan
        )

    # Target 계산에 필요한 필수 계측값 결측 제거
    d = d.dropna(
        subset=KEYS + [
            "PRE THK AVG",
            "PRE PC",
            "POST THK AVG",
            "POST PC"
        ]
    ).copy()

    # LOT / Wafer 중복 확인
    if d.duplicated(["LOT", "WF"]).any():

        raise ValueError(
            "같은 LOT / WF가 중복됩니다. 원본 데이터를 확인하세요."
        )

    # 증착 두께 계산
    d["Depo_THK"] = (
        d["POST THK AVG"]
        - d["PRE THK AVG"]
    )

    # Particle 증가량 계산
    d["Particle_raw"] = (
        d["POST PC"] - d["PRE PC"]
    )

    # 기존 Particle Target 정의 유지
    d["Particle"] = d["Particle_raw"].clip(lower=0)

    # Excel 시간값 변환
    d["Time"] = pd.to_datetime(
        d["TKIN time"],
        unit="D",
        origin="1899-12-30"
    ).dt.round("s")

    # 공정 시간순 정렬
    d = d.sort_values(
        ["Time", "LOT", "WF"]
    ).reset_index(drop=True)

    return d


# ============================================================
# 2. 학습 Feature 선정
# ============================================================

def fixed_features(train):

    # 실제 예측 시점에 사용할 공정 변수만 선택
    # PRE 계측값 및 Chuck Edge temp 제외
    # POST 계측값, LOT, WF, Target, Label은 입력하지 않음

    return [
        c for c in NUM + CAT
        if c not in PRE + ["Chuck Edge temp"]
        and train[c].notna().any()
    ]


# ============================================================
# 3. Train / Validation / Test 분할
# ============================================================

def split_lots(d):

    lots = d.groupby("LOT")["Time"].min().sort_values().index.tolist()

    a = int(len(lots) * 0.6)
    b = int(len(lots) * 0.8)

    return tuple(
        d[d["LOT"].isin(x)].copy()
        for x in (
            lots[:a],
            lots[a:b],
            lots[b:]
        )
    )


# ============================================================
# 4. 시간순 LOT 교차검증
# ============================================================

def lot_folds(tr):

    lots = tr.groupby(
        "LOT"
    )["Time"].min().sort_values().index.tolist()

    if len(lots) < 8:

        raise ValueError(
            "시간순 교차검증에 최소 8개 Train LOT가 필요합니다."
        )

    return [

        (
            k,
            tr[tr["LOT"].isin([lots[i] for i in a])],
            tr[tr["LOT"].isin([lots[i] for i in b])]
        )

        for k, (a, b) in enumerate(
            TimeSeriesSplit(n_splits=3).split(lots),
            1
        )
    ]


# ============================================================
# 5. SPEC 설정
# ============================================================

def default_specs():

    return {
        "Depo_THK": (THK_LSL, THK_USL),
        "Particle": (None, PARTICLE_USL)
    }


def is_ng(values, spec):

    lo, hi = spec

    v = np.asarray(values)

    return (
        (v > hi)
        |
        ((v < lo) if lo is not None else False)
    ).astype(int)


# ============================================================
# 6. Labeling
# ============================================================

def label_data(d, specs):

    d = d.copy()

    lo, hi = specs["Depo_THK"]

    # Thickness 불량 유형 구분
    d["THK_Label"] = np.select(
        [
            d.Depo_THK < lo,
            d.Depo_THK > hi
        ],
        [
            "LOW",
            "HIGH"
        ],
        default="OK"
    )

    # Thickness 정상 / 불량
    d["Depo_THK_y"] = is_ng(
        d.Depo_THK,
        specs["Depo_THK"]
    )

    # Particle 정상 / 불량
    d["Particle_y"] = is_ng(
        d.Particle,
        specs["Particle"]
    )

    d["Particle_Label"] = np.where(
        d.Particle_y.eq(1),
        "NG",
        "OK"
    )

    # 두 Target 중 하나라도 불량이면 최종 NG
    d["Total_y"] = d[
        ["Depo_THK_y", "Particle_y"]
    ].max(axis=1)

    # 불량 원인별 Label
    d["Label"] = np.select(

        [
            d.Depo_THK_y.eq(1) & d.Particle_y.eq(1),
            d.Depo_THK_y.eq(1),
            d.Particle_y.eq(1)
        ],

        [
            "THK " + d.THK_Label + " + Particle",
            "THK " + d.THK_Label,
            "Particle"
        ],

        default="OK"
    )

    return d


def label_summary(parts):

    rows = []

    for n, x in parts:

        rows.append({

            "구분": n,
            "Wafer": len(x),
            "LOT": x.LOT.nunique(),

            "THK LOW": int(
                x.THK_Label.eq("LOW").sum()
            ),

            "THK HIGH": int(
                x.THK_Label.eq("HIGH").sum()
            ),

            "Particle NG": int(x.Particle_y.sum()),

            "Total NG": int(x.Total_y.sum()),

            "NG (%)": 100 * x.Total_y.mean()
        })

    return pd.DataFrame(rows)


def precursor_summary(parts):

    groups = sorted(
        set().union(
            *(set(x.Precursor.dropna()) for _, x in parts)
        )
    )

    rows = []

    for n, x in parts:

        for g in groups:

            a = x[x.Precursor.eq(g)]

            rows.append({

                "구분": n,
                "Precursor": g,
                "Wafer": len(a),

                "THK LOW": int(
                    a.THK_Label.eq("LOW").sum()
                ),

                "THK HIGH": int(
                    a.THK_Label.eq("HIGH").sum()
                ),

                "Particle NG": int(a.Particle_y.sum())
            })

    return pd.DataFrame(rows)


# ============================================================
# 7. 모델 평가 지표
# ============================================================

def cls_scores(y, p, score):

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

        "AP": average_precision_score(y, score)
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


# ============================================================
# 8. 전처리 Pipeline
# ============================================================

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
                    SimpleImputer(strategy="most_frequent")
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

    return np.maximum(p, 0) if t == "Particle" else p


# ============================================================
# 9. 분류 모델 설정
# ============================================================

def cls_models(a, t):

    y = a[t + "_y"]

    ng = int(y.sum())
    ok = int((y == 0).sum())

    if not ng or not ok:

        raise ValueError(
            t + ": 학습에 정상/불량 데이터가 모두 필요합니다."
        )

    # 실제 Train 불량 비율 반영
    # Undersampling 미적용
    ratio = ok / ng

    w = {
        0: 1.0,
        1: ratio
    }

    # 불량 표본 수에 따른 최소 Leaf 설정
    leaf = int(
        np.clip(
            np.ceil(min(ok, ng) * 0.1),
            5,
            30
        )
    )

    rf = dict(

        n_estimators=100,

        min_samples_leaf=leaf,

        min_samples_split=2 * leaf,

        max_features="sqrt",

        max_samples=0.8,

        class_weight=w,

        random_state=SEED,

        n_jobs=2
    )

    models = {

        "Dummy (기준)": DummyClassifier(
            strategy="prior"
        ),

        "Tree (유량만)": DecisionTreeClassifier(

            max_depth=2,
            min_samples_leaf=5,
            class_weight=w,
            random_state=SEED
        ),

        "Decision Tree": DecisionTreeClassifier(

            max_depth=2,
            min_samples_leaf=leaf,
            class_weight=w,
            random_state=SEED
        ),

        "Logistic": LogisticRegression(

            max_iter=2000,
            C=0.1,
            class_weight=w
        ),

        "KNN": KNeighborsClassifier(

            n_neighbors=min(11, len(a))
        ),

        "RF depth=2": RandomForestClassifier(

            max_depth=2,
            **rf
        ),

        "RF depth=4": RandomForestClassifier(

            max_depth=4,
            **rf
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

            learning_rate=0.05,

            min_child_samples=leaf,

            subsample=0.8,

            subsample_freq=1,

            colsample_bytree=0.8,

            reg_alpha=0.1,

            reg_lambda=5,

            class_weight=w,

            verbosity=-1,

            random_state=SEED,

            n_jobs=2
        )

    return models, ratio


def binary(s, threshold):

    return (
        np.asarray(s) >= threshold
    ).astype(int)


# ============================================================
# 10. Precursor별 분류 성능
# ============================================================

def worst_precursor_f1(x, y, p):

    scores = []

    for g in x.Precursor.dropna().unique():

        mask = x.Precursor.eq(g).to_numpy()

        yy = np.asarray(y)[mask]
        pp = np.asarray(p)[mask]

        if yy.sum() > 0:

            scores.append(
                f1_score(
                    yy, pp,
                    zero_division=0
                )
            )

    return min(scores) if scores else np.nan


def group_report(parts, t):

    rows = []

    groups = sorted(
        set().union(
            *(
                set(x.Precursor.dropna())
                for _, x, p in parts
            )
        )
    )

    for name, x, p in parts:

        pred = np.asarray(p)
        y = x[t + "_y"].to_numpy()

        for g in groups:

            mask = x.Precursor.eq(g).to_numpy()

            a = y[mask]
            b = pred[mask]

            ng = int(a.sum())

            tp = int(
                ((a == 1) & (b == 1)).sum()
            )

            fp = int(
                ((a == 0) & (b == 1)).sum()
            )

            rows.append({

                "구분": name,

                "Precursor": g,

                "Wafer": int(mask.sum()),

                "실제 NG": ng,

                "검출": tp,

                "미검출": ng - tp,

                "오검출": fp,

                "Recall": tp / ng if ng else np.nan,

                "F1": f1_score(
                    a, b,
                    zero_division=0
                ) if ng else np.nan
            })

    return pd.DataFrame(rows)


def type_report(parts, t):

    rows = []

    for name, x, p in parts:

        types = (
            ["LOW", "HIGH"]
            if t == "Depo_THK"
            else ["NG"]
        )

        col = (
            "THK_Label"
            if t == "Depo_THK"
            else "Particle_Label"
        )

        for kind in types:

            mask = x[col].eq(kind).to_numpy()

            n = int(mask.sum())

            caught = int(
                np.asarray(p)[mask].sum()
            )

            rows.append({

                "구분": name,

                "불량 유형": kind,

                "실제 NG": n,

                "검출": caught,

                "미검출": n - caught,

                "Recall": caught / n if n else np.nan
            })

    return pd.DataFrame(rows)


# ============================================================
# 11. 분류 모델 학습 및 선정
# ============================================================

def train_cls(tr, va, te, features, t):

    ycol = t + "_y"

    models, ratio = cls_models(tr, t)

    folds = lot_folds(tr)

    usable = [

        (k, a, b)

        for k, a, b in folds

        if a[ycol].nunique() == 2
    ]

    if not usable:

        raise ValueError(
            t + ": 양/불이 모두 있는 CV 학습 구간이 없습니다."
        )

    oof = pd.concat(
        [b for k, a, b in usable]
    )

    if oof[ycol].nunique() != 2:

        raise ValueError(
            t + ": CV 검증에 정상과 불량이 모두 필요합니다."
        )

    rows = []
    kept = {}

    # 유량 변수 의존성 확인용 모델
    if FLOW in features:

        models["RF4 (유량 제외)"] = clone(
            models["RF depth=4"]
        )

    for order, (name, est) in enumerate(models.items()):

        cols = (

            [FLOW]
            if name == "Tree (유량만)"

            else [
                c for c in features
                if c != FLOW
            ]
            if name == "RF4 (유량 제외)"

            else features
        )

        if not cols or not all(
            c in features for c in cols
        ):

            continue

        ss = []
        detail = []

        # 시간순 교차검증
        for k, a, b in usable:

            fm, _ = cls_models(a, t)

            base = (

                "RF depth=4"
                if name == "RF4 (유량 제외)"

                else name
            )

            fp = pipe(
                fm[base],
                cols
            ).fit(
                a[cols],
                a[ycol]
            )

            score = fp.predict_proba(
                b[cols]
            )[:, 1]

            pred = binary(
                score,
                THRESHOLD
            )

            m = cls_scores(
                b[ycol],
                pred,
                score
            )

            unseen = ~b.Precursor.isin(
                a.Precursor.dropna()
            )

            detail.append({

                "Fold": k,

                "학습 Wafer": len(a),

                "검증 Wafer": len(b),

                "실제 NG": int(
                    b[ycol].sum()
                ),

                "미학습 Precursor": int(
                    unseen.sum()
                ),

                "오검출": int(
                    (
                        (b[ycol] == 0)
                        & (pred == 1)
                    ).sum()
                ),

                "미검출": int(
                    (
                        (b[ycol] == 1)
                        & (pred == 0)
                    ).sum()
                ),

                "AP": m["AP"],

                "F1": m["F1"],

                "Recall": m["Recall"]
            })

            ss.extend(score.tolist())

        # 시간순 CV 전체 평가
        cp = binary(
            ss,
            THRESHOLD
        )

        cv = cls_scores(
            oof[ycol],
            cp,
            ss
        )

        # 전체 Train 학습
        fitted = pipe(
            est,
            cols
        ).fit(
            tr[cols],
            tr[ycol]
        )

        # Validation 평가
        vs = fitted.predict_proba(
            va[cols]
        )[:, 1]

        vp = binary(
            vs,
            THRESHOLD
        )

        vm = cls_scores(
            va[ycol],
            vp,
            vs
        )

        rows.append({

            "Model": name,

            "그룹 최저 CV F1": worst_precursor_f1(
                oof,
                oof[ycol],
                cp
            ),

            "CV F1": cv["F1"],

            "CV Recall": cv["Recall"],

            "CV Precision": cv["Precision"],

            "CV AP": cv["AP"],

            "Validation F1": vm["F1"],

            "_order": order
        })

        kept[name] = (

            fitted,
            cols,
            cv,
            cp,
            vm,
            vp,
            pd.DataFrame(detail)
        )

    # 모델 선정
    # 1순위: Precursor별 최저 CV F1
    # 2순위: 전체 CV F1
    # 3순위: CV Recall
    # 4순위: CV AP

    table = pd.DataFrame(rows).sort_values(

        [
            "그룹 최저 CV F1",
            "CV F1",
            "CV Recall",
            "CV AP",
            "_order"
        ],

        ascending=[
            False,
            False,
            False,
            False,
            True
        ]

    ).drop(
        columns="_order"
    ).reset_index(drop=True)

    # Dummy 및 유량 제외 RF는 진단용 모델
    candidates = table[
        ~table.Model.isin([
            "Dummy (기준)",
            "RF4 (유량 제외)"
        ])
    ]

    name = candidates.iloc[0]["Model"]

    model, cols, cv, cp, vm, vp, detail = kept[name]

    # Train 평가
    ts = model.predict_proba(
        tr[cols]
    )[:, 1]

    trainm = cls_scores(
        tr[ycol],
        binary(ts, THRESHOLD),
        ts
    )

    # 선정된 모델에 대해서만 Test 평가
    score = model.predict_proba(
        te[cols]
    )[:, 1]

    pred = binary(
        score,
        THRESHOLD
    )

    tm = cls_scores(
        te[ycol],
        pred,
        score
    )

    parts = [

        ("CV", oof, cp),

        ("Validation", va, vp),

        ("Test", te, pred)
    ]

    # Permutation Importance
    imp = permutation_importance(

        model,

        va[cols],

        va[ycol],

        n_repeats=3,

        random_state=SEED,

        scoring=lambda m, X, y: average_precision_score(
            y,
            m.predict_proba(X)[:, 1]
        ) if len(np.unique(y)) == 2 else 0.0
    )

    return {

        "name": name,

        "model": model,

        "features": cols,

        "threshold": THRESHOLD,

        "ratio": ratio,

        "table": table,

        "val_pred": vp,

        "test": tm,

        "pred": pred,

        "performance": pd.DataFrame([

            {"구분": n, **m}

            for n, m in [

                ("Train", trainm),

                ("CV", cv),

                ("Validation", vm),

                ("Test", tm)
            ]
        ]),

        "folds": detail,

        "skipped": len(folds) - len(usable),

        "groups": group_report(parts, t),

        "types": type_report(parts, t),

        "importance": pd.Series(
            imp.importances_mean,
            index=cols
        ).sort_values(ascending=False)
    }


# ============================================================
# 12. 회귀 모델 설정
# ============================================================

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


# ============================================================
# 13. 회귀 모델 학습 및 선정
# ============================================================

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

        # 시간순 CV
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

            ys.extend(b[t].tolist())

            ps.extend(p.tolist())

            detail.append({

                "Fold": k,

                **reg_scores(
                    b[t],
                    p
                )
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

            cv,

            np.array(ps),

            pd.DataFrame(detail)
        )

    # CV RMSE가 가장 작은 회귀 모델 선정
    table = pd.DataFrame(rows).sort_values(

        ["CV RMSE", "_order"]

    ).drop(

        columns="_order"

    ).reset_index(drop=True)

    name = table.iloc[0]["Model"]

    model, vm, cv, cp, detail = kept[name]

    # 선정 모델의 Test 예측
    pred = reg_predict(
        model,
        te[features],
        t
    )

    # Feature Importance
    imp = permutation_importance(

        model,

        va[features],

        va[t],

        n_repeats=3,

        random_state=SEED,

        scoring=lambda m, X, y: -mean_absolute_error(
            y,
            reg_predict(m, X, t)
        )
    )

    oof = pd.concat(
        [b for k, a, b in folds]
    )

    vp = reg_predict(
        model,
        va[features],
        t
    )

    tm = reg_scores(
        te[t],
        pred
    )

    groups = []

    for n, x, p in [

        ("CV", oof, cp),

        ("Validation", va, vp),

        ("Test", te, pred)
    ]:

        for g in sorted(
            tr.Precursor.dropna().unique()
        ):

            mask = x.Precursor.eq(g).to_numpy()

            if mask.any():

                a = x[t].to_numpy()[mask]

                b = np.asarray(p)[mask]

                groups.append({

                    "구분": n,

                    "Precursor": g,

                    "Wafer": int(mask.sum()),

                    **reg_scores(a, b)
                })

            else:

                groups.append({

                    "구분": n,

                    "Precursor": g,

                    "Wafer": 0,

                    "MAE": np.nan,

                    "RMSE": np.nan,

                    "R2": np.nan
                })

    return {

        "name": name,

        "model": model,

        "features": features,

        "table": table,

        "val": vm,

        "test": tm,

        "pred": pred,

        "folds": detail,

        "groups": pd.DataFrame(groups),

        "performance": pd.DataFrame([

            {"구분": n, **m}

            for n, m in [

                (
                    "Train",

                    reg_scores(
                        tr[t],

                        reg_predict(
                            model,
                            tr[features],
                            t
                        )
                    )
                ),

                ("CV", cv),

                ("Validation", vm),

                ("Test", tm)
            ]
        ]),

        "importance": pd.Series(

            imp.importances_mean,

            index=features

        ).sort_values(ascending=False)
    }


# ============================================================
# 14. SPEC 및 Cpk / Ppk
# ============================================================

def spec_table(tr, specs):

    return pd.DataFrame([

        {

            "Feature": c,

            "Train mean": tr[c].mean(),

            "3σ LCL": (
                tr[c].mean()
                - 3 * tr[c].std()
            ),

            "3σ UCL": (
                tr[c].mean()
                + 3 * tr[c].std()
            ),

            "LSL": specs.get(
                c,
                (None, None)
            )[0],

            "USL": specs.get(
                c,
                (None, None)
            )[1]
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

        dof = (g["count"] - 1).sum()

        within = np.sqrt(

            (
                (g["count"] - 1)
                * g["var"]
            ).sum() / dof

        ) if dof > 0 else np.nan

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

        dist = min(distances) if distances and valid else np.nan

        rows.append({

            "Feature": c,

            "Mean": x.mean(),

            "Within σ": within,

            "Overall σ": overall,

            "Cpk": dist / (
                3 * within
            ) if within > 0 else np.nan,

            "Ppk": dist / (
                3 * overall
            ) if overall > 0 else np.nan
        })

    return pd.DataFrame(rows)


# ============================================================
# 15. 통합 VM / FDC 예측 및 판정
# ============================================================

def predict_all(X, specs, classifiers, regressors):

    result = pd.DataFrame(index=X.index)

    for t in TARGETS:

        c = classifiers[t]

        r = regressors[t]

        # 분류 모델 NG 점수
        score = c["model"].predict_proba(
            X[c["features"]]
        )[:, 1]

        # 회귀 모델 Target 예측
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

    # 분류 NG 또는 회귀 SPEC 이탈 시 HOLD
    flags = [

        t + s

        for t in TARGETS

        for s in [
            "_Class",
            "_VM_NG"
        ]
    ]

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

        return " / ".join(why) if why else "-"

    result["Reason"] = result.apply(
        reason,
        axis=1
    )

    return result


# ============================================================
# 16. FDC 센서 관리한계
# ============================================================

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

            "Status": (

                "MISSING"
                if pd.isna(row[c])

                else (

                    "CHECK"

                    if row[c] < lo or row[c] > hi

                    else "NORMAL"
                )
            )
        }

        for c, (lo, hi) in limits.items()
    ])
