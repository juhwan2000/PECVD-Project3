# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd

import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from project3_service import (
    TARGETS,
    CAT,
    NUM,
    POST,
    load_data,
    fixed_features,
    fold_summary,
    default_specs,
    label_data,
    train_cls,
    train_reg,
    spec_table,
    calc_cpk,
    predict_all,
    predict_oof,
    sensor_limits,
    sensor_status
)


# ==================================================
# 1. Streamlit 기본 설정
# ==================================================

st.set_page_config(
    page_title="PECVD VM & FDC",
    layout="wide"
)

load_data = st.cache_data(load_data)

train_cls = st.cache_resource(
    show_spinner=False
)(train_cls)

train_reg = st.cache_resource(
    show_spinner=False
)(train_reg)


def plot(fig):

    st.pyplot(fig)

    plt.close(fig)


def csv_button(label, d, name):

    st.download_button(
        label,
        d.to_csv(index=False).encode("utf-8-sig"),
        name,
        on_click="ignore"
    )


def metrics(d, keys):

    for col, k in zip(st.columns(len(keys)), keys):

        col.metric(k, f"{d[k]:.3f}")


def cm_plot(y, p, title):

    fig, ax = plt.subplots(figsize=(4.8, 3.4))

    sns.heatmap(
        confusion_matrix(y, p, labels=[0, 1]),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["OK", "NG"],
        yticklabels=["OK", "NG"],
        ax=ax,
        cbar=False
    )

    ax.set(
        xlabel="Predicted",
        ylabel="Actual",
        title=title
    )

    plot(fig)


def importance_plot(imp, label):

    fig, ax = plt.subplots(
        figsize=(9, max(2.4, 0.34 * len(imp) + 1))
    )

    s = imp.sort_values()

    ax.barh(
        s.index,
        s.values,
        color="#367DC0"
    )

    ax.axvline(
        0,
        color="gray",
        linewidth=0.8
    )

    ax.set_xlabel(label)

    fig.tight_layout()

    plot(fig)


st.title("PECVD Virtual Metrology & FDC")


# ==================================================
# 2. 데이터 불러오기
# ==================================================

file = st.sidebar.file_uploader(
    "CSV 업로드",
    type=["csv"]
)

if file is not None:

    raw = pd.read_csv(file)

elif os.path.exists("data/semi_process_data2.csv"):

    raw = pd.read_csv(
        "data/semi_process_data2.csv"
    )

elif os.path.exists("semi_process_data2.csv"):

    raw = pd.read_csv(
        "semi_process_data2.csv"
    )

else:

    st.info(
        "semi_process_data2.csv 파일을 업로드하세요."
    )

    st.stop()


# ==================================================
# 3. 데이터 전처리 및 Train / Test 분리
# ==================================================

try:

    df = load_data(raw)

    specs = default_specs()

    df = label_data(df, specs)

    features = fixed_features(df)

    # LOT 단위 시간순 정렬
    lot_order = df.groupby("LOT")["Time"].min() \
        .sort_values(kind="stable").index

    # Train 80%, Test 20%
    cut = int(len(lot_order) * 0.8)

    if cut < 5 or cut >= len(lot_order):

        raise ValueError(
            "Train 5개 LOT 이상 및 별도 Test LOT가 필요합니다."
        )

    train = df[
        df["LOT"].isin(lot_order[:cut])
    ].copy()

    test = df[
        df["LOT"].isin(lot_order[cut:])
    ].copy()

    # Train과 Test의 처리 시간 중복 방지
    if train["Time"].max() >= test["Time"].min():

        raise ValueError(
            "LOT 시간 구간이 겹칩니다. "
            "시간순 분할 기준을 확인하세요."
        )

except ValueError as e:

    st.error(str(e))

    st.stop()


# ==================================================
# 4. Sidebar
# ==================================================

with st.sidebar.expander(
    "SPEC 설정",
    expanded=False
):

    st.caption("기존 SPEC 고정")

    st.write(
        f"THK: {specs['Depo_THK'][0]:,.2f}"
        f" ~ {specs['Depo_THK'][1]:,.2f} Å"
    )

    st.write(
        f"Particle USL: {specs['Particle'][1]:,.2f}"
    )


page = st.sidebar.radio(
    "분석 메뉴",
    [
        "데이터 검색",
        "Histogram",
        "Line Chart",
        "상관관계",
        "SPEC / Cpk",
        "분류 모델",
        "회귀 모델",
        "유 / 불 확인",
        "Target 예측",
        "실시간 FDC"
    ]
)


if page in [
    "상관관계",
    "분류 모델",
    "회귀 모델"
]:

    target = st.sidebar.selectbox(
        "Target",
        TARGETS
    )

else:

    target = "Depo_THK"


# 모델은 Train 4000장만 사용
def get_cls(t):

    return train_cls(
        train,
        features,
        t
    )


def get_reg(t):

    return train_reg(
        train,
        features,
        t
    )


# ==================================================
# 5. 데이터 검색
# ==================================================

if page == "데이터 검색":

    a, b, c, d = st.columns(4)

    a.metric(
        "Wafer",
        len(df)
    )

    b.metric(
        "LOT",
        df["LOT"].nunique()
    )

    c.metric(
        "불량 Wafer",
        int(df["Total_y"].sum())
    )

    d.metric(
        "불량률",
        f"{100 * df['Total_y'].mean():.2f}%"
    )

    rows = []

    for t in TARGETS:

        rows.append({
            "Target": t,
            "정상": int(
                (df[t + "_y"] == 0).sum()
            ),
            "불량": int(
                df[t + "_y"].sum()
            ),
            "불량률(%)":
                100 * df[t + "_y"].mean()
        })

    st.dataframe(
        pd.DataFrame(rows).round(2),
        hide_index=True,
        width="stretch"
    )

    with st.expander("LOT 5-fold 검증 분포"):

        st.write(
            f"Train {len(train):,}장 / "
            f"Test {len(test):,}장"
        )

        st.dataframe(
            fold_summary(train),
            hide_index=True,
            width="stretch"
        )

    q = st.text_input("LOT 검색")

    out = df[
        df["LOT"].astype(str).str.contains(
            q,
            case=False,
            regex=False
        )
    ]

    wf = st.text_input("Wafer 번호 (선택)")

    if wf.strip():

        n = pd.to_numeric(
            wf,
            errors="coerce"
        )

        out = out[
            out["WF"].eq(n)
        ]

    for c in CAT:

        selection = st.multiselect(
            c,
            sorted(df[c].dropna().unique())
        )

        if selection:

            out = out[
                out[c].isin(selection)
            ]

    state = st.selectbox(
        "실제 판정",
        ["전체", "OK", "NG"]
    )

    if state != "전체":

        out = out[
            out["Total_y"].eq(
                int(state == "NG")
            )
        ]

    st.dataframe(
        out,
        hide_index=True,
        width="stretch"
    )

    csv_button(
        "검색 결과 CSV",
        out,
        "filtered.csv"
    )


# ==================================================
# 6. Histogram
# ==================================================

elif page == "Histogram":

    col = st.selectbox(
        "Variable",
        NUM + POST + TARGETS
    )

    bins = st.slider(
        "Bins",
        10,
        100,
        40
    )

    fig, ax = plt.subplots(
        figsize=(10, 4)
    )

    ax.hist(
        df[col].dropna(),
        bins=bins,
        color="#397ECB"
    )

    for x in specs.get(col, ()):

        if x is not None:

            ax.axvline(
                x,
                color="red",
                linestyle="--"
            )

    ax.set(
        xlabel=col,
        ylabel="Count"
    )

    plot(fig)

    st.dataframe(
        df[col].describe().to_frame("Value")
    )

    group = st.selectbox(
        "그룹 비교",
        CAT
    )

    fig, ax = plt.subplots(
        figsize=(10, 4)
    )

    sns.boxplot(
        data=df,
        x=group,
        y=col,
        ax=ax
    )

    plot(fig)


# ==================================================
# 7. Line Chart
# ==================================================

elif page == "Line Chart":

    col = st.selectbox(
        "Variable",
        NUM + POST + TARGETS
    )

    unit = st.radio(
        "표시 단위",
        ["Wafer", "LOT 평균"],
        horizontal=True
    )

    if unit == "Wafer":

        xy = df[["Time", col]]

    else:

        xy = df.groupby("LOT").agg(
            Time=("Time", "min"),
            Value=(col, "mean")
        ).rename(
            columns={"Value": col}
        ).sort_values("Time")

    fig, ax = plt.subplots(
        figsize=(11, 4)
    )

    ax.plot(
        xy["Time"],
        xy[col],
        linewidth=0.8
    )

    for x in specs.get(col, ()):

        if x is not None:

            ax.axhline(
                x,
                color="red",
                linestyle="--"
            )

    ax.set_ylabel(col)

    fig.autofmt_xdate()

    plot(fig)


# ==================================================
# 8. 상관관계
# ==================================================

elif page == "상관관계":

    st.caption(
        "전체 데이터의 공정 변수와 Target 간 Pearson 상관계수"
    )

    cols = [
        c for c in features
        if c in NUM
    ] + TARGETS

    corr = df[cols].corr()

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        ax=ax
    )

    fig.tight_layout()

    plot(fig)

    st.bar_chart(
        corr.loc[
            [
                c for c in cols
                if c not in TARGETS
            ],
            target
        ].sort_values()
    )

    for c in CAT:

        st.dataframe(
            df.groupby(c)[target].agg(
                ["count", "mean", "std"]
            )
        )

    st.caption(
        "상관관계는 원인과 결과를 증명하지 않습니다."
    )


# ==================================================
# 9. SPEC / Cpk
# ==================================================

elif page == "SPEC / Cpk":

    st.caption(
        "관리한계(3σ)와 제품 SPEC은 다릅니다."
        " LSL / USL을 입력하세요."
    )

    edited = st.data_editor(
        spec_table(df, specs),
        disabled=[
            "Feature",
            "Mean",
            "3σ LCL",
            "3σ UCL"
        ],
        width="stretch"
    )

    st.dataframe(
        calc_cpk(df, edited).round(4),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Cpk는 LOT 내 pooled σ, Ppk는 전체 σ를 사용합니다. "
        "이 표의 SPEC 변경은 Cpk·Ppk에만 적용됩니다."
    )


# ==================================================
# 10. 분류 모델
# ==================================================

elif page == "분류 모델":

    try:

        with st.spinner("분류 모델 학습 중..."):

            r = get_cls(target)

        st.subheader("분류 모델 비교")

        st.caption(
            f"Train {len(train):,}장 · "
            "LOT 단위 5-fold · 임계값 0.50"
        )

        st.dataframe(
            r["table"].round(4),
            hide_index=True,
            width="stretch"
        )

        best = r["table"].iloc[0]

        st.success(
            "선정 모델: " + r["name"]
        )

        st.write(
            f"선정 이유: 전체 OOF F1 "
            f"{best['F1']:.3f}로 가장 높습니다. "
            "동률이면 Recall, Precision 순으로 비교합니다."
        )

        st.subheader("선정 모델 검증 성능")

        metrics(
            r["metrics"],
            ["Accuracy", "Precision", "Recall", "F1"]
        )

        cm_plot(
            train[target + "_y"],
            r["pred"],
            "Train 5-fold OOF"
        )

        st.caption(
            f"평가 Wafer {len(train):,}장 / "
            f"실제 NG {int(train[target + '_y'].sum())}장. "
            "Test는 모델 선정에 사용하지 않습니다."
        )

        st.subheader("핵심 영향 변수")

        importance_plot(
            r["importance"],
            "Fold F1 decrease"
        )

        with st.expander("학습 및 검증 상세"):

            st.write(
                f"Train 가중치 정상:NG = "
                f"1:{r['ratio']:.2f} (KNN 제외)"
            )

            st.write(
                ", ".join(r["features"])
            )

            st.caption(
                "각 Fold는 학습 LOT에서만 전처리, "
                "가중치 및 전구체별 대표 공정 시간을 계산합니다."
            )

            st.dataframe(
                r["folds"].round(4),
                hide_index=True,
                width="stretch"
            )

    except ValueError as e:

        st.error(str(e))


# ==================================================
# 11. 회귀 모델
# ==================================================

elif page == "회귀 모델":

    try:

        with st.spinner("회귀 모델 학습 중..."):

            r = get_reg(target)

        st.subheader("회귀 모델 비교")

        st.caption(
            f"Train {len(train):,}장 · LOT 단위 5-fold"
        )

        st.dataframe(
            r["table"].round(4),
            hide_index=True,
            width="stretch"
        )

        st.success(
            "선정 모델: " + r["name"]
        )

        st.write(
            f"선정 이유: 전체 OOF RMSE "
            f"{r['table'].iloc[0]['RMSE']:.2f}가 가장 작습니다."
        )

        st.subheader("선정 모델 검증 성능")

        metrics(
            r["metrics"],
            ["MAE", "RMSE", "R2"]
        )

        a, b = st.columns(2)

        with a:

            fig, ax = plt.subplots(
                figsize=(5, 4)
            )

            y = train[target]
            p = r["pred"]

            ax.scatter(
                y,
                p,
                s=12,
                alpha=0.5
            )

            lo = min(y.min(), p.min())
            hi = max(y.max(), p.max())

            ax.plot(
                [lo, hi],
                [lo, hi],
                "r--"
            )

            ax.set(
                xlabel="Actual",
                ylabel="Predicted",
                title="Actual vs Predicted"
            )

            plot(fig)

        with b:

            fig, ax = plt.subplots(
                figsize=(5, 4)
            )

            ax.scatter(
                r["pred"],
                train[target] - r["pred"],
                s=12,
                alpha=0.5
            )

            ax.axhline(
                0,
                color="red",
                linestyle="--"
            )

            ax.set(
                xlabel="Predicted",
                ylabel="Residual",
                title="Prediction Error"
            )

            plot(fig)

        st.subheader("핵심 영향 변수")

        importance_plot(
            r["importance"],
            "Fold MAE increase"
        )

        with st.expander("검증 상세"):

            st.dataframe(
                r["folds"].round(4),
                hide_index=True,
                width="stretch"
            )

    except ValueError as e:

        st.error(str(e))


# ==================================================
# 12. 통합 예측용 모델 준비
# ==================================================

if page in ["Target 예측", "실시간 FDC"]:

    try:

        with st.spinner("예측 모델 준비 중..."):

            classifiers = {
                t: get_cls(t)
                for t in TARGETS
            }

            regressors = {
                t: get_reg(t)
                for t in TARGETS
            }

    except ValueError as e:

        st.error(str(e))

        st.stop()


# ==================================================
# 13. 유 / 불 확인
# Test 1000장 최종 평가
# ==================================================

if page == "유 / 불 확인":

    st.subheader(
        f"Test {len(test):,}장 최종 평가"
    )

    mode = st.radio(
        "판정 대상",
        [
            "Depo_THK",
            "Particle",
            "통합 FDC"
        ],
        horizontal=True
    )

    try:

        with st.spinner("선정 모델로 Test 예측 중..."):

            # THK 또는 Particle 개별 분류 성능
            if mode in TARGETS:

                r = get_cls(mode)

                # Test 실제 불량 Label
                y = test[mode + "_y"].astype(int)

                # Train 4000장 학습 모델로
                # Test 1000장 예측
                score = r["model"].predict_proba(
                    test[r["features"]]
                )[:, 1]

                p = pd.Series(
                    (score >= r["threshold"]).astype(int),
                    index=test.index
                )

                result = test[
                    [
                        "LOT",
                        "WF",
                        "Time",
                        mode
                    ]
                ].copy()

                result["실제 판정"] = np.where(
                    y == 1,
                    "NG",
                    "OK"
                )

                result["예측 판정"] = np.where(
                    p == 1,
                    "NG",
                    "OK"
                )

                result["NG 점수"] = score

                st.write(
                    f"선정 모델: **{r['name']}**"
                )

                st.caption(
                    f"Train {len(train):,}장으로 학습 / "
                    f"Test {len(test):,}장에 대한 분류 성능"
                )

            # 분류 + 회귀 통합 Interlock 판정
            else:

                classifiers = {
                    t: get_cls(t)
                    for t in TARGETS
                }

                regressors = {
                    t: get_reg(t)
                    for t in TARGETS
                }

                result = pd.concat(
                    [
                        test[
                            ["LOT", "WF", "Time"]
                            + TARGETS
                            + ["Total_y"]
                        ],

                        predict_all(
                            test,
                            specs,
                            classifiers,
                            regressors
                        )
                    ],
                    axis=1
                )

                y = result["Total_y"]

                p = result["Interlock"].eq(
                    "HOLD"
                ).astype(int)

                result["실제 판정"] = np.where(
                    y == 1,
                    "NG",
                    "OK"
                )

                result["예측 판정"] = result["Interlock"]

                st.caption(
                    "분류 NG 또는 회귀 SPEC 이탈 시 HOLD"
                )

        # Test 성능 평가
        with st.container(border=True):

            metrics(
                {
                    "Accuracy":
                        accuracy_score(y, p),

                    "Precision":
                        precision_score(
                            y, p,
                            zero_division=0
                        ),

                    "Recall":
                        recall_score(
                            y, p,
                            zero_division=0
                        ),

                    "F1":
                        f1_score(
                            y, p,
                            zero_division=0
                        )
                },

                ["Accuracy", "Precision", "Recall", "F1"]
            )

            st.divider()

            st.subheader("Test 혼동행렬")

            cm_plot(
                y,
                p,
                "Independent Test"
            )

        # 실제 불량 및 오류 개수
        a, b, c = st.columns(3)

        a.metric(
            "실제 NG",
            int(y.sum())
        )

        b.metric(
            "불량 미검출",
            int(
                ((y == 1) & (p == 0)).sum()
            )
        )

        c.metric(
            "정상 오검출",
            int(
                ((y == 0) & (p == 1)).sum()
            )
        )

        # THK LOW / HIGH 분포
        if mode == "Depo_THK":

            with st.expander("Train / Test THK 불량 유형"):

                rows = []

                for name, part in [
                    ("Train", train),
                    ("Test", test)
                ]:

                    rows.append({

                        "구분": name,

                        "LOW": int(
                            part["THK_Label"].eq("LOW").sum()
                        ),

                        "HIGH": int(
                            part["THK_Label"].eq("HIGH").sum()
                        )

                    })

                st.dataframe(
                    pd.DataFrame(rows),
                    hide_index=True,
                    width="stretch"
                )

                st.caption(
                    "Test에 포함되지 않은 불량 유형에 대한 "
                    "성능은 확인할 수 없습니다."
                )

        # 예측 결과 검색
        choice = st.selectbox(
            "결과",
            [
                "전체",
                "정상 예측",
                "불량 예측",
                "미검출",
                "오검출"
            ]
        )

        if choice == "정상 예측":

            result = result[p == 0]

        elif choice == "불량 예측":

            result = result[p == 1]

        elif choice == "미검출":

            result = result[
                (y == 1) & (p == 0)
            ]

        elif choice == "오검출":

            result = result[
                (y == 0) & (p == 1)
            ]

        st.dataframe(
            result.round(4),
            hide_index=True,
            width="stretch"
        )

        csv_button(
            "Test 판정 CSV",
            result,
            "test_judgment.csv"
        )

    except ValueError as e:

        st.error(str(e))


# ==================================================
# 14. Target 예측
# ==================================================

elif page == "Target 예측":

    st.caption(
        f"선정 모델을 Train {len(train):,}장으로 "
        "학습하여 신규 조건을 예측합니다."
    )

    inp = {}

    with st.form("manual"):

        cols = st.columns(3)

        for i, c in enumerate(features):

            with cols[i % 3]:

                if c in CAT:

                    inp[c] = st.selectbox(
                        c,
                        train[c].dropna().unique().tolist()
                    )

                else:

                    inp[c] = st.number_input(
                        c,
                        value=float(train[c].median()),
                        format="%.3f"
                    )

        submit = st.form_submit_button("예측")

    if submit:

        out = predict_all(
            pd.DataFrame([inp]),
            specs,
            classifiers,
            regressors
        ).iloc[0]

        a, b, c = st.columns(3)

        a.metric(
            "예상 증착량 (Å)",
            f"{out['Depo_THK_VM']:.2f}"
        )

        b.metric(
            "예상 Particle 증가량",
            f"{out['Particle_VM']:.2f}"
        )

        c.metric(
            "판정",
            out["Interlock"]
        )

        if out["Interlock"] == "HOLD":

            st.error(out["Reason"])

        else:

            st.success("예측상 SPEC 정상")

        rows = []

        for t in TARGETS:

            rows.append({

                "Target": t,

                "분류":
                    "NG" if out[t + "_Class"]
                    else "OK",

                "NG 점수":
                    out[t + "_score"],

                "임계값":
                    classifiers[t]["threshold"],

                "VM":
                    out[t + "_VM"],

                "LSL":
                    specs[t][0],

                "USL":
                    specs[t][1],

                "VM 판정":
                    "NG" if out[t + "_VM_NG"]
                    else "OK"

            })

        st.dataframe(
            pd.DataFrame(rows).round(3),
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "NG 점수는 클래스 가중치 모델의 원점수이며 "
            "보정된 불량 확률이 아닙니다."
        )


# ==================================================
# 15. 실시간 FDC
# ==================================================

elif page == "실시간 FDC":

    st.caption(
        "Train은 LOT 교차검증 예측, "
        "Test는 Train 학습 모델의 예측을 시간순 재생합니다. "
        "실제 설비 제어가 아닌 시뮬레이션입니다."
    )

    # Train 4000장: 교차검증 예측값
    # Test 1000장: 독립 Test 예측값
    history_pred = pd.concat(
        [
            predict_oof(
                train,
                specs,
                classifiers,
                regressors
            ),

            predict_all(
                test,
                specs,
                classifiers,
                regressors
            )
        ]
    ).reindex(df.index)

    # 전체 5000장 재생
    replay = pd.concat(
        [
            df[
                ["LOT", "WF", "Time"]
                + NUM
                + TARGETS
                + ["Total_y"]
            ],

            history_pred
        ],

        axis=1
    )

    replay["Dataset"] = np.where(
        replay.index.isin(test.index),
        "Test",
        "Train OOF"
    )

    replay = replay.reset_index(drop=True)

    options = [
        c for c in NUM
        if df[c].std() > 0
    ]

    monitor = st.multiselect(
        "감시 센서",
        options,

        default=[
            c for c in [
                "RF reflect Power Max",
                "etch RF reflect power",
                "pre clean chemical flow rate"
            ]
            if c in options
        ]
    )

    # 센서 관리 기준은 Train에서 산출
    limits = sensor_limits(
        train,
        monitor
    )

    key = (
        "holdout80_v1",
        tuple(specs.items()),

        int(
            pd.util.hash_pandas_object(
                replay,
                index=False
            ).sum()
        )
    )

    if st.session_state.get("fdc_key") != key:

        st.session_state.fdc_key = key

        st.session_state.fdc_pos = 0

        st.session_state.fdc_play = False

        st.session_state.fdc_hold = None


    @st.fragment(run_every=1)

    def fdc():

        a, b, c, d = st.columns(4)

        # 재생 및 HOLD 이후 재개
        if a.button("재생 / 재개"):

            if (
                st.session_state.fdc_hold
                == st.session_state.fdc_pos
            ):

                st.session_state.fdc_pos = min(
                    st.session_state.fdc_pos + 1,
                    len(replay) - 1
                )

                st.session_state.fdc_hold = None

            st.session_state.fdc_play = True

        if b.button("일시정지"):

            st.session_state.fdc_play = False

        if c.button("다음 Wafer"):

            st.session_state.fdc_pos = min(
                st.session_state.fdc_pos + 1,
                len(replay) - 1
            )

            st.session_state.fdc_play = False

            st.session_state.fdc_hold = None

        if d.button("초기화"):

            st.session_state.fdc_pos = 0

            st.session_state.fdc_play = False

            st.session_state.fdc_hold = None

        i = st.session_state.fdc_pos

        row = replay.iloc[i]

        st.progress(
            (i + 1) / len(replay)
        )

        st.write(
            f"Wafer {i + 1} / {len(replay)}"
            f" | LOT {row['LOT']}"
            f" | WF {row['WF']}"
            f" | {row['Dataset']}"
        )

        a, b, c = st.columns(3)

        a.metric(
            "Interlock",
            row["Interlock"]
        )

        b.metric(
            "예상 THK (Å)",
            f"{row['Depo_THK_VM']:.2f}"
        )

        c.metric(
            "예상 Particle",
            f"{row['Particle_VM']:.2f}"
        )

        # HOLD 발생 시 자동 일시정지
        if row["Interlock"] == "HOLD":

            st.session_state.fdc_play = False

            st.session_state.fdc_hold = i

            st.error(
                "HOLD: " + row["Reason"]
            )

        else:

            st.session_state.fdc_hold = None

            st.success("PASS")

        if i == len(replay) - 1:

            st.session_state.fdc_play = False

        st.write(
            "FDC: "
            + (
                "RUNNING"
                if st.session_state.fdc_play
                else "PAUSED"
            )
        )

        st.subheader("판정 상세")

        rows = []

        for t in TARGETS:

            rows.append({

                "Target": t,

                "분류":
                    "NG" if row[t + "_Class"]
                    else "OK",

                "NG 점수":
                    row[t + "_score"],

                "임계값":
                    classifiers[t]["threshold"],

                "VM":
                    row[t + "_VM"],

                "LSL":
                    specs[t][0],

                "USL":
                    specs[t][1],

                "VM 판정":
                    "NG" if row[t + "_VM_NG"]
                    else "OK"

            })

        st.dataframe(
            pd.DataFrame(rows).round(3),
            hide_index=True,
            width="stretch"
        )

        # Sensor Monitoring
        st.subheader("Sensor Monitoring")

        st.dataframe(
            sensor_status(
                row,
                limits
            ).round(3),

            hide_index=True,

            width="stretch"
        )

        st.caption(
            "Sensor CHECK는 Train 3σ 기준 참고이며 "
            "HOLD 조건과는 별개입니다."
        )

        # 최근 50장 VM 예측 그래프
        history = replay.iloc[
            max(0, i - 49):i + 1
        ]

        a, b = st.columns(2)

        with a:

            st.subheader("Thickness")

            st.line_chart(
                history["Depo_THK_VM"]
            )

        with b:

            st.subheader("Particle")

            st.line_chart(
                history["Particle_VM"]
            )

        # HOLD 발생 이력
        st.subheader("HOLD 발생 이력")

        visited = replay.iloc[:i + 1]

        log = visited.loc[
            visited["Interlock"].eq("HOLD"),

            [
                "LOT",
                "WF",
                "Time",
                "Dataset",
                "Depo_THK_VM",
                "Particle_VM",
                "Interlock",
                "Reason"
            ]
        ]

        st.metric(
            "누적 HOLD",
            len(log)
        )

        st.dataframe(
            log,
            hide_index=True,
            width="stretch"
        )

        csv_button(
            "HOLD 이력 CSV",
            log,
            "hold_log.csv"
        )

        # 재생 상태이며 HOLD가 아니면 다음 Wafer
        if (
            st.session_state.fdc_play
            and i < len(replay) - 1
        ):

            st.session_state.fdc_pos = i + 1

    fdc()
