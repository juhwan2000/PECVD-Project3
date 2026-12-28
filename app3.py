# -*- coding: utf-8 -*-

import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from project3_service import (
    TARGETS,
    CAT,
    NUM,
    POST,
    PRE_METROLOGY,
    load_data,
    split_lots,
    default_specs,
    label_data,
    train_cls,
    train_reg,
    spec_table,
    calc_cpk,
    predict_all,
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


def show_plot(fig):

    st.pyplot(fig)
    plt.close(fig)


st.title("PECVD Virtual Metrology & FDC")


# ==================================================
# 2. CSV 데이터 불러오기
# ==================================================

file = st.sidebar.file_uploader(
    "CSV 업로드",
    type=["csv"]
)

if file is not None:

    raw = pd.read_csv(file)

elif os.path.exists("data/semi_process_data2.csv"):

    raw = pd.read_csv("data/semi_process_data2.csv")

elif os.path.exists("semi_process_data2.csv"):

    raw = pd.read_csv("semi_process_data2.csv")

else:

    st.info("semi_process_data2.csv 파일을 업로드하세요.")

    st.stop()


try:

    df = load_data(raw)

except ValueError as e:

    st.error(str(e))
    st.stop()


train, val, test = split_lots(df)

if min(len(train), len(val), len(test)) == 0:

    st.error("시간순 분할에 충분한 LOT가 필요합니다.")
    st.stop()


# ==================================================
# 3. Labeling SPEC 설정
# ==================================================

st.sidebar.header("Labeling SPEC")

spec_mode = st.sidebar.radio(
    "기준",
    ["Train 3σ (임시)", "직접 입력"]
)

defaults = default_specs(train)

particle_u = defaults["Particle"][1]

if spec_mode == "직접 입력":

    thk_l = st.sidebar.number_input(
        "Depo LSL (Å)",
        value=3800.0
    )

    thk_u = st.sidebar.number_input(
        "Depo USL (Å)",
        value=4200.0
    )

    particle_u = st.sidebar.number_input(
        "Particle USL",
        min_value=0.0,
        value=round(particle_u, 2)
    )

else:

    thk_l, thk_u = defaults["Depo_THK"]


if thk_l >= thk_u:

    st.error("Depo LSL은 USL보다 작아야 합니다.")

    st.stop()


specs = {

    "Depo_THK": (thk_l, thk_u),

    "Particle": (None, particle_u)
}


df, train, val, test = [

    label_data(d, specs)

    for d in [df, train, val, test]

]


# ==================================================
# 4. 머신러닝 입력 Feature 설정
# ==================================================

# POST 계측값, LOT, WF, Time 및 Target은 입력에서 제외
# Train 데이터에서 값이 일정한 컬럼도 제외

available = [

    c for c in NUM + CAT

    if train[c].nunique() > 1

]


feature_mode = st.sidebar.radio(

    "학습 입력 범위",

    [
        "PRE 계측 제외 (보수적)",
        "PRE 계측 포함 (비교)"
    ]

)


allowed = [

    c for c in available

    if feature_mode == "PRE 계측 포함 (비교)"
    or c not in PRE_METROLOGY

]


features = st.sidebar.multiselect(

    "학습 Feature",

    allowed,

    default=allowed,

    key="features_" + feature_mode

)


st.sidebar.caption(
    "PRE PC와 PRE THK AVG는 공정 전 측정값입니다. "
    "포함 및 제외 결과를 비교하여 계측 변수 의존성을 검증합니다."
)


if not features:

    st.error("Feature를 하나 이상 선택하세요.")

    st.stop()


# ==================================================
# 5. Class Weight 설정
# ==================================================

balance = st.sidebar.radio(

    "분류 불균형 처리",

    [
        "Class Weight (균형)",
        "Class Weight (완화)"
    ]

)


st.sidebar.caption(

    "균형: Train 정상/불량 수 비율 적용. "
    "완화: 비율의 제곱근 적용, 상한 10. "
    "모든 Train 데이터를 학습에 사용합니다. "
    "KNN에는 클래스 가중치가 적용되지 않습니다."

)


# ==================================================
# 6. 분석 메뉴 구성
# ==================================================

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


target = st.sidebar.selectbox(

    "분석 Target",

    TARGETS

)


def get_cls(t):

    return train_cls(
        train,
        val,
        test,
        features,
        t,
        balance
    )


def get_reg(t):

    return train_reg(
        train,
        val,
        test,
        features,
        t
    )


# ==================================================
# 7. 데이터 검색
# ==================================================

if page == "데이터 검색":

    a, b, c, d = st.columns(4)

    a.metric("Wafer", len(df))

    b.metric(
        "LOT",
        df["LOT"].nunique()
    )

    c.metric(
        "종합 불량",
        int(df["Total_y"].sum())
    )

    d.metric(
        "종합 불량률",
        f'{100 * df["Total_y"].mean():.2f}%'
    )

    st.caption(
        f"원본 {len(raw)}행 / "
        f"제외 {len(raw)-len(df)}행 / "
        f"음수 Particle 차이 "
        f"{(df['Particle_raw'] < 0).sum()}건"
    )

    dup = int(
        df.duplicated(
            ["LOT", "WF"],
            keep=False
        ).sum()
    )

    st.caption(
        f"LOT + WF 중복 키: {dup}행 "
        "(중복 원인 확인용, 자동 삭제하지 않음)"
    )

    st.dataframe(

        pd.DataFrame([

            {
                "구분": n,

                "Wafer": len(x),

                "LOT": x["LOT"].nunique(),

                "Depo NG": x["Depo_THK_y"].sum(),

                "Depo NG 비율(%)":
                    100 * x["Depo_THK_y"].mean(),

                "Particle NG": x["Particle_y"].sum(),

                "Particle NG 비율(%)":
                    100 * x["Particle_y"].mean(),

                "시작": x["Time"].min(),

                "종료": x["Time"].max()
            }

            for n, x in [
                ("Train", train),
                ("Validation", val),
                ("Test", test)
            ]

        ]),

        use_container_width=True

    )

    q = st.text_input("LOT 검색")

    out = df[
        df["LOT"].astype(str).str.contains(
            q,
            case=False,
            regex=False
        )
    ]

    for col in CAT:

        selected = st.multiselect(
            col,
            sorted(df[col].dropna().unique())
        )

        if selected:

            out = out[out[col].isin(selected)]

    state = st.selectbox(
        "종합 판정",
        ["전체", "양품", "불량"]
    )

    if state != "전체":

        out = out[
            out["Total_y"] == int(state == "불량")
        ]

    st.dataframe(
        out,
        use_container_width=True
    )

    st.download_button(

        "검색 결과 CSV",

        out.to_csv(index=False).encode("utf-8-sig"),

        "filtered.csv"

    )


# ==================================================
# 8. Histogram
# ==================================================

elif page == "Histogram":

    col = st.selectbox(
        "Variable",
        NUM + POST + TARGETS
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    bins = st.slider(
        "Bins",
        10,
        100,
        40
    )

    ax.hist(

        df[col].dropna(),

        bins=bins,

        color="#397ECB",

        alpha=0.8

    )

    if col in specs:

        for x in specs[col]:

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

    show_plot(fig)

    st.dataframe(
        df[col].describe().to_frame("Value")
    )

    group = st.selectbox(
        "그룹 비교",
        CAT
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.boxplot(
        data=df,
        x=group,
        y=col,
        ax=ax
    )

    show_plot(fig)


# ==================================================
# 9. Line Chart
# ==================================================

elif page == "Line Chart":

    col = st.selectbox(
        "Variable",
        NUM + POST + TARGETS
    )

    group = st.selectbox(
        "표시 단위",
        ["Wafer", "Lot 평균"]
    )

    if group == "Wafer":

        xy = df[["Time", col]].copy()

    else:

        xy = df.groupby("LOT").agg(

            Time=("Time", "min"),

            value=(col, "mean")

        ).rename(

            columns={"value": col}

        ).sort_values("Time")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        xy["Time"],
        xy[col],
        linewidth=0.8
    )

    if col in specs:

        for x in specs[col]:

            if x is not None:

                ax.axhline(
                    x,
                    color="red",
                    linestyle="--"
                )

    ax.axvline(

        val["Time"].min(),

        color="orange",

        linestyle=":",

        label="Validation"

    )

    ax.axvline(

        test["Time"].min(),

        color="purple",

        linestyle=":",

        label="Test"

    )

    ax.set_ylabel(col)

    ax.legend()

    fig.autofmt_xdate()

    show_plot(fig)


# ==================================================
# 10. 상관관계 분석
# ==================================================

elif page == "상관관계":

    st.caption(
        "Feature 분석에는 Train 데이터만 사용합니다."
    )

    cols = [
        c for c in available if c in NUM
    ] + TARGETS

    corr = train[cols].corr()

    fig, ax = plt.subplots(figsize=(13, 9))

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

    show_plot(fig)

    st.bar_chart(

        corr.loc[
            [c for c in cols if c not in TARGETS],
            target
        ].sort_values()

    )

    for c in CAT:

        st.dataframe(
            train.groupby(c)[target].agg(
                ["count", "mean", "std"]
            )
        )

    st.caption(
        "상관계수는 인과관계를 보장하지 않습니다."
    )


# ==================================================
# 11. SPEC / Cpk
# ==================================================

elif page == "SPEC / Cpk":

    st.caption(
        "3σ는 통계적 참고 경계이며 제품 SPEC과 다릅니다. "
        "Feature별 실제 LSL/USL을 입력하세요."
    )

    edited = st.data_editor(

        spec_table(train, specs),

        disabled=[
            "Feature",
            "Train mean",
            "Train 3σ LCL",
            "Train 3σ UCL"
        ],

        use_container_width=True

    )

    st.dataframe(

        calc_cpk(df, edited),

        use_container_width=True

    )

    st.caption(

        "LOT 내 pooled σ를 Cpk, 전체 σ를 Ppk에 사용합니다. "
        "혼합 레시피 및 불안정한 공정의 결과는 참고용입니다. "
        "σ=0이면 계산하지 않습니다. "
        "이 표의 SPEC 수정은 Cpk에만 적용됩니다."

    )


# ==================================================
# 12. 분류 모델
# ==================================================

elif page == "분류 모델":

    st.caption(

        "Train 내부 LOT 시간순 검증 + Validation "
        "→ 통합 F1 모델 선정 → Test 최종 평가"

    )

    try:

        with st.spinner("분류 모델 학습 중..."):

            r = get_cls(target)

        st.subheader("Train 불량 비율 및 모델 설정")

        st.dataframe(

            pd.DataFrame([r["balance_info"]]),

            use_container_width=True

        )

        st.subheader("시간순 교차검증 및 Validation 모델 비교")

        st.dataframe(
            r["table"],
            use_container_width=True
        )

        st.success(
            "선정 모델: " + r["name"]
        )

        st.caption(

            "Accuracy, Precision, Recall, F1, Average Precision은 "
            "Validation 성능입니다. "
            "Train F1과 Validation F1의 차이를 통해 "
            "과적합 가능성과 기간별 불량 패턴 차이를 검토합니다. "
            "통합 검증 F1으로 최종 모델을 선정합니다."

        )

        st.bar_chart(

            r["table"].set_index("Model")[

                [
                    "Train F1",
                    "F1",
                    "시간순 CV F1",
                    "통합 검증 F1"
                ]

            ].rename(

                columns={"F1": "Validation F1"}

            )

        )

        # Feature 의존성 분석

        st.subheader(
            "Feature 의존성 검증 (Train / Validation)"
        )

        st.dataframe(
            r["audit"],
            use_container_width=True
        )

        st.caption(

            "Pre-clean 유량만 사용한 경우, 해당 변수 제외 및 "
            "PRE 계측 데이터를 포함 또는 제외한 경우를 비교합니다."

        )

        # 시간순 교차검증 결과

        st.subheader("Train 내부 LOT 시간순 검증")

        if not r["folds"].empty:

            st.dataframe(
                r["folds"],
                use_container_width=True
            )

        else:

            st.info(
                "내부 시간순 검증에 충분한 LOT가 없습니다."
            )

        st.caption(

            "각 Fold에서 전처리와 클래스 가중치를 다시 학습합니다. "
            "Labeling SPEC은 개발 기준으로 고정합니다. "
            "학습에 한 클래스만 있는 Fold는 제외하며, "
            "검증에 NG가 없는 기간의 오검출은 통합 평가에 반영합니다."

        )

        best = r["table"].iloc[0]

        if best["F1"] == 1.0:

            st.warning(

                "Validation F1=1.0: 특정 변수에 지나치게 "
                "의존하거나 평가 기간의 불량 유형이 제한적일 수 있습니다. "
                "Train 성능과 시간순 CV 성능을 함께 확인하세요."

            )

        if (
            pd.notna(best["시간순 CV F1"])
            and best["F1"] - best["시간순 CV F1"] >= 0.2
        ):

            st.warning(

                "Validation과 시간순 교차검증 간 F1 차이가 큽니다. "
                "기간별 불량 패턴, Recipe 변화 및 데이터 부족을 "
                "조사할 필요가 있습니다. "
                "(참고 경고 기준: F1 차이 0.2 이상)"

            )

        # 선정 모델 Test 평가

        st.subheader("선정 모델 Test 성능")

        st.dataframe(
            pd.DataFrame([r["test"]], index=["Test"])
        )

        st.caption(

            "Test는 최종 설정 평가용입니다. "
            "Test 결과를 반복적으로 사용하여 설정을 선정하지 마세요. "
            "최종 모델은 신규 LOT에서 별도로 검증해야 합니다."

        )

        # Confusion Matrix

        fig, ax = plt.subplots(figsize=(5, 3))

        sns.heatmap(

            confusion_matrix(
                test[target + "_y"],
                r["pred"],
                labels=[0, 1]
            ),

            annot=True,

            fmt="d",

            cmap="Blues",

            ax=ax,

            xticklabels=["OK", "NG"],

            yticklabels=["OK", "NG"]

        )

        ax.set(
            xlabel="Predicted",
            ylabel="Actual"
        )

        show_plot(fig)

        # Feature Importance

        st.subheader(
            "Feature Importance (Validation, F1 감소량)"
        )

        st.bar_chart(r["importance"])

        st.caption(

            "Accuracy만 높아도 불량을 놓칠 수 있으므로 "
            "Recall과 F1을 함께 확인하세요."

        )

    except ValueError as e:

        st.error(str(e))


# ==================================================
# 13. 회귀 모델
# ==================================================

elif page == "회귀 모델":

    with st.spinner("회귀 모델 학습 중..."):

        r = get_reg(target)

    st.dataframe(

        r["table"],

        use_container_width=True

    )

    st.success(
        "선정 모델: " + r["name"]
    )

    st.caption(

        "MAE, RMSE, R²는 Validation 성능입니다. "
        "Train 내부 LOT 시간순 검증과 별도 Validation의 "
        "예측을 통합한 RMSE가 가장 작은 모델을 선정합니다."

    )

    # 과적합 및 검증 기간별 오차 비교

    st.bar_chart(

        r["table"].set_index("Model")[

            [
                "Train RMSE",
                "RMSE",
                "시간순 CV RMSE",
                "통합 검증 RMSE"
            ]

        ].rename(

            columns={"RMSE": "Validation RMSE"}

        )

    )

    st.subheader("Train 내부 LOT 시간순 검증")

    if not r["folds"].empty:

        st.dataframe(
            r["folds"],
            use_container_width=True
        )

    else:

        st.info(
            "내부 검증에 충분한 LOT가 없습니다."
        )

    st.caption(

        "RMSE Gap이 큰 경우 과적합 또는 "
        "시기별 공정 분포 차이를 조사합니다."

    )

    best = r["table"].iloc[0]

    if (
        pd.notna(best["시간순 CV RMSE"])
        and best["시간순 CV RMSE"] > 1.5 * best["RMSE"]
    ):

        st.warning(

            "시간순 교차검증 RMSE가 Validation의 1.5배보다 큽니다. "
            "평가 기간별 품질 분포 및 불량 유형 차이를 확인하세요. "
            "(참고 경고 기준)"

        )

    st.subheader("선정 모델 Test 성능")

    st.dataframe(
        pd.DataFrame([r["test"]], index=["Test"])
    )

    a, b = st.columns(2)

    # Actual vs Predicted

    with a:

        fig, ax = plt.subplots()

        y = test[target]
        p = r["pred"]

        ax.scatter(
            y,
            p,
            s=10,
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
            ylabel="Predicted"
        )

        show_plot(fig)

    # Residual Plot

    with b:

        fig, ax = plt.subplots()

        ax.scatter(

            r["pred"],

            test[target] - r["pred"],

            s=10,

            alpha=0.5

        )

        ax.axhline(
            0,
            color="red",
            linestyle="--"
        )

        ax.set(
            xlabel="Predicted",
            ylabel="Residual"
        )

        show_plot(fig)

    st.subheader(
        "Feature Importance (Validation, MAE 증가량)"
    )

    st.bar_chart(r["importance"])


# ==================================================
# 14. 통합 예측 모델 준비
# ==================================================

if page in [
    "유 / 불 확인",
    "Target 예측",
    "실시간 FDC"
]:

    try:

        with st.spinner("분류 및 회귀 모델 준비 중..."):

            classifiers = {
                t: get_cls(t) for t in TARGETS
            }

            regressors = {
                t: get_reg(t) for t in TARGETS
            }

    except ValueError as e:

        st.error(str(e))
        st.stop()


# ==================================================
# 15. 유 / 불 확인
# ==================================================

if page == "유 / 불 확인":

    result = pd.concat(

        [

            test[
                ["LOT", "WF", "Time"]
                + TARGETS
                + ["Total_y"]
            ],

            predict_all(
                test,
                features,
                specs,
                classifiers,
                regressors
            )

        ],

        axis=1

    )

    actual = result["Total_y"]

    pred = (
        result["Interlock"] == "HOLD"
    ).astype(int)

    st.metric(
        "Test HOLD",
        int(pred.sum())
    )

    st.dataframe(

        pd.DataFrame([{

            "Accuracy":
                accuracy_score(actual, pred),

            "Precision":
                precision_score(
                    actual, pred, zero_division=0
                ),

            "Recall":
                recall_score(
                    actual, pred, zero_division=0
                ),

            "F1":
                f1_score(
                    actual, pred, zero_division=0
                )

        }])

    )

    choice = st.selectbox(

        "결과",

        [
            "전체",
            "HOLD",
            "PASS",
            "미검출",
            "오검출"
        ]

    )

    if choice in ["HOLD", "PASS"]:

        result = result[
            result["Interlock"] == choice
        ]

    elif choice == "미검출":

        result = result[
            (actual == 1) & (pred == 0)
        ]

    elif choice == "오검출":

        result = result[
            (actual == 0) & (pred == 1)
        ]

    st.dataframe(
        result,
        use_container_width=True
    )

    st.download_button(

        "판정 CSV",

        result.to_csv(index=False).encode("utf-8-sig"),

        "judgment.csv"

    )


# ==================================================
# 16. Target 예측
# ==================================================

elif page == "Target 예측":

    st.caption(

        "공정 완료 직후의 센서 및 공정 전 계측값을 "
        "입력합니다. POST 측정값은 필요하지 않습니다."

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

        submitted = st.form_submit_button("예측")

    if submitted:

        X = pd.DataFrame([inp])

        out = predict_all(

            X,
            features,
            specs,
            classifiers,
            regressors

        ).iloc[0]

        a, b, c = st.columns(3)

        a.metric(

            "예상 증착량 (Å)",

            f'{out["Depo_THK_VM"]:.2f}'

        )

        b.metric(

            "예상 Particle 증가량",

            f'{out["Particle_VM"]:.2f}'

        )

        c.metric(

            "모의 Interlock",

            out["Interlock"]

        )

        st.dataframe(
            out.to_frame("Prediction")
        )

        st.caption(

            "분류 prob는 가중치 학습 모델의 NG 점수이며, "
            "교정된 실제 불량확률은 아닙니다."

        )

        outside = [

            c for c in features

            if c in NUM

            and not train[c].min() <= inp[c] <= train[c].max()

        ]

        if outside:

            st.warning(

                "Train 범위 외 입력: "

                + ", ".join(outside)

                + " / 예측 신뢰도 확인 필요"

            )


# ==================================================
# 17. 실시간 FDC
# ==================================================

elif page == "실시간 FDC":

    st.warning(

        "실제 장비 연결이 아닌 Test Wafer의 시간순 재생입니다. "
        "HOLD는 모의 Interlock입니다."

    )

    replay = pd.concat(

        [

            test[
                ["LOT", "WF", "Time"]
                + NUM
                + TARGETS
                + ["Total_y"]
            ],

            predict_all(
                test,
                features,
                specs,
                classifiers,
                regressors
            )

        ],

        axis=1

    ).reset_index(drop=True)

    monitor_options = [

        c for c in NUM

        if train[c].std() > 0

    ]

    defaults = [

        c for c in [

            "RF reflect Power Max",

            "etch RF reflect power",

            "pre clean chemical flow rate"

        ]

        if c in monitor_options

    ]

    monitor = st.multiselect(

        "FDC 감시 변수",

        monitor_options,

        default=defaults

    )

    limits = sensor_limits(train, monitor)

    # 데이터나 모델 설정이 변경되면 FDC 상태 초기화

    replay_key = (

        tuple(features),

        balance,

        tuple(specs.items()),

        int(
            pd.util.hash_pandas_object(
                replay,
                index=False
            ).sum()
        )

    )

    if st.session_state.get("fdc_replay_key") != replay_key:

        st.session_state.fdc_replay_key = replay_key
        st.session_state.fdc_pos = 0
        st.session_state.fdc_play = False
        st.session_state.fdc_hold_pos = None

    @st.fragment(run_every=1)
    def fdc():

        # FDC 제어 버튼

        a, b, c, d = st.columns(4)

        if a.button("재생 / 재개"):

            # HOLD 확인 후 재개 시 다음 Wafer로 이동

            if (
                st.session_state.fdc_hold_pos
                == st.session_state.fdc_pos
            ):

                st.session_state.fdc_pos = min(

                    st.session_state.fdc_pos + 1,

                    len(replay) - 1

                )

                st.session_state.fdc_hold_pos = None

            st.session_state.fdc_play = True

        if b.button("일시정지"):

            st.session_state.fdc_play = False

        if c.button("다음 Wafer"):

            st.session_state.fdc_pos = min(

                st.session_state.fdc_pos + 1,

                len(replay) - 1

            )

            st.session_state.fdc_play = False
            st.session_state.fdc_hold_pos = None

        if d.button("초기화"):

            st.session_state.fdc_pos = 0
            st.session_state.fdc_play = False
            st.session_state.fdc_hold_pos = None

        i = min(

            st.session_state.fdc_pos,

            len(replay) - 1

        )

        row = replay.iloc[i]

        # 진행률 및 현재 Wafer 정보

        st.progress(
            (i + 1) / len(replay)
        )

        st.write(
            f"진행 Wafer: {i + 1} / {len(replay)}"
        )

        st.write(

            f'LOT {row["LOT"]} | '
            f'WF {row["WF"]} | '
            f'{row["Time"]}'

        )

        a, b, c = st.columns(3)

        a.metric(
            "Interlock",
            row["Interlock"]
        )

        b.metric(

            "VM Thickness (Å)",

            round(row["Depo_THK_VM"], 2)

        )

        c.metric(

            "VM Particle",

            round(row["Particle_VM"], 2)

        )

        # HOLD 발생 시 자동 일시정지

        if row["Interlock"] == "HOLD":

            st.session_state.fdc_play = False

            st.session_state.fdc_hold_pos = i

            st.error(
                "HOLD: 불량 예측 Wafer 감지"
            )

            st.warning(

                "FDC 재생이 자동으로 일시정지되었습니다. "
                "공정 조건과 센서 데이터를 확인한 후 "
                "재생 / 재개 버튼을 눌러주세요."

            )

        else:

            st.session_state.fdc_hold_pos = None

            st.success(
                "PASS: 예측상 정상"
            )

        if i == len(replay) - 1:

            st.session_state.fdc_play = False

        st.write(

            "FDC Monitoring: "

            + (

                "RUNNING"

                if st.session_state.fdc_play

                else "PAUSED"

            )

        )

        # Sensor Monitoring

        st.subheader("Sensor Monitoring")

        st.dataframe(

            sensor_status(row, limits),

            use_container_width=True

        )

        st.caption(

            "Sensor CHECK는 Train 3σ 이탈 참고 알람이며 "
            "제품 불량이나 장비 이상을 확정하지 않습니다."

        )

        # 최근 Wafer 예측 이력

        history = replay.iloc[

            max(0, i - 49):i + 1

        ]

        st.subheader("Thickness Monitoring")

        st.line_chart(

            history[["Depo_THK_VM"]]

        )

        st.subheader("Particle Monitoring")

        st.line_chart(

            history[["Particle_VM"]]

        )

        st.subheader("FDC 판정 이력")

        st.dataframe(

            history[[
                "LOT",
                "WF",
                "Interlock",
                "Depo_THK_VM",
                "Particle_VM",
                "Total_y"
            ]].tail(10),

            use_container_width=True

        )

        if (
            st.session_state.fdc_play
            and i < len(replay) - 1
        ):

            st.session_state.fdc_pos = i + 1

    fdc()
