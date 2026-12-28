# -*- coding: utf-8 -*-
import os
import pandas as pd
import numpy as np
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
    sensor_status,
    fit_input_guard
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

fit_input_guard = st.cache_resource(
    show_spinner=False
)(fit_input_guard)


def show_plot(fig):

    st.pyplot(fig)
    plt.close(fig)


# ==================================================
# 2. REVIEW 상세 원인 분석
# ==================================================

def review_diagnostics(
    row, classifiers, regressors, specs, guard
):

    details = []

    def add(
        item, kind, status,
        value, criterion, reason
    ):

        details.append({

            "항목": item,

            "구분": kind,

            "상태": status,

            "현재값 / 예측값": value,

            "판정 기준": criterion,

            "상세 사유": reason
        })

    def fmt(value, digits=3):

        return (
            "-"
            if pd.isna(value)
            else f"{float(value):,.{digits}f}"
        )

    # 입력 데이터 검사

    if row["Input_Status"] == "REVIEW":

        for col, (lo, hi) in guard["ranges"].items():

            value = row.get(col, np.nan)

            if pd.isna(value) or not lo <= value <= hi:

                add(

                    col,

                    "입력 변수",

                    "REVIEW",

                    fmt(value),

                    f"{fmt(lo)} ~ {fmt(hi)} (Train)",

                    "입력 누락 또는 비정상"

                    if pd.isna(value)

                    else "Train 학습 범위 이탈"
                )

        for col, known in guard["categories"].items():

            value = row.get(
                col,
                np.nan
            )

            if pd.isna(value) or value not in known:

                add(

                    col,

                    "입력 변수",

                    "REVIEW",

                    str(value),

                    ", ".join(
                        map(
                            str,
                            sorted(known, key=str)
                        )
                    ),

                    "입력 누락 또는 미학습 범주"
                )

        if (
            row["OOD_Distance"]
            > row["OOD_Limit"] + 1e-12
        ):

            add(

                "변수 조합",

                "입력 신뢰도",

                "REVIEW",

                fmt(row["OOD_Distance"]),

                "거리 ≤ " + fmt(row["OOD_Limit"]),

                "학습 데이터에서 드문 공정 조건 조합"
            )

        if not details:

            add(

                "입력",

                "입력 신뢰도",

                "REVIEW",

                "-",

                "-",

                row["Input_Reason"]
            )

    else:

        add(

            "입력",

            "입력 신뢰도",

            "NORMAL",

            fmt(row["OOD_Distance"]),

            "거리 ≤ " + fmt(row["OOD_Limit"]),

            "입력 검사 통과"
        )

    # 분류 및 회귀 모델 판정 사유

    for t in TARGETS:

        c = classifiers[t]
        r = regressors[t]

        cs = row[t + "_ClassStatus"]
        vs = row[t + "_VMStatus"]

        score = row[t + "_prob"]
        pred = row[t + "_VM"]

        low = row[t + "_VM_Lower"]
        high = row[t + "_VM_Upper"]

        lo, hi = specs[t]

        p = c["policy"]["PASS"]
        h = c["policy"]["HOLD"]

        gate_reason = c[
            "policy_table"
        ].set_index(
            "판정"
        )["상태"].to_dict()

        pass_text = (

            "비활성 ("
            + gate_reason.get(
                "PASS",
                "검증 기준 미충족"
            )
            + ")"

            if p is None

            else "점수 < " + fmt(p)
        )

        hold_text = (

            "비활성 ("
            + gate_reason.get(
                "HOLD",
                "검증 기준 미충족"
            )
            + ")"

            if h is None

            else "점수 ≥ " + fmt(h)
        )

        if cs == "REVIEW":

            parts = []

            if p is None:

                parts.append(

                    "PASS 기준 비활성: "

                    + gate_reason.get(
                        "PASS",
                        "검증 기준 미충족"
                    )
                )

            else:

                parts.append(
                    "PASS 임계값 미충족"
                )

            if h is None:

                parts.append(

                    "HOLD 기준 비활성: "

                    + gate_reason.get(
                        "HOLD",
                        "검증 기준 미충족"
                    )
                )

            else:

                parts.append(
                    "HOLD 임계값 미충족"
                )

            class_reason = " / ".join(parts)

        else:

            class_reason = (
                cs + " 임계값 충족"
            )

        add(

            t,

            "분류 · " + c["name"],

            cs,

            "NG 원점수 " + fmt(score),

            "PASS: " + pass_text
            + " | HOLD: " + hold_text,

            class_reason
        )

        # 회귀 모델 REVIEW 사유

        if vs == "REVIEW":

            if not r["interval_active"]:

                info = r["interval_info"]

                cov = info[
                    "Validation 포함률"
                ]

                ng_cov = info[
                    "Validation NG 포함률"
                ]

                cov_text = (

                    "-"

                    if pd.isna(cov)

                    else f"{100 * cov:.1f}%"
                )

                ng_text = (

                    "-"

                    if pd.isna(ng_cov)

                    else f"{100 * ng_cov:.1f}%"
                )

                vm_reason = (

                    "자동 VM 판정 비활성 "

                    f"(Validation 포함률 {cov_text}, "

                    f"NG {ng_text}; 목표 90%, 80%)"
                )

            elif pd.isna(low) or pd.isna(high):

                vm_reason = (
                    "예측 오차 범위 확인 불가"
                )

            else:

                vm_reason = (
                    "예측 오차 범위가 SPEC 경계와 겹침"
                )

        else:

            vm_reason = (

                "예측 오차 범위 전체가 SPEC 내부"

                if vs == "PASS"

                else "예측 오차 범위 전체가 SPEC 한쪽 밖"
            )

        spec_text = (

            (
                "LSL " + fmt(lo, 2) + " / "

                if lo is not None

                else ""
            )

            + "USL " + fmt(hi, 2)
        )

        add(

            t,

            "회귀 · " + r["name"],

            vs,

            f"예측 {fmt(pred, 2)} | "

            f"범위 {fmt(low, 2)} ~ {fmt(high, 2)}",

            spec_text,

            vm_reason
        )

        # 분류 및 회귀 판정 충돌 확인

        if {cs, vs} == {"PASS", "HOLD"}:

            add(

                t,

                "모델 간 비교",

                "REVIEW",

                f"분류 {cs} / 회귀 {vs}",

                "PASS/HOLD 판단 일치 여부",

                "분류와 회귀의 판정 충돌"
            )

    return pd.DataFrame(details)


def review_summary(
    row, classifiers, regressors, specs, guard
):

    if row["Interlock"] != "REVIEW":

        return "-"

    detail = review_diagnostics(

        row,

        classifiers,

        regressors,

        specs,

        guard
    )

    alarm = detail[
        detail["상태"].eq("REVIEW")
    ]

    return " | ".join(

        alarm["항목"]

        + " ["

        + alarm["구분"]

        + "]: "

        + alarm["상세 사유"]
    )


# ==================================================
# 3. 데이터 불러오기
# ==================================================

st.title("PECVD Virtual Metrology & FDC")

file = st.sidebar.file_uploader(

    "CSV 업로드",

    type=["csv"]
)

if file is not None:

    raw = pd.read_csv(file)

elif os.path.exists(
    "data/semi_process_data2.csv"
):

    raw = pd.read_csv(
        "data/semi_process_data2.csv"
    )

elif os.path.exists(
    "semi_process_data2.csv"
):

    raw = pd.read_csv(
        "semi_process_data2.csv"
    )

else:

    st.info(
        "semi_process_data2.csv 파일을 업로드하세요."
    )

    st.stop()


try:

    df = load_data(raw)

except ValueError as e:

    st.error(str(e))

    st.stop()


train, val, test = split_lots(df)

if min(
    len(train),
    len(val),
    len(test)
) == 0:

    st.error(
        "시간순 분할에 충분한 Lot이 필요합니다."
    )

    st.stop()


# ==================================================
# 4. SPEC 설정
# ==================================================

st.sidebar.header("Labeling SPEC")

spec_mode = st.sidebar.radio(

    "기준",

    [
        "Train 3σ (임시)",
        "직접 입력"
    ]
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

    st.error(
        "Depo LSL은 USL보다 작아야 합니다."
    )

    st.stop()

specs = {

    "Depo_THK": (
        thk_l,
        thk_u
    ),

    "Particle": (
        None,
        particle_u
    )
}

df, train, val, test = [

    label_data(d, specs)

    for d in [
        df,
        train,
        val,
        test
    ]
]


# ==================================================
# 5. 머신러닝 학습 변수 및 가중치 설정
# ==================================================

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

    if (

        feature_mode == "PRE 계측 포함 (비교)"

        or c not in PRE_METROLOGY
    )
]

features = st.sidebar.multiselect(

    "학습 Feature",

    allowed,

    default=allowed,

    key="features_" + feature_mode
)

st.sidebar.caption(

    "PRE PC와 PRE THK AVG는 공정 전 측정값으로 "

    "직접적인 미래 정보 누수는 아닙니다. "

    "두 입력의 의존성 및 계측 오류 영향을 비교합니다."
)

if not features:

    st.error(
        "Feature를 하나 이상 선택하세요."
    )

    st.stop()

balance = st.sidebar.radio(

    "분류 불균형 처리",

    [
        "Class Weight (균형)",
        "Class Weight (완화)"
    ]
)

st.sidebar.caption(

    "균형 방식은 Train 정상/불량 비율을 "

    "그대로 적용합니다. "

    "완화 방식은 비율의 제곱근을 적용합니다(상한 10). "

    "모든 Train 데이터를 사용하며 "

    "KNN에는 클래스 가중치가 적용되지 않습니다."
)

st.sidebar.caption(

    "자동 판정 개발 목표: 불량 중 PASS 5% 이하, "

    "HOLD 정밀도 90% 이상. "

    "검증 기준 미충족 시 REVIEW 처리합니다. "

    "실제 양산 기준은 아닙니다."
)


# ==================================================
# 6. 분석 메뉴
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

    a.metric(
        "Wafer",
        len(df)
    )

    b.metric(
        "Lot",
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

        f"제외 {len(raw) - len(df)}행 / "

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

                "Lot": x["LOT"].nunique(),

                "Depo NG":
                    x["Depo_THK_y"].sum(),

                "Depo NG 비율(%)":
                    100 * x["Depo_THK_y"].mean(),

                "Particle NG":
                    x["Particle_y"].sum(),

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

        width="stretch"
    )

    q = st.text_input(
        "LOT 검색"
    )

    out = df[

        df["LOT"].astype(
            str
        ).str.contains(

            q,

            case=False,

            regex=False
        )
    ]

    for col in CAT:

        selected = st.multiselect(

            col,

            sorted(
                df[col].dropna().unique()
            )
        )

        if selected:

            out = out[
                out[col].isin(selected)
            ]

    state = st.selectbox(

        "종합 판정",

        [
            "전체",
            "양품",
            "불량"
        ]
    )

    if state != "전체":

        out = out[

            out["Total_y"] == int(
                state == "불량"
            )
        ]

    st.dataframe(

        out,

        width="stretch"
    )

    st.download_button(

        "검색 결과 CSV",

        out.to_csv(
            index=False
        ).encode("utf-8-sig"),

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

    fig, ax = plt.subplots(
        figsize=(10, 4)
    )

    ax.hist(

        df[col].dropna(),

        bins=st.slider(
            "Bins",
            10,
            100,
            40
        ),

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

    fig, ax = plt.subplots(
        figsize=(10, 4)
    )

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

        [
            "Wafer",
            "Lot 평균"
        ]
    )

    if group == "Wafer":

        xy = df[
            ["Time", col]
        ].copy()

    else:

        xy = df.groupby("LOT").agg(

            Time=("Time", "min"),

            value=(col, "mean")

        ).rename(

            columns={"value": col}

        ).sort_values("Time")

    fig, ax = plt.subplots(
        figsize=(12, 4)
    )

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

        "Feature 선정에는 Train 데이터만 사용합니다."
    )

    cols = [

        c for c in available

        if c in NUM

    ] + TARGETS

    corr = train[cols].corr()

    fig, ax = plt.subplots(
        figsize=(13, 9)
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

    show_plot(fig)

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

            train.groupby(c)[target].agg(
                [
                    "count",
                    "mean",
                    "std"
                ]
            )
        )

    st.caption(

        "상관계수는 인과관계를 보장하지 않습니다."
    )


# ==================================================
# 11. SPEC 및 Cpk
# ==================================================

elif page == "SPEC / Cpk":

    st.caption(

        "3σ는 통계적 참고 경계이며 제품 SPEC과 다릅니다. "

        "Feature별 실제 LSL/USL을 입력하세요."
    )

    edited = st.data_editor(

        spec_table(
            train,
            specs
        ),

        disabled=[

            "Feature",

            "Train mean",

            "Train 3σ LCL",

            "Train 3σ UCL"
        ],

        width="stretch"
    )

    st.dataframe(

        calc_cpk(
            df,
            edited
        ),

        width="stretch"
    )

    st.caption(

        "Lot 내 pooled σ를 Cpk, 전체 σ를 Ppk에 사용합니다. "

        "혼합 레시피·불안정 공정의 값은 참고용이며 "

        "σ=0이면 계산하지 않습니다. "

        "이 표의 SPEC 수정은 Cpk에만 적용됩니다."
    )


# ==================================================
# 12. 분류 모델 분석
# ==================================================

elif page == "분류 모델":

    st.caption(

        "Train 내부 LOT 시간순 검증으로 임계값 설정 "

        "→ 통합 F1로 모델 선정 "

        "→ Validation 판정 기준 확인 "

        "→ Test 평가"
    )

    try:

        with st.spinner(
            "분류 모델 학습 중..."
        ):

            r = get_cls(target)

        st.subheader(

            "Train 불량 비율 및 모델 설정"
        )

        st.dataframe(

            pd.DataFrame([
                r["balance_info"]
            ]),

            width="stretch"
        )

        st.subheader(

            "시간순 교차검증 및 Validation 모델 비교"
        )

        st.dataframe(

            r["table"],

            width="stretch"
        )

        st.success(

            "선정 모델: " + r["name"]
        )

        st.caption(

            "Accuracy, Precision, Recall, F1, "

            "Average Precision은 Validation 결과입니다. "

            "Train F1과 Recall은 원본 Train 전체 기준입니다. "

            "통합 검증 F1은 Train 내부 시간순 검증과 "

            "별도 Validation 예측을 합쳐 계산한 값입니다."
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

                columns={
                    "F1": "Validation F1"
                }
            )
        )

        st.subheader(

            "분류 임계값과 자동 판정 기준"
        )

        st.metric(

            "선정 이진 분류 임계값 (NG 원점수)",

            f'{r["threshold"]:.2f}'
        )

        st.caption(

            "0.5를 고정하지 않고 Train 내부 시간순 "

            "예측의 F1을 최대화한 값을 선택합니다. "

            "이 CV F1은 개발 지표이며 독립 Test 성능과 다릅니다."
        )

        st.dataframe(

            r["policy_table"],

            width="stretch"
        )

        st.caption(

            "PASS: NG 원점수 < 하한 / "

            "HOLD: NG 원점수 ≥ 상한 / "

            "나머지 REVIEW. "

            "PASS는 OOF와 Validation 각각 최소 10건 및 "

            "실제 NG 중 PASS 비율 5% 이하, "

            "HOLD는 각각 최소 5건 및 정밀도 90% 이상을 "

            "만족해야 활성화됩니다. "

            "실제 양산 성능을 보장하는 기준은 아닙니다."
        )

        st.subheader(
            "확률 보정 검증"
        )

        st.dataframe(

            pd.DataFrame([
                r["calibration_info"]
            ]),

            width="stretch"
        )

        st.caption(

            "OOF 원점수를 이용한 Sigmoid 보정입니다. "

            "Brier score는 작을수록 좋습니다. "

            "Validation에서 개선되지 않으면 "

            "보정값을 표시하지 않습니다. "

            "실제 판정은 원점수로 진행합니다."
        )

        st.subheader(

            "Feature 의존성 검증 (Train / Validation)"
        )

        st.dataframe(

            r["audit"],

            width="stretch"
        )

        st.caption(

            "Pre-clean 단일 변수, 해당 변수 제외 및 "

            "PRE 계측의 포함/제외 결과를 비교합니다. "

            "이 진단에는 공통 임계값 0.5를 사용합니다. "

            "진단 결과로 Test를 다시 최적화하지 않습니다."
        )

        st.subheader(

            "Train 내부 LOT 시간순 검증"
        )

        if not r["folds"].empty:

            st.dataframe(

                r["folds"],

                width="stretch"
            )

        else:

            st.info(

                "내부 시간순 검증에 충분한 LOT가 없습니다."
            )

        st.caption(

            "각 Fold에서 가중치와 전처리를 새로 학습하고 "

            "임계값은 전체 OOF에서 선택합니다. "

            "Labeling SPEC은 개발 기준으로 고정합니다. "

            "학습에 한 클래스만 있는 Fold는 제외합니다."
        )

        best = r["table"].iloc[0]

        if best["F1"] == 1.0:

            st.warning(

                "Validation F1=1.0: 특정 변수에 의존하거나 "

                "평가 기간의 불량 유형이 제한적일 수 있습니다. "

                "Train 지표 및 시간순 교차검증을 함께 확인하세요."
            )

        if (

            pd.notna(best["시간순 CV F1"])

            and best["F1"] - best["시간순 CV F1"] >= 0.2
        ):

            st.warning(

                "Validation과 시간순 교차검증 간 "

                "성능 차이가 큽니다. "

                "기간별 불량 패턴, Recipe 변화 및 "

                "데이터 부족 여부를 조사하세요."
            )

        st.subheader(
            "선정 모델 Test 성능"
        )

        st.dataframe(

            pd.DataFrame(

                [r["test"]],

                index=["Test"]
            )
        )

        st.caption(

            "Test는 최종 설정 평가용입니다. "

            "변경 설정을 Test로 반복 선택하면 독립성이 떨어집니다. "

            "최종적으로 신규 LOT에서 재검증해야 합니다."
        )

        fig, ax = plt.subplots(
            figsize=(5, 3)
        )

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

        st.subheader(

            "Feature Importance (Validation, F1 감소량)"
        )

        st.bar_chart(
            r["importance"]
        )

        st.caption(

            "정확도만 높아도 불량을 놓칠 수 있으므로 "

            "Recall과 F1을 함께 확인하세요."
        )

    except ValueError as e:

        st.error(str(e))


# ==================================================
# 13. 회귀 모델 분석
# ==================================================

elif page == "회귀 모델":

    with st.spinner(
        "회귀 모델 학습 중..."
    ):

        r = get_reg(target)

    st.dataframe(

        r["table"],

        width="stretch"
    )

    st.success(

        "선정 모델: " + r["name"]
    )

    st.caption(

        "MAE/RMSE/R²는 Validation 결과입니다. "

        "Train 내부 LOT 시간순 검증과 "

        "Validation 예측을 통합한 RMSE가 "

        "가장 작은 모델을 선정합니다."
    )

    st.bar_chart(

        r["table"].set_index("Model")[

            [
                "Train RMSE",
                "RMSE",
                "시간순 CV RMSE",
                "통합 검증 RMSE"
            ]

        ].rename(

            columns={
                "RMSE": "Validation RMSE"
            }
        )
    )

    st.subheader(

        "Train 내부 LOT 시간순 검증"
    )

    if not r["folds"].empty:

        st.dataframe(

            r["folds"],

            width="stretch"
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

            "시간순 교차검증 RMSE가 Validation의 "

            "1.5배보다 큽니다. "

            "기간별 품질 분포 및 불량 유형을 확인하세요."
        )

    st.subheader(
        "VM 예측 오차 범위"
    )

    st.dataframe(

        pd.DataFrame([
            r["interval_info"]
        ]),

        width="stretch"
    )

    st.caption(

        "Train 내부 시간순 예측 절대오차의 "

        "90% 분위수를 VM 예상값 ± 오차로 표시합니다. "

        "개별 Wafer의 통계적 신뢰구간은 아닙니다. "

        "Validation 전체 포함률 90% 또는 "

        "실제 NG 포함률 80%를 충족하지 못하면 "

        "자동 VM 판정을 비활성화합니다."
    )

    st.subheader(

        "선정 모델 Test 성능"
    )

    st.dataframe(

        pd.DataFrame(

            [r["test"]],

            index=["Test"]
        )
    )

    a, b = st.columns(2)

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

        lo = min(
            y.min(),
            p.min()
        )

        hi = max(
            y.max(),
            p.max()
        )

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

    st.bar_chart(

        r["importance"]
    )


# ==================================================
# 14. 통합 예측을 위한 모델 준비
# ==================================================

if page in [

    "유 / 불 확인",

    "Target 예측",

    "실시간 FDC"
]:

    try:

        with st.spinner(

            "분류 및 회귀 모델 준비 중..."
        ):

            classifiers = {

                t: get_cls(t)

                for t in TARGETS
            }

            regressors = {

                t: get_reg(t)

                for t in TARGETS
            }

            guard = fit_input_guard(

                train,

                val,

                features
            )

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

                + NUM

                + CAT

                + TARGETS

                + ["Total_y"]
            ],

            predict_all(

                test,

                features,

                specs,

                classifiers,

                regressors,

                guard
            )
        ],

        axis=1
    )

    actual = result["Total_y"]

    state = result["Interlock"]

    blocked = state.ne("PASS")

    pred = result[
        "Binary_Interlock"
    ].eq("HOLD").astype(int)

    a, b, c, d = st.columns(4)

    a.metric(

        "PASS",

        int(state.eq("PASS").sum())
    )

    b.metric(

        "HOLD",

        int(state.eq("HOLD").sum())
    )

    c.metric(

        "REVIEW",

        int(state.eq("REVIEW").sum())
    )

    d.metric(

        "실제 NG 중 PASS",

        int(

            (
                actual.eq(1)

                & state.eq("PASS")
            ).sum()
        )
    )

    st.subheader(

        "실제 판정 vs 개선된 판정"
    )

    st.dataframe(

        pd.crosstab(

            actual.map({

                0: "OK",

                1: "NG"
            }),

            state

        ).reindex(

            index=["OK", "NG"],

            columns=[
                "PASS",
                "REVIEW",
                "HOLD"
            ],

            fill_value=0
        ),

        width="stretch"
    )

    auto = state.ne("REVIEW")

    auto_ok = (

        (
            state.eq("PASS")

            & actual.eq(0)
        )

        |

        (
            state.eq("HOLD")

            & actual.eq(1)
        )
    )

    st.dataframe(

        pd.DataFrame([{

            "NG 경고·보류율 (HOLD+REVIEW)":

                recall_score(
                    actual,
                    blocked,
                    zero_division=0
                ),

            "정상 경고·보류율":

                float(
                    blocked[actual.eq(0)].mean()
                )

                if actual.eq(0).any()

                else np.nan,

            "자동 판정 비율":

                float(auto.mean()),

            "자동 판정 정확도":

                float(
                    auto_ok[auto].mean()
                )

                if auto.any()

                else np.nan,

            "HOLD 정밀도":

                float(
                    actual[state.eq("HOLD")].mean()
                )

                if state.eq("HOLD").any()

                else np.nan
        }]),

        width="stretch"
    )

    st.caption(

        "PASS는 두 Target 모두 분류와 VM이 "

        "PASS일 때만 허용합니다. "

        "HOLD는 검증된 NG 판단에 반대 PASS가 "

        "없는 경우입니다. "

        "REVIEW는 불량 확정이 아닌 확인 대상이며 "

        "FDC 재생을 중단하지 않습니다. "

        "자동 판정 정확도는 REVIEW를 제외한 값입니다."
    )

    if not state.eq("PASS").any():

        st.warning(

            "검증된 자동 PASS가 없습니다. "

            "높은 F1과 별개로 자동 통과 기준을 "

            "만족하지 못한 상태입니다. "

            "추가 LOT 검증 및 모델 개선이 필요합니다."
        )

    st.subheader(

        "참고: 기존 이진 통합 판정 방식"
    )

    st.dataframe(

        pd.DataFrame([{

            "Accuracy":

                accuracy_score(
                    actual,
                    pred
                ),

            "Precision":

                precision_score(
                    actual,
                    pred,
                    zero_division=0
                ),

            "Recall":

                recall_score(
                    actual,
                    pred,
                    zero_division=0
                ),

            "F1":

                f1_score(
                    actual,
                    pred,
                    zero_division=0
                )
        }])
    )

    st.caption(

        "기존 방식처럼 이진 분류 또는 "

        "VM 점예측이 불량이면 HOLD로 계산합니다."
    )

    choice = st.selectbox(

        "결과",

        [

            "전체",

            "HOLD",

            "REVIEW",

            "PASS",

            "미검출",

            "오검출",

            "정상 경고·보류"
        ]
    )

    if choice in [
        "HOLD",
        "PASS",
        "REVIEW"
    ]:

        result = result[
            state.eq(choice)
        ]

    elif choice == "미검출":

        result = result[

            actual.eq(1)

            & state.eq("PASS")
        ]

    elif choice == "오검출":

        result = result[

            actual.eq(0)

            & state.eq("HOLD")
        ]

    elif choice == "정상 경고·보류":

        result = result[

            actual.eq(0)

            & blocked
        ]

    if choice == "REVIEW":

        st.subheader(

            "REVIEW 발생 Wafer 및 사유"
        )

        result = result.copy()

        result["REVIEW 사유"] = (

            result.apply(

                lambda row: review_summary(

                    row,

                    classifiers,

                    regressors,

                    specs,

                    guard
                ),

                axis=1
            )

            if len(result)

            else pd.Series(dtype=str)
        )

        st.dataframe(

            result[

                [
                    "LOT",
                    "WF",
                    "Time",
                    "Interlock",
                    "REVIEW 사유"
                ]
            ],

            width="stretch",

            hide_index=True
        )

    st.dataframe(

        result,

        width="stretch"
    )

    st.download_button(

        "판정 CSV",

        result.to_csv(
            index=False
        ).encode("utf-8-sig"),

        "judgment.csv"
    )


# ==================================================
# 16. Target 예측
# ==================================================

elif page == "Target 예측":

    st.caption(

        "공정 완료 직후의 센서·공정 전 계측값을 "

        "입력합니다. POST 측정값은 필요하지 않습니다. "

        "입력 이상 또는 예측 불확실성은 REVIEW로 표시합니다."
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

                        value=float(
                            train[c].median()
                        ),

                        format="%.3f"
                    )

        submitted = st.form_submit_button(

            "예측"
        )

    if submitted:

        X = pd.DataFrame([inp])

        out = predict_all(

            X,

            features,

            specs,

            classifiers,

            regressors,

            guard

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

            "통합 판정",

            out["Interlock"]
        )

        st.dataframe(

            out.to_frame("Prediction"),

            width="stretch"
        )

        st.write(
            out["Reason"]
        )

        if out["Interlock"] == "REVIEW":

            st.warning(

                "REVIEW: 입력 조건, 실제 계측 및 "

                "엔지니어 확인이 필요합니다."
            )

            st.subheader(

                "REVIEW 상세 사유"
            )

            st.dataframe(

                review_diagnostics(

                    pd.concat([
                        X.iloc[0],
                        out
                    ]),

                    classifiers,

                    regressors,

                    specs,

                    guard
                ),

                width="stretch",

                hide_index=True
            )

        elif out["Interlock"] == "HOLD":

            st.error(

                "HOLD: 검증을 통과한 NG 판단이 있으며 "

                "반대 PASS 판단은 없습니다."
            )

        else:

            st.success(

                "PASS: 두 Target 모두 자동판정 조건을 "

                "만족합니다. 실제 양산 출하 보증은 아닙니다."
            )

        st.caption(

            "prob는 가중치 모델의 NG 원점수입니다. "

            "Calibrated는 Validation에서 개선된 경우만 "

            "표시하는 보정 참고값입니다. "

            "VM_Lower/Upper는 시간순 검증의 "

            "경험적 오차 범위입니다. "

            "입력 거리 기준: " + guard["source"]
        )


# ==================================================
# 17. 실시간 FDC
# ==================================================

elif page == "실시간 FDC":

    st.warning(

        "실제 장비 연결이 아닌 Test Wafer 시간순 재생입니다. "

        "HOLD에서만 자동 일시정지하고 "

        "REVIEW는 경고 및 이력 기록 후 계속 진행합니다."
    )

    st.caption(

        "PASS: 자동 통과 / "

        "HOLD: 검증된 NG 판단, 자동 정지 / "

        "REVIEW: 미학습 입력 또는 불확실성 경고, 재생 계속"
    )

    # Test 데이터 기반 FDC 시뮬레이션

    replay = pd.concat(

        [

            test[

                ["LOT", "WF", "Time"]

                + NUM

                + CAT

                + TARGETS

                + ["Total_y"]
            ],

            predict_all(

                test,

                features,

                specs,

                classifiers,

                regressors,

                guard
            )
        ],

        axis=1

    ).reset_index(drop=True)

    # REVIEW 상세 이유 저장

    replay["Review_Reason"] = replay.apply(

        lambda row: review_summary(

            row,

            classifiers,

            regressors,

            specs,

            guard
        ),

        axis=1
    )

    # 검증 기반 판정을 별도로 보존

    replay["Validated_Interlock"] = (
        replay["Interlock"]
    )

    replay_mode = st.radio(

        "재생 판정 방식",

        [
            "검증 기반 (권장)",
            "기존 이진 방식 (비교 시연)"
        ],

        horizontal=True
    )

    if replay_mode == "기존 이진 방식 (비교 시연)":

        st.warning(

            "비교용 이진 재생은 REVIEW 및 "

            "입력 신뢰도 검사를 판정에 반영하지 않습니다. "

            "양산용이 아닙니다."
        )

        replay["Reason"] = (

            "기존 이진 방식 | 개선 판정: "

            + replay["Interlock"]

            + " | "

            + replay["Reason"]
        )

        replay["Interlock"] = (
            replay["Binary_Interlock"]
        )

    # FDC 감시 센서 선택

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

    limits = sensor_limits(

        train,

        monitor
    )

    # 데이터 및 설정 변경 시 재생 초기화

    replay_key = (

        "review_log_v3",

        tuple(features),

        balance,

        tuple(specs.items()),

        replay_mode,

        int(
            pd.util.hash_pandas_object(

                replay,

                index=False

            ).sum()
        )
    )

    if (
        st.session_state.get("fdc_replay_key")
        != replay_key
    ):

        st.session_state.fdc_replay_key = replay_key

        st.session_state.fdc_pos = 0

        st.session_state.fdc_play = False

        st.session_state.fdc_hold_pos = None


    # ==============================================
    # 18. FDC 자동 갱신
    # ==============================================

    @st.fragment(run_every=1)
    def fdc():

        a, b, c, d = st.columns(4)

        if a.button("재생 / 재개"):

            # HOLD 확인 후 재개하면 다음 Wafer로 이동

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

        # 진행 상황 표시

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

        a, b, c, d = st.columns(4)

        a.metric(

            "Wafer 판정",

            row["Interlock"]
        )

        b.metric(

            "모의 Interlock",

            "ON"

            if row["Interlock"] == "HOLD"

            else "OFF"
        )

        c.metric(

            "VM Thickness (Å)",

            round(row["Depo_THK_VM"], 2)
        )

        d.metric(

            "VM Particle",

            round(row["Particle_VM"], 2)
        )


        # ==========================================
        # 19. PASS / HOLD / REVIEW 동작
        # ==========================================

        if row["Interlock"] == "HOLD":

            # HOLD일 때만 자동으로 재생 정지

            st.session_state.fdc_play = False

            st.session_state.fdc_hold_pos = i

            if replay_mode == "기존 이진 방식 (비교 시연)":

                st.error(

                    "HOLD: 모의 불량 보류"
                )

            else:

                st.error(

                    "HOLD: 검증된 NG 판단이 있으며 "

                    "반대 PASS 판단은 없습니다."
                )

            st.write(

                row["Reason"]
            )

            st.warning(

                "자동 일시정지되었습니다. "

                "확인 후 재생 / 재개를 누르세요."
            )

        elif row["Interlock"] == "REVIEW":

            # REVIEW는 Interlock을 발생시키지 않음
            # 재생 상태를 유지하고 경고 이력만 남김

            st.session_state.fdc_hold_pos = None

            st.warning(

                "REVIEW: 입력 또는 예측 신뢰도 확인 필요 "

                "(재생 계속, 이력에 기록)"
            )

        else:

            st.session_state.fdc_hold_pos = None

            if replay_mode == "기존 이진 방식 (비교 시연)":

                st.success(

                    "PASS: 이진 예측상 정상 (비교용)"
                )

            else:

                st.success(

                    "PASS: 자동 판정 조건 충족"
                )


        # ==========================================
        # 20. 현재 Wafer REVIEW 상세 원인
        # ==========================================

        if row["Validated_Interlock"] == "REVIEW":

            st.subheader(

                "현재 Wafer REVIEW 상세 사유"
            )

            st.dataframe(

                review_diagnostics(

                    row,

                    classifiers,

                    regressors,

                    specs,

                    guard
                ),

                width="stretch",

                hide_index=True
            )

        # Target별 예측 및 판정

        st.dataframe(

            pd.DataFrame([

                {

                    "Target": t,

                    "Class":
                        row[t + "_ClassStatus"],

                    "VM":
                        row[t + "_VM"],

                    "VM Lower":
                        row[t + "_VM_Lower"],

                    "VM Upper":
                        row[t + "_VM_Upper"],

                    "VM Status":
                        row[t + "_VMStatus"],

                    "Target Status":
                        row[t + "_Status"]
                }

                for t in TARGETS
            ]),

            width="stretch"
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


        # ==========================================
        # 21. 실시간 Sensor Monitoring
        # ==========================================

        st.subheader(

            "Sensor Monitoring"
        )

        st.dataframe(

            sensor_status(

                row,

                limits
            ),

            width="stretch"
        )

        st.caption(

            "Sensor CHECK는 Train 3σ 이탈 참고 알람이며 "

            "제품 불량이나 장비 이상을 확정하지 않습니다."
        )

        history = replay.iloc[

            max(0, i - 49):i + 1
        ]

        st.subheader(

            "Thickness Monitoring"
        )

        st.line_chart(

            history[
                ["Depo_THK_VM"]
            ]
        )

        st.subheader(

            "Particle Monitoring"
        )

        st.line_chart(

            history[
                ["Particle_VM"]
            ]
        )


        # ==========================================
        # 22. FDC 최근 판정 이력
        # ==========================================

        st.subheader(

            "FDC 판정 이력"
        )

        st.dataframe(

            history[

                [
                    "LOT",

                    "WF",

                    "Interlock",

                    "Reason",

                    "Depo_THK_VM",

                    "Particle_VM",

                    "Total_y"
                ]

            ].tail(10).rename(

                columns={

                    "Interlock": "Wafer 판정"
                }
            ),

            width="stretch"
        )


        # ==========================================
        # 23. REVIEW 발생 누적 이력표
        # ==========================================

        # 최근 10장뿐 아니라 현재까지 재생된 전체 데이터

        passed_rows = replay.iloc[
            :i + 1
        ]

        review_log = passed_rows[

            passed_rows[
                "Validated_Interlock"
            ].eq("REVIEW")
        ]

        st.subheader(

            "REVIEW 발생 누적 이력"
        )

        a, b = st.columns(2)

        a.metric(

            "누적 REVIEW Wafer",

            len(review_log)
        )

        b.metric(

            "영향 LOT 수",

            review_log["LOT"].nunique()
        )

        st.caption(

            "검증 기반 REVIEW만 별도로 기록합니다. "

            "현재까지 진행된 Wafer만 표시하며 "

            "초기화하면 이력도 처음부터 시작합니다."
        )

        if review_log.empty:

            st.info(

                "현재까지 발생한 REVIEW가 없습니다."
            )

        else:

            log_cols = [

                "LOT",

                "WF",

                "Time",

                "Validated_Interlock",

                "Review_Reason",

                "Depo_THK_VM",

                "Particle_VM"
            ]

            log = review_log[
                log_cols
            ].rename(

                columns={

                    "Validated_Interlock":
                        "검증 판정",

                    "Review_Reason":
                        "REVIEW 상세 사유",

                    "Time":
                        "발생 시간"
                }
            )

            st.dataframe(

                log,

                width="stretch",

                hide_index=True
            )


            # ======================================
            # 24. 지나간 REVIEW Wafer 상세 조회
            # ======================================

            selected_idx = st.selectbox(

                "확인할 REVIEW Wafer",

                review_log.index.tolist(),

                index=None,

                placeholder="LOT / Wafer 선택",

                format_func=lambda j:

                    f'{replay.loc[j, "LOT"]} | '

                    f'WF {replay.loc[j, "WF"]} | '

                    f'순번 {j + 1}',

                key="fdc_review_detail"
            )

            if (

                selected_idx is not None

                and selected_idx in review_log.index
            ):

                st.dataframe(

                    review_diagnostics(

                        replay.loc[selected_idx],

                        classifiers,

                        regressors,

                        specs,

                        guard
                    ),

                    width="stretch",

                    hide_index=True
                )


            # ======================================
            # 25. REVIEW 이력 CSV 다운로드
            # ======================================

            st.download_button(

                "REVIEW 이력 CSV",

                log.to_csv(

                    index=False

                ).encode("utf-8-sig"),

                "fdc_review_log.csv",

                key="fdc_review_csv",

                on_click="ignore"
            )


        # ==========================================
        # 26. 다음 Wafer 자동 재생
        # ==========================================

        if (

            st.session_state.fdc_play

            and i < len(replay) - 1
        ):

            st.session_state.fdc_pos = i + 1

    fdc()
