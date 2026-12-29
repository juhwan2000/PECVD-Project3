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
    split_lots,
    default_specs,
    label_data,
    label_summary,
    precursor_summary,
    train_cls,
    train_reg,
    spec_table,
    calc_cpk,
    predict_all,
    sensor_limits,
    sensor_status
)


# ============================================================
# 0. Streamlit 설정
# ============================================================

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


# ============================================================
# 공통 함수
# ============================================================

def plot(fig):

    st.pyplot(fig)

    plt.close(fig)


def csv_button(label, d, name):

    st.download_button(

        label,

        d.to_csv(
            index=False
        ).encode("utf-8-sig"),

        name,

        on_click="ignore"
    )


def metrics(d, keys):

    for col, k in zip(
        st.columns(len(keys)),
        keys
    ):

        col.metric(

            k,

            f"{d[k]:.3f}"
        )


def cm_plot(y, p, title):

    fig, ax = plt.subplots(
        figsize=(4.8, 3.4)
    )

    sns.heatmap(

        confusion_matrix(
            y,
            p,
            labels=[0, 1]
        ),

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

        figsize=(
            9,
            max(2.4, 0.34 * len(imp) + 1)
        )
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


# ============================================================
# 1. 데이터 불러오기
# ============================================================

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


# 데이터 전처리 및 분할
try:

    df = load_data(raw)

    train, val, test = split_lots(df)

except ValueError as e:

    st.error(str(e))

    st.stop()


if min(
    len(train),
    len(val),
    len(test)
) == 0:

    st.error(
        "시간순 분할에 충분한 LOT가 필요합니다."
    )

    st.stop()


# ============================================================
# 2. 기존 SPEC 고정 및 Labeling
# ============================================================

specs = default_specs()

l, u = specs["Depo_THK"]

pu = specs["Particle"][1]


with st.sidebar.expander("SPEC 설정"):

    st.caption(
        "기존 Labeling SPEC 고정 "
        "(최초 Train 3σ 임시 기준)"
    )

    st.write(
        f"Depo THK LSL: {l:,.2f} Å"
    )

    st.write(
        f"Depo THK USL: {u:,.2f} Å"
    )

    st.write(
        f"Particle USL: {pu:,.2f}"
    )

    st.caption(
        "기존 모델과 동일한 Label 기준을 유지합니다."
    )


df, train, val, test = [

    label_data(x, specs)

    for x in (
        df,
        train,
        val,
        test
    )
]

parts = [

    ("Train", train),

    ("Validation", val),

    ("Test", test)
]

features = fixed_features(train)


if not features:

    st.error(
        "학습할 공정 변수가 없습니다."
    )

    st.stop()


# ============================================================
# 3. Sidebar 메뉴
# ============================================================

page = st.sidebar.radio(

    "분석 메뉴",

    [

        "데이터 검색",

        "Labeling",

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


target = (

    st.sidebar.selectbox(
        "Target",
        TARGETS
    )

    if page in [

        "상관관계",

        "분류 모델",

        "회귀 모델"
    ]

    else "Depo_THK"
)


def get_cls(t):

    return train_cls(

        train,

        val,

        test,

        features,

        t
    )


def get_reg(t):

    return train_reg(

        train,

        val,

        test,

        features,

        t
    )


# ============================================================
# 4. 데이터 검색
# ============================================================

if page == "데이터 검색":

    a, b, c, d = st.columns(4)

    a.metric(
        "Wafer",
        len(df)
    )

    b.metric(
        "LOT",
        df.LOT.nunique()
    )

    c.metric(
        "불량 Wafer",
        int(df.Total_y.sum())
    )

    d.metric(

        "불량률",

        f"{100 * df.Total_y.mean():.2f}%"
    )

    st.dataframe(

        label_summary(parts).round(2),

        hide_index=True,

        width="stretch"
    )

    # LOT 검색
    q = st.text_input("LOT 검색")

    out = df[

        df.LOT.astype(str).str.contains(

            q,

            case=False,

            regex=False
        )
    ]

    # Wafer 번호 검색
    wf = st.text_input(
        "Wafer 번호 (선택)"
    )

    if wf.strip():

        n = pd.to_numeric(
            wf,
            errors="coerce"
        )

        out = out[out.WF.eq(n)]

    # Chamber / Precursor 선택
    for c in CAT:

        selection = st.multiselect(

            c,

            sorted(
                df[c].dropna().unique()
            )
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

            out.Total_y.eq(
                int(state == "NG")
            )
        ]

    st.dataframe(

        out,

        width="stretch",

        hide_index=True
    )

    csv_button(

        "검색 결과 CSV",

        out,

        "filtered.csv"
    )


# ============================================================
# 5. Labeling
# ============================================================

elif page == "Labeling":

    st.subheader(
        "품질 기준 및 실제 Label"
    )

    a, b, c = st.columns(3)

    a.metric(
        "THK LSL (Å)",
        f"{l:,.2f}"
    )

    b.metric(
        "THK USL (Å)",
        f"{u:,.2f}"
    )

    c.metric(
        "Particle USL",
        f"{pu:,.2f}"
    )

    st.caption(

        "Depo_THK = POST THK AVG - PRE THK AVG / "
        "Particle = max(POST PC - PRE PC, 0)"
    )

    st.caption(

        "THK: LOW < LSL, HIGH > USL. "
        "Particle: NG > USL. "
        "하나라도 NG면 Total_y=1. "
        "이 기준은 임시 품질 규격입니다."
    )

    st.dataframe(

        label_summary(parts).round(2),

        hide_index=True,

        width="stretch"
    )

    st.subheader(
        "Precursor별 Label 분포"
    )

    st.dataframe(

        precursor_summary(parts),

        hide_index=True,

        width="stretch"
    )

    st.caption(

        "시간순 분할을 유지합니다. "
        "특정 그룹의 검증 데이터가 없으면 "
        "그 그룹의 성능은 평가할 수 없습니다."
    )

    choice = st.selectbox(

        "구분",

        [
            "전체",
            "Train",
            "Validation",
            "Test"
        ]
    )

    out = (

        df.copy()

        if choice == "전체"

        else dict(parts)[choice].copy()
    )

    kind = st.selectbox(

        "Label 필터",

        [

            "전체",

            "OK",

            "NG",

            "THK LOW",

            "THK HIGH",

            "Particle NG"
        ]
    )

    if kind in ["OK", "NG"]:

        out = out[

            out.Total_y.eq(
                int(kind == "NG")
            )
        ]

    elif kind in ["THK LOW", "THK HIGH"]:

        out = out[

            out.THK_Label.eq(
                kind.split()[-1]
            )
        ]

    elif kind == "Particle NG":

        out = out[
            out.Particle_y.eq(1)
        ]

    cols = [

        "LOT",

        "WF",

        "Precursor",

        "PRE THK AVG",

        "POST THK AVG",

        "Depo_THK",

        "PRE PC",

        "POST PC",

        "Particle",

        "THK_Label",

        "Particle_Label",

        "Depo_THK_y",

        "Particle_y",

        "Total_y",

        "Label"
    ]

    st.dataframe(

        out[cols],

        hide_index=True,

        width="stretch"
    )

    csv_button(

        "Labeling 결과 CSV",

        out,

        "labeled_data.csv"
    )


# ============================================================
# 6. Histogram
# ============================================================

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


# ============================================================
# 7. Line Chart
# ============================================================

elif page == "Line Chart":

    col = st.selectbox(

        "Variable",

        NUM + POST + TARGETS
    )

    unit = st.radio(

        "표시 단위",

        [
            "Wafer",
            "LOT 평균"
        ],

        horizontal=True
    )

    if unit == "Wafer":

        xy = df[
            ["Time", col]
        ]

    else:

        xy = df.groupby("LOT").agg(

            Time=("Time", "min"),

            Value=(col, "mean")

        ).rename(

            columns={
                "Value": col
            }

        ).sort_values("Time")

    fig, ax = plt.subplots(

        figsize=(11, 4)
    )

    ax.plot(

        xy.Time,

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

    # Validation 시작 지점
    ax.axvline(

        val.Time.min(),

        color="orange",

        linestyle=":",

        label="Validation"
    )

    # Test 시작 지점
    ax.axvline(

        test.Time.min(),

        color="purple",

        linestyle=":",

        label="Test"
    )

    ax.set_ylabel(col)

    ax.legend()

    fig.autofmt_xdate()

    plot(fig)


# ============================================================
# 8. 상관관계
# ============================================================

elif page == "상관관계":

    st.caption(

        "Train의 공정 변수와 Target 간 Pearson 상관계수"
    )

    cols = [

        c for c in features

        if c in NUM

    ] + TARGETS

    corr = train[cols].corr()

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

            train.groupby(c)[target].agg(

                ["count", "mean", "std"]
            )
        )

    st.caption(

        "상관관계는 원인과 결과를 증명하지 않습니다."
    )


# ============================================================
# 9. SPEC / Cpk
# ============================================================

elif page == "SPEC / Cpk":

    st.caption(

        "관리한계(3σ)와 제품 SPEC은 다릅니다. "
        "LSL/USL을 입력하세요."
    )

    edited = st.data_editor(

        spec_table(
            train,
            specs
        ),

        disabled=[

            "Feature",

            "Train mean",

            "3σ LCL",

            "3σ UCL"
        ],

        width="stretch"
    )

    st.dataframe(

        calc_cpk(
            df,
            edited
        ).round(4),

        width="stretch",

        hide_index=True
    )

    st.caption(

        "Cpk는 LOT 내 pooled σ, "
        "Ppk는 전체 σ를 사용합니다. "
        "이 표의 SPEC 변경은 Cpk·Ppk에만 적용됩니다."
    )


# ============================================================
# 10. 분류 모델
# ============================================================

elif page == "분류 모델":

    try:

        with st.spinner(
            "분류 모델 학습 중..."
        ):

            r = get_cls(target)

        st.subheader("모델 비교")

        table = r["table"]

        main = table[

            ~table.Model.isin([

                "Dummy (기준)",

                "RF4 (유량 제외)"
            ])
        ]

        # 핵심 평가 지표만 표시
        st.dataframe(

            main[[

                "Model",

                "그룹 최저 CV F1",

                "CV F1",

                "CV Recall",

                "Validation F1"

            ]].round(4),

            hide_index=True,

            width="stretch"
        )

        st.caption(

            "모든 Fold, Validation, Test의 "
            "분류 임계값은 0.50입니다."
        )

        best = main[

            main.Model == r["name"]

        ].iloc[0]

        st.success(

            "선정 모델: " + r["name"]
        )

        st.write(

            f"선정 이유: 불량이 존재하는 Precursor별 "
            f"CV F1 중 최저값이 "
            f"{best['그룹 최저 CV F1']:.3f}로 가장 높습니다. "
            f"동률이면 전체 CV F1, Recall, AP 순으로 비교합니다."
        )

        st.caption(

            "한 Precursor에만 잘 맞는 모델을 "
            "피하기 위한 기준입니다. "
            "실제 NG가 없는 그룹의 F1은 "
            "선정 기준에서 제외합니다."
        )

        st.caption(

            f"Train 정상:NG 가중치 "
            f"1:{r['ratio']:.2f} "
            f"(KNN·Dummy 제외). "
            f"Undersampling 없음."
        )

        # 선정 모델 평가
        st.subheader("선정 모델 검증")

        st.dataframe(

            r["performance"][[

                "구분",

                "Precision",

                "Recall",

                "F1"

            ]].round(4),

            hide_index=True,

            width="stretch"
        )

        # 최종 Test
        st.subheader("최종 Test 성능")

        metrics(

            r["test"],

            [

                "Accuracy",

                "Precision",

                "Recall",

                "F1"
            ]
        )

        a, b = st.columns(2)

        with a:

            cm_plot(

                val[target + "_y"],

                r["val_pred"],

                "Validation"
            )

        with b:

            cm_plot(

                test[target + "_y"],

                r["pred"],

                "Test"
            )

        st.caption(

            f"Validation 실제 NG "
            f"{int(val[target + '_y'].sum())}장 / "
            f"Test 실제 NG "
            f"{int(test[target + '_y'].sum())}장"
        )

        # LOW / HIGH 검출 성능
        st.subheader(
            "불량 유형별 검출 성능"
        )

        st.dataframe(

            r["types"].round(4),

            hide_index=True,

            width="stretch"
        )

        st.caption(

            "실제 NG가 0장이면 "
            "Recall은 계산하지 않습니다."
        )

        # Feature Importance
        st.subheader(
            "핵심 영향 변수"
        )

        importance_plot(

            r["importance"],

            "Validation AP decrease"
        )

        # 상세 분석은 접어두기
        with st.expander(
            "Precursor별 검증 및 유량 의존성"
        ):

            st.dataframe(

                r["groups"].round(4),

                hide_index=True,

                width="stretch"
            )

            st.caption(

                "Precursor별 검출 및 오검출을 "
                "별도로 확인합니다. "
                "Wafer 0장은 미평가입니다."
            )

            st.dataframe(

                table[

                    table.Model.isin([

                        "Dummy (기준)",

                        "Tree (유량만)",

                        "RF depth=4",

                        "RF4 (유량 제외)"
                    ])

                ].round(4),

                hide_index=True,

                width="stretch"
            )

            st.caption(

                "유량 제외 RF와 Dummy는 "
                "비교용이며 최종 선정 후보가 아닙니다."
            )

        with st.expander(
            "시간순 검증 및 학습 변수 상세"
        ):

            st.dataframe(

                r["folds"].round(4),

                hide_index=True,

                width="stretch"
            )

            if r["skipped"]:

                st.warning(

                    f"학습 클래스 부족으로 제외된 Fold: "
                    f"{r['skipped']}개"
                )

            st.caption(

                "미학습 Precursor는 해당 Fold 학습에 "
                "없었던 전구체의 검증 Wafer 수입니다."
            )

            st.write(

                ", ".join(r["features"])
            )

            st.caption(

                "PRE·POST 계측, ID, Chuck Edge temp는 "
                "학습 입력에서 제외했습니다."
            )

    except ValueError as e:

        st.error(str(e))


# ============================================================
# 11. 회귀 모델
# ============================================================

elif page == "회귀 모델":

    try:

        with st.spinner(
            "회귀 모델 학습 중..."
        ):

            r = get_reg(target)

        st.subheader("모델 비교")

        st.dataframe(

            r["table"].round(4),

            hide_index=True,

            width="stretch"
        )

        st.success(

            "선정 모델: " + r["name"]
        )

        st.write(

            f"선정 이유: 미래 LOT 예측 오차를 평가한 "
            f"시간순 CV RMSE "
            f"{r['table'].iloc[0]['CV RMSE']:.2f}가 "
            f"가장 작습니다."
        )

        st.caption(

            "RMSE·MAE는 작을수록, "
            "R²는 클수록 좋습니다."
        )

        # Test 성능
        st.subheader("최종 Test 성능")

        metrics(

            r["test"],

            ["MAE", "RMSE", "R2"]
        )

        a, b = st.columns(2)

        # 실제값 / 예측값 비교
        with a:

            fig, ax = plt.subplots(

                figsize=(5, 4)
            )

            y = test[target]

            p = r["pred"]

            ax.scatter(

                y,

                p,

                s=12,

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

                ylabel="Predicted",

                title="Actual vs Predicted"
            )

            plot(fig)

        # 잔차 그래프
        with b:

            fig, ax = plt.subplots(

                figsize=(5, 4)
            )

            ax.scatter(

                r["pred"],

                test[target] - r["pred"],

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

        # Feature Importance
        st.subheader(
            "핵심 영향 변수"
        )

        importance_plot(

            r["importance"],

            "Validation MAE increase"
        )

        with st.expander(
            "시간순 검증 및 Precursor별 성능"
        ):

            st.dataframe(

                r["performance"].round(4),

                hide_index=True,

                width="stretch"
            )

            st.dataframe(

                r["folds"].round(4),

                hide_index=True,

                width="stretch"
            )

            st.dataframe(

                r["groups"].round(4),

                hide_index=True,

                width="stretch"
            )

    except ValueError as e:

        st.error(str(e))


# ============================================================
# 12. 통합 예측용 모델 준비
# ============================================================

if page in [

    "유 / 불 확인",

    "Target 예측",

    "실시간 FDC"
]:

    try:

        with st.spinner(
            "예측 모델 준비 중..."
        ):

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


# ============================================================
# 13. 유 / 불 확인
# ============================================================

if page == "유 / 불 확인":

    result = pd.concat(

        [

            test[

                [

                    "LOT",

                    "WF",

                    "Time",

                    "Precursor"

                ] + TARGETS + [

                    "Label",

                    "Total_y"
                ]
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

    y = result.Total_y

    p = result.Interlock.eq(
        "HOLD"
    ).astype(int)

    a, b, c = st.columns(3)

    a.metric(

        "PASS",

        int((p == 0).sum())
    )

    b.metric(

        "HOLD",

        int(p.sum())
    )

    c.metric(

        "실제 NG 미검출",

        int(
            (
                (y == 1)
                & (p == 0)
            ).sum()
        )
    )

    metrics(

        {

            "Accuracy": accuracy_score(
                y, p
            ),

            "Precision": precision_score(
                y, p,
                zero_division=0
            ),

            "Recall": recall_score(
                y, p,
                zero_division=0
            ),

            "F1": f1_score(
                y, p,
                zero_division=0
            )
        },

        [

            "Accuracy",

            "Precision",

            "Recall",

            "F1"
        ]
    )

    cm_plot(

        y,

        p,

        "Combined Test"
    )

    st.caption(

        "THK 또는 Particle의 분류 NG, "
        "혹은 예상 Target SPEC 이탈 중 "
        "하나라도 발생하면 HOLD입니다."
    )

    choice = st.selectbox(

        "결과",

        [

            "전체",

            "PASS",

            "HOLD",

            "미검출",

            "오검출"
        ]
    )

    if choice in ["PASS", "HOLD"]:

        result = result[

            result.Interlock.eq(choice)
        ]

    elif choice == "미검출":

        result = result[

            (y == 1) & (p == 0)
        ]

    elif choice == "오검출":

        result = result[

            (y == 0) & (p == 1)
        ]

    cols = [

        "LOT",

        "WF",

        "Time",

        "Precursor",

        "Depo_THK",

        "Particle",

        "Depo_THK_VM",

        "Particle_VM",

        "Label",

        "Total_y",

        "Interlock",

        "Reason"
    ]

    st.dataframe(

        result[cols],

        hide_index=True,

        width="stretch"
    )

    csv_button(

        "판정 CSV",

        result,

        "judgment.csv"
    )


# ============================================================
# 14. Target 예측
# ============================================================

elif page == "Target 예측":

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

        submit = st.form_submit_button(
            "예측"
        )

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

            st.error(
                out["Reason"]
            )

        else:

            st.success(
                "예측상 SPEC 정상"
            )

        st.dataframe(

            pd.DataFrame([

                {

                    "Target": t,

                    "분류": (

                        "NG"

                        if out[t + "_Class"]

                        else "OK"
                    ),

                    "NG 점수": out[t + "_score"],

                    "임계값": classifiers[t]["threshold"],

                    "VM": out[t + "_VM"],

                    "LSL": specs[t][0],

                    "USL": specs[t][1],

                    "VM 판정": (

                        "NG"

                        if out[t + "_VM_NG"]

                        else "OK"
                    )
                }

                for t in TARGETS

            ]).round(3),

            hide_index=True
        )

        st.caption(

            "NG 점수는 클래스 가중치 모델의 원점수이며 "
            "보정된 불량 확률이 아닙니다."
        )


# ============================================================
# 15. 실시간 FDC
# ============================================================

elif page == "실시간 FDC":

    st.caption(

        "실제 장비 제어가 아닌 Test Wafer 시간순 재생. "
        "HOLD에서 자동으로 일시정지합니다."
    )

    # Test 데이터 시간순 재생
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

                specs,

                classifiers,

                regressors
            )
        ],

        axis=1

    ).reset_index(drop=True)

    # 변동이 있는 센서만 감시 대상
    options = [

        c for c in NUM

        if train[c].std() > 0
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

    limits = sensor_limits(

        train,

        monitor
    )

    # 데이터 변경 시 FDC 초기화
    key = (

        "original_spec_v6",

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

    # 1초 단위 재생
    @st.fragment(run_every=1)

    def fdc():

        a, b, c, d = st.columns(4)

        # 재생 / 재개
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

        # 일시정지
        if b.button("일시정지"):

            st.session_state.fdc_play = False

        # 다음 Wafer
        if c.button("다음 Wafer"):

            st.session_state.fdc_pos = min(

                st.session_state.fdc_pos + 1,

                len(replay) - 1
            )

            st.session_state.fdc_play = False

            st.session_state.fdc_hold = None

        # 초기화
        if d.button("초기화"):

            st.session_state.fdc_pos = 0

            st.session_state.fdc_play = False

            st.session_state.fdc_hold = None

        # 현재 Wafer
        i = st.session_state.fdc_pos

        row = replay.iloc[i]

        st.progress(

            (i + 1) / len(replay)
        )

        st.write(

            f"Wafer {i + 1} / {len(replay)}"
            f"  |  LOT {row['LOT']}"
            f"  |  WF {row['WF']}"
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

            "FDC: " + (

                "RUNNING"

                if st.session_state.fdc_play

                else "PAUSED"
            )
        )

        # 분류 / 회귀 판정 상세
        st.subheader("판정 상세")

        st.dataframe(

            pd.DataFrame([

                {

                    "Target": t,

                    "분류": (

                        "NG"

                        if row[t + "_Class"]

                        else "OK"
                    ),

                    "NG 점수": row[t + "_score"],

                    "임계값": classifiers[t]["threshold"],

                    "VM": row[t + "_VM"],

                    "LSL": specs[t][0],

                    "USL": specs[t][1],

                    "VM 판정": (

                        "NG"

                        if row[t + "_VM_NG"]

                        else "OK"
                    )
                }

                for t in TARGETS

            ]).round(3),

            hide_index=True,

            width="stretch"
        )

        # 센서 감시
        st.subheader(
            "Sensor Monitoring"
        )

        st.dataframe(

            sensor_status(

                row,

                limits

            ).round(3),

            hide_index=True,

            width="stretch"
        )

        st.caption(

            "Sensor CHECK는 3σ 관리한계 이탈 참고이며, "
            "HOLD 조건과는 별개입니다."
        )

        # 최근 50장 예측값 표시
        history = replay.iloc[

            max(0, i - 49):i + 1
        ]

        a, b = st.columns(2)

        with a:

            st.subheader(
                "Thickness"
            )

            st.line_chart(

                history["Depo_THK_VM"]
            )

        with b:

            st.subheader(
                "Particle"
            )

            st.line_chart(

                history["Particle_VM"]
            )

        # HOLD 발생 이력
        st.subheader(
            "HOLD 발생 이력"
        )

        visited = replay.iloc[:i + 1]

        log = visited.loc[

            visited.Interlock.eq("HOLD"),

            [

                "LOT",

                "WF",

                "Time",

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

        # 다음 Wafer 자동 재생
        if (

            st.session_state.fdc_play

            and i < len(replay) - 1
        ):

            st.session_state.fdc_pos = i + 1

    fdc()
