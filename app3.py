# -*- coding: utf-8 -*-
import os
import sys
import subprocess
from streamlit import runtime

if __name__ == "__main__" and not runtime.exists():

    app_path = os.path.abspath(__file__)

    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", app_path],
        cwd=os.path.dirname(app_path)
    )

    sys.exit()
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

from project3_service import (
    TARGETS, CAT, NUM, POST,
    load_data, split_lots, default_specs, label_data,
    train_cls, train_reg, spec_table, calc_cpk,
    predict_all, sensor_limits, sensor_status
)

st.set_page_config(page_title="PECVD VM & FDC", layout="wide")

# Streamlit에서만 캐시를 사용
load_data = st.cache_data(load_data)
train_cls = st.cache_resource(show_spinner=False)(train_cls)
train_reg = st.cache_resource(show_spinner=False)(train_reg)

def show_plot(fig):
    st.pyplot(fig)
    plt.close(fig)

# 6. 데이터 입력
st.title("PECVD Virtual Metrology & FDC")
file = st.sidebar.file_uploader("CSV 업로드", type=["csv"])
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
    st.error("시간순 분할에 충분한 Lot이 필요합니다.")
    st.stop()

# 7. SPEC 설정: Train만으로 임시 기준 생성
st.sidebar.header("Labeling SPEC")
spec_mode = st.sidebar.radio("기준", ["Train 3σ (임시)", "직접 입력"])
defaults = default_specs(train)
particle_u = defaults["Particle"][1]
if spec_mode == "직접 입력":
    thk_l = st.sidebar.number_input("Depo LSL (Å)", value=3800.0)
    thk_u = st.sidebar.number_input("Depo USL (Å)", value=4200.0)
    particle_u = st.sidebar.number_input("Particle USL", min_value=0.0, value=round(particle_u, 2))
else:
    thk_l, thk_u = defaults["Depo_THK"]
if thk_l >= thk_u:
    st.error("Depo LSL은 USL보다 작아야 합니다.")
    st.stop()
specs = {"Depo_THK": (thk_l, thk_u), "Particle": (None, particle_u)}
df, train, val, test = [label_data(d, specs) for d in [df, train, val, test]]

available = [c for c in NUM + CAT if train[c].nunique() > 1]
features = st.sidebar.multiselect("학습 Feature", available, default=available)
if not features:
    st.error("Feature를 하나 이상 선택하세요.")
    st.stop()
balance = st.sidebar.radio("분류 불균형 처리", ["Class Weight", "1:1 Undersampling"])
page = st.sidebar.radio("분석 메뉴", [
    "데이터 검색", "Histogram", "Line Chart", "상관관계",
    "SPEC / Cpk", "분류 모델", "회귀 모델", "유 / 불 확인",
    "Target 예측", "실시간 FDC"])
target = st.sidebar.selectbox("분석 Target", TARGETS)

def get_cls(t):
    return train_cls(train, val, test, features, t, balance)

def get_reg(t):
    return train_reg(train, val, test, features, t)

# 8. 화면 구성
if page == "데이터 검색":
    a, b, c, d = st.columns(4)
    a.metric("Wafer", len(df))
    b.metric("Lot", df["LOT"].nunique())
    c.metric("종합 불량", int(df["Total_y"].sum()))
    d.metric("종합 불량률", f'{100 * df["Total_y"].mean():.2f}%')
    st.caption(f"원본 {len(raw)}행 / 제외 {len(raw)-len(df)}행 / 음수 Particle 차이 {(df['Particle_raw']<0).sum()}건")
    st.dataframe(pd.DataFrame([{"구분": n, "Wafer": len(x), "Lot": x["LOT"].nunique(),
                                "Depo NG": x["Depo_THK_y"].sum(), "Particle NG": x["Particle_y"].sum(),
                                "시작": x["Time"].min(), "종료": x["Time"].max()}
                               for n, x in [("Train", train), ("Validation", val), ("Test", test)]]),
                 width="stretch")
    q = st.text_input("LOT 검색")
    out = df[df["LOT"].astype(str).str.contains(q, case=False, regex=False)]
    for col in CAT:
        selected = st.multiselect(col, sorted(df[col].dropna().unique()))
        if selected:
            out = out[out[col].isin(selected)]
    state = st.selectbox("종합 판정", ["전체", "양품", "불량"])
    if state != "전체":
        out = out[out["Total_y"] == int(state == "불량")]
    st.dataframe(out, width="stretch")
    st.download_button("검색 결과 CSV", out.to_csv(index=False).encode("utf-8-sig"), "filtered.csv")

elif page == "Histogram":
    col = st.selectbox("Variable", NUM + POST + TARGETS)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(df[col].dropna(), bins=st.slider("Bins", 10, 100, 40), color="#397ECB", alpha=.8)
    if col in specs:
        for x in specs[col]:
            if x is not None:
                ax.axvline(x, color="red", linestyle="--")
    ax.set(xlabel=col, ylabel="Count")
    show_plot(fig)
    st.dataframe(df[col].describe().to_frame("Value"))
    group = st.selectbox("그룹 비교", CAT)
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.boxplot(data=df, x=group, y=col, ax=ax)
    show_plot(fig)

elif page == "Line Chart":
    col = st.selectbox("Variable", NUM + POST + TARGETS)
    group = st.selectbox("표시 단위", ["Wafer", "Lot 평균"])
    xy = df[["Time", col]].copy() if group == "Wafer" else df.groupby("LOT").agg(Time=("Time", "min"), value=(col, "mean")).rename(columns={"value": col}).sort_values("Time")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(xy["Time"], xy[col], linewidth=.8)
    if col in specs:
        for x in specs[col]:
            if x is not None:
                ax.axhline(x, color="red", linestyle="--")
    ax.axvline(val["Time"].min(), color="orange", linestyle=":", label="Validation")
    ax.axvline(test["Time"].min(), color="purple", linestyle=":", label="Test")
    ax.set_ylabel(col)
    ax.legend()
    fig.autofmt_xdate()
    show_plot(fig)

elif page == "상관관계":
    st.caption("Feature 선정에는 Train 데이터만 사용합니다.")
    cols = [c for c in available if c in NUM] + TARGETS
    corr = train[cols].corr()
    fig, ax = plt.subplots(figsize=(13, 9))
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", ax=ax)
    show_plot(fig)
    st.bar_chart(corr.loc[[c for c in cols if c not in TARGETS], target].sort_values())
    for c in CAT:
        st.dataframe(train.groupby(c)[target].agg(["count", "mean", "std"]))
    st.caption("상관계수는 인과관계를 보장하지 않습니다.")

elif page == "SPEC / Cpk":
    st.caption("3σ는 통계적 참고 경계이며 제품 SPEC과 다릅니다. Feature별 실제 LSL/USL을 입력하세요.")
    edited = st.data_editor(
        spec_table(train, specs),
        disabled=["Feature", "Train mean", "Train 3σ LCL", "Train 3σ UCL"],
        width="stretch"
    )
    st.dataframe(calc_cpk(df, edited), width="stretch")
    st.caption("Lot 내 pooled σ를 Cpk, 전체 σ를 Ppk에 사용합니다. 혼합 레시피·불안정 공정의 값은 참고용이며 σ=0이면 계산하지 않습니다. 이 표의 SPEC 수정은 Cpk에만 적용됩니다.")

elif page == "분류 모델":
    st.caption("Train 학습 → Validation F1 모델 선정 → Test 최종 평가")
    try:
        with st.spinner("분류 모델 학습 중..."):
            r = get_cls(target)
        st.dataframe(r["table"], width="stretch")
        st.success("선정 모델: " + r["name"])
        st.dataframe(pd.DataFrame([r["test"]], index=["Test"]))
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.heatmap(confusion_matrix(test[target+"_y"], r["pred"], labels=[0,1]), annot=True, fmt="d", cmap="Blues", ax=ax, xticklabels=["OK","NG"], yticklabels=["OK","NG"])
        ax.set(xlabel="Predicted", ylabel="Actual")
        show_plot(fig)
        st.subheader("Feature Importance (Validation, F1 감소량)")
        st.bar_chart(r["importance"])
        st.caption("정확도만 높아도 불량을 놓칠 수 있으므로 Recall과 F1을 함께 확인하세요.")
    except ValueError as e:
        st.error(str(e))

elif page == "회귀 모델":
    with st.spinner("회귀 모델 학습 중..."):
        r = get_reg(target)
    st.dataframe(r["table"], width="stretch")
    st.success("선정 모델: " + r["name"])
    st.dataframe(pd.DataFrame([r["test"]], index=["Test"]))
    a, b = st.columns(2)
    with a:
        fig, ax = plt.subplots()
        y, p = test[target], r["pred"]
        ax.scatter(y, p, s=10, alpha=.5)
        lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
        ax.plot([lo, hi], [lo, hi], "r--")
        ax.set(xlabel="Actual", ylabel="Predicted")
        show_plot(fig)
    with b:
        fig, ax = plt.subplots()
        ax.scatter(r["pred"], test[target]-r["pred"], s=10, alpha=.5)
        ax.axhline(0, color="red", linestyle="--")
        ax.set(xlabel="Predicted", ylabel="Residual")
        show_plot(fig)
    st.subheader("Feature Importance (Validation, MAE 증가량)")
    st.bar_chart(r["importance"])

# 9. 통합 예측 화면에 필요한 모델 준비
if page in ["유 / 불 확인", "Target 예측", "실시간 FDC"]:
    try:
        with st.spinner("분류 및 회귀 모델 준비 중..."):
            classifiers = {t: get_cls(t) for t in TARGETS}
            regressors = {t: get_reg(t) for t in TARGETS}
    except ValueError as e:
        st.error(str(e))
        st.stop()

if page == "유 / 불 확인":
    result = pd.concat([test[["LOT","WF","Time"]+TARGETS+["Total_y"]], predict_all(test, features, specs, classifiers, regressors)], axis=1)
    actual = result["Total_y"]
    pred = (result["Interlock"]=="HOLD").astype(int)
    st.metric("Test HOLD", int(pred.sum()))
    st.dataframe(pd.DataFrame([{ "Accuracy": accuracy_score(actual, pred),
                                "Precision": precision_score(actual, pred, zero_division=0),
                                "Recall": recall_score(actual, pred, zero_division=0),
                                "F1": f1_score(actual, pred, zero_division=0)}]))
    choice = st.selectbox("결과", ["전체", "HOLD", "PASS", "미검출", "오검출"])
    if choice in ["HOLD", "PASS"]:
        result = result[result["Interlock"]==choice]
    elif choice == "미검출":
        result = result[(actual==1)&(pred==0)]
    elif choice == "오검출":
        result = result[(actual==0)&(pred==1)]
    st.dataframe(result, width="stretch")
    st.download_button("판정 CSV", result.to_csv(index=False).encode("utf-8-sig"), "judgment.csv")

elif page == "Target 예측":
    st.caption("공정 완료 직후의 센서·공정전 계측값을 입력합니다. POST 측정값은 필요하지 않습니다.")
    inp = {}
    with st.form("manual"):
        cols = st.columns(3)
        for i, c in enumerate(features):
            with cols[i%3]:
                if c in CAT:
                    inp[c] = st.selectbox(c, train[c].dropna().unique().tolist())
                else:
                    inp[c] = st.number_input(c, value=float(train[c].median()), format="%.3f")
        submitted = st.form_submit_button("예측")
    if submitted:
        X = pd.DataFrame([inp])
        out = predict_all(X, features, specs, classifiers, regressors).iloc[0]
        a, b, c = st.columns(3)
        a.metric("예상 증착량 (Å)", f'{out["Depo_THK_VM"]:.2f}')
        b.metric("예상 Particle 증가량", f'{out["Particle_VM"]:.2f}')
        c.metric("모의 Interlock", out["Interlock"])
        st.dataframe(out.to_frame("Prediction"))
        outside = [c for c in features if c in NUM and not train[c].min() <= inp[c] <= train[c].max()]
        if outside:
            st.warning("Train 범위 외 입력: "+", ".join(outside)+" / 예측 신뢰도 확인 필요")

elif page == "실시간 FDC":
    st.warning("실제 장비 연결이 아닌 Test wafer 시간순 재생입니다. HOLD는 모의 Interlock입니다.")
    replay = pd.concat([test[["LOT","WF","Time"]+NUM+TARGETS+["Total_y"]], predict_all(test, features, specs, classifiers, regressors)], axis=1).reset_index(drop=True)
    monitor_options = [c for c in NUM if train[c].std()>0]
    defaults = [c for c in ["RF reflect Power Max", "etch RF reflect power", "pre clean chemical flow rate"] if c in monitor_options]
    monitor = st.multiselect("FDC 감시 변수", monitor_options, default=defaults)
    limits = sensor_limits(train, monitor)
        # FDC 재생 상태 초기화

    if "fdc_pos" not in st.session_state:
        st.session_state.fdc_pos = 0

    if "fdc_play" not in st.session_state:
        st.session_state.fdc_play = False

    if "fdc_hold_pos" not in st.session_state:
        st.session_state.fdc_hold_pos = None


    # 1초 단위 화면 갱신

    @st.fragment(run_every=1)
    def fdc():

        a, b, c, d = st.columns(4)

        # 재생 및 HOLD 확인 후 재개

        if a.button("재생 / 재개"):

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


        # 수동 일시정지

        if b.button("일시정지"):

            st.session_state.fdc_play = False


        # 다음 Wafer 수동 이동

        if c.button("다음 Wafer"):

            st.session_state.fdc_pos = min(
                st.session_state.fdc_pos + 1,
                len(replay) - 1
            )

            st.session_state.fdc_play = False

            st.session_state.fdc_hold_pos = None


        # 초기화

        if d.button("초기화"):

            st.session_state.fdc_pos = 0

            st.session_state.fdc_play = False

            st.session_state.fdc_hold_pos = None


        # 현재 Wafer 정보

        i = min(
            st.session_state.fdc_pos,
            len(replay) - 1
        )

        row = replay.iloc[i]


        # 진행 상태 표시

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


        # 주요 예측값 표시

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


        # FDC 재생 상태 표시

        if st.session_state.fdc_play:

            st.info("FDC Monitoring: RUNNING")

        else:

            st.warning("FDC Monitoring: PAUSED")


        # 센서별 이상 감지

        st.subheader("Sensor Monitoring")

        status = sensor_status(
            row,
            limits
        )

        st.dataframe(
            status,
            use_container_width=True
        )


        # 최근 50개 Wafer

        history = replay.iloc[
            max(0, i - 49):i + 1
        ]


        # Thickness Monitoring

        st.subheader("Thickness Monitoring")

        st.line_chart(
            history[["Depo_THK_VM"]]
        )


        # Particle Monitoring

        st.subheader("Particle Monitoring")

        st.line_chart(
            history[["Particle_VM"]]
        )


        # FDC 판정 이력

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


        # PASS 상태에서만 다음 Wafer 자동 진행

        if (

            st.session_state.fdc_play

            and row["Interlock"] == "PASS"

            and i < len(replay) - 1

        ):

            st.session_state.fdc_pos = i + 1

        else:

            st.session_state.fdc_play = False


    fdc()
