"""Explore the bundled company data and held-out revenue forecasts."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st


DATA = Path(__file__).resolve().parent / "data"
MODEL_NAMES = {
    "baseline": "직전 분기 매출 유지",
    "global": "전체 기업 CatBoost",
    "cluster": "기업 군집별 CatBoost",
}

st.set_page_config(page_title="기업가치 예측분석", layout="wide")
st.title("기업가치 예측분석")
st.write("재무·주가·특허·리뷰 집계 데이터를 활용해 다음 분기 매출을 예측합니다.")

panel = pd.read_csv(DATA / "company_quarter.csv")
predictions = pd.read_csv(DATA / "holdout_predictions.csv")
metrics = json.loads((DATA / "holdout_metrics.json").read_text(encoding="utf-8"))

company = st.selectbox("기업", sorted(panel["company"].unique()))
overview, forecast = st.tabs(["분기 데이터", f"{metrics['test_year']}년 예측 평가"])

with overview:
    history = panel.loc[panel["company"].eq(company)].copy()
    history["분기"] = history["year"].astype(str) + " Q" + history["quarter"].astype(str)
    history["매출 (억원)"] = history["sales"] / 100_000_000
    st.line_chart(history, x="분기", y="매출 (억원)", x_label="분기")
    display = history[["분기", "매출 (억원)", "market_return", "patent_filings", "review_count"]].rename(columns={
        "market_return": "분기 주가 수익률", "patent_filings": "특허 출원 집계", "review_count": "리뷰 집계",
    })
    st.dataframe(display, hide_index=True)

with forecast:
    model = st.selectbox("예측 방식", list(MODEL_NAMES), format_func=MODEL_NAMES.get)
    company_rows = predictions.loc[predictions["company"].eq(company)].copy()
    if company_rows.empty:
        st.info("이 기업은 평가 연도에 비교할 수 있는 연속 매출 관측치가 없습니다.")
    else:
        company_rows["목표 분기"] = company_rows["target_year"].astype(str) + " Q" + company_rows["target_quarter"].astype(str)
        company_rows["실제 매출 (억원)"] = company_rows["next_sales"] / 100_000_000
        company_rows["예측 매출 (억원)"] = company_rows[f"{model}_sales"] / 100_000_000
        st.line_chart(company_rows, x="목표 분기", y=["실제 매출 (억원)", "예측 매출 (억원)"])
        st.dataframe(company_rows[["목표 분기", "실제 매출 (억원)", "예측 매출 (억원)"]], hide_index=True)
    st.subheader("전체 평가 표본")
    comparison = [
        {
            "방식": MODEL_NAMES[name], "MAE (억원)": values["mae_krw"] / 100_000_000,
            "RMSE (억원)": values["rmse_krw"] / 100_000_000, "R²": values["r2"],
        }
        for name, values in metrics["models"].items()
    ]
    st.dataframe(pd.DataFrame(comparison).round(3), hide_index=True)
    st.caption(f"학습 {metrics['training_rows']}건 · 평가 {metrics['test_rows']}건 · 대상 {metrics['test_companies']}개 기업")
