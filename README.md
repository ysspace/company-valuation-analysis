# 기업가치 예측분석

재무제표, 주가, 특허 출원, 기업 리뷰에서 분기별 지표를 만들고 **다음 분기 매출 성장률과 매출액**을 예측한 텍스트마이닝 수업 프로젝트입니다. 예측값은 매출을 나타냅니다. 주가 수익률은 입력 지표로 사용합니다.

[최종 발표자료 PDF](docs/company-valuation-final-presentation.pdf) · [텍스트마이닝 제안 발표 PDF](docs/text-mining-proposal.pdf) · [EDA 노트북](notebooks/01_exploratory_analysis.ipynb)

## 데이터 수집과 분석

| 단계 | 처리 내용 | 코드 |
| --- | --- | --- |
| 수집 | FinanceDataReader의 일별 OHLCV를 분기로 집계하고 OpenDART 재무제표를 분기별로 수집 | [valuation/collect.py](valuation/collect.py) |
| 전처리 | 기업명을 표준화하고 4분기 매출·영업이익·순이익을 연간 누계에서 환산. 특허 출원 수와 리뷰 건수·평균 별점·본문 평균 길이를 집계 | [valuation/panel.py](valuation/panel.py) |
| 결합 | 기업·연도·분기를 키로 재무, 주가, 특허, 리뷰를 결합. 중복 키를 검사하고 미관측값은 결측으로 유지 | [data/company_quarter.csv](data/company_quarter.csv) |
| 평가 | 다음 분기 매출의 로그 변화량을 CatBoost로 예측한 뒤 매출액으로 환산. 전체 모델, K-means 군집별 모델, 직전 매출 유지 기준을 비교 | [valuation/model.py](valuation/model.py) |
| 시각화 | 기업별 매출 추이와 지표를 조회하고 2024년 예측과 실제를 비교 | [app.py](app.py) |

## 2024년 예측 결과

2021~2024년 29개 기업의 464개 분기 관측치를 구성했습니다. 연속된 두 분기에 유효한 매출이 있는 행을 사용했고, 목표 분기가 2024년 이전인 308건으로 학습하고 2024년 113건으로 평가했습니다. 군집 프로필은 학습 구간에서 계산했습니다. 30건 미만 군집이나 학습 중 관찰되지 않은 기업의 예측에는 전체 모델을 사용합니다.

| 방식 | MAE (억원) | RMSE (억원) | R² | 상승·하락 방향 일치율 |
| --- | ---: | ---: | ---: | ---: |
| 직전 분기 매출 유지 | 639.4 | 1,582.7 | 0.9952 | — |
| 전체 기업 CatBoost | **593.4** | **1,136.9** | **0.9975** | 55.8% |
| 기업 군집별 CatBoost | 611.0 | 1,307.2 | 0.9967 | **57.5%** |

전체 CatBoost의 매출 MAE는 직전 매출 유지 기준 대비 약 7.2% 낮았습니다. 훈련·평가 표본과 기업별 예측값은 [평가 지표](data/holdout_metrics.json)와 [2024년 예측표](data/holdout_predictions.csv)에서 확인할 수 있습니다. 매출 유지 기준은 상승·하락을 예측하지 않아 방향 일치율 비교에서 표기하지 않았습니다.

## 실행

Python 3.12에서 확인했습니다. 저장소 루트에서 실행합니다.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

동봉한 집계 데이터로 모델을 다시 학습하고 평가하려면 아래 명령을 실행합니다.

```bash
python -m valuation evaluate --panel data/company_quarter.csv --test-year 2024
```

### 금융 수집부터 재구성

`collect`의 `--source`는 `market`, `financials`, `both`를 지원합니다. 재무 수집에는 발급받은 OpenDART 키를 `DART_API_KEY` 환경 변수에 설정합니다. 기본 재무제표는 연결입니다. 개별 재무제표가 필요한 기업은 `--statement-type OFS`로 수집할 수 있습니다. 분기 집계는 12월 결산 기업을 가정합니다.

```bash
python -m pip install -r requirements-collect.txt
python -m valuation collect --source both --companies NAVER 카카오 --start-year 2021 --end-year 2024
python -m valuation prepare --archive "path/to/데이터파일.zip" --market outputs/collected/market.csv --financials outputs/collected/financials.csv
python -m valuation evaluate --panel outputs/company_quarter.csv --test-year 2024
```

`prepare`는 원본 수업 데이터 ZIP을 로컬에서 읽으며, 지정된 시장·재무 CSV가 있으면 그 표를 사용합니다. 원본 자료 없이 재평가할 때는 저장소의 `data/company_quarter.csv`를 사용합니다. 외부 API 호출에는 네트워크와 유효한 키가 필요합니다. [FinanceDataReader](https://github.com/FinanceData/FinanceDataReader) · [OpenDartReader](https://github.com/FinanceData/OpenDartReader)

## 데이터 처리와 평가 범위

- 원본 재무표의 4분기 칸에는 연간 누계가 있어, 앞선 세 분기를 모두 확인할 수 있을 때 차감했습니다. 분기 주가 수익률은 연속 분기의 종가 대비로 계산했습니다.
- 원본 수집 노트북에서 `SCK`에 지정한 종목코드 `091970`은 나노캠텍입니다. 따라서 기존 SKC 재무행 16건을 공개 평가 표본에서 제외했습니다. 새 수집은 KRX 상장명으로 종목을 조회합니다. [KRX 공시](https://kind.krx.co.kr/external/2026/05/26/000525/20260526001273/70764.htm)
- 공개 코드에서는 원문 리뷰, 원본 특허 파일, 인증 정보 대신 기업별 분기 집계를 사용합니다. 수업 자료의 감성·토픽·SHAP 분석은 발표 PDF에서 확인할 수 있습니다. 공개 평가를 다시 실행하기 위해 고정 CatBoost 설정과 요약 특성을 사용했습니다. 위 표의 수치는 공개 코드에서 재산출한 결과입니다.
- 이 결과는 과거 데이터의 시계열 비교입니다. 공시 시차, 특허 공개 지연, 데이터 정정 이력까지 반영한 실시간 시점 기준 평가는 수행하지 않았습니다.
