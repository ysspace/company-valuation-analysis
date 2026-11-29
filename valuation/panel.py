"""Prepare company-quarter data from the original archive or fresh collections."""

from io import BytesIO
from pathlib import Path
import unicodedata
from zipfile import ZipFile

import numpy as np
import pandas as pd


KEY = ["company", "year", "quarter"]
BALANCE = ["assets", "current_assets", "noncurrent_assets", "liabilities", "equity"]
FLOWS = ["sales", "operating_profit", "net_income"]
FINANCIALS = BALANCE + FLOWS
MARKET = ["open", "high", "low", "close", "volume", "market_return"]
STATEMENT_COLUMNS = dict(zip(
    ["자산총계", "유동자산", "비유동자산", "부채총계", "자본총계", "매출액", "영업이익", "당기순이익"],
    FINANCIALS,
))
ALIASES = {
    "네이버": "NAVER", "엔에이치엔": "NHN", "디비하이텍": "DB하이텍",
    "엘엑스세미콘": "LX세미콘", "원익아이피에스": "원익IPS", "SCK": "SKC",
    "롯데에너지머터리얼즈": "롯데에너지머티리얼즈", "일진머티리얼즈": "롯데에너지머티리얼즈",
    "솔트록스": "솔트룩스", "테스나": "두산테스나", "ICD": "아이씨디",
}


def canonical_company(value):
    normalized = unicodedata.normalize("NFC", str(value)).strip()
    return ALIASES.get(normalized, normalized)


def numeric(values):
    return pd.to_numeric(values.astype("string").str.replace(",", "", regex=False), errors="coerce")


def csv_bytes(data):
    for codec in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(BytesIO(data), encoding=codec)
        except UnicodeDecodeError:
            continue
    raise ValueError("CSV must use UTF-8 or CP949 encoding")


def archive_file(archive, filename):
    for item in archive.infolist():
        name = item.filename
        if not item.flag_bits & 2048:
            try:
                name = name.encode("cp437").decode("utf-8")
            except UnicodeError:
                pass
        if "__MACOSX" in name.split("/"):
            continue
        if unicodedata.normalize("NFC", name.rsplit("/", 1)[-1]) == filename:
            return archive.read(item)
    raise FileNotFoundError(filename)


def quarterly_flows(financial):
    """Convert annual Q4 flow values to standalone Q4 figures."""
    financial = financial.copy()
    if financial.duplicated(KEY).any():
        raise ValueError("Financials contain duplicate company-quarter keys")
    first_three = financial.loc[financial["quarter"].between(1, 3)]
    subtotal = first_three.groupby(["company", "year"])[FLOWS].sum(min_count=3)
    annual = financial.loc[financial["quarter"].eq(4)]
    keys = pd.MultiIndex.from_frame(annual[["company", "year"]])
    financial.loc[annual.index, FLOWS] = annual[FLOWS].to_numpy() - subtotal.reindex(keys).to_numpy()
    return financial


def legacy_market(raw):
    period = raw["Date"].str.extract(r"(\d{4})\s*Q([1-4])")
    result = raw.rename(columns={
        "기업명": "company", "Open": "open", "High": "high", "Low": "low",
        "Close": "close", "Volume": "volume", "Return": "market_return",
    }).copy()
    result["year"], result["quarter"] = period[0].astype(int), period[1].astype(int)
    result = result[KEY + MARKET].sort_values(KEY)
    # A daily mean from some archive exports is not a quarterly return.
    group = result.groupby("company")
    quarter_id = result["year"] * 4 + result["quarter"]
    consecutive = quarter_id.groupby(result["company"]).diff().eq(1)
    result["market_return"] = group["close"].pct_change(fill_method=None).where(consecutive)
    return result


def legacy_financials(raw):
    result = raw.rename(columns={"기업명": "company", "사업연도": "year", "분기": "quarter", **STATEMENT_COLUMNS})
    # The archived SCK financial rows came from a different issuer's ticker.
    result = result.loc[~result["company"].map(canonical_company).eq("SKC"), KEY + FINANCIALS].copy()
    result["company"] = result["company"].map(canonical_company)
    result["year"] = result["year"].astype(int)
    result["quarter"] = result["quarter"].astype(str).str.extract(r"([1-4])", expand=False).astype(int)
    for column in FINANCIALS:
        result[column] = numeric(result[column])
    return quarterly_flows(result)


def patent_summary(raw):
    result = raw.rename(columns={"기업명": "company", "년도": "year", "분기": "quarter"})[KEY].copy()
    result["company"] = result["company"].map(canonical_company)
    result["quarter"] = result["quarter"].astype(str).str.extract(r"([1-4])", expand=False)
    result = result.dropna(subset=KEY).astype({"year": int, "quarter": int})
    return result.groupby(KEY).size().rename("patent_filings").reset_index()


def review_summary(raw):
    result = raw.rename(columns={"회사": "company", "별점": "rating"}).copy()
    date = result["작성일"].str.extract(r"(?P<year>\d{4})\s*\.\s*(?P<month>\d{1,2})").astype(float)
    result["year"] = date["year"]
    result["quarter"] = ((date["month"] - 1) // 3 + 1).where(date["month"].between(1, 12))
    result["company"] = result["company"].map(canonical_company)
    result["rating"] = numeric(result["rating"]).where(lambda values: values.between(1, 5))
    text_columns = ["요약", "장점", "단점", "경영진 의견"]
    lengths = [
        result[column].fillna("").str.replace(r"\s+", " ", regex=True).str.strip().str.len()
        for column in text_columns
    ]
    result["text_length"] = pd.concat(lengths, axis=1).sum(axis=1).replace(0, np.nan)
    result = result.dropna(subset=KEY).astype({"year": int, "quarter": int})
    return result.groupby(KEY, as_index=False).agg(
        review_count=("company", "size"), mean_review_rating=("rating", "mean"),
        mean_review_length=("text_length", "mean"),
    )


def prepare(archive_path, output, market_path=None, financials_path=None):
    with ZipFile(archive_path) as archive:
        market = (
            pd.read_csv(market_path) if market_path
            else legacy_market(csv_bytes(archive_file(archive, "기업분기데이터.csv")))
        )
        finance = (
            pd.read_csv(financials_path) if financials_path
            else legacy_financials(pd.read_excel(BytesIO(archive_file(archive, "분기요약재무제표.xlsx"))))
        )
        patents = patent_summary(csv_bytes(archive_file(archive, "특허데이터.csv")))
        reviews = review_summary(csv_bytes(archive_file(archive, "통합된기업최종필터링.csv")))
    market["company"] = market["company"].map(canonical_company)
    finance["company"] = finance["company"].map(canonical_company)
    panel = finance.merge(market, how="left", on=KEY, validate="one_to_one")
    for aggregate in (patents, reviews):
        panel = panel.merge(aggregate, on=KEY, how="left", validate="one_to_one")
    panel = panel.sort_values(KEY).replace([np.inf, -np.inf], np.nan)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(output, index=False)
    return panel
