"""Fetch market and DART financial data into the panel's input schema."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pandas as pd

from .panel import FINANCIALS, KEY, MARKET, STATEMENT_COLUMNS, canonical_company, numeric, quarterly_flows


REPORT_CODES = {1: "11013", 2: "11012", 3: "11014", 4: "11011"}
ACCOUNT_IDS = {
    "ifrs-full_Assets": "assets", "ifrs-full_CurrentAssets": "current_assets",
    "ifrs-full_NoncurrentAssets": "noncurrent_assets", "ifrs-full_Liabilities": "liabilities",
    "ifrs-full_Equity": "equity", "ifrs-full_Revenue": "sales",
    "ifrs-full_ProfitLoss": "net_income", "dart_OperatingIncomeLoss": "operating_profit",
}
ACCOUNT_NAMES = {
    **STATEMENT_COLUMNS, "수익(매출액)": "sales", "영업수익": "sales",
    "당기순이익(손실)": "net_income", "분기순이익": "net_income",
    "분기순이익(손실)": "net_income", "영업이익(손실)": "operating_profit",
}


def market_quarters(daily, company, start_year, end_year):
    daily = daily.sort_index()
    quarterly = daily.resample("QE").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum",
    }).dropna(subset=["Close"])
    quarter = quarterly.index.to_period("Q").asi8
    consecutive = pd.Series(quarter, index=quarterly.index).diff().eq(1)
    quarterly["market_return"] = quarterly["Close"].pct_change(fill_method=None).where(consecutive)
    quarterly["company"] = company
    quarterly["year"] = quarterly.index.year
    quarterly["quarter"] = quarterly.index.quarter
    quarterly = quarterly.rename(columns={name: name.lower() for name in ("Open", "High", "Low", "Close", "Volume")})
    return quarterly.loc[quarterly["year"].between(start_year, end_year), KEY + MARKET].reset_index(drop=True)


def financial_row(statement):
    if statement is None or statement.empty:
        return {}
    statement = statement.loc[statement["sj_div"].isin(["BS", "IS", "CIS"])].copy()
    account_names = statement["account_nm"].str.replace(r"\s+", "", regex=True)
    by_id = statement["account_id"].map(ACCOUNT_IDS)
    statement["field"] = by_id.fillna(account_names.map(ACCOUNT_NAMES))
    statement["amount"] = numeric(statement["thstrm_amount"])
    statement["priority"] = by_id.isna().astype(int) * 2 + statement["sj_div"].eq("CIS").astype(int)
    known = statement.dropna(subset=["field", "amount"]).sort_values("priority", kind="stable")
    return known.drop_duplicates("field").set_index("field")["amount"].to_dict()


def collect(companies, start_year, end_year, source, output_dir, dart_key=None, statement_type="CFS"):
    if start_year > end_year:
        raise ValueError("Start year must be on or before end year")
    if source in {"financials", "both"} and not dart_key:
        raise ValueError("DART_API_KEY is required for financial collection")
    import FinanceDataReader as fdr

    listing = fdr.StockListing("KRX")
    tickers = {}
    for name in companies:
        company = canonical_company(name)
        match = listing.loc[listing["Name"].eq(company), "Code"]
        if len(match) != 1:
            raise ValueError(f"Expected one current KRX match for {company!r}, found {len(match)}")
        tickers[company] = str(match.iloc[0]).zfill(6)

    tables = {}
    if source in {"market", "both"}:
        slices = [
            market_quarters(
                fdr.DataReader(ticker, f"{start_year - 1}-10-01", f"{end_year}-12-31"),
                company, start_year, end_year,
            )
            for company, ticker in tickers.items()
        ]
        tables["market"] = pd.concat(slices, ignore_index=True)
    if source in {"financials", "both"}:
        import OpenDartReader

        try:
            with redirect_stdout(StringIO()):
                dart = OpenDartReader(dart_key)
        except Exception:
            raise RuntimeError("Could not initialize OpenDART. Check DART_API_KEY and connectivity.") from None
        rows = []
        for company, ticker in tickers.items():
            for year in range(start_year, end_year + 1):
                for quarter, code in REPORT_CODES.items():
                    try:
                        with redirect_stdout(StringIO()):
                            statement = dart.finstate_all(ticker, year, reprt_code=code, fs_div=statement_type)
                        values = financial_row(statement)
                    except Exception:
                        raise RuntimeError(f"DART request failed for {company} {year} Q{quarter}") from None
                    rows.append(dict(company=company, year=year, quarter=quarter, **values))
        financials = pd.DataFrame(rows).reindex(columns=KEY + FINANCIALS)
        if financials[FINANCIALS].isna().all().all():
            raise RuntimeError("OpenDART returned no financial data. Check DART_API_KEY, years and statement type.")
        tables["financials"] = quarterly_flows(financials)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    return tables
