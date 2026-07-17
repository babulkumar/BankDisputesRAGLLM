"""
Deterministic "business system" tools the agent can call. In a real bank these
would hit a core banking API / case management system; here they read from
local CSV files so the whole demo runs on localhost with no external
dependencies.
"""
import os
from datetime import datetime, timedelta

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TRANSACTIONS_PATH = os.path.join(DATA_DIR, "transactions.csv")
DISPUTES_PATH = os.path.join(DATA_DIR, "dispute_history.csv")

_transactions_df = None
_disputes_df = None


def _load():
    global _transactions_df, _disputes_df
    if _transactions_df is None:
        _transactions_df = pd.read_csv(TRANSACTIONS_PATH)
    if _disputes_df is None:
        _disputes_df = pd.read_csv(DISPUTES_PATH)
    return _transactions_df, _disputes_df


def lookup_transaction(transaction_id: str) -> dict:
    """Look up a single transaction by ID."""
    transactions_df, _ = _load()
    row = transactions_df[transactions_df["transaction_id"].str.upper() == transaction_id.strip().upper()]
    if row.empty:
        return {"found": False, "error": f"No transaction found with ID '{transaction_id}'."}
    record = row.iloc[0].to_dict()
    record["found"] = True

    # Surface potential duplicates: same customer, merchant, amount, same date.
    dupes = transactions_df[
        (transactions_df["customer_id"] == record["customer_id"])
        & (transactions_df["merchant"] == record["merchant"])
        & (transactions_df["amount"] == record["amount"])
        & (transactions_df["date"] == record["date"])
        & (transactions_df["transaction_id"] != record["transaction_id"])
    ]
    record["possible_duplicate_transaction_ids"] = dupes["transaction_id"].tolist()
    return record


def get_customer_dispute_history(customer_id: str) -> dict:
    """Return prior disputes filed by a customer, and a count in the trailing 12 months."""
    transactions_df, disputes_df = _load()
    history = disputes_df[disputes_df["customer_id"].str.upper() == customer_id.strip().upper()]
    if history.empty:
        return {"customer_id": customer_id, "prior_disputes": [], "count_last_12_months": 0}

    records = history.to_dict(orient="records")
    # crude "last 12 months" count relative to the most recent transaction date in the data
    # (kept simple/deterministic for the demo instead of relying on wall-clock time)
    try:
        dates = pd.to_datetime(history["date_filed"])
        reference = dates.max()
        cutoff = reference - pd.Timedelta(days=365)
        count_recent = int((dates >= cutoff).sum())
    except Exception:
        count_recent = len(records)

    return {
        "customer_id": customer_id,
        "prior_disputes": records,
        "count_last_12_months": count_recent,
    }


def _add_business_days(start: datetime, business_days: int) -> datetime:
    current = start
    added = 0
    while added < business_days:
        current += timedelta(days=1)
        if current.weekday() < 5:  # Mon-Fri
            added += 1
    return current


def check_regulatory_deadline(transaction_date: str, dispute_filed_date: str, is_new_account: bool = False) -> dict:
    """
    Compute Regulation E style deadlines for an EFT dispute:
    - whether the dispute was filed within the 60-day statement/notice window
    - the date provisional credit is due (10 business days, or 20 if new account)
    - the date the investigation must conclude (45 calendar days, or 90 for extended cases)
    """
    try:
        txn_dt = datetime.strptime(transaction_date.strip(), "%Y-%m-%d")
        filed_dt = datetime.strptime(dispute_filed_date.strip(), "%Y-%m-%d")
    except ValueError:
        return {"error": "Dates must be in YYYY-MM-DD format."}

    days_between = (filed_dt - txn_dt).days
    within_60_day_window = days_between <= 60

    provisional_credit_days = 20 if is_new_account else 10
    provisional_credit_due = _add_business_days(filed_dt, provisional_credit_days)

    investigation_days = 90 if is_new_account else 45
    investigation_due = filed_dt + timedelta(days=investigation_days)

    return {
        "transaction_date": transaction_date,
        "dispute_filed_date": dispute_filed_date,
        "days_between_transaction_and_filing": days_between,
        "within_60_day_notice_window": within_60_day_window,
        "provisional_credit_due_date": provisional_credit_due.strftime("%Y-%m-%d"),
        "investigation_due_date": investigation_due.strftime("%Y-%m-%d"),
    }


def list_all_transactions() -> pd.DataFrame:
    transactions_df, _ = _load()
    return transactions_df.copy()
