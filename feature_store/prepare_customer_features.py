"""Create the Feast Parquet source from the prepared OlistGuard dataset.

The input must contain customer_id, is_fraud's model feature columns, and either
an event_timestamp or an order timestamp. The script intentionally fails loudly
when customer-level identifiers/timestamps are unavailable: Feast must not be
materialized from fabricated keys or timestamps.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [
    ROOT / "dvc_pipeline" / "data" / "train_fraud.parquet",
    ROOT.parent / "common" / "data" / "train_fraud.parquet",
    ROOT / "common" / "data" / "train_fraud.parquet",
]

def main():
    source = next((p for p in CANDIDATES if p.exists()), None)
    if source is None:
        raise FileNotFoundError(
            "Не найден train_fraud.parquet. Сначала подготовьте common/data "
            "и выполните dvc repro из dvc_pipeline."
        )
    df = pd.read_parquet(source)
    if "customer_id" not in df:
        raise ValueError("Для Feast необходим customer_id в train_fraud.parquet.")
    time_col = next((c for c in ("event_timestamp", "order_purchase_timestamp", "order_timestamp") if c in df), None)
    if time_col is None:
        raise ValueError("Для Feast необходим event_timestamp или order timestamp.")
    df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    df = df.dropna(subset=["customer_id", time_col]).copy()
    if df.empty:
        raise ValueError("После очистки не осталось строк с customer_id и timestamp.")
    payment = pd.to_numeric(df.get("total_payment_value", 0), errors="coerce")
    installments = pd.to_numeric(df.get("max_installments", 0), errors="coerce")
    credit = pd.to_numeric(df.get("has_credit_card", 0), errors="coerce")
    df["_payment"] = payment
    df["_installments"] = installments
    df["_credit"] = credit
    df = df.sort_values(time_col)
    # A point-in-time customer snapshot per source event.
    grouped = df.groupby("customer_id", sort=False)
    out = pd.DataFrame({
        "customer_id": df["customer_id"].astype(str),
        "event_timestamp": df[time_col],
        "created_timestamp": df[time_col],
        "prior_orders_last_7d": grouped.cumcount().astype("int64"),
        "avg_payment_value": grouped["_payment"].transform(lambda s: s.expanding().mean()).fillna(0).astype("float32"),
        "max_installments_hist": grouped["_installments"].cummax().fillna(0).astype("int64"),
        "credit_card_ratio": grouped["_credit"].transform(lambda s: s.expanding().mean()).fillna(0).astype("float32"),
    })
    # Keep one latest row per customer for online materialization.
    out = out.sort_values("event_timestamp").drop_duplicates("customer_id", keep="last")
    target = ROOT / "feature_store" / "data" / "customer_features.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(target, index=False)
    print(f"Saved {len(out):,} customer feature rows to {target}")

if __name__ == "__main__":
    main()
