"""Fast DuckDB-based preprocessing for KKBox churn CSVs -> Parquet."""

from pathlib import Path

import duckdb

from src.config import DATA_DIR


def preprocess_kkbox(
    data_dir: Path = DATA_DIR,
    output_path: Path | None = None,
    cutoff_date: int = 20170331,
) -> Path:
    """Aggregate KKBox CSVs using DuckDB and save as a single Parquet file.

    Args:
        data_dir: Directory containing train_v2.csv, members_v3.csv,
            transactions_v2.csv, and user_logs_v2.csv.
        output_path: Destination Parquet file path.
        cutoff_date: YYYYMMDD integer cutoff to prevent future data leakage.

    Returns:
        Path to the generated Parquet file.
    """
    if output_path is None:
        output_path = data_dir / "processed" / "kkbox_aggregated.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    train_csv = (data_dir / "train_v2.csv").as_posix()
    members_csv = (data_dir / "members_v3.csv").as_posix()
    tx_csv = (data_dir / "transactions_v2.csv").as_posix()
    logs_csv = (data_dir / "user_logs_v2.csv").as_posix()
    out_posix = output_path.as_posix()

    con = duckdb.connect(database=":memory:")
    query = f"""
    COPY (
        WITH tx_agg AS (
            SELECT
                msno,
                COUNT(*) AS tx_count,
                SUM(actual_amount_paid) AS total_amount_paid,
                AVG(payment_plan_days) AS avg_plan_days,
                SUM(is_auto_renew) AS auto_renew_count,
                SUM(is_cancel) AS cancel_count,
                MAX(transaction_date) AS last_tx_date,
                MAX(membership_expire_date) AS last_expire_date
            FROM read_csv_auto('{tx_csv}')
            WHERE transaction_date <= {cutoff_date}
            GROUP BY msno
        ),
        logs_agg AS (
            SELECT
                msno,
                COUNT(*) AS active_days,
                SUM(num_25) AS total_num_25,
                SUM(num_50) AS total_num_50,
                SUM(num_75) AS total_num_75,
                SUM(num_985) AS total_num_985,
                SUM(num_100) AS total_num_100,
                SUM(num_unq) AS total_num_unq,
                SUM(total_secs) AS total_listening_secs,
                MAX(date) AS last_active_date
            FROM read_csv_auto('{logs_csv}')
            WHERE date <= {cutoff_date}
            GROUP BY msno
        )
        SELECT
            t.msno,
            t.is_churn,
            m.city,
            m.bd AS age,
            m.gender,
            m.registered_via,
            m.registration_init_time,
            COALESCE(tx.tx_count, 0) AS tx_count,
            COALESCE(tx.total_amount_paid, 0) AS total_amount_paid,
            COALESCE(tx.avg_plan_days, 0) AS avg_plan_days,
            COALESCE(tx.auto_renew_count, 0) AS auto_renew_count,
            COALESCE(tx.cancel_count, 0) AS cancel_count,
            tx.last_tx_date,
            tx.last_expire_date,
            COALESCE(l.active_days, 0) AS active_days,
            COALESCE(l.total_num_25, 0) AS total_num_25,
            COALESCE(l.total_num_50, 0) AS total_num_50,
            COALESCE(l.total_num_75, 0) AS total_num_75,
            COALESCE(l.total_num_985, 0) AS total_num_985,
            COALESCE(l.total_num_100, 0) AS total_num_100,
            COALESCE(l.total_num_unq, 0) AS total_num_unq,
            COALESCE(l.total_listening_secs, 0) AS total_listening_secs,
            l.last_active_date
        FROM read_csv_auto('{train_csv}') t
        LEFT JOIN read_csv_auto('{members_csv}') m ON t.msno = m.msno
        LEFT JOIN tx_agg tx ON t.msno = tx.msno
        LEFT JOIN logs_agg l ON t.msno = l.msno
    ) TO '{out_posix}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """
    con.execute(query)
    con.close()
    return output_path


if __name__ == "__main__":
    out = preprocess_kkbox()
    print(f"Saved aggregated Parquet to: {out}")
