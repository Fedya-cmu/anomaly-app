# Transaction Monitor — robust version

Modified copy of the Anomaly Detection App. The trained model (`model.joblib`) is unchanged.

Two protections were added to `app.py`:

1. **Input data gate.** Every transaction is checked before scoring (required columns present;
   values present, numeric, and possible). A bad row is never scored and never shown as "ok" —
   it is held for a manual check with the exact reason. If more than 20% of a file is bad, or a
   required column is missing, nothing is scored and the user is told how to fix the export.
2. **Review-rate and drift monitor.** The cutoff comes from historical scores, so "send 4% to
   review" only holds while new data looks like history. After 100+ transactions the app compares
   the actual review count with the target (99% binomial range, plus a ±50% practical threshold)
   and explains which inputs shifted, the workload impact, and what to do.

## Test files (`test_data/`, synthetic, built from the demo stream)

Open the **Live stream** tab → **Upload a CSV** → choose a file → **Start the stream**.

| File | What it simulates | Protection |
|---|---|---|
| `1a_bad_values.csv` | 10 blank / negative / non-integer values + a duplicate ID | 1 |
| `1b_zero_typical_amount.csv` | customer's typical amount = 0 (original crashes) | 1 |
| `1c_text_in_amount.csv` | amount exported as "1,448.41" (original crashes) | 1 |
| `1d_missing_column.csv` | renamed column, no answer key (original crashes) | 1 |
| `1e_broken_export.csv` | amount blank on 40% of rows (original says "Done") | 1 |
| `2a_drift_signup_promo.csv` | 40% of transactions from brand-new accounts | 2 |
| `2b_drift_feed_bug.csv` | typical amount overwritten with the current amount | 2 |

To reproduce the original app's behaviour, replace `new_transactions.csv` in the original
app with one of these files and run its stream.
