"""Build synthetic test files from the demo stream (new_transactions.csv).
Usage: python make_test_data.py .   (run from the app folder)"""
import sys, os
import numpy as np
import pandas as pd

app = sys.argv[1]
src = pd.read_csv(os.path.join(app, 'new_transactions.csv'), dtype=str, keep_default_na=False)
out = os.path.join(app, 'test_data')
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(7)

# 1a. A few broken values that the ORIGINAL app silently scores (blanks, zero, negatives).
# Rows chosen include real needs_review=1 cases, so the harm is visible.
bad = src.copy()
need = bad.index[bad['needs_review'] == '1'].tolist()
edits = [
    (need[0], 'amount', ''),                     # amount missing
    (need[1], 'customer_typical_amount', ''),    # typical amount missing
    (need[2], 'account_age_days', ''),           # account age missing
    (need[4], 'transactions_last_hour', ''),     # velocity missing
    (20, 'minutes_since_previous', '-15'),       # negative time gap
    (35, 'amount', '-42.10'),                    # negative amount (refund sent to wrong feed)
    (50, 'account_age_days', '-3'),              # negative age
    (65, 'amount', ''),
    (80, 'transactions_last_hour', '2.5'),       # not a whole number
]
for r, c, v in edits:
    bad.loc[r, c] = v
bad.loc[95, 'transaction_id'] = bad.loc[94, 'transaction_id']   # duplicate ID
bad.to_csv(os.path.join(out, '1a_bad_values.csv'), index=False)

# 1b. Typical amount of 0 (new customer with no history) -> original crashes mid-stream.
zero = src.copy()
zero.loc[need[3], 'customer_typical_amount'] = '0'
zero.to_csv(os.path.join(out, '1b_zero_typical_amount.csv'), index=False)

# 1c. One amount exported with a thousands separator -> whole column becomes text.
txt = src.copy()
big = txt.index[txt['amount'].astype(float) > 1000][0]
txt.loc[big, 'amount'] = f"{float(txt.loc[big, 'amount']):,.2f}"
txt.to_csv(os.path.join(out, '1c_text_in_amount.csv'), index=False)

# 1d. Export with a renamed column and no answer key (what live data looks like).
ren = src.drop(columns=['needs_review']).rename(columns={'account_age_days': 'account_age'})
ren.to_csv(os.path.join(out, '1d_missing_column.csv'), index=False)

# 1e. Broken export: amount blank on 40% of rows.
brk = src.copy()
idx = rng.choice(len(brk), int(0.4 * len(brk)), replace=False)
brk.loc[idx, 'amount'] = ''
brk.to_csv(os.path.join(out, '1e_broken_export.csv'), index=False)

# 2a. Sign-up promotion: 40% of transactions now come from brand-new accounts (all legitimate).
promo = src.copy()
idx = rng.choice(promo.index[promo['needs_review'] == '0'], 240, replace=False)
promo.loc[idx, 'account_age_days'] = rng.integers(1, 30, len(idx)).astype(str)
promo.loc[idx, 'transaction_id'] = [f'PR-{i:04d}' for i in idx]
promo.to_csv(os.path.join(out, '2a_drift_signup_promo.csv'), index=False)

# 2b. Feed bug: the "typical amount" field is overwritten with the current amount.
feed = src.copy()
feed['customer_typical_amount'] = feed['amount']
feed.to_csv(os.path.join(out, '2b_drift_feed_bug.csv'), index=False)

for f in sorted(os.listdir(out)):
    print(f, len(pd.read_csv(os.path.join(out, f))))
