import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import binom

st.set_page_config(page_title='Transaction Monitor', layout='wide')

# ---- load the trained model (made in the Colab notebook) ----
# The model is used exactly as delivered: no retraining, no changes.
bundle = joblib.load('model.joblib')
model = bundle['model']
history_scores = bundle['history_scores']
features = bundle['features']


def score(amount, typical, last_hour, gap, age):
    """Turn one transaction into the five features and return its anomaly score."""
    row = pd.DataFrame([{
        'log_amount': np.log1p(amount),
        'amount_ratio': amount / typical,
        'transactions_last_hour': last_hour,
        'log_gap': np.log1p(gap),
        'log_age': np.log1p(age),
    }])[features]
    return -model.score_samples(row)[0]


# =====================================================================
# PROTECTION 1 - input data gate
# The model will happily score a blank, a zero or a negative number and
# usually calls it "ok". So every transaction is checked BEFORE scoring.
# A row that fails is never scored and never shown as ok: it is held for
# a person to check by hand, with the exact reason.
# =====================================================================
ID_COL = 'transaction_id'
INPUT_COLS = ['amount', 'customer_typical_amount', 'transactions_last_hour',
              'minutes_since_previous', 'account_age_days']
REQUIRED_COLS = [ID_COL] + INPUT_COLS
LABELS = {
    'amount': 'amount',
    'customer_typical_amount': "customer's typical amount",
    'transactions_last_hour': 'transactions in the last hour',
    'minutes_since_previous': 'minutes since previous transaction',
    'account_age_days': 'account age (days)',
}
MISSING_TOKENS = {'', 'na', 'n/a', 'nan', 'null', 'none', '-'}
# If more than this share of a file is unusable, the problem is the export,
# not individual transactions, so the whole batch is stopped.
MAX_BAD_SHARE = 0.20


def check_row(raw):
    """Return a list of plain-English problems with one transaction (empty = usable)
    and the numeric values to score."""
    problems, vals = [], {}
    tid = str(raw.get(ID_COL, '')).strip()
    if tid.lower() in MISSING_TOKENS:
        problems.append('transaction ID is missing')
    for col in INPUT_COLS:
        text = str(raw.get(col, '')).strip()
        name = LABELS[col]
        if text.lower() in MISSING_TOKENS:
            problems.append(f'{name} is missing')
            continue
        try:
            v = float(text)
        except ValueError:
            problems.append(f"{name} is not a number ('{text}')")
            continue
        if not np.isfinite(v):
            problems.append(f"{name} is not a usable number ('{text}')")
            continue
        vals[col] = v
    a, t = vals.get('amount'), vals.get('customer_typical_amount')
    if a is not None and a <= 0:
        problems.append(f'amount is {a:g}; it must be more than $0')
    if t is not None and t <= 0:
        problems.append(f"customer's typical amount is {t:g}; it must be more than $0")
    h = vals.get('transactions_last_hour')
    if h is not None and (h < 0 or h != int(h)):
        problems.append(f'transactions in the last hour is {h:g}; it must be a whole number, 0 or more')
    g = vals.get('minutes_since_previous')
    if g is not None and g < 0:
        problems.append(f'minutes since previous transaction is {g:g}; it cannot be negative')
    d = vals.get('account_age_days')
    if d is not None and d < 0:
        problems.append(f'account age is {d:g} days; it cannot be negative')
    return problems, vals


def check_file(df):
    """Check the whole batch before streaming. Returns (problem table, list of reasons)."""
    rows = []
    seen = {}
    for i, raw in df.iterrows():
        problems, _ = check_row(raw)
        tid = str(raw[ID_COL]).strip()
        if tid and tid.lower() not in MISSING_TOKENS:
            if tid in seen:
                problems.append(f'duplicate transaction ID (same as file row {seen[tid] + 2})')
            else:
                seen[tid] = i
        if problems:
            rows.append({'file_row': i + 2, 'id': tid or '(blank)',
                         'problem': '; '.join(problems)})
    return pd.DataFrame(rows, columns=['file_row', 'id', 'problem'])


def read_transactions(source):
    """Read a CSV as text (so bad values can be reported exactly as written).
    Returns (dataframe, None) or (None, error message)."""
    try:
        df = pd.read_csv(source, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return None, 'The file is empty.'
    except (pd.errors.ParserError, UnicodeDecodeError) as e:
        return None, f'The file could not be read as a CSV ({type(e).__name__}).'
    except FileNotFoundError:
        return None, 'The demo file new_transactions.csv is missing from the app folder.'
    df.columns = [c.strip() for c in df.columns]
    if len(df) == 0:
        return None, 'The file has a header row but no transactions.'
    return df, None


# =====================================================================
# PROTECTION 2 - review-rate and drift monitor
# The cutoff is a percentile of PAST scores, so "send 4% to review" only
# holds if new transactions look like history. If they don't, the app
# keeps running but silently floods reviewers or lets anomalies through.
# =====================================================================
MIN_N_FOR_RATE_CHECK = 100     # too few transactions -> rate is just noise
RATE_TOLERANCE = 0.50          # ignore gaps smaller than +/-50% of the target


@st.cache_data
def history_features():
    try:
        h = pd.read_csv('history.csv')
    except FileNotFoundError:
        return None
    return pd.DataFrame({
        'amount': h['amount'],
        'amount_ratio': h['amount'] / h['customer_typical_amount'],
        'transactions_last_hour': h['transactions_last_hour'],
        'minutes_since_previous': h['minutes_since_previous'],
        'account_age_days': h['account_age_days'],
    })


DRIFT_NAMES = {
    'amount': ('amount', '${:,.0f}'),
    'amount_ratio': ("amount compared with the customer's usual amount", '{:.2f}x'),
    'transactions_last_hour': ('transactions in the last hour', '{:.0f}'),
    'minutes_since_previous': ('minutes since previous transaction', '{:.0f} min'),
    'account_age_days': ('account age', '{:.0f} days'),
}


def psi(hist, new):
    """Population stability index on history deciles (0 = same, >0.25 = big shift)."""
    edges = np.unique(np.quantile(hist, np.linspace(0, 1, 11)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    h = np.histogram(hist, edges)[0] / len(hist)
    n = np.histogram(new, edges)[0] / len(new)
    h, n = np.clip(h, 1e-4, None), np.clip(n, 1e-4, None)
    return float(np.sum((n - h) * np.log(n / h)))


def input_shifts(checked_rows):
    """Plain-English list of inputs that look different from history."""
    hist = history_features()
    if hist is None or len(checked_rows) < MIN_N_FOR_RATE_CHECK:
        return []
    new = pd.DataFrame(checked_rows)
    new['amount_ratio'] = new['amount'] / new['customer_typical_amount']
    notes = []
    for col, (name, fmt) in DRIFT_NAMES.items():
        hv, nv = hist[col].to_numpy(), new[col].to_numpy()
        top_share_new = pd.Series(nv).value_counts(normalize=True).iloc[0]
        top_share_hist = pd.Series(hv).value_counts(normalize=True).iloc[0]
        if top_share_new > 0.9 and top_share_hist < 0.5:
            stuck = pd.Series(nv).value_counts().index[0]
            notes.append(f'**{name}** is {fmt.format(stuck)} for {top_share_new:.0%} of transactions '
                         f'- in history no single value covers even half. This usually means a '
                         f'broken data feed, not real behaviour.')
        elif psi(hv, nv) > 0.25:
            notes.append(f'**{name}** has shifted: typical value {fmt.format(np.median(nv))} now '
                         f'vs {fmt.format(np.median(hv))} in history.')
    return notes


def rate_check(n, k, pct):
    """Compare the number flagged with what the slider promised."""
    if n < MIN_N_FOR_RATE_CHECK:
        return 'too_few', None
    p = pct / 100
    lo, hi = binom.ppf(0.005, n, p), binom.ppf(0.995, n, p)   # 99% range if nothing changed
    ratio = (k / n) / p
    if k > hi and ratio >= 1 + RATE_TOLERANCE:
        return 'too_high', (lo, hi)
    if k < lo and ratio <= 1 - RATE_TOLERANCE:
        return 'too_low', (lo, hi)
    return 'ok', (lo, hi)


def drift_message(status, n, k, pct, notes):
    planned = n * pct / 100
    cause = ('\n\nWhat looks different from the history the cutoff was set on:\n' +
             '\n'.join(f'- {x}' for x in notes)) if notes else ''
    if status == 'too_high':
        return (f'**The review rate is far above what you set.** You asked for {pct}% '
                f'(about {planned:.0f} of {n}); the model sent **{k} ({k / n:.1%})** - '
                f'about {k / planned:.1f}x the planned reviewer workload. The cutoff was set on past '
                f'transactions, and these transactions no longer look like them, so many of the '
                f'extra flags are likely normal customers, not fraud.{cause}\n\n'
                f'**What to do:** (1) Check for a known cause - a promotion, holiday, new product '
                f'or a change in the data feed. (2) If reviewers cannot handle the volume, work the '
                f'queue from the highest score down (it is sorted that way). (3) Report this to the '
                f'model owner so the cutoff can be recalibrated on recent data. Do not just drag the '
                f'slider down: that hides real anomalies along with the extra flags.')
    return (f'**The review rate is far below what you set.** You asked for {pct}% '
            f'(about {planned:.0f} of {n}); the model sent only **{k} ({k / n:.1%})**. '
            f'A quiet batch is not proof that it is clean: when inputs change, '
            f'unusual transactions can stop standing out.{cause}\n\n'
            f'**What to do:** (1) Do not treat the unflagged transactions as cleared. '
            f'(2) Ask the data owner whether the feed changed - a field that stops updating is the '
            f'most common cause. (3) Hand-check a sample of the highest-scoring unflagged '
            f'transactions (download below) and report this to the model owner.')


# ---- sidebar: the review budget ----
st.title('Transaction Monitor')
st.write('Each new transaction is checked for missing or impossible values, then scored by '
         'Isolation Forest. If the score is above the cutoff, it goes to review.')

pct = st.sidebar.slider('Send this share of transactions to review (%)', 1, 10, 4)
cutoff = np.percentile(history_scores, 100 - pct)
st.sidebar.write(f'Score cutoff: **{cutoff:.3f}**')
st.sidebar.caption('The cutoff is set from past transactions: '
                   'a transaction scoring above it is more unusual than the top '
                   f'{pct}% of history. The share sent to review only matches the slider '
                   'while new transactions look like history - the live stream checks this.')

tab1, tab2 = st.tabs(['Check one transaction', 'Live stream'])

# ---- tab 1: type in one transaction ----
with tab1:
    c1, c2 = st.columns(2)
    amount = c1.number_input('Amount ($)', min_value=1.0, value=60.0)
    typical = c1.number_input("Customer's typical amount ($)", min_value=1.0, value=50.0)
    last_hour = c1.number_input('Transactions in the last hour', min_value=0, value=1)
    gap = c2.number_input('Minutes since previous transaction', min_value=0.0, value=120.0)
    age = c2.number_input('Account age (days)', min_value=0, value=700)

    if st.button('Score this transaction'):
        problems, _ = check_row({ID_COL: 'manual', 'amount': amount, 'customer_typical_amount': typical,
                                 'transactions_last_hour': last_hour, 'minutes_since_previous': gap,
                                 'account_age_days': age})
        if problems:
            st.warning('Not scored: ' + '; '.join(problems) + '. Correct the value and score again.')
        else:
            s = score(amount, typical, last_hour, gap, age)
            if s > cutoff:
                st.error(f'REVIEW  (score {s:.3f}, cutoff {cutoff:.3f})')
            else:
                st.success(f'OK  (score {s:.3f}, cutoff {cutoff:.3f})')
            share = (history_scores < s).mean() * 100
            st.write(f'This is more unusual than {share:.0f}% of past transactions.')


def show_results(res):
    """Final summary. Kept in session state so it survives reruns and downloads."""
    n_total, n_checked = res['n_total'], res['n_checked']
    flagged, held = pd.DataFrame(res['flagged']), pd.DataFrame(res['held'])
    k = len(flagged)
    if res['pct'] != pct:
        st.info(f"These results used a {res['pct']}% review share (cutoff {res['cutoff']:.3f}). "
                f'The slider is now {pct}% - press **Start the stream** again to rescore.')

    problems = False
    if len(held):
        problems = True
        st.warning(f'**{len(held)} of {n_total} transactions could not be checked** because of '
                   f'missing or impossible values. They were **not scored and are not marked ok**. '
                   f'**What to do:** check each one by hand using the reason given, and send the '
                   f'list to whoever produces the transaction file so the source data gets fixed.')
        st.dataframe(held, hide_index=True)
        st.download_button('Download the not-checked list (CSV)', held.to_csv(index=False),
                           'not_checked.csv', 'text/csv')

    status, band = rate_check(n_checked, k, res['pct'])
    if status in ('too_high', 'too_low'):
        problems = True
        st.warning(drift_message(status, n_checked, k, res['pct'], res['notes']))
    elif res['notes']:
        problems = True
        st.warning('**The review rate is on target, but some inputs look different from history:**\n'
                   + '\n'.join(f'- {x}' for x in res['notes']) +
                   '\n\nScores for these transactions may be less reliable. Ask the data owner '
                   'whether something changed before relying on the "ok" results.')
    elif status == 'too_few':
        st.caption(f'Only {n_checked} transactions were checked - too few to tell whether '
                   f'the review rate matches the {res["pct"]}% target.')

    summary = (f'{n_total} transactions received: {n_checked} checked, **{k} sent to review**'
               + (f', {len(held)} could not be checked' if len(held) else '') + '.')
    if problems:
        st.write('Finished with problems. ' + summary)
    else:
        st.success('Done. ' + summary + ' The review rate is in line with the target.')

    if res['answer'] is not None:
        a = res['answer']
        st.write(f"Answer key: {a['hits']} of the {k} sent to review really needed review. "
                 f"In total, {a['total']} checked transactions needed review"
                 + (f", plus {a['held_needed']} of the not-checked ones." if len(held) else '.'))
    else:
        st.caption('This file has no needs_review answer key (normal for live data), '
                   'so accuracy is not shown.')

    if k:
        st.subheader(f'Sent to review ({k}, highest score first)')
        st.dataframe(flagged, hide_index=True)
        st.download_button('Download the review queue (CSV)', flagged.to_csv(index=False),
                           'review_queue.csv', 'text/csv')
    if status == 'too_low' and res['top_unflagged']:
        st.download_button('Download the 25 highest-scoring unflagged transactions (CSV)',
                           pd.DataFrame(res['top_unflagged']).to_csv(index=False),
                           'spot_check_sample.csv', 'text/csv')


# ---- tab 2: transactions arriving one by one ----
with tab2:
    st.write('Press the button. The app receives the new transactions one at a time '
             'and scores each one as it arrives.')
    source = st.radio('Transactions', ['Demo file (new_transactions.csv)', 'Upload a CSV'],
                      horizontal=True)
    upload = None
    if source == 'Upload a CSV':
        upload = st.file_uploader('CSV with columns: ' + ', '.join(REQUIRED_COLS), type='csv')
    speed = st.select_slider('Speed', options=['Slow', 'Medium', 'Fast'], value='Medium')
    pause = {'Slow': 0.5, 'Medium': 0.15, 'Fast': 0.02}[speed]

    if st.button('Start the stream'):
        st.session_state.pop('results', None)
        if source == 'Upload a CSV' and upload is None:
            st.warning('Choose a CSV file to upload first, or switch back to the demo file.')
            st.stop()
        stream, err = read_transactions(upload if upload is not None else 'new_transactions.csv')
        if err:
            st.error(f'**Nothing was scored.** {err} Check that you exported the transactions '
                     f'as a comma-separated file with a header row, then try again.')
            st.stop()

        # --- schema check: stop before scoring if a required column is missing ---
        missing = [c for c in REQUIRED_COLS if c not in stream.columns]
        if missing:
            st.error(f'**Nothing was scored: the file is missing required column(s): '
                     f'{", ".join(missing)}.** The model needs all of these to score a '
                     f'transaction, and guessing them would produce meaningless results.\n\n'
                     f'**What to do:** re-export the file with this header row and try again:  \n'
                     f'`{",".join(REQUIRED_COLS)}`  \n'
                     f'Columns found: {", ".join(stream.columns)}')
            st.stop()

        # --- batch check: stop if too much of the file is unusable ---
        bad = check_file(stream)
        if len(bad) > MAX_BAD_SHARE * len(stream):
            top = bad['problem'].str.split('; ').explode().value_counts().head(3)
            st.error(f'**Nothing was scored: {len(bad)} of {len(stream)} transactions '
                     f'({len(bad) / len(stream):.0%}) have missing or impossible values.** At this '
                     f'level the problem is almost certainly the export or data feed, not individual '
                     f'transactions, so results for this batch would not be reliable.\n\n'
                     f'Most common problems: ' + '; '.join(f'{p} ({c} rows)' for p, c in top.items()) +
                     '\n\n**What to do:** send the problem list below to the data owner and run the '
                     'stream again once the file is fixed.')
            st.dataframe(bad, hide_index=True)
            st.download_button('Download the problem list (CSV)', bad.to_csv(index=False),
                               'problem_rows.csv', 'text/csv')
            st.stop()
        bad_reason = dict(zip(bad['file_row'] - 2, bad['problem']))

        box = st.empty()
        counts = st.empty()
        drift_box = st.empty()
        queue_title = st.empty()
        table = st.empty()
        flagged, held, checked, unflagged = [], [], [], []
        flagged_pos, held_pos = [], []

        for i, r in stream.iterrows():
            if i in bad_reason:
                held_pos.append(i)
                held.append({'file_row': i + 2, 'id': r[ID_COL] or '(blank)',
                             'problem': bad_reason[i]})
                box.warning(f"{r[ID_COL] or '(blank ID)'}: NOT CHECKED - {bad_reason[i]}. "
                            f'Held for a manual check.')
            else:
                _, v = check_row(r)
                s = score(v['amount'], v['customer_typical_amount'], v['transactions_last_hour'],
                          v['minutes_since_previous'], v['account_age_days'])
                checked.append(v)
                rec = {'id': r[ID_COL], 'amount': v['amount'],
                       'typical': v['customer_typical_amount'],
                       'last_hour': int(v['transactions_last_hour']),
                       'account_age': int(v['account_age_days']), 'score': round(s, 3)}
                if s > cutoff:
                    flagged.append(rec)
                    flagged_pos.append(i)
                    box.error(f"{r[ID_COL]}: ${v['amount']:.2f}  ->  REVIEW (score {s:.3f})")
                else:
                    unflagged.append(rec)
                    box.info(f"{r[ID_COL]}: ${v['amount']:.2f}  ->  ok (score {s:.3f})")
            counts.write(f'Received **{i + 1}** of {len(stream)}.  Sent to review: **{len(flagged)}**'
                         + (f'.  Not checked (data problem): **{len(held)}**' if held else ''))
            # live warning as soon as there is enough data to judge the review rate
            status, _ = rate_check(len(checked), len(flagged), pct)
            if status in ('too_high', 'too_low'):
                word = 'above' if status == 'too_high' else 'below'
                drift_box.warning(f'So far {len(flagged)} of {len(checked)} checked transactions '
                                  f'({len(flagged) / len(checked):.1%}) went to review - far {word} '
                                  f'the {pct}% you set. Details at the end of the stream.')
            if flagged:
                queue_title.subheader('Sent to review')
                table.dataframe(pd.DataFrame(flagged).sort_values('score', ascending=False),
                                hide_index=True)
            time.sleep(pause)

        # answer key (only in demo/test files; live data will not have it)
        answer = None
        if 'needs_review' in stream.columns:
            key = pd.to_numeric(stream['needs_review'], errors='coerce')
            if key.isin([0, 1]).all():
                answer = {'hits': int(key.iloc[flagged_pos].sum()),
                          'total': int(key.drop(index=held_pos).sum()),
                          'held_needed': int(key.iloc[held_pos].sum())}
        table.empty()
        queue_title.empty()

        st.session_state['results'] = {
            'n_total': len(stream), 'n_checked': len(checked), 'pct': pct, 'cutoff': cutoff,
            'flagged': sorted(flagged, key=lambda x: -x['score']), 'held': held,
            'notes': input_shifts(checked), 'answer': answer,
            'top_unflagged': sorted(unflagged, key=lambda x: -x['score'])[:25],
        }

    if 'results' in st.session_state:
        st.divider()
        show_results(st.session_state['results'])
