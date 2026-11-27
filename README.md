# AI Risk Manager -- Coordinated Fraud/Ring Detection

Advisory-only fraud-risk scoring for a merchant: `allow` / `review` /
`step_up`. Combines a supervised ML model, a windowed identity-sharing
signal, and a transparent rule layer into one explainable risk score
per transaction, with honest, held-out metrics -- built for Razorpay's
AI Buildthon Track 02 ("Stop the merchant losing money to fraud,
returns and chargebacks").

## Run it

```bash
pip install -r requirements.txt
uvicorn app.api:app --reload      # API + dashboard together
```

Then open **http://127.0.0.1:8000** -- the React dashboard is served by
the same FastAPI process, so there is nothing else to start and **no
Node.js needed** (the built UI ships in `frontend/dist/`). The API docs
are at http://127.0.0.1:8000/docs.

The model and data ship ready to use. To rebuild them:

```bash
python -m src.generate_data      # only if data/transactions.csv is missing
python -m src.train               # trains models/risk_model.joblib, prints an honest scorecard
```

`pytest tests/ -v` runs 74 tests: the API and dashboard endpoints, regression tests
for input handling, and **39 scenario tests** (`tests/test_scenarios.py`) that drive realistic
fraud and benign patterns through the real scoring pipeline -- see "Scenario behaviour" below.

Timestamps are always stored in UTC (a timezone-naive timestamp is
assumed to be UTC). If you have a `data/risk_manager.db` created by an
earlier version, delete it; it is recreated automatically.

### Dashboard (React)

Three tabs:

- **Live Scoring** -- score a transaction, see the decision with a risk
  gauge and plain-English evidence, run a one-click **fraud-ring
  simulation** (6 accounts, one shared device/IP, watch the risk climb
  from allow to step-up), and browse the live feed.
- **Historical Analysis** -- filter the 10,000 historical transactions
  by decision and by true label (filters drive every chart, metric and
  table), investigate any transaction, and scan for suspicious shared
  devices/IPs.
- **Model Performance** -- the honest held-out metrics, confusion
  matrix, false-positive cost in rupees, dataset facts and the 10
  features.

Only needed if you want to edit the UI (requires Node 18+):

```bash
cd frontend
npm install
npm run dev      # http://localhost:5173, proxies API calls to :8000
npm run build    # rebuilds frontend/dist/, which FastAPI serves
```

## Architecture

```
src/generate_data.py       synthetic transactions: benign shared relationships + 5 fraud typologies
src/features.py            THE feature definition (STAT_SPEC): 17 features, leak-free, strictly-before
src/database.py            SQLite store; live history lookups generated from the same STAT_SPEC
src/realtime_features.py   live feature vector (reads STAT_SPEC, so it cannot drift from training)
src/rules.py                transparent rule layer -> plain-English evidence
src/decisioning.py          blend weights, thresholds and the step-up policy (one place)
src/scoring.py               the one scoring pipeline every entry point calls
src/train.py                 trains the model, prints the honest cost-based scorecard
app/api.py                    FastAPI: POST /transactions; also serves the React dashboard
app/dashboard_api.py          read-only /api/* endpoints behind the dashboard (no new logic)
frontend/                     React dashboard (source in src/, built output in dist/)
tests/                        74 tests incl. 39 scenario tests
```

Design rules that keep the system honest:

* **One definition of every statistic** (`STAT_SPEC`). Training, the live SQL lookup and the live
  feature builder all read it, so training/serving skew cannot creep in. Replaying all 10,000
  transactions through the HTTP API reproduced the batch pipeline exactly (0 differences).
* **Strictly-before history.** A transaction never sees itself or anything with the same or a later
  timestamp, offline and live.
* **One decision rule.** Live scoring and the historical analytics both call `combine_scores()`.

## How a decision is made

17 features: amount; transaction counts per account/device/IP/merchant over 1 hour and 24 hours;
distinct accounts per device and per IP over 1 hour, 24 hours and 30 days; distinct IPs per device and
distinct devices per IP (an office looks different from a device ring); and a combined graph score.

`final = 0.60 x model + 0.25 x graph + 0.15 x rules` -> **allow** below 0.50, **review** 0.50-0.80,
**step-up** from 0.80. Policy: step-up needs device-level evidence (3+ other accounts on the device in 30
days). Sharing only an IP (cafe, office, proxy farm) or one account bursting is ambiguous, so the
strongest action there is review. Nothing is ever blocked automatically.

## Honest metrics (held-out, chronological, never-shuffled: the last 20% by time)

| Model alone, threshold 0.5 | Value |
|---|---|
| PR-AUC | 0.797 |
| Precision | 0.992 |
| Recall (all fraud rows) | 0.727 |
| Confusion matrix | TP=117  FP=1  FN=44  TN=1838 |
| Est. fraud caught / review cost / net | Rs.42,607 / Rs.50 / Rs.42,557 (Rs.50 per false alarm is a placeholder) |

What users actually see is the blended decision. On the same held-out slice (161 fraud rows):

| Decision | Precision | Recall, all fraud | Recall, fraud that shows evidence |
|---|---|---|---|
| review or worse | 0.992 | 0.727 | **0.965** |
| step-up | 1.000 | 0.342 | 0.478 |

**Why recall on "all fraud" is 0.73:** 46 of the 161 fraud rows (29%) are the first accounts of a ring.
They have no history yet, so they look exactly like a couple or a family, and no history-based detector
can flag them. They are kept in the test set (they count as misses) but given zero weight in training.
Only 4 of the 115 fraud rows that did show evidence were scored `allow`.

**Why these numbers are lower than an earlier version (PR-AUC 0.999):** that version was tested with
scenario suites and found to be fooled by its own tidy data: every ring shared both a device and an IP and used
Rs.450-1,200, so rings with other amounts, device-only or IP-only rings and single-account bursts were
missed (recall fell to 0.15 when amounts changed), while couples, offices, cafes and dorms were flagged. The data now includes
all of those cases, so the scores are lower and the behaviour is far more trustworthy.

## Scenario behaviour (what `tests/test_scenarios.py` proves, 39/39)

| Scenario | Tested behaviour |
|---|---|
| Single-user fraud | 10+ payments in an hour -> review (card-testing burst, tiny or large amounts). A loyal customer buying daily, or 6 payments over a day: allow. |
| Multi-user coordination | Accounts sharing a device and IP: the 4th is flagged, the 6th is step-up, **whatever the amounts** (Rs.120 to Rs.8,000 tested). |
| Shared device | 8 accounts on one device with a new IP each time: review by the 5th, step-up by the 8th. 2-3 accounts on a device: allow. |
| Shared IP | Dense burst of 12-20 new devices on one IP: review (never step-up). 4 accounts on one IP: allow. |
| Temporal coordination | 6 accounts in 30 minutes: step-up by the 5th. Slow drips every 2 or 6 days: still caught. Burst then a late member 3 days on: remembered. Members 40 days apart: not linked (30-day memory, by design). |
| Disconnected users | 40 strangers at one shop, same amount, within an hour: all allow. Two separate small groups are not merged. |
| Benign shared relationships | Couple, family on home Wi-Fi, 3 people on one household device, 25-person office, 12-person cafe, 60-person dorm: all allow. A dense cafe burst: at most review. |
| Ring-size testing | Sizes 2 and 3: allow. Sizes 4, 5: flagged. Sizes 6, 8, 12, 18, 30: step-up. |

## Demo script

**Normal transaction** -- the form's defaults (User `live_user_001`, Device `device_demo_001`, IP
`ip_demo_001`, Merchant `merchant_demo`, Rs.500) -> `allow`, risk ~0.00.

**Fraud ring** -- click **Run fraud-ring demo** on the Live Scoring tab (6 accounts, one shared device and
IP, fresh IDs every run). Accounts 1-3 are allowed (the system tolerates a family-sized group); from the 4th the
risk jumps and the ring is escalated to step-up. With the same ring 10 minutes apart: allow, allow, allow,
step_up (0.85), step_up (0.91), step_up (0.94).

## Known limitations (say these out loud to judges -- it builds trust)

* Trained on synthetic data. It is much more varied than before (benign households, offices, dorms; five fraud
  typologies) but still synthetic, and its 8.5% fraud rate is far higher than real life. Re-validate on real data.
* A ring that stays at 3 accounts per device is, by policy, indistinguishable from a family and is not flagged,
  and the first accounts of any ring cannot be flagged from history.
* History memory is 30 days: ring members more than 30 days apart are not linked.
* Step-up needs device-level evidence; IP-only sharing and single-account bursts top out at review.
* Blend weights, thresholds, the Rs.50 review cost and the policy numbers are placeholders to tune on real data.
* The React gauge and weight labels hard-code the 0.5/0.8 thresholds and 60/25/15 weights (equal to the backend today).
* SQLite is single-writer: fine here, use Postgres for concurrent production load (the schema avoids
  SQLite-specific date functions, so that is a driver swap).

## Path to production (Razorpay integration)

This repo is the detector: the model, the leak-free features, and the
scoring pipeline. Wiring it to real Razorpay transactions is a
separate, sizeable piece of engineering that needs a live Razorpay
account to build and test properly -- rather than ship an
integration that's only been exercised against mocked HTTP calls, this
section documents the approach so it's clear what's actually required:

1. **Ingest via Razorpay webhooks** (`payment.authorized` /
   `payment.captured` / `payment.failed`) on a public HTTPS endpoint,
   verifying every request with `X-Razorpay-Signature`
   (HMAC-SHA256 over the *raw* body, constant-time compare) and
   deduping by `x-razorpay-event-id` (Razorpay does not guarantee
   exactly-once delivery).
2. **Capture device/IP at checkout, not from the webhook** -- Razorpay's
   webhook payload never contains them. Your own checkout page needs
   to call your own backend at order-creation time (client-side device
   fingerprint + server-seen IP), store it keyed by `order_id`, and
   join it back in when the webhook arrives.
3. **Prefer manual capture** (`payment_capture: 0` at order creation)
   over Razorpay's auto-capture default: it gives you a window to
   score a transaction *before* the money moves, so `review`/`step_up`
   can mean "hold" instead of "refund after the fact."
4. **Ack fast, score async** -- push the webhook payload onto a queue
   and return 200 immediately; run `score_transaction()` in a
   background worker. Razorpay retries on any timeout/non-2xx.
5. **Wire the decision to a real action, and keep a human in the loop
   for anything but `allow`** -- capture automatically on `allow`;
   for `review`/`step_up`, alert a human (Slack/ops dashboard) and let
   them decide to capture or let it lapse/refund. Never auto-refund or
   auto-block silently -- that's the "defense-only, advisory" line this
   project has held throughout, and it's also just good practice:
   false positives on real customers cost real revenue.

Retraining on real labels (confirmed chargebacks/disputes as the
positive class) once this is live is the last step -- rerun
`python -m src.train`, which prints the same honest scorecard on
whatever data you feed it. Don't assume the synthetic-data numbers
above transfer to real traffic.
