"""
Synthetic transactions: ordinary customers, BENIGN shared relationships, and
several FRAUD typologies. The variety is the point: a detector trained on one
tidy ring pattern learns the pattern's accidents (e.g. "fraud amounts are
Rs.450-1200", "rings always share both device AND IP"), then misses real
variants and flags innocent households.

Benign (label 0), on top of ordinary one-person-one-device customers:
  couples/families sharing device+IP (incl. joint shopping sessions within one hour),
  families sharing only home Wi-Fi, a household device used from different networks,
  office NAT (10-40 staff on one IP, own devices, busy days), campus/dorm NAT
  (40-80 students on one IP, active all day), cafe Wi-Fi (6-12 strangers over hours).
Fraud (label 1):
  a) rings sharing device + IP          b) rings sharing only a device (IP rotates)
  c) rings sharing only an IP (new device every time)
  d) partial-evasion rings (every 3rd transaction rotates device + IP)
  e) single-account velocity bursts (card testing: 9-24 payments in <2 hours)
Ring amounts are drawn from small / mid / wide / band distributions, and rings
run either as fast bursts (<3h) or slow drips (5-28 days). Fraud events are spread
evenly through time so a chronological train/test split is meaningful.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "transactions.csv"

N = 10_000
N_USERS = 2400
HORIZON = 105 * 86400
START = pd.Timestamp("2025-01-01")

rng = np.random.default_rng(42)
rows = []                                   # (second offset, user, device, ip, merchant, amount, label)
_merchant_p = 1 / np.arange(1, 301) ** 0.8
_merchant_p /= _merchant_p.sum()
_counter = {"u": 0, "d": 0, "i": 0}


def fresh(kind):
    _counter[kind] += 1
    return f"{kind}_x{_counter[kind]:05d}"


def merchant():
    return f"m_{rng.choice(300, p=_merchant_p):04d}"


def normal_amount():
    return float(np.clip(rng.lognormal(5, 1), 2, 8000))


def add(t, user, device, ip, amount, label):
    rows.append((int(t), user, device, ip, merchant(), round(float(amount), 2), label))


def any_time(k):
    return rng.integers(0, HORIZON, k)


def work_time():
    return rng.integers(0, 105) * 86400 + rng.integers(9 * 3600, 18 * 3600)


# ------------------------------------------------------------------ benign groups
for _ in range(90):                                     # couples / families: one device + one IP
    dev, ip = fresh("d"), fresh("i")
    members = [fresh("u") for _ in range(int(rng.integers(2, 4)))]
    for u in members:
        for t in any_time(int(rng.integers(2, 8))):
            add(t, u, dev, ip, normal_amount(), 0)
    if rng.random() < .5:                               # joint shopping sessions: everyone buys within the same hour
        for s0 in any_time(int(rng.integers(1, 4))):
            for u in members:
                add(s0 + rng.uniform(0, 50 * 60), u, dev, ip, normal_amount(), 0)

for _ in range(40):                                     # family on one home Wi-Fi, own devices
    ip = fresh("i")
    for _m in range(int(rng.integers(2, 6))):
        u, dev = fresh("u"), fresh("d")
        for t in any_time(int(rng.integers(2, 7))):
            add(t, u, dev, ip, normal_amount(), 0)

for _ in range(36):                                     # household device passed around, used on mobile data (new IP each time)
    dev = fresh("d")
    members = [fresh("u") for _ in range(int(rng.integers(2, 4)))]
    s0 = rng.integers(0, HORIZON - 20 * 86400)
    busy = rng.random() < .5                            # half of them are active within a 20-day stretch
    for u in members:
        for t in (s0 + rng.integers(0, 20 * 86400, int(rng.integers(3, 10))) if busy else any_time(int(rng.integers(2, 7)))):
            add(t, u, dev, fresh("i"), normal_amount(), 0)
    if rng.random() < .4:
        for s1 in any_time(int(rng.integers(1, 3))):
            for u in members:
                add(s1 + rng.uniform(0, 50 * 60), u, dev, fresh("i"), normal_amount(), 0)

for _ in range(15):                                     # office NAT: many staff, one IP, own devices
    ip = fresh("i")
    staff = [(fresh("u"), fresh("d")) for _ in range(int(rng.integers(10, 41)))]
    for u, dev in staff:
        for _t in range(int(rng.integers(1, 4))):
            add(work_time(), u, dev, ip, normal_amount(), 0)
    for day in rng.integers(0, 105, int(rng.integers(2, 5))):      # busy days: much of the office buys the same working day
        for u, dev in staff:
            if rng.random() < .6:
                add(day * 86400 + rng.integers(9 * 3600, 18 * 3600), u, dev, ip, normal_amount(), 0)

for _ in range(4):                                      # campus / dorm NAT: 40-80 students, one IP, active all day
    ip = fresh("i")
    students = [(fresh("u"), fresh("d")) for _ in range(int(rng.integers(40, 81)))]
    for day in rng.integers(0, 105, int(rng.integers(3, 6))):
        for u, dev in students:
            if rng.random() < .8:
                add(day * 86400 + rng.integers(0, 86400), u, dev, ip, normal_amount(), 0)

for _ in range(12):                                     # cafe Wi-Fi: strangers over several hours
    ip, s, span = fresh("i"), rng.integers(0, HORIZON - 7 * 3600), rng.uniform(3, 6) * 3600
    for _m in range(int(rng.integers(6, 13))):
        add(s + rng.uniform(0, span), fresh("u"), fresh("d"), ip, normal_amount(), 0)


# ------------------------------------------------------------------ fraud typologies (events spread evenly through time)
def fraud_amount(mode):
    if mode == "small":
        return rng.uniform(3, 150)
    if mode == "mid":
        return rng.uniform(400, 3000)
    if mode == "band":
        return rng.uniform(450, 1200)
    return float(np.clip(rng.lognormal(5.2, 1.1), 3, 8000))


def ring(size, kind, share_dev, share_ip, rotate_every=None, slot=0.5):
    """`slot` in [0,1): where in time this event starts, so events are spread evenly across the horizon."""
    mode = rng.choice(["wide", "small", "mid", "band"])
    members = [fresh("u") for _ in range(size)]
    order = members + [members[int(rng.integers(0, size))] for _ in range(int(0.25 * size))]   # first `size` txns = distinct accounts
    span = rng.uniform(0.5, 3) * 3600 if kind == "burst" else rng.uniform(5, 28) * 86400
    times = np.sort(slot * (HORIZON - span) + rng.uniform(0, span, len(order)))
    dev0, ip0 = fresh("d"), fresh("i")
    for k, (t, u) in enumerate(zip(times, order)):
        rotate = rotate_every and (k + 1) % rotate_every == 0
        dev = dev0 if (share_dev and not rotate) else fresh("d")
        ip = ip0 if (share_ip and not rotate) else fresh("i")
        add(t, u, dev, ip, fraud_amount(mode), 1)


def slots(n):
    return [(k + rng.random()) / n for k in range(n)]


for sl in slots(14):
    ring(int(rng.integers(4, 21)), rng.choice(["burst", "drip"], p=[.55, .45]), True, True, slot=sl)
for sl in slots(12):
    ring(int(rng.integers(4, 17)), rng.choice(["burst", "drip"]), True, False, slot=sl)
for sl in slots(10):
    ring(int(rng.integers(8, 23)), rng.choice(["burst", "drip"], p=[.8, .2]), False, True, slot=sl)
for sl in slots(8):
    ring(int(rng.integers(6, 17)), rng.choice(["burst", "drip"]), True, True, rotate_every=3, slot=sl)
for sl in slots(14):                                    # single-account velocity burst (card testing)
    u, dev, ip = fresh("u"), fresh("d"), fresh("i")
    mode = rng.choice(["small", "mid"], p=[.7, .3])
    span = rng.uniform(15, 120) * 60
    for t in sl * (HORIZON - span) + rng.uniform(0, span, int(rng.integers(9, 25))):
        add(t, u, dev, ip, fraud_amount(mode), 1)

# ------------------------------------------------------------------ ordinary customers fill the rest
n_ind = N - len(rows)
assert n_ind > 3000, "groups too large for the requested size"
user_w = rng.lognormal(0, 1.0, N_USERS)
user_w /= user_w.sum()
home_ip = rng.integers(0, 2600, N_USERS)                # ISP address pool slightly smaller than the customer base
alt_dev = {u: fresh("d") for u in rng.choice(N_USERS, int(.2 * N_USERS), replace=False)}
alt_ip = {u: fresh("i") for u in rng.choice(N_USERS, int(.25 * N_USERS), replace=False)}
for t, u in zip(any_time(n_ind), rng.choice(N_USERS, n_ind, p=user_w)):
    dev = alt_dev[u] if (u in alt_dev and rng.random() < .2) else f"d_{u:04d}"
    ip = alt_ip[u] if (u in alt_ip and rng.random() < .25) else f"ip_{home_ip[u]:04d}"
    add(t, f"u_{u:05d}", dev, ip, normal_amount(), 0)

# ------------------------------------------------------------------ write
df = pd.DataFrame(rows, columns=["t", "user_id", "device_id", "ip_id", "merchant_id", "amount", "label"]).sort_values("t", kind="mergesort").reset_index(drop=True)
t = df["t"].to_numpy().copy()
for i in range(1, len(t)):                              # strictly increasing: two rows never share a timestamp
    if t[i] <= t[i - 1]:
        t[i] = t[i - 1] + 1
df["timestamp"] = (START + pd.to_timedelta(t, unit="s")).strftime("%Y-%m-%d %H:%M:%S")
df["transaction_id"] = [f"tx_{i:06d}" for i in range(len(df))]
OUT.parent.mkdir(parents=True, exist_ok=True)
df[["transaction_id", "timestamp", "user_id", "device_id", "ip_id", "merchant_id", "amount", "label"]].to_csv(OUT, index=False)
print(f"wrote {OUT.name}: {len(df)} rows, {int(df.label.sum())} fraud ({df.label.mean():.1%}), "
      f"{df.user_id.nunique()} users, {df.device_id.nunique()} devices, {df.ip_id.nunique()} IPs")
