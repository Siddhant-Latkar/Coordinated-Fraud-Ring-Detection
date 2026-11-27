"""
Scenario tests: does the detector behave sensibly on realistic fraud and
benign patterns?  Each scenario is driven through the real scoring pipeline
(src.scoring.score_transaction) with explicit timestamps, using brand-new
identifiers so scenarios never contaminate each other.

Acceptance policy (fixed BEFORE running, so the tests cannot be bent to fit):
  * A transaction with no history can never be flagged (first member = allow).
  * Up to 3 accounts sharing a device (family / couple) are tolerated.
  * The 4th distinct account on one device(+IP) must reach REVIEW and the 6th STEP_UP,
    whatever the transaction amounts are.
  * Sharing only an IP is common (home, office, cafe): small groups and spread-out
    groups stay ALLOW; only a dense burst of many new devices on one IP is a REVIEW.
  * One person transacting a lot is fine; a sudden burst of ~10+ in an hour is a REVIEW.
  * Unrelated users never get linked, whatever merchant/amount they share.
"""

import os
import tempfile
import uuid
from datetime import datetime, timedelta, timezone

import pytest

_tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
os.environ.setdefault("RISK_DB_PATH", _tmp_db.name)

from src.database import initialize_database  # noqa: E402
from src.scoring import score_transaction  # noqa: E402

initialize_database()

BASE = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
LEVEL = {"allow": 0, "review": 1, "step_up": 2}
MIN, HOUR, DAY = 1, 60, 1440          # offsets are in minutes


class Sc:
    """One isolated scenario: fresh id namespace + helper to score events in time order."""

    def __init__(self):
        self.t = uuid.uuid4().hex[:6]
        self.merchant = f"m_{self.t}"

    def U(self, i): return f"u{i}_{self.t}"
    def D(self, i): return f"d{i}_{self.t}"
    def I(self, i): return f"i{i}_{self.t}"

    def run(self, events):
        """events: (minute_offset, user, device, ip, amount[, merchant]) -> list of results in time order"""
        out = []
        for off, user, dev, ip, amount, *m in sorted(events, key=lambda e: e[0]):
            out.append(score_transaction(dict(
                user_id=user, device_id=dev, ip_id=ip, merchant_id=(m[0] if m else self.merchant),
                amount=amount, timestamp=BASE + timedelta(minutes=off))))
        return out


def acts(res): return [r["action"] for r in res]
def risks(res): return [r["risk_score"] for r in res]
def lvl(res, i): return LEVEL[res[i - 1]["action"]]          # 1-based member number


def ring(sc, size, gap, amounts, share_dev=True, share_ip=True, start=0):
    amts = amounts if isinstance(amounts, (list, tuple)) else [amounts] * size
    return [(start + i * gap, sc.U(i), sc.D(0) if share_dev else sc.D(i), sc.I(0) if share_ip else sc.I(i), amts[i % len(amts)])
            for i in range(size)]


# ============================================================ 1. SINGLE-USER FRAUD
def test_1_loyal_heavy_user_is_never_flagged():
    sc = Sc(); r = sc.run([(i * DAY, sc.U(0), sc.D(0), sc.I(0), a) for i, a in enumerate([300, 800, 1500, 450, 2200, 300, 900, 1200, 600, 700])])
    assert set(acts(r)) == {"allow"}, acts(r)


def test_1_busy_day_single_user_is_allowed():
    sc = Sc(); r = sc.run([(i * 4 * HOUR, sc.U(0), sc.D(0), sc.I(0), 400) for i in range(6)])
    assert set(acts(r)) == {"allow"}, acts(r)


def test_1_card_testing_burst_is_flagged():
    sc = Sc(); r = sc.run([(i * 1.5, sc.U(0), sc.D(0), sc.I(0), 5 + (i % 10) * 5) for i in range(20)])     # 20 tiny payments in 30 min
    assert lvl(r, 1) == 0 and lvl(r, 20) >= 1 and max(lvl(r, k) for k in range(10, 14)) >= 1, (acts(r), risks(r))


def test_1_high_value_burst_is_flagged():
    sc = Sc(); r = sc.run([(i * 2, sc.U(0), sc.D(0), sc.I(0), 2500) for i in range(10)])                    # 10 x Rs.2,500 in 18 min
    assert lvl(r, 10) >= 1, (acts(r), risks(r))


# ============================================================ 2. MULTI-USER COORDINATION (device + IP)
@pytest.mark.parametrize("amounts", [900, 120, 8000, [150, 2200, 480, 5200, 900, 3100]], ids=["Rs900", "Rs120-small", "Rs8000-large", "varied"])
def test_2_coordinated_ring_is_caught_whatever_the_amounts(amounts):
    sc = Sc(); r = sc.run(ring(sc, 6, 10 * MIN, amounts))
    assert lvl(r, 1) == 0 and lvl(r, 4) >= 1 and lvl(r, 6) == 2, (acts(r), risks(r))


def test_2_risk_never_falls_as_the_ring_grows():
    sc = Sc(); r = risks(sc.run(ring(sc, 8, 10 * MIN, 900)))
    assert all(r[i] <= r[i + 1] + 0.02 for i in range(len(r) - 1)), r


# ============================================================ 3. SHARED-DEVICE DETECTION (IP differs every time)
@pytest.mark.parametrize("amount", [900, 150], ids=["Rs900", "Rs150-small"])
def test_3_device_shared_across_changing_ips_is_caught(amount):
    sc = Sc(); r = sc.run(ring(sc, 8, 15 * MIN, amount, share_ip=False))
    assert lvl(r, 1) == 0 and lvl(r, 5) >= 1 and lvl(r, 8) == 2, (acts(r), risks(r))


def test_3_two_or_three_accounts_on_one_device_are_tolerated():
    sc = Sc(); r = sc.run(ring(sc, 3, 3 * HOUR, 900, share_ip=False))
    assert set(acts(r)) == {"allow"}, (acts(r), risks(r))


# ============================================================ 4. SHARED-IP DETECTION (device differs every time)
def test_4_dense_burst_of_new_devices_on_one_ip_is_reviewed():
    sc = Sc(); r = sc.run(ring(sc, 12, 5 * MIN, 900, share_dev=False))                                    # 12 accounts, 12 devices, 1 hour
    assert lvl(r, 12) >= 1, (acts(r), risks(r))


def test_4_twenty_accounts_burst_on_one_ip_is_reviewed():
    sc = Sc(); r = sc.run(ring(sc, 20, 3 * MIN, 400, share_dev=False))
    assert lvl(r, 20) >= 1, (acts(r), risks(r))


def test_4_few_accounts_on_one_ip_are_allowed():
    sc = Sc(); r = sc.run(ring(sc, 4, 30 * MIN, 900, share_dev=False))
    assert set(acts(r)) == {"allow"}, (acts(r), risks(r))


# ============================================================ 5. TEMPORAL COORDINATION
def test_5_compressed_burst_escalates_fast():
    sc = Sc(); r = sc.run(ring(sc, 6, 6 * MIN, 900))                                                       # 6 accounts in 30 minutes
    assert lvl(r, 4) >= 1 and lvl(r, 5) == 2, (acts(r), risks(r))


@pytest.mark.parametrize("gap_days", [2, 6], ids=["every-2-days", "every-6-days"])
def test_5_slow_drip_inside_the_30_day_window_is_still_caught(gap_days):
    sc = Sc(); r = sc.run(ring(sc, 6, gap_days * DAY, 900))
    assert lvl(r, 6) >= 1, (acts(r), risks(r))


def test_5_burst_then_a_late_member_is_remembered():
    sc = Sc(); ev = ring(sc, 4, 5 * MIN, 900) + [(3 * DAY, sc.U(9), sc.D(0), sc.I(0), 900)]
    r = sc.run(ev); assert lvl(r, 5) >= 1, (acts(r), risks(r))


def test_5_members_more_than_30_days_apart_are_not_linked_by_design():
    sc = Sc(); r = sc.run(ring(sc, 6, 40 * DAY, 900))                                                      # documented memory limit
    assert set(acts(r)) == {"allow"}, (acts(r), risks(r))


# ============================================================ 6. DISCONNECTED USERS
def test_6_unrelated_users_sharing_merchant_and_amount_are_not_linked():
    sc = Sc(); r = sc.run([(i * 1.5, sc.U(i), sc.D(i), sc.I(i), 900) for i in range(40)])                  # 40 strangers, same shop, same amount, 1 hour
    assert set(acts(r)) == {"allow"} and max(risks(r)) < 0.45, (acts(r), max(risks(r)))


def test_6_strangers_with_varied_amounts_stay_allow():
    sc = Sc(); r = sc.run([(i * 10, sc.U(i), sc.D(i), sc.I(i), 100 + (i * 137) % 4000) for i in range(40)])
    assert set(acts(r)) == {"allow"}, acts(r)


def test_6_two_separate_small_groups_are_not_merged():
    sc = Sc(); ev = [(i * 20, sc.U(i), sc.D(0), sc.I(0), 500) for i in range(3)] + [(i * 20 + 5, sc.U(10 + i), sc.D(1), sc.I(1), 500) for i in range(3)]
    r = sc.run(ev); assert set(acts(r)) == {"allow"}, (acts(r), risks(r))


# ============================================================ 7. BENIGN SHARED RELATIONSHIPS
def test_7_couple_sharing_device_and_ip_is_allowed():
    sc = Sc(); amts = [200, 3000, 450, 1200, 800, 650]
    ev = [(k * 3 * DAY + j * 6 * HOUR, sc.U(j), sc.D(0), sc.I(0), amts[k % 6]) for k in range(6) for j in range(2)]
    r = sc.run(ev); assert set(acts(r)) == {"allow"}, (acts(r), risks(r))


def test_7_family_of_four_on_home_wifi_with_two_devices_is_allowed():
    sc = Sc(); ev = [(k * 36 * HOUR + j * 5 * HOUR, sc.U(j), sc.D(j // 2), sc.I(0), 400 + 90 * k) for k in range(5) for j in range(4)]
    r = sc.run(ev); assert set(acts(r)) == {"allow"}, (acts(r), risks(r))


def test_7_office_nat_with_25_employees_is_allowed():
    sc = Sc(); r = sc.run([(i * 20, sc.U(i), sc.D(i), sc.I(0), 300 + 40 * i) for i in range(25)])           # 25 staff over ~8 hours, one office IP
    assert set(acts(r)) == {"allow"}, (acts(r), risks(r))


def test_7_household_device_used_by_three_people_on_mobile_data_is_allowed():
    sc = Sc(); r = sc.run([(i * 2 * DAY, sc.U(i % 3), sc.D(0), sc.I(i), 700) for i in range(7)])
    assert set(acts(r)) == {"allow"}, (acts(r), risks(r))


def test_7_cafe_wifi_12_customers_over_4_hours_is_allowed():
    sc = Sc(); r = sc.run([(i * 20, sc.U(i), sc.D(i), sc.I(0), 250 + 30 * i) for i in range(12)])
    assert set(acts(r)) == {"allow"}, (acts(r), risks(r))


def test_7_student_dorm_60_users_over_a_day_is_allowed():
    sc = Sc(); r = sc.run([(i * 24, sc.U(i), sc.D(i), sc.I(0), 200 + 17 * i) for i in range(60)])
    assert set(acts(r)) == {"allow"}, (acts(r), max(risks(r)))


def test_7_dense_cafe_burst_is_at_most_a_review_never_a_step_up():
    sc = Sc(); r = sc.run(ring(sc, 15, 4 * MIN, 350, share_dev=False))                                      # ambiguous by nature
    assert max(LEVEL[a] for a in acts(r)) <= 1, (acts(r), risks(r))


# ============================================================ 8. RING-SIZE TESTING (device + IP, 10 min apart, Rs.900)
@pytest.mark.parametrize("size", [2, 3, 4, 5, 6, 8, 12, 18, 30])
def test_8_ring_size(size):
    sc = Sc(); r = sc.run(ring(sc, size, 10 * MIN, 900)); a = acts(r)
    if size <= 3:
        assert set(a) == {"allow"}, (a, risks(r))                       # tolerated: couple / small family
    else:
        assert lvl(r, size) >= 1 and (size < 6 or (lvl(r, size) == 2 and lvl(r, 6) == 2)), (a, risks(r))
