def evaluate_rules(transaction: dict, stats: dict) -> tuple[float, list[str]]:
    """
    Transparent, deterministic rule layer that sits beside the ML model and gives every
    decision plain-English evidence. `stats` is the dict from
    src.database.get_entity_stats() (names defined in src/features.py).
    """
    evidence, points = [], 0.0

    def hit(p, text):
        nonlocal points
        points += p
        evidence.append(text)

    amount = transaction["amount"]
    if amount >= 1000:
        hit(0.10, f"High-value transaction: \u20b9{amount:,.2f}")

    # --- accounts sharing a device (the strong ring signal) ---
    if stats["device_unique_users_1h"] >= 3:
        hit(0.30, f"Device used by {stats['device_unique_users_1h']} other account(s) in the past hour")
    if stats["device_unique_users_30d"] >= 3:
        hit(0.30, f"Device linked to {stats['device_unique_users_30d']} other user(s) in the past 30 days")
    if stats["device_unique_users_30d"] >= 3 and stats["device_unique_ips_30d"] >= 4:
        hit(0.15, f"Same device seen on {stats['device_unique_ips_30d']} different IP addresses (network hopping)")

    # --- accounts sharing an IP (common in homes/offices, so the bar is much higher) ---
    if stats["ip_unique_users_1h"] >= 6:
        hit(0.25, f"IP address used by {stats['ip_unique_users_1h']} other account(s) in the past hour")
    if stats["ip_unique_users_30d"] >= 15:
        hit(0.10, f"IP address linked to {stats['ip_unique_users_30d']} other user(s) in the past 30 days")

    # --- bursts of activity ---
    if stats["user_txn_count_1h"] >= 8:
        hit(0.30, f"This account made {stats['user_txn_count_1h']} transactions in the past hour")
    if stats["device_txn_count_1h"] >= 8:
        hit(0.20, f"Device generated {stats['device_txn_count_1h']} prior transactions in the past hour")
    if stats["ip_txn_count_1h"] >= 10:
        hit(0.15, f"IP address generated {stats['ip_txn_count_1h']} prior transactions in the past hour")

    if not evidence:
        evidence.append("No high-confidence rule signal detected")
    return min(points, 1.0), evidence
