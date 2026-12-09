from redis import Redis


def count_and_record_uid_windows(
    client: Redis,
    *,
    uid: str,
    transaction_id: int,
    timestamp: int,
    amount: float,
    windows: dict[str, int],
    key_prefix: str = "fraud",
) -> dict[str, int | float]:
    """Compute prior UID counts and sums, then record the current event."""
    events_key = f"{key_prefix}:uid:{uid}:events"
    amounts_key = f"{key_prefix}:uid:{uid}:amounts"
    event_id = str(transaction_id)

    with client.pipeline(transaction=True) as pipe:
        for window_seconds in windows.values():
            pipe.zrangebyscore(events_key, timestamp - window_seconds, f"({timestamp}")

        pipe.hsetnx(amounts_key, event_id, float(amount))
        pipe.zadd(events_key, {event_id: timestamp}, nx=True)
        results = pipe.execute()

    ids_by_window = dict(zip(windows, results[:-2], strict=True))

    unique_ids = set()
    for event_ids in ids_by_window.values():
        unique_ids.update(event_ids)

    amount_by_id = {}
    if unique_ids:
        ordered_ids = sorted(unique_ids)
        amounts = client.hmget(amounts_key, ordered_ids)
        amount_by_id = dict(zip(ordered_ids, map(float, amounts), strict=True))

    features = {}
    for window_name, event_ids in ids_by_window.items():
        features[f"uid_cnt_{window_name}"] = len(event_ids)
        features[f"uid_sum_{window_name}"] = sum(
            (amount_by_id[event_id] for event_id in event_ids), start=0.0
        )

    return features
