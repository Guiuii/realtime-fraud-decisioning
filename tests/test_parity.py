from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest
from redis import Redis

from fraud.data import make_uid
from fraud.features.offline import build_uid_features, load_config
from fraud.features.online import count_and_record_uid_windows


@pytest.fixture
def transactions():
    return pd.DataFrame(
        {
            "TransactionID": [101, 102, 103, 104, 105],
            "TransactionDT": [0, 120, 3600, 3600, 3601],
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0, 50.0],
            "card1": [1, 2, 1, 1, 1],
            "addr1": [100, 100, 100, 100, 100],
            "D1": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )


def test_offline_uid_count_1h_reference(transactions):
    config_path = Path(__file__).resolve().parents[1] / "configs" / "features.yaml"
    features = build_uid_features(transactions, load_config(config_path))

    assert features["uid_cnt_1h"].tolist() == [0, 0, 1, 1, 2]


def test_redis_uid_count_and_sum_match_offline(transactions):
    config_path = Path(__file__).resolve().parents[1] / "configs" / "features.yaml"
    config = load_config(config_path)
    window = pd.Timedelta(config["uid_windows"]["1h"])
    windows = {"1h": int(window.total_seconds())}

    columns = ["uid_cnt_1h", "uid_sum_1h"]
    expected = build_uid_features(transactions, config)[columns].to_dict("records")

    events = transactions.assign(uid=make_uid(transactions))
    prefix = f"parity:{uuid4().hex}"

    with Redis(host="127.0.0.1", port=6379) as client:
        actual = []
        try:
            for event in events.itertuples(index=False):
                features = count_and_record_uid_windows(
                    client,
                    uid=event.uid,
                    transaction_id=event.TransactionID,
                    timestamp=event.TransactionDT,
                    amount=event.TransactionAmt,
                    windows=windows,
                    key_prefix=prefix,
                )
                actual.append(features)

            assert actual == expected
        finally:
            keys = [
                f"{prefix}:uid:{uid}:{suffix}"
                for uid in events["uid"].unique()
                for suffix in ("events", "amounts")
            ]
            client.delete(*keys)


def test_repeated_transaction_is_counted_once():
    prefix = f"parity:{uuid4().hex}"
    uid = "card-a"
    events = [
        (101, 100, 10.0),
        (101, 100, 10.0),
        (102, 101, 25.0),
    ]

    with Redis(host="127.0.0.1", port=6379) as client:
        actual = []
        try:
            for transaction_id, timestamp, amount in events:
                features = count_and_record_uid_windows(
                    client,
                    uid=uid,
                    transaction_id=transaction_id,
                    timestamp=timestamp,
                    amount=amount,
                    windows={"1h": 3600},
                    key_prefix=prefix,
                )
                actual.append(features)

            assert actual == [
                {"uid_cnt_1h": 0, "uid_sum_1h": 0.0},
                {"uid_cnt_1h": 0, "uid_sum_1h": 0.0},
                {"uid_cnt_1h": 1, "uid_sum_1h": 10.0},
            ]
        finally:
            client.delete(f"{prefix}:uid:{uid}:events", f"{prefix}:uid:{uid}:amounts")


def test_redis_uid_counts_and_sums_match_offline_across_windows():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "features.yaml"
    config = load_config(config_path)
    windows = {
        name: int(pd.Timedelta(duration).total_seconds())
        for name, duration in config["uid_windows"].items()
    }

    events = pd.DataFrame(
        {
            "TransactionID": [201, 202, 203, 204, 205],
            "TransactionDT": [0, 3601, 86401, 604800, 604801],
            "TransactionAmt": [10.0, 20.0, 30.0, 40.0, 50.0],
            "card1": [1] * 5,
            "addr1": [100] * 5,
        }
    )
    events["D1"] = events["TransactionDT"] // 86400
    events["uid"] = make_uid(events)

    columns = [f"uid_{stat}_{name}" for name in windows for stat in ("cnt", "sum")]
    expected = build_uid_features(events, config)[columns].to_dict("records")

    prefix = f"parity:{uuid4().hex}"
    uid = events.loc[0, "uid"]

    with Redis(host="127.0.0.1", port=6379) as client:
        actual = []
        try:
            for event in events.itertuples(index=False):
                features = count_and_record_uid_windows(
                    client,
                    uid=event.uid,
                    transaction_id=event.TransactionID,
                    timestamp=event.TransactionDT,
                    amount=event.TransactionAmt,
                    windows=windows,
                    key_prefix=prefix,
                )
                actual.append(features)

            assert actual == expected
        finally:
            client.delete(f"{prefix}:uid:{uid}:events", f"{prefix}:uid:{uid}:amounts")


def test_offline_uid_amount_sums_reference(transactions):
    config_path = Path(__file__).resolve().parents[1] / "configs" / "features.yaml"
    features = build_uid_features(transactions, load_config(config_path))

    assert features["uid_sum_1h"].tolist() == [0, 0, 10, 10, 70]
    assert features["uid_sum_24h"].tolist() == [0, 0, 10, 10, 80]
    assert features["uid_sum_7d"].tolist() == [0, 0, 10, 10, 80]
