#!/usr/bin/env python3
import argparse
import json
import os
import sqlite3
import sys
import time

import numpy as np

import gap
import regime

MIN_US = 60_000_000
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS trades(delay INTEGER, gated INTEGER, entry_us INTEGER, exit_us INTEGER, side INTEGER,
    net_bps REAL, funding_bps REAL, capacity REAL, prob REAL, reason TEXT, PRIMARY KEY(delay, gated, entry_us));
CREATE TABLE IF NOT EXISTS chunks(until_us INTEGER PRIMARY KEY, dev REAL, prob REAL);
"""


def get(db, key, default=None):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def put(db, **items):
    db.executemany("INSERT OR REPLACE INTO meta VALUES(?,?)", [(k, json.dumps(v)) for k, v in items.items()])


def train(a, start):
    snaps = gap.load_snapshots(os.path.join(a.data, "index"), a.index)
    components = snaps[-1]["components"]
    known = {p + x + "USDT" for c in components for x in c[:2] for p in ("",)}
    listed = {s["symbol"] for s in regime.get("exchangeInfo")["symbols"]}
    known = {s for s in listed if s in known or (s.startswith("1000") and s[4:] in known)}
    w = gap.leg_weights(components, known)
    stamps, dev = regime.history(a.index, w, start, a.train_days, 30, a.cache)
    phi, var, P = regime.fit(dev)
    good = [k for k in range(2) if regime.half_life(phi[k]) * 60 <= a.max_hold_s]
    return dict(phi=phi.tolist(), var=var.tolist(), P=P.tolist(), good=good)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/vega/futures/data"))
    ap.add_argument("--index", default="BTCDOMUSDT")
    ap.add_argument("--db", default="results.sqlite3")
    ap.add_argument("--cache", default="hist")
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--chunk-min", type=int, default=5)
    ap.add_argument("--train-days", type=float, default=30)
    ap.add_argument("--max-hold-s", type=float, default=600)
    a = ap.parse_args()
    db = sqlite3.connect(a.db, timeout=10)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA)
    with db:
        start = get(db, "start_us")
        if start is None:
            start = time.time_ns() // 1000
            put(db, start_us=start, hours=a.hours, index=a.index, status="melatih")
    model = get(db, "model")
    if model is None:
        model = train(a, start)
        with db:
            put(db, model=model)
    end = start + int(get(db, "hours") * 3600e6)
    chunk = a.chunk_min * MIN_US
    tail = int(a.max_hold_s * 1e6) + MIN_US
    done = get(db, "done_us", start)
    cursor = get(db, "cursor", {})
    failures = 0
    while done < end:
        upto = min(done + chunk, end)
        ready = upto + tail + MIN_US
        with db:
            put(db, status="jalan", heartbeat_us=time.time_ns() // 1000)
        if time.time_ns() // 1000 < ready:
            time.sleep(min(30, (ready - time.time_ns() // 1000) / 1e6))
            continue
        records, trial = [], dict(cursor)
        args = ["--data", a.data, "--index", a.index, "--cache", a.cache, "--train-days", "0.5",
                "--max-hold-s", str(a.max_hold_s), "--since-us", str(done - 31 * MIN_US),
                "--until-us", str(upto + tail), "--entry-from-us", str(done), "--entry-to-us", str(upto)]
        try:
            info = gap.main(args, model=model, cursor=trial, records=records)
        except (Exception, SystemExit) as error:
            failures += 1
            print("gagal:", error, file=sys.stderr, flush=True)
            with db:
                put(db, error=str(error))
            if failures < 5:
                time.sleep(60)
                continue
            info, records, trial = None, [], cursor
            with db:
                put(db, skipped=get(db, "skipped", 0) + 1)
        failures, done, cursor = 0, upto, trial
        with db:
            db.executemany("INSERT OR REPLACE INTO trades VALUES(?,?,?,?,?,?,?,?,?,?)", records)
            if info:
                prob = None if np.isnan(info["prob"]) else info["prob"]
                dev = None if np.isnan(info["dev"]) else info["dev"]
                db.execute("INSERT OR REPLACE INTO chunks VALUES(?,?,?)", (upto, dev, prob))
                put(db, legs=info["legs"], cost=info["cost"], error="")
            put(db, done_us=done, cursor=cursor)
        sys.stdout.flush()
    with db:
        put(db, status="selesai")


if __name__ == "__main__":
    main()
