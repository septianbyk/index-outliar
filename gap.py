#!/usr/bin/env python3
import argparse
import calendar
import glob
import gzip
import json
import os
import sys

import duckdb
import numpy as np
import pandas as pd
import time

import regime
from evlog_reader import read_log


def load_snapshots(path, symbol):
    rows = []
    for f in sorted(glob.glob(os.path.join(path, "indexinfo-*.jsonl.gz"))):
        try:
            with gzip.open(f, "rt") as h:
                for line in h:
                    r = json.loads(line)
                    if r["symbol"] == symbol:
                        rows.append(r)
        except (EOFError, ValueError):
            pass  # baris terakhir sedang ditulis
    if not rows:
        sys.exit("belum ada rekaman bobot untuk " + symbol)
    return rows


def hour_us(text, fmt):
    return calendar.timegm(time.strptime(text, fmt)) * 1_000_000


def leg_weights(components, known):
    total = sum(c[2] for c in components)
    w, missing = {}, set()
    for base, quote, wt in components:
        for asset, sign in ((base, 1), (quote, -1)):
            if asset == "USDT":
                continue
            names = [asset + "USDT", "1000" + asset + "USDT"]
            sym = next((n for n in names if n in known), None)
            if sym is None:
                missing.add(asset)
                continue
            w[sym] = w.get(sym, 0.0) + sign * wt / total
    if missing:
        sys.exit("tidak ada data untuk komponen: " + ", ".join(sorted(missing)))
    return w


def main(argv=None, model=None, cursor=None, records=None):
    here = os.path.expanduser("~/vega/futures/data")  # hanya dibaca
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=here)
    ap.add_argument("--index", default="BTCDOMUSDT")
    ap.add_argument("--hours", type=int, default=6, help="rentang data ke belakang")
    ap.add_argument("--step-ms", type=int, default=100)
    ap.add_argument("--window-min", type=float, default=30)
    ap.add_argument("--fee-bps", type=float, default=5.0, help="taker fee per transaksi")
    ap.add_argument("--buffer-bps", type=float, default=5.0)
    ap.add_argument("--max-hold-s", type=float, default=600)
    ap.add_argument("--delays", default="5,10,20")
    ap.add_argument("--max-age-ms", type=int, default=5000)
    ap.add_argument("--train-days", type=float, default=30)
    ap.add_argument("--p-enter", type=float, default=0.7)
    ap.add_argument("--p-exit", type=float, default=0.3)
    ap.add_argument("--stop-bps", type=float, default=30.0)
    ap.add_argument("--cache", default="hist")
    ap.add_argument("--log-minutes", type=float, help="rentang dalam menit, menggantikan --hours")
    ap.add_argument("--since-us", type=int)
    ap.add_argument("--until-us", type=int)
    ap.add_argument("--entry-from-us", type=int, default=0)
    ap.add_argument("--entry-to-us", type=int, default=2 ** 62)
    a = ap.parse_args(argv)
    cursor = {} if cursor is None else cursor

    con = duckdb.connect()
    con.execute("SET memory_limit='1GB'; SET threads=1")
    snaps = load_snapshots(os.path.join(a.data, "index"), a.index)
    # Jam yang masih punya berkas log dibaca dari log; jam sebelumnya dari Parquet. Tidak ada baris ganda.
    hours = a.log_minutes / 60 if a.log_minutes else a.hours
    since = a.since_us or time.time_ns() // 1000 - int(hours * 3600e6)
    assets = {x for r in snaps for c in r["components"] for x in c[:2]}
    names = {p + x + "USDT" for x in assets for p in ("", "1000")} | {a.index}
    log_dir = os.path.join(a.data, "log")
    log_hours = [hour_us(os.path.basename(f)[3:13], "%Y%m%d%H") for f in glob.glob(os.path.join(log_dir, "ev-*.evl"))]
    boundary = min(log_hours, default=2 ** 62)
    tail = read_log(log_dir, names, since)
    files = []
    for f in sorted(glob.glob(os.path.join(a.data, "events", "date=*", "hour=*", "*.parquet"))):
        day, hh = f.split(os.sep)[-3:-1]
        start = hour_us(day[5:] + hh[5:], "%Y-%m-%d%H")
        if start < boundary and start + 3_600_000_000 > since:
            files.append(f)
    cols = "recv_us, symbol, bid_px, ask_px, bid_qty, ask_qty, flags"
    parts = []
    if files:
        con.execute("CREATE TABLE want AS SELECT unnest(?) AS s", [sorted(names) + ["_conn"]])
        parts.append("SELECT %s FROM read_parquet(%s, hive_partitioning=false) WHERE recv_us >= %d AND recv_us < %d"
                     " AND symbol IN (SELECT s FROM want)"
                     % (cols, json.dumps(files).replace('"', "'"), since, boundary))
    if tail is not None:
        con.register("tail", tail)
        parts.append("SELECT %s FROM tail" % cols)
    if not parts:
        sys.exit("tidak ada data di log maupun Parquet untuk rentang itu")
    con.execute("CREATE TABLE src AS SELECT * FROM (" + " UNION ALL ".join(parts) + ") WHERE recv_us < %d"
                % (a.until_us or 2 ** 62))
    src = "src"
    first, last, n = con.execute("SELECT min(recv_us), max(recv_us), count(*) FROM src").fetchone()
    if not n:
        sys.exit("tidak ada data untuk rentang itu")
    n_log = 0 if tail is None else len(tail)
    label = "%.0f menit (%d baris Parquet, %d baris log)" % ((last - first) / 60e6, n - n_log, n_log)
    known = {r[0] for r in con.execute("SELECT DISTINCT symbol FROM " + src).fetchall()}

    t_first, t_last = con.execute("SELECT min(recv_us), max(recv_us) FROM " + src).fetchone()
    mid_snap = min(snaps, key=lambda r: abs(r["recv_us"] - (t_first + t_last) // 2))
    if len({tuple(sorted((c[0], c[1]) for c in r["components"])) for r in snaps}) > 1:
        print("WARN susunan komponen pernah berubah; hasil memakai satu susunan")
    w = leg_weights(mid_snap["components"], known)
    if a.index not in known:
        sys.exit("tidak ada quote untuk " + a.index)

    want = [a.index] + list(w)
    df = con.execute(
        "SELECT recv_us, symbol, bid_px, ask_px, bid_qty, ask_qty FROM " + src +
        " WHERE symbol IN (SELECT unnest(?)) AND flags & 255 IN (0,4) AND bid_px > 0 AND ask_px >= bid_px"
        " ORDER BY symbol, recv_us", [want]).df()
    downs = np.array([r[0] for r in con.execute(
        "SELECT recv_us FROM " + src + " WHERE flags & 255 IN (2,3) ORDER BY 1").fetchall()], dtype=np.int64)
    q = {s: (g.recv_us.to_numpy(), np.log(g.bid_px.to_numpy() * 1e-8), np.log(g.ask_px.to_numpy() * 1e-8),
             g.bid_qty.to_numpy() * 1e-8 * g.bid_px.to_numpy() * 1e-8,
             g.ask_qty.to_numpy() * 1e-8 * g.ask_px.to_numpy() * 1e-8)
         for s, g in df.groupby("symbol", sort=False)}
    absent = [s for s in want if s not in q]
    if absent:
        sys.exit("tidak ada quote untuk: " + ", ".join(absent))

    def spreads(t):
        """(mid, jual, beli) spread pada waktu t. jual = short index + long hedge; beli = kebalikannya."""
        last_down = np.concatenate(([0], downs))[np.searchsorted(downs, t, "right")]
        ok = np.ones(len(t), bool)
        mid, sell, buy = np.zeros(len(t)), np.zeros(len(t)), np.zeros(len(t))
        for s in want:
            ts, bid, ask = q[s][:3]
            i = np.searchsorted(ts, t, "right") - 1
            ok &= (i >= 0) & (ts[i] >= last_down) & (t - ts[i] <= a.max_age_ms * 1000)
            b, k = bid[i], ask[i]
            m = np.log((np.exp(b) + np.exp(k)) / 2)
            if s == a.index:
                mid += m
                sell += b
                buy += k
            else:
                x = w[s]
                mid -= x * m
                sell -= x * (k if x > 0 else b)
                buy -= x * (b if x > 0 else k)
        for v in (mid, sell, buy):
            v[~ok] = np.nan
        return mid, sell, buy

    step = a.step_ms * 1000
    t = np.arange(max(v[0][0] for v in q.values()), t_last, step, dtype=np.int64)
    mid, sell, buy = spreads(t)
    win = int(a.window_min * 60_000_000 / step)
    mean = pd.Series(mid).rolling(win, min_periods=win // 2).mean().shift(1).to_numpy()

    gross = 1 + sum(abs(x) for x in w.values())
    cost = 2 * a.fee_bps * gross * 1e-4
    thr = cost + a.buffer_bps * 1e-4
    dev = (mid - mean) * 1e4
    print("data: %s, %d kaki hedge, biaya fee bolak-balik %.1f bps" % (label, len(w), cost * 1e4))

    pick = [r for r in snaps if t[0] <= r["recv_us"] <= t[-1]]
    if len(pick) > 5:
        ts = np.array([r["recv_us"] for r in pick], dtype=np.int64)
        fair = sum(x * np.log((np.exp(q[s][1]) + np.exp(q[s][2]))[np.searchsorted(q[s][0], ts, "right") - 1] / 2)
                   for s, x in w.items())
        res = (np.log([r["index_price"] for r in pick]) - fair) * 1e4
        print("cek rumus: simpangan baku (index resmi - nilai wajar) = %.2f bps" % res.std())
    if np.isnan(dev).all():
        sys.exit("data kurang panjang untuk jendela rata-rata")
    print("penyimpangan mid (bps): p50=%.2f p99=%.2f maks=%.2f" % tuple(
        np.nanpercentile(np.abs(dev), [50, 99, 100])))

    stamps, hist_dev = regime.history(a.index, w, int(t[-1]), a.train_days + (t[-1] - t[0]) / 86400e6,
                                      int(a.window_min), a.cache)
    if model:
        phi, var, P = (np.array(model[k]) for k in ("phi", "var", "P"))
    else:
        phi, var, P = regime.fit(hist_dev[stamps <= t[0]])
    good = [k for k in range(2) if regime.half_life(phi[k]) * 60 <= a.max_hold_s]
    if len(good) != 1:
        print("WARN %d rezim lolos syarat half-life; filter %s" % (len(good), "tidak menyaring" if good else "memblokir semua"))
    for k in range(2):
        print("rezim %d%s: phi=%.3f half-life=%.1f mnt sigma=%.2f bps durasi=%.0f mnt"
              % (k, " (boleh trade)" if k in good else "", phi[k], regime.half_life(phi[k]), np.sqrt(var[k]),
                 1 / max(1 - P[k, k], 1e-9)))
    prob = regime.filtered(hist_dev, phi, var, P, good)
    at = np.searchsorted(stamps, t, "right") - 1
    p_now = np.where((at >= 0) & (t - stamps[at] <= 120_000_000), prob[at], np.nan)

    half = (buy - sell) / 2
    with np.errstate(invalid="ignore"):
        side = np.where(sell - mean > thr + half, -1, np.where(mean - buy > thr + half, 1, 0))
    fund = {sym: regime.funding(sym, int(t[0]), int(t[-1]) + 1) for sym in want}

    def funding_cost(side_, start_, stop_):
        total = 0.0
        for sym, rows in fund.items():
            x = 1.0 if sym == a.index else -w[sym]
            total += sum(side_ * x * rate for when, rate in rows if start_ < when <= stop_)
        return total

    def capacity(side_, when):
        caps = []
        for sym in want:
            x = 1.0 if sym == a.index else -w[sym]
            ts, _, _, bid_usd, ask_usd = q[sym]
            k = np.searchsorted(ts, when, "right") - 1
            caps.append((bid_usd if side_ * x < 0 else ask_usd)[k] / abs(x))
        return min(caps)

    hold = int(a.max_hold_s * 1_000_000 / step)
    for d_ms in [int(x) for x in a.delays.split(",")]:
        d = d_ms * 1000
        _, sell_d, buy_d = spreads(t + d)
        for name, gated in (("tanpa filter", False), ("filter rezim", True)):
            key = "%d|%d" % (d_ms, gated)
            pnl, size, stuck = [], [], 0
            i = int(np.searchsorted(t, max(a.entry_from_us, cursor.get(key, 0))))
            while i < len(t) and t[i] < a.entry_to_us:
                sd = side[i]
                if sd == 0 or (gated and not p_now[i] >= a.p_enter):
                    i += 1
                    continue
                entry = sell_d[i] if sd < 0 else buy_d[i]
                if np.isnan(entry):
                    i += 1
                    continue
                exit_px = buy_d if sd < 0 else sell_d
                j, leave = i + 1, False
                while j < len(t):
                    adverse = sd * (mid[j] - mid[i]) * 1e4 <= -a.stop_bps
                    leave = (leave or j - i >= hold or sd * (mid[j] - mean[j]) >= 0 or adverse
                             or (gated and p_now[j] < a.p_exit))
                    if leave and not np.isnan(exit_px[j]):
                        break
                    j += 1
                if j >= len(t):
                    stuck += 1
                    cursor[key] = int(t[-1])
                    if records is not None:
                        records.append((d_ms, int(gated), int(t[i]), None, int(sd), None, None, None, None, "stuck"))
                    break
                paid = funding_cost(sd, t[i] + d, t[j] + d)
                pnl.append((sd * (exit_px[j] - entry) - cost - paid) * 1e4)
                size.append(capacity(sd, t[i] + d))
                cursor[key] = int(t[j]) + step
                if records is not None:
                    reason = ("reversi" if sd * (mid[j] - mean[j]) >= 0 else
                              "stop" if sd * (mid[j] - mid[i]) * 1e4 <= -a.stop_bps else
                              "waktu" if j - i >= hold else "rezim")
                    records.append((d_ms, int(gated), int(t[i]), int(t[j]), int(sd), float(pnl[-1]),
                                    float(paid * 1e4), float(size[-1]), float(p_now[i]), reason))
                i = j + 1
            head = "jeda %3d ms %s:" % (d_ms, name)
            if pnl:
                curve = np.concatenate(([0], np.cumsum(pnl)))
                print("%s %d trade, rata-rata %.2f bps, menang %.0f%%, total %.1f bps, max drawdown %.1f bps, "
                      "terburuk %.1f bps, kapasitas median $%.0f, belum tertutup %d"
                      % (head, len(pnl), np.mean(pnl), 100 * np.mean(np.array(pnl) > 0), curve[-1],
                         np.max(np.maximum.accumulate(curve) - curve), min(pnl), np.median(size), stuck))
            else:
                print("%s 0 trade, belum tertutup %d" % (head, stuck))
    last_p = p_now[-1]
    return dict(dev=float(dev[-1]), prob=float(last_p), at=int(t[-1]), legs=len(w), cost=float(cost * 1e4))


if __name__ == "__main__":
    main()
