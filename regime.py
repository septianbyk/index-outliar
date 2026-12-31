import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

API = "https://fapi.binance.com/fapi/v1/"
MIN_MS = 60_000


def get(endpoint, **params):
    url = API + endpoint + "?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                return json.load(r)
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def paged(endpoint, start, end, limit, stamp, **params):
    rows = []
    while start < end:
        batch = get(endpoint, startTime=start, endTime=end - 1, limit=limit, **params)
        if not batch:
            break
        rows += batch
        start = stamp(batch[-1]) + 1
        time.sleep(0.25)
        if len(batch) < limit:
            break
    return rows


def closes(symbol, start, end, cache):
    path = os.path.join(cache, symbol + ".csv.gz")
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["open_ms", "close"])
    have = old[(old.open_ms >= start) & (old.open_ms < end)]
    spans = [(start, end)]
    if len(have):
        spans = [(start, int(have.open_ms.min())), (int(have.open_ms.max()) + MIN_MS, end)]
    new = [(r[0], float(r[4])) for a, b in spans
           for r in paged("klines", a, b, 1500, lambda r: r[0], symbol=symbol, interval="1m")]
    if new:
        add = pd.DataFrame(new, columns=old.columns)
        old = (add if old.empty else pd.concat([old, add])).drop_duplicates("open_ms").sort_values("open_ms")
        os.makedirs(cache, exist_ok=True)
        old.to_csv(path, index=False)
    s = old[(old.open_ms >= start) & (old.open_ms < end)]
    return pd.Series(s.close.to_numpy(float), index=s.open_ms.to_numpy(np.int64))


def funding(symbol, start_us, end_us):
    rows = paged("fundingRate", start_us // 1000, end_us // 1000, 1000, lambda r: r["fundingTime"], symbol=symbol)
    return [(r["fundingTime"] * 1000, float(r["fundingRate"])) for r in rows]


def history(index, weights, end_us, days, window_min, cache):
    end = end_us // 1000 // MIN_MS * MIN_MS
    start = end - int(days * 1440) * MIN_MS
    px = pd.DataFrame({s: closes(s, start, end, cache) for s in [index] + list(weights)})
    px = px.reindex(np.arange(start, end, MIN_MS))
    spread = np.log(px[index]) - sum(w * np.log(px[s]) for s, w in weights.items())
    spread[px.isna().any(axis=1)] = np.nan
    mean = spread.rolling(window_min, min_periods=window_min // 2).mean().shift(1)
    return (px.index.to_numpy(np.int64) + MIN_MS) * 1000, ((spread - mean) * 1e4).to_numpy()


def densities(y, x, phi, var):
    e = y[:, None] - x[:, None] * phi
    return np.exp(-0.5 * e * e / var) / np.sqrt(2 * np.pi * var) + 1e-300


def hamilton(lik, P):
    filt, pred, ll = np.zeros_like(lik), np.zeros_like(lik), 0.0
    p = np.full(len(P), 1 / len(P))
    for t in range(len(lik)):
        pred[t] = p @ P
        joint = pred[t] * lik[t]
        total = joint.sum()
        filt[t] = p = joint / total
        ll += np.log(total)
    return filt, pred, ll


def fit(dev, iterations=200, tol=1e-6):
    ok = np.isfinite(dev[1:]) & np.isfinite(dev[:-1])
    y, x = dev[1:][ok], dev[:-1][ok]
    if len(y) < 2000:
        raise ValueError("history terlalu pendek: %d pasangan" % len(y))
    base = np.dot(x, y) / np.dot(x, x)
    v = np.var(y - base * x)
    phi = np.array([base * 0.8, min(base * 1.1, 0.999)])
    var = np.array([v * 0.5, v * 2.0])
    P = np.array([[0.97, 0.03], [0.03, 0.97]])
    previous = -np.inf
    for _ in range(iterations):
        lik = densities(y, x, phi, var)
        filt, pred, ll = hamilton(lik, P)
        smooth = filt.copy()
        counts = np.zeros((2, 2))
        for t in range(len(y) - 2, -1, -1):
            joint = filt[t][:, None] * P * (smooth[t + 1] / pred[t + 1])[None, :]
            smooth[t] = joint.sum(1)
            counts += joint
        P = counts / counts.sum(1, keepdims=True)
        phi = (smooth * (x * y)[:, None]).sum(0) / (smooth * (x * x)[:, None]).sum(0)
        e = y[:, None] - x[:, None] * phi
        var = np.maximum((smooth * e * e).sum(0) / smooth.sum(0), 1e-8)
        if ll - previous < tol * abs(ll):
            break
        previous = ll
    return phi, var, P


def filtered(dev, phi, var, P, good):
    out = np.full(len(dev), np.nan)
    p = np.full(2, 0.5)
    for t in range(1, len(dev)):
        p = p @ P
        if np.isfinite(dev[t]) and np.isfinite(dev[t - 1]):
            joint = p * densities(dev[t:t + 1], dev[t - 1:t], phi, var)[0]
            p = joint / joint.sum()
            out[t] = p[good].sum()
    return out


def half_life(phi):
    return np.log(0.5) / np.log(phi) if 0 < phi < 1 else (0.0 if phi <= 0 else np.inf)
