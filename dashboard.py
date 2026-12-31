#!/usr/bin/env python3
import argparse
import json
import select
import sqlite3
import sys
import termios
import time
import tty
from datetime import datetime

import plotext as plt
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

BG, FG, DIM = (13, 17, 23), (201, 209, 217), (110, 118, 129)
GREEN, RED, BLUE, YELLOW = (63, 185, 80), (248, 81, 73), (88, 166, 255), (210, 153, 34)
BASE = "#c9d1d9 on #0d1117"
VIEWS = ("RINGKASAN", "SKENARIO", "TRADE", "REZIM")


def rgb(c):
    return "rgb(%d,%d,%d)" % c


def panel(body, title):
    return Panel(body, title=title, border_style=rgb(DIM), style=BASE)


def chart(width, height, draw):
    plt.clf()
    plt.clear_data()
    plt.theme("clear")
    plt.limit_size(False, False)
    plt.plotsize(max(width, 20), max(height, 6))
    plt.canvas_color(BG)
    plt.axes_color(BG)
    plt.ticks_color(DIM)
    draw()
    return Text.from_ansi(plt.build())


def table(*columns):
    result = Table(box=None, padding=(0, 1), header_style=rgb(BLUE))
    for i, name in enumerate(columns):
        result.add_column(name, justify="left" if i == 0 else "right", no_wrap=True)
    return result


def signed(value):
    return Text("%.2f" % value, style=rgb(GREEN if value > 0 else RED))


def stats(trades):
    pnl = [t["net_bps"] for t in trades if t["net_bps"] is not None]
    curve, peak, drawdown, total = [0.0], 0.0, [0.0], 0.0
    for x in pnl:
        total += x
        peak = max(peak, total)
        curve.append(total)
        drawdown.append(total - peak)
    n = len(pnl)
    gain, loss = sum(x for x in pnl if x > 0), -sum(x for x in pnl if x <= 0)
    return dict(n=n, total=total, mean=total / n if n else 0.0, win=sum(x > 0 for x in pnl) / n if n else 0.0,
                dd=-min(drawdown), worst=min(pnl, default=0.0), pf=gain / loss if loss else float("nan"),
                funding=sum(t["funding_bps"] or 0 for t in trades), stuck=len(trades) - n,
                curve=curve, drawdown=drawdown)


def load(path):
    db = sqlite3.connect("file:%s?mode=ro" % path, uri=True, timeout=2)
    db.row_factory = sqlite3.Row
    try:
        meta = {r["key"]: json.loads(r["value"]) for r in db.execute("SELECT * FROM meta")}
        trades = db.execute("SELECT * FROM trades ORDER BY entry_us").fetchall()
        chunks = db.execute("SELECT * FROM chunks ORDER BY until_us").fetchall()
    finally:
        db.close()
    groups = {}
    for t in trades:
        groups.setdefault((t["delay"], t["gated"]), []).append(t)
    return meta, groups, chunks


def label(key):
    return "%d ms %s" % (key[0], "filter rezim" if key[1] else "tanpa filter")


def page_summary(meta, groups, chunks, key, w, h):
    s = stats(groups[key])
    rows = Table.grid(padding=(0, 2), expand=True)
    rows.add_column()
    rows.add_column(justify="right")
    for name, value in (("trade", "%d" % s["n"]), ("total bps", signed(s["total"])),
                        ("rata-rata bps", signed(s["mean"])), ("win rate", "%.0f%%" % (100 * s["win"])),
                        ("profit factor", "%.2f" % s["pf"]), ("max drawdown bps", "%.1f" % s["dd"]),
                        ("trade terburuk bps", "%.1f" % s["worst"]), ("funding bps", "%.2f" % s["funding"]),
                        ("belum tertutup", "%d" % s["stuck"])):
        rows.add_row(name, value)
    top, left = h // 2, w * 2 // 3

    def draw_equity():
        plt.plot(s["curve"], color=GREEN, marker="braille")
        plt.xlabel("trade")

    def draw_drawdown():
        plt.plot(s["drawdown"], color=RED, marker="braille", fillx=True)

    root = Layout()
    root.split_row(Layout(name="l", size=left), Layout(panel(rows, "Metrik")))
    root["l"].split_column(
        Layout(panel(chart(left - 4, top - 2, draw_equity), "Equity kumulatif (bps)"), size=top),
        Layout(panel(chart(left - 4, h - top - 2, draw_drawdown), "Drawdown")))
    return root


def page_scenarios(meta, groups, chunks, key, w, h):
    result = table("SKENARIO", "TRADE", "TOTAL BPS", "AVG BPS", "WIN", "MAX DD", "TERBURUK", "MACET")
    for k in sorted(groups):
        s = stats(groups[k])
        result.add_row(label(k), str(s["n"]), signed(s["total"]), signed(s["mean"]), "%.0f%%" % (100 * s["win"]),
                       "%.1f" % s["dd"], "%.1f" % s["worst"], str(s["stuck"]))
    return Layout(panel(result, "Perbandingan jeda dan filter"))


def page_trades(meta, groups, chunks, key, w, h):
    result = table("MASUK", "TAHAN s", "SISI INDEX", "NET BPS", "P(REZIM)", "KAPASITAS $", "KELUAR KARENA")
    for t in groups[key][::-1][: h - 3]:
        closed = t["exit_us"] is not None
        result.add_row(datetime.fromtimestamp(t["entry_us"] / 1e6).strftime("%d/%m %H:%M:%S"),
                       "%.1f" % ((t["exit_us"] - t["entry_us"]) / 1e6) if closed else "-",
                       "long" if t["side"] > 0 else "short", signed(t["net_bps"]) if closed else "-",
                       "-" if t["prob"] is None else "%.2f" % t["prob"],
                       "%.0f" % t["capacity"] if closed else "-", t["reason"])
    return Layout(panel(result, "Trade terakhir: " + label(key)))


def page_regime(meta, groups, chunks, key, w, h):
    model = meta.get("model")
    info = table("REZIM", "PHI", "SIGMA BPS", "DURASI MNT", "BOLEH TRADE")
    if model:
        for k in range(2):
            info.add_row(str(k), "%.3f" % model["phi"][k], "%.2f" % model["var"][k] ** 0.5,
                         "%.0f" % (1 / max(1 - model["P"][k][k], 1e-9)), "ya" if k in model["good"] else "tidak")
    half = (h - 6) // 2

    def series(field, color):
        def draw():
            values = [c[field] for c in chunks if c[field] is not None]
            if values:
                plt.plot(values, color=color, marker="braille")
        return draw

    root = Layout()
    root.split_column(Layout(panel(info, "Model Markov"), size=6),
                      Layout(panel(chart(w - 4, half - 2, series("prob", BLUE)), "P(boleh trade) per potongan"), size=half),
                      Layout(panel(chart(w - 4, h - 8 - half, series("dev", YELLOW)), "Penyimpangan bps per potongan")))
    return root


def render(data, view, choice, console):
    meta, groups, chunks = data
    w, h = console.size
    keys = sorted(groups)
    key = keys[choice % len(keys)] if keys else None
    now = time.time_ns() // 1000
    status = meta.get("status", "-")
    if status == "jalan" and now - meta.get("heartbeat_us", 0) > 600e6:
        status = "macet?"
    start = meta.get("start_us", now)
    head = Text(style=BASE)
    head.append("GAP-ARB PAPER | %s | %s | diproses %.1f/%.0f jam | tertinggal %.0f mnt | dilewati %d | %s\n" % (
        status.upper(), meta.get("index", "-"), (meta.get("done_us", start) - start) / 3600e6, meta.get("hours", 0),
        (now - meta.get("done_us", now)) / 60e6, meta.get("skipped", 0), label(key) if key else "-"))
    for i, name in enumerate(VIEWS):
        head.append(" [%d] %s " % (i + 1, name), style="bold %s on %s" % (rgb(BG), rgb(BLUE)) if i == view else BASE)
    head.append("   [c] skenario  [q] keluar")
    if key is None and view != 3:
        body = panel("belum ada trade. " + meta.get("error", ""), "Status")
    else:
        body = (page_summary, page_scenarios, page_trades, page_regime)[view](meta, groups, chunks, key, w, h - 2)
    root = Layout()
    root.split_column(Layout(head, size=2), Layout(body))
    return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="results.sqlite3")
    ap.add_argument("--refresh-sec", type=float, default=5.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    console = Console(color_system="truecolor")
    data = load(a.db)
    if a.once:
        for view in range(len(VIEWS)):
            console.print(render(data, view, 0, console), height=console.size.height)
        return
    view = choice = 0
    old = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin)
        with Live(render(data, view, choice, console), console=console, screen=True, auto_refresh=False) as live:
            due = time.monotonic() + a.refresh_sec
            while True:
                key = sys.stdin.read(1) if select.select([sys.stdin], [], [], 0.2)[0] else ""
                if key == "q":
                    break
                if key in ("1", "2", "3", "4"):
                    view = int(key) - 1
                elif key == "c":
                    choice += 1
                timed = time.monotonic() >= due
                if timed:
                    try:
                        data = load(a.db)
                    except sqlite3.OperationalError:
                        pass
                    due = time.monotonic() + a.refresh_sec
                if key or timed:
                    live.update(render(data, view, choice, console), refresh=True)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)


if __name__ == "__main__":
    main()
