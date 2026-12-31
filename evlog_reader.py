"""Baca log event biner Vega (.evl) untuk simbol tertentu saja, supaya hemat memori."""
import calendar
import glob
import os
import struct
import time
import zlib

import numpy as np
import pandas as pd

DTYPE = np.dtype([("ev_us", "<i8"), ("recv_us", "<i8"), ("sym", "<i4"), ("flags", "<i4"),
                  ("bid_px", "<i8"), ("ask_px", "<i8"), ("bid_qty", "<i8"), ("ask_qty", "<i8")])
COLS = ["recv_us", "bid_px", "ask_px", "bid_qty", "ask_qty", "flags"]


def read_log(log_dir, want, since_us):
    """DataFrame (recv_us, symbol, bid_px, ask_px, bid_qty, ask_qty, flags) sejak since_us; baris kontrol = '_conn'."""
    frames = []
    for path in sorted(glob.glob(os.path.join(log_dir, "ev-*.evl"))):
        hour = calendar.timegm(time.strptime(os.path.basename(path)[3:13], "%Y%m%d%H")) * 1_000_000
        if hour + 3_600_000_000 <= since_us:
            continue
        names = {}
        with open(path, "rb") as f:
            head = f.read(32)
            if len(head) < 32 or head[:8] != b"VEGAEVL1":
                print("WARN header tidak dikenal:", path)
                continue
            while True:
                bh = f.read(24)
                if len(bh) < 24:
                    break
                magic, kind, count, nbytes, crc, _ = struct.unpack("<IIIIII", bh)
                if magic != 0x314B4C42:
                    break
                body = f.read((nbytes + 7) & ~7)
                if len(body) < ((nbytes + 7) & ~7) or zlib.crc32(body[:nbytes], zlib.crc32(bh[4:16])) != crc:
                    break  # blok terakhir masih ditulis
                if kind == 1:
                    off, names = 0, {}
                    for _i in range(count):
                        sid, ln = struct.unpack_from("<iH", body, off)
                        names[sid] = body[off + 6:off + 6 + ln].decode()
                        off += 6 + ln
                elif kind == 2:
                    ev = np.frombuffer(body, DTYPE, count)
                    ids = [i for i, n in names.items() if n in want] + [-1]
                    ev = ev[(ev["recv_us"] >= since_us) & np.isin(ev["sym"], ids)]
                    if len(ev):
                        d = pd.DataFrame({c: ev[c] for c in COLS})
                        d["symbol"] = np.array([names.get(int(s), "_conn") for s in ev["sym"]], dtype=object)
                        frames.append(d)
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    out["symbol"] = out["symbol"].astype(object)  # duckdb lama tidak mengenal dtype str pandas 3
    return out
