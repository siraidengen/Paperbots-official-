# Compares trading rules. Picks on the older 60% of data, then checks on the newer 40%.
import numpy as np, pandas as pd, yfinance as yf
src = open("bot.py").read()
exec(src[:src.index("# ---------- news bots")].replace("import os, json, html, urllib.request", "import json"))
exec(src[src.index("# ---------- trading teams"):src.index("# ---------- data")])
BASE = {s: m["stop"] for s, m in MARKETS.items()}
DATA = {}
for s in INFO:
    d = yf.Ticker(s).history(period="730d", interval="1h")
    d = d[d.Close > 0]
    if len(d) < 2000: print("Skipped", s, len(d)); continue
    d.index = d.index.tz_convert("UTC").floor("h")
    DATA[s] = d[~d.index.duplicated()]

def make(c, fast, slow, band, long_span):
    f, sl = c.ewm(span=fast, adjust=False).mean(), c.ewm(span=slow, adjust=False).mean()
    vol = c.pct_change().rolling(slow).std().replace(0, np.nan)
    trend = (f/sl - 1)/vol
    big = np.sign(c - c.ewm(span=long_span, adjust=False).mean()) if long_span else None
    d, out = 1, []
    for i, t in enumerate(trend.values):
        want = 1 if t > band else -1 if t < -band else d     # ignore tiny wiggles
        if long_span and abs(t) <= band*3 and big.values[i] != 0: want = int(big.values[i])
        d = want; out.append(d)
    return pd.DataFrame({"price": c, "dir": out, "score": trend.abs() - 0.5*(c/f - 1).abs()/vol}).dropna()

def run(cfg, start, end):
    fast, slow, band, long_span, stopx, cool = cfg
    for k in MARKETS: MARKETS[k]["stop"] = BASE[k]*stopx
    state, cooling, curve = new_state(), {}, []
    for t in TIMES[start:end]:
        now = {s: r[t] for s, r in ROWS.items() if t in r}
        for s in list(cooling):
            if s in now and now[s][1] != cooling[s]: del cooling[s]
        open_now = {s: v for s, v in now.items() if s in state["pos"] or s not in cooling}
        for x in step(state, open_now, {}, str(t)):
            if cool and x["why"] == "stop loss": cooling[x["symbol"]] = 1 if x["side"] == "long" else -1
        curve.append(worth(state))
    c = pd.Series(curve)
    n = sum(x["action"] == "CLOSE" for x in state["trades"])
    return c.iloc[-1] - START_CASH, (c/c.cummax() - 1).min(), n

configs = [(12,48,0,0,1,False)]
for fast, slow in [(12,48),(24,96),(48,192),(96,384)]:
    for band in [0.5, 1.5, 3]:
        for long_span in [0, 600]:
            for stopx in [2, 4]:
                configs.append((fast, slow, band, long_span, stopx, True))
results = []
for cfg in configs:
    fast, slow, band, long_span = cfg[:4]
    ROWS = {}
    for s, d in DATA.items():
        x = make(d.Close, fast, slow, band, long_span).iloc[600:]
        ROWS[s] = dict(zip(x.index, zip(x.price, x.dir, x.score)))
    TIMES = sorted(set().union(*ROWS.values()))
    cut = int(len(TIMES)*0.6)
    results.append((cfg, run(cfg, 0, cut), run(cfg, cut, None)))
print("cfg = fast, slow, band, long trend, stop multiple, cooldown")
def show(tag, r): print(f"RESULT {tag:<8} {r[0]} | older: ${r[1][0]:+,.0f} drop {r[1][1]:.0%} trades {r[1][2]} | newer: ${r[2][0]:+,.0f} drop {r[2][1]:.0%} trades {r[2][2]}")
show("current", results[0])
for r in sorted(results[1:], key=lambda r: r[1][0], reverse=True)[:5]: show("top", r)
print("RESULT positive on newer data:", sum(r[2][0] > 0 for r in results), "of", len(results))
hold = [d.Close.iloc[-1]/d.Close.iloc[int(len(d)*0.6)] - 1 for d in DATA.values()]
print(f"RESULT just buying everything equally, newer period: ${10000*np.mean(hold):+,.0f}")
