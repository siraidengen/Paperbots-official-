import matplotlib
matplotlib.use("Agg")

START_CASH  = 10_000
PAPER_START = "2026-12-16"   # first day the paper account makes decisions
VOTES_TO_BUY = 3             # how many of a team's 5 bots must agree

# market: symbols, max per position, max for the market, trading cost per side, stop loss
MARKETS = {
 "stocks":  dict(symbols=["SPY","QQQ","AAPL","MSFT","NVDA"], per=0.10, cap=0.40, cost=0.001, stop=0.08),
 "futures": dict(symbols=["ES=F","NQ=F","GC=F","CL=F"],      per=0.08, cap=0.25, cost=0.001, stop=0.06),
 "crypto":  dict(symbols=["BTC-USD","ETH-USD","SOL-USD"],    per=0.08, cap=0.25, cost=0.005, stop=0.15),
 "meme":    dict(symbols=["DOGE-USD","SHIB-USD"],            per=0.03, cap=0.05, cost=0.015, stop=0.20),
}
MAX_DRAWDOWN = 0.15   # fall this far from the peak and it sells everything
COOLDOWN_DAYS = 30    # then waits this long

import numpy as np, pandas as pd, yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
INFO = {s: m for m, c in MARKETS.items() for s in c["symbols"]}
DATA = {}
for s in INFO:
    try:
        d = yf.Ticker(s).history(start="2020-01-01", auto_adjust=True)
        d.index = d.index.tz_localize(None).normalize()
        d = d[["Open","High","Low","Close","Volume"]].dropna()
        d = d[(d.index < today) & (d.Open > 0) & (d.Close > 0)]   # finished days only
        d = d[~d.index.duplicated()]
        if len(d) < 300: raise ValueError("not enough history")
        DATA[s] = d
    except Exception as e:
        print("Skipped", s, "-", e)
if not DATA: raise SystemExit("No data. Wait a few minutes and run again.")
for s, d in DATA.items():
    age = (today - d.index[-1]).days
    if age > 5: print("WARNING:", s, "data is", age, "days old")
print(len(DATA), "markets loaded")

def hold(enter, leave):
    """1 while in a trade, 0 otherwise."""
    state, out = 0, []
    for e, x in zip(enter, leave):
        if state == 0 and e: state = 1
        elif state == 1 and x: state = 0
        out.append(state)
    return pd.Series(out, index=enter.index)

def trend_bot(d):
    fast, slow = d.Close.rolling(50).mean(), d.Close.rolling(200).mean()
    return ((d.Close > fast) & (fast > slow)).astype(int)

def breakout_bot(d):
    return hold(d.Close > d.High.rolling(20).max().shift(1),
                d.Close < d.Low.rolling(10).min().shift(1))

def dip_bot(d):
    ch = d.Close.diff()
    up = ch.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    dn = (-ch.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rsi = 100 - 100/(1 + up/dn)
    return hold(rsi < 35, rsi > 55)

def momentum_bot(d):
    return ((d.Close > d.Close.shift(60)) & (d.Close > d.Close.shift(20))).astype(int)

def ai_probability(d):
    c = d.Close
    X = pd.DataFrame({
        "r1": c.pct_change(), "r5": c.pct_change(5), "r20": c.pct_change(20),
        "vol": c.pct_change().rolling(20).std(),
        "gap": c/c.rolling(50).mean() - 1,
        "volume": np.log1p(d.Volume) - np.log1p(d.Volume).rolling(20).mean(),
    }).replace([np.inf, -np.inf], np.nan)
    future = d.Open.shift(-6)/d.Open.shift(-1) - 1   # buy next open, hold 5 days
    y = (future > 0).astype(int)
    prob = pd.Series(np.nan, index=d.index)
    ok = X.notna().all(axis=1)
    for i in range(300, len(d), 40):                 # retrain every 40 bars
        past = np.arange(0, i-6)                     # only outcomes already known
        past = past[ok.values[past]]
        test = np.arange(i, min(i+40, len(d)))
        test = test[ok.values[test]]
        if len(past) < 150 or len(test) == 0 or y.iloc[past].nunique() < 2: continue
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
        model.fit(X.iloc[past], y.iloc[past])
        prob.iloc[test] = model.predict_proba(X.iloc[test])[:, 1]
    return prob

SIG = {}
for s, d in DATA.items():
    p = ai_probability(d)
    t = pd.DataFrame({"trend": trend_bot(d), "breakout": breakout_bot(d),
                      "dip": dip_bot(d), "ai": (p > 0.55).astype(int),
                      "momentum": momentum_bot(d)})
    t["votes"] = t.sum(axis=1)
    t["ai_prob"] = p
    SIG[s] = t
print("Bots ready")

BLOCKS = set()   # (day, symbol) buys stopped by the news bot

def simulate(first, last=None):
    dates = sorted(set().union(*[d.index for d in DATA.values()]))
    dates = [x for x in dates if x >= pd.Timestamp(first) and (last is None or x < pd.Timestamp(last))]
    cash, pos, orders, price = START_CASH, {}, {}, {}
    blocked, trades, curve = set(), [], {}
    peak, pause_until = START_CASH, None

    def worth(): return cash + sum(p["units"]*price[s] for s, p in pos.items())

    for day in dates:
        live = [s for s in DATA if day in DATA[s].index]
        for s in live: price[s] = DATA[s].at[day, "Open"]
        # fill yesterday's orders, sells first
        for s in sorted([s for s in live if s in orders], key=lambda s: orders[s][0] != "SELL"):
            side, why = orders.pop(s)
            m = MARKETS[INFO[s]]
            if side == "SELL" and s in pos:
                p = pos.pop(s)
                got = p["units"]*price[s]*(1-m["cost"])
                cash += got
                trades.append((day.date(), "SELL", s, price[s], got - p["paid"], why))
            elif side == "BUY" and s not in pos:
                eq = worth()
                used = sum(p["units"]*price[k] for k, p in pos.items() if INFO[k] == INFO[s])
                spend = min(m["per"]*eq, m["cap"]*eq - used, cash)
                if spend < 25: continue
                units = spend*(1-m["cost"])/price[s]
                cash -= spend
                pos[s] = dict(units=units, entry=price[s], paid=spend)
                trades.append((day.date(), "BUY", s, price[s], 0.0, why))
        # end of day
        for s in live: price[s] = DATA[s].at[day, "Close"]
        eq = worth(); curve[day] = eq
        if pause_until is not None and day >= pause_until:
            pause_until, peak = None, eq
        peak = max(peak, eq)
        if pause_until is None and eq < peak*(1-MAX_DRAWDOWN):
            pause_until = day + pd.Timedelta(days=COOLDOWN_DAYS)
            orders = {s: ("SELL", "drawdown limit") for s in pos}
        if pause_until is not None: continue
        for s in live:
            votes = SIG[s].at[day, "votes"]
            if votes < VOTES_TO_BUY: blocked.discard(s)
            orders.pop(s, None)
            if s in pos:
                if price[s] < pos[s]["entry"]*(1-MARKETS[INFO[s]]["stop"]):
                    orders[s] = ("SELL", "stop loss"); blocked.add(s)
                elif votes < VOTES_TO_BUY:
                    orders[s] = ("SELL", "bots turned off")
            elif votes >= VOTES_TO_BUY and s not in blocked and (str(day.date()), s) not in BLOCKS:
                orders[s] = ("BUY", f"{INFO[s]} team, {int(votes)} of 5")
    log = pd.DataFrame(trades, columns=["date","side","symbol","price","profit","why"])
    return pd.Series(curve, dtype=float), log, orders, pos, price, pause_until

def report(name, c):
    years = (c.index[-1]-c.index[0]).days/365.25
    yearly = (c.iloc[-1]/c.iloc[0])**(1/years)-1
    drop = (c/c.cummax()-1).min()
    print(f"{name:<12} per year {yearly:+.1%} | worst drop {drop:.1%}")

curve, log, *_ = simulate("2022-01-01", PAPER_START)
report("Bot team", curve)
if "SPY" in DATA:
    spy = DATA["SPY"].Close
    report("Just buy SPY", spy[(spy.index >= "2022-01-01") & (spy.index < PAPER_START)])
sells = log[log.side == "SELL"]
if len(sells):
    print(f"{len(sells)} closed trades, {(sells.profit > 0).mean():.0%} profitable")
    by = sells.assign(market=sells.symbol.map(INFO)).groupby("market").profit.sum().round(0)
    print("\nProfit or loss by market ($):"); print(by.to_string())
curve.plot(figsize=(8,3), title="Bot team, fake money");

rows = []
for s, d in DATA.items():
    g = SIG[s].iloc[-1]
    usual = d.Volume.iloc[-21:-1].mean()
    rows.append(dict(team=INFO[s], symbol=s, price=float(f"{d.Close.iloc[-1]:.6g}"),
        day=f"{d.Close.iloc[-1]/d.Close.iloc[-2]-1:+.1%}",
        volume=f"{d.Volume.iloc[-1]/usual:.1f}x" if usual > 0 else "-",
        votes=int(g.votes),
        bots=" ".join(b for b in ["trend","breakout","dip","ai","momentum"] if g[b]) or "-"))
rows_scan = rows
pd.DataFrame(rows).sort_values(["team","votes"], ascending=[True,False]).reset_index(drop=True)

import re, json, os, functools, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

NAMES = {"SPY":"S&P 500","QQQ":"Nasdaq 100","AAPL":"Apple stock","MSFT":"Microsoft stock",
  "NVDA":"Nvidia stock","ES=F":"S&P 500 futures","NQ=F":"Nasdaq futures","GC=F":"gold price",
  "CL=F":"crude oil price","BTC-USD":"Bitcoin","ETH-USD":"Ethereum","SOL-USD":"Solana crypto",
  "DOGE-USD":"Dogecoin","SHIB-USD":"Shiba Inu coin"}
GOOD = set("surge surges soar soars rally rallies jump jumps gain gains rise rises beat beats upgrade upgraded record bullish breakout rebound approval approved partnership growth strong".split())
BAD = set("plunge plunges crash crashes fall falls drop drops slump slumps sink sinks tumble tumbles miss misses downgrade downgraded lawsuit sued probe investigation hack hacked fraud scam bearish selloff ban banned weak layoffs recall bankruptcy exploit".split())

TERMS = {"SPY":["s&p"],"QQQ":["nasdaq"],"AAPL":["apple"],"MSFT":["microsoft"],"NVDA":["nvidia"],
  "ES=F":["s&p"],"NQ=F":["nasdaq"],"GC=F":["gold"],"CL=F":["oil","crude"],"BTC-USD":["bitcoin","btc"],
  "ETH-USD":["ethereum","ether"],"SOL-USD":["solana"],"DOGE-USD":["dogecoin","doge"],"SHIB-USD":["shiba","shib"]}
PRESS = {
  "Financial": ["https://www.cnbc.com/id/100003114/device/rss/rss.html",
                "https://feeds.content.dowjones.io/public/rss/mw_topstories"],
  "Crypto": ["https://www.coindesk.com/arc/outboundfeeds/rss/",
             "https://cointelegraph.com/rss"],
}
BOTS = ["Google", "Yahoo", "Reddit", "Financial", "Crypto"]

@functools.lru_cache(maxsize=None)
def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 paper-bot"})
    return urllib.request.urlopen(req, timeout=15).read()

def parse(xml):
    out = []
    for item in ET.fromstring(xml).iter():
        if item.tag.split("}")[-1] not in ("item", "entry"): continue
        f = {}
        for c in item:
            f[c.tag.split("}")[-1]] = c.text or c.get("href")
        when = f.get("pubDate") or f.get("updated")
        try:
            t = pd.Timestamp(parsedate_to_datetime(when) if "pubDate" in f else when)
            t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        except Exception: continue
        out.append((t, (f.get("title") or "").strip(), f.get("link") or ""))
    return out

def headlines(symbol):
    q = urllib.parse.quote(NAMES.get(symbol, symbol))
    feeds = {
      "Google": [f"https://news.google.com/rss/search?q={q}+when:3d&hl=en-US&gl=US&ceid=US:en"],
      "Yahoo": [f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={urllib.parse.quote(symbol)}&region=US&lang=en-US"],
      "Reddit": [f"https://www.reddit.com/search.rss?q={q}&sort=new&t=week"],
      **PRESS,
    }
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=3)
    seen, items, failed = set(), [], []
    for name, urls in feeds.items():
        for url in urls:
            try:
                found = parse(fetch(url))
                if name in PRESS:   # general feeds: keep only headlines about this market
                    found = [f for f in found if any(
                        re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", f[1].lower()) for w in TERMS[symbol])]
                for t, title, link in found[:40]:
                    key = title.lower()
                    if t >= cutoff and title and key not in seen:
                        seen.add(key); items.append((t, title, link, name))
            except Exception:
                failed.append(name)
    return sorted(items, reverse=True), failed

def score(title):
    words = set(re.findall(r"[a-z]+", title.lower()))
    n = len(words & GOOD) - len(words & BAD)
    return (n > 0) - (n < 0)

SAVE = "bot_news_blocks.json"
try:
    from google.colab import drive
    drive.mount("/content/drive")
    SAVE = "/content/drive/MyDrive/bot_news_blocks.json"
except Exception:
    print("News blocks are saved next to this file.")
if os.path.exists(SAVE):
    BLOCKS.update(tuple(x) for x in json.load(open(SAVE)))

NEWS, rows, down = {}, [], set()
for s, d in DATA.items():
    items, failed = headlines(s)
    down.update(failed)
    marks = [score(i[1]) for i in items]
    good, bad = marks.count(1), marks.count(-1)
    mood = (good - bad)/(good + bad) if good + bad else 0
    if not items: verdict = "NO NEWS FOUND"
    elif good + bad >= 5 and mood <= -0.3: verdict = "BAD: buy blocked"; BLOCKS.add((str(d.index[-1].date()), s))
    else: verdict = "ok"
    NEWS[s] = items
    per = {b: f"+{sum(score(i[1]) == 1 for i in items if i[3] == b)}/-{sum(score(i[1]) == -1 for i in items if i[3] == b)}" for b in BOTS}
    rows.append(dict(symbol=s, **per, news=verdict))
json.dump(sorted(BLOCKS), open(SAVE, "w"))
if down: print("Some requests failed for:", ", ".join(sorted(down)))
print("Good/bad headlines seen by each news bot")
print(pd.DataFrame(rows).to_string(index=False))

# ---------- build the phone page ----------
import html
curve, log, orders, pos, price, paused = simulate(PAPER_START)
value = curve.iloc[-1] if len(curve) else START_CASH
closed = log[log.side == "SELL"]
openp = {s: p["units"]*price[s] - p["paid"] for s, p in pos.items()}
pnl = list(closed.profit) + list(openp.values())
gained, lost = sum(x for x in pnl if x > 0), -sum(x for x in pnl if x < 0)
e = lambda x: html.escape(str(x), quote=True)
def table(head, data):
    if not data: return "<p>None right now.</p>"
    return "<div class=w><table><tr>" + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>" + "".join(
        "<tr>" + "".join(f"<td>{e(v)}</td>" for v in r) + "</tr>" for r in data) + "</table></div>"
cards = [("Account", f"${value:,.2f}"), ("Net", f"${value-START_CASH:+,.2f}"), ("Gained", f"${gained:,.2f}"),
         ("Lost", f"${lost:,.2f}"), ("Open trades", len(pos)), ("Closed trades", len(closed))]
news = ""
for s in dict.fromkeys(list(orders) + list(pos)):
    links = "".join(f'<li><a href="{e(l)}">{e(t)}</a></li>' for _, t, l, _src in NEWS.get(s, [])[:4] if l.startswith(("https://", "http://")))
    news += f"<h3>{e(s)}</h3><ul>{links}</ul>"
scan = [(r["team"], r["symbol"], f'{r["votes"]} of 5', r["bots"]) for r in sorted(rows_scan, key=lambda r: -r["votes"])]
page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<meta name=apple-mobile-web-app-capable content=yes><meta name=apple-mobile-web-app-title content="Paper bots">
<title>Paper bots</title><style>
body{{font-family:system-ui,sans-serif;background:#0f1419;color:#e8edf2;margin:0;padding:16px}}
.g{{display:grid;grid-template-columns:1fr 1fr;gap:8px}} .c{{background:#1b232c;border-radius:12px;padding:12px}}
.c b{{display:block;font-size:1.3rem}} .w{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:.9rem}}
td,th{{text-align:left;padding:6px;border-bottom:1px solid #2a343f}} a{{color:#7cc4ff}} small{{color:#9aa8b5}}
</style></head><body><h1>Paper bots</h1>
<small>Fake money only. Updated {pd.Timestamp.now(tz="America/New_York"):%b %d, %I:%M %p} Eastern</small>
<div class=g>{"".join(f"<div class=c>{e(k)}<b>{e(v)}</b></div>" for k, v in cards)}</div>
{"<p><b>Paused by drawdown limit.</b></p>" if paused is not None else ""}
<h2>Next orders</h2>{table(["Action","Market","Why"], [(a, s, w) for s, (a, w) in orders.items()])}
<h2>Open trades</h2>{table(["Market","Gain or loss"], [(s, f"${x:+,.2f}") for s, x in openp.items()])}
<h2>Scanner</h2>{table(["Team","Market","Votes","Bots"], scan)}
<h2>News check</h2>{table(["Market","Result"], [(r["symbol"], r["news"]) for r in rows])}{news}
</body></html>"""
os.makedirs("site", exist_ok=True)
open("site/index.html", "w").write(page)
print("Page built")
