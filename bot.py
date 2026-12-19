# Paper trading bots: FAKE MONEY ONLY. Runs every 15 minutes and places no real orders.
import os, json, html, urllib.request
import numpy as np, pandas as pd, yfinance as yf

START_CASH = 10_000
# team: markets, cost per side, stop loss (no spending limits)
MARKETS = {
 "stocks":  dict(symbols=["SPY","QQQ","AAPL","MSFT","NVDA"], cost=0.001, stop=0.04),
 "futures": dict(symbols=["ES=F","NQ=F","GC=F","CL=F"],      cost=0.001, stop=0.03),
 "crypto":  dict(symbols=["BTC-USD","ETH-USD","SOL-USD"],    cost=0.005, stop=0.08),
 "meme":    dict(symbols=["DOGE-USD","SHIB-USD"],            cost=0.015, stop=0.12),
}
NEWS_WEIGHT = 0.5      # how much the news bots' advice counts
BIG_TRADE = 500        # text me when a trade this size opens...
BIG_RESULT = 20        # ...or closes with at least this gain or loss
INFO = {s: m for m, c in MARKETS.items() for s in c["symbols"]}

# ---------- news bots ----------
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


# ---------- trading teams ----------
def signals(d):
    """Slow trend. It only changes its mind when the new trend is clearly strong."""
    c = d.Close
    fast, slow = c.ewm(span=96, adjust=False).mean(), c.ewm(span=384, adjust=False).mean()
    vol = c.pct_change().rolling(384).std().replace(0, np.nan)
    trend = (fast/slow - 1)/vol
    way, dirs = 1, []
    for t in trend.values:
        way = 1 if t > 3 else -1 if t < -3 else way
        dirs.append(way)
    return pd.DataFrame({"price": c, "dir": dirs,
                         "score": trend.abs() - 0.5*(c/fast - 1).abs()/vol}).dropna().iloc[216:]

def worth(state):
    return state["cash"] + sum(p["units"]*(p["entry"] + p["dir"]*(p["last"] - p["entry"]))
                               for p in state["pos"].values())

def close(state, s, why, when):
    p = state["pos"].pop(s)
    got = p["units"]*(p["entry"] + p["dir"]*(p["last"] - p["entry"]) - p["last"]*MARKETS[INFO[s]]["cost"])
    state["cash"] += got
    t = dict(time=when, action="CLOSE", symbol=s, side="long" if p["dir"] > 0 else "short",
             price=p["last"], size=p["paid"], profit=got - p["paid"], why=why)
    state["trades"].append(t)
    return t

def step(state, now, advice, when):
    """now: {symbol: (price, direction, score)} for markets that are open."""
    done, skip = [], set()
    cool = state.setdefault("cool", {})      # stopped out: wait for a new trend
    for s in list(cool):
        if s in now and now[s][1] != cool[s]: del cool[s]
    for s, p in list(state["pos"].items()):
        if s not in now: continue
        price, d, _ = now[s]
        p["last"] = price
        if p["dir"]*(price/p["entry"] - 1) < -MARKETS[INFO[s]]["stop"]:
            done.append(close(state, s, "stop loss", when)); skip.add(s); cool[s] = p["dir"]
        elif d != p["dir"]:
            done.append(close(state, s, "trend flipped", when))
    # every open market gets a trade, best ones first, news advice included
    rank = sorted(now, key=lambda s: now[s][2] + NEWS_WEIGHT*advice.get(s, 0)*now[s][1], reverse=True)
    todo = [s for s in rank if s not in state["pos"] and s not in skip and s not in cool]
    for i, s in enumerate(todo):
        m, (price, d, _) = MARKETS[INFO[s]], now[s]
        waiting = sum(k not in state["pos"] and k not in now for k in INFO)   # closed markets keep a share
        spend = state["cash"]/(len(todo) - i + waiting)
        if spend < 25: continue
        units = spend*(1 - m["cost"])/price
        state["cash"] -= spend
        state["pos"][s] = dict(units=units, entry=price, last=price, dir=d, paid=spend)
        t = dict(time=when, action="OPEN", symbol=s, side="long" if d > 0 else "short",
                 price=price, size=spend, profit=0, why="best entry in trend")
        state["trades"].append(t); done.append(t)
    return done

def new_state():
    return dict(cash=START_CASH, pos={}, trades=[])

# ---------- data ----------
SIG, LAST = {}, {}
clock = pd.Timestamp.now(tz="UTC")
for s in INFO:
    try:
        d = yf.Ticker(s).history(period="730d", interval="1h")
        d = d[d.Close > 0]
        d.index = d.index.tz_convert("UTC")
        d = d[~d.index.duplicated()]
        LAST[s] = (d.index[-1], float(d.Close.iloc[-1]))
        x = signals(d[d.index + pd.Timedelta(hours=1) <= clock])
        if len(x) < 2: raise ValueError("not enough data")
        SIG[s] = x
    except Exception as e:
        print("Skipped", s, "-", e)
if not SIG: raise SystemExit("No data this time.")

# practice test on past hours (no news, since old news isn't saved)
test = new_state()
rows = {s: dict(zip(x.index.floor("h"), zip(x.price, x.dir, x.score))) for s, x in SIG.items()}
for t in sorted(set().union(*rows.values())):
    step(test, {s: r[t] for s, r in rows.items() if t in r}, {}, str(t))
test_net = worth(test) - START_CASH
test_count = sum(t["action"] == "CLOSE" for t in test["trades"])
print(f"Practice test: ${test_net:+,.2f} over {test_count} closed trades")

# ---------- news bots give advice ----------
advice, NEWS, said = {}, {}, {}
for s in SIG:
    items, _ = headlines(s)
    marks = [score(i[1]) for i in items]
    good, bad = marks.count(1), marks.count(-1)
    mood = (good - bad)/(good + bad) if good + bad >= 5 else 0
    advice[s], NEWS[s] = mood, items
    said[s] = "favors buying" if mood >= 0.3 else "favors selling" if mood <= -0.3 else "no strong view"

# ---------- trade ----------
try: state = json.load(open("state.json"))
except FileNotFoundError: state = new_state()
now = {s: (LAST[s][1], int(x.dir.iloc[-1]), float(x.score.iloc[-1]))
       for s, x in SIG.items() if clock - LAST[s][0] < pd.Timedelta(hours=2)}
# ---------- supervisors ----------
report, warn = [], []
def check(name, problem, fine="ok"):
    report.append((name, problem or fine))
    if problem: warn.append(f"{name}: {problem}")

# 1. Price checker: don't trade on a price that looks broken
odd = [s for s in now if len(SIG[s]) and abs(now[s][0]/SIG[s].price.iloc[-1] - 1) > (0.4 if INFO[s] == "meme" else 0.25)]
for s in odd: del now[s]
check("Price checker", odd and "skipped odd prices: " + ", ".join(odd))
done = step(state, now, advice, clock.tz_convert("America/New_York").strftime("%b %d %I:%M %p"))

# 2. Bookkeeper: never save an account whose numbers make no sense
if not (np.isfinite(worth(state)) and state["cash"] > -0.01 and all(p["units"] > 0 for p in state["pos"].values())):
    raise SystemExit("Bookkeeper: account numbers are wrong, nothing saved.")
check("Bookkeeper", None)
# 3. Risk watcher
near = [s for s, p in state["pos"].items() if p["dir"]*(p["last"]/p["entry"] - 1) < -0.5*MARKETS[INFO[s]]["stop"]]
check("Risk watcher", near and "close to stop loss: " + ", ".join(near))
# 4. Schedule watcher
gap = (clock.timestamp() - state.get("last_run", clock.timestamp()))/3600
state["last_run"] = clock.timestamp()
check("Schedule watcher", f"{gap:.1f} hours since the last run" if gap > 2 else None)
# 5. Loss watcher
state["peak"] = max(state.get("peak", START_CASH), worth(state))
drop = 1 - worth(state)/state["peak"]
check("Loss watcher", f"account is {drop:.0%} below its high" if drop >= 0.10 else None, f"{drop:.1%} below its high")
new_warnings = [w for w in warn if w.split(":")[0] not in state.get("warned", [])]
state["warned"] = [w.split(":")[0] for w in warn]
json.dump(state, open("state.json", "w"), indent=1)

# ---------- phone alert ----------
def money(x): return f"${x:,.2f}"
big = [t for t in done if (t["action"] == "OPEN" and t["size"] >= BIG_TRADE) or abs(t["profit"]) >= BIG_RESULT]
topic = os.environ.get("NTFY_TOPIC", "").strip()
if (big or new_warnings) and topic:
    text = "\n".join(new_warnings + [f'{t["action"]} {t["side"]} {t["symbol"]} {money(t["size"])}' +
                     (f' result {t["profit"]:+,.2f}' if t["action"] == "CLOSE" else "") for t in big])
    try:
        urllib.request.urlopen(urllib.request.Request("https://ntfy.sh/" + topic, data=text.encode(),
                               headers={"Title": "Paper bots (fake money)"}), timeout=15)
    except Exception as e:
        print("Alert failed:", type(e).__name__)

# ---------- phone page ----------
e = lambda x: html.escape(str(x), quote=True)
def table(headings, data):
    if not data: return "<p>None right now.</p>"
    return "<div class=w><table><tr>" + "".join(f"<th>{e(h)}</th>" for h in headings) + "</tr>" + "".join(
        "<tr>" + "".join(f"<td>{e(v)}</td>" for v in r) + "</tr>" for r in data) + "</table></div>"
value = worth(state)
closed = [t for t in state["trades"] if t["action"] == "CLOSE"]
openp = {s: p["units"]*p["dir"]*(p["last"] - p["entry"]) - (p["paid"] - p["units"]*p["entry"])
         for s, p in state["pos"].items()}
pnl = [t["profit"] for t in closed] + list(openp.values())
cards = [("Account", money(value)), ("Net", f"${value-START_CASH:+,.2f}"),
         ("Gained", money(sum(x for x in pnl if x > 0))), ("Lost", money(-sum(x for x in pnl if x < 0))),
         ("Open trades", len(state["pos"])), ("Closed trades", len(closed))]
news = "".join(f"<h3>{e(s)}</h3><ul>" + "".join(f'<li><a href="{e(l)}">{e(t)}</a></li>'
       for _, t, l, _src in NEWS.get(s, [])[:3] if l.startswith(("https://", "http://"))) + "</ul>" for s in state["pos"])
page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<meta name=apple-mobile-web-app-capable content=yes><meta name=apple-mobile-web-app-title content="Paper bots">
<title>Paper bots</title><style>
body{{font-family:system-ui,sans-serif;background:#0f1419;color:#e8edf2;margin:0;padding:16px}}
.g{{display:grid;grid-template-columns:1fr 1fr;gap:8px}} .c{{background:#1b232c;border-radius:12px;padding:12px}}
.c b{{display:block;font-size:1.3rem}} .w{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:.85rem}}
td,th{{text-align:left;padding:6px;border-bottom:1px solid #2a343f}} a{{color:#7cc4ff}} small{{color:#9aa8b5}}
</style></head><body><h1>Paper bots</h1>
<small>Fake money only. Updated {pd.Timestamp.now(tz="America/New_York"):%b %d, %I:%M %p} Eastern</small>
<div class=g>{"".join(f"<div class=c>{e(k)}<b>{e(v)}</b></div>" for k, v in cards)}</div>
<h2>Next orders</h2><p>Trades happen right away, about every 15 minutes.</p>
<h2>Open trades</h2>{table(["Market","Side","Entry","Gain or loss"], [(s, "long" if p["dir"] > 0 else "short", f'{p["entry"]:.6g}', f"{openp[s]:+,.2f}") for s, p in state["pos"].items()])}
<h2>Latest trades</h2>{table(["When","Action","Market","Result"], [(t["time"], t["action"] + " " + t["side"], t["symbol"], f'{t["profit"]:+,.2f}' if t["action"] == "CLOSE" else t["why"]) for t in reversed(state["trades"][-20:])])}
<h2>Supervisors</h2>{table(["Supervisor","Status"], report)}
<h2>Practice test, about 2 years</h2><p>These rules were picked using part of this same history, so expect worse. Result: <b>${test_net:+,.2f}</b> on $10,000, {test_count} closed trades.</p>
<h2>News advice</h2>{table(["Market","News bots say"], list(said.items()))}{news}
</body></html>"""
os.makedirs("site", exist_ok=True)
open("site/index.html", "w").write(page)
print(f"Account {money(value)}, {len(done)} trades this run")
