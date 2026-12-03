"""资金流向（`finloop flows`）：把「钱在往哪流」拆成**可核对的三层证据**。

先把概念说清楚——这是整个模块最重要的一段：

  真实资金流（fund flow）= 投资者净申购/净赎回的美元金额。对 ETF 而言，
  它通过**申赎机制**体现在**份额数（shares outstanding）**的变化上：
      当日净流入 ≈ (份额_t − 份额_{t−1}) × NAV_t
  或者用资产规模倒推（Morningstar 口径）：
      当日净流入 ≈ AUM_t − AUM_{t−1} × (1 + 当日总回报)
  这两条公式在本模块里都有实现（`flows_from_shares` / `implied_flows_from_aum`），
  但需要发行商的份额/AUM 历史（SSGA、iShares、SPDR Gold 等），当前环境的权限
  不允许直接抓取，所以**真实流量来自外部报告**（EPFR/BofA Flow Show、ICI、
  ETF.com、WGC 等，由调研组员带来源引用），本模块不伪造。

  成交量 ≠ 资金流。一笔成交必有一买一卖，「成交量大」本身没有方向。
  所以本模块用价量数据算的是**资金流代理**（flow proxy），只回答两件事：
    ① 参与强度：成交额相对自身常态是放大还是萎缩（dv_ratio）；
    ② 成交的方向偏向：
       - 日间方向 net_up_vol = (上涨日成交量 − 下跌日成交量) / 两者之和，∈[−1,1]
         ——等价于 OBV 在窗口内的变化 / 窗口总量；
       - 日内位置 CMF（Chaikin Money Flow）= Σ[((C−L)−(H−C))/(H−L) × V] / ΣV，∈[−1,1]
         ——收盘落在当日区间上半部的成交被记为「吸筹」，下半部记为「派发」。
    两者互补：日间方向看「涨的日子量大还是跌的日子量大」，日内位置看「每天
    收盘时谁赢了」。两者同号才算一致信号；异号时如实标注「分歧」。

  杠杆 ETF 温度计：SOXL/SOXS、TQQQ/SQQQ 的**多头成交额占比**。杠杆 ETF 的成交
  几乎全是交易而不是长期配置，所以它测的是**投机情绪**，不是长期资金。

  第三层是**仓位**（CFTC COT 净头寸占持仓量、3 年 z 分数），函数 `cot_net_positioning`
  已实现，数据接入待权限（见 docs/flows.md）。

口径纪律（常见错误的反面）：
  - 所有窗口都在**同一标的自身历史**里比较（dv_ratio 用 20 日 vs 120 日），不跨标的比
    成交额绝对值——SPY 一天的成交额是 SMH 的几十倍，绝对值比较无意义。
  - 120 日基线**不含**最近 20 日（否则近期放量会抬高自己的基线，信号被稀释）。
  - H==L（一字板/停牌）的日子 CMF 乘数记 0，不除零。
  - 数据不足给 None，绝不用 0 顶替。
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

CMF_THRESHOLD = 0.05      # CMF/net_up_vol 的「有方向」阈值（常用 ±0.05~0.10）


# ------------------------------------------------------------------ 价量代理（纯函数）

def _clean(df: pd.DataFrame) -> pd.DataFrame:
    need = {"high", "low", "close", "volume"}
    if df is None or df.empty or not need <= set(df.columns):
        return pd.DataFrame()
    out = df[list(need)].apply(pd.to_numeric, errors="coerce").dropna()
    if getattr(out.index, "tz", None) is not None:
        out = out.copy()
        out.index = out.index.tz_localize(None)
    return out


def money_flow_multiplier(df: pd.DataFrame) -> pd.Series:
    """((C−L) − (H−C)) / (H−L)，H==L 记 0。"""
    rng = df["high"] - df["low"]
    mfm = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / rng.where(rng > 0)
    return mfm.fillna(0.0).clip(-1, 1)


def cmf(df: pd.DataFrame, n: int = 20) -> float | None:
    """最近 n 根的 Chaikin Money Flow。"""
    d = _clean(df)
    if len(d) < n:
        return None
    w = d.iloc[-n:]
    vol = w["volume"].sum()
    if vol <= 0:
        return None
    return float((money_flow_multiplier(w) * w["volume"]).sum() / vol)


def net_up_volume(df: pd.DataFrame, n: int = 20) -> float | None:
    """最近 n 根：(上涨日量 − 下跌日量)/(两者之和)。平盘日不计。"""
    d = _clean(df)
    if len(d) < n + 1:
        return None
    chg = d["close"].diff().iloc[-n:]
    vol = d["volume"].iloc[-n:]
    up, down = float(vol[chg > 0].sum()), float(vol[chg < 0].sum())
    if up + down <= 0:
        return None
    return (up - down) / (up + down)


def dollar_volume_ratio(df: pd.DataFrame, n: int = 20, base: int = 120) -> float | None:
    """近 n 日平均成交额 / 之前 base 日平均成交额（基线不含近 n 日）。"""
    d = _clean(df)
    if len(d) < n + base:
        return None
    dv = d["close"] * d["volume"]
    recent = float(dv.iloc[-n:].mean())
    prior = float(dv.iloc[-(n + base):-n].mean())
    return recent / prior if prior > 0 else None


def classify(ret_pct: float | None, cmf_v: float | None, nuv: float | None,
             thr: float = CMF_THRESHOLD) -> str:
    """价格方向 × 资金流代理方向 → 标签。两个代理异号时标「分歧」。"""
    if ret_pct is None or cmf_v is None or nuv is None:
        return "数据不足"
    def sign(x):
        return 1 if x > thr else (-1 if x < -thr else 0)
    s_cmf, s_nuv = sign(cmf_v), sign(nuv)
    if s_cmf * s_nuv < 0:
        return "代理分歧"
    s = s_cmf or s_nuv
    if s == 0:
        return "中性"
    if ret_pct >= 0:
        return "上涨+吸筹（确认）" if s > 0 else "上涨中派发（背离）"
    return "下跌中吸筹（背离）" if s > 0 else "下跌+派发（确认）"


def flow_proxy_snapshot(df: pd.DataFrame, n: int = 20, base: int = 120) -> dict | None:
    d = _clean(df)
    if len(d) < n + 1:
        return None
    c = d["close"]
    ret = (float(c.iloc[-1]) / float(c.iloc[-1 - n]) - 1) * 100
    out = {
        "date": d.index[-1].date().isoformat(),
        "close": float(c.iloc[-1]),
        f"ret{n}_pct": ret,
        "cmf": cmf(d, n),
        "net_up_vol": net_up_volume(d, n),
        "dv_ratio": dollar_volume_ratio(d, n, base),
        "dv_avg_musd": float((c * d["volume"]).iloc[-n:].mean()) / 1e6,
    }
    out["label"] = classify(ret, out["cmf"], out["net_up_vol"])
    return out


def window_proxies(df: pd.DataFrame, start, base: int = 120) -> dict | None:
    """自 start（含）以来的窗口：收益、CMF、net_up_vol、成交额 vs start 之前 base 日。"""
    d = _clean(df)
    if d.empty:
        return None
    start = pd.Timestamp(start)
    pos = d.index.searchsorted(start)
    if pos <= 0 or pos >= len(d):
        return None
    w = d.iloc[pos:]
    prev_close = float(d["close"].iloc[pos - 1])
    n = len(w)
    ret = (float(w["close"].iloc[-1]) / prev_close - 1) * 100
    vol = w["volume"].sum()
    cmf_v = float((money_flow_multiplier(w) * w["volume"]).sum() / vol) if vol > 0 else None
    chg = d["close"].diff().iloc[pos:]
    up, down = float(w["volume"][chg > 0].sum()), float(w["volume"][chg < 0].sum())
    nuv = (up - down) / (up + down) if up + down > 0 else None
    dv = d["close"] * d["volume"]
    prior = dv.iloc[max(0, pos - base):pos]
    dv_ratio = float(dv.iloc[pos:].mean() / prior.mean()) if len(prior) >= 20 and prior.mean() > 0 else None
    return {"start": w.index[0].date().isoformat(), "days": n, "ret_pct": ret,
            "cmf": cmf_v, "net_up_vol": nuv, "dv_ratio": dv_ratio,
            "label": classify(ret, cmf_v, nuv)}


def weekly_proxies(df: pd.DataFrame, weeks: int = 6) -> pd.DataFrame:
    """按自然周（周五结束）聚合：周收益、周成交额(百万$)、周 CMF、周 net_up_vol。"""
    d = _clean(df)
    if d.empty:
        return pd.DataFrame()
    d = d.copy()
    d["dv"] = d["close"] * d["volume"]
    d["mfv"] = money_flow_multiplier(d) * d["volume"]
    chg = d["close"].diff()
    d["upv"] = d["volume"].where(chg > 0, 0.0)
    d["downv"] = d["volume"].where(chg < 0, 0.0)
    g = d.resample("W-FRI")
    wk = pd.DataFrame({
        "close": g["close"].last(),
        "dv_musd": g["dv"].sum() / 1e6,
        "cmf": g["mfv"].sum() / g["volume"].sum(),
        "net_up_vol": (g["upv"].sum() - g["downv"].sum()) / (g["upv"].sum() + g["downv"].sum()),
        "days": g["close"].count(),
    }).dropna(subset=["close"])
    wk["ret_pct"] = wk["close"].pct_change() * 100
    return wk.iloc[-weeks:]


def leverage_share(bull: pd.DataFrame, bear: pd.DataFrame, n: int = 20, base: int = 120) -> dict | None:
    """杠杆多头成交额占比：近 n 日 vs 之前 base 日（基线不含近 n 日）。"""
    b, s = _clean(bull), _clean(bear)
    if b.empty or s.empty:
        return None
    j = pd.concat([(b["close"] * b["volume"]).rename("bull"),
                   (s["close"] * s["volume"]).rename("bear")], axis=1, join="inner").dropna()
    if len(j) < n + base:
        return None
    share = j["bull"] / (j["bull"] + j["bear"])
    return {"recent": float(j["bull"].iloc[-n:].sum() / (j["bull"].iloc[-n:].sum() + j["bear"].iloc[-n:].sum())),
            "prior": float(j["bull"].iloc[-(n + base):-n].sum()
                           / (j["bull"].iloc[-(n + base):-n].sum() + j["bear"].iloc[-(n + base):-n].sum())),
            "last5": float(share.iloc[-5:].mean()),
            "date": j.index[-1].date().isoformat()}


# ------------------------------------------------------------------ 真实资金流与仓位（纯函数，数据接入待权限）

def flows_from_shares(shares: pd.Series, nav: pd.Series) -> pd.Series:
    """ETF 日净流入（美元）= Δ份额 × 当日 NAV。首日为 NaN。"""
    j = pd.concat([shares.rename("so"), nav.rename("nav")], axis=1, join="inner").dropna()
    return (j["so"].diff() * j["nav"]).rename("flow_usd")


def implied_flows_from_aum(aum: pd.Series, total_return: pd.Series) -> pd.Series:
    """Morningstar 口径：flow_t = AUM_t − AUM_{t−1} × (1 + r_t)。r 为小数。"""
    j = pd.concat([aum.rename("aum"), total_return.rename("r")], axis=1, join="inner").dropna()
    return (j["aum"] - j["aum"].shift() * (1 + j["r"])).rename("flow_usd")


def cot_net_positioning(long: pd.Series, short: pd.Series, open_interest: pd.Series,
                        lookback: int = 156) -> pd.DataFrame:
    """CFTC COT：净头寸占持仓量（%）及其 lookback 周 z 分数（默认 3 年 = 156 周）。

    z 分数用**截至当周**的滚动窗口（因果），不足 52 周记 NaN。
    """
    j = pd.concat([long.rename("l"), short.rename("s"), open_interest.rename("oi")],
                  axis=1, join="inner").dropna()
    net_pct = (j["l"] - j["s"]) / j["oi"].where(j["oi"] > 0) * 100
    roll = net_pct.rolling(lookback, min_periods=52)
    z = (net_pct - roll.mean()) / roll.std(ddof=1)
    return pd.DataFrame({"net": j["l"] - j["s"], "net_pct_oi": net_pct, "z": z})


# ------------------------------------------------------------------ 报告

def load_flows_config(path: Path | None = None) -> dict:
    from .config import config_dir
    p = path or (config_dir() / "flows.yaml")
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("groups", {})
    cfg.setdefault("leverage_pairs", [])
    cfg.setdefault("weekly", [])
    return cfg


def _f(v, fmt="{:+.2f}", none="—"):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return none
    return fmt.format(v)


def build_flows_report(cfg: dict | None = None,
                       fetch: Callable[[str, str], pd.DataFrame] | None = None,
                       since: str | None = None, period: str = "2y", n: int = 20) -> str:
    from . import DISCLAIMER
    if fetch is None:
        from .data import get_daily
        fetch = get_daily
    cfg = cfg or load_flows_config()
    frames: dict[str, pd.DataFrame] = {}

    def get(sym):
        if sym not in frames:
            try:
                frames[sym] = fetch(sym, period)
            except Exception:
                frames[sym] = pd.DataFrame()
        return frames[sym]

    lines = ["# 资金流向代理（价量）", "",
             "> ⚠️ 这是**价量代理**，不是申赎流量。成交量没有方向；本表只回答「参与强度」与「成交偏向」。"
             "真实流量（EPFR/ICI/ETF 申赎/WGC）见调研报告的引用。口径见 docs/flows.md。", ""]
    asof = None
    missing = []
    for group, syms in cfg["groups"].items():
        lines += [f"## {group}", "",
                  f"| 标的 | 名称 | {n}日收益 | CMF{n} | 净上涨量{n} | 成交额 vs 前120日 | 日均成交额($M) | 判读"
                  + (f" | 自{since}收益 | 窗口CMF | 窗口净上涨量 | 窗口成交额倍数 | 窗口判读" if since else "") + " |",
                  "|---|---|---:|---:|---:|---:|---:|---" + ("|---:|---:|---:|---:|---" if since else "") + "|"]
        for item in syms:
            sym, name = (item, "") if isinstance(item, str) else (item["symbol"], item.get("name", ""))
            accrual = isinstance(item, dict) and item.get("accrual", False)
            df = get(sym)
            s = flow_proxy_snapshot(df, n)
            if s is None:
                missing.append(sym)
                lines.append(f"| {sym} | {name} | 不可得 |" + " — |" * (5 + (5 if since else 0)))
                continue
            asof = max(asof or s["date"], s["date"])
            if accrual:                         # 价格靠利息累积单边上行 → 方向代理机械性偏正，无信息
                s["label"] = "仅看成交额（累积型，方向代理无效）"
            row = (f"| {sym} | {name} | {_f(s[f'ret{n}_pct'], '{:+.1f}%')} | {_f(s['cmf'])} | {_f(s['net_up_vol'])} "
                   f"| {_f(s['dv_ratio'], '{:.2f}x')} | {_f(s['dv_avg_musd'], '{:,.0f}')} | {s['label']}")
            if since:
                w = window_proxies(df, since)
                if w:
                    if accrual:
                        w["label"] = "仅看成交额"
                    row += (f" | {_f(w['ret_pct'], '{:+.1f}%')} | {_f(w['cmf'])} | {_f(w['net_up_vol'])} "
                            f"| {_f(w['dv_ratio'], '{:.2f}x')} | {w['label']}")
                else:
                    row += " | — | — | — | — | —"
            lines.append(row + " |")
        lines.append("")

    if cfg["leverage_pairs"]:
        lines += ["## 杠杆 ETF 投机温度计（多头成交额占比）", "",
                  "| 多/空 | 含义 | 近20日 | 近5日 | 前120日基线 | 变化 |", "|---|---|---:|---:|---:|---:|"]
        for bull, bear, label in cfg["leverage_pairs"]:
            ls = leverage_share(get(bull), get(bear), n)
            if ls is None:
                lines.append(f"| {bull}/{bear} | {label} | — | — | — | — |")
                continue
            lines.append(f"| {bull}/{bear} | {label} | {ls['recent']:.0%} | {ls['last5']:.0%} | {ls['prior']:.0%} "
                         f"| {(ls['recent'] - ls['prior']) * 100:+.0f}pp |")
        lines += ["", "> 杠杆 ETF 的成交是交易不是配置：占比高 = 散户/短线在押反弹或追涨；"
                  "下跌中占比上升 = 「抄底」型投机买盘（见 2024-08、2026-10 的 SOXL 流入）。", ""]

    if cfg["weekly"]:
        lines += ["## 近 6 周逐周代理（周五结束）", ""]
        for sym in cfg["weekly"]:
            wk = weekly_proxies(get(sym), 6)
            if wk.empty:
                continue
            lines += [f"**{sym}**", "", "| 周（截至周五） | 交易日 | 收盘 | 周收益 | 成交额($M) | 日均成交额($M) | CMF | 净上涨量 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for ts, r in wk.iterrows():
                d = int(r["days"])
                lines.append(f"| {ts.date()}{'（未完）' if d < 5 and ts == wk.index[-1] else ''} | {d} | {r['close']:,.2f} "
                             f"| {_f(r['ret_pct'], '{:+.1f}%')} | {r['dv_musd']:,.0f} | {r['dv_musd'] / d:,.0f} "
                             f"| {_f(r['cmf'])} | {_f(r['net_up_vol'])} |")
            lines.append("")

    lines += ["## 怎么读", "",
              f"- **CMF{n}** 与 **净上涨量{n}** 都在 [−1,1]；|值|>{CMF_THRESHOLD} 视为有方向。两者同号才算一致，异号标「代理分歧」。",
              "- **成交额 vs 前120日** >1.3x = 参与显著放大（无论方向），<0.8x = 冷清。",
              "- **累积型**（SGOV 等短久期国债）价格靠利息每天上行，方向代理机械偏正，只看成交额倍数。",
              "- 逐周表比较**日均成交额**（假日周交易日少，周成交额会被低估）。",
              "- **背离**最有信息量：「下跌中吸筹」= 跌的过程中收盘常在日内高位/上涨日量更大；"
              "「上涨中派发」= 反弹缺乏量能配合。它们是**线索**，必须用真实流量（报告引用）确认。", ""]
    if missing:
        lines += ["> 不可得：" + "、".join(missing), ""]
    lines += [f"_数据截至 {asof or '未知'}，生成于 {dt.date.today().isoformat()}。_", "", "---", DISCLAIMER, ""]
    return "\n".join(lines)
