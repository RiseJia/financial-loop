"""资金流向代理（finloop flows）——合成数据离线测试。"""

import numpy as np
import pandas as pd
import pytest

from finloop.flows import (build_flows_report, classify, cmf, cot_net_positioning,
                           dollar_volume_ratio, flow_proxy_snapshot, flows_from_shares,
                           implied_flows_from_aum, leverage_share, money_flow_multiplier,
                           net_up_volume, weekly_proxies, window_proxies)


def _df(close, high=None, low=None, volume=None, start="2026-01-02"):
    close = np.asarray(close, dtype=float)
    idx = pd.bdate_range(start, periods=len(close))
    high = close * 1.01 if high is None else np.asarray(high, float)
    low = close * 0.99 if low is None else np.asarray(low, float)
    volume = np.full(len(close), 1000.0) if volume is None else np.asarray(volume, float)
    return pd.DataFrame({"open": close, "high": high, "low": low, "close": close, "volume": volume}, index=idx)


# ---------------------------------------------------------------- CMF

def test_cmf_close_at_high_is_plus_one_at_low_minus_one():
    c = np.full(30, 100.0)
    at_high = _df(c, high=c, low=c * 0.98)
    at_low = _df(c, high=c * 1.02, low=c)
    assert cmf(at_high, 20) == pytest.approx(1.0)
    assert cmf(at_low, 20) == pytest.approx(-1.0)


def test_cmf_flat_bar_does_not_divide_by_zero():
    c = np.full(25, 50.0)
    flat = _df(c, high=c, low=c)
    assert (money_flow_multiplier(flat) == 0).all()
    assert cmf(flat, 20) == pytest.approx(0.0)


def test_cmf_is_volume_weighted():
    """一天收在高位且量 9 倍，其余 9 天收在低位 → CMF = (9−9)/18 = 0。"""
    c = np.full(20, 100.0)
    high = np.where(np.arange(20) == 19, 100.0, 101.0)
    low = np.where(np.arange(20) == 19, 99.0, 100.0)
    vol = np.where(np.arange(20) == 19, 9.0, 0.5)   # 末日 9，其余 19 天各 0.5（合计 9.5）
    v = cmf(_df(c, high=high, low=low, volume=vol), 20)
    assert v == pytest.approx((9 - 9.5) / 18.5)


# ---------------------------------------------------------------- 净上涨量 / 成交额比

def test_net_up_volume_counts_direction_by_close_change():
    close = [100, 101, 100, 101, 100, 101]        # 上 下 上 下 上
    vol = [1, 10, 1, 10, 1, 10]                   # 上涨日量 30、下跌日量 2
    v = net_up_volume(_df(close, volume=vol), 5)
    assert v == pytest.approx((30 - 2) / 32)


def test_dollar_volume_ratio_excludes_recent_from_base():
    vol = np.r_[np.full(120, 100.0), np.full(20, 300.0)]
    r = dollar_volume_ratio(_df(np.full(140, 10.0), volume=vol), 20, 120)
    assert r == pytest.approx(3.0)                # 基线若含近 20 日会被稀释成 <3
    assert dollar_volume_ratio(_df(np.full(50, 10.0)), 20, 120) is None


# ---------------------------------------------------------------- 分类

@pytest.mark.parametrize("ret,c,n,label", [
    (5, 0.2, 0.3, "上涨+吸筹（确认）"),
    (5, -0.2, -0.3, "上涨中派发（背离）"),
    (-5, 0.2, 0.1, "下跌中吸筹（背离）"),
    (-5, -0.2, -0.1, "下跌+派发（确认）"),
    (-5, 0.2, -0.2, "代理分歧"),
    (1, 0.01, -0.02, "中性"),
    (None, 0.1, 0.1, "数据不足"),
])
def test_classify(ret, c, n, label):
    assert classify(ret, c, n) == label


# ---------------------------------------------------------------- 快照 / 窗口 / 逐周

def test_snapshot_and_window_since_date():
    close = np.r_[np.linspace(100, 110, 150), np.linspace(110, 99, 30)]
    df = _df(close, high=close * 1.005, low=close * 0.99)     # 收盘偏日内高位 → MFM=+1/3 → CMF>0
    s = flow_proxy_snapshot(df, 20)
    assert s["ret20_pct"] < 0 and s["cmf"] > 0
    assert s["label"] in ("下跌中吸筹（背离）", "代理分歧")   # 下跌日量=上涨日量（常数量）→ 净上涨量<0
    w = window_proxies(df, df.index[150])
    assert w["days"] == 30 and w["ret_pct"] == pytest.approx((99 / close[149] - 1) * 100)
    assert window_proxies(df, "2030-01-01") is None


def test_weekly_proxies_resample_to_friday():
    df = _df(np.linspace(100, 120, 40), start="2026-03-02")   # 周一开始
    wk = weekly_proxies(df, 6)
    assert len(wk) == 6
    assert all(ts.weekday() == 4 for ts in wk.index)
    assert wk["days"].iloc[-2] == 5
    assert (wk["dv_musd"] > 0).all()


def test_tz_aware_index_accepted():
    df = _df(np.linspace(100, 110, 60))
    df.index = df.index.tz_localize("America/New_York")
    assert flow_proxy_snapshot(df, 20) is not None
    assert window_proxies(df, "2026-02-02") is not None


def test_leverage_share():
    n = 160
    bull = _df(np.full(n, 10.0), volume=np.r_[np.full(140, 100.0), np.full(20, 300.0)])
    bear = _df(np.full(n, 10.0), volume=np.full(n, 100.0))
    ls = leverage_share(bull, bear, 20, 120)
    assert ls["prior"] == pytest.approx(0.5)
    assert ls["recent"] == pytest.approx(0.75)


# ---------------------------------------------------------------- 真实流量与 COT 数学

def test_flows_from_shares_and_implied_from_aum_agree():
    """无流入时两种口径都为 0；新增 100 份 @NAV 50 → +5,000。"""
    idx = pd.bdate_range("2026-01-05", periods=4)
    nav = pd.Series([50.0, 50.0, 55.0, 55.0], index=idx)
    so = pd.Series([1000.0, 1100.0, 1100.0, 1100.0], index=idx)
    f = flows_from_shares(so, nav)
    assert np.isnan(f.iloc[0]) and f.iloc[1] == pytest.approx(5000.0) and f.iloc[2] == pytest.approx(0.0)
    aum = so * nav
    r = nav.pct_change()
    g = implied_flows_from_aum(aum, r.fillna(0.0))
    assert g.iloc[1] == pytest.approx(5000.0)
    assert g.iloc[2] == pytest.approx(0.0, abs=1e-6)   # 纯涨价不是流入


def test_cot_net_positioning_z_is_causal():
    idx = pd.date_range("2022-01-04", periods=200, freq="W-TUE")
    long = pd.Series(np.r_[np.full(150, 600.0), np.full(50, 900.0)], index=idx)
    short = pd.Series(np.full(200, 400.0), index=idx)
    oi = pd.Series(np.full(200, 2000.0), index=idx)
    out = cot_net_positioning(long, short, oi)
    assert out["net_pct_oi"].iloc[0] == pytest.approx(10.0)
    assert out["z"].iloc[:51].isna().all()                  # 不足 52 周
    assert out["z"].iloc[150] > 3                           # 净多跳升 → 正向极端
    # 因果：截断后续数据不改变历史 z
    trunc = cot_net_positioning(long.iloc[:160], short.iloc[:160], oi.iloc[:160])
    assert trunc["z"].iloc[155] == pytest.approx(out["z"].iloc[155])


# ---------------------------------------------------------------- 报告

def test_report_marks_missing_and_includes_sections():
    data = {"AAA": _df(np.linspace(100, 90, 200)), "BULL": _df(np.full(200, 10.0)),
            "BEAR": _df(np.full(200, 10.0))}
    cfg = {"groups": {"测试": [{"symbol": "AAA", "name": "甲"}, {"symbol": "ZZZ", "name": "缺"}]},
           "leverage_pairs": [["BULL", "BEAR", "温度计"]], "weekly": ["AAA"]}
    md = build_flows_report(cfg, fetch=lambda s, p: data.get(s, pd.DataFrame()), since="2026-08-03")
    assert "价量代理" in md and "不是申赎流量" in md
    assert "| ZZZ | 缺 | 不可得 |" in md
    assert md.count("| ZZZ |") == 1 and md.split("| ZZZ | 缺 |")[1].split("\n")[0].count("|") == 11
    assert "BULL/BEAR" in md and "50%" in md
    assert "近 6 周逐周代理" in md


def test_accrual_instrument_direction_suppressed():
    """SGOV 类累积型：价格单边上行 → 方向代理无效，只保留成交额。"""
    data = {"BILLS": _df(np.linspace(100, 101, 200))}
    cfg = {"groups": {"现金": [{"symbol": "BILLS", "name": "短债", "accrual": True}]},
           "leverage_pairs": [], "weekly": []}
    md = build_flows_report(cfg, fetch=lambda s, p: data.get(s, pd.DataFrame()))
    assert "累积型，方向代理无效" in md and "上涨+吸筹" not in md
