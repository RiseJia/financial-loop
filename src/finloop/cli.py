"""finloop 命令行入口。

  数据与质量
    finloop quality TICKER|--demo   数据质量报告/双源对账/故障注入演示
  调研
    finloop loop-status             调研循环退出判定与下一轮任务清单
    finloop report                  每日市场日报（写入 reports/）
  筛选与分析
    finloop screen --tier X         产业链需求vs估值横截面打分
    finloop analyze TICKER          个股完整分析报告
    finloop flows [--since DATE]    资金流向代理（价量；真实流量见调研引用）
    finloop macro                   多资产总览（股指/利率/美元/黄金/原油/加密+相对强弱+风险偏好）
    finloop watchlist               自选股行情快照
  策略与信号
    finloop signals TICKER          拐点与动量切换信号
    finloop intraday TICKER         日内视角（5 分钟线）
    finloop explain INDICATOR       指标教学详解（rsi/macd/...）
  组合与风险（第五部件）
    finloop portfolio               组合体检：权重/集中度/止损/论点触发器联动
    finloop size TICKER             ATR 仓位法：建仓股数与止损价
  验证
    finloop backtest TICKER         策略回测 vs 买入持有
    finloop eventstudy TICKER       信号事件研究
    finloop research [--synthetic]  批量回测研究报告（横截面/情景压测）
    finloop dca TICKER              定投/分批入场回测（大顶案例+滚动起点+起点状态分桶）
"""

from __future__ import annotations

import argparse
import sys

from . import DISCLAIMER, __version__


def cmd_report(args):
    from .report import build_daily_report
    from .config import reports_dir
    import datetime as dt

    report = build_daily_report(write=not args.stdout)
    if args.stdout:
        print(report)
    else:
        path = reports_dir() / f"{dt.date.today().isoformat()}.md"
        print(f"日报已生成：{path}")


def cmd_analyze(args):
    from .report import build_ticker_report
    print(build_ticker_report(args.ticker.upper(), with_fundamentals=not args.no_fundamentals))


def cmd_signals(args):
    from .data import get_daily
    from .indicators import enrich
    from .signals import detect_momentum_switches, detect_turning_points, momentum_state

    df = enrich(get_daily(args.ticker.upper(), period="2y"))
    if df.empty:
        sys.exit(f"无法获取 {args.ticker} 的行情数据")
    mom = momentum_state(df)
    print(f"\n{args.ticker.upper()} 当前动量状态：{mom['label']}（得分 {mom['score']:+d}/4）\n")
    events = detect_turning_points(df, lookback=args.days) + \
        detect_momentum_switches(df, lookback=args.days)
    events.sort(key=lambda e: e["date"])
    if not events:
        print(f"最近 {args.days} 个交易日内无显著信号。")
    for e in events:
        arrow = "🟢" if e["direction"] == "bullish" else "🔴"
        print(f"{arrow} [{e['date']}] {e['type']}（强度{e['strength']}）")
        print(f"   {e['description']}\n")
    print(DISCLAIMER)


def cmd_intraday(args):
    from .data import get_intraday
    from .strategy import intraday_view

    view = intraday_view(get_intraday(args.ticker.upper(), interval="5m", period="5d"),
                         args.ticker.upper())
    if "error" in view:
        sys.exit(view["error"])
    print(f"\n{view['ticker']} 日内视角（{view['session_date']}）  现价 {view['price']:.2f}\n")
    print(f"◆ VWAP：{view['vwap']['value']}\n  {view['vwap']['reading']}\n")
    o = view["opening_range"]
    print(f"◆ 开盘区间(前30分钟)：{o['low']} ~ {o['high']}\n  {o['reading']}\n")
    print(f"◆ 日内动量：{view['momentum']['reading']}\n")
    print("◆ 关键价位（由高到低）：")
    for name, level in view["key_levels"].items():
        marker = " ← 现价附近" if abs(level / view["price"] - 1) < 0.002 else ""
        print(f"   {name:<8} {level}{marker}")
    print(f"\n◆ 波动环境：{view['volatility']['reading']}\n")
    print(DISCLAIMER)


def cmd_explain(args):
    from .indicators.explain import LESSONS, format_lesson, get_lesson

    lesson = get_lesson(args.indicator)
    if lesson is None:
        print(f"未找到指标 '{args.indicator}'。可用：{', '.join(sorted(LESSONS))}")
        sys.exit(1)
    print(format_lesson(lesson))


def cmd_backtest(args):
    from .backtest import STRATEGIES, get_strategy, run_backtest
    from .data import get_daily
    from .indicators import enrich

    ticker = args.ticker.upper()
    df = enrich(get_daily(ticker, period=args.period))
    if df.empty:
        sys.exit(f"无法获取 {ticker} 的行情数据")
    if args.strategy == "all":
        names = [n for n in STRATEGIES if n != "buy_hold"]
    else:
        names = [args.strategy]
    for name in names:
        positions = get_strategy(name)(df)
        result = run_backtest(df, positions, strategy_name=name,
                              ticker=ticker, cost_bps=args.cost, rf_annual=args.rf)
        print("\n" + result.summary())
    print(f"\n{DISCLAIMER}")
    print("提醒：单票回测受幸存者偏差与过拟合影响，结论需多票+样本外验证，见 docs/backtesting.md")


def cmd_eventstudy(args):
    from .backtest import event_study
    from .backtest.event_study import format_event_study
    from .data import get_daily
    from .indicators import enrich

    ticker = args.ticker.upper()
    df = enrich(get_daily(ticker, period=args.period))
    if df.empty:
        sys.exit(f"无法获取 {ticker} 的行情数据")
    print(format_event_study(event_study(df), ticker))


def cmd_quality(args):
    from .data.service import default_service

    if args.demo:
        from .data.demo import run_demo
        print(run_demo())
        return
    if not args.ticker:
        sys.exit("用法：finloop quality TICKER 或 finloop quality --demo")
    ticker = args.ticker.upper()
    df = default_service.get_daily(ticker, period="6mo")
    print(f"\n数据源：{default_service.last_source}")
    if default_service.last_report:
        print(default_service.last_report.summary())
    if df.empty:
        sys.exit(1)
    chk = default_service.cross_check(ticker)
    print(f"\n双源对账（{chk['primary']} vs {chk['secondary']}，最近6个月收盘价）：")
    if "error" in chk:
        print(f"  对账失败：{chk['error']}")
    elif chk.get("overlap_days", 0) == 0:
        print("  无重叠数据（备源可能不支持该代码）")
    else:
        print(f"  重叠 {chk['overlap_days']} 天 | 平均偏差 {chk['mean_abs_dev']:.3%} "
              f"| 最大偏差 {chk['max_abs_dev']:.3%} | 超容差(1%) {chk['n_breaches']} 天")
        if chk["n_breaches"]:
            print(f"  超容差日期（前5）：{', '.join(chk['breach_dates'])}")
            print("  注意：两源复权口径可能不同（台湾官方未复权、Naver 分红存疑，"
                  "见 docs/data_quality.md），除权除息区间会有系统性偏差。")


def cmd_screen(args):
    from .screener import format_screen, run_screen

    scored = run_screen(universe=args.universe, tier=args.tier)
    if scored.empty:
        sys.exit("无数据（检查网络或 universe 配置）")
    print(format_screen(scored, args.tier))
    if scored.attrs.get("snapshot_path"):
        print(f"\n原始基本面快照已存档：{scored.attrs['snapshot_path']}")
    print(f"\n{DISCLAIMER}")


def cmd_research(args):
    from .backtest.batch import (run_real_matrix, run_scenario_matrix,
                                 write_real_report, write_scenario_report)

    if args.synthetic:
        print(f"运行情景压力测试：{args.paths} 条路径/情景 …")
        matrix = run_scenario_matrix(n_paths=args.paths, cost_bps=args.cost)
        path = write_scenario_report(matrix, cost_bps=args.cost)
        print(f"研究报告已生成：{path}")
        return

    from .config import load_universe, load_watchlist
    if args.tier:
        uni = load_universe("ai")
        tickers = (list(uni.get(args.tier, {})) if args.tier != "all"
                   else [t for tier in uni.values() for t in tier])
    else:
        tickers = load_watchlist()["tickers"]
    print(f"运行横截面回测：{len(tickers)} 只标的 × 全部策略（{args.period}）…")
    matrix, yearly = run_real_matrix(tickers, period=args.period, cost_bps=args.cost)
    if matrix.empty:
        sys.exit("无可用数据（检查网络）")
    path = write_real_report(matrix, yearly, period=args.period, cost_bps=args.cost)
    print(f"研究报告已生成：{path}")


def cmd_loop_status(args):
    from .research_loop import evaluate, format_status, load_state

    st = evaluate(load_state())
    print(format_status(st))
    sys.exit(0 if st.can_exit else 1)  # 退出码可用于自动化（CI/cron 判定）


def cmd_portfolio(args):
    from .config import load_universe
    from .data import get_last_quote
    from .portfolio import evaluate, load_portfolio, node_alerts_from_state
    from .research_loop import load_state

    pf = load_portfolio()
    if not pf["positions"]:
        print("组合为空。复制 config/portfolio.yaml → config/portfolio.local.yaml "
              "填入持仓后重试（.local 已 gitignore，不会推到远端）。")
        return

    # 组装外部输入：最新价、子链分组、论点触发器黄灯
    prices = {}
    for p in pf["positions"]:
        q = get_last_quote(p["ticker"])
        if q.get("price"):
            prices[p["ticker"]] = q["price"]
    groups = {}
    for tier in load_universe("ai").values():
        for tkr, label in tier.items():
            groups[tkr] = label.split("·")[0] if "·" in label else label
    valid_nodes = None
    try:
        state = load_state()
        alerts = node_alerts_from_state(state)
        valid_nodes = set((state.get("nodes") or {}).keys())
    except Exception as exc:
        alerts = {}
        print(f"（research_state 加载失败，论点触发器联动降级：{exc}）")

    rep = evaluate(pf, prices, groups=groups, node_alerts=alerts,
                   valid_nodes=valid_nodes)
    print(f"\n组合总值 {rep['total_value']:,.0f} | 现金 {rep['cash']:,.0f}"
          f"（{rep['cash_pct']:.1f}%）\n")
    print(f"{'代码':<10}{'股数':>8}{'成本':>10}{'现价':>10}{'盈亏%':>8}"
          f"{'权重%':>8}{'止损':>10}  子链")
    for r in rep["rows"]:
        px = f"{r['price']:.2f}" if r["priced"] else "(成本)"
        pnl = f"{r['pnl_pct']:+.1f}" if r["pnl_pct"] is not None else "-"
        stop = f"{float(r['stop']):.2f}" if r.get("stop") else "-"
        print(f"{r['ticker']:<10}{r['shares']:>8.0f}{r['cost']:>10.2f}{px:>10}"
              f"{pnl:>8}{r.get('weight_pct', 0):>8.1f}{stop:>10}  {r['group']}")
    if rep["findings"]:
        print("\n体检发现：")
        icon = {"critical": "🔴", "warning": "🟡", "info": "ℹ️"}
        for level, msg in rep["findings"]:
            print(f"  {icon.get(level, '·')} {msg}")
    else:
        print("\n体检发现：✅ 全部纪律检查通过")
    print(f"\n{DISCLAIMER}")


def cmd_size(args):
    from .data import get_daily
    from .indicators import enrich
    from .portfolio import load_portfolio, position_size

    ticker = args.ticker.upper()
    df = enrich(get_daily(ticker, period="6mo"))
    if df.empty:
        sys.exit(f"无法获取 {ticker} 的行情数据")
    price = float(df["close"].iloc[-1])
    atr = float(df["atr14"].iloc[-1])
    pf = load_portfolio()
    limits = pf["limits"]
    capital = args.capital
    if capital is None:
        # 总资产按**市值**汇总（红队 M1：成本口径在持仓大涨后低估资产→仓位
        # 偏保守，大跌后高估→偏激进——跌后过度冒险正是风控最该防的方向）
        from .data import get_last_quote
        capital = pf["cash"]
        for p in pf["positions"]:
            q = get_last_quote(p["ticker"])
            px = q.get("price") or float(p.get("cost") or 0)
            if not q.get("price"):
                print(f"（{p['ticker']} 无最新价，按成本计入总资产）")
            capital += float(p["shares"]) * px
    if capital <= 0:
        sys.exit("总资产为 0：用 --capital 指定，或在 portfolio.local.yaml 填入 cash")
    s = position_size(price, atr, capital,
                      risk_frac=args.risk or limits["risk_per_trade"],
                      stop_atr_mult=limits["stop_atr_mult"],
                      max_position_pct=limits["max_position_pct"])
    if not s.get("viable", True):
        sys.exit(f"{ticker}：无法给出仓位——{s['reason']}")
    print(f"\n{ticker} 仓位计算（ATR 法，总资产 {capital:,.0f}）")
    print(f"  现价 {price:.2f} | ATR14 {atr:.2f}（{atr / price * 100:.1f}%）")
    print(f"  建议股数：{s['shares']}（约束生效方：{'单笔风险' if s['binding'] == 'risk' else '单标的上限'}）")
    print(f"  止损价：{s['stop']}（距现价 -{s['stop_dist_pct']}%）")
    print(f"  仓位市值：{s['position_value']:,.0f}（占总资产 {s['position_pct']}%）")
    print(f"  止损触发时亏损：{s['risk_amount']:,.0f}"
          f"（{s['risk_amount'] / capital * 100:.2f}% 总资产）")
    print("\n纪律：先定止损再下单；跌破止损执行离场，不移动止损换取希望。")
    print(DISCLAIMER)


def cmd_macro(args):
    """多资产总览：股指/利率/美元/商品/加密/板块 + 相对强弱 + 风险偏好读数。"""
    from .macro import build_macro_report
    from .config import reports_dir
    import datetime as dt

    md = build_macro_report()
    if args.write:
        out_dir = reports_dir() / "macro"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{dt.date.today().isoformat()}.md"
        path.write_text(md, encoding="utf-8")
        print(f"多资产总览已写入：{path}")
    else:
        print(md)


def cmd_dca(args):
    """定投/分批入场回测：历史大顶案例 + 滚动起点分布 + 起点状态分桶。"""
    from .backtest.dca import format_dca_report
    from .data import get_daily
    from .data.service import default_service
    from .config import reports_dir
    import datetime as dt

    df = get_daily(args.ticker, period="max")
    if df.empty:
        print(f"{args.ticker} 无数据"); return
    adj = getattr(default_service, "last_adjustment", None)
    src = getattr(default_service, "last_source", "?")
    if adj not in (None, "full"):
        print(f"❌ 数据源 {src} 的复权口径为 {adj}，长周期定投研究要求全复权（含分红再投资），拒绝运行。")
        return
    # 用**收盘峰值日**而非盘中高点日：起点若在峰前几天，一次性投入会先「浮盈」几天，
    # 把回本年数算成 0（平凡解）。纳指系与标普系的峰值日不同，按标的分组。
    if args.ticker.upper() in ("QQQ", "QQQM", "SMH", "SOXX", "XLK", "ONEQ"):
        cases = {"科网泡沫顶(NDX收盘峰)": "2000-03-27", "金融危机前顶": "2007-10-31",
                 "2021成长股顶(NDX收盘峰)": "2021-11-19"}
    else:
        cases = {"科网泡沫顶(SPX收盘峰)": "2000-03-24", "金融危机前顶(SPX收盘峰)": "2007-10-09",
                 "2022年初顶(SPX收盘峰)": "2022-01-03"}
    md = format_dca_report(args.ticker, df["close"], cases, args.horizon, args.months, args.rf,
                           source_note=f"，来源 {src}")
    if args.write:
        out = reports_dir() / "research" / f"{dt.date.today().isoformat()}_dca_{args.ticker}.md"
        out.write_text(md, encoding="utf-8")
        print(f"定投回测已写入：{out}")
    else:
        print(md)


def cmd_flows(args):
    """资金流向代理：成交额强度 + CMF/净上涨量方向 + 杠杆温度计 + 逐周时间线。"""
    from .flows import build_flows_report
    from .config import reports_dir
    import datetime as dt

    md = build_flows_report(since=args.since)
    if args.write:
        out_dir = reports_dir() / "flows"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{dt.date.today().isoformat()}.md"
        path.write_text(md, encoding="utf-8")
        print(f"资金流向代理已写入：{path}")
    else:
        print(md)


def cmd_watchlist(args):
    from .config import load_watchlist
    from .data import get_last_quote

    cfg = load_watchlist()
    print(f"\n自选股（config/watchlist.yaml）：\n")
    for t in cfg["tickers"]:
        q = get_last_quote(t)
        if q["price"] is None:
            print(f"  {t:<6} 数据获取失败")
        else:
            emoji = "🟢" if q["change_pct"] >= 0 else "🔴"
            print(f"  {t:<6} {q['price']:>10.2f}  {emoji} {q['change_pct']:+.2f}%  ({q['date']})")
    print()


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        prog="finloop",
        description="美股金融分析与投资决策框架（学习用途，非投资建议）",
    )
    parser.add_argument("--version", action="version", version=f"finloop {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("report", help="生成今日市场日报")
    p.add_argument("--stdout", action="store_true", help="打印到终端而不写文件")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("analyze", help="个股完整分析报告")
    p.add_argument("ticker")
    p.add_argument("--no-fundamentals", action="store_true", help="跳过基本面（更快）")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("signals", help="拐点与动量切换信号")
    p.add_argument("ticker")
    p.add_argument("--days", type=int, default=30, help="回看交易日数（默认30）")
    p.set_defaults(func=cmd_signals)

    p = sub.add_parser("intraday", help="日内视角分析（5分钟线）")
    p.add_argument("ticker")
    p.set_defaults(func=cmd_intraday)

    p = sub.add_parser("backtest", help="策略回测")
    p.add_argument("ticker")
    p.add_argument("--strategy", default="all",
                   help="策略名（buy_hold/sma200/macd/rsi_mr/momentum/all，默认all）")
    p.add_argument("--period", default="5y", help="回测区间（默认5y）")
    p.add_argument("--cost", type=float, default=10.0, help="单边成本bps（默认10）")
    p.add_argument("--rf", type=float, default=0.04,
                   help="年化无风险利率（默认4%；现金按此计息+Sharpe扣此，公平对待空仓策略）")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("eventstudy", help="信号事件研究：验证信号是否携带信息")
    p.add_argument("ticker")
    p.add_argument("--period", default="5y", help="研究区间（默认5y）")
    p.set_defaults(func=cmd_eventstudy)

    p = sub.add_parser("quality", help="数据质量报告与双源对账")
    p.add_argument("ticker", nargs="?", default=None)
    p.add_argument("--demo", action="store_true",
                   help="离线演示：故障注入→校验判定→降级行为")
    p.set_defaults(func=cmd_quality)

    p = sub.add_parser("screen", help="产业链筛选：需求 vs 估值横截面打分")
    p.add_argument("--universe", default="ai", help="universe 名（默认 ai）")
    p.add_argument("--tier", default="upstream",
                   help="upstream/midstream/downstream/all（默认 upstream）")
    p.set_defaults(func=cmd_screen)

    p = sub.add_parser("research", help="批量回测研究报告（横截面/情景压力测试）")
    p.add_argument("--synthetic", action="store_true",
                   help="情景压力测试模式（离线，合成多状态行情）")
    p.add_argument("--tier", default=None,
                   help="真实模式：用 AI universe 的某个 tier 替代自选股")
    p.add_argument("--period", default="5y")
    p.add_argument("--cost", type=float, default=10.0)
    p.add_argument("--paths", type=int, default=5, help="情景模式：每情景路径数")
    p.set_defaults(func=cmd_research)

    p = sub.add_parser("loop-status", help="调研循环状态：退出判定与下一轮任务清单")
    p.set_defaults(func=cmd_loop_status)

    p = sub.add_parser("portfolio", help="组合体检：权重/集中度/止损/论点触发器联动")
    p.set_defaults(func=cmd_portfolio)

    p = sub.add_parser("size", help="ATR 仓位计算：建仓股数与止损价")
    p.add_argument("ticker")
    p.add_argument("--capital", type=float, default=None,
                   help="总资产（默认从 portfolio 文件推算）")
    p.add_argument("--risk", type=float, default=None,
                   help="单笔风险比例（默认取 portfolio limits，0.005=0.5%%）")
    p.set_defaults(func=cmd_size)

    p = sub.add_parser("explain", help="指标教学详解")
    p.add_argument("indicator")
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("macro", help="多资产总览：股指/利率/美元/黄金/原油/加密 + 相对强弱 + 风险偏好读数")
    p.add_argument("--write", action="store_true", help="写入 reports/macro/YYYY-MM-DD.md 而不是打印")
    p.set_defaults(func=cmd_macro)

    p = sub.add_parser("dca", help="定投/分批入场回测：一次性 vs 线性 vs 回撤加速 vs 趋势门控")
    p.add_argument("ticker")
    p.add_argument("--horizon", type=int, default=10, help="持有期（年），默认 10")
    p.add_argument("--months", type=int, default=12, help="分批月数，默认 12")
    p.add_argument("--rf", type=float, default=0.03, help="未投现金年化利率，默认 0.03")
    p.add_argument("--write", action="store_true", help="写入 reports/research/")
    p.set_defaults(func=cmd_dca)

    p = sub.add_parser("flows", help="资金流向代理（价量）：成交额强度/CMF/净上涨量/杠杆温度计/逐周时间线")
    p.add_argument("--since", default=None, help="额外输出自该日期（YYYY-MM-DD）以来的窗口统计")
    p.add_argument("--write", action="store_true", help="写入 reports/flows/YYYY-MM-DD.md")
    p.set_defaults(func=cmd_flows)

    p = sub.add_parser("watchlist", help="自选股行情快照")
    p.set_defaults(func=cmd_watchlist)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
