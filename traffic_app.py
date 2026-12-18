# -*- coding: utf-8 -*-
"""
十字路口车流仿真 · Streamlit 网页版
====================================
把原来的 Python 仿真脚本变成网页工具：左侧填参数，右侧自动出图出表。

本地运行
--------
    pip install streamlit numpy matplotlib pandas
    streamlit run traffic_app.py

想部署到公网（Streamlit Community Cloud）
----------------------------------------
    requirements.txt :  streamlit / numpy / matplotlib / pandas
    packages.txt     :  fonts-wqy-zenhei        # 否则云端中文显示为方框
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Patch

# ---------------- 中文与全局样式 ----------------
CJK_FONTS = ["SimHei", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
             "Source Han Sans SC", "WenQuanYi Zen Hei", "Arial Unicode MS"]
plt.rcParams["font.sans-serif"] = CJK_FONTS
plt.rcParams["axes.unicode_minus"] = False

NAMES = ["东进口", "西进口", "北进口", "南进口"]
COLORS = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]

st.set_page_config(page_title="十字路口车流仿真", page_icon="🚦", layout="wide")


# ============================ 仿真核心 ============================
def los_of(delay):
    for lim, lv in ((10, "A"), (20, "B"), (35, "C"), (55, "D"), (80, "E")):
        if delay <= lim:
            return lv
    return "F"


@st.cache_data(show_spinner=False)
def simulate(sim_minutes, schemes, yellow, all_red, sat_per_lane,
             lanes, demand, seed):
    """泊松到达 + 泊松放行，红灯禁行，排队强制非负；两方案共用同一到达序列"""
    dt = 1.0
    n = int(sim_minutes * 60 / dt)
    lam = [d / 3600.0 for d in demand]
    rng_arr = np.random.default_rng(int(seed))
    arrivals = np.array([rng_arr.poisson(l * dt, size=n) for l in lam], dtype=float)
    t = np.arange(n) * dt

    out = []
    for j, sc in enumerate(schemes):
        C, G1, G2 = sc["cycle"], sc["g1"], sc["g2"]
        sat = [sat_per_lane / 3600.0 * k for k in lanes]
        tc = np.mod(t, C)
        ew_green = tc < (G1 + yellow)                                   # 含黄灯，红灯禁行
        ns_green = ((G1 + yellow + all_red) <= tc) & (tc < (G1 + yellow + all_red + G2 + yellow))

        rng = np.random.default_rng(int(seed) + 991 * (j + 1))
        q = [0.0] * 4
        hist = np.zeros((4, n))
        arr_tot = [0.0] * 4
        delay = [0.0] * 4
        clamp = 0

        for i in range(n):
            for k in range(4):
                green = ew_green[i] if k < 2 else ns_green[i]
                a = arrivals[k, i]
                arr_tot[k] += a
                if green:
                    offer = rng.poisson(sat[k] * dt)                    # 放行能力也是随机量
                    d = min(q[k] + a, float(offer))
                else:
                    d = 0.0                                            # 红灯/全红禁行
                nxt = q[k] + a - d
                if nxt < 0:                                            # 排队非负判断
                    clamp += 1
                    nxt = 0.0
                q[k] = nxt
                delay[k] += q[k] * dt
                hist[k, i] = q[k]

        cap = [sat_per_lane * lanes[k] * ((G1 if k < 2 else G2) + yellow) / C for k in range(4)]
        stats = []
        for k in range(4):
            avg_d = delay[k] / arr_tot[k] if arr_tot[k] else 0.0
            stats.append(dict(
                name=NAMES[k], demand=demand[k], cap=cap[k], vc=demand[k] / cap[k],
                avg_q=float(hist[k].mean()), max_q=float(hist[k].max()),
                min_q=float(hist[k].min()), avg_delay=avg_d, los=los_of(avg_d),
                clamp=clamp,
            ))
        out.append(dict(t=t, hist=hist, stats=stats, scheme=sc,
                        g1_eff=(G1 + yellow) / C, g2_eff=(G2 + yellow) / C))
    return out


def fmt_change(new, old):
    if old <= 0.01:
        return f"{new - old:+.2f}"
    return f"{(new - old) / old * 100:+.0f}%"


# ============================ 图 ============================
def build_figure(results, cfg):
    y_top = max(max(r["hist"].max() for r in results), 5.0) * 1.10     # 统一纵轴量程
    x_max = results[0]["t"][-1]
    yellow, all_red = cfg["yellow"], cfg["all_red"]

    fig = Figure(figsize=(12.5, 12.5), dpi=110)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.2, 1.2, 0.9], hspace=0.38)
    axes = []

    for idx, r in enumerate(results):
        ax = fig.add_subplot(gs[idx], sharex=axes[0] if axes else None)
        axes.append(ax)
        sc = r["scheme"]
        C, G1, G2 = sc["cycle"], sc["g1"], sc["g2"]
        for c0 in np.arange(0, x_max + 1, C):
            ax.axvspan(c0, c0 + G1, color="#2ca02c", alpha=0.10, lw=0)
            ax.axvspan(c0 + G1, c0 + G1 + yellow, color="#ffd966", alpha=0.35, lw=0)
            ax.axvspan(c0 + G1 + yellow, c0 + G1 + yellow + all_red, color="#d62728", alpha=0.18, lw=0)
            ax.axvspan(c0 + G1 + yellow + all_red, c0 + G1 + yellow + all_red + G2,
                       color="#1f77b4", alpha=0.10, lw=0)
            ax.axvspan(c0 + G1 + yellow + all_red + G2, c0 + C, color="#d62728", alpha=0.18, lw=0)

        for k, s in enumerate(r["stats"]):
            ax.plot(r["t"], r["hist"][k], lw=1.1, color=COLORS[k],
                    label=f"{s['name']}（平均{s['avg_q']:.1f} / 最大{s['max_q']:.0f} 辆，v/c={s['vc']:.2f}）")
        ax.set_ylim(0, y_top)
        ax.set_xlim(0, x_max)
        ax.set_ylabel("排队车辆数 (veh)")
        ax.set_title(f"{sc['name']}　周期 {C:.0f}s（绿{G1:.0f}+黄{yellow:.0f}+全红{all_red:.0f}"
                     f"+绿{G2:.0f}+黄{yellow:.0f}+全红{all_red:.0f}）", fontsize=11)
        ax.grid(alpha=0.25, ls="--", lw=0.7)
        ph = [Patch(color="#2ca02c", alpha=0.30, label="东西绿（可放行）"),
              Patch(color="#1f77b4", alpha=0.30, label="南北绿（可放行）"),
              Patch(color="#d62728", alpha=0.32, label="红灯/全红（禁行）"),
              Patch(color="#ffd966", alpha=0.55, label="黄灯")]
        ax.legend(handles=ph + ax.get_legend_handles_labels()[0],
                  loc="upper left", fontsize=8, ncol=2, framealpha=0.92,
                  title="图例", title_fontsize=9)
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel("仿真时间 (s)")

    # 对比柱状图
    ax3 = fig.add_subplot(gs[2])
    x = np.arange(4)
    w = 0.2
    for j, r in enumerate(results):
        avg = [s["avg_q"] for s in r["stats"]]
        mx = [s["max_q"] for s in r["stats"]]
        ax3.bar(x + (j - 0.5) * 2 * w - w / 2, avg, w, label=f"{'AB'[j]} 平均排队",
                color=["#1f77b4", "#2ca02c"][j], alpha=0.95)
        ax3.bar(x + (j - 0.5) * 2 * w + w / 2, mx, w, label=f"{'AB'[j]} 最大排队",
                color=["#1f77b4", "#2ca02c"][j], alpha=0.45, hatch="//", edgecolor="white")
        for xi, (av, mv) in zip(x, zip(avg, mx)):
            ax3.text(xi + (j - 0.5) * 2 * w - w / 2, av, f"{av:.1f}", ha="center", va="bottom", fontsize=8)
            ax3.text(xi + (j - 0.5) * 2 * w + w / 2, mv, f"{mv:.0f}", ha="center", va="bottom", fontsize=8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(NAMES)
    ax3.set_ylabel("排队车辆数 (veh)")
    ax3.set_title("两方案平均排队长度 / 最大排队车辆数对比", fontsize=11)
    ax3.grid(axis="y", alpha=0.25, ls="--", lw=0.7)
    ax3.legend(fontsize=8, ncol=4, loc="upper left", framealpha=0.92)
    ax3.set_ylim(0, max(max(s["max_q"] for s in r["stats"]) for r in results) * 1.35)

    fig.suptitle(f"十字路口随机车流仿真（泊松到达 + 泊松放行，仿真 {cfg['sim_minutes']:.0f} min，两方案纵轴同量程）",
                 fontsize=13)
    return fig


# ============================ 侧边栏参数 ============================
def sidebar():
    st.sidebar.header("① 仿真设置")
    sim_minutes = st.sidebar.number_input("仿真时长 (min)", 5, 1440, 60, 5)

    st.sidebar.header("② 方案A 配时")
    cA = st.sidebar.number_input("A · 周期 C (s)", 30, 300, 90, 1, key="cA")
    g1A = st.sidebar.number_input("A · 东西绿灯 (s)", 5, 200, 46, 1, key="g1A")
    g2A = st.sidebar.number_input("A · 南北绿灯 (s)", 5, 200, 34, 1, key="g2A")

    st.sidebar.header("③ 方案B 配时")
    cB = st.sidebar.number_input("B · 周期 C (s)", 30, 300, 90, 1, key="cB")
    g1B = st.sidebar.number_input("B · 东西绿灯 (s)", 5, 200, 40, 1, key="g1B")
    g2B = st.sidebar.number_input("B · 南北绿灯 (s)", 5, 200, 40, 1, key="g2B")

    st.sidebar.header("④ 黄灯与全红")
    yellow = st.sidebar.number_input("黄灯 (s)", 0, 10, 3, 1)
    all_red = st.sidebar.number_input("全红清空 (s)", 0, 10, 2, 1)

    st.sidebar.header("⑤ 通行能力")
    sat = st.sidebar.number_input("单车道饱和流率 (veh/h)", 800, 2200, 1800, 50)
    lanes = []
    cols = st.sidebar.columns(2)
    for i, nm in enumerate(NAMES):
        lanes.append(cols[i % 2].number_input(f"{nm}车道数", 1, 6, 2, 1, key=f"lane{i}"))

    st.sidebar.header("⑥ 交通需求 (veh/h)")
    demand = []
    cols2 = st.sidebar.columns(2)
    for i, nm in enumerate(NAMES):
        demand.append(cols2[i % 2].number_input(f"{nm}到达量", 0, 5000, [1296, 1116, 1584, 1224][i],
                                                50, key=f"dem{i}"))

    st.sidebar.header("⑦ 其他")
    seed = st.sidebar.number_input("随机种子", 0, 999999, 2026, 1)

    cfg = dict(sim_minutes=float(sim_minutes), yellow=float(yellow), all_red=float(all_red))
    schemes = [
        dict(name=f"方案A（{cA}s，东西{g1A}/南北{g2A}）", cycle=float(cA), g1=float(g1A), g2=float(g2A)),
        dict(name=f"方案B（{cB}s，东西{g1B}/南北{g2B}）", cycle=float(cB), g1=float(g1B), g2=float(g2B)),
    ]
    for i, s in enumerate(schemes):     # 周期与各段之和不符时按各段之和订正
        real = s["g1"] + s["g2"] + 2 * yellow + 2 * all_red
        if abs(real - s["cycle"]) > 0.5:
            st.sidebar.warning(f"方案{'AB'[i]}：各段之和 {real:.0f}s ≠ 周期 {s['cycle']:.0f}s，已按 {real:.0f}s 计算")
            s["cycle"] = float(real)
            s["name"] = f"方案{'AB'[i]}（{real:.0f}s，东西{g1A if i == 0 else g1B}/南北{g2A if i == 0 else g2B}）"
    return cfg, schemes, float(sat), lanes, demand, int(seed)


def html_table(headers, rows, highlight=()):
    """轻量 HTML 表格（不依赖 pyarrow，避免 numpy/pyarrow 版本冲突）"""
    th = "".join(f"<th>{h}</th>" for h in headers)
    body = []
    for r in rows:
        tds = []
        for h in headers:
            v = r.get(h, "")
            style = ""
            if h in highlight and isinstance(v, str) and v.endswith("%"):
                c = "#1a7f37" if v.startswith("-") else "#c62828"
                style = f' style="color:{c};font-weight:600"'
            tds.append(f"<td{style}>{v}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return (f'<table class="simtab"><thead><tr>{th}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')


# ============================ 主界面 ============================
def main():
    st.markdown("""
<style>
.simtab {width:100%; border-collapse:collapse; font-size:15px;}
.simtab th {background:#eef2f7; padding:9px 6px; border:1px solid #d9dee5; font-weight:600; text-align:center;}
.simtab td {padding:8px 6px; border:1px solid #e6e9ee; text-align:center;}
.simtab tbody tr:last-child td {background:#f7f9fc; font-weight:600;}
</style>
""", unsafe_allow_html=True)

    st.title("🚦 十字路口车流仿真 · 双配时方案对比")
    st.caption("泊松到达 + 泊松放行（放行能力为随机量）；红灯与全红期间禁止放行；排队车辆数强制非负。")

    cfg, schemes, sat, lanes, demand, seed = sidebar()

    with st.spinner("仿真计算中……"):
        results = simulate(cfg["sim_minutes"], schemes, cfg["yellow"], cfg["all_red"],
                           sat, lanes, demand, seed)
    a, b = results

    m = lambda key, r: np.mean([s[key] for s in r["stats"]])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("平均排队 A", f"{m('avg_q', a):.2f} 辆")
    c2.metric("平均排队 B", f"{m('avg_q', b):.2f} 辆",
              delta=fmt_change(m("avg_q", b), m("avg_q", a)) + "  vs A", delta_color="inverse")
    c3.metric("最大排队 极值", f"{max(s['max_q'] for s in a['stats']):.0f} → "
                            f"{max(s['max_q'] for s in b['stats']):.0f} 辆")
    c4.metric("平均延误", f"{m('avg_delay', a):.1f} → {m('avg_delay', b):.1f} s",
              delta=fmt_change(m("avg_delay", b), m("avg_delay", a)) + "  vs A", delta_color="inverse")

    tab1, tab2, tab3 = st.tabs(["📈 排队曲线与对比图", "📋 方案对比表", "🔍 逐进口道明细"])

    with tab1:
        try:
            st.pyplot(build_figure(results, cfg), width="stretch")
        except TypeError:                       # 兼容旧版 streamlit
            st.pyplot(build_figure(results, cfg), use_container_width=True)

    with tab2:
        rows = []
        for sa, sb in zip(a["stats"], b["stats"]):
            rows.append({
                "进口道": sa["name"], "到达(veh/h)": f"{sa['demand']:.0f}",
                "平均排队 A": f"{sa['avg_q']:.2f}", "平均排队 B": f"{sb['avg_q']:.2f}",
                "变化（平均）": fmt_change(sb["avg_q"], sa["avg_q"]),
                "最大排队 A": f"{sa['max_q']:.0f}", "最大排队 B": f"{sb['max_q']:.0f}",
                "变化（最大）": fmt_change(sb["max_q"], sa["max_q"]),
                "延误 A→B(s)": f"{sa['avg_delay']:.1f} → {sb['avg_delay']:.1f}",
                "LOS A→B": f"{sa['los']} → {sb['los']}",
            })
        mx_a = max(s["max_q"] for s in a["stats"])
        mx_b = max(s["max_q"] for s in b["stats"])
        rows.append({
            "进口道": "全进口道均值", "到达(veh/h)": "—",
            "平均排队 A": f"{m('avg_q', a):.2f}", "平均排队 B": f"{m('avg_q', b):.2f}",
            "变化（平均）": fmt_change(m("avg_q", b), m("avg_q", a)),
            "最大排队 A": f"{mx_a:.0f}", "最大排队 B": f"{mx_b:.0f}",
            "变化（最大）": fmt_change(mx_b, mx_a),
            "延误 A→B(s)": f"{m('avg_delay', a):.1f} → {m('avg_delay', b):.1f}", "LOS A→B": "—",
        })
        headers = ["进口道", "到达(veh/h)", "平均排队 A", "平均排队 B", "变化（平均）",
                   "最大排队 A", "最大排队 B", "变化（最大）", "延误 A→B(s)", "LOS A→B"]
        st.markdown(html_table(headers, rows, highlight=("变化（平均）", "变化（最大）")),
                    unsafe_allow_html=True)
        st.caption("变化列：负数（绿色）表示指标下降即改善，正数（红色）表示恶化。")

        better = m("avg_q", b) < m("avg_q", a) and m("avg_delay", b) < m("avg_delay", a)
        if better:
            st.success(f"方案B 在平均排队（{m('avg_q', a):.2f} → {m('avg_q', b):.2f} 辆）与平均延误"
                       f"（{m('avg_delay', a):.1f} → {m('avg_delay', b):.1f} s）上均优于方案A。")
        else:
            st.info("方案B 未全面优于A，建议按瓶颈进口道单独取舍（见逐进口道明细）。")
        over = [s["name"] for s in b["stats"] if s["vc"] > 1.0]
        if over:
            st.warning(f"方案B 仍存在过饱和进口道：{'、'.join(over)}（v/c>1，排队随仿真时长持续累积）")

        csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇ 下载对比表 CSV", csv_bytes, "scheme_compare_table.csv", "text/csv")

    with tab3:
        t = a["t"]
        step = max(1, len(t) // 3000)
        idx = np.arange(0, len(t), step)
        head_rows = []
        for i in idx[:60]:
            row = {"时间(s)": f"{t[i]:.0f}"}
            for j, r in enumerate(results):
                for k, nm in enumerate(NAMES):
                    row[f"{'AB'[j]}-{nm}"] = f"{r['hist'][k][i]:.1f}"
            head_rows.append(row)
        ts_headers = ["时间(s)"] + [f"{'AB'[j]}-{nm}" for j in range(2) for nm in NAMES]
        st.markdown(html_table(ts_headers, head_rows), unsafe_allow_html=True)
        st.caption(f"仅预览前 60 行（全量共 {len(idx)} 行，每 {step}s 一行），可下载全量数据。")

        data = {"time_s": t[idx]}
        for j, r in enumerate(results):
            for k, nm in enumerate(NAMES):
                data[f"方案{'AB'[j]}_{nm}"] = r["hist"][k][idx]
        ts = pd.DataFrame(data)
        st.download_button("⬇ 下载排队时序 CSV", ts.to_csv(index=False).encode("utf-8-sig"),
                           "queue_timeseries.csv", "text/csv")

        bad = [s for r in results for s in r["stats"] if s["min_q"] < 0]
        st.write("**约束校验**")
        st.write(f"- 排队非负：全过程最小排队值 = "
                 f"{min(s['min_q'] for r in results for s in r['stats']):.2f} 辆"
                 f"（{'✓ 无越界' if not bad else '✗ 出现负值'}）")
        st.write(f"- 负值钳制触发次数：{sum(s['clamp'] for r in results for s in r['stats'])} 次")
        st.write("- 红灯禁行：放行窗口仅为「绿灯+黄灯」，红灯与全红期间放行量恒为 0")

    with st.expander("参数与模型说明"):
        st.markdown("""
- **到达过程**：各进口道每个仿真步（1 s）抽取 `Poisson(λ·Δt)` 辆车，λ 为到达率（veh/s）。
- **放行过程**：绿灯窗口内先抽 `Poisson(s·Δt)` 作为本步可放行车数，再取 `min(排队+到达, 抽样值)`；蓝牙灯算作放行窗口，红灯与全红期间放行量为 0。
- **排队演化**：`Q(t+Δt) = max(0, Q(t) + 到达 − 放行)`，每步做非负判断并计数。
- **通行能力**：`s × 车道数 × (绿灯+黄灯) / 周期`，v/c>1 即过饱和，排队不收敛。
- **延误**：`Σ Q·Δt / 到达车辆数`，按 HCM 分级 A(≤10s)~F(>80s)。
- **公平对比**：两方案共用同一到达序列（同随机种子），差异只来自配时。
- **判读提醒**：过饱和方案的最大排队与仿真时长强相关，跨方案比较请以平均排队、平均延误为主。
        """)


if __name__ == "__main__":
    main()
