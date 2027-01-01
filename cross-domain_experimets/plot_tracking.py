"""分布式目标跟踪。直接在 IDE 运行，显示 1 张 RMSE 时间曲线，打印四种策略的表格。

只读 Tracking_Results 中的正式数据，不重新仿真。修改下面的两个保存选项可导出
Figures/Tracking_figure.pdf 和 Tracking_Results/tracking_table.tex。
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Tracking_Results"
FIGURES = ROOT / "Figures"
SAVE_FIGURES = False
SAVE_TABLE = False
SAVE_FORMATS = ("pdf",)
DPI = 400

# 保持 USV 图的画幅、坐标字号和线宽，正文和数学符号均使用 Matplotlib 默认字体。
FIGSIZE = (6, 4)
MARGINS = dict(left=.090, right=.973, bottom=.167, top=.95)
STYLE = {"font.family": plt.rcParamsDefault["font.family"],
         "font.sans-serif": plt.rcParamsDefault["font.sans-serif"],
         "mathtext.fontset": plt.rcParamsDefault["mathtext.fontset"],
         "text.usetex": False, "font.size": 10, "axes.labelsize": 13,
         "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.linewidth": .7,
         "xtick.direction": "in", "ytick.direction": "in",
         "xtick.major.width": .65, "ytick.major.width": .65, "pdf.fonttype": 42,
         "axes.axisbelow": True, "savefig.facecolor": "white"}
GRID = dict(color="#D6DBE0", lw=.5, ls=":")
LEGEND = dict(loc="upper right", frameon=True, fontsize=10)
LABELS = ("All stations", "Fixed pair", "Rotating pair", "Rotating pair with ET")
LINES = [dict(color="#202128", lw=1.9, ls=(0, (1.2, 1.75)), zorder=4),
         dict(color="#008365", lw=1.8, ls=(0, (5, 1.6, 1.1, 1.6)), zorder=3),
         dict(color="#D34B18", lw=1.9, ls=(0, (4.2, 2.1)), zorder=5),
         dict(color="#006BA6", lw=2.0, ls="-", zorder=2)]
STRATEGIES = ("T0  All stations, full", "T1  Fixed pair, full",
              "T2  Rotating pair, full", "T3  Rotating pair, ET")


def read_results(data_dir=DATA):
    """读取 60 个正式种子，按图和表各自的统计口径计算，并核对实验汇总。"""
    folder = Path(data_dir)
    with np.load(folder / "tracking_data.npz", allow_pickle=False) as data:
        cfg = json.loads(data["config"].item())
        methods = data["methods"].tolist()
        time = data["time"]
        on, received_bytes = data["on"], data["packet_bytes"]
        # error_m[s, m, k] 已在 6 站上对同一时刻的二维位置误差取 RMS。
        errors = data["error_m"]
        trials = len(data["seed"])
        truth = data["S_real"]
    if truth.shape != (trials, len(time), 4) or not np.array_equal(truth, np.broadcast_to(truth[0], truth.shape)):
        raise ValueError("请核对所有试验的目标真值轨迹是否完全相同")
    if methods != ["T0", "T1", "T2", "T3"] or errors.shape != (trials, 4, len(time)):
        raise ValueError("核对策略排序、种子数量及采样时间")
    # 图中每个采样点先对站点及试验取均方，再开方。保留原始时间分辨率，不平滑。
    curves = np.sqrt(np.mean(errors**2, axis=0))
    # 表中每个种子先算全程 RMSE，再对各试验取平均，沿用仿真脚本的定义。
    table = pd.DataFrame(dict(
        method=methods, duty=on.mean(axis=(0, 2, 3)),
        Bps=received_bytes.sum(axis=(2, 3)).mean(axis=0) / cfg["duration"],
        rmse_m=np.sqrt(np.mean(errors**2, axis=2)).mean(axis=0)))
    ref = pd.read_csv(folder / "tracking_summary.csv").set_index("method").loc[methods]
    for field in ("duty", "Bps", "rmse_m"):
        np.testing.assert_allclose(table[field], ref[field], rtol=1e-10)
    return time, curves, table, trials, cfg["duration"]


def plot_rmse(ax, time, curves, duration):
    for y, label, style in zip(curves, LABELS, LINES):
        ax.plot(time, y, label=label, **style)
    ax.set(xlim=(0, duration), ylim=(0, 2 * np.ceil(curves.max() * 1.055 / 2)),
           xlabel="Time (s)", ylabel="Position RMSE (m)")
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.grid(**GRID)
    ax.legend(**LEGEND)


def format_table(table):
    """显示单位及有效数字。底层数据不做舍入。"""
    return pd.DataFrame({
        "Strategy": STRATEGIES,
        "Sensing duty": ["100%" if np.isclose(r, 1) else f"{r:.2%}" for r in table.duty],
        "Traffic (B/s)": [f"{v:.0f}" for v in table.Bps],
        "RMSE (m)": [f"{v:.3f}" for v in table.rmse_m]})


def save_latex(table, trials, path):
    """生成普通单栏 LaTeX 表格，直接用 input 引入，不依赖额外宏包。"""
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Distributed target tracking over " + str(trials) +
             r" Monte Carlo trials with the same target trajectory. Full denotes transmission at every sample and ET denotes event-triggered transmission.}",
             r"\label{tab:tracking-comparison}", r"\small", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}",
             r"\hline",
             r"Strategy & \shortstack[r]{Sensing\\duty} & \shortstack[r]{Traffic\\(B/s)} & \shortstack[r]{RMSE\\(m)} \\",
             r"\hline"]
    for label, duty, traffic, rmse in format_table(table).itertuples(index=False, name=None):
        label = label.replace("  ", r"\enspace ")
        duty = duty.replace("%", r"\%")
        lines.append(f"{label} & {duty} & {traffic} & {rmse}" + r" \\")
    lines.extend([r"\hline", r"\end{tabular*}", r"\end{table}"])
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_figure(save=SAVE_FIGURES, save_table=SAVE_TABLE):
    time, curves, table, trials, duration = read_results()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        fig.subplots_adjust(**MARGINS)
        plot_rmse(ax, time, curves, duration)
        if save:
            FIGURES.mkdir(exist_ok=True)
            for fmt in SAVE_FORMATS:
                fig.savefig(FIGURES / f"Tracking_figure.{fmt}", dpi=DPI)
    if save_table:
        save_latex(table, trials, DATA / "tracking_table.tex")
    print(format_table(table).to_string(index=False))
    return fig, ax


if __name__ == "__main__":
    fig, ax = make_figure()
    plt.show()
