"""仓储机器人障碍物报告时延分布。直接在 IDE 中运行即可显示 6 × 4 英寸的分组柱状图。

仅读取 Warehouse_Results/warehouse_data.npz。设置 SAVE_FIGURES=True 可将图导出到 Figures。
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Warehouse_Results"
FIGURES = ROOT / "Figures"
SAVE_FIGURES = False
SAVE_FORMATS = ("pdf", "png")
DPI = 400

FIGSIZE = (6, 4)
MARGINS = dict(left=.135, right=.973, bottom=.16, top=.95)
STYLE = {"font.family": plt.rcParamsDefault["font.family"],
         "font.sans-serif": plt.rcParamsDefault["font.sans-serif"],
         "text.usetex": False, "font.size": 10, "axes.labelsize": 13,
         "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.linewidth": .7,
         "xtick.direction": "in", "ytick.direction": "in",
         "xtick.major.width": .65, "ytick.major.width": .65, "pdf.fonttype": 42,
         "axes.axisbelow": True, "savefig.facecolor": "white", "hatch.linewidth": .65}
GRID = dict(color="#D6DBE0", lw=.5, ls=":")
LEGEND = dict(loc="upper right", frameon=True, fontsize=10, handlelength=1.6,
              borderpad=.6, labelspacing=.55, borderaxespad=.8)
LABELS = ("A1  Bundled on state trigger", "A2  Bundled on either trigger", "A3  Independent channels")
BARS = [dict(color="#E78956", edgecolor="#AD4820"),
        dict(color="#B3DECF", edgecolor="#00765C", hatch="///"),
        dict(color="#006BA6", edgecolor="#004C78")]
BAR_WIDTH = .285
BAR_GAP = .115


def read_results(data_dir=DATA):
    """以首次纳入安全集为起点，以首次收到托盘报告为终点。按整数步长计数。"""
    with np.load(Path(data_dir) / "warehouse_data.npz", allow_pickle=False) as data:
        dt = json.loads(data["config"].item())["dt"]
        detect, report = data["detect_index"], data["report_index"]
        if data["methods"].tolist() != ["A1", "A2", "A3"] or detect.shape != (len(data["seed"]), 3):
            raise ValueError("请核对仓储实验的策略顺序和试验数量")
        if np.any(data["missed"]) or np.any(detect < 0) or np.any(report < detect):
            raise ValueError("存在漏检、漏报或无效时刻，需单独统计，不能计为零时延")
    steps = report - detect
    bins = np.arange(steps.max() + 1)
    counts = np.stack([np.bincount(col, minlength=len(bins)) for col in steps.T])
    return bins * dt, counts


def plot_delay(ax, delays, counts):
    # 同一时延下按 A1、A2、A3 排列有记录的策略，只有一个策略时柱子居中。
    x = np.arange(len(delays))
    present = counts > 0
    offsets = (np.cumsum(present, axis=0) - (present.sum(axis=0) + 1) / 2) * (BAR_WIDTH + BAR_GAP)
    for i, (label, style) in enumerate(zip(LABELS, BARS)):
        mask = present[i]
        bars = ax.bar(x[mask] + offsets[i, mask], counts[i, mask], width=BAR_WIDTH,
                      label=label, linewidth=.7, **style)
        ax.bar_label(bars, fmt="%d", padding=3, fontsize=10)

    ax.set_xticks(x, [f"{delay:g}" for delay in delays])
    ax.set(xlim=(-.725, len(delays) - .5), ylim=(0, counts.max() * 1.14),
           xlabel="Obstacle reporting delay (s)", ylabel="Number of trials")
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.grid(axis="y", **GRID)
    ax.legend(**LEGEND)


def make_figure(save=SAVE_FIGURES):
    delays, counts = read_results()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        fig.subplots_adjust(**MARGINS)
        plot_delay(ax, delays, counts)
        if save:
            FIGURES.mkdir(exist_ok=True)
            for fmt in SAVE_FORMATS:
                fig.savefig(FIGURES / f"Warehouse_figure.{fmt}", dpi=DPI)
    return fig, ax


if __name__ == "__main__":
    fig, ax = make_figure()
    plt.show()
