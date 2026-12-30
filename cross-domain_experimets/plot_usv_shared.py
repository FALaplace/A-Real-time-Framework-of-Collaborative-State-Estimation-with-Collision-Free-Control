"""无人艇共同扰动下的定位误差和通信率。直接在 IDE 运行即可显示 1×2 图。

仅读取 USV_Results/usv_data.npz，无需导入实验脚本或重新仿真。
设置 SAVE_FIGURES=True 时将完整图保存到公共目录 Figures。
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "USV_Results"
FIGURES = ROOT / "Figures"
SAVE_FORMATS = ("pdf",)  # 如需同时保存 PNG，可改为 ("pdf", "png")
WINDOW_SECONDS = 5.0  # 右图的居中滑动窗口，单位 s
SHOW_ZOOM = True  # 左图是否放大峰值
SHADE_DISTURBANCE = True  # 右图是否标注扰动时段
SAVE_FIGURES = False  # 默认只 show()，便于在 IDE 中调图
DPI = 400

# 两幅图共用的排版参数和曲线样式，顺序为 ET、Periodic、Full。
FIGSIZE = (8.55, 3.77)
MARGINS = dict(left=.075, right=.982, bottom=.188, top=.951, wspace=.27)
STYLE = {"mathtext.fontset": "stix", "font.size": 10, "axes.labelsize": 13,
         "xtick.labelsize": 12,  # x轴刻度字号
         "ytick.labelsize": 12,  # y轴刻度字号
         "axes.linewidth": .7, "xtick.direction": "in", "ytick.direction": "in",
         "xtick.major.width": .65, "ytick.major.width": .65, "pdf.fonttype": 42,
         "axes.axisbelow": True, "savefig.facecolor": "white"}
LINES = [dict(color="#006BA6", lw=2.0, ls="-"),
         dict(color="#D34B18", lw=2.0, ls=(0, (4.2, 2.1))),
         dict(color="#202128", lw=2.0, ls=(0, (1.2, 1.85)))]
GRID = dict(color="#D6DBE0", lw=.42, ls=":", zorder=0)
LEGEND = dict(loc="upper left", fontsize=10, borderpad=.15, handlelength=2.15, handletextpad=.55, labelspacing=.32)
ZOOM_POSITION = [.673, .575, .254, .35]
DISTURBANCE_COLOR = "#E7EDF3"


def shared_curves(data_dir=DATA):
    """按原图口径，对各次试验和全部跟随艇的二维位置误差平方求均值，再逐时刻开方。"""
    with np.load(Path(data_dir) / "usv_data.npz", allow_pickle=False) as data:
        if data["scenario"].item() != "B-S" or list(data["methods"]) != ["ET", "Periodic", "Full"]:
            raise ValueError("需要共同扰动下依次为 ET、Periodic 和 Full 的数据")
        config = json.loads(data["config"].item())
        params = dict(alpha=data["alpha"].item(), beta=config["beta"])
        pulse = (config["pulse_start"], config["pulse_stop"])
        time, src = data["time"], data["src"]
        sent, truth, fused = data["sent"], data["S_real"], data["S_fused"]

    # 每一组试验的 Periodic 与 ET 均逐观测艇配平。初始包也计入通信量。
    np.testing.assert_array_equal(sent[:, 0].sum(axis=1), sent[:, 1].sum(axis=1))
    if not sent[:, 2].all():
        raise ValueError("Full 未覆盖所有时刻")
    packets = sent[..., src].sum(axis=(0, 3), dtype=np.int64)
    overall_rate = packets[1].sum() / packets[2].sum()

    # 真值的前三艘为观测艇，其余六艘为跟随艇。保留 t=0 的初始估计。
    sum_error2 = np.zeros((3, len(time)))
    for estimate, real in zip(fused, truth):
        error = estimate[..., :2] - real[None, :, 3:, :2]
        sum_error2 += np.sum(error ** 2, axis=-1).sum(axis=2)
    rmse = np.sqrt(sum_error2 / (len(fused) * fused.shape[3]))
    return time, rmse, params, overall_rate, packets, pulse


def windowed_rates(time, packets, seconds=WINDOW_SECONDS):
    """返回各策略在 (t−W/2, t+W/2] 内的发包数占 Full 发包数的百分比。

    对齐窗口中心与左图时刻。首尾窗口只计入有效样本，不在边界人为补零。
    """
    if seconds <= 0:
        raise ValueError("滑动窗口长度必须为正")
    start = np.searchsorted(time, time - seconds / 2, side="right")
    stop = np.searchsorted(time, time + seconds / 2, side="right")
    cumulative = np.pad(np.cumsum(packets, axis=1), ((0, 0), (1, 0)))
    totals = cumulative[:, stop] - cumulative[:, start]
    return 100.0 * totals / totals[2]


def plot_rmse(ax, time, rmse, params, rate, zoom=SHOW_ZOOM):
    labels = [rf"ET  $\alpha={params['alpha']:.4f},\,\beta={params['beta']:g}$",
              rf"Periodic, $r={rate:.2%}$".replace("%", r"\%"), "Full"]

    def lines(axis):
        for y, label, style in zip(rmse, labels, LINES):
            axis.plot(time, y, label=label, **style)

    lines(ax)
    ax.set(xlim=(time[0], time[-1]), ylim=(0, max(3.65, rmse.max() * 1.08)), xlabel="Time (s)",
           ylabel="Position RMSE (m)")
    ax.xaxis.set_major_locator(MultipleLocator(30))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.grid(**GRID)
    ax.legend(**LEGEND)
    if zoom:
        # 只裁取横纵轴范围，不作插值或平滑。
        peak = time[np.argmax(rmse[1])]
        x1, x2 = peak - 4, peak + 4
        section = rmse[:, (time >= x1) & (time <= x2)]
        y1, y2 = section.min() - .02, section.max() + .025
        detail = ax.inset_axes(ZOOM_POSITION)
        lines(detail)
        detail.set(xlim=(x1, x2), ylim=(y1, y2))
        detail.xaxis.set_major_locator(MultipleLocator(2))
        detail.yaxis.set_major_locator(MultipleLocator(.1 if y2 - y1 < .43 else .2))
        detail.yaxis.tick_right()
        detail.tick_params(labelsize=10, length=2, pad=2)
        for spine in detail.spines.values():
            spine.set(color="#626A73", linewidth=.55)
        ax.indicate_inset_zoom(detail, edgecolor="#606972", alpha=.8, linewidth=.55)


def plot_rate(ax, time, rates, pulse):
    """右图只对通信量开窗，左图的位置 RMSE 保持原采样时刻。"""
    start, stop = pulse
    if SHADE_DISTURBANCE:
        ax.axvspan(start, stop, color=DISTURBANCE_COLOR, lw=0, zorder=0)
        ax.annotate(f"Disturbance\n{start:g}–{stop:g} s", xy=(start + 2, 77),
                    xytext=(31, 77), ha="center", va="center", fontsize=12,
                    arrowprops=dict(arrowstyle="->", lw=.7, color="#515D69"))
    for values, label, style in zip(rates, ("ET", "Periodic", "Full"), LINES):
        ax.plot(time, values, label=label, **style)
    ax.set(xlim=(time[0], time[-1]), ylim=(0, 106),
           xlabel="Time (s)", ylabel="Communication rate (%)")
    ax.xaxis.set_major_locator(MultipleLocator(30))
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.grid(**GRID)


def save_figures(fig):
    """每个实验仅在公共图片目录保存完整图。"""
    FIGURES.mkdir(exist_ok=True)
    for fmt in SAVE_FORMATS:
        fig.savefig(FIGURES / f"USV_figure.{fmt}", dpi=DPI)


def make_figure(zoom=SHOW_ZOOM, window_seconds=WINDOW_SECONDS, save=SAVE_FIGURES):
    time, rmse, params, rate, packets, pulse = shared_curves()
    rates = windowed_rates(time, packets, window_seconds)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
        fig.subplots_adjust(**MARGINS)
        plot_rmse(axes[0], time, rmse, params, rate, zoom)
        plot_rate(axes[1], time, rates, pulse)
        if save:
            save_figures(fig)
    print(f"ET alpha={params['alpha']:.6f}, beta={params['beta']:g}, Periodic r={rate:.4%}")
    print(f"Window = {window_seconds:g} s, ET peak = {rates[0].max():.2f}%")
    return fig, axes


if __name__ == "__main__":
    fig, axes = make_figure()
    plt.show()
