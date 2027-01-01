"""无人艇协同导航实验。直接运行本文件，仅计算共同扰动下的 ET、Periodic 和 Full。

结果写入 USV_Results，重复运行会更新同名文件。绘图请单独运行 plot_usv_shared.py。
usv_data.npz 保存模型参数、种子、真值、融合结果和逐时刻发送记录。
usv_summary.csv 保存按种子统计的均值、95% 区间以及 ET 与 Periodic 的配对差。
"""
import csv
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from itertools import repeat
from pathlib import Path

import networkx as nx
import numpy as np
from numpy.linalg import inv
from scipy.linalg import expm
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "USV_Results"
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

# 原项目导入时会打印卫星障碍物半径。这里复用原函数，不实例化卫星试验。
with redirect_stdout(io.StringIO()):
    from Topology import MotionModel, SensorNetwork
    from dynamic_topology_experiment import fuse_state

# 第一维为 leader，第二维为 follower。下标从 0 开始，日志中艇名从 1 开始。
ADJ = np.array([[1, 0, 1, 0, 1, 1],
                [0, 1, 0, 1, 1, 1],
                [0, 0, 1, 1, 1, 1]], dtype=bool)
SRC, DST = np.nonzero(ADJ)
IN_EDGES = tuple(np.flatnonzero(DST == j) for j in range(6))
# 沿用原 12 个独立预实验种子（10000–10011）标定的阈值。档号不是实际发送率。
ALPHA = {10: 1.2570787221094182, 25: 0.31426968052735454, 50: 0.09898874646003775}
BUDGET = 25
N_RUNS = 60
WORKERS = 6
FORMAL_SEED = 20000
PACKET_BYTES = 8 + (4 + 10) * 4  # 元数据、信息向量、信息矩阵上三角
METHODS = ("ET", "Periodic", "Full")


@dataclass(frozen=True)
class USVConfig:
    duration: float = 150.0
    dt: float = 0.2
    speed: float = 2.0
    spacing: float = 20.0
    damping: float = 0.05
    pulse_start: float = 60.0
    pulse_stop: float = 75.0
    pulse_acc: float = 0.05
    window_end: float = 90.0
    sigma_position: float = 1.0
    sigma_speed: float = 0.1
    sigma_acc: float = 0.01
    sigma_gps: float = 0.3
    sigma_range: float = 0.5
    sigma_bearing_deg: float = 0.3
    beta: float = 10.0


class USVNetwork(SensorNetwork):
    """仅替换原网络中固定的卫星编号和随机连边，直接继承状态触发方法。"""

    def __init__(self):
        self.G = nx.DiGraph()
        self.G.add_edges_from((int(i), int(j + 3)) for i, j in zip(SRC, DST))


def information_update(x, P, z, R):
    """批量更新二维位置测量，H = [I, 0]。最后两维是矩阵维度。"""
    omega = inv(P)
    q = (omega @ x[..., None])[..., 0]
    precision = inv(R)
    omega[..., :2, :2] += precision
    q[..., :2] += (precision @ z[..., None])[..., 0]
    covariance = inv(omega)
    estimate = (covariance @ q[..., None])[..., 0]
    return estimate, covariance, omega, q


class USVExperiment:
    def __init__(self, config=USVConfig()):
        self.cfg = c = config
        if c.dt <= 0 or not 0 <= c.pulse_start < c.pulse_stop <= c.window_end <= c.duration:
            raise ValueError("请检查步长、扰动窗口及仿真时长")
        grid = np.array([c.duration, c.pulse_start, c.pulse_stop, c.window_end]) / c.dt
        if not np.allclose(grid, np.rint(grid), atol=1e-8, rtol=0):
            raise ValueError("仿真时长及扰动窗口端点需为时间步长的整数倍")
        self.steps = round(c.duration / c.dt)
        self.time = np.arange(self.steps + 1) * c.dt
        _, start, stop, end = np.rint(grid).astype(int)
        self.window = np.zeros(self.steps + 1, dtype=bool)
        self.window[start:end + 1] = True
        self.pulse = np.zeros(self.steps, dtype=bool)
        self.pulse[start:stop] = True
        self.P0 = np.diag([c.sigma_position ** 2] * 2 + [c.sigma_speed ** 2] * 2)
        self.mm = self.make_model()
        self.bu = self.mm.B @ np.array([c.damping * c.speed, 0.0])

    def make_model(self):
        # 对常值输入和每步独立的常值加速度噪声做零阶保持精确离散化。
        c = self.cfg
        aug = np.zeros((6, 6))
        aug[:2, 2:4] = np.eye(2)
        aug[2:4, 2:4] = -c.damping * np.eye(2)
        aug[2:4, 4:] = np.eye(2)
        discrete = expm(aug * c.dt)
        F, B = discrete[:4, :4], discrete[:4, 4:]
        mm = MotionModel(F, np.eye(2, 4), c.sigma_acc ** 2 * B @ B.T,
                         c.sigma_gps ** 2 * np.eye(2))
        mm.B = B
        return mm

    def generate_case(self, case_id):
        """所有艇共同受到横向脉冲扰动。三种调度使用同一轨迹、先验和观测噪声。"""
        c = self.cfg
        seed = FORMAL_SEED + case_id
        rng = np.random.default_rng(seed)
        phase, offset = divmod(case_id, 6)
        sign = 1 if (phase + offset) % 2 == 0 else -1
        lanes = np.r_[np.roll([1, 4, 7], case_id % 3),
                      np.roll([0, 2, 3, 5, 6, 8], -(offset + phase) % 6)]
        real = np.zeros((len(self.time), 9, 4))
        real[0, :, 1] = (lanes - 4) * c.spacing
        real[0, :, 2] = c.speed
        initial = real[0] + rng.normal(size=(9, 4)) * np.sqrt(self.P0.diagonal())
        acc = rng.normal(0, c.sigma_acc, (self.steps, 9, 2))
        acc[self.pulse, :, 1] += sign * c.pulse_acc
        for k in range(self.steps):
            real[k + 1] = real[k] @ self.mm.F.T + self.bu + acc[k] @ self.mm.B.T

        gps = real[:, :3, :2] + rng.normal(0, c.sigma_gps, (len(self.time), 3, 2))
        rel = real[:, 3 + DST, :2] - real[:, SRC, :2]
        r = np.linalg.norm(rel, axis=-1)
        theta = np.arctan2(rel[..., 1], rel[..., 0])
        r += rng.normal(0, c.sigma_range, r.shape)
        theta += rng.normal(0, np.deg2rad(c.sigma_bearing_deg), theta.shape)
        return dict(seed=seed, sign=sign, S_real=real, initial=initial, gps=gps, r=r, theta=theta)

    def leader_tracks(self, initial, gps):
        """三个观测艇独立定位，共用同一条确定性的协方差序列。"""
        F, Q, R = self.mm.F, self.mm.Q, self.mm.R
        x = np.empty((len(self.time), 3, 4))
        P = np.empty((len(self.time), 4, 4))
        omega = np.empty_like(P)
        for k, z in enumerate(gps):
            xp = x[k - 1] @ F.T + self.bu if k else initial[:3]
            pp = F @ P[k - 1] @ F.T + Q if k else self.P0
            x[k], P[k], omega[k], _ = information_update(xp, pp, z, R)
        return x, P, omega

    def event_schedule(self, leader, a):
        """a 为原程序的诱导范数阈值，对应论文中二次型阈值 alpha = a**2。"""
        x, P, omega = leader
        F, Q = self.mm.F, self.mm.Q
        network = USVNetwork()
        sent = np.zeros((len(self.time), 3), dtype=bool)
        sent[0] = True  # 初始化下发也计入通信量
        x_ref = x[0].copy()
        P_ref = np.repeat(P[0, None], 3, axis=0)
        for k in range(1, len(self.time)):
            x_ref = x_ref @ F.T + self.bu
            P_ref = F @ P_ref @ F.T + Q
            omega_ref = inv(P_ref)
            for i in range(3):
                node = network.G.nodes[i]
                node.update(InfoMat=omega[k], S_est=x[k, i], InfoMat_bar=omega_ref[i],
                            InfoVec_bar=omega_ref[i] @ x_ref[i])
                network.state_estimation_trigger(i, a=a, b=self.cfg.beta)
                if node["C1"]:
                    sent[k, i] = True
                    x_ref[i], P_ref[i] = x[k, i], P[k]
        return sent

    def neighbor_tracks(self, initial, r, theta, leader):
        """每个观测艇对四个跟随艇独立递推。单向通信不反馈，因此各策略共享因果估计。"""
        x_leader, P_leader, _ = leader
        F, Q = self.mm.F, self.mm.Q
        # 方位角以全局 x 轴为基准。极坐标噪声经一阶线性化，加入观测艇自身定位协方差。
        unit = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
        tangent = np.stack((-unit[..., 1], unit[..., 0]), axis=-1)
        z = x_leader[:, SRC, :2] + r[..., None] * unit
        rays = np.stack((self.cfg.sigma_range * unit,
                         np.deg2rad(self.cfg.sigma_bearing_deg) * r[..., None] * tangent), axis=-1)
        R = rays @ rays.swapaxes(-1, -2) + P_leader[:, None, :2, :2]
        x = np.empty((len(self.time), len(SRC), 4))
        P = np.empty(x.shape + (4,))
        for k in range(len(self.time)):
            xp = x[k - 1] @ F.T + self.bu if k else initial[3 + DST]
            pp = F @ P[k - 1] @ F.T + Q if k else np.broadcast_to(self.P0, P[k].shape)
            x[k], P[k], _, _ = information_update(xp, pp, z[k], R[k])
        return x, P

    def replay(self, initial, neighbor, sent):
        """对每个时刻实际收到的邻艇估计，调用原加权融合。无消息时只做航位推算。"""
        x_link, P_link = neighbor
        deliveries = sent[:, SRC]
        F, Q = self.mm.F, self.mm.Q
        fused = np.empty((len(self.time), 6, 4))
        x = initial[3:].copy()
        P = np.repeat(self.P0[None], 6, axis=0)
        for k in range(len(self.time)):
            if k:
                x = x @ F.T + self.bu
                P = F @ P @ F.T + Q
            active = deliveries[k]
            if active.any():
                for j, edges in enumerate(IN_EDGES):
                    received = edges[active[edges]]
                    if received.size:
                        x[j], P[j], _ = fuse_state(x[j], P[j], list(x_link[k, received]),
                                                    list(P_link[k, received]))
            fused[k] = x
        return fused


    def run_case(self, case_id, alpha):
        """按各观测艇的 ET 发包次数构造等量周期对照，初始化下发也计费。"""
        case = self.generate_case(case_id)
        initial = case["initial"]
        leader = self.leader_tracks(initial, case["gps"])
        neighbor = self.neighbor_tracks(initial, case["r"], case["theta"], leader)
        et = self.event_schedule(leader, np.sqrt(alpha))
        periodic = uniform_schedule(et)
        np.testing.assert_array_equal(et.sum(axis=0), periodic.sum(axis=0))
        sent = np.stack([et, periodic, np.ones_like(et)])
        fused = np.stack([self.replay(initial, neighbor, schedule) for schedule in sent])
        if not np.isfinite(fused).all():
            raise FloatingPointError(f"种子 {case['seed']} 的融合状态存在非有限值")
        return case["S_real"], fused, sent, case["sign"]


def uniform_schedule(sent):
    """离线等量对照只使用各艇总发送次数。时域按次数等分，各段起点下发。"""
    uniform = np.zeros_like(sent)
    n = len(sent)
    for i, count in enumerate(sent.sum(axis=0)):
        if count < 1:
            raise ValueError("缺少初始化消息")
        uniform[np.arange(count) * n // count, i] = True
    return uniform


def summarize(exp, truth, fused, sent):
    """先按单次试验计算指标，再按完整种子配对重采样。时间轴第 0 步只计通信量。"""
    trials = len(truth)
    err2 = np.sum((fused[..., :2] - truth[:, None, :, 3:, :2]) ** 2, axis=-1)
    window = err2[:, :, exp.window]
    packets = sent[..., SRC].sum(axis=(2, 3))
    np.testing.assert_array_equal(packets[:, 0], packets[:, 1])
    metrics = dict(
        rate=packets / packets[:, 2:3],
        Bps=packets * PACKET_BYTES / exp.time[-1],
        rmse_m=np.sqrt(err2[:, :, 1:].mean(axis=(2, 3))),
        window_rmse_m=np.sqrt(window.mean(axis=(2, 3))),
        window_peak_m=np.sqrt(window.max(axis=(2, 3))),
    )
    draws = np.random.default_rng(571).integers(0, trials, size=(2000, trials))
    rows = []
    for i, method in enumerate((*METHODS, "ET - Periodic")):
        row = dict(method=method, n=trials)
        for name, values in metrics.items():
            y = values[:, i] if i < len(METHODS) else values[:, 0] - values[:, 1]
            lo, hi = np.percentile(y[draws].mean(axis=1), [2.5, 97.5])
            row.update({name: y.mean(), name + "_lo": lo, name + "_hi": hi})
        rows.append(row)
    return rows


def _run_seed(config, case_id, alpha):
    with threadpool_limits(limits=1, user_api="blas"):
        return USVExperiment(config).run_case(case_id, alpha)


def run_experiment(config=USVConfig(), output_dir=OUTPUT, workers=WORKERS, n_runs=N_RUNS, budget=BUDGET):
    """生成一个档位的共同扰动结果。调试时可指定 workers=1 顺序执行。"""
    if n_runs < 1 or workers < 1 or budget not in ALPHA:
        raise ValueError("试验次数和进程数应为正，budget 可取 10、25、50")
    alpha = ALPHA[budget]
    exp = USVExperiment(config)
    if workers == 1:
        results = [_run_seed(config, i, alpha) for i in range(n_runs)]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, n_runs)) as pool:
            results = list(pool.map(_run_seed, repeat(config), range(n_runs), repeat(alpha)))
    truth, fused, sent, sign = map(np.stack, zip(*results))
    rows = summarize(exp, truth, fused, sent)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # 数组首维均为试验号。S_real 按 L1–L3、F1–F6 排列。
    # S_fused[试验, 方法, 时刻, 跟随艇, 状态]，sent[试验, 方法, 时刻, 观测艇]。
    np.savez_compressed(output_dir / "usv_data.npz", time=exp.time, scenario="B-S",
                        seeds=np.arange(FORMAL_SEED, FORMAL_SEED + n_runs), sign=sign,
                        config=json.dumps(asdict(config)), budget=budget, alpha=alpha,
                        methods=METHODS, src=SRC, dst=DST, packet_bytes=PACKET_BYTES,
                        S_real=truth, S_fused=fused, sent=sent)
    with (output_dir / "usv_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows[:len(METHODS)]:
        print(f"{row['method']:8s}  RMSE = {row['rmse_m']:.5f} m, rate = {row['rate']:.2%}")
    return rows


if __name__ == "__main__":
    run_experiment()
