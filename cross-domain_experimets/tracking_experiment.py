"""实验 C。直接运行完成预实验和正式试验，不绘图。时间区间 [0,180)，共 900 次决策。

所有预实验、正式试验和策略共用原第 1 条真轨迹，固定航向、两次转弯和整段加速度扰动。
初始误差和雷达噪声随试验种子改变，首班站对按试验号均衡轮换。
tracking_data.npz 中公共量按 [种子, 时刻, ...] 排列。各方法的数据按 [种子, 方法, 时刻, ...]。
on、sent、C1 的末维是观测站，received 和 packet_bytes 的末维是有向链路 src→dst。
S_local 仅使用本站开机观测。S_fused 是输出航迹，不反馈给发送端。
payload 的 14 个元素是信息向量和信息矩阵上三角，按站保存一次，用 sent 取实际消息。
station、src、dst 及其他数组索引从 0 开始。位置、角度、时间的单位分别为 m、rad、s。
"""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from usv_experiment import information_update, fuse_state, PACKET_BYTES

OUTPUT = Path(__file__).resolve().parent / "Tracking_Results"
METHODS = ("T0", "T1", "T2", "T3")
SRC, DST = np.nonzero(~np.eye(6, dtype=bool))
PILOT_SEED, FORMAL_SEED = 50000, 60000
N_PILOT, N_RUNS, WORKERS = 12, 60, 6


@dataclass(frozen=True)
class TrackingConfig:
    dt: float = .2
    duration: float = 180.
    shift: float = 20.
    station_radius: float = 1000.
    speed: float = 10.
    turn_duration: float = 12.
    sigma_position: float = 10.
    sigma_velocity: float = 1.
    sigma_acc: float = .25
    sigma_range: float = 3.
    sigma_bearing_deg: float = .3
    beta: float = 10.
    target_rate: float = .25
    trajectory_seed: int = 60000  # 与试验号无关，复现原第 1 组真实轨迹


class TrackingExperiment:
    def __init__(self, config=TrackingConfig()):
        self.cfg = c = config
        self.steps = round(c.duration / c.dt)
        self.span = round(c.shift / c.dt)
        self.half_window = round(2 / c.dt)
        if not np.allclose(np.array([self.steps, self.span, self.half_window]) * c.dt,
                           [c.duration, c.shift, 2]) or self.steps != 9 * self.span:
            raise ValueError("需完整覆盖 9 个班次，换班及 2 s 分析窗口与采样时刻对齐")
        self.time = np.arange(self.steps) * c.dt
        self.switch = np.arange(1, 9) * self.span
        a = np.arange(6) * np.pi / 3
        self.station = c.station_radius * np.c_[np.cos(a), np.sin(a)]
        self.F = np.eye(4)
        self.F[:2, 2:] = np.eye(2) * c.dt
        self.B = np.vstack((np.eye(2) * c.dt**2 / 2, np.eye(2) * c.dt))
        self.Q = c.sigma_acc**2 * self.B @ self.B.T
        self.P0 = np.diag([c.sigma_position**2]*2 + [c.sigma_velocity**2]*2)
        self.truth, self.turn_start, self.turn_sign, self.heading, self.acc = self.fixed_trajectory()
        self.truth.setflags(write=False)

    def _motion_draws(self, rng):
        """按旧实验的顺序读取运动参数，保留后续传感器噪声的随机数序列。"""
        side = rng.choice([-1, 1])
        start = np.array([45., 108.]) + rng.uniform(-12., 12., size=2)
        phi = rng.uniform(-np.pi, np.pi)
        noise = rng.normal(0, self.cfg.sigma_acc, (self.steps-1, 2))
        return side, start, phi, noise

    def fixed_trajectory(self):
        """固定的真值仅用于生成观测和事后评分。滤波器仍采用匀速预测。"""
        c = self.cfg
        side, start, phi, noise = self._motion_draws(np.random.default_rng(c.trajectory_seed))
        phase = np.clip((self.time[:, None] - start) / c.turn_duration, 0, 1).sum(axis=1)
        angle = phi + side * phase * np.pi / 2
        v = c.speed * np.c_[np.cos(angle), np.sin(angle)]
        acc = np.diff(v, axis=0) / c.dt + noise
        rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        truth = np.empty((self.steps, 4))
        truth[0] = np.r_[rot @ [-135., -315. * side], v[0]]
        for k in range(1, self.steps):
            truth[k] = self.F @ truth[k-1] + self.B @ acc[k-1]
        return truth, start, side, phi, acc

    def generate_case(self, case_id, pilot=False):
        """每个种子只改变初始估计和观测噪声。不同策略使用同一批带噪观测。"""
        c, truth = self.cfg, self.truth
        seed = (PILOT_SEED if pilot else FORMAL_SEED) + case_id
        rng = np.random.default_rng(seed)
        # 跳过原版为随机轨迹消耗的抽样。丢弃返回值，仅使新旧试验的后续噪声逐种子配对。
        self._motion_draws(rng)
        initial = truth[0] + rng.normal(size=(6, 4)) * np.sqrt(self.P0.diagonal())
        d = truth[:, None, :2] - self.station
        r = np.linalg.norm(d, axis=2) + rng.normal(0, c.sigma_range, d.shape[:2])
        sd = np.deg2rad(c.sigma_bearing_deg)
        theta = np.arctan2(d[..., 1], d[..., 0]) + rng.normal(0, sd, r.shape)
        # 预生成潜在观测，让所有方法在相同开机时刻共享噪声。更新时用 on 筛选。
        u = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
        z = self.station + r[..., None] * u
        tangent = np.stack([-u[..., 1], u[..., 0]], axis=-1)
        J = np.stack([c.sigma_range * u, sd * r[..., None] * tangent], axis=-1)
        R = J @ J.swapaxes(-2, -1)
        pairs = np.arange(6) % 3
        fixed = np.broadcast_to(pairs == case_id % 3, r.shape)
        rotation = pairs == (case_id + np.arange(self.steps)[:, None] // self.span) % 3
        on = np.stack([np.ones_like(fixed), fixed, rotation, rotation])
        return dict(seed=seed, S_real=truth, initial=initial, turn_start=self.turn_start, turn_sign=self.turn_sign,
                    potential_obs=np.stack([r, theta], axis=-1), z=z, R=R, on=on)

    def correct(self, x, P, case, k, active):
        """关机站只保留预测。这里 in-place 更新的是当前时刻有效观测站。"""
        x[active], P[active], _, _ = information_update(
            x[active], P[active], case["z"][k, active], case["R"][k, active])

    def local_tracks(self, case, on):
        # 不允许发回已融合过的其他站信息。重新开机时延续上一时刻的外推状态。
        x = np.empty((self.steps, 6, 4))
        P = np.empty(x.shape + (4,))
        x[0], P[0] = case["initial"], self.P0
        for k in range(self.steps):
            if k:
                x[k] = x[k-1] @ self.F.T
                P[k] = self.F @ P[k-1] @ self.F.T + self.Q
            self.correct(x[k], P[k], case, k, on[k])
        omega = np.linalg.inv(P)
        q = (omega @ x[..., None])[..., 0]
        i, j = np.triu_indices(4)
        payload = np.concatenate([q, omega[..., i, j]], axis=-1)
        return x, P, omega, payload

    def trigger(self, tracks, on, alphas):
        """对各候选二次型阈值同时回放。参考状态只在本站发送成功时重置。"""
        x, P, omega, _ = tracks
        bound = 1 + self.cfg.beta
        alphas = np.atleast_1d(alphas)
        sent = np.zeros((len(alphas), self.steps, 6), bool)
        seen = np.zeros(6, bool)
        xr = np.repeat(x[0:1], len(alphas), axis=0)
        pr = np.repeat(P[0:1], len(alphas), axis=0)
        for k, active in enumerate(on):
            if k:
                xr = xr @ self.F.T
                pr = self.F @ pr @ self.F.T + self.Q
            idx = np.flatnonzero(active)
            dx = x[k, idx] - xr[:, idx]
            d2 = np.einsum("bei,eij,bej->be", dx, omega[k, idx], dx)
            # 两项信息矩阵不等式对正定矩阵取逆，等价为协方差上下界。
            upper = np.linalg.eigvalsh(bound * P[k, idx] - pr[:, idx])[..., 0]
            lower = np.linalg.eigvalsh(bound * pr[:, idx] - P[k, idx])[..., 0]
            fire = (~seen[idx]) | (d2 > alphas[:, None]) | (upper < 0) | (lower < 0)
            sent[:, k, idx] = fire
            batch, local = np.nonzero(fire)
            station = idx[local]
            xr[batch, station] = x[k, station]
            pr[batch, station] = P[k, station]
            seen[idx] = True
        return sent

    def replay(self, case, on, sent, tracks):
        """每步先用自身观测校正，再融合其他站当步交付的独立本地航迹。"""
        local_x, local_p = tracks[:2]
        x = case["initial"].copy()
        P = np.repeat(self.P0[None], 6, axis=0)
        fused = np.empty_like(local_x)
        var = np.empty_like(fused)
        for k in range(self.steps):
            if k:
                x = x @ self.F.T
                P = self.F @ P @ self.F.T + self.Q
            self.correct(x, P, case, k, on[k])
            senders = np.flatnonzero(sent[k])
            if senders.size:
                for j in range(6):
                    others = senders[senders != j]
                    if others.size:
                        x[j], P[j], _ = fuse_state(x[j], P[j], list(local_x[k, others]), list(local_p[k, others]))
            fused[k], var[k] = x, P.diagonal(axis1=1, axis2=2)
        return fused, var

    def run_case(self, case_id, alpha):
        case = self.generate_case(case_id)
        on = case["on"]
        sent = on.copy()
        outputs, variances, local, packets = [], [], [], []
        for m in range(4):
            if m < 3:
                tracks = self.local_tracks(case, on[m])
            else:
                # T2 与 T3 的本地航迹、开机时间和观测完全一致。
                sent[m] = self.trigger(tracks, on[m], [alpha])[0]
            out, var = self.replay(case, on[m], sent[m], tracks)
            outputs.append(out)
            variances.append(var.astype(np.float32))
            local.append(tracks[0])
            packets.append(np.where(sent[m, ..., None], tracks[3], 0).astype(np.float32))

        received = sent[:, :, SRC]
        handoff = np.empty((4, len(self.switch)))
        latency = np.full((4, len(self.switch), 6), np.nan)
        entering = np.zeros_like(latency, dtype=bool)
        fused = np.stack(outputs)
        err2 = np.sum((fused[..., :2] - case["S_real"][None, :, None, :2])**2, axis=-1)
        error = np.sqrt(err2.mean(axis=2))
        w = self.half_window
        for h, k in enumerate(self.switch):
            handoff[:, h] = error[:, k:k+w].max(1) - error[:, k-w:k].mean(1)
            entering[:, h] = on[:, k] & ~on[:, k-1]
            for m, j in zip(*np.nonzero(entering[:, h])):
                steps = np.flatnonzero(sent[m, k:k+self.span, j])
                if steps.size:
                    latency[m, h, j] = steps[0] * self.cfg.dt
        if not np.isfinite(fused).all() or np.any(sent & ~on):
            raise ValueError("非有限估计或关机站发包")
        np.testing.assert_array_equal(on[2], on[3])
        np.testing.assert_array_equal(on[2].sum(axis=0), np.full(6, 3 * self.span))
        np.testing.assert_array_equal(sent[1].sum(1), sent[2].sum(1))
        for j in range(6):
            if not sent[3, np.flatnonzero(on[3, :, j])[0], j]:
                raise AssertionError("首次开机漏报")
        return dict(seed=case["seed"], S_real=case["S_real"], initial=case["initial"],
                    turn_start=case["turn_start"], turn_sign=case["turn_sign"],
                    potential_obs=case["potential_obs"], on=on, S_local=np.stack(local),
                    S_fused=fused, P_fused_diag=np.stack(variances), payload=np.stack(packets),
                    C1=sent[3], sent=sent, received=received, packet_bytes=received.astype(np.uint8)*PACKET_BYTES,
                    error_m=error, handoff_jump_m=handoff, entering=entering, first_delay_s=latency)


def _pilot(config, case_id, grid):
    with threadpool_limits(limits=1, user_api="blas"):
        exp = TrackingExperiment(config)
        case = exp.generate_case(case_id, pilot=True)
        on = case["on"][3]
        schedules = exp.trigger(exp.local_tracks(case, on), on, grid)
        return schedules.sum(axis=(1, 2)) / on.sum(), case["S_real"]


def _formal(config, case_id, alpha):
    with threadpool_limits(limits=1, user_api="blas"):
        return TrackingExperiment(config).run_case(case_id, alpha)


def metrics(data):
    """按种子和方法计算，交接前后均取 2 s。未发送的班次通过 entering 单列。"""
    cfg = json.loads(data["config"].item())
    active, sent = data["on"], data["sent"]
    missing = data["entering"] & np.isnan(data["first_delay_s"])
    hours = active.sum(axis=2) * cfg["dt"]
    return dict(rmse_m=np.sqrt(np.mean(data["error_m"]**2, axis=2)),
                handoff_jump_m=data["handoff_jump_m"].mean(axis=2),
                peak_m=data["error_m"].max(axis=2),
                duty=active.mean(axis=(2, 3)), max_station_on_s=hours.max(axis=2),
                send_rate=sent.sum((2, 3)) / active.sum((2, 3)),
                Bps=data["packet_bytes"].sum((2, 3)) / cfg["duration"],
                missed_activations=missing.sum((2, 3)))


def summarize(data):
    values = metrics(data)
    trials = len(data["seed"])
    draws = np.random.default_rng(573).integers(0, trials, (2000, trials))
    rows = []
    for i, j in [(0,None), (1,None), (2,None), (3,None), (1,0), (2,1), (3,2)]:
        row = dict(method=METHODS[i] if j is None else f"{METHODS[i]} - {METHODS[j]}", n=trials)
        for name, v in values.items():
            y = v[:, i] if j is None else v[:, i] - v[:, j]
            lo, hi = np.percentile(y[draws].mean(axis=1), [2.5, 97.5])
            row.update({name: y.mean(), name+"_lo": lo, name+"_hi": hi})
        rows.append(row)
    return rows


def run_experiment(config=TrackingConfig(), output_dir=OUTPUT, workers=WORKERS, n_runs=N_RUNS):
    """先用 12 个独立种子只根据开机时发送率选阈值，再用正式种子冻结运行。"""
    exp = TrackingExperiment(config)
    grid = np.geomspace(.05, 6.4, 36)**2
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pilot = list(pool.map(_pilot, [config]*N_PILOT, range(N_PILOT), [grid]*N_PILOT))
        for _, trajectory in pilot:
            np.testing.assert_array_equal(trajectory, exp.truth)
        rates = np.array([pair[0] for pair in pilot])
        j = np.argmin(abs(rates.mean(axis=0) - config.target_rate))
        alpha = grid[j]
        print(f"Tracking pilot: alpha={alpha:.6g}, rate={rates[:, j].mean():.2%}", flush=True)
        if abs(rates[:, j].mean() - config.target_rate) > .04:
            raise ValueError("预实验未覆盖目标发送率")
        cases = []
        for result in pool.map(_formal, [config]*n_runs, range(n_runs), [alpha]*n_runs):
            np.testing.assert_array_equal(result["S_real"], exp.truth)
            cases.append(result)
            if len(cases) % 10 == 0:
                print(f"Tracking {len(cases)}/{n_runs}", flush=True)

    data = {key: np.stack([c[key] for c in cases]) for key in cases[0]}
    data.update(config=np.array(json.dumps(asdict(config))), methods=METHODS, time=exp.time,
                station=exp.station, src=SRC, dst=DST, alpha=alpha, switch_index=exp.switch,
                switch_time=exp.time[exp.switch], pilot_seed=PILOT_SEED+np.arange(N_PILOT),
                pilot_grid=grid, pilot_rates=rates,
                pilot_max_radius_m=np.full(N_PILOT, np.linalg.norm(exp.truth[:, :2], axis=1).max()),
                trajectory_seed=config.trajectory_seed, initial_heading=exp.heading,
                target_acceleration=exp.acc)
    rows = summarize(data)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "tracking_data.npz", **data)
    with (output_dir / "tracking_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows[:4]:
        print(f"{row['method']}: RMSE={row['rmse_m']:.3f} m, traffic={row['Bps']:.1f} B/s")
    return rows


if __name__ == "__main__":
    run_experiment()
