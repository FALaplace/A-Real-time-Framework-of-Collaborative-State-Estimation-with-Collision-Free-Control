"""实验 A。只运行仓储机器人闭环仿真，保存轨迹与统计量，不绘图。

warehouse_data.npz 以 [种子, 方法, 时刻, ...] 为主轴。S_real、S_fused 末两维为 6 台机器人和
[x,y,vx,vy]。state_sent、safe_sent、C1、C2、packet_bytes 的末维为 12 条 src→dst 链路。
payload 保存已发送的信息向量及信息矩阵上三角。safe_mask 按 6 台机器人和托盘的固定编号
标记快照内容，配合 camera_xy、radii 和 src 可还原安全消息。safe_sent=True 且 mask 全空
表示清空。cache_mask 和 cache_xy 记录控制器实际使用的融合安全集。所有数组编号从 0 开始，
缺失事件的时刻下标为 -1，未收到报告的时延为 NaN。单位为 m、s。
"""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from usv_experiment import SRC, DST, IN_EDGES, information_update, fuse_state

OUTPUT = Path(__file__).resolve().parent / "Warehouse_Results"
METHODS = ("A1", "A2", "A3")
PILOT_SEED, FORMAL_SEED = 30000, 40000
N_PILOT, N_RUNS, WORKERS = 12, 60, 6
PAIR_I, PAIR_J = np.triu_indices(6, k=1)


@dataclass(frozen=True)
class WarehouseConfig:
    duration: float = 45.
    dt: float = .1
    speed: float = 1.
    max_acc: float = .8
    robot_radius: float = .35
    pallet_radius: float = .55
    margin: float = .2
    sense_range: float = 5.
    gamma: float = .20
    beta: float = 10.
    target_rate: float = .25
    sigma_position: float = .10
    sigma_velocity: float = .05
    sigma_acc: float = .03
    sigma_camera: float = .04
    goal_radius: float = .30
    hold: float = 1.
    attraction: float = 1.35
    damping: float = 1.35
    repulsion: float = 8.
    stretch_p: float = 1.0
    stretch_v: float = 1.0


def limit(v, bound):
    return v * np.minimum(1., bound / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12))


def dapf(states, goal, xy, present, radii, cfg):
    """原 APF.dynamic_rep_field 的平面解析负梯度。每一步按当前接近角固定旋转和伸缩系数。"""
    pos, vel = states[:, :2], states[:, 2:]
    attraction = cfg.attraction * limit(goal - pos, 1.)
    delta = pos[:, None, :] - xy
    dist = np.linalg.norm(delta, axis=-1)
    row, col = np.nonzero(present & (dist <= 4*radii))
    d = delta[row, col]
    rho = radii[col]
    length = np.maximum(dist[row, col], 1e-12)
    speed = np.linalg.norm(vel[row], axis=1)
    direction = -vel[row] / np.maximum(speed[:, None], 1e-12)
    along = (d * direction).sum(axis=1)
    cosine = np.clip(along / length, -1., 1.)
    gamma = np.arcsin(np.minimum(1., rho / length))
    sigma = np.arccos(cosine)
    forward = (speed > 1e-6) & (sigma <= gamma)
    receding = (speed > 1e-6) & (cosine <= 0)
    weight = np.where(forward, np.sin(gamma - sigma) / np.sin(gamma), 0.)
    lp = np.where(receding, 2., rho / (rho + cfg.stretch_p * weight / length))
    lv = np.where(receding, 2., rho / (rho + cfg.stretch_v * speed * cosine * weight))
    # 两个方向的伸缩高斯斥力，避免三维差分梯度对零速度及近距离的数值问题。
    radial = d * lp[:, None]**2
    parallel = d + ((lv**2 - 1.) * along)[:, None] * direction
    force = np.zeros_like(d)
    for axis in (radial, parallel):
        factor = np.exp(-(axis*d).sum(1)/(2*rho**2)) / (2*np.sqrt(2*np.pi*rho)*rho**2)
        force += factor[:, None] * axis
    force *= cfg.repulsion
    repulsion = np.zeros_like(pos)
    np.add.at(repulsion, row, force)
    pallet = np.zeros_like(pos)
    is_pallet = col == 6
    pallet[row[is_pallet]] = force[is_pallet]
    command = limit(attraction + repulsion - cfg.damping*vel, cfg.max_acc)
    # 在估计速度上限制下一步指令。真实执行机构另行施加速度、加速度的物理限制。
    next_vel = limit(vel + cfg.dt*command, cfg.speed)
    return limit((next_vel - vel)/cfg.dt, cfg.max_acc), pallet


def state_test(delta, P, precision, reference_P, beta):
    """返回 C1 的二次型及协方差越界标志，等价于原信息矩阵双侧约束。"""
    bound = 1. + beta
    d2 = np.einsum("...i,ij,...j->...", delta, precision, delta)
    large = np.linalg.eigvalsh(bound*P - reference_P)[..., 0] < 0
    small = np.linalg.eigvalsh(bound*reference_P - P)[..., 0] < 0
    return d2, large | small


def safety_test(xy, mask, old_xy, old_mask, radii, gamma):
    """原安全集的有向最大最小距离，补充集合缩小及清空时的更新。"""
    changed = mask.sum(1) != old_mask.sum(1)
    eligible = np.flatnonzero(~changed & mask.any(axis=1))
    if eligible.size:
        distance = np.abs(xy[eligible, :, None] - old_xy[eligible, None, :]).max(axis=-1)
        distance += np.abs(radii[:, None] - radii)
        nearest = np.where(old_mask[eligible, None, :], distance, np.inf).min(axis=2)
        changed[eligible] = (mask[eligible] & (nearest >= gamma)).any(axis=1)
    return changed


def policy(method, c1, c2):
    if method == "A1":
        return c1, c1
    if method == "A2":
        return c1 | c2, c1 | c2
    if method == "A3":
        return c1, c2
    raise ValueError(method)


def first(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0]) if idx.size else -1


def safety_metrics(real, pallet, appearance, radii, dt):
    """对分段常加速度轨迹求真实最小余量。仅对可能改写区间最小值的位置求根。"""
    pos, vel = real[..., :2], real[..., 2:]
    d = np.concatenate((pos[:, PAIR_I]-pos[:, PAIR_J], pos - pallet), axis=1)
    v = np.concatenate((vel[:, PAIR_I]-vel[:, PAIR_J], vel), axis=1)
    safe = np.r_[np.full(len(PAIR_I), radii[0]), np.full(6, radii[-1])]
    gap = np.linalg.norm(d, axis=2) - safe
    gap[:appearance, len(PAIR_I):] = np.inf
    step_min = gap.min(axis=1)
    # 弦到原点的最近距离减去曲线与弦的最大偏差，给出区间内距离下界。
    chord = np.diff(d, axis=0)
    acc = np.diff(v, axis=0)/dt
    fraction = np.clip(-(d[:-1]*chord).sum(2)/np.maximum((chord**2).sum(2), 1e-30), 0, 1)
    lower = np.linalg.norm(d[:-1]+fraction[..., None]*chord, axis=2) - safe
    lower -= np.linalg.norm(acc, axis=2)*dt**2/8
    lower[:appearance, len(PAIR_I):] = np.inf
    # 对每个时间步都检查两端之间的极小值，结果按右端点记录。
    interval = np.minimum(step_min[:-1], step_min[1:])
    possible = (lower < interval[:, None]) & (np.abs(lower-interval[:, None]) > 1e-12)
    for k, j in zip(*np.nonzero(possible)):
        p, w, a = d[k, j], v[k, j], acc[k, j]
        # 距离平方的导数为三次多项式。单调区间用端点即可。
        deriv0 = p @ w
        deriv1 = d[k+1, j] @ v[k+1, j]
        if deriv0 * deriv1 > 0 and abs(deriv0) > dt*((np.linalg.norm(w)+dt*np.linalg.norm(a))**2
                + (np.linalg.norm(p)+dt*np.linalg.norm(w)+.5*dt**2*np.linalg.norm(a))*np.linalg.norm(a)):
            continue
        for root in np.roots([.5*(a@a), 1.5*(w@a), w@w + p@a, deriv0]):
            if abs(root.imag) < 1e-9 and 0 < root.real < dt:
                h = root.real
                interval[k] = min(interval[k], np.linalg.norm(p + h*w + .5*h*h*a)-safe[j])
    return step_min, interval


class WarehouseExperiment:
    def __init__(self, config=WarehouseConfig()):
        self.cfg = c = config
        self.steps = round(c.duration/c.dt)
        self.time = np.arange(self.steps+1)*c.dt
        self.F = np.eye(4)
        self.F[:2, 2:] = np.eye(2)*c.dt
        self.B = np.vstack([np.eye(2)*c.dt**2/2, np.eye(2)*c.dt])
        self.Q = c.sigma_acc**2 * self.B @ self.B.T
        self.P0 = np.diag([c.sigma_position**2]*2 + [c.sigma_velocity**2]*2)
        self.R = c.sigma_camera**2 * np.eye(2)
        self.radii = np.r_[np.full(6, 2*c.robot_radius+c.margin),
                           c.robot_radius+c.pallet_radius+c.margin]
        # 各条链路的摄像测量噪声和初始协方差一致，Riccati 递推可共用。
        self.P = np.empty((len(self.time), 4, 4))
        self.gain = np.empty((len(self.time), 4, 2))
        for k in range(len(self.time)):
            pp = self.F @ self.P[k-1] @ self.F.T+self.Q if k else self.P0
            self.gain[k] = pp[:, :2] @ np.linalg.inv(pp[:2, :2]+self.R)
            _, self.P[k], _, _ = information_update(np.zeros(4), pp, np.zeros(2), self.R)
        self.precision = np.linalg.inv(self.P)

    def generate_case(self, case_id, pilot=False):
        c = self.cfg
        seed = (PILOT_SEED if pilot else FORMAL_SEED) + case_id
        rng = np.random.default_rng(seed)
        phase, target = divmod(case_id, 6)
        lanes = np.roll(np.arange(6), -(target+phase) % 6)
        y = 2.5 + 3*lanes
        start = np.c_[np.full(6, 2.), y, np.zeros((6, 2))]
        goal = np.c_[np.full(6, 28.), y]
        initial = start + rng.normal(size=(6, 4))*np.sqrt(self.P0.diagonal())
        pallet = np.array([15., y[target]+.25])
        appearance = rng.integers(round(6/c.dt), round(8/c.dt)+1)
        return dict(seed=seed, target=target, start=start, goal=goal, initial=initial,
                    pallet=pallet, appearance=appearance,
                    noise=rng.normal(0, c.sigma_camera, (len(self.time), 3, 7, 2)),
                    accel_noise=rng.normal(0, c.sigma_acc, (self.steps, 6, 2)))

    def run(self, case, method, alpha, no_pallet=False):
        """每一步按观测、触发、交付、融合、限幅控制和真实运动的顺序执行。"""
        c, n, E = self.cfg, len(self.time), len(SRC)
        goal, pallet = case["goal"], case["pallet"]
        target = case["target"]
        appearance = n if no_pallet else case["appearance"]
        log = dict(S_real=np.empty((n,6,4)), S_fused=np.empty((n,6,4)),
                   S_camera=np.empty((n,E,4)), innovation=np.empty((n,E,4)),
                   camera_xy=np.empty((n,3,7,2)), safe_mask=np.zeros((n,E,7), bool),
                   cache_mask=np.zeros((n,6,7), bool), cache_xy=np.zeros((n,6,7,2)),
                   C1=np.zeros((n,E), bool), C2=np.zeros((n,E), bool),
                   state_sent=np.zeros((n,E), bool), safe_sent=np.zeros((n,E), bool),
                   control=np.empty((self.steps,6,2)), applied=np.empty((self.steps,6,2)),
                   pallet_force=np.empty((n,6,2)), P_fused_diag=np.empty((n,6,4), np.float32))
        log["S_real"][0] = case["start"]
        cam = case["initial"][DST].copy()
        x = case["initial"].copy()
        p = np.repeat(self.P0[None], 6, 0)
        delta = np.zeros_like(cam)
        pref = np.repeat(self.P0[None], E, 0)
        old_mask = np.zeros((E,7), bool)
        old_xy = np.zeros((E,7,2))
        for k in range(n):
            real = log["S_real"][k]
            z = np.vstack([real[:, :2], pallet]) + case["noise"][k]
            if k < appearance:
                z[:, 6] = np.nan
            log["camera_xy"][k] = z
            obs = z[SRC, DST]
            # 相机用本链路缓存和自己的估计预测机器人控制，不获得跟随者真值或控制反馈。
            innovation = (obs-cam[:, :2]) @ self.gain[k].T
            cam += innovation
            log["innovation"][k] = innovation
            log["S_camera"][k] = cam
            # 相机预测和上次发送参考使用同一模型输入，二者之差只需传播 F 和校正量。
            delta += innovation
            d2, cov = state_test(delta, self.P[k], self.precision[k], pref, c.beta)
            c1 = (d2 > alpha) | cov | (k == 0)
            obj = z[SRC]
            mask = np.linalg.norm(obj - obs[:, None], axis=2) <= c.sense_range
            mask[np.arange(E), DST] = False
            # 避免未出现的托盘 NaN 进入安全集及控制器。
            obj = np.where(mask[..., None], obj, 0.)
            c2 = safety_test(obj, mask, old_xy, old_mask, self.radii, c.gamma)
            tx, safe = policy(method, c1, c2)
            log["C1"][k], log["C2"][k] = c1, c2
            log["safe_mask"][k], log["state_sent"][k], log["safe_sent"][k] = mask, tx, safe
            delta[tx], pref[tx] = 0., self.P[k]
            old_mask[safe], old_xy[safe] = mask[safe], obj[safe]
            # 7 位对象掩码放在 8 B 元数据中。标定相机使用一致目标编号，按编号平均同一目标。
            multiplicity = np.zeros((6,7), int)
            centers = np.zeros((6,7,2))
            np.add.at(multiplicity, DST, old_mask)
            np.add.at(centers, DST, old_xy)
            centers /= np.maximum(multiplicity[..., None], 1)
            log["cache_mask"][k], log["cache_xy"][k] = multiplicity > 0, centers
            for j, edges in enumerate(IN_EDGES):
                got = edges[tx[edges]]
                if got.size:
                    x[j], p[j], _ = fuse_state(x[j], p[j], list(cam[got]), [self.P[k]]*len(got))
            log["S_fused"][k] = x
            log["P_fused_diag"][k] = p.diagonal(axis1=1, axis2=2)
            # 前六行为机器人，后十二行为各相机的本地控制预测。
            command, force = dapf(np.vstack((x, cam)), np.vstack((goal, goal[DST])),
                                  np.vstack((centers, old_xy)), np.vstack((multiplicity>0, old_mask)),
                                  self.radii, c)
            log["pallet_force"][k] = force[:6]
            if k == self.steps:
                break
            u = command[:6]
            log["control"][k] = u
            acceleration = limit(u + case["accel_noise"][k], c.max_acc)
            vel = limit(real[:, 2:] + c.dt*acceleration, c.speed)
            applied = (vel-real[:, 2:])/c.dt
            log["applied"][k] = applied
            log["S_real"][k+1] = real @ self.F.T + applied @ self.B.T
            x = x @ self.F.T + u @ self.B.T
            p = self.F @ p @ self.F.T + self.Q
            cam = cam @ self.F.T + command[6:] @ self.B.T
            delta = delta @ self.F.T
            pref = self.F @ pref @ self.F.T + self.Q

        if not np.isfinite(log["S_fused"]).all():
            raise FloatingPointError("非有限状态估计")
        tx, safe = log["state_sent"], log["safe_sent"]
        payload = np.zeros((n,E,14), np.float32)
        k, edge = np.nonzero(tx)
        omega = self.precision[k]
        i, j = np.triu_indices(4)
        payload[k,edge,:4] = (omega @ log["S_camera"][k,edge,:,None])[...,0]
        payload[k,edge,4:] = omega[:, i, j]
        log["payload"] = payload
        log["packet_bytes"] = (8*(tx|safe) + 56*tx + 12*safe*log["safe_mask"].sum(axis=2)).astype(np.uint8)
        # 可靠链路，state_sent 与 safe_sent 同时也是接收掩码。
        log["clearance_m"], log["interval_min_m"] = safety_metrics(
            log["S_real"], pallet, appearance, self.radii, c.dt)
        distances = np.linalg.norm(log["S_real"][:, :, :2] - goal, axis=2)
        steady = np.lib.stride_tricks.sliding_window_view(distances <= c.goal_radius,
                                                          round(c.hold/c.dt)+1, axis=0).all(axis=-1)
        log["arrival_index"] = np.array([first(col) for col in steady.T])
        hazard = log["safe_mask"][:, IN_EDGES[target], 6]
        scan = first(hazard.any(1))
        arrival = first((hazard & safe[:, IN_EDGES[target]]).any(1))
        log["detect_index"] = scan
        log["report_index"] = arrival
        log["avoid_index"] = first(np.linalg.norm(log["pallet_force"][:,target], axis=1)>1e-9)
        violation = first(log["interval_min_m"]<0)
        passed = first(log["S_real"][:,target,0] >= pallet[0])
        limit_index = min(violation+1 if violation>=0 else n, passed if passed>=0 else n, n)
        log["missed"] = scan >= 0 and (arrival < 0 or arrival >= limit_index)
        return log

    def calibration_rates(self, innovations, grid):
        """在无托盘预实验的同一组相机校正量上回放候选阈值，仅统计发送率。"""
        delta = np.zeros((len(grid), len(SRC), 4))
        pref = np.broadcast_to(self.P[0], delta.shape+(4,)).copy()
        counts = np.full(len(grid), len(SRC))
        for k in range(1, len(self.time)):
            delta = delta @ self.F.T + innovations[k]
            pref = self.F @ pref @ self.F.T + self.Q
            d2, cov = state_test(delta, self.P[k], self.precision[k], pref, self.cfg.beta)
            hit = (d2 > grid[:, None]) | cov
            delta[hit], pref[hit] = 0., self.P[k]
            counts += hit.sum(axis=1)
        return counts / (len(self.time)*len(SRC))


def _pilot(config, case_id, grid):
    with threadpool_limits(limits=1, user_api="blas"):
        exp = WarehouseExperiment(config)
        case = exp.generate_case(case_id, pilot=True)
        no = exp.run(case, "A3", 1., no_pallet=True)
        rates = exp.calibration_rates(no["innovation"], grid)
        return rates, no["interval_min_m"].min(), no["arrival_index"].max(), (no["arrival_index"]>=0).all()


def _check(config, case_id, alpha):
    with threadpool_limits(limits=1, user_api="blas"):
        exp = WarehouseExperiment(config)
        case = exp.generate_case(case_id, pilot=True)
        no = exp.run(case, "A3", alpha, no_pallet=True)
        pilot = exp.run(case, "A3", alpha)
        return dict(clearance_m=pilot["interval_min_m"].min(),
                    success=(pilot["arrival_index"]>=0).all() and pilot["interval_min_m"].min()>=0,
                    state_rate=pilot["state_sent"].mean(), safe_rate=pilot["safe_sent"].mean(),
                    visible=pilot["detect_index"]>=0, no_pallet_min_m=no["interval_min_m"].min(),
                    no_pallet_success=(no["arrival_index"]>=0).all() and no["interval_min_m"].min()>=0,
                    no_pallet_rate=no["state_sent"].mean())


def pilot_run(config, pool):
    grid = np.geomspace(.1, 3.2, 26)**2
    pilot = list(pool.map(_pilot, [config]*N_PILOT, range(N_PILOT), [grid]*N_PILOT))
    rates = np.array([r[0] for r in pilot])
    alpha = grid[np.argmin(abs(rates.mean(0)-config.target_rate))]
    cases = list(pool.map(_check, [config]*N_PILOT, range(N_PILOT), [alpha]*N_PILOT))
    print("Warehouse pilot alpha",alpha,flush=True)
    stats = {"pilot_"+k: np.array([c[k] for c in cases]) for k in cases[0]}
    for k,v in stats.items():
        print(k, v.min(), v.mean(), v.max(), flush=True)
    return alpha, dict(pilot_seed=PILOT_SEED+np.arange(N_PILOT), pilot_grid=grid, pilot_rates=rates, **stats)


def _formal(config, case_id, alpha):
    with threadpool_limits(limits=1, user_api="blas"):
        exp = WarehouseExperiment(config)
        case = exp.generate_case(case_id)
        logs = [exp.run(case, method, alpha) for method in METHODS]
        record = {key: np.stack([log[key] for log in logs]) for key in logs[0] if key != "innovation"}
        for key in ("seed", "target", "appearance", "pallet", "goal", "initial", "accel_noise"):
            record[key] = case[key]
        tx, safe = record["state_sent"], record["safe_sent"]
        np.testing.assert_array_equal(tx[0], safe[0])
        np.testing.assert_array_equal(tx[1], safe[1])
        np.testing.assert_array_equal(tx[2], record["C1"][2])
        np.testing.assert_array_equal(safe[2], record["C2"][2])
        return record


def metrics(data):
    """保留漏报、超时、安全违规三个独立判据，单次试验按整个机器人群评分。"""
    c = json.loads(data["config"].item())
    dt = c["dt"]
    real, fused = data["S_real"], data["S_fused"]
    err = fused[:, :, 1:, :, :2] - real[:, :, 1:, :, :2]
    gap = data["interval_min_m"].min(axis=2)
    wall = np.min(np.minimum(real[..., :2], [30.,20.] - real[..., :2]), axis=(2,3,4))-c["robot_radius"]
    arrival = data["arrival_index"]
    timeout = (arrival < 0).any(axis=2)
    detect, report = data["detect_index"], data["report_index"]
    valid = (detect >= 0) & ~data["missed"] & (report >= detect)
    c1, c2 = data["C1"], data["C2"]
    # 把“仅需安全消息”限定为首次纳入托盘的链路，避免其他链路的状态包掩盖该事件。
    safety_only = np.zeros_like(valid)
    mask = data["safe_mask"]
    for i, target in enumerate(data["target"]):
        for m, k in enumerate(detect[i]):
            if k >= 0:
                edges = IN_EDGES[target]
                seeing = edges[mask[i, m, k, edges, 6]]
                safety_only[i,m] = not c1[i,m,k,seeing].any()
    state, safe = data["state_sent"], data["safe_sent"]
    header = 8*(state | safe).sum(axis=(2,3))
    state_bytes = 56*state.sum(axis=(2,3))
    safe_bytes = 12*(safe*mask.sum(axis=-1)).sum(axis=(2,3))
    total = data["packet_bytes"].sum(axis=(2,3))
    np.testing.assert_array_equal(total, header + state_bytes + safe_bytes)
    return dict(rmse_m=np.sqrt((err**2).sum(axis=-1).mean(axis=(2,3))),
                Bps=total/c["duration"], metadata_Bps=header/c["duration"],
                state_Bps=state_bytes/c["duration"], safety_Bps=safe_bytes/c["duration"],
                state_rate=state.mean(axis=(2,3)), safety_rate=safe.mean(axis=(2,3)),
                delay_s=np.where(valid, (report-detect)*dt, np.nan),
                sensing_s=np.where(detect >= 0, (detect-data["appearance"][:, None])*dt, np.nan),
                clearance_m=gap, wall_m=wall, success=~timeout & (gap>=0) & (wall>=0),
                timeout=timeout, unsafe=gap<0, outside=wall<0, missed=data["missed"],
                undetected=detect<0, first_without_C1=safety_only,
                C1_only=(c1 & ~c2).sum(axis=(2,3)), C2_only=(c2 & ~c1).sum(axis=(2,3)),
                both=(c1 & c2).sum(axis=(2,3)))


def summarize(data):
    values = metrics(data)
    trials = len(data["seed"])
    draws = np.random.default_rng(571).integers(0, trials, (2000, trials))
    rows = []
    for i, j in [(0,None), (1,None), (2,None), (2,0), (2,1)]:
        row = dict(method=METHODS[i] if j is None else f"{METHODS[i]} - {METHODS[j]}", n=trials)
        for name, values_m in values.items():
            v = values_m.astype(float)
            y = v[:,i] if j is None else v[:,i]-v[:,j]
            finite = np.isfinite(y)
            if finite.all():
                samples = y[draws].mean(axis=1)
            elif finite.any():
                # 配对时延只比较双方均实际收到的试验，漏报次数另列。
                samples = np.random.default_rng(571).choice(y[finite], (2000, finite.sum())).mean(axis=1)
            else:
                samples = np.array([np.nan])
            if name == "delay_s":
                row["valid_delays"] = int(finite.sum())
            if name in ("missed", "undetected", "success", "timeout", "unsafe", "outside"):
                row[name+"_count"] = int(y.sum())
            lo, hi = np.percentile(samples, [2.5, 97.5])
            row.update({name: y[finite].mean() if finite.any() else np.nan,
                        name+"_lo": lo, name+"_hi": hi})
        rows.append(row)
    return rows


def run_experiment(config=WarehouseConfig(), output_dir=OUTPUT, workers=WORKERS, n_runs=N_RUNS):
    """预实验只标定一组中档阈值，正式试验按相同配置和外生噪声闭环运行。"""
    exp = WarehouseExperiment(config)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        alpha, pilot = pilot_run(config, pool)
        if not pilot["pilot_no_pallet_success"].all() or not pilot["pilot_visible"].all():
            raise ValueError("请检查无托盘路线可达性与相机观测范围")
        cases = []
        for result in pool.map(_formal, [config]*n_runs, range(n_runs), [alpha]*n_runs):
            cases.append(result)
            if len(cases) % 10 == 0:
                print(f"Warehouse {len(cases)}/{n_runs}", flush=True)

    data = {key: np.stack([c[key] for c in cases]) for key in cases[0]}
    data.update(config=np.array(json.dumps(asdict(config))), methods=METHODS, time=exp.time,
                src=SRC, dst=DST, radii=exp.radii, alpha=alpha, P_camera=exp.P, **pilot)
    rows = summarize(data)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "warehouse_data.npz", **data)
    with (output_dir / "warehouse_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows[:3]:
        print(f"{row['method']}: success={row['success_count']}/{n_runs}, delay={row['delay_s']:.3f} s, "
              f"traffic={row['Bps']:.1f} B/s")
    return rows


if __name__ == "__main__":
    run_experiment()
