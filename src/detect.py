# -*- coding: utf-8 -*-
"""台面与球的视觉检测 —— 对外接口层（引擎：detect2.py）

本文件保留旧 `detect.py` 的**全部公开接口**，内部改用新的检测引擎
（`detect2.py`）。这样 `analyze.py` / `overlay.py` / `main.py` 无需改动。

为什么换引擎
------------
旧实现对 8 种颜色**分别做 HSV 阈值切分**，病根：
  * 阈值与台呢皮肤、光照强耦合，换皮肤即崩；
  * 同色球直接消失（绿球在绿台呢上、红球在红台呢上）；
  * 球贴球时连通域合并，一堆红球只能算出一颗。

新引擎改用与颜色无关的**物理证据**判球：
  * 明暗渐变（球体必有高光，台呢平坦）；
  * 盘内色差覆盖率（球是实心圆盘，库边只切过一侧）。
详见 detect2.py 顶部说明与 DETECT2_NOTES.md。

坐标系约定（务必与 geometry 保持一致）
--------------------------------------
`TableState.felt_rect` = **可放球的比赛区**（由实测袋心反推），不是绿色台呢外框。
  * 它的四角就是四个角袋中心；
  * `Ball.x/y` 相对 `felt_rect` 原点（因此 `felt_x + ball.x` 得图像坐标，
    `ball.x / felt_w` 得归一化坐标）；
  * 归一化后，球心恒落在 [r_norm, 1-r_norm] 内，贴库球恰好等于 r_norm，
    与 geometry 的库边镜面 `y = r` 一致。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import math

import cv2
import numpy as np

import detect2 as _d2
from config import (
    BALL_PLAY_CLAMP_TOL_RATIO,
    BALL_RADIUS_FIX_SCALE,
    BALL_RADIUS_PX,
    POCKET_DRAW_RADIUS_RATIO,
)

# 本帧识别到的台泥颜色名（旧接口需要；新引擎目前按绿色台呢定位）
_CLOTH_NAME = "green"


# ---------------------------------------------------------------- 数据类
@dataclass
class Ball:
    """与旧接口完全一致的球对象。

    x, y: 相对 TableState.felt_rect 原点的像素坐标
    r:    统一球半径（像素，经距离变换标定）
    score: 置信度 0~1（旧字段名，现由 detect2 的 conf 映射而来）
    """

    x: float
    y: float
    r: float
    color: str
    score: float = 1.0

    @property
    def pos(self) -> tuple[float, float]:
        return (self.x, self.y)


@dataclass
class TableState:
    """归一化到 [0,1] 比赛区坐标系的球局。原点左上，x 向右，y 向下。"""

    width: int
    height: int
    felt_rect: tuple[int, int, int, int]  # x,y,w,h in image px
    balls: list[Ball] = field(default_factory=list)
    pockets: list[tuple[float, float]] = field(default_factory=list)
    error: str = ""

    def ok(self) -> bool:
        _, _, w, h = self.felt_rect
        return w > 0 and h > 0 and not self.error

    @property
    def aspect(self) -> float:
        _, _, w, h = self.felt_rect
        return w / max(h, 1)

    def felt_px(self) -> tuple[int, int]:
        _, _, w, h = self.felt_rect
        return w, h

    def to_felt_px(self, nx: float, ny: float) -> tuple[float, float]:
        fx, fy, fw, fh = self.felt_rect
        return fx + nx * fw, fy + ny * fh

    def to_norm(self, ix: float, iy: float) -> tuple[float, float]:
        fx, fy, fw, fh = self.felt_rect
        return (ix - fx) / fw, (iy - fy) / fh

    def cue_ball(self) -> Ball | None:
        cues = [b for b in self.balls if b.color == "cue"]
        if not cues:
            return None
        return max(cues, key=lambda b: b.score)

    def targets(self, color: str | None = None) -> list[Ball]:
        if color is None or color == "red":
            reds = [b for b in self.balls if b.color == "red"]
            if reds:
                return reds
        if color:
            return [b for b in self.balls if b.color == color]
        reds = [b for b in self.balls if b.color == "red"]
        if reds:
            return reds
        return [b for b in self.balls if b.color not in ("cue", "black")]


def get_cloth_name() -> str:
    return _CLOTH_NAME


# ---------------------------------------------------------------- 台面定位
def detect_felt(img_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """检测**可放球的比赛区**矩形（图像坐标）。

    返回 play_rect（由实测袋心反推），而非绿色台呢外框 ——
    这样 overlay 的 F7 校准、analyze 的几何归一化用的是同一个框，
    避免「校准一个框、计算用另一个框」的错位。

    注意：袋心必须在**整图**上搜（detect_pocket_centers_region）。
    袋口位于库区、其中心通常落在台呢外框之外，若只在裁剪图内部搜，
    袋洞会被窗口边界切掉一部分，质心被系统性拉向台面内侧
    （实测偏内约 23px，叠加坐标系差共 33px ≈ 1.7 个球半径），
    而 geometry 完全依赖袋口坐标决定瞄准方向。
    """
    global _CLOTH_NAME
    try:
        felt = _d2.find_felt(img_bgr)
    except Exception:
        return None
    if felt is None:
        return None
    fx, fy, fw, fh = felt
    if fw < 120 or fh < 80:
        return None
    try:
        pockets_img = _d2.detect_pocket_centers_region(img_bgr, (fx, fy, fw, fh))
        # 袋心是图像坐标；转成以台呢框为原点的局部坐标再反推比赛区
        local = [(px - fx, py - fy) for px, py in pockets_img]
        pr = _d2.play_rect_from_pockets(local, fw, fh)
    except Exception:
        return None
    if pr == (0.0, 0.0, float(fw), float(fh)):
        # 袋口检测失败，退回台呢框内缩（保守估计）
        pad = max(4, int(min(fw, fh) * 0.03))
        return (fx + pad, fy + pad, fw - 2 * pad, fh - 2 * pad)
    x = int(round(pr[0])) + fx
    y = int(round(pr[1])) + fy
    w = int(round(pr[2]))
    h = int(round(pr[3]))
    if w < 40 or h < 20:
        return None
    _CLOTH_NAME = "green"
    return (x, y, w, h)


def build_pockets(felt: tuple[int, int, int, int]) -> list[tuple[float, float]]:
    """归一化袋口：角袋=矩形四角，中袋=长边中点（与 geometry.default_pockets 一致）。"""
    return [
        (0.0, 0.0),
        (0.5, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (0.5, 1.0),
        (1.0, 1.0),
    ]


# ---------------------------------------------------------------- 主检测
def analyze_frame(
    img_bgr: np.ndarray,
    felt_override: tuple[int, int, int, int] | None = None,
) -> TableState:
    """检测球局。felt_override: 已锁定的比赛区矩形 (x,y,w,h)，锁定后不再自动测台面。"""
    h, w = img_bgr.shape[:2]
    debug: dict = {}

    if felt_override is not None:
        # 锁定模式：直接用调用方给的矩形作为坐标系
        st2 = _d2.analyze_frame2(img_bgr, felt_override=felt_override, debug=debug)
        felt_img = tuple(int(v) for v in felt_override)
    else:
        felt_img = detect_felt(img_bgr)
        if felt_img is None:
            return TableState(
                width=w, height=h, felt_rect=(0, 0, 0, 0), balls=[], pockets=[],
                error="未检测到台呢，请确认截图为俯视球台或手动校准台面",
            )
        st2 = _d2.analyze_frame2(img_bgr, felt_override=felt_img, debug=debug)

    if not st2.ok():
        return TableState(
            width=w, height=h, felt_rect=felt_img, balls=[], pockets=[],
            error=st2.error or "未检测到台面",
        )

    # detect2 的球坐标在 crop 内；先转图像坐标，再转 felt_rect 相对坐标
    cx0, cy0 = st2.crop_rect[0], st2.crop_rect[1]
    fx, fy, fw, fh = felt_img
    balls: list[Ball] = []
    for b in st2.balls:
        ix, iy = b.x + cx0, b.y + cy0
        balls.append(
            Ball(
                x=float(ix - fx),
                y=float(iy - fy),
                r=float(b.r),
                color=b.color,
                score=float(b.conf),
            )
        )

    # 半径：支持 config.BALL_RADIUS_PX 强制覆盖
    # （BALL_RADIUS_SCALE / BALL_CENTER_BIAS_* 是**旧引擎** detect_legacy 的补偿项，
    #   新引擎不使用；新引擎的修正是 BALL_RADIUS_FIX_SCALE，见其说明）
    _finalize_ball_radius(balls)
    # 一张台面只有一颗白球：重复 cue（瞄准辅助圈/幽灵球）只保留置信度最高者
    balls = _keep_single_cue(balls)
    # 绿球与台呢同色，用 Lab 亮度边缘圆拟合精修球心
    _refine_green_centers(img_bgr, balls, felt_img)

    # 夹进球心可及范围，满足 geometry 的镜面前提（见函数说明）
    _clamp_balls_into_play_area(balls, felt_img)

    pockets = _pockets_from_debug(debug, felt_img)

    return TableState(
        width=w, height=h, felt_rect=felt_img, balls=balls, pockets=pockets,
    )


def analyze_frames(
    frames: list,
    felt_override: tuple[int, int, int, int] | None = None,
    *,
    min_votes: int | None = None,
    tol: float = 8.0,
) -> TableState:
    """多帧融合识别 —— 时间换鲁棒性。

    为什么需要它（现有架构的结构性弱点）
    ------------------------------------
    `analyze_frame` 是**开环**的：一次截图 → 一次判断。于是
      * 单帧噪声无法抑制（球心抖 ~0.5px，没有第二次观测去平掉）；
      * 瞬时干扰无法排除（球杆扫过、瞄准圈、特效只在个别帧出现，
        实测白球旁的灰色瞄准圈曾被判成粉球）。
    时间预算 8s、单帧约 1.1s，有充足余量做多次观测。

    做法
    ----
      1. 第 1 帧完整识别，取得球半径；
      2. 后续帧复用该半径（半径是渲染属性、跨帧恒定），跳过半径扫描，
         单帧耗时从 ~1.1s 降到 ~0.26s；
      3. 多帧结果按位置聚类投票：≥ min_votes 帧出现的才算球（干掉瞬时伪检）；
         球心按置信度加权平均（噪声按 √N 衰减）。

    参数
    ----
    frames: 图像列表（需保证同一球局，即球未移动）。
    min_votes: 至少几帧命中；默认 ceil(0.6 × 帧数)，至少 2。
    tol: 判定同一颗球的位置容差（px）。球局静止，可取较紧。
    """
    from fusion import fuse_detections  # 同目录

    imgs = [f for f in frames if f is not None and getattr(f, "size", 0)]
    if not imgs:
        return TableState(width=0, height=0, felt_rect=(0, 0, 0, 0), error="没有可用帧")

    h, w = imgs[0].shape[:2]
    if len(imgs) == 1:
        return analyze_frame(imgs[0], felt_override=felt_override)

    # 台面：各帧一致，用第 1 帧定下来即可
    if felt_override is not None:
        felt_img = tuple(int(v) for v in felt_override)
    else:
        felt_img = detect_felt(imgs[0])
        if felt_img is None:
            return TableState(
                width=w, height=h, felt_rect=(0, 0, 0, 0), balls=[], pockets=[],
                error="未检测到台呢",
            )

    per_frame: list[list[dict]] = []
    pockets_norm: list[tuple[float, float]] | None = None
    r_cache: float | None = None
    fx, fy = felt_img[0], felt_img[1]

    for i, img in enumerate(imgs):
        debug: dict = {}
        st2 = _d2.analyze_frame2(
            img, felt_override=felt_img, exp_r=r_cache, debug=debug
        )
        if not st2.ok():
            per_frame.append([])
            continue
        cx0, cy0 = st2.crop_rect[0], st2.crop_rect[1]
        dets = []
        for b in st2.balls:
            ix, iy = b.x + cx0, b.y + cy0
            dets.append(
                {
                    "x": float(ix - fx),
                    "y": float(iy - fy),
                    "r": float(b.r),
                    "color": b.color,
                    "conf": float(b.conf),
                }
            )
        per_frame.append(dets)
        # 半径复用：必须回传**扫描选中**的 exp_r，不能回传球对象上的 r。
        #
        # 这是一个曾导致「检测不到白球」的坑：球对象的 r 是**半径校正后**的
        # 最终值（本帧 24.77），而 analyze_frame2 的 exp_r 参数语义是
        # **扫描前的初值**（本帧 21.49）。把校正值当初值回传会让尺度不匹配，
        # 贴库球会漏检 —— 实测：exp_r=None 得 21 颗（含白球），
        # exp_r=24.77 只得 20 颗（白球丢失）。
        # 后果：只有第 1 帧检出白球，其余帧都没有 -> 融合投票 1 < min_votes
        # -> 白球被整体剔除，界面显示「未检测到白球」。
        if r_cache is None:
            r_cache = debug.get("exp_r")
            if not r_cache and dets:
                r_cache = float(np.median([d["r"] for d in dets]))
        if pockets_norm is None:
            pockets_norm = _pockets_from_debug(debug, felt_img)

    fused = fuse_detections(per_frame, min_votes=min_votes, tol=tol)
    balls = [
        Ball(
            x=float(d["x"]), y=float(d["y"]), r=float(d["r"]),
            color=d["color"], score=float(d["conf"]),
        )
        for d in fused
    ]

    _finalize_ball_radius(balls)
    balls = _keep_single_cue(balls)
    _refine_green_centers(imgs[0], balls, felt_img)
    _clamp_balls_into_play_area(balls, felt_img)

    return TableState(
        width=w, height=h, felt_rect=felt_img, balls=balls,
        pockets=pockets_norm or build_pockets(felt_img),
    )


def _finalize_ball_radius(balls: list[Ball]) -> None:
    """定稿球半径：先套用比例修正，再允许 config 强制覆盖。

    为什么需要比例修正
    ------------------
    v2 引擎的半径校正依据是「球心到最近非台呢像素的距离」。
    但球带**方向性阴影**（暗环），阴影只在部分角度把视觉边缘撑大、
    绝不会让其变小，于是半径被系统性撑大 —— 实测偏大约 20%。

    正确统计量是边缘分布的**低分位数**（阴影稳健），不是中位数：
    中位数会被阴影污染（实测 p10=16.50 vs p50=17.50）。

    两个完全独立的真值来源给出同一结果（差 +0.00px）：
      A. 球体轮廓 p10（逐角度亚像素边缘）-> /引擎 = 0.8345
      B. 游戏自绘**幽灵球空心圈**外沿（用户指出的真值来源）
         -> /引擎 = 0.8345
    故取 BALL_RADIUS_FIX_SCALE = 0.8345。

    半径偏大不只影响标注圆，还会连带影响：
      * 幽灵球位置（= 目标球心 − 2r·方向）-> 直接歪掉瞄准点；
      * 库边内移量与走廊宽度（geometry 用 r 作尺度）；
      * 袋口排除半径、球心夹取范围。
    """
    if not balls:
        return
    if BALL_RADIUS_PX > 0:
        for b in balls:
            b.r = float(BALL_RADIUS_PX)
        return
    if BALL_RADIUS_FIX_SCALE and abs(BALL_RADIUS_FIX_SCALE - 1.0) > 1e-9:
        s = float(BALL_RADIUS_FIX_SCALE)
        for b in balls:
            b.r = float(b.r) * s


def _keep_single_cue(balls: list[Ball]) -> list[Ball]:
    """一张台面只有一颗白球：重复的 cue 只保留置信度最高的一颗。

    瞄准态下游戏会在白球旁绘制灰色辅助圈/幽灵球，检测器可能把它也判成
    一颗 cue（实测白球旁 28px 处的灰白圆盘）。真实白球唯一，多余 cue 剔除。
    """
    cues = [b for b in balls if b.color == "cue"]
    if len(cues) <= 1:
        return balls
    best = max(cues, key=lambda b: float(b.score))
    return [b for b in balls if b.color != "cue" or b is best]


def _sample_bilinear(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """双线性采样单通道图（坐标可为亚像素）。"""
    h, w = img.shape[:2]
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    wx = xs - np.floor(xs)
    wy = ys - np.floor(ys)
    return (
        img[y0, x0] * (1 - wx) * (1 - wy)
        + img[y0, x1] * wx * (1 - wy)
        + img[y1, x0] * (1 - wx) * wy
        + img[y1, x1] * wx * wy
    )


def _fit_circle_ls(pts: np.ndarray):
    """最小二乘圆拟合，返回 (cx, cy, r)；退化返回 None。"""
    x = pts[:, 0]
    y = pts[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0] / 2.0, sol[1] / 2.0
    r2 = sol[2] + cx * cx + cy * cy
    if r2 <= 0:
        return None
    return float(cx), float(cy), float(np.sqrt(r2))


def _refine_green_centers(
    img_bgr: np.ndarray, balls: list[Ball], felt: tuple[int, int, int, int]
) -> None:
    """用 Lab 亮度边缘的稳健圆拟合精修绿球球心。

    绿球色相与台呢重合，色相掩码看不见它；但球体有高光/阴影，
    Lab 亮度在球缘处有清晰的径向梯度。以当前球心为起点逐角度找亮度
    梯度峰（抛物线亚像素），做稳健最小二乘圆拟合，迭代 3 次。
    只接受拟合半径与当前半径一致（±15%）、球心移动 ≤0.3R、点数足够的结果；
    失败则保留原值，不影响其它颜色。
    """
    greens = [b for b in balls if b.color == "green"]
    if not greens:
        return
    fx, fy, _fw, _fh = felt
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L = cv2.GaussianBlur(lab[:, :, 0].astype(np.float32), (0, 0), 0.8)
    ang = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    for b in greens:
        cx, cy = fx + b.x, fy + b.y
        R = float(b.r)
        if R <= 2:
            continue
        rs = np.arange(0.55 * R, 1.5 * R, 0.25, dtype=np.float32)
        if len(rs) < 8:
            continue
        lo = max(0, int(0.7 * R / 0.25) - int(0.55 * R / 0.25))
        lo = min(lo, len(rs) - 2)
        hi = len(rs) - 1
        cur = (float(cx), float(cy), R)
        npts = 0
        for _ in range(3):
            fcx, fcy, _fR = cur
            xs = fcx + ca[:, None] * rs[None, :]
            ys = fcy + sa[:, None] * rs[None, :]
            vals = _sample_bilinear(L, xs, ys)
            grad = np.abs(np.gradient(vals, rs, axis=1))
            pts = []
            for i in range(len(ang)):
                seg = grad[i, lo:hi]
                if seg.size == 0:
                    continue
                j = int(np.argmax(seg)) + lo
                if j <= 0 or j >= len(rs) - 1:
                    continue
                g0, g1, g2 = grad[i, j - 1], grad[i, j], grad[i, j + 1]
                den = g0 - 2.0 * g1 + g2
                off = 0.5 * (g0 - g2) / den if abs(den) > 1e-6 else 0.0
                off = max(-1.0, min(1.0, off))
                re = float(rs[j] + off * 0.25)
                if 0.65 * R < re < 1.35 * R:
                    pts.append((fcx + ca[i] * re, fcy + sa[i] * re))
            if len(pts) < 80:
                cur = None
                break
            pts_arr = np.asarray(pts, dtype=np.float64)
            sel = np.ones(len(pts_arr), dtype=bool)
            fit = None
            for _k in range(2):
                fit = _fit_circle_ls(pts_arr[sel])
                if fit is None:
                    break
                qx, qy, _qr = fit
                dist = np.hypot(pts_arr[:, 0] - qx, pts_arr[:, 1] - qy)
                med = float(np.median(dist[sel]))
                new_sel = (dist > med * 0.88) & (dist < med * 1.12)
                if int(new_sel.sum()) < 60:
                    break
                sel = new_sel
            fit = _fit_circle_ls(pts_arr[sel])
            if fit is None:
                cur = None
                break
            cur = fit
            npts = int(sel.sum())
        if cur is None or npts < 80:
            continue
        nx, ny, nr = cur
        if not (0.85 * R <= nr <= 1.15 * R):
            continue
        if math.hypot(nx - cx, ny - cy) > 0.3 * R:
            continue
        b.x = float(nx - fx)
        b.y = float(ny - fy)


def _clamp_balls_into_play_area(balls: list[Ball], felt: tuple[int, int, int, int]) -> None:
    """把球心夹进「球心可及范围」，保证满足 geometry 的镜面前提。

    geometry 的库边镜面在 y = r 处，隐含前提是：
        球心归一化坐标恒落在 [r_norm, 1 - r_norm] 内，
        贴库球恰好等于 r_norm。
    实测由袋心反推的比赛区在短边方向偏大约 3px（袋心略在台呢内沿外侧），
    于是贴库球会「越界」约 3px。这在旧实现里同样存在且更严重（6.5px）。

    直接内缩 felt_rect 会连带把贴库球裁出检测范围（实测丢球），
    所以改为**只夹球心**：检测范围不变，仅把输出坐标夹进合法区间。
    夹取量 ≤3px，相对台面短边 0.5%，对瞄准角的影响 < 0.3°。

    但越界超过容差（默认 0.5R）的候选不是贴库球的测量误差，而是库边/球杆/
    瞄准线等误检（实测误检球心距库边仅 5.3px，远小于半径 15.15px）——
    这类候选直接剔除，不再夹进合法范围伪装成贴库球。
    """
    if not balls:
        return
    _, _, fw, fh = felt
    r = float(np.median([b.r for b in balls]))
    if r <= 0:
        return
    lo_x, hi_x = r, fw - r
    lo_y, hi_y = r, fh - r
    if hi_x <= lo_x or hi_y <= lo_y:
        return
    tol = r * float(BALL_PLAY_CLAMP_TOL_RATIO)
    kept: list[Ball] = []
    for b in balls:
        if (b.x < lo_x - tol or b.x > hi_x + tol
                or b.y < lo_y - tol or b.y > hi_y + tol):
            continue
        b.x = float(min(max(b.x, lo_x), hi_x))
        b.y = float(min(max(b.y, lo_y), hi_y))
        kept.append(b)
    balls[:] = kept


def _pockets_from_debug(
    debug: dict, felt_img: tuple[int, int, int, int]
) -> list[tuple[float, float]]:
    """把实测袋心转成 felt_rect 归一化坐标。

    角袋：实测袋心恰好落在 felt_rect 四角附近，归一化后夹到 [0,1]。

    中袋：**必须用长边中点 (0.5, 0/1)，不能用实测袋洞中心**。
        原因（这是一个曾被改错的地方）：
          * 袋洞中心在**库区**，位于比赛区矩形**之外**约 19~22px（≈1 个球半径）；
          * 而瞄准目标应该是**球滚落台面的位置**，即台面长边的中点。
        若用实测袋洞中心，瞄准线与袋口标注圆都会整体偏到台面外
        （实测偏 -18.6px / +21.7px，而袋口圆半径仅 33px，
         导致圆有一半在台面外、线路指向台外）。
    """
    pr = debug.get("play_rect")
    pockets = debug.get("pockets")
    if not pr or not pockets:
        return build_pockets(felt_img)
    px, py, pw, ph = pr
    if pw <= 0 or ph <= 0:
        return build_pockets(felt_img)

    norm = [((cx - px) / pw, (cy - py) / ph) for cx, cy in pockets]

    # 角袋：取四个最靠近四角的实测袋心，夹到 [0,1]
    corners = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    corner_pts: list[tuple[float, float]] = []
    used: set[int] = set()
    for tx, ty in corners:
        order = sorted(range(len(norm)),
                       key=lambda i: (norm[i][0] - tx) ** 2 + (norm[i][1] - ty) ** 2)
        j = next((i for i in order if i not in used), order[0])
        used.add(j)
        corner_pts.append((float(min(1.0, max(0.0, norm[j][0]))),
                           float(min(1.0, max(0.0, norm[j][1])))))

    # 中袋：只借用实测值确定「哪个袋对应上/下边」，坐标一律用长边中点。
    rest_idx = [i for i in range(len(norm)) if i not in used]
    mids: list[tuple[float, float]] = []
    for ty in (0.0, 1.0):
        if rest_idx:
            j = min(rest_idx,
                    key=lambda i: (norm[i][0] - 0.5) ** 2 + (norm[i][1] - ty) ** 2)
            rest_idx.remove(j)
        # 关键：用长边中点，不用实测袋洞中心（后者在台面外）
        mids.append((0.5, float(ty)))

    # 返回顺序与 build_pockets / geometry.default_pockets 一致：
    #   左上 中上 右上 左下 中下 右下
    return [
        corner_pts[0], mids[0], corner_pts[1],
        corner_pts[2], mids[1], corner_pts[3],
    ]


# ---------------------------------------------------------------- 绘制
_DRAW = {
    "cue": (255, 255, 255),
    "red": (0, 0, 255),
    "yellow": (0, 255, 255),
    "green": (0, 200, 0),
    "brown": (0, 80, 160),
    "blue": (255, 80, 0),
    "pink": (255, 120, 220),
    "black": (40, 40, 40),
    "unknown": (180, 180, 180),
}


def draw_detection_preview(img_bgr: np.ndarray, state: TableState) -> np.ndarray:
    """在图上画出比赛区框、球与袋口（与旧接口一致）。"""
    out = img_bgr.copy()
    if not state.ok():
        cv2.putText(
            out, state.error or "no table", (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA,
        )
        return out
    fx, fy, fw, fh = state.felt_rect
    cv2.rectangle(out, (fx, fy), (fx + fw, fy + fh), (255, 255, 0), 2)

    # 袋口
    pr = max(8, int(fh * POCKET_DRAW_RADIUS_RATIO))
    for nx, ny in state.pockets:
        px, py = int(fx + nx * fw), int(fy + ny * fh)
        cv2.circle(out, (px, py), pr, (0, 140, 255), 2, lineType=cv2.LINE_AA)

    for b in state.balls:
        px, py = int(fx + b.x), int(fy + b.y)
        col = _DRAW.get(b.color, (180, 180, 180))
        cv2.circle(out, (px, py), int(round(b.r)), col, 2, lineType=cv2.LINE_AA)
        cv2.drawMarker(out, (px, py), (0, 0, 0), cv2.MARKER_CROSS, 7, 1)
        cv2.putText(
            out, b.color, (px + int(b.r), py - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return out


# ------------------------------------------------- 兼容旧版可能用到的名字
def detect_balls_in_felt(img_bgr: np.ndarray, felt: tuple[int, int, int, int]) -> list[Ball]:
    """兼容入口：按给定矩形检测球（坐标为矩形相对坐标）。"""
    st = analyze_frame(img_bgr, felt_override=felt)
    return st.balls


def normalize_ball_radii(balls: list[Ball], felt_h: int) -> list[Ball]:
    """兼容入口：新引擎已输出统一半径，此处仅做一次稳健统一。"""
    if len(balls) < 3:
        return balls
    med = float(np.median([b.r for b in balls]))
    if med > 0:
        for b in balls:
            b.r = med
    return balls
