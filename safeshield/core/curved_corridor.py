"""
safeshield/core/curved_corridor.py —— 面向真实城市弯道与 BEV 语义图的可行驶走廊表示

解决直线道路假设 (y_min <= y <= y_max) 无法落地真实 NAVSIM / 城市弯道的瓶颈：
1. 支持任意折线中心线 centerline (M, 2) + 逐点左右可行驶宽度 (left_width, right_width)；
2. 支持直接从 DiffusionDrive / TransFuser 输出的 BEV 语义分割图 (bev_semantic_map)
   实时提取局部可行驶走廊边界；
3. 为任意自车位置 (x, y) 计算精确的最近走廊法向向量 n_hat 与左右剩余安全距离 (d_left, d_right)，
   直接输入路缘可行核 (Viability Kernel) 硬约束 CBF！
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

try:
    from scipy.ndimage import binary_closing, distance_transform_edt
    _HAS_SCIPY_NDIMAGE = True
except ImportError:
    _HAS_SCIPY_NDIMAGE = False


@dataclass
class BEVDrivableSDF:
    """
    基于 BEV 语义分割掩码的精确 2D 欧氏有符号距离场 (Signed Distance Field)。
    相比 1D x-切片走廊，能原生处理真实城市 90° 转向、十字路口、T 字路口与环岛：
    - sdf(x, y) > 0: 位于可行驶路面内部，数值为到最近路缘/人行道的精确距离 (m)
    - sdf(x, y) < 0: 位于路外/人行道上，数值为越界深度 (m)
    - normal(x, y): 指向可行驶路面内部的单位梯度向量 [nx, ny]
    """
    sdf_grid: np.ndarray        # (Nx, Ny) meters, axis 0 = x, axis 1 = y
    grad_x: np.ndarray          # (Nx, Ny) d(sdf)/dx
    grad_y: np.ndarray          # (Nx, Ny) d(sdf)/dy
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    res_x: float
    res_y: float

    @classmethod
    def from_drivable_mask_xy(
        cls,
        drivable_xy: np.ndarray,
        x_range: Tuple[float, float] = (0.0, 32.0),
        y_range: Tuple[float, float] = (-32.0, 32.0),
        close_holes: bool = True,
    ) -> Optional["BEVDrivableSDF"]:
        mask = np.asarray(drivable_xy, dtype=bool).copy()
        if mask.ndim != 2 or mask.sum() < 16 or (~mask).sum() < 16:
            return None
        nx, ny = mask.shape
        res_x = (x_range[1] - x_range[0]) / float(nx)
        res_y = (y_range[1] - y_range[0]) / float(ny)
        # 关键修正：对于前向 BEV 图 (x_min == 0.0)，x in [0, 1.25m) 为自车车头盲区/自身占据区，
        # 用前方 x=1.25m 处路面切片填补近端盲区行，并保证自车所在足迹为可行驶路面，
        # 彻底杜绝将 x=0 视野裁剪底边误判为物理路缘！
        if x_range[0] >= -0.5 and nx >= 8:
            ref_row = min(5, nx - 1)
            mask[:ref_row, :] = mask[:ref_row, :] | mask[ref_row : ref_row + 1, :]
            y_lo_idx = max(0, int(np.floor((-1.4 - y_range[0]) / res_y)))
            y_hi_idx = min(ny, int(np.ceil((1.4 - y_range[0]) / res_y)))
            x_hi_idx = min(nx, int(np.ceil((1.5 - x_range[0]) / res_x)))
            mask[:x_hi_idx, y_lo_idx:y_hi_idx] = True

        if close_holes and _HAS_SCIPY_NDIMAGE:
            mask = binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
        if _HAS_SCIPY_NDIMAGE:
            pad = 24
            padded = np.pad(mask, pad_width=pad, mode="edge")
            d_in = distance_transform_edt(padded, sampling=(res_x, res_y))[pad:-pad, pad:-pad]
            d_out = distance_transform_edt(~padded, sampling=(res_x, res_y))[pad:-pad, pad:-pad]
            sdf = (d_in - d_out).astype(np.float64)
        else:
            sdf = np.where(mask, 2.0, -2.0).astype(np.float64)
        gx, gy = np.gradient(sdf, res_x, res_y)
        return cls(
            sdf_grid=sdf,
            grad_x=gx,
            grad_y=gy,
            x_min=float(x_range[0]),
            x_max=float(x_range[1]),
            y_min=float(y_range[0]),
            y_max=float(y_range[1]),
            res_x=float(res_x),
            res_y=float(res_y),
        )

    def in_bounds(self, x: float, y: float) -> bool:
        return (self.x_min <= x <= self.x_max - self.res_x) and (self.y_min <= y <= self.y_max - self.res_y)

    def query(self, x: float, y: float) -> Tuple[float, np.ndarray]:
        """双线性查询 (x, y) 处的精确路缘距离 (m) 与指向路内的单位法向 [nx, ny]。"""
        if not self.in_bounds(x, y):
            return 3.0, np.array([0.0, 0.0], dtype=np.float64)
        fx = (x - self.x_min) / self.res_x
        fy = (y - self.y_min) / self.res_y
        nx, ny = self.sdf_grid.shape
        ix = int(np.clip(np.floor(fx), 0, nx - 2))
        iy = int(np.clip(np.floor(fy), 0, ny - 2))
        wx = float(np.clip(fx - ix, 0.0, 1.0))
        wy = float(np.clip(fy - iy, 0.0, 1.0))

        def _bilerp(grid: np.ndarray) -> float:
            return float(
                (1.0 - wx) * (1.0 - wy) * grid[ix, iy]
                + wx * (1.0 - wy) * grid[ix + 1, iy]
                + (1.0 - wx) * wy * grid[ix, iy + 1]
                + wx * wy * grid[ix + 1, iy + 1]
            )

        d = _bilerp(self.sdf_grid)
        gx = _bilerp(self.grad_x)
        gy = _bilerp(self.grad_y)
        gn = float(np.hypot(gx, gy))
        if gn > 1e-4:
            normal = np.array([gx / gn, gy / gn], dtype=np.float64)
        else:
            normal = np.array([0.0, 0.0], dtype=np.float64)
        return d, normal


@dataclass
class CorridorProjection:
    s_arc: float              # 沿中心线弧长 (m)
    lateral_err: float        # 相对中心线的有向横向偏移 (左正右负, m)
    tangent: np.ndarray       # 局部切向单位向量 [tx, ty]
    normal: np.ndarray        # 局部左法向单位向量 [nx, ny] = [-ty, tx]
    dist_right: float         # 自车中心到右路缘距离 (m)
    dist_left: float          # 自车中心到左路缘距离 (m)


class CurvedRoadCorridor:
    """支持直线与任意城市弯道/交叉口的可行驶走廊几何模型。"""

    def __init__(
        self,
        centerline: np.ndarray,
        left_widths: np.ndarray,
        right_widths: np.ndarray,
    ):
        self.centerline = np.asarray(centerline, dtype=np.float64)
        self.left_widths = np.asarray(left_widths, dtype=np.float64)
        self.right_widths = np.asarray(right_widths, dtype=np.float64)
        assert self.centerline.ndim == 2 and self.centerline.shape[0] >= 2

        diffs = np.diff(self.centerline, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        self.seg_lens = np.maximum(seg_lens, 1e-6)
        self.tangents = diffs / self.seg_lens[:, None]
        self.cum_s = np.concatenate([[0.0], np.cumsum(self.seg_lens)])

    @classmethod
    def from_straight_bounds(cls, y_min: float, y_max: float, x_min: float = -50.0, x_max: float = 300.0) -> "CurvedRoadCorridor":
        y_mid = 0.5 * (y_min + y_max)
        half_span = 0.5 * (y_max - y_min)
        cl = np.array([[x_min, y_mid], [x_max, y_mid]], dtype=np.float64)
        w = np.array([half_span, half_span], dtype=np.float64)
        return cls(cl, w, w)

    @classmethod
    def from_bev_semantic_map(
        cls,
        drivable_mask: np.ndarray,
        x_range: Tuple[float, float] = (-32.0, 32.0),
        y_range: Tuple[float, float] = (-32.0, 32.0),
        ref_xy: Optional[np.ndarray] = None,
    ) -> "CurvedRoadCorridor":
        """
        从 NAVSIM / DiffusionDrive 输出的 BEV 可行驶区域掩码 (H_bev, W_bev) 提取局部弯道走廊。
        默认自车坐标：x 向前，y 向左；沿参考轨迹或前方 x 切片扫描左右边界。
        """
        H_map, W_map = drivable_mask.shape
        xs = np.linspace(x_range[0], x_range[1], W_map)
        ys = np.linspace(y_range[0], y_range[1], H_map)

        sample_xs = np.linspace(0.0, min(30.0, x_range[1] - 1.0), 16)
        cl_pts, lw_list, rw_list = [], [], []
        prev_y_center = 0.0

        for sx in sample_xs:
            ix = int(np.clip(np.searchsorted(xs, sx), 0, W_map - 1))
            col = drivable_mask[:, ix] > 0.5
            # 在 prev_y_center 附近找连续可行驶区间
            iy0 = int(np.clip(np.searchsorted(ys, prev_y_center), 0, H_map - 1))
            if not col[iy0]:
                valid = np.where(col)[0]
                if len(valid) == 0:
                    cl_pts.append([sx, prev_y_center])
                    lw_list.append(3.8)
                    rw_list.append(3.8)
                    continue
                iy0 = int(valid[np.argmin(np.abs(valid - iy0))])

            lo = iy0
            while lo > 0 and col[lo - 1]:
                lo -= 1
            hi = iy0
            while hi < H_map - 1 and col[hi + 1]:
                hi += 1

            y_lo, y_hi = float(ys[lo]), float(ys[hi])
            yc = 0.5 * (y_lo + y_hi)
            hw = max(1.8, 0.5 * (y_hi - y_lo))
            prev_y_center = yc
            cl_pts.append([sx, yc])
            lw_list.append(hw)
            rw_list.append(hw)

        return cls(np.asarray(cl_pts), np.asarray(lw_list), np.asarray(rw_list))

    def project(self, x: float, y: float) -> CorridorProjection:
        """将任意位置 (x, y) 精确投影至弯道中心线，输出局部法向与左右路缘距离。"""
        p = np.array([x, y], dtype=np.float64)
        best_dist2 = 1e18
        best_proj = None

        for i in range(len(self.seg_lens)):
            a = self.centerline[i]
            t_vec = self.tangents[i]
            L = self.seg_lens[i]
            rel = p - a
            proj_len = float(np.clip(np.dot(rel, t_vec), 0.0, L))
            foot = a + proj_len * t_vec
            diff = p - foot
            d2 = float(np.dot(diff, diff))
            if d2 < best_dist2:
                best_dist2 = d2
                frac = proj_len / L
                lw = (1.0 - frac) * self.left_widths[i] + frac * self.left_widths[i + 1]
                rw = (1.0 - frac) * self.right_widths[i] + frac * self.right_widths[i + 1]
                normal = np.array([-t_vec[1], t_vec[0]], dtype=np.float64)
                lat_err = float(np.dot(diff, normal))
                best_proj = CorridorProjection(
                    s_arc=float(self.cum_s[i] + proj_len),
                    lateral_err=lat_err,
                    tangent=t_vec,
                    normal=normal,
                    dist_right=float(rw + lat_err),
                    dist_left=float(lw - lat_err),
                )
        return best_proj
