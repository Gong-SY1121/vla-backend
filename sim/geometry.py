"""geometry.py —— 相机几何（纯 numpy，不依赖 MuJoCo，可单独跑单测）

约定（全项目统一，改之前先看这里）：
  - 世界坐标 = MuJoCo 坐标系：z 朝上，单位米。
  - 相机坐标 = 针孔/OpenCV 系：x 向右、y 向下、z 沿光轴向前。
    「深度 depth」默认就是指相机系的 z（沿光轴的距离），不是到相机的欧氏距离。
  - 像素坐标 (u, v)：u 向右、v 向下；像素 (列 i, 行 j) 的中心在 (i+0.5, j+0.5)，
    所以图像正中心是 (W/2, H/2)，落在中间四个像素的交点上。

和旧版 look.py 的区别：
  旧版取 MuJoCo 的 scene.camera[0] 当相机、用 u0 = W/2 - 0.0375*H 的手工偏移去凑，
  并且把像素硬投到 z=0.044 的桌面上。那 0.0375*H（≈18px）其实是在补偿相机取错了：
  scene.camera[0] 是双目里的左眼，比单目渲染实际用的眼位（左右眼平均，见 depth.py）
  沿 right 偏了 ipd/2 = 34mm。现在改成标准针孔模型：主点就是图像中心，内参只由 fovy
  和图像高度决定，相机位姿取左右眼平均，不再有手工偏移。
"""
import math

import numpy as np


def _unit(v):
    v = np.asarray(v, dtype=float).reshape(3)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("零向量无法归一化")
    return v / n


class PinholeCamera:
    """针孔相机：世界 <-> 像素的双向换算。

    参数：
      pos      相机在世界系里的位置 (3,)
      forward  光轴方向（相机朝哪看，世界系，不必归一化）
      up       大致朝上的方向（世界系，不必与 forward 严格垂直，构造时会正交化）
      width/height  图像宽高（像素）
      fovy_deg 竖直视场角（度），即 MuJoCo 的 model.vis.global_.fovy
    """

    def __init__(self, pos, forward, up, width, height, fovy_deg):
        self.width = int(width)
        self.height = int(height)
        self.pos = np.asarray(pos, dtype=float).reshape(3)

        fwd = _unit(forward)
        up = np.asarray(up, dtype=float).reshape(3)
        up = up - np.dot(up, fwd) * fwd          # 正交化
        self.forward = fwd
        self.up = _unit(up)                      # 图像"上"方向（世界系）
        self.right = np.cross(fwd, self.up)      # 图像"右"方向（世界系）
        self.right = _unit(self.right)

        # R 的列 = 相机的三个轴（世界系）；p_world = pos + R @ p_cam
        # 相机系 y 向下，所以第二列取 -up
        self.R = np.stack([self.right, -self.up, self.forward], axis=1)

        # 内参：主点 = 图像中心；fx = fy（方形像素），由竖直 fovy 决定
        self.fx = (self.height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
        self.fy = self.fx
        self.cx = self.width / 2.0
        self.cy = self.height / 2.0

    # ---------- 世界 -> 像素 ----------
    def project(self, points):
        """世界点 (..., 3) -> (u, v, z)。z 是相机系深度；z<=0 表示在相机背后。"""
        p = np.asarray(points, dtype=float) - self.pos
        xc = p @ self.R[:, 0]
        yc = p @ self.R[:, 1]
        zc = p @ self.R[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.cx + self.fx * xc / zc
            v = self.cy + self.fy * yc / zc
        return u, v, zc

    # ---------- 像素 + 深度 -> 世界 ----------
    def unproject(self, u, v, depth):
        """(u, v) 像素坐标 + 相机系深度 depth(米) -> 世界点 (..., 3)。"""
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        d = np.asarray(depth, dtype=float)
        xc = (u - self.cx) / self.fx * d
        yc = (v - self.cy) / self.fy * d
        p_cam = np.stack([xc, yc, d], axis=-1)
        return self.pos + p_cam @ self.R.T

    # ---------- 整张图的像素中心坐标 ----------
    def pixel_grid(self):
        """返回 (U, V)，都是 (H, W) 的 float 数组，值是每个像素中心的连续坐标。"""
        u = np.arange(self.width, dtype=float) + 0.5
        v = np.arange(self.height, dtype=float) + 0.5
        return np.meshgrid(u, v)

    def ray_dirs(self):
        """每个像素的视线方向（世界系，未归一化：相机系 z 分量 = 1）。

        含义：像素 (i,j) 上、相机系深度为 d 的点 = pos + d * dirs[j, i]。
        所以「某平面的深度」= (平面 - pos) / dirs 的对应分量。
        """
        U, V = self.pixel_grid()
        d_cam = np.stack([(U - self.cx) / self.fx,
                          (V - self.cy) / self.fy,
                          np.ones_like(U)], axis=-1)
        return d_cam @ self.R.T

    def unproject_image(self, depth):
        """整张深度图 (H, W) -> 世界坐标点云 (H, W, 3)。"""
        depth = np.asarray(depth, dtype=float)
        if depth.shape != (self.height, self.width):
            raise ValueError("深度图尺寸 %s 与相机 %dx%d 不符"
                             % (depth.shape, self.width, self.height))
        U, V = self.pixel_grid()
        return self.unproject(U, V, depth)

    # ---------- 平面兜底：像素射线打到水平面 z=z_plane ----------
    def plane_grid(self, z_plane=0.0):
        """每个像素的视线打到水平面 z=z_plane 的交点 -> (Xw, Yw)，(H, W)。

        只用于「把模型给的像素落点换算成桌面坐标」这种平面场合；
        方块定位不用它（那是深度反投影干的活）。打到平面背后的像素返回 nan。
        """
        dirs = self.ray_dirs()
        dz = dirs[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z_plane - self.pos[2]) / dz
        hit = np.isfinite(t) & (t > 0)
        Xw = np.where(hit, self.pos[0] + t * dirs[..., 0], np.nan)
        Yw = np.where(hit, self.pos[1] + t * dirs[..., 1], np.nan)
        return Xw, Yw
