"""
工具函数模块

包含Ricker子波生成、2D平滑、MATLAB数据加载、模型初始化等功能。
对应MATLAB原始代码中的 ricker.m, smooth2a.m, pad.m 等函数。
"""

import numpy as np
import torch
from scipy.io import loadmat
from scipy.sparse import spdiags


def ricker_wavelet(f, dt, nt):
    """
    生成Ricker子波（对应MATLAB ricker.m）

    参数:
        f:  中心频率 (Hz)
        dt: 时间采样间隔 (s)
        nt: 时间采样点数

    返回:
        w:  Ricker子波, shape=(nt,)
        tw: 时间轴, shape=(nw,)
    """
    nw = int(2.2 / f / dt)
    nw = 2 * (nw // 2) + 1
    nc = nw // 2

    k = np.arange(1, nw + 1)
    alpha = (nc - k + 1) * f * dt * np.pi
    beta = alpha ** 2
    w0 = (1.0 - 2.0 * beta) * np.exp(-beta)

    w = np.zeros(nt)
    w[:len(w0)] = w0

    tw = np.arange(len(w)) * dt
    return w, tw


def smooth2d(matrix_in, nr, nc=None):
    """
    2D数组平滑（对应MATLAB smooth2a.m）

    使用矩形均值滤波器平滑2D数组，忽略NaN值。
    滤波器大小为 (2*Nr+1) x (2*Nc+1)。

    参数:
        matrix_in: 输入2D数组
        nr:        行方向平滑点数
        nc:        列方向平滑点数（默认等于nr）

    返回:
        matrix_out: 平滑后的2D数组
    """
    if nc is None:
        nc = nr

    matrix_in = np.array(matrix_in, dtype=np.float64)
    row, col = matrix_in.shape

    # 构建稀疏平滑矩阵
    # 注意: scipy.spdiags的data格式为(num_diags, length)，与MATLAB相反
    eL = spdiags(np.ones((2 * nr + 1, row)), np.arange(-nr, nr + 1), row, row).toarray()
    eR = spdiags(np.ones((2 * nc + 1, col)), np.arange(-nc, nc + 1), col, col).toarray()

    # 处理NaN
    A = np.isnan(matrix_in)
    matrix_in_copy = matrix_in.copy()
    matrix_in_copy[A] = 0

    # 计算非NaN元素个数用于归一化
    nrmlize = eL @ (~A).astype(float) @ eR
    nrmlize[A] = np.nan

    # 均值滤波
    matrix_out = eL @ matrix_in_copy @ eR
    matrix_out = matrix_out / nrmlize

    return matrix_out


def smooth2d_torch(matrix_in, nr, nc=None):
    """
    PyTorch版本的2D平滑（可微分）

    使用2D卷积实现均值滤波，支持自动微分。

    参数:
        matrix_in: 输入2D张量 (nz, nx)
        nr:        行方向平滑点数
        nc:        列方向平滑点数（默认等于nr）

    返回:
        平滑后的2D张量
    """
    if nc is None:
        nc = nr

    nz, nx = matrix_in.shape
    # 构建均值滤波核
    kernel_r = torch.ones(2 * nr + 1, 1, device=matrix_in.device) / (2 * nr + 1)
    kernel_c = torch.ones(1, 2 * nc + 1, device=matrix_in.device) / (2 * nc + 1)

    # 可分离卷积：先沿行平滑，再沿列平滑
    # 添加batch和channel维度
    x = matrix_in.unsqueeze(0).unsqueeze(0)

    # 沿行方向（dim=3, 即x方向）平滑
    x = torch.nn.functional.conv2d(
        x,
        kernel_c.unsqueeze(0).unsqueeze(0),
        padding=(0, nc)
    )
    # 沿列方向（dim=2, 即z方向）平滑
    x = torch.nn.functional.conv2d(
        x,
        kernel_r.unsqueeze(0).unsqueeze(0),
        padding=(nr, 0)
    )

    return x.squeeze(0).squeeze(0)


def create_boundary_taper(nz, nx, width=10):
    """
    创建边界渐变掩膜（taper），用于消除PML边界导致的虚假梯度

    MATLAB中通过pad()扩展模型 + block()提取内部梯度，天然排除了边界梯度。
    Python中deepwave的PML在模型内部施加阻尼，autograd对整个模型计算梯度，
    导致边缘梯度非物理。此掩膜将边缘梯度逐渐衰减到零，模拟MATLAB的行为。

    参数:
        nz:    模型行数（深度方向）
        nx:    模型列数（水平方向）
        width: 渐变宽度（网格点数），从边缘向内渐变

    返回:
        taper: 渐变掩膜, numpy数组 (nz, nx)，边缘为0，内部为1
    """
    taper = np.ones((nz, nx), dtype=np.float32)

    # 左右边界渐变
    for i in range(width):
        val = np.cos(np.pi / 2 * (width - i) / width) ** 2
        taper[:, i] = np.minimum(taper[:, i], val)
        taper[:, nx - 1 - i] = np.minimum(taper[:, nx - 1 - i], val)

    # 底部边界渐变
    for i in range(width):
        val = np.cos(np.pi / 2 * (width - i) / width) ** 2
        taper[nz - 1 - i, :] = np.minimum(taper[nz - 1 - i, :], val)

    # 顶部不渐变（自由表面在顶部，梯度在顶部是有效的）

    return taper


def load_mat_model(filepath, varname='model8_2'):
    """
    加载MATLAB .mat格式的模型文件

    参数:
        filepath: .mat文件路径
        varname:  变量名（默认'model8_2'）

    返回:
        model: S波速度模型, numpy数组 (nz, nx)
    """
    data = loadmat(filepath)
    if varname in data:
        return np.array(data[varname], dtype=np.float32)
    else:
        # 尝试查找第一个非元数据变量
        for key in data:
            if not key.startswith('__'):
                return np.array(data[key], dtype=np.float32)
        raise KeyError(f"Variable '{varname}' not found in file; available: {list(data.keys())}")


def init_vs_model(vs_true):
    """
    初始化S波速度模型（线性梯度，对应MATLAB SWD.m中的初始化）

    参数:
        vs_true: 真实S波速度模型 (nz, nx)

    返回:
        vs_init: 初始S波速度模型 (nz, nx)，从vsmin到vsmax的线性梯度
    """
    nz, nx = vs_true.shape
    vsmin = vs_true.min()
    vsmax = vs_true.max()

    vs_init = np.zeros((nz, nx), dtype=np.float32)
    for i in range(nx):
        vs_init[:, i] = np.linspace(vsmin, vsmax, nz)

    return vs_init


def calparam(vp, vs, den):
    """
    计算弹性参数（对应MATLAB calparam.m）

    参数:
        vp:  P波速度 (nz, nx)
        vs:  S波速度 (nz, nx)
        den: 密度 (nz, nx)

    返回:
        ca: lambda + 2*mu (nz, nx)
        cm: mu (nz, nx)
        cl: lambda (nz, nx)
    """
    ca = (vp ** 2) * den
    cm = (vs ** 2) * den
    cl = ca - 2 * cm
    return ca, cm, cl


def pad_model(p0, nbc, isfs=True, pad_top=1):
    """
    模型边界填充（对应MATLAB pad.m）

    为吸收边界条件扩展模型空间。

    参数:
        p0:      原始模型 (nz, nx)
        nbc:     边界层数
        isfs:    是否有自由表面
        pad_top: 顶部填充层数

    返回:
        p: 填充后的模型
    """
    # 左右填充
    p = np.concatenate([
        np.tile(p0[:, :1], (1, nbc)),
        p0,
        np.tile(p0[:, -1:], (1, nbc))
    ], axis=1)

    # 上下填充
    if isfs:
        p = np.concatenate([
            np.tile(p[:1, :], (pad_top, 1)),
            p,
            np.tile(p[-1:, :], (nbc, 1))
        ], axis=0)
    else:
        p = np.concatenate([
            np.tile(p[:1, :], (nbc, 1)),
            p,
            np.tile(p[-1:, :], (nbc, 1))
        ], axis=0)

    return p


def damp_circle(vmin, nzbc, nxbc, nbc, dx, isfs=True, pad_top=1):
    """
    计算圆形吸收边界阻尼系数（对应MATLAB damp_circle.m）

    参数:
        vmin:   最小速度
        nzbc:   填充后z方向网格数
        nxbc:   填充后x方向网格数
        nbc:    边界层数
        dx:     空间采样间隔
        isfs:   是否有自由表面
        pad_top: 顶部填充层数

    返回:
        damp: 阻尼系数矩阵 (nzbc, nxbc)
    """
    nz = nzbc - nbc - pad_top
    nx = nxbc - 2 * nbc

    a = (nbc - 1) * dx
    kappa = 3.0 * vmin * np.log(1e7) / (2.0 * a)

    # 一维阻尼数组
    damp1d = kappa * (np.arange(nbc) * dx / a) ** 2

    damp = np.zeros((nzbc, nxbc))

    # 左右边界
    for iz in range(pad_top, nz + pad_top):
        damp[iz, :nbc] = damp1d[::-1]
        damp[iz, nx + nbc:] = damp1d

    # 上下边界
    for ix in range(nbc, nx + nbc):
        if isfs:
            damp[:pad_top, ix] = 0.0
        else:
            damp[:pad_top, ix] = damp1d[::-1]
        damp[nzbc - nbc:, ix] = damp1d

    # 四个角
    if not isfs:
        # 左上角
        for iz in range(pad_top):
            for ix in range(nbc):
                dist = np.sqrt((ix - nbc - 1) ** 2 + (iz - pad_top - 1) ** 2)
                damp[iz, ix] = kappa * (dist / nbc) ** 2
        # 右上角
        for iz in range(pad_top):
            for ix in range(nx + nbc, nxbc):
                dist = np.sqrt((ix - nx - nbc) ** 2 + (iz - pad_top - 1) ** 2)
                damp[iz, ix] = kappa * (dist / nbc) ** 2

    # 左下角
    for iz in range(nz + pad_top + 1, nzbc):
        for ix in range(nbc):
            dist = np.sqrt((ix - nbc - 1) ** 2 + (iz - nz - pad_top) ** 2)
            damp[iz, ix] = kappa * (dist / nbc) ** 2

    # 右下角
    for iz in range(nz + pad_top + 1, nzbc):
        for ix in range(nx + nbc, nxbc):
            dist = np.sqrt((ix - nbc - nx) ** 2 + (iz - nz - pad_top) ** 2)
            damp[iz, ix] = kappa * (dist / nbc) ** 2

    return damp


def mat_to_numpy(filepath, varname='model8_2'):
    """
    MATLAB .mat数据格式转换工具

    将MATLAB .mat文件中的变量转换为numpy数组。
    支持v5和v7.3格式。

    参数:
        filepath: .mat文件路径
        varname:  变量名

    返回:
        numpy数组
    """
    try:
        data = loadmat(filepath)
        return np.array(data[varname], dtype=np.float32)
    except Exception:
        # 尝试v7.3格式 (HDF5)
        import h5py
        with h5py.File(filepath, 'r') as f:
            return np.array(f[varname], dtype=np.float32).T  # MATLAB HDF5存储为转置
