"""
频散曲线拾取模块

实现四种频散曲线拾取方法：
1. SoftMax拾取（可微分）：原始SWD方法中的频散曲线拾取
2. Lp-Power归一化拾取（可微分）：基于Lp范数归一化的频散曲线拾取
3. 高斯矩估计拾取（可微分）：基于局部窗口能量加权平均的频散曲线拾取
4. FDC拾取（不可微分）：用于观测数据频散曲线的拾取

对应MATLAB函数:
- LHDispPick.m: 频散曲线拾取入口
- pickFDC1.m:   FDC方法拾取频散曲线
- ADWDgrad_1.m: SoftMax梯度计算（手动求导版本）
- pickFDC_LpNorm.m: Lp-Power归一化拾取
- pickFDC_Gaussian.m: 高斯矩估计拾取

三种可微方法的数学公式：

SoftMax方法:
    ml_N = softmax(ml^(1/40) * SoftArgNorm)
    cr_pre = sum(space_M * ml_N) + vmin

Lp-Power方法:
    ml_stretched = ml_norm / (c - (c-1) * ml_norm)
    weights = ml_stretched^p / sum(ml_stretched^p, dim=0)
    cr_pre = sum(v * weights, dim=0)

高斯矩估计方法:
    在峰值附近局部窗口内: cr_pre = sum(v * E) / sum(E)

其中:
    ml:     频散谱 (np_vel, npair)
    v:      相速度向量 (np_vel,)
    p:      Lp-Power的幂次参数（越大越接近argmax）
    cr_pre: 预测频散曲线（相速度值）

注意：MATLAB中idx为1-based索引，cr_pre = idx + vmin。
Python中fdc_pick也返回1-based索引，与MATLAB一致。
"""

import torch
import numpy as np
from scipy.signal import find_peaks


def softmax_dispersion_pick(ml, vmin, SoftArgNorm=1e4, space_M=None):
    """
    基于SoftMax的频散曲线拾取（可微分）

    对应MATLAB ADWDgrad_1.m中的SoftMax拾取逻辑。
    使用SoftMax函数将频散谱转换为概率分布，
    然后计算期望相速度作为拾取结果。

    参数:
        ml:          频散谱, torch.Tensor (np_vel, npair)
        vmin:        最小相速度偏移量（频散谱第一行对应的速度值）
        SoftArgNorm: SoftMax温度参数（越大越接近argmax）
        space_M:     速度索引矩阵, torch.Tensor (np_vel, npair)
                     默认为linspace(1, np_vel, np_vel)的列扩展（1-based）

    返回:
        cr_pre:  拾取的频散曲线（相速度值 = 索引 + vmin）, torch.Tensor (npair,)
        ml_N:    SoftMax权重, torch.Tensor (np_vel, npair)
    """
    np_vel, npair = ml.shape

    if space_M is None:
        # 1-based索引，与MATLAB一致：space_M = (1:np_vel)'
        space_M = torch.linspace(1, np_vel, np_vel, device=ml.device).unsqueeze(1).expand(-1, npair)

    # 对频散谱取1/40次幂（增强弱能量区域的可见性）
    # 对应MATLAB: mlr = (mlr).^(1/40)
    ml_pow = torch.pow(ml.clamp(min=1e-30), 1.0 / 40.0)

    # SoftMax归一化
    # 对应MATLAB: ml_Nr = softmax(mlr*SoftArgNorm)
    ml_N = torch.nn.functional.softmax(ml_pow * SoftArgNorm, dim=0)

    # 计算期望相速度索引
    # 对应MATLAB中 cr_pre = sum(space_M .* ml_N, 1) + vmin
    cr_pre = torch.sum(space_M * ml_N, dim=0) + vmin

    return cr_pre, ml_N


def lppower_dispersion_pick(ml, vmin, p=20, vel=None, contrast_c=5.0):
    """
    基于Lp-Power归一化的频散曲线拾取（可微分）

    对应MATLAB pickFDC_LpNorm.m。

    核心公式:
        1. 逐频率归一化: ml_norm(j) = ml(j) / max(ml(:,j))
        2. 有理对比度拉伸: ml_stretched = ml_norm / (c - (c-1) * ml_norm)
        3. Lp-Power权重: weights(j) = ml_stretched(j)^p / sum(ml_stretched(:,j)^p)
        4. 加权求和: cr_pre = sum(v * weights)

    原理：
    - 逐频率归一化确保每个频率分量的数值范围一致，避免不同频率间
      能量差异导致某些频率的权重过大或过小
    - 有理对比度拉伸：低频区宽峰归一化后肩部值接近1（如0.95、0.98），
      x^p对接近1的值抑制力极弱。有理函数 f(x)=x/(c-(c-1)x) 将肩部值
      大幅拉低（0.98→0.91, 0.95→0.79），使后续幂次能有效抑制肩部权重，
      峰值保持为1不受影响。c越大拉伸越强，c=1时无拉伸。
      相比幂次拉伸 1-(1-x)^α，有理拉伸的导数处处有界（f'(1)=c），
      不会在峰值处梯度发散，L-BFGS的Hessian近似更准确
    - 取p次幂使高能量区域权重更集中，p越大越接近argmax
    - 整个流程完全可微：归一化、有理函数、幂运算、求和均为可微操作

    与SoftMax方法的区别：
    - SoftMax: ml^(1/40) → softmax(· * SoftArgNorm)，1/40压缩+温度缩放
    - Lp-Power: 有理拉伸 → (·)^p → 归一化，幂次p直接控制锐度

    参数:
        ml:          频散谱, torch.Tensor (np_vel, npair)
        vmin:        最小相速度值（频散谱第一行对应的速度）
        p:           幂次参数（越大越接近argmax，建议范围5~50）
        vel:         相速度向量, torch.Tensor (np_vel,)
                     默认为 linspace(vmin, vmax, np_vel)
        contrast_c:  有理对比度拉伸参数（c>1，c越大拉伸越强，c=1无拉伸，默认5）

    返回:
        cr_pre:  拾取的频散曲线（相速度值）, torch.Tensor (npair,)
        weights: Lp-Power权重, torch.Tensor (np_vel, npair)
    """
    np_vel, npair = ml.shape

    if vel is None:
        vel = torch.linspace(vmin, vmin + np_vel - 1, np_vel,
                             device=ml.device, dtype=ml.dtype)

    # 1. 逐频率归一化：每个频率列除以其最大值
    #    目的：消除不同频率间能量差异，使所有频率的谱值在[0,1]范围内
    ml_clamped = ml.clamp(min=1e-30)
    ml_max = ml_clamped.max(dim=0, keepdim=True)[0]  # (1, npair)
    ml_norm = ml_clamped / ml_max.clamp(min=1e-30)    # (np_vel, npair), 范围[0,1]

    # 2. 有理对比度拉伸: ml_stretched = ml_norm / (c - (c-1) * ml_norm)
    #    将接近1的肩部值大幅拉低，峰值保持为1，零值保持为0
    #    例：c=5时, 0.98→0.91, 0.95→0.79, 1.0→1.0
    #    导数: f'(x) = c / (c - (c-1)*x)^2，处处有界
    #    峰值处: f'(1) = c（有限，可控），远肩处: f'(0) = 1/c
    #    相比幂次拉伸 1-(1-x)^α，梯度从峰值到远肩变化平缓，
    #    L-BFGS的Hessian近似更准确，线搜索更高效
    if contrast_c != 1.0:
        ml_stretched = ml_norm / (contrast_c - (contrast_c - 1.0) * ml_norm)
    else:
        ml_stretched = ml_norm

    # 3. 对拉伸后的频散谱取p次幂
    #    p越大，高能量区域权重越集中，拾取越接近argmax
    ml_pow = torch.pow(ml_stretched, p)

    # 4. 归一化为权重：每列除以该列的和
    sum_pow = ml_pow.sum(dim=0, keepdim=True).clamp(min=1e-30)
    weights = ml_pow / sum_pow

    # 5. 加权求和得到频散曲线
    cr_pre = (vel.unsqueeze(1) * weights).sum(dim=0)

    return cr_pre, weights


def gaussian_dispersion_pick(ml, vmin, half_window=10, vel=None):
    """
    基于高斯矩估计的频散曲线拾取（可微分）

    对应MATLAB pickFDC_Gaussian.m。

    核心公式:
        在峰值附近局部窗口内:
        cr_pre(ω) = sum(v * E) / sum(E)

    原理：先找到每个频率的峰值位置，然后在峰值附近取一个局部窗口，
    在窗口内做能量加权平均（一阶矩估计）。相比Lp-Power，
    它只在局部窗口内计算，对远离峰值的噪声更不敏感。

    注意：此实现使用soft argmax确定峰值位置，保持可微分性。

    参数:
        ml:           频散谱, torch.Tensor (np_vel, npair)
        vmin:         最小相速度值
        half_window:  局部窗口半宽（速度点数）
        vel:          相速度向量, torch.Tensor (np_vel,)

    返回:
        cr_pre:  拾取的频散曲线（相速度值）, torch.Tensor (npair,)
        weights: 局部窗口内的归一化权重, torch.Tensor (np_vel, npair)
    """
    np_vel, npair = ml.shape

    if vel is None:
        vel = torch.linspace(vmin, vmin + np_vel - 1, np_vel,
                             device=ml.device, dtype=ml.dtype)

    # 使用soft argmax确定峰值位置（可微分）
    # 对频散谱取较大幂次后softmax，近似argmax
    ml_pow = torch.pow(ml.clamp(min=1e-30), 10.0)
    peak_weights = torch.nn.functional.softmax(ml_pow * 100, dim=0)  # (np_vel, npair)

    # 计算峰值位置（连续值，可微分）
    idx_peak = (torch.arange(np_vel, device=ml.device, dtype=ml.dtype).unsqueeze(1)
                * peak_weights).sum(dim=0)  # (npair,)

    # 构建高斯窗口掩码（以峰值为中心）
    # 使用高斯函数作为窗口权重，保持可微分性
    idx_all = torch.arange(np_vel, device=ml.device, dtype=ml.dtype).unsqueeze(1)  # (np_vel, 1)
    sigma = half_window / 2.0
    # 高斯窗口: exp(-(idx - idx_peak)^2 / (2*sigma^2))
    gaussian_mask = torch.exp(-0.5 * ((idx_all - idx_peak.unsqueeze(0)) / sigma) ** 2)  # (np_vel, npair)

    # 在窗口内做能量加权平均
    ml_masked = ml * gaussian_mask  # (np_vel, npair)
    sum_E = ml_masked.sum(dim=0, keepdim=True).clamp(min=1e-30)  # (1, npair)
    weights = ml_masked / sum_E  # (np_vel, npair)

    # 加权求和
    cr_pre = (vel.unsqueeze(1) * weights).sum(dim=0)  # (npair,)

    return cr_pre, weights


def compute_swd_loss(ml_pred, cr_obs, vmin, method='softmax', **kwargs):
    """
    计算SWD反演的目标函数（可微分）

    支持三种可微分的频散曲线拾取方法：
    - 'softmax': 原始SoftMax方法
    - 'lppower': Lp-Power归一化方法
    - 'gaussian': 高斯矩估计方法

    参数:
        ml_pred:  预测频散谱, torch.Tensor (np_vel, npair)
        cr_obs:   观测频散曲线（相速度值）, torch.Tensor (npair,)
        vmin:     最小相速度值
        method:   拾取方法 ('softmax', 'lppower', 'gaussian')
        **kwargs: 各方法的额外参数
            SoftMax方法: SoftArgNorm (默认1e4), space_M
            Lp-Power方法: p (默认20), vel, contrast_c (默认5)
            高斯矩估计方法: half_window (默认10), vel

    返回:
        loss:    目标函数值（标量）
        cr_pred: 预测频散曲线
    """
    if method == 'softmax':
        SoftArgNorm = kwargs.get('SoftArgNorm', 1e4)
        space_M = kwargs.get('space_M', None)
        cr_pred, _ = softmax_dispersion_pick(ml_pred, vmin, SoftArgNorm, space_M)
    elif method == 'lppower':
        p = kwargs.get('p', 20)
        vel = kwargs.get('vel', None)
        contrast_c = kwargs.get('contrast_c', 5.0)
        cr_pred, _ = lppower_dispersion_pick(ml_pred, vmin, p, vel, contrast_c)
    elif method == 'gaussian':
        half_window = kwargs.get('half_window', 10)
        vel = kwargs.get('vel', None)
        cr_pred, _ = gaussian_dispersion_pick(ml_pred, vmin, half_window, vel)
    else:
        raise ValueError(f"Unknown picking method: {method}; use 'softmax', 'lppower' or 'gaussian'")

    # 目标函数：预测与观测频散曲线的MSE
    # 对应MATLAB: res = mean((cr_pre - cr_0).^2)
    # 注意：MATLAB中ADWDgrad_1.m有 grad_outputr(grad_outputr==0)=1 的零梯度替换
    # 在autograd中，当diff=0时梯度自然为0，这在实际中极少发生（浮点精度）
    diff = cr_pred - cr_obs
    loss = torch.mean(diff ** 2)

    return loss, cr_pred


def fdc_pick(ml, ini=10, fg=2, lfg=4):
    """
    FDC方法拾取频散曲线（不可微分，用于观测数据）

    对应MATLAB pickFDC1.m。
    使用峰值追踪方法从频散谱中拾取频散曲线。

    注意：返回的idx为1-based索引（与MATLAB一致），
    实际相速度 = idx + vmin。

    MATLAB原始代码（1-based索引）:
        idx = zeros(b,1);
        idx(lp) = argmax(ml(:, lp));
        向左追踪: for i = lp-1:-1:1
            找上界: findpeaks(-ml(idx(i+1):a, i)) → dvmax
            找下界: findpeaks(-ml(1:idx(i+1), i)) → dvmin
            区间突增判据: qujian(i) > lfg * qujian(i+1)
        向右追踪: for i = lp+1:b
            类似逻辑
        插值: idxc = interp1(que, idx(que), 1:b, 'linear', 'nearest')

    参数:
        ml:   频散谱, numpy数组 (np_vel, npair)，1-based索引约定
        ini:  起始频率索引（1-based）
        fg:   向右搜索区间突增容忍倍数
        lfg:  向左搜索区间突增容忍倍数

    返回:
        cr_0: 拾取的频散曲线（1-based速度索引）, numpy数组 (npair,)
    """
    a, b = ml.shape

    # 所有索引使用1-based（与MATLAB一致）
    idx = np.zeros(b, dtype=int)       # 速度索引（1-based）
    dvmax = np.zeros(b, dtype=int)     # 搜索上界
    dvmin = np.zeros(b, dtype=int)     # 搜索下界
    qujian = np.full(b, np.nan)        # 搜索区间宽度
    chazhi = np.ones(b)                # 标记：1=真实拾取，0=沿用前值

    # 在起始频率处找最大值（1-based索引）
    # MATLAB: idx(lp) = find(ml(:,lp)==max(ml(:,lp)),1)
    # Python: argmax返回0-based，+1转为1-based
    idx[ini - 1] = np.argmax(ml[:, ini - 1]) + 1  # 转为1-based

    # 向左追踪（i从ini-1递减到1，1-based）
    for i in range(ini - 1, 0, -1):
        # Python数组索引：i-1为0-based
        i0 = i - 1  # 0-based
        i1 = i      # 1-based (右侧相邻点)
        i1_0 = i    # 0-based (右侧相邻点)

        if idx[i1_0] == a:
            idx[i0] = a
            dvmax[i0] = dvmax[i1_0]
            dvmin[i0] = dvmin[i1_0]
        else:
            # 找上边界：在ml(idx(i+1):a, i)中找负数的峰（即正数的谷）
            # MATLAB: [~,mlmax]=findpeaks(-ml(idx(i+1):a,i)); dvmax=idx(i+1)+min(mlmax)
            # Python 0-based: ml[idx[i1_0]-1 : a, i0] （idx是1-based，转0-based需-1）
            if idx[i1_0] > a - 3:
                dvmax[i0] = a
            else:
                seg = -ml[idx[i1_0] - 1:a, i0]  # 0-based切片
                peaks, _ = find_peaks(seg)
                if len(peaks) == 0:
                    dvmax[i0] = a
                else:
                    # peaks是0-based相对于seg的索引
                    # MATLAB: dvmax = idx(i+1) + min(mlmax) - 1 (因为MATLAB findpeaks返回1-based)
                    # 但这里peaks是0-based，所以 dvmax = idx(i+1) + min(peaks) + 1 - 1
                    dvmax[i0] = idx[i1_0] + min(peaks)

            # 找下边界：在ml(1:idx(i+1), i)中找负数的峰
            # MATLAB: [~,mlmin]=findpeaks(-ml(1:idx(i+1),i)); dvmin=max(mlmin)
            if idx[i1_0] < 3:
                dvmin[i0] = 1
            else:
                seg = -ml[0:idx[i1_0], i0]  # 0-based切片 (0到idx-1)
                peaks, _ = find_peaks(seg)
                if len(peaks) == 0:
                    dvmin[i0] = 1
                else:
                    # peaks是0-based，MATLAB返回1-based
                    # MATLAB: dvmin = max(mlmin)，mlmin是1-based
                    # Python: dvmin = max(peaks) + 1（转1-based）
                    dvmin[i0] = max(peaks) + 1

            qujian[i0] = dvmax[i0] - dvmin[i0]

            # 区间突增判据
            if not np.isnan(qujian[i1_0]) and qujian[i0] > lfg * qujian[i1_0]:
                idx[i0] = idx[i1_0]
                chazhi[i0] = 0
                dvmax[i0] = dvmax[i1_0]
                dvmin[i0] = dvmin[i1_0]
                qujian[i0] = dvmax[i0] - dvmin[i0]
            else:
                # 在[dvmin, dvmax]范围内取最大值
                # MATLAB: [~,id_max]=max(ml(dvmin(i):dvmax(i),i)); idx(i)=dvmin(i)+id_max-1
                seg = ml[dvmin[i0] - 1:dvmax[i0], i0]  # 0-based切片
                id_max = np.argmax(seg)  # 0-based
                idx[i0] = dvmin[i0] + id_max  # 1-based

    # 向右追踪（i从ini+1到b，1-based）
    for i in range(ini + 1, b + 1):
        i0 = i - 1  # 0-based
        i_prev_0 = i - 2  # 0-based (左侧相邻点)

        # 找上边界
        if idx[i_prev_0] > a - 3:
            dvmax[i0] = a
        else:
            seg = -ml[idx[i_prev_0] - 1:a, i0]
            peaks, _ = find_peaks(seg)
            if len(peaks) == 0:
                dvmax[i0] = a
            else:
                dvmax[i0] = idx[i_prev_0] + min(peaks)

        # 找下边界
        if idx[i_prev_0] < 3:
            dvmin[i0] = 1
        else:
            seg = -ml[0:idx[i_prev_0], i0]
            peaks, _ = find_peaks(seg)
            if len(peaks) == 0:
                dvmin[i0] = 1
            else:
                dvmin[i0] = max(peaks) + 1

        qujian[i0] = dvmax[i0] - dvmin[i0]

        # 区间突增判据
        if not np.isnan(qujian[i_prev_0]) and qujian[i0] > fg * qujian[i_prev_0]:
            idx[i0] = idx[i_prev_0]
            chazhi[i0] = 0
            dvmax[i0] = dvmax[i_prev_0]
            dvmin[i0] = dvmin[i_prev_0]
            qujian[i0] = dvmax[i0] - dvmin[i0]
        else:
            seg = ml[dvmin[i0] - 1:dvmax[i0], i0]
            id_max = np.argmax(seg)
            idx[i0] = dvmin[i0] + id_max

    # 插值填补空缺（对应MATLAB: idxc = interp1(que, idx(que), 1:b)）
    que = np.where(chazhi == 1)[0]  # 0-based
    if len(que) > 1:
        # idx[que]是1-based索引，插值到所有频率点
        idxc = np.interp(np.arange(b), que, idx[que].astype(float))
        cr_0 = np.round(idxc).astype(int)
    else:
        cr_0 = idx

    # 限制范围（1-based，最小为1，最大为a）
    cr_0 = np.clip(cr_0, 1, a)

    return cr_0


def argmax_pick(ml, vmin):
    """
    简单argmax拾取频散曲线（不可微分）

    对应MATLAB LHDispPick.m中method==2的情况。
    MATLAB: [~,p_max] = max(ml); cr_pre = p_max + vmin;
    p_max是1-based索引。

    参数:
        ml:   频散谱, numpy数组 (np_vel, npair)
        vmin: 最小相速度偏移量

    返回:
        cr_0: 拾取的频散曲线（相速度值 = 1-based索引 + vmin）, numpy数组 (npair,)
    """
    p_max = np.argmax(ml, axis=0) + 1  # 0-based转1-based
    cr_0 = p_max + vmin
    return cr_0


def lh_disp_pick(ml, vmin, cr_0_init, method=1, ini=10):
    """
    频散曲线拾取入口函数（对应MATLAB LHDispPick.m）

    MATLAB: cr_pre = idx' + vmin; res = mean((cr_pre - cr_0).^2);

    参数:
        ml:        频散谱, numpy数组 (np_vel, npair)
        vmin:      最小相速度偏移量
        cr_0_init: 初始/参考频散曲线（相速度值）
        method:    拾取方法（1=FDC, 2=argmax）
        ini:       FDC方法起始频率索引（1-based）

    返回:
        res:    残差（MSE）
        cr_pre: 拾取的频散曲线（相速度值 = 索引 + vmin）
    """
    if method == 1:
        idx = fdc_pick(ml, ini, 2, 4)
        cr_pre = idx + vmin
    else:
        cr_pre = argmax_pick(ml, vmin)

    res = np.mean((cr_pre - cr_0_init) ** 2)
    return res, cr_pre
