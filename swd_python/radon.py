"""
Radon变换与频散谱计算模块

实现可微分的线性Radon变换，用于从地震记录中提取频散谱。
所有操作使用PyTorch实现，支持自动微分。

对应MATLAB函数:
- RTr.m: 右侧Radon变换（正偏移距）
- RTl.m: 左侧Radon变换（负偏移距）

核心算法（与MATLAB RTr.m / RTl.m 完全一致）：
1. 从地震记录中提取共炮点道集（正/负偏移距）
2. 对道集进行FFT变换到频率域，转置使频率在行方向
3. 应用相移（线性Radon变换）将数据转换到(f, c)域
4. 计算频散谱的幅值
5. 对每个频率归一化

注意：MATLAB中is为1-based索引，Python中ishot为0-based索引。
关键映射：MATLAB M*is-M+1 (1-based) → Python M*ishot (0-based)
"""

import torch
import numpy as np


def _extract_traces_right(seismogram, ishot, m, M, offset_max, ng):
    """
    提取右侧（正偏移距）道集（对应MATLAB RTr.m中的道集提取）

    MATLAB原始代码（1-based索引）:
        nend = m + offset - 1 + M*is - M + 1;
        if nend > b, nend = b; end
        uxt = seismo_v1(:, (M*is-M+1)+m : nend);

    Python转换（0-based索引）:
        MATLAB的 (M*is-M+1) 是1-based的炮点对应检波器位置
        Python中对应 M*ishot（0-based）
        MATLAB的 nend 是1-based的列索引，Python中切片上界为 nend-1

    参数:
        seismogram:  地震记录 (nt, ng)
        ishot:       炮号（0-based）
        m:           最小偏移距偏移量
        M:           ds/dg（炮间距/检波器间距）
        offset_max:  最大偏移距（道数）
        ng:          总检波器数

    返回:
        uxt:    提取的道集 (nt, offset)
        x:      偏移距数组 (offset,)
        offset: 实际偏移距道数
    """
    # MATLAB: nend = m + offset - 1 + M*is - M + 1; if nend > b, nend = b; end
    # Python 0-based: nend_1based = m + offset_max - 1 + M*ishot + 1
    # 限制不超过 ng（1-based）
    nend_1based = m + offset_max - 1 + M * ishot + 1
    if nend_1based > ng:
        nend_1based = ng

    # MATLAB: start_1based = (M*is-M+1) + m
    # Python 0-based: start = M*ishot + m
    start_0based = M * ishot + m

    # 转换为0-based切片: seismogram[:, start_0based : nend_1based]
    # （Python切片不包含右端点，MATLAB包含右端点）
    if start_0based >= nend_1based:
        return None, None, 0

    uxt = seismogram[:, start_0based:nend_1based]
    offset = nend_1based - start_0based
    x = (m + np.linspace(0, offset - 1, offset))

    return uxt, x, offset


def _extract_traces_left(seismogram, ishot, m, M, offset_max, ng):
    """
    提取左侧（负偏移距）道集（对应MATLAB RTl.m中的道集提取）

    MATLAB原始代码（1-based索引）:
        nend = M*is - M + 1 - offset - m;
        if nend < 1, nend = 0; end
        uxt = fliplr(seismo_v1(:, nend+1 : round(M*is-M+1-m)));

    Python转换（0-based索引）:
        MATLAB的 (M*is-M+1) 是1-based的炮点对应检波器位置
        Python中对应 M*ishot + 1（1-based）或 M*ishot（0-based）

    参数:
        seismogram:  地震记录 (nt, ng)
        ishot:       炮号（0-based）
        m:           最小偏移距偏移量
        M:           ds/dg
        offset_max:  最大偏移距（道数）
        ng:          总检波器数

    返回:
        uxt:    提取并翻转的道集 (nt, offset)
        x:      偏移距数组 (offset,)
        offset: 实际偏移距道数
    """
    # MATLAB: nend_1based = M*is - M + 1 - offset - m; if nend_1based < 1, nend_1based = 0; end
    # Python: nend_1based = M*ishot + 1 - offset_max - m
    nend_1based = M * ishot + 1 - offset_max - m
    if nend_1based < 1:
        nend_1based = 0

    # MATLAB: end_1based = round(M*is - M + 1 - m)
    # Python: end_1based = M*ishot + 1 - m
    end_1based = M * ishot + 1 - m

    # MATLAB切片: seismo_v1(:, nend+1 : end_1based) 即 1-based [nend+1, end_1based]
    # Python 0-based: start_0based = nend_1based, end_0based = end_1based - 1 (不含)
    start_0based = nend_1based
    end_0based_exclusive = end_1based

    if start_0based >= end_0based_exclusive:
        return None, None, 0

    # 提取并翻转（对应MATLAB fliplr）
    if isinstance(seismogram, torch.Tensor):
        uxt = torch.flip(seismogram[:, start_0based:end_0based_exclusive], dims=[1])
    else:
        uxt = np.fliplr(seismogram[:, start_0based:end_0based_exclusive])

    offset = end_0based_exclusive - start_0based
    x = (m + np.linspace(0, offset - 1, offset))

    return uxt, x, offset


def _radon_transform_core(uxt, x, df, dt, np_vel, vmin, vmax, fmin, fmax, ds):
    """
    Radon变换核心计算（与MATLAB RTr.m / RTl.m 的Radon部分一致）

    MATLAB原始代码:
        ccn = fix(1/df/dt);
        d = fft(uxt,ccn,1); d=d.';
        lf = round(fmin/df)+1; nf = round(fmax/df)+1;
        pp = 1/(vmin:vmax)';   % np x 1
        ll0 = 1i*2*pi*df*(pp*x);  % np x offset
        for luoj = lf:nf
            l = exp(ll0*(luoj-1));
            mm(:,luoj) = l * d(:,luoj);
        end
        ml = abs(mm);
        for luoi = lf:nf
            ml(:,luoi) = ml(:,luoi)/max(ml(:,luoi));
        end
        ml = ml(:,lf:nf);

    参数:
        uxt:    地震道集 (nt, offset)
        x:      偏移距数组（网格点单位）, numpy (offset,)
        df:     频率采样间隔 (Hz)
        dt:     时间采样间隔 (s)
        np_vel: 相速度采样点数 (= vmax - vmin + 1)
        vmin:   最小相速度 (m/s)
        vmax:   最大相速度 (m/s)
        fmin:   最小频率 (Hz)
        fmax:   最大频率 (Hz)
        ds:     检波器间距 (m)

    返回:
        ml_norm: 归一化频散谱 (np_vel, npair)
        ml_raw:  未归一化频散谱 (np_vel, npair)
    """
    offset = uxt.shape[1]

    # FFT长度（对应MATLAB: ccn = fix(1/df/dt)）
    ccn = int(1.0 / df / dt)

    # FFT变换（沿时间轴=第0维）
    if isinstance(uxt, torch.Tensor):
        d = torch.fft.fft(uxt, n=ccn, dim=0)  # (ccn, offset)
    else:
        d = np.fft.fft(uxt, ccn, axis=0)  # (ccn, offset)

    # 频率范围索引（对应MATLAB: lf = round(fmin/df)+1; nf = round(fmax/df)+1）
    # MATLAB 1-based: lf到nf
    lf = int(round(fmin / df)) + 1   # 1-based
    nf = int(round(fmax / df)) + 1   # 1-based

    # 相速度倒数（对应MATLAB: pp = 1/(vmin:vmax)'）
    # np_vel = vmax - vmin + 1
    if isinstance(uxt, torch.Tensor):
        vel_range = torch.linspace(vmin, vmax, np_vel, dtype=uxt.dtype, device=uxt.device)
        pp = 1.0 / vel_range  # (np_vel,)
        x_real = torch.tensor(x * ds, dtype=uxt.dtype, device=uxt.device)  # (offset,)
    else:
        vel_range = np.linspace(vmin, vmax, np_vel)
        pp = 1.0 / vel_range  # (np_vel,)
        x_real = x * ds  # (offset,)

    # 相移矩阵（对应MATLAB: ll0 = 1i*2*pi*df*(pp*x)）
    # shape: (np_vel, offset)
    if isinstance(uxt, torch.Tensor):
        ll0 = 1j * 2 * np.pi * df * pp.unsqueeze(1) * x_real.unsqueeze(0)
    else:
        ll0 = 1j * 2 * np.pi * df * np.outer(pp, x_real)

    # 计算频散谱（向量化实现，消除Python for循环）
    # MATLAB: mm=zeros(np,nf); for luoj=lf:nf, mm(:,luoj)=l*d(:,luoj); end
    # 向量化：利用矩阵乘法的批量计算
    # ll0: (np_vel, offset), 频率索引 (lf-1) 到 (nf-1)
    # 相移矩阵: L = exp(ll0 * freq_idx), freq_idx shape: (npair, 1, 1)
    # d_slice: (npair, offset)
    if isinstance(uxt, torch.Tensor):
        # 提取所需频率范围的数据
        d_slice = d[lf - 1:nf, :]  # (npair, offset)

        # 构建频率索引 (npair, 1, 1)
        freq_idx = torch.arange(lf - 1, nf, dtype=uxt.dtype, device=uxt.device)
        freq_idx = freq_idx.reshape(-1, 1, 1)  # (npair, 1, 1)

        # 批量相移矩阵: exp(ll0 * freq_idx)
        # ll0: (np_vel, offset) -> (1, np_vel, offset)
        L_batch = torch.exp(ll0.unsqueeze(0) * freq_idx)  # (npair, np_vel, offset)

        # 批量矩阵乘法: L_batch @ d_slice
        # L_batch: (npair, np_vel, offset), d_slice: (npair, offset, 1)
        mm = torch.bmm(L_batch, d_slice.unsqueeze(-1)).squeeze(-1)  # (npair, np_vel)
        mm = mm.T  # (np_vel, npair)
    else:
        # numpy版本也向量化
        d_slice = d[lf - 1:nf, :]  # (npair, offset)
        freq_idx = np.arange(lf - 1, nf).reshape(-1, 1, 1)  # (npair, 1, 1)
        L_batch = np.exp(ll0[np.newaxis, :, :] * freq_idx)  # (npair, np_vel, offset)
        mm = np.einsum('pij,pj->ip', L_batch, d_slice)  # (np_vel, npair)

    # 计算幅值（对应MATLAB: ml = abs(mm)）
    # 注意：torch.abs()对复数张量可能导致autograd计算图断裂
    # 使用 (real^2 + imag^2).sqrt() 替代，数学等价但保证梯度可回传
    if isinstance(uxt, torch.Tensor):
        ml = (mm.real ** 2 + mm.imag ** 2).sqrt()
    else:
        ml = np.abs(mm)

    # 对每个频率归一化（对应MATLAB: ml(:,luoi) = ml(:,luoi)/max(ml(:,luoi))）
    # 注意：避免inplace操作，使用向量化的除法，保证autograd兼容
    if isinstance(uxt, torch.Tensor):
        col_maxes = ml.max(dim=0)[0].clamp(min=1e-12)  # (npair,)
        ml_norm = ml / col_maxes.unsqueeze(0)            # (np_vel, npair)
    else:
        col_maxes = ml.max(axis=0)
        col_maxes = np.maximum(col_maxes, 1e-12)
        ml_norm = ml / col_maxes[np.newaxis, :]

    # ml_norm: 归一化频散谱 (np_vel, npair)
    # ml_raw:  未归一化频散谱（用于反向传播，也保持可微分）
    return ml_norm, ml


def compute_dispersion_spectrum(seismogram, ishot, df, dt, np_vel, vmin, vmax,
                                fmin, fmax, ng, ds, offset_max, m, M, side='right'):
    """
    计算频散谱（对应MATLAB RTr.m / RTl.m，可微分版本）

    从地震记录中提取道集，然后进行Radon变换得到频散谱。

    参数:
        seismogram:  地震记录, torch.Tensor (nt, ng)
        ishot:       炮号（0-based）
        df:          频率采样间隔
        dt:          时间采样间隔
        np_vel:      相速度采样点数 (= vmax - vmin + 1)
        vmin:        最小相速度
        vmax:        最大相速度
        fmin:        最小频率
        fmax:        最大频率
        ng:          总检波器数
        ds:          检波器间距 (m)
        offset_max:  最大偏移距（道数）
        m:           最小偏移距偏移量
        M:           ds/dg
        side:        'right'（正偏移距）或'left'（负偏移距）

    返回:
        ml_norm:  归一化频散谱, torch.Tensor (np_vel, npair)
        ml_raw:   原始频散谱（用于反向传播）, torch.Tensor (np_vel, npair)
        info:     字典，包含反向传播所需的中间变量
    """
    if side == 'right':
        uxt, x, offset = _extract_traces_right(
            seismogram, ishot, m, M, offset_max, ng)
    else:
        uxt, x, offset = _extract_traces_left(
            seismogram, ishot, m, M, offset_max, ng)

    if uxt is None:
        npair = nf - lf + 1 if 'nf' in dir() else int(round((fmax - fmin) / df)) + 1
        ml_norm = torch.zeros(np_vel, npair, device=seismogram.device)
        ml_raw = torch.zeros(np_vel, npair, device=seismogram.device)
        info = {'valid': False}
        return ml_norm, ml_raw, info

    ml_norm, ml_raw = _radon_transform_core(
        uxt, x, df, dt, np_vel, vmin, vmax, fmin, fmax, ds)

    info = {
        'valid': True,
        'offset': offset,
        'side': side,
    }

    return ml_norm, ml_raw, info


def compute_dispersion_spectrum_numpy(seismogram, ishot, df, dt, np_vel, vmin, vmax,
                                      fmin, fmax, ng, ds, offset_max, m, M, side='right'):
    """
    计算频散谱（numpy版本，用于观测数据处理，不需要自动微分）

    参数与compute_dispersion_spectrum相同，但使用numpy实现。
    """
    if side == 'right':
        uxt, x, offset = _extract_traces_right(
            seismogram, ishot, m, M, offset_max, ng)
    else:
        uxt, x, offset = _extract_traces_left(
            seismogram, ishot, m, M, offset_max, ng)

    if uxt is None:
        npair = int(round((fmax - fmin) / df)) + 1
        return np.zeros((np_vel, npair)), 0

    ml_norm, ml_raw = _radon_transform_core(
        uxt, x, df, dt, np_vel, vmin, vmax, fmin, fmax, ds)

    data_len = offset
    return ml_norm, data_len
