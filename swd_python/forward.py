"""
正演模拟模块

使用deepwave库实现弹性波正演模拟，替代原始MATLAB代码中的
staggerfd_eigen（交错网格有限差分）和e2drtm_eigen（逆时偏移）。

核心思路：
- MATLAB原始代码使用C++加速的交错网格有限差分进行正演
- Python版本使用deepwave的elastic传播器，支持PyTorch自动微分
- deepwave内部使用C-PML吸收边界条件（替代原始的阻尼圆边界）
- deepwave使用improved vacuum method实现自由表面

边界处理（与MATLAB pad()函数一致）：
- MATLAB通过pad()将模型边界值复制nbc层，PML/阻尼作用在填充区域
- Python通过F.pad(mode='replicate')实现相同的边界填充
- 填充后PML在填充区域施加，原始模型边界梯度不受PML影响
- 对应MATLAB中 pad.m + damp_circle.m 的组合效果

对应MATLAB函数:
- staggerfd_eigen.m / eigen_staggerfd_single.cpp: 正演
- e2drtm_eigen.m / eigen_e2drtm_single.cpp: 逆时偏移（RTM）
- calparam.m: 弹性参数计算
- pad.m: 模型边界填充
- damp_circle.m: 吸收边界阻尼

deepwave Elastic API要点:
- 输入模型参数: lambda, mu, buoyancy (需通过vpvsrho_to_lambmubuoyancy转换)
- 源/检波器位置: torch.long类型, 格式为(dim0, dim1), dim0=深度, dim1=水平
- 源类型: source_amplitudes_y (y方向力源=垂直), source_amplitudes_x (x方向力源=水平)
- 自由表面: 通过将模型顶部参数设为0实现(improved vacuum method)
- PML宽度: 列表格式 [top, bottom, left, right], 自由表面侧设为0
- 返回值: 列表, 接收数据在[-3](vy)和[-2](vx)位置
"""

import torch
import torch.nn.functional as F
import numpy as np
import deepwave


def elastic_forward(vs, dx, dt, source_locations_y, receiver_locations_y,
                    source_amplitudes_y, vp_vs_ratio=1.732, rho=None,
                    pml_width=20, free_surface=True, accuracy=4,
                    receiver_locations_x=None, pml_freq=None, vp_fixed=None,
                    pad_width=0, max_vel=None, *, forward_callback=None, callback_frequency=1,
                    model_gradient_sampling_interval=1):
    """
    弹性波正演模拟（对应MATLAB staggerfd_eigen.m）

    使用deepwave的elastic传播器进行2D弹性波正演模拟。
    该函数是可微分的，支持PyTorch自动微分。

    边界处理：
    当pad_width > 0时，先对模型进行边界填充（复制边界值），
    再传入deepwave。PML作用在填充区域，原始模型边界梯度不受PML影响。
    这与MATLAB中pad() + damp_circle()的处理方式一致。

    参数:
        vs:                    S波速度模型, torch.Tensor (nz, nx)
        dx:                    空间采样间隔 (m)
        dt:                    时间采样间隔 (s)
        source_locations_y:    y方向(垂直)震源位置, torch.Tensor (n_shots, n_sources, 2)
        source_amplitudes_y:   y方向震源振幅, torch.Tensor (n_shots, n_sources, nt)
        vp_vs_ratio:           Vp/Vs比值
        rho:                   密度模型
        pml_width:             PML吸收边界宽度
        free_surface:          是否启用自由表面
        accuracy:              有限差分精度阶数
        receiver_locations_x:  x方向检波器位置（可选）
        pml_freq:              PML参考频率
        vp_fixed:              固定P波速度模型（可选）
        pad_width:             模型边界填充宽度（网格点数），对应MATLAB的nbc参数
                               填充方式为边界值复制（replicate），与MATLAB pad()一致
                               默认0（不填充，PML直接作用在模型边界）

    返回:
        receiver_y: y方向(垂直)接收记录
        receiver_x: x方向(水平)接收记录
    """
    device = vs.device

    # 计算P波速度
    if vp_fixed is not None:
        vp = vp_fixed
    else:
        vp = vs * vp_vs_ratio

    # A scalar specifies uniform solid density in kg/m³.
    if rho is None:
        rho = 2000.0
    if np.isscalar(rho):
        if not np.isfinite(rho) or rho <= 0:
            raise ValueError("Solid density must be positive and finite")
        rho = torch.full_like(vs, float(rho))

    # 边界填充（对应MATLAB pad()函数）
    # MATLAB: 左右各复制nbc列，底部复制nbc行，顶部根据自由表面决定
    # 填充后PML在填充区域施加，原始模型边界梯度不受PML影响
    #
    # 关键：填充区域必须从计算图中分离（detach），否则F.pad(mode='replicate')
    # 的反向传播会将所有填充位置的梯度累加回边缘像素，导致边缘梯度异常放大。
    # 例如：左边缘像素被复制10次填充，反向传播时该像素接收11倍梯度。
    # 正确做法：梯度只通过原始模型区域回传，填充区域不贡献梯度
    # （等价于MATLAB中 .block(pad_top+1, nbc, nz, nx) 只提取内部梯度）
    if pad_width > 0:
        nz, nx = vs.shape
        pad_top = 0 if free_surface else pad_width
        new_nz = nz + pad_top + pad_width
        new_nx = nx + 2 * pad_width

        # 创建填充后的张量，原始区域保留计算图，填充区域detach
        def pad_with_detached(tensor, pad_top, pad_width, new_nz, new_nx):
            result = torch.zeros(new_nz, new_nx, dtype=tensor.dtype, device=tensor.device)
            # 原始区域：保留计算图（梯度回传到vs_param）
            result[pad_top:pad_top + nz, pad_width:pad_width + nx] = tensor
            # 填充区域：detach，不贡献梯度到边缘像素
            # 必须在原始区域赋值之后，用result中的边界值来填充
            with torch.no_grad():
                # 左右填充（使用result中已赋值的列）
                result[:, :pad_width] = result[:, pad_width:pad_width + 1].detach()
                result[:, pad_width + nx:] = result[:, pad_width + nx - 1:pad_width + nx].detach()
                # 顶部填充（使用result中已赋值的行，此时左右已填充，宽度正确）
                if pad_top > 0:
                    result[:pad_top, :] = result[pad_top:pad_top + 1, :].detach()
                # 底部填充
                result[pad_top + nz:, :] = result[pad_top + nz - 1:pad_top + nz, :].detach()
            return result

        vs = pad_with_detached(vs, pad_top, pad_width, new_nz, new_nx)
        vp = pad_with_detached(vp, pad_top, pad_width, new_nz, new_nx)
        rho = pad_with_detached(rho, pad_top, pad_width, new_nz, new_nx)

        # 调整源/检波器位置（偏移pad_width/pad_top）
        source_locations_y = source_locations_y.clone()
        source_locations_y[..., 0] += pad_top   # depth
        source_locations_y[..., 1] += pad_width  # horizontal

        receiver_locations_y = receiver_locations_y.clone()
        receiver_locations_y[..., 0] += pad_top
        receiver_locations_y[..., 1] += pad_width

        if receiver_locations_x is not None:
            receiver_locations_x = receiver_locations_x.clone()
            receiver_locations_x[..., 0] += pad_top
            receiver_locations_x[..., 1] += pad_width

    # 自由表面处理：improved vacuum method
    # 将模型顶部（第0行）的参数设为0，实现自由表面
    if free_surface:
        zeros_row = torch.zeros(1, vs.shape[1], device=device, dtype=vs.dtype)
        vp = torch.cat([zeros_row, vp[1:]], dim=0)
        vs = torch.cat([zeros_row, vs[1:]], dim=0)
        rho = torch.cat([zeros_row, rho[1:]], dim=0)

    # 将vp, vs, rho转换为deepwave内部参数: lambda, mu, buoyancy
    lam, mu, buoyancy = deepwave.common.vpvsrho_to_lambmubuoyancy(vp, vs, rho)

    # 处理PML宽度
    if isinstance(pml_width, int):
        if free_surface:
            pml_w = [0, pml_width, pml_width, pml_width]
        else:
            pml_w = pml_width
    else:
        pml_w = pml_width

    # 构建调用参数
    kwargs = {
        'grid_spacing': dx,
        'dt': dt,
        'source_amplitudes_y': source_amplitudes_y,
        'source_locations_y': source_locations_y,
        'receiver_locations_y': receiver_locations_y,
        'accuracy': accuracy,
        'pml_width': pml_w,
    }

    if receiver_locations_x is not None:
        kwargs['receiver_locations_x'] = receiver_locations_x

    if pml_freq is not None:
        kwargs['pml_freq'] = pml_freq

    if max_vel is not None:
        kwargs['max_vel'] = max_vel
    if model_gradient_sampling_interval != 1:
        kwargs['model_gradient_sampling_interval'] = model_gradient_sampling_interval
    if forward_callback is not None:
        kwargs['forward_callback'] = forward_callback
        kwargs['callback_frequency'] = callback_frequency

    # 调用deepwave elastic传播器
    out = deepwave.elastic(lam, mu, buoyancy, **kwargs)

    receiver_y = out[-2]
    receiver_x = out[-1] if receiver_locations_x is not None else None

    return receiver_y, receiver_x


def elastic_forward_single_shot(vs, dx, dt, sx, sz, gx, gz, source_wavelet,
                                vp_vs_ratio=1.732, rho=None,
                                pml_width=20, free_surface=True, accuracy=4,
                                pml_freq=None, vp_fixed=None, pad_width=0, max_vel=None, *,
                                forward_callback=None, callback_frequency=1):
    """
    单炮弹性波正演模拟（简化接口）

    对应MATLAB中 parfor is=1:ns 循环内的单炮正演调用:
    [~,seismo_v,wavefield_gradient]=staggerfd_eigen(is,nbc,nt,dtx,dx,dt,
        sx(is),sz(is),gx,gz,s,vp,vs,isfs,fd_order,source_type,parameter_type,nt_wf)

    参数:
        vs:              S波速度模型, torch.Tensor (nz, nx)
        dx:              空间采样间隔 (m)
        dt:              时间采样间隔 (s)
        sx:              震源x坐标（网格点索引，0-based）
        sz:              震源z坐标（网格点索引，0-based）
        gx:              检波器x坐标数组（网格点索引，0-based）
        gz:              检波器z坐标数组（网格点索引，0-based）
        source_wavelet:  震源子波, torch.Tensor (nt,)
        vp_vs_ratio:     Vp/Vs比值
        rho:             密度模型
        pml_width:       PML宽度
        free_surface:    是否启用自由表面
        accuracy:        FD精度阶数
        pml_freq:        PML参考频率
        vp_fixed:        固定P波速度模型（可选）
        pad_width:       模型边界填充宽度（对应MATLAB nbc）

    返回:
        seismo_u: 水平位移记录, torch.Tensor (nt, ng)
        seismo_w: 垂直位移记录, torch.Tensor (nt, ng)
    """
    device = vs.device
    nt = source_wavelet.shape[0]
    ng = len(gx)

    # 构建deepwave格式的输入
    source_locations_y = torch.tensor(
        [[sz, sx]], dtype=torch.long, device=device
    ).unsqueeze(0)  # (1, 1, 2)

    receiver_locations_y = torch.zeros(
        1, ng, 2, dtype=torch.long, device=device
    )
    receiver_locations_y[0, :, 0] = torch.tensor(gz, dtype=torch.long, device=device)
    receiver_locations_y[0, :, 1] = torch.tensor(gx, dtype=torch.long, device=device)

    receiver_locations_x = receiver_locations_y.clone()

    source_amplitudes_y = source_wavelet.reshape(1, 1, -1).to(device)

    # 运行正演
    receiver_y, receiver_x = elastic_forward(
        vs, dx, dt,
        source_locations_y, receiver_locations_y,
        source_amplitudes_y,
        vp_vs_ratio=vp_vs_ratio, rho=rho,
        pml_width=pml_width, free_surface=free_surface,
        accuracy=accuracy,
        receiver_locations_x=receiver_locations_x,
        pml_freq=pml_freq,
        vp_fixed=vp_fixed,
        pad_width=pad_width, max_vel=max_vel,
        forward_callback=forward_callback, callback_frequency=callback_frequency,
    )

    # deepwave输出: (n_shots, n_receivers, nt)
    # 转换为MATLAB格式: (nt, ng)
    seismo_w = receiver_y.squeeze(0).T  # 垂直分量 (nt, ng)
    seismo_u = receiver_x.squeeze(0).T if receiver_x is not None else torch.zeros_like(seismo_w)

    return seismo_u, seismo_w


def generate_observed_data(vs_true, dx, dt, sx_list, sz_list, gx, gz,
                           source_wavelet, vp_vs_ratio=1.732, rho=None,
                           pml_width=20, free_surface=True, accuracy=4,
                           pml_freq=None, device=None, pad_width=0):
    """
    生成观测数据（对应MATLAB中的正演模拟步骤）

    使用真实速度模型生成所有炮的观测地震记录。

    参数:
        vs_true:       真实S波速度模型
        dx, dt:        空间和时间采样间隔
        sx_list:       震源x坐标列表
        sz_list:       震源z坐标列表
        gx:            检波器x坐标数组
        gz:            检波器z坐标数组
        source_wavelet: 震源子波
        vp_vs_ratio:   Vp/Vs比值
        rho:           密度模型
        pml_width:     PML宽度
        free_surface:  是否启用自由表面
        accuracy:      FD精度阶数
        pml_freq:      PML参考频率
        device:        计算设备
        pad_width:     模型边界填充宽度

    返回:
        seismo_data: 观测地震记录字典
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if isinstance(vs_true, np.ndarray):
        vs_true_t = torch.tensor(vs_true, dtype=torch.float32, device=device)
    else:
        vs_true_t = vs_true.clone().to(device)

    if isinstance(source_wavelet, np.ndarray):
        source_wavelet_t = torch.tensor(source_wavelet, dtype=torch.float32, device=device)
    else:
        source_wavelet_t = source_wavelet.clone().to(device)

    seismo_data = {}
    ns = len(sx_list)

    for ishot in range(ns):
        with torch.no_grad():
            seismo_u, seismo_w = elastic_forward_single_shot(
                vs_true_t, dx, dt,
                sx_list[ishot], sz_list[ishot],
                gx, gz, source_wavelet_t,
                vp_vs_ratio=vp_vs_ratio, rho=rho,
                pml_width=pml_width, free_surface=free_surface,
                accuracy=accuracy, pml_freq=pml_freq,
                pad_width=pad_width,
            )
        seismo_data[ishot] = {
            'u': seismo_u.detach().cpu().numpy(),
            'w': seismo_w.detach().cpu().numpy()
        }

    return seismo_data
