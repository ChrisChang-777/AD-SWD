"""
SWD反演主模块

实现骨架化波动方程频散谱反演（SWD）的核心逻辑。
使用PyTorch自动微分替代MATLAB中的手动求导（ADWDgrad_1 + e2drtm_eigen）。

核心创新：
原始MATLAB代码需要手动实现：
1. ADWDgrad_1.m: 计算SoftMax梯度并生成伴随源
2. e2drtm_eigen.m: 逆时偏移计算速度模型梯度
3. 梯度组合: dk_vs = -4*vs*g_cl + 2*vs*g_cm

Python版本利用PyTorch自动微分，只需：
1. 定义可微分的前向传播链：vs → 正演 → 频散谱 → SoftMax拾取 → 目标函数
2. 调用loss.backward()自动获取梯度
3. 无需手动实现RTM和梯度链

支持两种优化模式：
- 线搜索模式（line_search）：与MATLAB一致的三点二次插值线搜索
- 优化器模式（adam/lbfgs）：使用PyTorch内置优化器

对应MATLAB主程序: SWD.m / SWD_single.m
"""

import torch
import numpy as np

from .utils import ricker_wavelet, smooth2d, load_mat_model, init_vs_model, create_boundary_taper
from .forward import elastic_forward_single_shot, generate_observed_data
from .radon import compute_dispersion_spectrum, compute_dispersion_spectrum_numpy
from .picking import (
    softmax_dispersion_pick, compute_swd_loss,
    lh_disp_pick, fdc_pick, argmax_pick
)


class SWDInversion:
    """
    SWD反演主类

    封装了完整的骨架化波动方程频散谱反演流程，
    包括正演模拟、频散谱计算、梯度计算和模型更新。

    支持两种优化模式：
    - line_search: 与MATLAB一致的三点二次插值线搜索
    - adam: Adam优化器，自适应学习率+动量
    - lbfgs: L-BFGS优化器，近似二阶方法

    使用方法:
        inv = SWDInversion(vs_true, params)
        inv.prepare_observed_data()
        inv.run(iterations=90)
    """

    def __init__(self, vs_true, params=None):
        """
        初始化SWD反演

        参数:
            vs_true: 真实S波速度模型, numpy数组 (nz, nx)
            params:  参数字典，包含所有反演参数
        """
        self.vs_true = vs_true.astype(np.float32)
        self.nz, self.nx = vs_true.shape

        # 速度范围
        self.vsmin = float(vs_true.min())
        self.vsmax = float(vs_true.max())
        self.vpmin = self.vsmin * 1.732
        self.vpmax = self.vsmax * 1.732

        # 默认参数（对应MATLAB SWD_model4_1.m中的参数设置）
        default_params = {
            'fr': 30,               # Ricker子波中心频率 (Hz)
            'dx': 1.0,             # 空间采样间隔 (m)
            'nbc': 40,             # 吸收边界层数
            'ds': 4,               # 炮间距（网格点数）
            'dg': 2,               # 检波器间距（网格点数）
            'vp_vs_ratio': 1.732,  # Vp/Vs比值
            'free_surface': True,  # 自由表面
            'pml_width': 40,       # PML宽度
            'accuracy': 4,         # FD精度阶数

            # Radon变换参数
            'df': 0.1,             # 频率采样间隔 (Hz)
            'fmin': 10,            # 最小频率 (Hz)
            'fmax': 80,            # 最大频率 (Hz)
            'offset': 60,          # 初始最大偏移距（道数）
            'offmin': 3,           # 最小偏移距
            'm': 0,                # 最小偏移距偏移量
            'w': 3,                # 窗口参数

            # 反演参数
            'pur': -0.05,          # 初始步长比例因子
            'err': 0.01,           # 偏移距减小阈值
            'SoftArgNorm': 1e4,    # SoftMax温度参数
            'iteration': 90,       # 最大迭代次数
            'smoothZ': 1,          # Z方向平滑参数
            'smoothX': 2,          # X方向平滑参数
            'pickMethod': 1,       # 观测频散曲线拾取方法 (1=FDC, 2=argmax)
            'pickMethodAD': 'softmax',  # 可微分拾取方法 ('softmax', 'lppower', 'gaussian')
            'lpPower': 50,         # Lp-Power幂次参数
            'contrastC': 5.0,    # Lp-Power有理对比度拉伸参数（c>1，c越大拉伸越强，c=1无拉伸）
            'gaussianHalfWindow': 10,  # 高斯矩估计半窗宽
            'ini': 10,             # FDC起始频率索引
            'device': 'cuda',      # 计算设备 ('cuda' 或 'cpu')

            # 优化器参数
            'optimizer': 'line_search',  # 优化模式: 'line_search', 'adam', 'lbfgs'
            'lr': None,            # 学习率（None时自动计算: vs_mean*|pur|）
            'adam_beta1': 0.9,     # Adam beta1
            'adam_beta2': 0.999,   # Adam beta2
            'adam_weight_decay': 0, # Adam权重衰减
            'lbfgs_max_iter': 20,  # L-BFGS每步最大迭代
            'lbfgs_history_size': 10,  # L-BFGS历史大小
            'grad_clip': None,     # 梯度裁剪（None=不裁剪）
            # Adam专用偏移距减小参数
            'adam_offset_patience': 3,  # 连续3次残差不降才减小偏移距
            # 学习率调度参数
            'lr_scheduler': 'plateau',  # 学习率调度: 'plateau'(ReduceLROnPlateau), 'cosine', None
            'lr_patience': 3,           # ReduceLROnPlateau耐心值
            'lr_factor': 0.5,           # ReduceLROnPlateau衰减因子
            'nbc': 10,               # 边界填充宽度（对应MATLAB nbc参数）
                                     # MATLAB中nbc=40既是填充宽度又是阻尼宽度
                                     # deepwave中PML在模型外侧，填充只需让边缘炮点远离PML
                                     # 模型较小时建议10-20，模型较大时可用30-40
            'taper_width': 0,        # 边界渐变宽度（0=不施加，使用pad_width替代）
            'illumination_compensation': True,   # 是否启用照明补偿
            'illum_eps': 0.01,                   # 照明补偿epsilon，防止弱照明区梯度爆炸
        }

        if params is not None:
            default_params.update(params)
        default_params.setdefault('density_kg_m3', 2000.0)
        self.params = default_params

        # 设置计算设备
        device_str = self.params['device']
        if device_str == 'cuda' and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            device_str = 'cpu'
            self.params['device'] = 'cpu'
        self.device = torch.device(device_str)
        if self.device.type == 'cuda':
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")

        # 计算时间参数
        self._compute_time_params()

        # 观测系统
        self._setup_acquisition()

        # 初始化模型
        self.vs = init_vs_model(vs_true)
        self.vp = self.vs * self.params['vp_vs_ratio']

        # Vp随Vs联动：Vp = Vp/Vs * Vs（泊松比ν=0.25时Vp/Vs=√3）
        # 不再使用固定Vp，确保反演中Vp/Vs比值一致

        # Ricker子波
        self.source_wavelet, _ = ricker_wavelet(
            self.params['fr'], self.dt, self.nt)

        # Radon变换参数
        self.vmin_rt = int(self.vsmin / 2)     # Radon变换最小相速度
        self.vmax_rt = int(self.vsmax * 1.2)   # Radon变换最大相速度
        self.np_vel = self.vmax_rt - self.vmin_rt + 1

        # 频散曲线参数
        self.freq = np.arange(self.params['fmin'],
                              self.params['fmax'] + self.params['df'],
                              self.params['df'])
        self.npair = len(self.freq)

        # 速度索引矩阵（用于SoftMax拾取）
        self.space_M = torch.linspace(
            1, self.np_vel, self.np_vel, device=self.device
        ).unsqueeze(1).expand(-1, self.npair)

        # 存储反演结果
        self.vs_all = []
        self.dk_vs_all = []
        self.residual_history = []
        self.offset_history = []

        # 观测数据（地震记录）
        self.seismo_obs = None

        # 边界渐变掩膜（消除PML边界虚假梯度）
        taper_width = self.params['taper_width']
        if taper_width > 0:
            self.taper = create_boundary_taper(self.nz, self.nx, taper_width)
        else:
            self.taper = np.ones((self.nz, self.nx), dtype=np.float32)

    def _compute_time_params(self):
        """计算时间参数（对应MATLAB中的dt, nt计算）"""
        self.dt = self.params['dx'] / self.vpmax * 0.5
        self.dtx = self.dt / self.params['dx']
        nt_wf = 5
        self.nt = int((self.nx * self.params['dx'] / self.vsmin / self.dt + 1000) // 10 * 10 - 500)
        self.nt = max(self.nt, 100)

    def _setup_acquisition(self):
        """设置观测系统（对应MATLAB中的ds, sx, gx等）"""
        ds = self.params['ds']
        dg = self.params['dg']

        # 震源位置（0-based）
        source_depth = 1 if self.params['free_surface'] else 0
        self.sx_list = list(range(0, self.nx, ds))
        self.sz_list = [source_depth] * len(self.sx_list)
        self.ns = len(self.sx_list)

        # 检波器位置（0-based）
        receiver_depth = 1 if self.params['free_surface'] else 0
        self.gx = list(range(0, self.nx, dg))
        self.gz = [receiver_depth] * len(self.gx)
        self.ng = len(self.gx)

        # M = ds/dg
        self.M = ds // dg

        # 照明矩阵（惰性计算）
        self._illum_map = None
        self._raw_grad = None  # 照明补偿前的原始梯度

    def _compute_illumination(self):
        """计算基于几何扩散近似的照明矩阵（方案3）

        对于2D弹性波传播，波场能量随距离的几何扩散近似为 ~1/r。
        照明矩阵为所有炮的几何扩散能量之和，反映地下各点的波场能量分布。
        浅层和近炮点区域照明强，深层和远炮点区域照明弱。
        补偿后可平衡深浅层梯度量级，使反演能均匀更新各深度。

        对应MATLAB中RTM计算的illum_div：
            illum_div += (fux + bwz)^2  （正演应变的时间积分能量）
        本方法用几何扩散近似替代，精度较低但零额外正演计算成本。
        """
        X, Z = np.meshgrid(np.arange(self.nx), np.arange(self.nz))
        dx = self.params['dx']
        illum = np.zeros((self.nz, self.nx), dtype=np.float32)

        for ishot in range(self.ns):
            sx = self.sx_list[ishot] * dx
            sz = self.sz_list[ishot] * dx
            r = np.sqrt((X * dx - sx) ** 2 + (Z * dx - sz) ** 2).astype(np.float32)
            # 2D几何扩散：能量密度 ~ 1/r
            illum += 1.0 / (r + dx)

        # 归一化到[0,1]
        illum = illum / illum.max()
        return illum

    def _rtr_condition(self, ishot):
        """判断是否使用右侧Radon变换"""
        m = self.params['m']
        w = self.params['w']
        M = self.M
        return ishot < self.ns - int(m / M) - round(w / M)

    def _rtl_condition(self, ishot):
        """判断是否使用左侧Radon变换"""
        m = self.params['m']
        w = self.params['w']
        M = self.M
        return ishot >= round(w / M) + int(m / M)

    def prepare_observed_data(self, seismo_obs=None):
        """准备观测数据"""
        if seismo_obs is not None:
            self.seismo_obs = seismo_obs
        else:
            print("Generating observed data with the true model...")
            self.seismo_obs = generate_observed_data(
                self.vs_true, self.params['dx'], self.dt,
                self.sx_list, self.sz_list, self.gx, self.gz,
                self.source_wavelet,
                vp_vs_ratio=self.params['vp_vs_ratio'],
                rho=self.params['density_kg_m3'],
                pml_width=self.params['pml_width'],
                free_surface=self.params['free_surface'],
                accuracy=self.params['accuracy'],
                pml_freq=self.params['fr'],
                device=self.device,
                pad_width=self.params['nbc'],
            )
            print(f"Observed data generated, {self.ns} shots in total")

    def _compute_observed_dispersion(self, offset):
        """计算观测数据的频散曲线"""
        m = self.params['m']
        M = self.M

        cr_obs_right = np.ones((self.npair, self.ns)) * self.vmin_rt
        cr_obs_left = np.ones((self.npair, self.ns)) * self.vmin_rt

        for ishot in range(self.ns):
            seismo_w = self.seismo_obs[ishot]['w']

            # 右侧频散曲线
            if self._rtr_condition(ishot):
                ml, _ = compute_dispersion_spectrum_numpy(
                    seismo_w, ishot, self.params['df'], self.dt,
                    self.np_vel, self.vmin_rt, self.vmax_rt,
                    self.params['fmin'], self.params['fmax'],
                    self.ng, self.params['dg'] * self.params['dx'],
                    offset, m, M, side='right')
                _, cr = lh_disp_pick(
                    ml, self.vmin_rt,
                    cr_obs_right[:, ishot],
                    method=self.params['pickMethod'],
                    ini=self.params['ini'])
                cr_obs_right[:, ishot] = cr

            # 左侧频散曲线
            if self._rtl_condition(ishot):
                ml, _ = compute_dispersion_spectrum_numpy(
                    seismo_w, ishot, self.params['df'], self.dt,
                    self.np_vel, self.vmin_rt, self.vmax_rt,
                    self.params['fmin'], self.params['fmax'],
                    self.ng, self.params['dg'] * self.params['dx'],
                    offset, m, M, side='left')
                _, cr = lh_disp_pick(
                    ml, self.vmin_rt,
                    cr_obs_left[:, ishot],
                    method=self.params['pickMethod'],
                    ini=self.params['ini'])
                cr_obs_left[:, ishot] = cr

        return cr_obs_right, cr_obs_left

    def _build_pick_kwargs(self, device=None):
        """构建频散拾取方法的额外参数"""
        pick_method = self.params['pickMethodAD']
        pick_kwargs = {}
        if pick_method == 'softmax':
            pick_kwargs['SoftArgNorm'] = self.params['SoftArgNorm']
            pick_kwargs['space_M'] = self.space_M.to(device or self.device)
        elif pick_method == 'lppower':
            pick_kwargs['p'] = self.params['lpPower']
            pick_kwargs['contrast_c'] = self.params['contrastC']
        elif pick_method == 'gaussian':
            pick_kwargs['half_window'] = self.params['gaussianHalfWindow']
        return pick_kwargs

    def _compute_gradient_autograd(self, vs_tensor, offset, cr_obs_right, cr_obs_left):
        """
        使用PyTorch自动微分计算梯度（线搜索模式使用）

        前向传播链:
        vs → vp → deepwave正演 → 地震记录 → Radon变换 → 频散谱
        → SoftMax拾取 → 目标函数

        返回:
            dk_vs:     速度模型梯度, numpy数组 (nz, nx)
            total_res: 当前残差（FDC方法）
        """
        m = self.params['m']
        M = self.M
        pick_method = self.params['pickMethodAD']
        pick_kwargs = self._build_pick_kwargs(vs_tensor.device)

        if not vs_tensor.requires_grad:
            vs_tensor.requires_grad_(True)
        if vs_tensor.grad is not None:
            vs_tensor.grad.zero_()

        res_r = np.zeros(self.ns)
        res_r_fdc = np.zeros(self.ns)
        shot_count = 0

        source_wavelet_t = torch.tensor(
            self.source_wavelet, dtype=torch.float32, device=self.device)

        for ishot in range(self.ns):
            seismo_u, seismo_w = elastic_forward_single_shot(
                vs_tensor, self.params['dx'], self.dt,
                self.sx_list[ishot], self.sz_list[ishot],
                self.gx, self.gz, source_wavelet_t,
                vp_vs_ratio=self.params['vp_vs_ratio'],
                rho=self.params['density_kg_m3'],
                pml_width=self.params['pml_width'],
                free_surface=self.params['free_surface'],
                accuracy=self.params['accuracy'],
                pml_freq=self.params['fr'],
                pad_width=self.params['nbc'],
            )

            shot_loss = None

            # 右侧
            if self._rtr_condition(ishot):
                ml_norm, ml_raw, info = compute_dispersion_spectrum(
                    seismo_w, ishot, self.params['df'], self.dt,
                    self.np_vel, self.vmin_rt, self.vmax_rt,
                    self.params['fmin'], self.params['fmax'],
                    self.ng, self.params['dg'] * self.params['dx'],
                    offset, m, M, side='right')

                if info['valid']:
                    cr_obs_t = torch.tensor(
                        cr_obs_right[:, ishot],
                        dtype=torch.float32, device=vs_tensor.device)
                    loss_r, cr_pred_r = compute_swd_loss(
                        ml_raw, cr_obs_t, self.vmin_rt,
                        method=pick_method, **pick_kwargs)
                    shot_loss = loss_r if shot_loss is None else shot_loss + loss_r

                    with torch.no_grad():
                        res_r[ishot] = torch.mean(
                            (cr_pred_r - cr_obs_t) ** 2).item()
                        # FDC残差（用于偏移距减小判断）
                        ml_norm_np = ml_norm.detach().cpu().numpy()
                        res_fdc, _ = lh_disp_pick(
                            ml_norm_np, self.vmin_rt,
                            cr_obs_right[:, ishot],
                            method=self.params['pickMethod'],
                            ini=self.params['ini'])
                        res_r_fdc[ishot] = res_fdc

            # 左侧
            if self._rtl_condition(ishot):
                ml_norm, ml_raw, info = compute_dispersion_spectrum(
                    seismo_w, ishot, self.params['df'], self.dt,
                    self.np_vel, self.vmin_rt, self.vmax_rt,
                    self.params['fmin'], self.params['fmax'],
                    self.ng, self.params['dg'] * self.params['dx'],
                    offset, m, M, side='left')

                if info['valid']:
                    cr_obs_t = torch.tensor(
                        cr_obs_left[:, ishot],
                        dtype=torch.float32, device=vs_tensor.device)
                    loss_l, cr_pred_l = compute_swd_loss(
                        ml_raw, cr_obs_t, self.vmin_rt,
                        method=pick_method, **pick_kwargs)
                    shot_loss = loss_l if shot_loss is None else shot_loss + loss_l

            # 逐炮反向传播
            if shot_loss is not None:
                shot_loss.backward(retain_graph=False)
                shot_count += 1

        if vs_tensor.grad is None:
            dk_vs = np.zeros_like(self.vs)
            print("  WARNING: gradient is None! The autograd graph is broken; no shot propagated gradients.")
        else:
            dk_vs = vs_tensor.grad.detach().cpu().numpy()

            # 照明补偿（在平滑之前，与MATLAB一致）
            if self.params.get('illumination_compensation', False):
                if self._illum_map is None:
                    self._illum_map = self._compute_illumination()
                self._raw_grad = dk_vs.copy()
                eps = self.params.get('illum_eps', 0.01)
                dk_vs = dk_vs / (self._illum_map + eps)

            g_norm = np.sqrt(np.sum(dk_vs ** 2))
            if g_norm == 0:
                print("  WARNING: gradient is zero! The autograd graph may be broken.")
            else:
                print(f"  Gradient norm: {g_norm:.6e}, gradient range: [{dk_vs.min():.6e}, {dk_vs.max():.6e}]")

        total_res = np.mean(res_r_fdc[res_r_fdc > 0]) if np.any(res_r_fdc > 0) else 0.0
        return dk_vs, total_res

    def _compute_loss_for_optimizer(self, vs_param, offset, cr_obs_right, cr_obs_left):
        """
        为PyTorch优化器计算梯度（Adam/L-BFGS模式使用）

        采用逐炮反向传播策略：每炮计算loss后立即backward()释放计算图，
        避免所有炮的计算图同时驻留GPU导致OOM。
        梯度累加到vs_param.grad中，与一次性backward()等价。

        返回:
            total_loss:    总损失标量（用于诊断，不含计算图）
            fdc_residual:  FDC方法计算的残差（用于偏移距减小判断）
        """
        m = self.params['m']
        M = self.M
        pick_method = self.params['pickMethodAD']
        pick_kwargs = self._build_pick_kwargs(vs_param.device)

        total_loss_val = 0.0
        res_r_fdc = np.zeros(self.ns)
        source_wavelet_t = torch.tensor(
            self.source_wavelet, dtype=torch.float32, device=self.device)

        for ishot in range(self.ns):
            seismo_u, seismo_w = elastic_forward_single_shot(
                vs_param, self.params['dx'], self.dt,
                self.sx_list[ishot], self.sz_list[ishot],
                self.gx, self.gz, source_wavelet_t,
                vp_vs_ratio=self.params['vp_vs_ratio'],
                rho=self.params['density_kg_m3'],
                pml_width=self.params['pml_width'],
                free_surface=self.params['free_surface'],
                accuracy=self.params['accuracy'],
                pml_freq=self.params['fr'],
                pad_width=self.params['nbc'],
            )

            shot_loss = None

            # 右侧
            if self._rtr_condition(ishot):
                ml_norm, ml_raw, info = compute_dispersion_spectrum(
                    seismo_w, ishot, self.params['df'], self.dt,
                    self.np_vel, self.vmin_rt, self.vmax_rt,
                    self.params['fmin'], self.params['fmax'],
                    self.ng, self.params['dg'] * self.params['dx'],
                    offset, m, M, side='right')

                if info['valid']:
                    cr_obs_t = torch.tensor(
                        cr_obs_right[:, ishot],
                        dtype=torch.float32, device=vs_param.device)
                    loss_r, cr_pred_r = compute_swd_loss(
                        ml_raw, cr_obs_t, self.vmin_rt,
                        method=pick_method, **pick_kwargs)
                    shot_loss = loss_r if shot_loss is None else shot_loss + loss_r

                    # FDC残差
                    with torch.no_grad():
                        ml_norm_np = ml_norm.detach().cpu().numpy()
                        res_fdc, _ = lh_disp_pick(
                            ml_norm_np, self.vmin_rt,
                            cr_obs_right[:, ishot],
                            method=self.params['pickMethod'],
                            ini=self.params['ini'])
                        res_r_fdc[ishot] = res_fdc

            # 左侧
            if self._rtl_condition(ishot):
                ml_norm, ml_raw, info = compute_dispersion_spectrum(
                    seismo_w, ishot, self.params['df'], self.dt,
                    self.np_vel, self.vmin_rt, self.vmax_rt,
                    self.params['fmin'], self.params['fmax'],
                    self.ng, self.params['dg'] * self.params['dx'],
                    offset, m, M, side='left')

                if info['valid']:
                    cr_obs_t = torch.tensor(
                        cr_obs_left[:, ishot],
                        dtype=torch.float32, device=vs_param.device)
                    loss_l, cr_pred_l = compute_swd_loss(
                        ml_raw, cr_obs_t, self.vmin_rt,
                        method=pick_method, **pick_kwargs)
                    shot_loss = loss_l if shot_loss is None else shot_loss + loss_l

            # 逐炮反向传播，立即释放计算图
            if shot_loss is not None:
                shot_loss.backward(retain_graph=False)
                total_loss_val += shot_loss.item()

        fdc_residual = np.mean(res_r_fdc[res_r_fdc > 0]) if np.any(res_r_fdc > 0) else 0.0
        return total_loss_val, fdc_residual

    def _compute_residual(self, vs_model, offset, cr_obs_right, cr_obs_left):
        """
        计算给定速度模型的残差（线搜索模式使用，不需要梯度）

        使用FDC方法（LHDispPick）计算残差，与MATLAB一致。
        """
        m = self.params['m']
        M = self.M

        vs_t = torch.tensor(vs_model, dtype=torch.float32, device=self.device)
        res_r = np.zeros(self.ns)

        source_wavelet_t = torch.tensor(
            self.source_wavelet, dtype=torch.float32, device=self.device)

        for ishot in range(self.ns):
            with torch.no_grad():
                seismo_u, seismo_w = elastic_forward_single_shot(
                    vs_t, self.params['dx'], self.dt,
                    self.sx_list[ishot], self.sz_list[ishot],
                    self.gx, self.gz, source_wavelet_t,
                    vp_vs_ratio=self.params['vp_vs_ratio'],
                    rho=self.params['density_kg_m3'],
                    pml_width=self.params['pml_width'],
                    free_surface=self.params['free_surface'],
                    accuracy=self.params['accuracy'],
                    pml_freq=self.params['fr'],
                    pad_width=self.params['nbc'],
                )

                seismo_w_np = seismo_w.detach().cpu().numpy()

                # 右侧：使用FDC方法计算残差
                if self._rtr_condition(ishot):
                    ml_norm, _ = compute_dispersion_spectrum_numpy(
                        seismo_w_np, ishot, self.params['df'], self.dt,
                        self.np_vel, self.vmin_rt, self.vmax_rt,
                        self.params['fmin'], self.params['fmax'],
                        self.ng, self.params['dg'] * self.params['dx'],
                        offset, m, M, side='right')
                    res, _ = lh_disp_pick(
                        ml_norm, self.vmin_rt,
                        cr_obs_right[:, ishot],
                        method=self.params['pickMethod'],
                        ini=self.params['ini'])
                    res_r[ishot] = res

                # 左侧不覆盖右侧残差（MATLAB只计算右侧）

        valid_res = res_r[res_r > 0]
        return np.mean(valid_res) if len(valid_res) > 0 else 0.0

    def _line_search(self, vs, dk_vs, alpha, f1, res0, offset, cr_obs_right, cr_obs_left):
        """
        二次插值线搜索（对应MATLAB SWD_model4_1.m第151-259行）

        参数:
            f1: 步长因子（跨迭代保持）
        """
        # 尝试f1步长
        vs1 = vs + alpha * f1 * dk_vs
        vs1 = np.clip(vs1, self.vsmin, self.vsmax)
        res1 = self._compute_residual(vs1, offset, cr_obs_right, cr_obs_left)
        print(f"  Line search: f1={f1:.4f}, res1={res1:.6f}")

        if res1 > res0:
            # 残差增大，缩小步长
            f2 = f1
            res2 = res1
            while res1 > res0 and f1 > 1e-4:
                f2 = f1
                res2 = res1
                f1 = f1 * 0.5
                vs1 = vs + alpha * f1 * dk_vs
                vs1 = np.clip(vs1, self.vsmin, self.vsmax)
                res1 = self._compute_residual(vs1, offset, cr_obs_right, cr_obs_left)
                print(f"  Line search: f1={f1:.6f}, res1={res1:.6f}")
            # MATLAB在while循环后仍计算二次插值
        else:
            # 残差减小，尝试更大步长
            f2 = f1 * 2
            vs2 = vs + alpha * f2 * dk_vs
            vs2 = np.clip(vs2, self.vsmin, self.vsmax)
            res2 = self._compute_residual(vs2, offset, cr_obs_right, cr_obs_left)
            print(f"  Line search: f2={f2:.4f}, res2={res2:.6f}")

        # 二次插值求最优步长（MATLAB中无论哪个分支都计算gama）
        denom = 2 * res0 * (f1 - f2) + 2 * res1 * f2 - 2 * res2 * f1
        if abs(denom) > 1e-30:
            gama = (f1**2 * (res0 - res2) + f2**2 * (res1 - res0)) / denom
        else:
            gama = f1

        if np.isinf(gama) or np.isnan(gama):
            gama = f1

        print(f"  Quadratic interpolation: gamma={gama:.6f}, step={gama*alpha:.6f}")

        # 使用最优步长
        vs_gama = vs + alpha * gama * dk_vs
        vs_gama = np.clip(vs_gama, self.vsmin, self.vsmax)
        res3 = self._compute_residual(vs_gama, offset, cr_obs_right, cr_obs_left)
        print(f"  Line search: gamma={gama:.6f}, res3={res3:.6f}")

        # 选择最优结果
        if res3 > res1 or res3 > res2:
            if res1 > res2:
                gama = f2
                res1 = res2
            else:
                gama = f1
        else:
            res1 = res3

        vs_new = vs + alpha * gama * dk_vs
        vs_new = np.clip(vs_new, self.vsmin, self.vsmax)
        res_new = res1

        return vs_new, res_new

    def run(self, iterations=None, callback=None):
        """
        运行SWD反演

        支持三种优化模式（通过params['optimizer']设置）：
        - line_search: 与MATLAB一致的三点二次插值线搜索
        - adam: Adam优化器，自适应学习率+动量
        - lbfgs: L-BFGS优化器，近似二阶方法

        参数:
            iterations: 迭代次数（默认使用params中的值）
            callback:   每次迭代后的回调函数 callback(iter, vs, residual)

        返回:
            vs:                 反演后的S波速度模型
            residual_history:   残差历史
        """
        if iterations is None:
            iterations = self.params['iteration']

        if self.seismo_obs is None:
            raise RuntimeError("Call prepare_observed_data() before running the inversion")

        optimizer_type = self.params['optimizer']

        print(f"Starting SWD inversion, max iterations: {iterations}")
        print(f"Model size: {self.nz} x {self.nx}")
        print(f"Shots: {self.ns}, receivers: {self.ng}")
        print(f"Optimizer mode: {optimizer_type}")
        print("-" * 60)

        if optimizer_type == 'line_search':
            return self._run_line_search(iterations, callback)
        elif optimizer_type == 'adam':
            return self._run_optimizer(iterations, callback, optimizer_type)
        elif optimizer_type == 'lbfgs':
            return self._run_lbfgs(iterations, callback)
        else:
            raise ValueError(f"Unsupported optimizer mode: {optimizer_type}; use 'line_search', 'adam' or 'lbfgs'")

    def _run_line_search(self, iterations, callback):
        """线搜索模式（与MATLAB一致）"""
        offset = self.params['offset']
        f1 = 0.5  # 跨迭代保持

        for k in range(1, iterations + 1):
            print(f"\nIteration k={k}/{iterations}")

            # 1. 计算观测频散曲线
            cr_obs_right, cr_obs_left = self._compute_observed_dispersion(offset)

            # 2. 计算梯度
            vs_tensor = torch.tensor(
                self.vs, dtype=torch.float32, device=self.device, requires_grad=True)
            dk_vs, res_iter = self._compute_gradient_autograd(
                vs_tensor, offset, cr_obs_right, cr_obs_left)

            print(f"  Residual before update: {res_iter:.6f}")

            # 3. 平滑梯度
            dk_vs = smooth2d(dk_vs, self.params['smoothZ'], self.params['smoothX'])

            # 3.5 边界渐变掩膜（消除PML边界虚假梯度）
            dk_vs = dk_vs * self.taper

            # 4. 计算步长
            v_mean = np.sqrt(np.sum(self.vs ** 2))
            g_mean = np.sqrt(np.sum(dk_vs ** 2))
            if g_mean > 0:
                alpha = v_mean / g_mean * self.params['pur']
            else:
                alpha = 0

            print(f"  v_mean={v_mean:.2f}, g_mean={g_mean:.6f}, alpha={alpha:.6f}")

            # 5. 线搜索
            vs_new, res_new = self._line_search(
                self.vs, dk_vs, alpha, f1, res_iter, offset,
                cr_obs_right, cr_obs_left)

            # 6. 保存结果
            self.vs = vs_new
            self.vs_all.append(self.vs.copy())
            self.dk_vs_all.append(dk_vs.copy())
            self.residual_history.append(res_iter)
            self.offset_history.append(offset)

            print(f"  Residual after update: {res_new:.6f}")

            # 7. 偏移距减小策略
            if k > 1 and res_iter > 0:
                if (res_iter - res_new) / res_iter < self.params['err']:
                    offset = max(offset - 3, self.params['offmin'])
                    f1 = 0.5  # 偏移距减小时重置f1
                    print(f"  Offset decreased to: {offset}, f1 reset to 0.5")

            if offset <= self.params['offmin']:
                print("Minimum offset reached, inversion finished")
                break

            if callback is not None:
                callback(k, self.vs, res_new)

        dfs = np.mean((self.vs - self.vs_true) ** 2)
        print(f"\nInversion finished! Final MSE: {dfs:.4f}")

        return self.vs, self.residual_history

    def _run_lbfgs(self, iterations, callback):
        """L-BFGS优化器模式

        L-BFGS是拟牛顿法，用最近history_size步的梯度差近似Hessian矩阵，
        配合强Wolfe线搜索确定步长，保证残差单调下降。

        关键设计：
        1. closure每次被调用时重新计算前向+反向传播（L-BFGS线搜索需要）
        2. 梯度预处理（照明补偿、平滑、taper）在closure内完成
        3. 偏移距减小时重建优化器（重置Hessian近似历史）
        4. 不使用外部学习率调度器（L-BFGS自带线搜索）
        """
        offset = self.params['offset']
        offset_decrement = self.params.get('offset_decrement', 3)

        # 初始学习率（L-BFGS的lr是线搜索的初始步长因子）
        lr = self.params.get('lr', None)
        if lr is None:
            lr = 1.0

        # 创建可优化参数
        vs_param = torch.nn.Parameter(
            torch.tensor(self.vs, dtype=torch.float32, device=self.device))

        def create_optimizer():
            return torch.optim.LBFGS(
                [vs_param],
                lr=lr,
                max_iter=self.params['lbfgs_max_iter'],
                history_size=self.params['lbfgs_history_size'],
                line_search_fn='strong_wolfe',
                tolerance_change=1e-9,
                tolerance_grad=1e-7)

        optimizer = create_optimizer()
        print(f"L-BFGS optimizer: lr={lr}, max_iter={self.params['lbfgs_max_iter']}, "
              f"history_size={self.params['lbfgs_history_size']}")
        print(f"Aperture strategy: decrease by {offset_decrement} traces after every iteration")

        # 存储closure中计算的FDC残差（closure可能被调用多次）
        fdc_residual_holder = [0.0]
        loss_holder = [0.0]

        for k in range(1, iterations + 1):
            print(f"\nIteration k={k}/{iterations}, offset={offset}")

            # 1. 计算观测频散曲线
            cr_obs_right, cr_obs_left = self._compute_observed_dispersion(offset)

            # 2. L-BFGS步：closure会被多次调用（线搜索）
            n_closure_calls = [0]

            def closure():
                n_closure_calls[0] += 1
                optimizer.zero_grad()

                # 约束vs范围（L-BFGS线搜索可能尝试超出范围的值）
                with torch.no_grad():
                    vs_param.clamp_(self.vsmin, self.vsmax)

                # 计算损失和梯度（逐炮反向传播）
                try:
                    loss_val, fdc_res = self._compute_loss_for_optimizer(
                        vs_param, offset, cr_obs_right, cr_obs_left)
                except (RuntimeError, ValueError) as e:
                    # 正演数值不稳定时返回大loss和零梯度
                    print(f"    closure #{n_closure_calls[0]}: forward failed ({e}), returning large loss")
                    loss_val = 1e10
                    fdc_res = 1e10

                # 检查NaN loss
                if torch.isnan(torch.tensor(loss_val)) or np.isnan(loss_val):
                    print(f"    closure #{n_closure_calls[0]}: loss=NaN, returning large loss")
                    loss_val = 1e10
                    fdc_res = 1e10

                # 梯度预处理
                if vs_param.grad is not None:
                    # 检查NaN梯度
                    if torch.isnan(vs_param.grad).any() or torch.isinf(vs_param.grad).any():
                        print(f"    closure #{n_closure_calls[0]}: gradient contains NaN/Inf, set to zero")
                        vs_param.grad.zero_()
                    else:
                        grad_np = vs_param.grad.detach().cpu().numpy()

                        # 照明补偿
                        if self.params.get('illumination_compensation', False):
                            if self._illum_map is None:
                                self._illum_map = self._compute_illumination()
                            self._raw_grad = grad_np.copy()
                            eps = self.params.get('illum_eps', 0.01)
                            grad_np = grad_np / (self._illum_map + eps)

                        # 梯度平滑
                        grad_np = smooth2d(grad_np, self.params['smoothZ'], self.params['smoothX'])
                        # 边界渐变掩膜
                        grad_np = grad_np * self.taper
                        vs_param.grad = torch.tensor(
                            grad_np, dtype=torch.float32, device=self.device)

                # 梯度裁剪
                if self.params['grad_clip'] is not None and vs_param.grad is not None:
                    torch.nn.utils.clip_grad_norm_(vs_param, self.params['grad_clip'])

                # 保存最后一次closure的值
                fdc_residual_holder[0] = fdc_res
                loss_holder[0] = loss_val

                if n_closure_calls[0] <= 3 or n_closure_calls[0] % 5 == 0:
                    g_norm = np.sqrt(np.sum(vs_param.grad.detach().cpu().numpy() ** 2)) if vs_param.grad is not None else 0
                    print(f"    closure #{n_closure_calls[0]}: loss={loss_val:.4f}, "
                          f"fdc_res={fdc_res:.4f}, g_norm={g_norm:.4e}")

                return torch.tensor(loss_val, dtype=torch.float32, device=self.device)

            optimizer.step(closure)

            # 约束vs范围
            with torch.no_grad():
                vs_param.clamp_(self.vsmin, self.vsmax)

            fdc_residual = fdc_residual_holder[0]
            loss_val = loss_holder[0]

            # 保存结果
            vs_np = vs_param.detach().cpu().numpy()
            self.vs = vs_np.copy()
            self.vs_all.append(vs_np.copy())
            if vs_param.grad is not None:
                self.dk_vs_all.append(vs_param.grad.detach().cpu().numpy().copy())
            self.residual_history.append(fdc_residual)
            self.offset_history.append(offset)

            print(f"  FDC residual: {fdc_residual:.6f}, loss={loss_val:.4f}, "
                  f"closure calls={n_closure_calls[0]}")

            # L-BFGS每次迭代已通过线搜索充分优化当前偏移距，
            # 直接减小偏移距引入新的约束信息
            new_offset = max(offset - offset_decrement, self.params['offmin'])
            if new_offset < offset:
                offset = new_offset
                print(f"  >>> Offset decreased to: {offset}")
                # 偏移距变化后重建优化器（重置Hessian近似历史）
                optimizer = create_optimizer()

            if offset <= self.params['offmin']:
                print("Minimum offset reached, inversion finished")
                break

            if callback is not None:
                callback(k, self.vs, fdc_residual)

        dfs = np.mean((self.vs - self.vs_true) ** 2)
        print(f"\nInversion finished! Final MSE: {dfs:.4f}")

        return self.vs, self.residual_history

    def _run_optimizer(self, iterations, callback, optimizer_type):
        """PyTorch优化器模式（Adam）"""
        offset = self.params['offset']

        # 将vs转为torch.nn.Parameter
        vs_param = torch.nn.Parameter(
            torch.tensor(self.vs, dtype=torch.float32, device=self.device))

        # 创建Adam优化器
        lr = self.params['lr']
        if lr is None:
            vs_mean = np.mean(self.vs)
            lr = vs_mean * abs(self.params['pur'])
            print(f"Learning rate computed automatically: {lr:.4f}")
        optimizer = torch.optim.Adam(
            [vs_param],
            lr=lr,
            betas=(self.params['adam_beta1'], self.params['adam_beta2']),
            weight_decay=self.params['adam_weight_decay'])
        print(f"Adam optimizer: lr={lr:.6f}")

        # 学习率调度器
        scheduler = None
        if self.params['lr_scheduler'] == 'plateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=self.params['lr_factor'],
                patience=self.params['lr_patience'])
        elif self.params['lr_scheduler'] == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=iterations, eta_min=lr * 0.01)

        # 偏移距减小：连续patience次残差不降才减小
        patience = self.params['adam_offset_patience']
        no_improve_count = 0
        best_res = float('inf')

        for k in range(1, iterations + 1):
            print(f"\nIteration k={k}/{iterations}")

            # 1. 计算观测频散曲线
            cr_obs_right, cr_obs_left = self._compute_observed_dispersion(offset)

            # 2. 计算梯度（逐炮反向传播，梯度累加到vs_param.grad）
            optimizer.zero_grad()
            loss_val, fdc_residual = self._compute_loss_for_optimizer(
                vs_param, offset, cr_obs_right, cr_obs_left)
            # 注意：_compute_loss_for_optimizer已逐炮backward()，
            # 梯度已累加到vs_param.grad中，不需要再调用loss.backward()

            # 梯度处理
            if vs_param.grad is not None:
                grad_np = vs_param.grad.detach().cpu().numpy()

                # 照明补偿（在平滑之前，与MATLAB一致）
                if self.params.get('illumination_compensation', False):
                    if self._illum_map is None:
                        self._illum_map = self._compute_illumination()
                    self._raw_grad = grad_np.copy()
                    eps = self.params.get('illum_eps', 0.01)
                    grad_np = grad_np / (self._illum_map + eps)

                # 梯度平滑
                grad_np = smooth2d(grad_np, self.params['smoothZ'], self.params['smoothX'])
                # 边界渐变掩膜
                grad_np = grad_np * self.taper
                vs_param.grad = torch.tensor(
                    grad_np, dtype=torch.float32, device=self.device)

            # 梯度裁剪
            if self.params['grad_clip'] is not None and vs_param.grad is not None:
                torch.nn.utils.clip_grad_norm_(vs_param, self.params['grad_clip'])

            # 诊断
            if vs_param.grad is not None:
                g_np = vs_param.grad.detach().cpu().numpy()
                g_norm = np.sqrt(np.sum(g_np ** 2))
                print(f"  loss={loss_val:.6f}, gradient norm={g_norm:.6e}")
            else:
                print("  WARNING: gradient is None!")

            # 3. 更新参数
            optimizer.step()

            # 约束vs范围
            with torch.no_grad():
                vs_param.clamp_(self.vsmin, self.vsmax)

            # 学习率调度
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(fdc_residual)
                else:
                    scheduler.step()

            # 保存结果
            vs_np = vs_param.detach().cpu().numpy()
            self.vs = vs_np.copy()
            self.vs_all.append(vs_np.copy())
            if vs_param.grad is not None:
                self.dk_vs_all.append(vs_param.grad.detach().cpu().numpy().copy())
            self.residual_history.append(fdc_residual)
            self.offset_history.append(offset)

            current_lr = optimizer.param_groups[0]['lr']
            print(f"  FDC residual: {fdc_residual:.6f}, lr={current_lr:.6e}, offset={offset}")

            # 偏移距减小：连续patience次残差不降才减小
            if fdc_residual < best_res:
                best_res = fdc_residual
                no_improve_count = 0
            else:
                no_improve_count += 1

            if no_improve_count >= patience:
                new_offset = max(offset - 3, self.params['offmin'])  # offset-3，与MATLAB一致
                if new_offset < offset:
                    offset = new_offset
                    print(f"  >>> Offset decreased to: {offset} ({patience} consecutive non-improving residuals)")
                    # 重置Adam动量（对应MATLAB偏移距减小时重置f1=0.5）
                    # 原因：偏移距改变后损失函数地形变化，旧动量方向可能误导
                    if optimizer_type == 'adam':
                        for state in optimizer.state.values():
                            state['exp_avg'].zero_()
                            state['exp_avg_sq'].zero_()
                            if 'max_exp_avg_sq' in state:
                                state['max_exp_avg_sq'].zero_()
                    # 不重置学习率！保持当前lr，让scheduler自然管理
                    # 只重置scheduler的patience计数器（避免偏移距减小导致的残差跳升误触发lr衰减）
                    if scheduler is not None and isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        scheduler.num_bad_epochs = 0
                    # 重置计数器
                    no_improve_count = 0
                    best_res = fdc_residual

            if offset <= self.params['offmin']:
                print("Minimum offset reached, inversion finished")
                break

            if callback is not None:
                callback(k, self.vs, fdc_residual)

        dfs = np.mean((self.vs - self.vs_true) ** 2)
        print(f"\nInversion finished! Final MSE: {dfs:.4f}")

        return self.vs, self.residual_history

    def get_results(self):
        """获取反演结果"""
        return {
            'vs_final': self.vs,
            'vs_true': self.vs_true,
            'vs_all': self.vs_all,
            'dk_vs_all': self.dk_vs_all,
            'residual_history': self.residual_history,
            'offset_history': self.offset_history,
        }
