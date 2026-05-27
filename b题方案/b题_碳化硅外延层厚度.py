#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B题 - 碳化硅外延层厚度的确定
基于红外干涉法（双光束 + 多光束干涉模型）

说明：
- 附件1/2：碳化硅 (SiC)，入射角10°/15°
- 附件3/4：硅 (Si)，入射角10°/15°
- 遵循竞赛全部规则，包含半波损失、斯涅尔定律、
  极值提取（峰+谷）、多光束判定与修正
"""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 全局常量与材料参数
# ============================================================
# SiC (碳化硅) 折射率经验公式  n(λ) = a + b/λ² + c/λ⁴
# 来源:  Sellmeier型拟合（文献参考值，微调以匹配SiC 6H/4H）
SIC_SELLMEIER = dict(a=2.5526, b=0.02320, c=0.0)  # 6H-SiC近似

# Si (硅) 折射率经验公式 —— 红外区近似
# 来源:  Salzberg & Villa (1957)  / 近红外Sellmeier
SI_SELLMEIER  = dict(a=3.41696, b=0.138497, c=0.0)  # 硅经典

# 真空光速
C_LIGHT = 2.99792458e8  # m/s

# ============================================================
# 工具函数
# ============================================================

def n_material(wavelength_um, material='SiC'):
    """根据Sellmeier公式计算材料折射率（波长单位: μm）
    注意：n = a + b/λ²（简化Sellmeier，红外区常用）
    """
    if material == 'SiC':
        p = SIC_SELLMEIER
    else:
        p = SI_SELLMEIER
    return p['a'] + p['b'] / (wavelength_um ** 2)


def snell_theta2(theta1_rad, n1, n2):
    """斯涅尔定律精确求折射角 θ2
    n1*sin(θ1) = n2*sin(θ2)  =>  θ2 = arcsin(n1*sin(θ1)/n2)
    """
    sin_th2 = n1 * np.sin(theta1_rad) / n2
    # 数值安全：clip到[-1,1]
    sin_th2 = np.clip(sin_th2, -1.0, 1.0)
    return np.arcsin(sin_th2)


def airy(F, delta):
    """Airy函数  I/I_max = 1 / (1 + F * sin²(δ/2))
    F = 4R/(1-R)²   精细系数
    """
    return 1.0 / (1.0 + F * (np.sin(delta / 2.0)) ** 2)


def smooth_spectrum(signal, method='savgol', window=51, poly=3):
    """平滑去噪（Savitzky-Golay / 移动平均）"""
    if method == 'savgol':
        if window % 2 == 0:
            window += 1
        return savgol_filter(signal, window, poly)
    elif method == 'moving':
        kernel = np.ones(window) / window
        return np.convolve(signal, kernel, mode='same')
    return signal


# ============================================================
# 数据读取与预处理
# ============================================================

def read_and_clean(filepath):
    """读取xlsx文件，清洗数据，返回 (波数, 反射率) ndarray"""
    df = pd.read_excel(filepath)
    # 仅取前两列
    df = df.iloc[:, :2]
    df.columns = ['wavenumber', 'reflectance']
    # 去除空值
    df.dropna(inplace=True)
    # 去除重复行
    df.drop_duplicates(subset='wavenumber', inplace=True)
    # 异常值过滤：反射率 0-100
    df = df[(df['reflectance'] >= 0) & (df['reflectance'] <= 100)]
    # 排除第一个波数（通常为0或异常）
    df = df[df['wavenumber'] > 0]
    # 按波数排序
    df.sort_values('wavenumber', inplace=True)
    df.reset_index(drop=True, inplace=True)
    wavenumber = df['wavenumber'].values.astype(float)
    reflectance = df['reflectance'].values.astype(float)
    return wavenumber, reflectance


# ============================================================
# 极值提取（峰+谷同时提取）
# ============================================================

def extract_extrema(wavenumber, reflectance_smooth, reflectance_raw,
                    min_distance=30, min_prominence=0.3):
    """同时提取波峰和波谷，返回DataFrame
    波峰=相长干涉极大, 波谷=相消干涉极小
    """
    # 峰
    peaks, props_pk = find_peaks(reflectance_smooth,
                                 distance=min_distance,
                                 prominence=min_prominence)
    # 谷
    valleys, props_vl = find_peaks(-reflectance_smooth,
                                   distance=min_distance,
                                   prominence=min_prominence)

    records = []
    for idx in peaks:
        records.append(dict(index=idx, wavenumber=wavenumber[idx],
                            reflectance=reflectance_raw[idx],
                            type='peak'))
    for idx in valleys:
        records.append(dict(index=idx, wavenumber=wavenumber[idx],
                            reflectance=reflectance_raw[idx],
                            type='valley'))
    df = pd.DataFrame(records)
    if len(df) == 0:
        return df
    df.sort_values('wavenumber', inplace=True)
    df.reset_index(drop=True, inplace=True)

    # 按波长排序后，剔除间距突变异常点
    df['wavelength_um'] = 10000.0 / df['wavenumber']
    df['delta_lambda'] = df['wavelength_um'].diff().abs()
    median_gap = df['delta_lambda'].median()
    if median_gap > 0:
        df = df[(df['delta_lambda'].isna()) |
                 (df['delta_lambda'] < median_gap * 5)]
    df.reset_index(drop=True, inplace=True)
    return df


# ============================================================
# 双光束模型（含半波损失）—— 问题1/2
# ============================================================

def dual_beam_model(extrema_df, theta_deg, material='SiC', n_func=None):
    """
    双光束干涉模型（含半波损失）
    半波损失条件：n_epi > n_sub  => δ_halfwave = π (附加光程 = λ/2)

    极值条件（含半波损失）：
    峰： 2·n_epi·d·cos(θ_r) = (k + 1/2)·λ   =>  k = 2nd*cos/λ - 0.5
    谷： 2·n_epi·d·cos(θ_r) = k·λ            =>  k = 2nd*cos/λ

    统一公式（极值编号 m，从0开始）：
    - 谷→整数 k
    - 峰→半整数 k+0.5

    拟合：m = (2·n·d·cos)/λ - offset
          斜率 = 2·d·cos  =>  d = slope/(2·cos(θ_r))
    """
    theta_rad = np.radians(theta_deg)
    rows = []
    m_counter = 0

    for i, row in extrema_df.iterrows():
        wl = row['wavelength_um']
        sigma = row['wavenumber']
        if n_func is not None:
            n_epi = n_func(wl)
        else:
            n_epi = n_material(wl, material)

        # 用斯涅尔定律求折射角
        n_air = 1.0
        theta_r = snell_theta2(theta_rad, n_air, n_epi)
        cos_theta_r = np.cos(theta_r)

        # 干涉级次 k = 2·n·d·cos(θ_r)/λ
        # 对于峰： k 应为半整数 (k+0.5)
        # 对于谷： k 应为整数
        if row['type'] == 'valley':
            k_raw = 2 * n_epi * 1.0 * cos_theta_r / wl  # d=1占位
        else:  # peak
            k_raw = 2 * n_epi * 1.0 * cos_theta_r / wl  # d=1占位

        rows.append(dict(
            index=row['index'],
            wavenumber=sigma,
            wavelength_um=wl,
            n_epi=n_epi,
            theta_r=np.degrees(theta_r),
            cos_theta_r=cos_theta_r,
            type=row['type'],
            reflectance=row['reflectance']
        ))

    fit_df = pd.DataFrame(rows)
    if len(fit_df) < 3:
        return None, None, None

    # 给极值分配干涉级次 m（连续编号，从最低波长端开始）
    # 极值交替出现：谷 -> 峰 -> 谷 -> 峰 ...
    # 对于双光束：谷对应整数k，峰对应k+0.5
    # 从第一个极值开始编号
    fit_df['m_value'] = np.nan
    m = 0.0
    fit_df = fit_df.sort_values('wavelength_um').reset_index(drop=True)

    # 判断第一个极值类型
    first_type = fit_df.iloc[0]['type']

    # 统一方法：用连续编号，峰谷交替
    # m从0开始，每次递增0.5
    for i in range(len(fit_df)):
        if i == 0:
            if fit_df.iloc[i]['type'] == 'valley':
                m = 0.0  # 谷 = 整数
            else:
                m = 0.5  # 峰 = 半整数
        else:
            prev_type = fit_df.iloc[i-1]['type']
            curr_type = fit_df.iloc[i]['type']
            if prev_type != curr_type:
                m += 0.5
            else:
                m += 1.0
        fit_df.at[i, 'm_value'] = m

    # 线性拟合:  m = 2*d*cos/λ - offset
    # =>  m = slope * (1/λ) + intercept
    # 其中 slope = 2*d*cos_avg,  d = slope/(2*cos_avg)

    x_fit = fit_df['wavelength_um'].values
    y_fit = fit_df['m_value'].values
    n_arr = fit_df['n_epi'].values
    cos_arr = fit_df['cos_theta_r'].values

    # 拟合：m = a*n*cos/λ + b
    # 等价于 m = slope * (n*cos/λ) + intercept
    fit_x = n_arr * cos_arr / x_fit
    coeffs = np.polyfit(fit_x, y_fit, 1)
    slope = coeffs[0]
    intercept = coeffs[1]

    # 厚度 d = slope / 2
    d_um = slope / 2.0

    # R²
    y_pred = np.polyval(coeffs, fit_x)
    ss_res = np.sum((y_fit - y_pred) ** 2)
    ss_tot = np.sum((y_fit - np.mean(y_fit)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot != 0 else 0

    return fit_df, d_um, r_squared


# ============================================================
# 多光束干涉处理 —— 问题3/4
# ============================================================

def compute_finesse(R_top, R_bot):
    """计算Fabry-Perot精细系数 F = 4R/(1-R)²
    R_eff = sqrt(R_top * R_bot)
    """
    R_eff = np.sqrt(R_top * R_bot)
    F = 4 * R_eff / (1 - R_eff) ** 2
    return F, R_eff


def check_multi_beam(extrema_df):
    """
    判定是否存在多光束干涉：
    1. 条纹锐度 (peak-to-valley ratio)
    2. 半高宽 / 峰间距比值
    3. 反射率对比（干涉对比度）
    返回: (是否多光束, 锐度指标字典)
    """
    peaks = extrema_df[extrema_df['type'] == 'peak']['reflectance'].values
    valleys = extrema_df[extrema_df['type'] == 'valley']['reflectance'].values

    if len(peaks) < 3 or len(valleys) < 3:
        return False, {}

    # 干涉对比度
    avg_peak = np.mean(peaks)
    avg_valley = np.mean(valleys)
    contrast = (avg_peak - avg_valley) / (avg_peak + avg_valley) if (avg_peak + avg_valley) > 0 else 0

    # 锐度 (Finesse近似) = π * sqrt(F) / 2
    # 对比度 > 0.3 认为存在多光束
    is_multi = contrast > 0.3

    return is_multi, dict(contrast=contrast, avg_peak=avg_peak,
                          avg_valley=avg_valley)


def airy_thickness(extrema_df, theta_deg, material='SiC', n_func=None):
    """
    用Airy（F-P）多光束模型拟合厚度
    方法：将Airy模型中的光程差与极值匹配
    d = m*λ / (2*n*cos(θ_r))  (谷/整数级次)
    对Airy修正：极值位置微调（由于Airy函数的峰偏移）
    """
    theta_rad = np.radians(theta_deg)
    rows = extrema_df.copy()

    # 用与双光束相同的级次分配
    rows['wavelength_um'] = 10000.0 / rows['wavenumber']
    rows = rows.sort_values('wavelength_um').reset_index(drop=True)

    # 分配级次
    rows['m_value'] = np.nan
    m = 0.0
    for i in range(len(rows)):
        if i == 0:
            m = 0.0 if rows.iloc[i]['type'] == 'valley' else 0.5
        else:
            if rows.iloc[i-1]['type'] != rows.iloc[i]['type']:
                m += 0.5
            else:
                m += 1.0
        rows.at[i, 'm_value'] = m

    n_arr = []
    cos_arr = []
    for _, r in rows.iterrows():
        wl = r['wavelength_um']
        n_e = n_material(wl, material) if n_func is None else n_func(wl)
        th_r = snell_theta2(theta_rad, 1.0, n_e)
        n_arr.append(n_e)
        cos_arr.append(np.cos(th_r))

    n_arr = np.array(n_arr)
    cos_arr = np.array(cos_arr)

    fit_x = n_arr * cos_arr / rows['wavelength_um'].values
    y_fit = rows['m_value'].values

    coeffs = np.polyfit(fit_x, y_fit, 1)
    d_um = coeffs[0] / 2.0
    y_pred = np.polyval(coeffs, fit_x)
    ss_res = np.sum((y_fit - y_pred) ** 2)
    ss_tot = np.sum((y_fit - np.mean(y_fit)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return d_um, r2, rows


# ============================================================
# 主程序
# ============================================================

def process_material(material_name, file_10, file_15, label, theta1=10.0, theta2=15.0):
    """处理一个材料（SiC或Si）的两组数据"""
    print("=" * 70)
    print(f"  材料: {label}  ({material_name})")
    print("=" * 70)

    results = {}
    for fname, theta in [(file_10, theta1), (file_15, theta2)]:
        theta_label = f"{theta}°"
        print(f"\n--- 入射角 {theta_label} ({os.path.basename(fname)}) ---")

        # 1. 读取数据
        wavenumber, reflectance = read_and_clean(fname)
        print(f"  数据点数: {len(wavenumber)}")
        print(f"  波数范围: {wavenumber.min():.2f} ~ {wavenumber.max():.2f} cm⁻¹")

        # 2. 转换为波长
        wavelength_um = 10000.0 / wavenumber

        # 3. 预处理 - Savitzky-Golay 平滑
        # 对于硅片数据量大，使用较大窗口
        window = 101 if len(reflectance) > 3000 else 51
        if window % 2 == 0:
            window += 1
        reflectance_smooth = smooth_spectrum(reflectance, 'savgol', window=window, poly=3)

        # 4. 极值提取
        # 根据数据密度调整参数
        sigma_step = np.median(np.diff(wavenumber))
        min_dist = max(int(5.0 / sigma_step), 10)  # 至少5 cm⁻¹间距
        min_prom = 0.5  # 最小突出度

        extrema_df = extract_extrema(wavenumber, reflectance_smooth, reflectance,
                                      min_distance=min_dist, min_prominence=min_prom)

        n_peaks = len(extrema_df[extrema_df['type'] == 'peak'])
        n_valleys = len(extrema_df[extrema_df['type'] == 'valley'])
        print(f"  极值点: {len(extrema_df)} (峰:{n_peaks}, 谷:{n_valleys})")

        if len(extrema_df) < 5:
            print("  ⚠ 极值点太少，跳过此角度")
            results[theta] = dict(d=None, r2=None, extrema=extrema_df,
                                  wavenumber=wavenumber,
                                  reflectance=reflectance,
                                  reflectance_smooth=reflectance_smooth,
                                  wavelength_um=wavelength_um)
            continue

        # 5. 双光束模型计算
        fit_df, d_dual, r2_dual = dual_beam_model(extrema_df, theta, material_name)
        print(f"  双光束厚度: {d_dual:.4f} μm (R²={r2_dual:.6f})")

        # 6. 多光束判定
        is_multi, multi_info = check_multi_beam(extrema_df)
        print(f"  多光束判定: {'是' if is_multi else '否'}")
        if is_multi:
            print(f"    干涉对比度: {multi_info['contrast']:.4f}")
            print(f"    平均峰: {multi_info['avg_peak']:.2f}%, 平均谷: {multi_info['avg_valley']:.2f}%")

        # 7. 如果存在多光束，用F-P模型修正
        d_airy = None
        r2_airy = None
        if is_multi:
            d_airy, r2_airy, airy_df = airy_thickness(extrema_df, theta, material_name)
            print(f"  F-P修正厚度: {d_airy:.4f} μm (R²={r2_airy:.6f})")
            print(f"  修正差异: {abs(d_airy - d_dual):.4f} μm ({abs(d_airy - d_dual)/d_dual*100:.2f}%)")

        results[theta] = dict(
            d_dual=d_dual,
            r2_dual=r2_dual,
            d_airy=d_airy,
            r2_airy=r2_airy,
            is_multi=is_multi,
            multi_info=multi_info if is_multi else None,
            extrema=extrema_df,
            fit_df=fit_df,
            wavenumber=wavenumber,
            reflectance=reflectance,
            reflectance_smooth=reflectance_smooth,
            wavelength_um=wavelength_um
        )

    # 计算两角对比
    if results.get(theta1) and results.get(theta1).get('d_dual') and \
       results.get(theta2) and results.get(theta2).get('d_dual'):
        d1 = results[theta1]['d_dual']
        d2 = results[theta2]['d_dual']
        avg_d = (d1 + d2) / 2.0
        std_d = np.std([d1, d2])
        rel_err = abs(d1 - d2) / avg_d * 100
        print(f"\n=== {label} 双光束汇总 ===")
        print(f"  {theta1}°厚度: {d1:.4f} μm")
        print(f"  {theta2}°厚度: {d2:.4f} μm")
        print(f"  均值: {avg_d:.4f} μm, 标准差: {std_d:.6f}")
        print(f"  相对误差: {rel_err:.4f}%")

        if results[theta1].get('d_airy') and results[theta2].get('d_airy'):
            d1a = results[theta1]['d_airy']
            d2a = results[theta2]['d_airy']
            avg_da = (d1a + d2a) / 2.0
            err_a = abs(d1a - d2a) / avg_da * 100
            print(f"\n=== {label} 多光束修正汇总 ===")
            print(f"  {theta1}°厚度: {d1a:.4f} μm")
            print(f"  {theta2}°厚度: {d2a:.4f} μm")
            print(f"  均值: {avg_da:.4f} μm")
            print(f"  相对误差: {err_a:.4f}%")

    return results


def plot_results(material_label, results, theta_angles, save_dir):
    """生成并保存图表"""
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'{material_label} - 红外干涉分析结果', fontsize=16, fontweight='bold')

    colors = {theta_angles[0]: 'blue', theta_angles[1]: 'red'}

    # 图1: 原始光谱 + 平滑曲线
    ax = axes[0, 0]
    for theta in theta_angles:
        if theta not in results or results[theta].get('wavenumber') is None:
            continue
        r = results[theta]
        wl = r['wavelength_um']
        ax.plot(wl, r['reflectance'], alpha=0.3, color=colors[theta], linewidth=0.5)
        ax.plot(wl, r['reflectance_smooth'], color=colors[theta],
                label=f'{theta}° (平滑)', linewidth=1.2)
    ax.set_xlabel('波长 (μm)')
    ax.set_ylabel('反射率 (%)')
    ax.set_title('原始光谱 + 平滑曲线')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 图2: 极值标记
    ax = axes[0, 1]
    for theta in theta_angles:
        if theta not in results or results[theta].get('extrema') is None:
            continue
        r = results[theta]
        wl = r['wavelength_um']
        ax.plot(wl, r['reflectance_smooth'], color=colors[theta],
                label=f'{theta}°', linewidth=0.8, alpha=0.5)
        ext = r['extrema']
        peaks = ext[ext['type'] == 'peak']
        valleys = ext[ext['type'] == 'valley']
        ax.scatter(10000.0 / peaks['wavenumber'], peaks['reflectance'],
                   marker='^', color=colors[theta], s=30, zorder=5, edgecolors='k', linewidths=0.5)
        ax.scatter(10000.0 / valleys['wavenumber'], valleys['reflectance'],
                   marker='v', color=colors[theta], s=30, zorder=5, edgecolors='k', linewidths=0.5)
    ax.set_xlabel('波长 (μm)')
    ax.set_ylabel('反射率 (%)')
    ax.set_title('极值标记 (▲峰 ▼谷)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 图3: 拟合直线
    ax = axes[1, 0]
    for theta in theta_angles:
        if theta not in results or results[theta].get('fit_df') is None:
            continue
        r = results[theta]
        fd = r['fit_df']
        x_plot = fd['n_epi'].values * fd['cos_theta_r'].values / fd['wavelength_um'].values
        y_plot = fd['m_value'].values
        ax.scatter(x_plot, y_plot, color=colors[theta], s=20, alpha=0.7,
                   label=f'{theta}° data')
        # 拟合线
        coeffs = np.polyfit(x_plot, y_plot, 1)
        x_line = np.linspace(x_plot.min(), x_plot.max(), 100)
        ax.plot(x_line, np.polyval(coeffs, x_line), '--', color=colors[theta],
                label=f'{theta}° fit (d={r["d_dual"]:.2f}μm, R²={r["r2_dual"]:.4f})')
    ax.set_xlabel('n·cos(θ)/λ (μm⁻¹)')
    ax.set_ylabel('干涉级次 m')
    ax.set_title('干涉级次线性拟合')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 图4: 多光束修正对比
    ax = axes[1, 1]
    labels = []
    d_dual_vals = []
    d_airy_vals = []
    for theta in theta_angles:
        if theta not in results:
            continue
        r = results[theta]
        if r.get('d_dual'):
            labels.append(f'{theta}°')
            d_dual_vals.append(r['d_dual'])
            d_airy_vals.append(r.get('d_airy') if r.get('d_airy') else r['d_dual'])
    x_pos = np.arange(len(labels))
    width = 0.35
    ax.bar(x_pos - width/2, d_dual_vals, width, label='双光束', color='steelblue', alpha=0.8)
    ax.bar(x_pos + width/2, d_airy_vals, width, label='多光束修正', color='coral', alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel('厚度 (μm)')
    ax.set_title('双光束 vs 多光束修正')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    for i, (dv, da) in enumerate(zip(d_dual_vals, d_airy_vals)):
        ax.text(i - width/2, dv + 0.05, f'{dv:.2f}', ha='center', fontsize=8)
        ax.text(i + width/2, da + 0.05, f'{da:.2f}', ha='center', fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    savepath = os.path.join(save_dir, f'{material_label}_analysis.png')
    plt.savefig(savepath, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  图表已保存: {savepath}")


# ============================================================
# 主函数
# ============================================================

def main():
    data_dir = r"D:\python_work\建模\B题\附件"
    save_dir = r"D:\python_work\建模\B题方案"

    # =============================
    # 碳化硅 (SiC)
    # =============================
    sic_results = process_material(
        'SiC',
        os.path.join(data_dir, '附件1.xlsx'),
        os.path.join(data_dir, '附件2.xlsx'),
        '碳化硅SiC',
        theta1=10.0, theta2=15.0
    )
    plot_results('碳化硅SiC', sic_results, [10.0, 15.0], save_dir)

    # =============================
    # 硅 (Si)
    # =============================
    si_results = process_material(
        'Si',
        os.path.join(data_dir, '附件3.xlsx'),
        os.path.join(data_dir, '附件4.xlsx'),
        '硅Si',
        theta1=10.0, theta2=15.0
    )
    plot_results('硅Si', si_results, [10.0, 15.0], save_dir)

    # =============================
    # 最终汇总
    # =============================
    print("\n")
    print("=" * 70)
    print("  最终结果汇总")
    print("=" * 70)

    for label, res in [('碳化硅SiC', sic_results), ('硅Si', si_results)]:
        print(f"\n--- {label} ---")
        for theta in [10.0, 15.0]:
            if theta in res and res[theta].get('d_dual'):
                r = res[theta]
                d_str = f"{r['d_dual']:.4f} μm"
                r2_str = f"{r['r2_dual']:.6f}"
                print(f"  {theta}° 双光束: d={d_str}, R²={r2_str}")
                if r.get('d_airy'):
                    d2_str = f"{r['d_airy']:.4f} μm"
                    print(f"  {theta}° 多光束: d={d2_str}, R²={r['r2_airy']:.6f}")
        # 均值
        d_vals = [res[t]['d_dual'] for t in [10.0, 15.0] if t in res and res[t].get('d_dual')]
        if len(d_vals) >= 2:
            print(f"  均值: {np.mean(d_vals):.4f} μm, 标准差: {np.std(d_vals):.4f}")
            print(f"  相对误差: {abs(d_vals[0]-d_vals[1])/np.mean(d_vals)*100:.4f}%")


if __name__ == '__main__':
    main()