"""
矿井突水水流漫延模型 - 图形可视化
绘制：巷道网络图、水流漫延热力图、逃生路径图
"""

import numpy as np
import math
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，保存图片
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe
from collections import defaultdict
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 从solution.py导入核心函数
from solution import (load_mine_data, build_structures, simulate_water_spread,
                      plan_escape, find_closest,
                      TUNNEL_WIDTH, TUNNEL_HEIGHT, INITIAL_LEVEL, Q_SOURCE,
                      SPEED_NORMAL, SPEED_DOWNSTREAM, SPEED_UPSTREAM, WATER_DANGER,
                      SRC_A1, SRC_B1, DELAY_1, EXITS_1, WORKERS_1,
                      SRC_A2, SRC_B2, DELAY_2, EXITS_2, WORKERS_2)


def get_tunnel_color_by_arrival(t_arr, t_max):
    """根据水头到达时间返回颜色(蓝-浅蓝渐变)"""
    if t_arr >= 1e10:
        return (0.85, 0.85, 0.85, 0.3)  # 未到达-灰色
    ratio = min(t_arr / t_max, 1.0)
    # 深蓝->浅蓝->青
    r = 0.0 + 0.2 * ratio
    g = 0.2 + 0.6 * ratio
    b = 0.8 - 0.1 * ratio
    return (r, g, b, 0.7)


def get_tunnel_color_by_fill(t_fill, t_max):
    """根据充满水时刻返回颜色"""
    if t_fill >= 1e10:
        return (0.85, 0.85, 0.85, 0.3)  # 未充满-灰色
    ratio = min(t_fill / t_max, 1.0)
    # 红->橙->黄渐变
    r = 0.8
    g = 0.2 + 0.6 * (1 - ratio)
    b = 0.1 + 0.2 * ratio
    return (r, g, b, 0.7)


def plot_network(nodes, tunnels, title, save_path,
                 node_arrival=None, tunnel_fill=None, tunnel_dir=None,
                 burst_points=None, exit_points=None, worker_points=None,
                 worker_paths=None, highlight_tunnels=None):
    """
    绘制矿井巷道网络图

    参数:
      nodes: {nid: (x,y,z)}
      tunnels: [(tid, n1, n2), ...]
      node_arrival: 水流到达时间（可选，用于着色）
      tunnel_fill: 巷道充满时间（可选，用于着色）
      tunnel_dir: 水流方向（可选）
      burst_points: [(x,y,z), ...] 突水点坐标
      exit_points: [(x,y,z), ...] 出入口坐标
      worker_points: [(x,y,z), ...] 工人坐标
      worker_paths: [[(nid,x,y,z,t,tid),...], ...] 逃生路径
      highlight_tunnels: 要高亮显示的巷道ID集合
    """
    fig, ax = plt.subplots(1, 1, figsize=(16, 14))

    # 1. 绘制所有巷道（灰色底图）
    all_x = [nodes[n][0] for n in nodes]
    all_y = [nodes[n][1] for n in nodes]

    if node_arrival is not None:
        # 计算最大到达时间（排除inf）
        finite_arrivals = [t for t in node_arrival.values() if t < 1e10]
        t_max = max(finite_arrivals) if finite_arrivals else 1.0
    else:
        t_max = 1.0

    # 绘制巷道
    for tid, n1, n2 in tunnels:
        x1, y1 = nodes[n1][0], nodes[n1][1]
        x2, y2 = nodes[n2][0], nodes[n2][1]

        if tunnel_fill is not None and tid in tunnel_fill:
            color = get_tunnel_color_by_fill(tunnel_fill[tid], t_max)
            lw = 1.5
        elif node_arrival is not None:
            t1 = node_arrival.get(n1, 1e10)
            t2 = node_arrival.get(n2, 1e10)
            t_earlier = min(t1, t2)
            color = get_tunnel_color_by_arrival(t_earlier, t_max)
            lw = 1.5
        else:
            color = (0.6, 0.6, 0.6, 0.4)
            lw = 0.8

        ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, zorder=1)

        # 绘制水流方向箭头
        if tunnel_dir is not None and tid in tunnel_dir:
            from_n, to_n = tunnel_dir[tid]
            fx, fy = nodes[from_n][0], nodes[from_n][1]
            tx, ty = nodes[to_n][0], nodes[to_n][1]
            mx, my = (fx + tx) / 2, (fy + ty) / 2
            dx, dy = tx - fx, ty - fy
            norm = math.sqrt(dx**2 + dy**2)
            if norm > 0:
                dx, dy = dx / norm * 80, dy / norm * 80
                ax.annotate('', xy=(mx + dx, my + dy), xytext=(mx, my),
                           arrowprops=dict(arrowstyle='->', color='navy',
                                          lw=1.2, mutation_scale=12),
                           zorder=3)

    # 2. 绘制节点（小点）
    ax.scatter(all_x, all_y, c='steelblue', s=3, alpha=0.4, zorder=2)

    # 3. 绘制突水点
    if burst_points:
        for i, bp in enumerate(burst_points):
            ax.scatter(bp[0], bp[1], c='red', s=200, marker='*',
                      edgecolors='darkred', linewidths=1.5, zorder=10,
                      label=f'突水点' if i == 0 else None)
            ax.annotate(f'突水{chr(65+i+1) if i > 0 else "A"}',
                       xy=(bp[0], bp[1]), fontsize=9, fontweight='bold',
                       color='darkred', ha='left', va='bottom',
                       xytext=(10, 10), textcoords='offset points',
                       path_effects=[pe.withStroke(linewidth=3, foreground='white')],
                       zorder=10)

    # 4. 绘制出入口
    if exit_points:
        for i, ep in enumerate(exit_points):
            ax.scatter(ep[0], ep[1], c='lime', s=150, marker='D',
                      edgecolors='darkgreen', linewidths=2, zorder=9,
                      label=f'出入口' if i == 0 else None)
            ax.annotate(f'出入口{i+1}',
                       xy=(ep[0], ep[1]), fontsize=9, fontweight='bold',
                       color='darkgreen', ha='right', va='top',
                       xytext=(-10, -10), textcoords='offset points',
                       path_effects=[pe.withStroke(linewidth=3, foreground='white')],
                       zorder=9)

    # 5. 绘制工人位置
    if worker_points:
        colors_w = ['#FF6B00', '#FF00FF', '#00FFFF']
        for i, wp in enumerate(worker_points):
            ax.scatter(wp[0], wp[1], c=colors_w[i % 3], s=120, marker='o',
                      edgecolors='black', linewidths=1.5, zorder=8,
                      label=f'工人{i+1}' if i < 3 else None)
            ax.annotate(f'工人{i+1}',
                       xy=(wp[0], wp[1]), fontsize=9, fontweight='bold',
                       color=colors_w[i % 3], ha='center', va='bottom',
                       xytext=(0, 12), textcoords='offset points',
                       path_effects=[pe.withStroke(linewidth=3, foreground='white')],
                       zorder=8)

    # 6. 绘制逃生路径
    if worker_paths:
        path_colors = ['#FF6B00', '#FF00FF', '#00FFFF']
        for i, path in enumerate(worker_paths):
            if len(path) < 2:
                continue
            px = [p[1] for p in path]
            py = [p[2] for p in path]
            ax.plot(px, py, color=path_colors[i % 3], linewidth=3, alpha=0.8,
                   linestyle='-', zorder=7,
                   label=f'工人{i+1}逃生路径')
            # 路径点标记
            ax.scatter(px[1:-1], py[1:-1], c=path_colors[i % 3], s=20,
                      edgecolors='black', linewidths=0.5, zorder=7, alpha=0.7)

    # 图例和标签
    ax.set_xlabel('X 坐标 (m)', fontsize=12)
    ax.set_ylabel('Y 坐标 (m)', fontsize=12)
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {save_path}")


def plot_water_spread_timeline(nodes, tunnels, node_arrival, burst_points,
                                title, save_path):
    """绘制水流漫延时间线（水头到达时间直方图）"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 左图：到达时间分布
    finite_arrivals = [t for t in node_arrival.values() if t < 1e10]
    if finite_arrivals:
        axes[0].hist(finite_arrivals, bins=50, color='steelblue', edgecolor='navy',
                     alpha=0.7)
        axes[0].set_xlabel('水头到达时间 (分钟)', fontsize=11)
        axes[0].set_ylabel('节点数量', fontsize=11)
        axes[0].set_title('水流到达时间分布', fontsize=13, fontweight='bold')
        axes[0].grid(True, alpha=0.3)

    # 右图：累计到达曲线
    if finite_arrivals:
        sorted_t = np.sort(finite_arrivals)
        cumulative = np.arange(1, len(sorted_t) + 1) / len(sorted_t) * 100
        axes[1].plot(sorted_t, cumulative, color='royalblue', linewidth=2)
        axes[1].fill_between(sorted_t, cumulative, alpha=0.2, color='royalblue')
        axes[1].set_xlabel('时间 (分钟)', fontsize=11)
        axes[1].set_ylabel('已到达节点占比 (%)', fontsize=11)
        axes[1].set_title('水流漫延进度', fontsize=13, fontweight='bold')
        axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {save_path}")


def plot_escape_comparison(nodes, tunnels, node_arrival_single, node_arrival_dual,
                           tunnel_dir_single, tunnel_dir_dual,
                           worker_paths_single, worker_paths_dual,
                           title, save_path):
    """对比单水源和双水源下的逃生路径"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 10))

    for ax, node_arr, tunnel_d, w_paths, subtitle in [
        (ax1, node_arrival_single, tunnel_dir_single, worker_paths_single, '单突水点'),
        (ax2, node_arrival_dual, tunnel_dir_dual, worker_paths_dual, '双突水点')
    ]:
        # 绘制巷道
        finite_arrivals = [t for t in node_arr.values() if t < 1e10]
        t_max = max(finite_arrivals) if finite_arrivals else 1.0

        for tid, n1, n2 in tunnels:
            x1, y1 = nodes[n1][0], nodes[n1][1]
            x2, y2 = nodes[n2][0], nodes[n2][1]
            t1 = node_arr.get(n1, 1e10)
            t2 = node_arr.get(n2, 1e10)
            t_earlier = min(t1, t2)
            color = get_tunnel_color_by_arrival(t_earlier, t_max)
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=1.0, zorder=1)

        # 工人路径
        path_colors = ['#FF6B00', '#FF00FF', '#00FFFF']
        for i, path in enumerate(w_paths):
            if len(path) < 2:
                continue
            px = [p[1] for p in path]
            py = [p[2] for p in path]
            ax.plot(px, py, color=path_colors[i % 3], linewidth=3, alpha=0.9,
                   linestyle='-', zorder=7)
            ax.scatter(px[0], py[0], c=path_colors[i % 3], s=100, marker='o',
                      edgecolors='black', linewidths=1.5, zorder=8)
            ax.scatter(px[-1], py[-1], c=path_colors[i % 3], s=100, marker='D',
                      edgecolors='black', linewidths=1.5, zorder=8)
            # 标注时间
            t_start = path[0][4]
            t_end = path[-1][4]
            ax.annotate(f'工人{i+1}: {t_end - t_start:.1f}min',
                       xy=(px[-1], py[-1]), fontsize=8,
                       color=path_colors[i % 3], fontweight='bold',
                       ha='left', va='bottom',
                       xytext=(5, 5), textcoords='offset points',
                       path_effects=[pe.withStroke(linewidth=2, foreground='white')],
                       zorder=9)

        ax.set_xlabel('X 坐标 (m)', fontsize=11)
        ax.set_ylabel('Y 坐标 (m)', fontsize=11)
        ax.set_title(subtitle, fontsize=14, fontweight='bold')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.2)

    fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已保存: {save_path}")


def main():
    print("=" * 60)
    print("矿井突水模型 - 图形可视化")
    print("=" * 60)

    base_dir = r'd:/python_work/建模/D题'
    attach_dir = f'{base_dir}/附件'
    img_dir = f'{base_dir}/images'
    os.makedirs(img_dir, exist_ok=True)

    # 加载数据
    print("\n加载数据...")
    nodes1, tunnels1 = load_mine_data(f'{attach_dir}/附件1.xlsx')
    nodes2, tunnels2 = load_mine_data(f'{attach_dir}/附件2.xlsx')
    print(f"  附件1: {len(nodes1)} 节点, {len(tunnels1)} 巷道")
    print(f"  附件2: {len(nodes2)} 节点, {len(tunnels2)} 巷道")

    # =================================================================
    # 图1: 矿井巷道网络基础图
    # =================================================================
    print("\n绘制矿井网络图...")
    plot_network(nodes1, tunnels1,
                 '附件1 矿井巷道网络',
                 f'{img_dir}/1_1_网络图_附件1.png')
    plot_network(nodes2, tunnels2,
                 '附件2 矿井巷道网络',
                 f'{img_dir}/1_2_网络图_附件2.png')

    # =================================================================
    # 问题1: 单突水点水流漫延
    # =================================================================
    print("\n问题1: 单突水点水流漫延可视化...")
    print("  [附件1]")
    res1_1 = simulate_water_spread(nodes1, tunnels1, [(SRC_A1, 0.0)])
    plot_network(nodes1, tunnels1,
                 '问题1 - 附件1 单突水点水流漫延（水头到达时间）',
                 f'{img_dir}/2_1_问题1_附件1_到达时间.png',
                 node_arrival=res1_1[0], tunnel_dir=res1_1[3],
                 burst_points=[SRC_A1])

    plot_network(nodes1, tunnels1,
                 '问题1 - 附件1 单突水点水流漫延（巷道充满时间）',
                 f'{img_dir}/2_2_问题1_附件1_充满时间.png',
                 tunnel_fill=res1_1[1], tunnel_dir=res1_1[3],
                 burst_points=[SRC_A1])

    plot_water_spread_timeline(nodes1, tunnels1, res1_1[0], [SRC_A1],
                               '问题1 - 附件1 水流漫延时间分析',
                               f'{img_dir}/2_3_问题1_附件1_时间线.png')

    print("  [附件2]")
    res1_2 = simulate_water_spread(nodes2, tunnels2, [(SRC_A2, 0.0)])
    plot_network(nodes2, tunnels2,
                 '问题1 - 附件2 单突水点水流漫延（水头到达时间）',
                 f'{img_dir}/2_4_问题1_附件2_到达时间.png',
                 node_arrival=res1_2[0], tunnel_dir=res1_2[3],
                 burst_points=[SRC_A2])

    plot_network(nodes2, tunnels2,
                 '问题1 - 附件2 单突水点水流漫延（巷道充满时间）',
                 f'{img_dir}/2_5_问题1_附件2_充满时间.png',
                 tunnel_fill=res1_2[1], tunnel_dir=res1_2[3],
                 burst_points=[SRC_A2])

    plot_water_spread_timeline(nodes2, tunnels2, res1_2[0], [SRC_A2],
                               '问题1 - 附件2 水流漫延时间分析',
                               f'{img_dir}/2_6_问题1_附件2_时间线.png')

    # =================================================================
    # 问题2: 单突水点逃生路径
    # =================================================================
    print("\n问题2: 单突水点逃生路径可视化...")
    T2 = 1.0

    print("  [附件1]")
    paths_2_1 = []
    for i, wp in enumerate(WORKERS_1):
        p = plan_escape(wp, nodes1, tunnels1,
                        res1_1[0], res1_1[1], res1_1[2], res1_1[3],
                        EXITS_1, T2)
        paths_2_1.append(p)

    plot_network(nodes1, tunnels1,
                 '问题2 - 附件1 逃生路径（单突水点, t=1min通知）',
                 f'{img_dir}/3_1_问题2_附件1_逃生路径.png',
                 node_arrival=res1_1[0], tunnel_dir=res1_1[3],
                 burst_points=[SRC_A1],
                 exit_points=EXITS_1,
                 worker_points=WORKERS_1,
                 worker_paths=paths_2_1)

    print("  [附件2]")
    paths_2_2 = []
    for i, wp in enumerate(WORKERS_2):
        p = plan_escape(wp, nodes2, tunnels2,
                        res1_2[0], res1_2[1], res1_2[2], res1_2[3],
                        EXITS_2, T2)
        paths_2_2.append(p)

    plot_network(nodes2, tunnels2,
                 '问题2 - 附件2 逃生路径（单突水点, t=1min通知）',
                 f'{img_dir}/3_2_问题2_附件2_逃生路径.png',
                 node_arrival=res1_2[0], tunnel_dir=res1_2[3],
                 burst_points=[SRC_A2],
                 exit_points=EXITS_2,
                 worker_points=WORKERS_2,
                 worker_paths=paths_2_2)

    # =================================================================
    # 问题3: 双突水点水流漫延
    # =================================================================
    print("\n问题3: 双突水点水流漫延可视化...")
    print(f"  [附件1] A1(t=0) + B1(t={DELAY_1})")
    res3_1 = simulate_water_spread(nodes1, tunnels1,
                                    [(SRC_A1, 0.0), (SRC_B1, DELAY_1)])
    plot_network(nodes1, tunnels1,
                 f'问题3 - 附件1 双突水点水流漫延（A1+4min后B1）',
                 f'{img_dir}/4_1_问题3_附件1_双水源.png',
                 node_arrival=res3_1[0], tunnel_dir=res3_1[3],
                 burst_points=[SRC_A1, SRC_B1])

    print(f"  [附件2] A2(t=0) + B2(t={DELAY_2})")
    res3_2 = simulate_water_spread(nodes2, tunnels2,
                                    [(SRC_A2, 0.0), (SRC_B2, DELAY_2)])
    plot_network(nodes2, tunnels2,
                 f'问题3 - 附件2 双突水点水流漫延（A2+5min后B2）',
                 f'{img_dir}/4_2_问题3_附件2_双水源.png',
                 node_arrival=res3_2[0], tunnel_dir=res3_2[3],
                 burst_points=[SRC_A2, SRC_B2])

    # =================================================================
    # 问题4: 双突水点逃生路径调整
    # =================================================================
    print("\n问题4: 双突水点逃生路径调整可视化...")
    T4_1 = DELAY_1 + 1.0  # 5 min
    T4_2 = DELAY_2 + 1.0  # 6 min

    print(f"  [附件1] t={T4_1} min")
    paths_4_1 = []
    for i, wp in enumerate(WORKERS_1):
        p = plan_escape(wp, nodes1, tunnels1,
                        res3_1[0], res3_1[1], res3_1[2], res3_1[3],
                        EXITS_1, T4_1)
        paths_4_1.append(p)

    plot_network(nodes1, tunnels1,
                 f'问题4 - 附件1 双突水点逃生路径（t={T4_1:.0f}min通知）',
                 f'{img_dir}/5_1_问题4_附件1_逃生路径.png',
                 node_arrival=res3_1[0], tunnel_dir=res3_1[3],
                 burst_points=[SRC_A1, SRC_B1],
                 exit_points=EXITS_1,
                 worker_points=WORKERS_1,
                 worker_paths=paths_4_1)

    print(f"  [附件2] t={T4_2} min")
    paths_4_2 = []
    for i, wp in enumerate(WORKERS_2):
        p = plan_escape(wp, nodes2, tunnels2,
                        res3_2[0], res3_2[1], res3_2[2], res3_2[3],
                        EXITS_2, T4_2)
        paths_4_2.append(p)

    plot_network(nodes2, tunnels2,
                 f'问题4 - 附件2 双突水点逃生路径（t={T4_2:.0f}min通知）',
                 f'{img_dir}/5_2_问题4_附件2_逃生路径.png',
                 node_arrival=res3_2[0], tunnel_dir=res3_2[3],
                 burst_points=[SRC_A2, SRC_B2],
                 exit_points=EXITS_2,
                 worker_points=WORKERS_2,
                 worker_paths=paths_4_2)

    # =================================================================
    # 对比图：单水源 vs 双水源逃生路径
    # =================================================================
    print("\n绘制对比图...")
    plot_escape_comparison(nodes1, tunnels1,
                           res1_1[0], res3_1[0],
                           res1_1[3], res3_1[3],
                           paths_2_1, paths_4_1,
                           '附件1 逃生路径对比（单突水点 vs 双突水点）',
                           f'{img_dir}/6_1_附件1_逃生对比.png')

    plot_escape_comparison(nodes2, tunnels2,
                           res1_2[0], res3_2[0],
                           res1_2[3], res3_2[3],
                           paths_2_2, paths_4_2,
                           '附件2 逃生路径对比（单突水点 vs 双突水点）',
                           f'{img_dir}/6_2_附件2_逃生对比.png')

    # =================================================================
    # 完成
    # =================================================================
    print("\n" + "=" * 60)
    print("全部图形绘制完成!")
    print(f"图片目录: {img_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()