"""
矿井突水水流漫延模型与逃生方案 - 完整求解
2025年高教社杯全国大学生数学建模竞赛 D题

============================================================
模型假设与参数
============================================================
- 巷道断面：宽4m × 高3m 的矩形
- 初始水位：0.1m（水流首次到达后保持的水位，对应截面积 A0 = 0.4 m²）
- 突水量：单点 Q = 30 m³/min
- 水流仅沿水平巷道和下行巷道（Z不升高）流动
- 分叉节点处：入流在水平/下行出边之间平均分配
- 工人速度：无水 4 m/s, 水面≤0.3m时顺水 2 m/s 逆水 1 m/s, 水面>0.3m 禁行
- 逃生通知时间：问题2在突水后1分钟; 问题4在第二突水点突水后1分钟
============================================================

算法思路：
  水流漫延：基于高程DAG的事件驱动模拟
    1. 构建DAG: 只保留 Z_dest <= Z_src 的有向边，排除循环
    2. 优先队列驱动水流传播，按水头到达时间排序
    3. 节点处入流量在出边间平均分配
    4. 多源汇合时流量叠加，下游重新传播
  逃生路径：Dijkstra在时变图上
    1. 边权重 = 穿越时间，根据当前时刻水面状况决定速度
    2. 动态判断每条巷道在穿越时刻的水深
"""

import numpy as np
import heapq
from collections import defaultdict
import math
import sys

# ============================================================
# 全局物理常数
# ============================================================
TUNNEL_WIDTH = 4.0                # 巷道宽度 (m)
TUNNEL_HEIGHT = 3.0               # 巷道高度 (m)
INITIAL_LEVEL = 0.1               # 初始水位 (m)
A0 = TUNNEL_WIDTH * INITIAL_LEVEL # 0.4 m² 初始水流截面积
Q_SOURCE = 30.0                   # 单点突水量 (m³/min)
FILL_VOL_PER_M = TUNNEL_WIDTH * (TUNNEL_HEIGHT - INITIAL_LEVEL)  # 11.6 m³/m 单位长度填充体积

# 逃生速度 (m/min)
SPEED_NORMAL = 240.0              # 4 m/s 无水
SPEED_DOWNSTREAM = 120.0          # 2 m/s 顺水(水面≤0.3m)
SPEED_UPSTREAM = 60.0             # 1 m/s 逆水(水面≤0.3m)
WATER_DANGER = 0.3                # 涉水阈值(m)

EPS = 1e-8

# ============================================================
# 数据加载
# ============================================================
def load_mine_data(filepath):
    """加载矿井数据
    返回: nodes: {node_id: (x, y, z)}, tunnels: [(tid, n1, n2), ...]
    """
    import pandas as pd
    # 文件有两行表头：第一行合并单元格，第二行实际列名
    df_pts = pd.read_excel(filepath, sheet_name='端点', header=1)
    df_tun = pd.read_excel(filepath, sheet_name='巷道', header=0)

    # 去除列名前后空格
    df_pts.columns = [str(c).strip() for c in df_pts.columns]
    df_tun.columns = [str(c).strip() for c in df_tun.columns]

    # 找到坐标列（可能是 'x (m)' 或 '端点坐标' 等变体）
    pts_cols = list(df_pts.columns)
    # 通常结构: [端点编号, x, y, z]
    coord_col_x = pts_cols[1] if len(pts_cols) > 1 else 'x (m)'
    coord_col_y = pts_cols[2] if len(pts_cols) > 2 else 'y (m)'
    coord_col_z = pts_cols[3] if len(pts_cols) > 3 else 'z (m)'

    nodes = {}
    for _, r in df_pts.iterrows():
        nid = str(r[pts_cols[0]]).strip()
        if not nid or nid == 'nan':
            continue
        nodes[nid] = (float(r[coord_col_x]), float(r[coord_col_y]), float(r[coord_col_z]))

    tun_cols = list(df_tun.columns)
    tunnels = []
    for _, r in df_tun.iterrows():
        tid = str(r[tun_cols[0]]).strip()
        n1 = str(r[tun_cols[1]]).strip()
        n2 = str(r[tun_cols[2]]).strip()
        if not tid or tid == 'nan':
            continue
        tunnels.append((tid, n1, n2))

    return nodes, tunnels


def build_structures(nodes, tunnels):
    """构建图结构
    返回:
      adj: 无向邻接表 {node: [(neighbor, tunnel_id, length), ...]}
      tunnel_info: {tid: (n1, n2, length)}
    """
    adj = defaultdict(list)
    tunnel_info = {}
    for tid, n1, n2 in tunnels:
        dx = nodes[n1][0] - nodes[n2][0]
        dy = nodes[n1][1] - nodes[n2][1]
        dz = nodes[n1][2] - nodes[n2][2]
        L = math.sqrt(dx*dx + dy*dy + dz*dz)
        adj[n1].append((n2, tid, L))
        adj[n2].append((n1, tid, L))
        tunnel_info[tid] = (n1, n2, L)
    return adj, tunnel_info


def find_closest(nodes, target_xyz):
    """找到距离目标坐标最近的节点"""
    tx, ty, tz = target_xyz
    best_id = None
    best_d2 = float('inf')
    for nid, (x, y, z) in nodes.items():
        d2 = (x - tx)**2 + (y - ty)**2 + (z - tz)**2
        if d2 < best_d2:
            best_d2 = d2
            best_id = nid
    return best_id, math.sqrt(best_d2)


# ============================================================
# 问题1 & 3: 水流漫延模拟
# ============================================================
def simulate_water_spread(nodes, tunnels, burst_specs):
    """
    基于高程DAG + 事件驱动的水流漫延模拟

    参数:
      burst_specs: [(coord_xyz, start_time_min), ...]
        每个突水点的三维坐标和开始突水时刻

    算法:
      1. 从各源点出发，优先队列按水头到达时间排序
      2. 水只流向 Z_dest <= Z_src + EPS (水平或下行)
      3. 节点入流量 = 各上游来流之和
      4. 出流 = 总入流 / 下游出边数
      5. 当节点入流量变大时，重新向下游传播

    返回:
      node_arrival: {node_id: earliest_arrival_time_min}
      tunnel_fill: {tunnel_id: fill_time_min}
      tunnel_q: {tunnel_id: flow_rate_m3_per_min}
      tunnel_dir: {tunnel_id: (from_node, to_node)}
      tunnel_arrival: {tunnel_id: water_head_arrival_time_min}
    """
    adj, tunnel_info = build_structures(nodes, tunnels)

    # 优先队列: (时间, 节点, 来自节点, 通过巷道)
    pq = []

    # 状态
    node_arrival = {}                    # 最早到达时间
    node_total_inflow = defaultdict(float)  # 当前总入流
    node_last_flow = {}                  # 上次处理时的总入流（用于判断是否需要重新传播）
    tunnel_dir = {}                      # 水流方向
    tunnel_q = {}                        # 巷道稳态流量

    # 初始化源点
    for coord, t0 in burst_specs:
        src, dist = find_closest(nodes, coord)
        print(f"  突水点 {coord} -> 节点 {src} (距离={dist:.4f}m), t={t0:.2f} min")
        if src not in node_arrival or t0 < node_arrival[src]:
            node_arrival[src] = t0
        old_flow = node_total_inflow[src]
        node_total_inflow[src] += Q_SOURCE
        # 如果流量增加且节点已处理过，清除last_flow以触发重新传播
        if src in node_last_flow and abs(node_total_inflow[src] - old_flow) > EPS:
            node_last_flow.pop(src, None)
        heapq.heappush(pq, (t0, src, None, None))

    while pq:
        t_u, u, from_node, from_tid = heapq.heappop(pq)

        # 过时事件
        if t_u > node_arrival.get(u, float('inf')) + EPS:
            continue

        current_flow = node_total_inflow[u]

        # 如果流量未变化且已处理过，跳过
        if u in node_last_flow and abs(current_flow - node_last_flow[u]) < EPS:
            continue
        node_last_flow[u] = current_flow

        z_u = nodes[u][2]

        # 收集有效出边（排除来向、上行、反向已定水流）
        outgoing = []
        for v, tid, L in adj[u]:
            if v == from_node:
                continue
            z_v = nodes[v][2]
            if z_v > z_u + EPS:
                continue  # 上行，水不往上流
            if tid in tunnel_dir:
                existing_from, existing_to = tunnel_dir[tid]
                if existing_to == u:
                    continue  # 已定为反方向
                if existing_from != u:
                    continue  # 方向已定但非从u出发
            outgoing.append((v, tid, L))

        if not outgoing:
            continue

        q_per_edge = current_flow / len(outgoing)

        for v, tid, L in outgoing:
            # 记录方向
            if tid not in tunnel_dir:
                tunnel_dir[tid] = (u, v)
            tunnel_q[tid] = q_per_edge

            # 水头推进速度
            v_front = q_per_edge / A0
            if v_front < EPS:
                continue
            dt = L / v_front
            t_v = t_u + dt

            if v not in node_arrival or t_v < node_arrival[v] - EPS:
                # 更早到达 -> 重置该分支
                node_arrival[v] = t_v
                node_total_inflow[v] = q_per_edge
                node_last_flow.pop(v, None)
                heapq.heappush(pq, (t_v, v, u, tid))
            elif abs(t_v - node_arrival[v]) < EPS:
                # 同时到达（多源汇合）-> 累加流量
                node_total_inflow[v] += q_per_edge
                heapq.heappush(pq, (t_v, v, u, tid))
            else:
                # 较晚到达但带来额外流量
                old_flow = node_total_inflow[v]
                node_total_inflow[v] += q_per_edge
                if v in node_last_flow:
                    # 该节点之前已传播过，现在流量增加需要重新传播
                    node_last_flow.pop(v, None)
                    heapq.heappush(pq, (node_arrival[v], v, None, None))

    # 后处理：为未被明确赋值的巷道确定方向
    for tid, (n1, n2, L) in tunnel_info.items():
        if tid not in tunnel_dir:
            t1 = node_arrival.get(n1, float('inf'))
            t2 = node_arrival.get(n2, float('inf'))
            z1, z2 = nodes[n1][2], nodes[n2][2]
            if t1 < float('inf') and t2 < float('inf'):
                if t1 < t2:
                    tunnel_dir[tid] = (n1, n2)
                elif t2 < t1:
                    tunnel_dir[tid] = (n2, n1)
                elif z1 <= z2:
                    tunnel_dir[tid] = (n1, n2)
                else:
                    tunnel_dir[tid] = (n2, n1)
            elif t1 < float('inf'):
                tunnel_dir[tid] = (n1, n2)
            elif t2 < float('inf'):
                tunnel_dir[tid] = (n2, n1)

    # 计算巷道水头到达时刻（巷道进水端节点的到达时间）
    tunnel_arrival = {}
    for tid, (n1, n2, L) in tunnel_info.items():
        if tid in tunnel_dir:
            from_n, to_n = tunnel_dir[tid]
            tunnel_arrival[tid] = node_arrival.get(from_n, float('inf'))

    # 计算巷道充满水时刻
    tunnel_fill = {}
    for tid, (n1, n2, L) in tunnel_info.items():
        if tid not in tunnel_dir:
            tunnel_fill[tid] = float('inf')
            continue
        from_n, to_n = tunnel_dir[tid]
        t_arr = node_arrival.get(from_n, float('inf'))
        if t_arr >= float('inf') - 1:
            tunnel_fill[tid] = float('inf')
            continue
        q = tunnel_q.get(tid, Q_SOURCE)
        if q < EPS:
            tunnel_fill[tid] = float('inf')
            continue
        fill_volume = FILL_VOL_PER_M * L
        tunnel_fill[tid] = t_arr + fill_volume / q

    # 未到达的节点
    for nid in nodes:
        if nid not in node_arrival:
            node_arrival[nid] = float('inf')

    reached = sum(1 for t in node_arrival.values() if t < float('inf'))
    print(f"  水流到达节点: {reached}/{len(nodes)}")

    return node_arrival, tunnel_fill, dict(tunnel_q), dict(tunnel_dir), tunnel_arrival


# ============================================================
# 辅助：计算巷道在某时刻的水面高度
# ============================================================
def water_level_in_tunnel(tid, t_current, node_arrival, tunnel_fill, tunnel_dir, tunnel_info):
    """
    计算巷道 tid 在 t_current 时刻的水面高度 (m)
    线性增长模型：
      0 -> 水头到达前
      INITIAL_LEVEL + (FILL_HEIGHT) * fraction -> 到达后充满前
      TUNNEL_HEIGHT -> 充满后
    
    参数:
      tunnel_dir: {tunnel_id: (from_node, to_node)}  水流方向
    """
    if tid not in tunnel_info or tid not in tunnel_fill:
        return 0.0

    t_arr = float('inf')
    if tid in tunnel_dir:
        from_node = tunnel_dir[tid][0]
        t_arr = node_arrival.get(from_node, float('inf'))

    t_fill = tunnel_fill[tid]

    if t_current < t_arr:
        return 0.0
    if t_current >= t_fill:
        return TUNNEL_HEIGHT
    if t_fill - t_arr < EPS:
        return INITIAL_LEVEL

    fraction = (t_current - t_arr) / (t_fill - t_arr)
    fraction = max(0.0, min(1.0, fraction))
    return INITIAL_LEVEL + (TUNNEL_HEIGHT - INITIAL_LEVEL) * fraction


# ============================================================
# 问题2 & 4: 逃生路径规划
# ============================================================
def plan_escape(worker_coord, nodes, tunnels,
                node_arrival, tunnel_fill, tunnel_q, tunnel_dir,
                exits_coords, start_time):
    """
    为单个工人规划最佳逃生路径 (Dijkstra 时变图)

    参数:
      worker_coord: (x, y, z) 工人坐标
      exits_coords: [(x, y, z), ...] 出入口坐标列表
      start_time: 逃生开始时刻 (min)，工人在这之前不能移动

    返回:
      path: [(node_id, x, y, z, arrival_time_min, tunnel_id), ...]
    """
    adj, tunnel_info = build_structures(nodes, tunnels)

    worker_node, d = find_closest(nodes, worker_coord)
    exit_nodes = []
    for ec in exits_coords:
        enode, d2 = find_closest(nodes, ec)
        exit_nodes.append(enode)
    exit_set = set(exit_nodes)

    print(f"  工人 -> 节点 {worker_node}")
    print(f"  出入口 -> {exit_nodes}")
    print(f"  开始时间: t={start_time:.2f} min")

    # Dijkstra
    dist = {worker_node: start_time}
    prev_node = {worker_node: None}
    prev_tunnel = {worker_node: None}
    pq = [(start_time, worker_node, None, None)]

    found_exit = None

    while pq:
        t_u, u, p_n, p_tid = heapq.heappop(pq)

        if t_u > dist.get(u, float('inf')) + EPS:
            continue

        if u in exit_set:
            found_exit = u
            break

        for v, tid, L in adj[u]:
            # 确定相对于水流的方向
            is_downstream = None  # None=无水/不明确
            if tid in tunnel_dir:
                from_w, to_w = tunnel_dir[tid]
                if from_w == u and to_w == v:
                    is_downstream = True
                elif from_w == v and to_w == u:
                    is_downstream = False

            # 计算巷道当前水面高度 (修复: 传入tunnel_dir)
            w_lvl = water_level_in_tunnel(
                tid, t_u, node_arrival, tunnel_fill, tunnel_dir, tunnel_info)

            if w_lvl > WATER_DANGER:
                continue  # 不可通行

            # 速度
            if w_lvl < EPS:
                speed = SPEED_NORMAL
            elif is_downstream is True:
                speed = SPEED_DOWNSTREAM
            elif is_downstream is False:
                speed = SPEED_UPSTREAM
            else:
                speed = SPEED_NORMAL

            t_v = t_u + L / speed

            if t_v < dist.get(v, float('inf')) - EPS:
                dist[v] = t_v
                prev_node[v] = u
                prev_tunnel[v] = tid
                heapq.heappush(pq, (t_v, v, u, tid))

    if found_exit is None:
        # 尝试找到最近可达的出口
        best = min(exit_nodes, key=lambda e: dist.get(e, float('inf')))
        found_exit = best
        print(f"  WARNING: 无法到达任何出口，取最近: {best}")

    if found_exit not in prev_node or prev_node[found_exit] is None:
        print(f"  WARNING: 完全无法到达!")
        return [(worker_node, worker_coord[0], worker_coord[1], worker_coord[2], start_time, '')]

    # 重构路径
    path = []
    cur = found_exit
    while cur is not None:
        x, y, z = nodes[cur]
        tid = prev_tunnel.get(cur, '')
        t_arr = dist.get(cur, start_time)
        path.append((cur, x, y, z, t_arr, tid))
        cur = prev_node.get(cur)
    path.reverse()
    return path


# ============================================================
# 结果保存
# ============================================================
def save_flow_results(template_path, output_path, nodes, tunnels,
                       node_arrival, tunnel_fill):
    """保存水流结果到Excel (问题1/3)"""
    from openpyxl import load_workbook

    wb = load_workbook(template_path)
    ws1 = wb['端点水流到达时刻']
    for row in range(2, ws1.max_row + 1):
        nid = str(ws1.cell(row=row, column=1).value).strip()
        if nid in node_arrival:
            t = node_arrival[nid]
            ws1.cell(row=row, column=2).value = round(t, 2) if t < float('inf') else None

    ws2 = wb['巷道水流充满时刻']
    for row in range(2, ws2.max_row + 1):
        tid = str(ws2.cell(row=row, column=1).value).strip()
        if tid in tunnel_fill:
            t = tunnel_fill[tid]
            ws2.cell(row=row, column=2).value = round(t, 2) if t < float('inf') else None

    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    wb.save(output_path)
    print(f"  -> {output_path}")


def save_escape_results(template_path, output_path, worker_paths):
    """保存逃生路径结果到Excel (问题2/4)"""
    from openpyxl import load_workbook

    wb = load_workbook(template_path)
    sheet_names = [s for s in wb.sheetnames if '工人' in s]

    for i, path in enumerate(worker_paths):
        if i >= len(sheet_names):
            break
        ws = wb[sheet_names[i]]

        # 清除数据（从第3行开始，保留前2行表头）
        for row in range(3, ws.max_row + 1):
            for col in range(1, 7):
                try:
                    ws.cell(row=row, column=col).value = None
                except:
                    pass

        # 写入路径（模板数据从第3行开始，j=0 -> row 3）
        for j, (nid, x, y, z, t, tid) in enumerate(path):
            row_idx = j + 3
            ws.cell(row=row_idx, column=1).value = j
            ws.cell(row=row_idx, column=2).value = round(x, 2)
            ws.cell(row=row_idx, column=3).value = round(y, 2)
            ws.cell(row=row_idx, column=4).value = round(z, 2)
            ws.cell(row=row_idx, column=5).value = round(t, 2)
            ws.cell(row=row_idx, column=6).value = tid if j > 0 else ''

    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    wb.save(output_path)
    print(f"  -> {output_path}")


# ============================================================
# 参数定义（模块级别，供 visualization.py 导入）
# ============================================================
# 附件1
SRC_A1 = (5349.03, 4931.90, 10.00)
SRC_B1 = (3760.40, 3808.33, 10.00)
DELAY_1 = 4  # B1在A1后4分钟突水
EXITS_1 = [(3252.16, 3326.63, 10.00), (3173.10, 2819.97, 10.00)]
WORKERS_1 = [
    (5808.18, 5367.75, 10.00),
    (5194.00, 4785.31, 10.00),
    (6190.81, 3434.29, 10.00),
]

# 附件2
SRC_A2 = (4143.12, 4376.28, 6.33)
SRC_B2 = (5883.14, 5643.35, 40.37)
DELAY_2 = 5  # B2在A2后5分钟突水
EXITS_2 = [(6336.99, 6073.22, 36.15), (6416.05, 6579.88, 8.69)]
WORKERS_2 = [
    (4395.15, 4614.53, 6.59),
    (3398.34, 5965.56, 1.31),
    (3879.44, 4125.47, 6.22),
]


# ============================================================
# 主程序
# ============================================================
def main():
    base_dir = r'd:/python_work/建模/D题'
    attach_dir = f'{base_dir}/附件'
    tpl_dir = f'{attach_dir}/附件3'
    out_dir = f'{base_dir}/results'

    # ----------------------------------------------------------
    # 加载数据
    # ----------------------------------------------------------
    print("加载数据...")
    nodes1, tunnels1 = load_mine_data(f'{attach_dir}/附件1.xlsx')
    print(f"  附件1: {len(nodes1)} 节点, {len(tunnels1)} 巷道")
    nodes2, tunnels2 = load_mine_data(f'{attach_dir}/附件2.xlsx')
    print(f"  附件2: {len(nodes2)} 节点, {len(tunnels2)} 巷道")

    # =================================================================
    # 问题1: 单突水点水流漫延
    # =================================================================
    print("\n" + "=" * 60)
    print("问题1: 单突水点水流漫延模拟")
    print("=" * 60)

    print("\n[附件1] A1")
    res1_1 = simulate_water_spread(nodes1, tunnels1, [(SRC_A1, 0.0)])
    save_flow_results(f'{tpl_dir}/result1-1.xlsx', f'{out_dir}/result1-1.xlsx',
                      nodes1, tunnels1, res1_1[0], res1_1[1])

    print("\n[附件2] A2")
    res1_2 = simulate_water_spread(nodes2, tunnels2, [(SRC_A2, 0.0)])
    save_flow_results(f'{tpl_dir}/result1-2.xlsx', f'{out_dir}/result1-2.xlsx',
                      nodes2, tunnels2, res1_2[0], res1_2[1])

    # =================================================================
    # 问题2: 单突水点逃生路径
    # =================================================================
    print("\n" + "=" * 60)
    print("问题2: 单突水点逃生路径 (t=1min通知)")
    print("=" * 60)

    T2 = 1.0  # 突水1分钟后通知

    print("\n[附件1]")
    paths_2_1 = []
    for i, wp in enumerate(WORKERS_1):
        print(f"  工人{i+1}: {wp}")
        p = plan_escape(wp, nodes1, tunnels1,
                        res1_1[0], res1_1[1], res1_1[2], res1_1[3],
                        EXITS_1, T2)
        paths_2_1.append(p)
    save_escape_results(f'{tpl_dir}/result2-1.xlsx', f'{out_dir}/result2-1.xlsx', paths_2_1)

    print("\n[附件2]")
    paths_2_2 = []
    for i, wp in enumerate(WORKERS_2):
        print(f"  工人{i+1}: {wp}")
        p = plan_escape(wp, nodes2, tunnels2,
                        res1_2[0], res1_2[1], res1_2[2], res1_2[3],
                        EXITS_2, T2)
        paths_2_2.append(p)
    save_escape_results(f'{tpl_dir}/result2-2.xlsx', f'{out_dir}/result2-2.xlsx', paths_2_2)

    # =================================================================
    # 问题3: 双突水点水流漫延
    # =================================================================
    print("\n" + "=" * 60)
    print("问题3: 双突水点水流漫延模拟")
    print("=" * 60)

    print(f"\n[附件1] A1(t=0) + B1(t={DELAY_1})")
    res3_1 = simulate_water_spread(nodes1, tunnels1,
                                    [(SRC_A1, 0.0), (SRC_B1, DELAY_1)])
    save_flow_results(f'{tpl_dir}/result3-1.xlsx', f'{out_dir}/result3-1.xlsx',
                      nodes1, tunnels1, res3_1[0], res3_1[1])

    print(f"\n[附件2] A2(t=0) + B2(t={DELAY_2})")
    res3_2 = simulate_water_spread(nodes2, tunnels2,
                                    [(SRC_A2, 0.0), (SRC_B2, DELAY_2)])
    save_flow_results(f'{tpl_dir}/result3-2.xlsx', f'{out_dir}/result3-2.xlsx',
                      nodes2, tunnels2, res3_2[0], res3_2[1])

    # =================================================================
    # 问题4: 双突水点逃生路径调整
    # =================================================================
    print("\n" + "=" * 60)
    print("问题4: 双突水点逃生路径调整")
    print(f"  (第二突水点突水1分钟后发布调整方案)")
    print("=" * 60)

    T4_1 = DELAY_1 + 1.0  # 5 min
    T4_2 = DELAY_2 + 1.0  # 6 min

    print(f"\n[附件1] t={T4_1} min 通知")
    paths_4_1 = []
    for i, wp in enumerate(WORKERS_1):
        print(f"  工人{i+1}: {wp}")
        p = plan_escape(wp, nodes1, tunnels1,
                        res3_1[0], res3_1[1], res3_1[2], res3_1[3],
                        EXITS_1, T4_1)
        paths_4_1.append(p)
    save_escape_results(f'{tpl_dir}/result4-1.xlsx', f'{out_dir}/result4-1.xlsx', paths_4_1)

    print(f"\n[附件2] t={T4_2} min 通知")
    paths_4_2 = []
    for i, wp in enumerate(WORKERS_2):
        print(f"  工人{i+1}: {wp}")
        p = plan_escape(wp, nodes2, tunnels2,
                        res3_2[0], res3_2[1], res3_2[2], res3_2[3],
                        EXITS_2, T4_2)
        paths_4_2.append(p)
    save_escape_results(f'{tpl_dir}/result4-2.xlsx', f'{out_dir}/result4-2.xlsx', paths_4_2)

    # =================================================================
    # 完成
    # =================================================================
    print("\n" + "=" * 60)
    print("全部求解完成!")
    print(f"结果目录: {out_dir}")
    print("文件列表:")
    for f in ['result1-1.xlsx', 'result1-2.xlsx', 'result2-1.xlsx', 'result2-2.xlsx',
              'result3-1.xlsx', 'result3-2.xlsx', 'result4-1.xlsx', 'result4-2.xlsx']:
        print(f"  {out_dir}/{f}")
    print("=" * 60)


if __name__ == '__main__':
    main()