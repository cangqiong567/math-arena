"""
矿井突水水流漫延模型与逃生方案 - 完整求解
2025年高教社杯全国大学生数学建模竞赛 D题

算法核心思路：

水流漫延模型（基于高程DAG+事件驱动）：
  - 巷道截面 4m×3m，初始水位 0.1m，初始水截面积 A0 = 0.4 m²
  - 突水量 Q = 30 m³/min，水在巷道的推进速度 v = Q_tunnel / A0
  - 水流只沿水平巷道和下行巷道（Z不升高）流动
  - 在分叉节点处，入流在水平/下行巷道间平均分配
  - 多源时，相遇节点流量叠加
  - 充满时间 = 到达时刻 + 充满体积 / 该巷道稳定流量

逃生路径规划（Dijkstra时变图）：
  - 逃生通知在突水1分钟后发布（问题2）/ 第二突水点突水1分钟后（问题4）
  - 工人速度: 无水巷道 240 m/min, 水面≤0.3m 顺水120 逆水60, 水面>0.3m 禁行
  - 使用Dijkstra算法寻找到达最近出入口的最早时间路径
  - 边权动态计算，考虑水面高度随时间的线性增长
"""

import numpy as np
import pandas as pd
import heapq
from collections import defaultdict, deque
import math
import sys

# ============================================================
# 通用工具函数
# ============================================================

def load_mine_data(filepath):
    """加载矿井数据，返回 (nodes_dict, tunnels_list)"""
    endpoints_df = pd.read_excel(filepath, sheet_name='端点')
    tunnels_df = pd.read_excel(filepath, sheet_name='巷道')

    nodes = {}
    for _, row in endpoints_df.iterrows():
        node_id = str(row['端点编号']).strip()
        x = float(row['x (m)'])
        y = float(row['y (m)'])
        z = float(row['z (m)'])
        nodes[node_id] = (x, y, z)

    tunnels = []
    for _, row in tunnels_df.iterrows():
        tunnel_id = str(row['巷道编号']).strip()
        node1 = str(row['巷道端点1']).strip()
        node2 = str(row['巷道端点2']).strip()
        tunnels.append((tunnel_id, node1, node2))

    return nodes, tunnels


def compute_length(nodes, n1, n2):
    """计算巷道三维长度 (m)"""
    x1, y1, z1 = nodes[n1]
    x2, y2, z2 = nodes[n2]
    return math.sqrt((x2-x1)**2 + (y2-y1)**2 + (z2-z1)**2)


def find_closest(nodes, target):
    """找到距离目标坐标最近的节点"""
    tx, ty, tz = target
    best_id, best_dist = None, float('inf')
    for nid, (x, y, z) in nodes.items():
        d = math.sqrt((x-tx)**2 + (y-ty)**2 + (z-tz)**2)
        if d < best_dist:
            best_dist = d
            best_id = nid
    return best_id


# ============================================================
# 物理常数
# ============================================================

TUNNEL_WIDTH = 4.0        # m
TUNNEL_HEIGHT = 3.0       # m
INITIAL_LEVEL = 0.1       # m (初始水位)
A0 = TUNNEL_WIDTH * INITIAL_LEVEL  # 0.4 m² (初始水流截面积)
Q_SOURCE = 30.0           # m³/min (单点突水量)
FILL_VOL_PER_M = TUNNEL_WIDTH * (TUNNEL_HEIGHT - INITIAL_LEVEL)  # 11.6 m³/m
FULL_CROSS_SECTION = TUNNEL_WIDTH * TUNNEL_HEIGHT  # 12 m²

# 逃生速度 (m/min)
SPEED_NORMAL = 240.0       # 4 m/s = 240 m/min (无水)
SPEED_DOWNSTREAM = 120.0   # 2 m/s = 120 m/min (顺水, 水面≤0.3m)
SPEED_UPSTREAM = 60.0      # 1 m/s = 60 m/min  (逆水, 水面≤0.3m)
WATER_DANGER_THRESHOLD = 0.3  # 水面高度阈值(m)


# ============================================================
# 问题1 & 3: 水流漫延模型 (基于DAG的事件驱动模拟)
# ============================================================

def simulate_water_spread(nodes, tunnels, burst_specs):
    """
    基于高程DAG + 事件驱动的水流漫延模拟
    
    算法:
    1. 构建DAG: 只保留水平(Z不变)和下行(Z减小)的有向边
    2. 从各源点出发，用优先队列驱动水流传播
    3. 在节点处，入流量在出边间平均分配
    4. 多源相遇时流量叠加，当节点总入流量增大时重新传播下游
    """
    
    # ---- 构建邻接表和巷道信息 ----
    adj = defaultdict(list)
    tunnel_info = {}  # tid -> (n1, n2, L)
    for tid, n1, n2 in tunnels:
        L = compute_length(nodes, n1, n2)
        adj[n1].append((n2, tid, L))
        adj[n2].append((n1, tid, L))
        tunnel_info[tid] = (n1, n2, L)
    
    # ---- 找到突水点对应的节点 ----
    source_nodes = []
    for coord, t_start in burst_specs:
        src = find_closest(nodes, coord)
        source_nodes.append((src, t_start, Q_SOURCE))
        print(f"  突水点 {coord} -> 节点 {src} ({nodes[src]}), 开始 t={t_start:.2f} min")
    
    # ---- 优先队列驱动模拟 ----
    # PQ: (事件时间, 节点, 来自节点, 来自巷道)
    pq = []
    node_arrival = {}           # node -> earliest arrival time
    node_total_inflow = defaultdict(float)  # node -> total inflow rate
    node_last_flow = {}         # node -> last processed total inflow
    tunnel_dir = {}             # tid -> (from, to) 水流方向
    tunnel_q = {}               # tid -> current flow rate
    
    # 初始化源节点
    for src, t0, q0 in source_nodes:
        if src not in node_arrival or t0 < node_arrival[src]:
            node_arrival[src] = t0
        node_total_inflow[src] += q0
        heapq.heappush(pq, (t0, src, None, None))
    
    while pq:
        t_u, u, from_node, from_tunnel = heapq.heappop(pq)
        
        # 过时事件，跳过
        if t_u > node_arrival.get(u, float('inf')) + 1e-9:
            continue
        
        # 如果该节点入流量与上次处理时相同且之前已处理，跳过
        current_flow = node_total_inflow[u]
        if u in node_last_flow and abs(current_flow - node_last_flow[u]) < 1e-9:
            continue
        
        # 记录本次处理的流量
        node_last_flow[u] = current_flow
        
        z_u = nodes[u][2]
        
        # 确定有效出边 (排除来向，排除上行，排除反向已有水流)
        outgoing = []
        for v, tid, L in adj[u]:
            if v == from_node:
                continue
            z_v = nodes[v][2]
            if z_v > z_u + 1e-9:  # 上行巷道，水不往上流
                continue
            if tid in tunnel_dir:
                existing_from, existing_to = tunnel_dir[tid]
                if existing_to == u:
                    # 水流已被确定为相反方向
                    continue
                if existing_from != u:
                    # 水流方向已确定但不是从u出发，跳过
                    continue
            outgoing.append((v, tid, L))
        
        if not outgoing:
            continue
        
        q_per_edge = current_flow / len(outgoing)
        
        for v, tid, L in outgoing:
            # 记录/更新水流方向
            if tid not in tunnel_dir:
                tunnel_dir[tid] = (u, v)
            tunnel_q[tid] = q_per_edge
            
            # 计算水头到达下游节点的时间
            v_front = q_per_edge / A0  # 水头推进速度 (m/min)
            if v_front < 1e-9:
                continue
            travel_time = L / v_front
            t_v = t_u + travel_time
            
            if v not in node_arrival or t_v < node_arrival[v] - 1e-9:
                # 更早到达：重置该节点
                node_arrival[v] = t_v
                node_total_inflow[v] = q_per_edge
                node_last_flow.pop(v, None)  # 清除旧处理记录
                heapq.heappush(pq, (t_v, v, u, tid))
            elif abs(t_v - node_arrival[v]) < 1e-9:
                # 同时到达（多源汇合）：累加流量
                node_total_inflow[v] += q_per_edge
                heapq.heappush(pq, (t_v, v, u, tid))
            elif t_v > node_arrival[v]:
                # 较晚到达但带来了额外流量（来自另一路径）
                # 增加到节点的总入流量，但不改变最早到达时间
                node_total_inflow[v] += q_per_edge
                # 如果之前该节点已处理过，需要重新传播下游
                if v in node_last_flow:
                    # 下游需要重新传播（流量增加了）
                    node_last_flow.pop(v, None)
                    heapq.heappush(pq, (node_arrival[v], v, None, None))
    
    # ---- 后处理：确定未传播巷道的方向 ----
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
                else:
                    if z1 <= z2:
                        tunnel_dir[tid] = (n1, n2)
                    else:
                        tunnel_dir[tid] = (n2, n1)
            elif t1 < float('inf'):
                tunnel_dir[tid] = (n1, n2)
            elif t2 < float('inf'):
                tunnel_dir[tid] = (n2, n1)
    
    # 为没有流量记录的巷道填充流量
    for tid, (n1, n2, L) in tunnel_info.items():
        if tid not in tunnel_q and tid in tunnel_dir:
            from_n = tunnel_dir[tid][0]
            q = node_total_inflow.get(from_n, 0)
            if q > 0:
                n_out = sum(1 for v, tid2, L2 in adj[from_n]
                            if tid2 in tunnel_dir and tunnel_dir[tid2][0] == from_n)
                if n_out > 0:
                    tunnel_q[tid] = q / n_out
    
    # ---- 计算巷道充满水时刻 ----
    tunnel_fill = {}
    for tid, (n1, n2, L) in tunnel_info.items():
        if tid not in tunnel_dir:
            continue
        from_node, to_node = tunnel_dir[tid]
        t_arrival_from = node_arrival.get(from_node, float('inf'))
        t_arrival_to = node_arrival.get(to_node, float('inf'))
        if t_arrival_from >= float('inf') - 1 or t_arrival_to >= float('inf') - 1:
            continue
        
        q = tunnel_q.get(tid, Q_SOURCE)
        if q < 1e-9:
            continue
        
        fill_volume = FILL_VOL_PER_M * L  # m³
        fill_duration = fill_volume / q   # min
        tunnel_fill[tid] = t_arrival_from + fill_duration
    
    return node_arrival, tunnel_fill, dict(tunnel_q), dict(tunnel_dir)


# ============================================================
# 辅助: 计算巷道在给定时刻的水面高度
# ============================================================

def water_level_in_tunnel(tid, t_current, node_arrival, tunnel_fill, tunnel_q, tunnel_info):
    """
    计算巷道 tid 在 t_current 时刻的水面高度 (m)
    
    线性模型: 水头到达前 0，到达后线性增长到 3m (充满)，之后保持 3m
    水面高度 = INITIAL_LEVEL + (TUNNEL_HEIGHT - INITIAL_LEVEL) * min(1, (t_current - t_arrival) / (t_fill - t_arrival))
    """
    if tid not in tunnel_info:
        return 0.0
    
    n1, n2, L = tunnel_info[tid]
    t_arrival = node_arrival.get(n1, float('inf'))
    t_arrival_to = node_arrival.get(n2, float('inf'))
    t_fill = tunnel_fill.get(tid, float('inf'))
    
    # 水头到达巷道起点的时刻
    if t_current < t_arrival:
        return 0.0
    
    if t_current >= t_fill:
        return TUNNEL_HEIGHT
    
    # 线性增长
    if t_fill > t_arrival:
        fraction = (t_current - t_arrival) / (t_fill - t_arrival)
        fraction = max(0.0, min(1.0, fraction))
        return INITIAL_LEVEL + (TUNNEL_HEIGHT - INITIAL_LEVEL) * fraction
    else:
        return INITIAL_LEVEL


def water_level_at_point(node_id, t_current, node_arrival, tunnel_fill, tunnel_q, tunnel_info, tunnel_dir):
    """
    估算节点处的平均水面高度
    取与该节点相连的所有已通水巷道的平均水面高度
    """
    if node_id not in node_arrival or t_current < node_arrival[node_id]:
        return 0.0
    
    levels = []
    for tid, (from_n, to_n) in tunnel_dir.items():
        if (from_n == node_id or to_n == node_id) and tid in tunnel_info:
            n1, n2, L = tunnel_info[tid]
            t_arrival_from = node_arrival.get(from_n, float('inf'))
            t_arrival_to = node_arrival.get(to_n, float('inf'))
            if t_current >= t_arrival_from:
                lvl = water_level_in_tunnel(tid, t_current, node_arrival, tunnel_fill, tunnel_q, tunnel_info)
                levels.append(lvl)
    
    if not levels:
        return 0.0
    return sum(levels) / len(levels)


# ============================================================
# 问题2 & 4: 逃生路径规划 (Dijkstra在时变图上)
# ============================================================

def plan_escape(worker_pos, nodes, tunnels, node_arrival, tunnel_fill, tunnel_q, tunnel_dir,
                exits_coords, escape_start_time):
    """
    为单个工人规划最佳逃生路径
    
    使用Dijkstra算法，边权为穿越时间，考虑水面高度限制
    
    参数:
    - worker_pos: (x, y, z) 工人位置
    - escape_start_time: 逃生开始时刻(min)，在此之前工人不能动
    - exits_coords: [(x, y, z), ...] 出入口坐标列表
    
    返回:
    - path: [(node_id, x, y, z, arrival_time, tunnel_id), ...] 从工人位置到出口
    """
    
    # 构建巷道信息
    tunnel_info = {}
    for tid, n1, n2 in tunnels:
        L = compute_length(nodes, n1, n2)
        tunnel_info[tid] = (n1, n2, L)
    
    # 构建无向邻接表
    adj = defaultdict(list)
    for tid, n1, n2 in tunnels:
        L = tunnel_info[tid][2]
        adj[n1].append((n2, tid, L))
        adj[n2].append((n1, tid, L))
    
    # 找到工人所在节点和出口节点
    worker_node = find_closest(nodes, worker_pos)
    exit_nodes = [find_closest(nodes, ec) for ec in exits_coords]
    exit_set = set(exit_nodes)
    
    print(f"  工人位置 {worker_pos} -> 节点 {worker_node}")
    print(f"  出入口 -> 节点 {exit_nodes}")
    print(f"  逃生开始时刻: {escape_start_time:.2f} min")
    
    # Dijkstra: (earliest_arrival_time, node, prev_node, prev_tunnel)
    dist = {worker_node: escape_start_time}
    prev_node = {worker_node: None}
    prev_tunnel = {worker_node: None}
    pq = [(escape_start_time, worker_node, None, None)]
    
    while pq:
        t_u, u, p_node, p_tid = heapq.heappop(pq)
        
        if t_u > dist.get(u, float('inf')) + 1e-9:
            continue
        
        if u in exit_set:
            # 到达出口
            target_exit = u
            break
        
        for v, tid, L in adj[u]:
            # 确定行走方向相对于水流
            if tid in tunnel_dir:
                from_w, to_w = tunnel_dir[tid]
                if from_w == u and to_w == v:
                    is_downstream = True   # 顺水
                elif from_w == v and to_w == u:
                    is_downstream = False  # 逆水
                else:
                    is_downstream = None   # 水流方向不明确
            else:
                is_downstream = None  # 巷道无水
            
            # 计算该巷道在时刻t_u的水面高度
            water_lvl = water_level_in_tunnel(tid, t_u, node_arrival, tunnel_fill, tunnel_q, tunnel_info)
            
            # 判断是否可通行
            if water_lvl > WATER_DANGER_THRESHOLD:
                continue  # 水深超过0.3m，不可通行
            
            # 确定速度
            if water_lvl < 1e-9:
                speed = SPEED_NORMAL
            elif is_downstream:
                speed = SPEED_DOWNSTREAM
            elif is_downstream is False:
                speed = SPEED_UPSTREAM
            else:
                # 无水但有水流方向不明确，按正常速度
                speed = SPEED_NORMAL
            
            travel_time = L / speed
            t_v = t_u + travel_time
            
            if t_v < dist.get(v, float('inf')) - 1e-9:
                dist[v] = t_v
                prev_node[v] = u
                prev_tunnel[v] = tid
                heapq.heappush(pq, (t_v, v, u, tid))
    else:
        # 没有找到任何出口
        print(f"  WARNING: 工人 {worker_pos} 无法到达任何出口!")
        # 尝试找出最近的出口
        best_exit = min(exit_nodes, key=lambda e: dist.get(e, float('inf')))
        target_exit = best_exit
    
    if target_exit not in prev_node or prev_node[target_exit] is None:
        print(f"  WARNING: 工人 {worker_pos} 无法到达出口!")
        # 返回空路径
        return [(worker_node, worker_pos[0], worker_pos[1], worker_pos[2], escape_start_time, '')]
    
    # 重构路径
    path = []
    cur = target_exit
    while cur is not None:
        x, y, z = nodes[cur]
        tid = prev_tunnel.get(cur, '')
        t_arr = dist.get(cur, escape_start_time)
        path.append((cur, x, y, z, t_arr, tid))
        cur = prev_node.get(cur)
    
    path.reverse()
    return path


def format_escape_path(path, output_sheet_name):
    """
    将逃生路径格式化为DataFrame输出
    path: [(node_id, x, y, z, t_arrival, tunnel_id), ...]
    """
    rows = []
    for i, (nid, x, y, z, t, tid) in enumerate(path):
        rows.append({
            '序号': i,
            'x (m)': round(x, 2),
            'y (m)': round(y, 2),
            'z (m)': round(z, 2),
            '到达时刻(分钟)': round(t, 2),
            '巷道编号': tid
        })
    return pd.DataFrame(rows)


# ============================================================
# 保存结果到Excel
# ============================================================

def save_result1(template_path, output_path, nodes, tunnels, node_arrival, tunnel_fill):
    """保存问题1和问题3的结果（端点到达时刻 + 巷道充满时刻）"""
    from openpyxl import load_workbook
    
    # 读取模板
    wb = load_workbook(template_path)
    
    # 填充端点水流到达时刻
    ws1 = wb['端点水流到达时刻']
    for row in range(2, ws1.max_row + 1):
        node_id = str(ws1.cell(row=row, column=1).value).strip()
        if node_id in node_arrival:
            ws1.cell(row=row, column=2).value = round(node_arrival[node_id], 2)
    
    # 填充巷道水流充满时刻
    ws2 = wb['巷道水流充满时刻']
    for row in range(2, ws2.max_row + 1):
        tunnel_id = str(ws2.cell(row=row, column=1).value).strip()
        if tunnel_id in tunnel_fill:
            ws2.cell(row=row, column=2).value = round(tunnel_fill[tunnel_id], 2)
    
    wb.save(output_path)
    print(f"  结果已保存到: {output_path}")


def save_result2(template_path, output_path, worker_paths, worker_names):
    """保存问题2和问题4的结果（逃生路径）"""
    from openpyxl import load_workbook
    
    wb = load_workbook(template_path)
    
    for i, (path, name) in enumerate(zip(worker_paths, worker_names)):
        sheet_name = f'工人{i+1}逃生路径'
        ws = wb[sheet_name]
        
        # 清空第2行及以后的填充区域
        for row in range(2, ws.max_row + 1):
            for col in range(1, 7):
                ws.cell(row=row, column=col).value = None
        
        # 写入路径
        for j, (nid, x, y, z, t, tid) in enumerate(path):
            row_idx = j + 2
            ws.cell(row=row_idx, column=1).value = j  # 序号
            ws.cell(row=row_idx, column=2).value = round(x, 2)
            ws.cell(row=row_idx, column=3).value = round(y, 2)
            ws.cell(row=row_idx, column=4).value = round(z, 2)
            ws.cell(row=row_idx, column=5).value = round(t, 2)
            ws.cell(row=row_idx, column=6).value = tid
    
    wb.save(output_path)
    print(f"  结果已保存到: {output_path}")


# ============================================================
# 主程序
# ============================================================

def main():
    base_dir = r'd:/python_work/建模/D题'
    attachment_dir = f'{base_dir}/附件'
    template_dir = f'{attachment_dir}/附件3'
    output_dir = f'{base_dir}/results'
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # ========== 问题1 ==========
    print("=" * 60)
    print("问题1: 单突水点水流漫延模拟")
    print("=" * 60)
    
    # 附件1
    print("\n--- 附件1 ---")
    nodes1, tunnels1 = load_mine_data(f'{attachment_dir}/附件1.xlsx')
    A1 = (5349.03, 4931.90, 10.00)
    node_arrival_1_1, tunnel_fill_1_1, tunnel_q_1_1, tunnel_dir_1_1 = \
        simulate_water_spread(nodes1, tunnels1, [(A1, 0.0)])
    save_result1(f'{template_dir}/result1-1.xlsx', f'{output_dir}/result1-1.xlsx',
                 nodes1, tunnels1, node_arrival_1_1, tunnel_fill_1_1)
    
    # 附件2
    print("\n--- 附件2 ---")
    nodes2, tunnels2 = load_mine_data(f'{attachment_dir}/附件2.xlsx')
    A2 = (4143.12, 4376.28, 6.33)
    node_arrival_1_2, tunnel_fill_1_2, tunnel_q_1_2, tunnel_dir_1_2 = \
        simulate_water_spread(nodes2, tunnels2, [(A2, 0.0)])
    save_result1(f'{template_dir}/result1-2.xlsx', f'{output_dir}/result1-2.xlsx',
                 nodes2, tunnels2, node_arrival_1_2, tunnel_fill_1_2)
    
    print("\n问题1 完成!")
    
    # ========== 问题2 ==========
    print("\n" + "=" * 60)
    print("问题2: 单突水点逃生路径规划")
    print("=" * 60)
    
    # 附件1
    print("\n--- 附件1 ---")
    exits1 = [(3252.16, 3326.63, 10.00), (3173.10, 2819.97, 10.00)]
    workers1 = [
        (5808.18, 5367.75, 10.00),
        (5194.00, 4785.31, 10.00),
        (6190.81, 3434.29, 10.00)
    ]
    escape_start_1 = 1.0  # 突水1分钟后通知
    
    paths_2_1 = []
    for i, wp in enumerate(workers1):
        print(f"\n  工人{i+1}: {wp}")
        path = plan_escape(wp, nodes1, tunnels1, node_arrival_1_1, tunnel_fill_1_1,
                          tunnel_q_1_1, tunnel_dir_1_1, exits1, escape_start_1)
        paths_2_1.append(path)
    
    save_result2(f'{template_dir}/result2-1.xlsx', f'{output_dir}/result2-1.xlsx',
                 paths_2_1, ['工人1', '工人2', '工人3'])
    
    # 附件2
    print("\n--- 附件2 ---")
    exits2 = [(6336.99, 6073.22, 36.15), (6416.05, 6579.88, 8.69)]
    workers2 = [
        (4395.15, 4614.53, 6.59),
        (3398.34, 5965.56, 1.31),
        (3879.44, 4125.47, 6.22)
    ]
    
    paths_2_2 = []
    for i, wp in enumerate(workers2):
        print(f"\n  工人{i+1}: {wp}")
        path = plan_escape(wp, nodes2, tunnels2, node_arrival_1_2, tunnel_fill_1_2,
                          tunnel_q_1_2, tunnel_dir_1_2, exits2, escape_start_1)
        paths_2_2.append(path)
    
    save_result2(f'{template_dir}/result2-2.xlsx', f'{output_dir}/result2-2.xlsx',
                 paths_2_2, ['工人1', '工人2', '工人3'])
    
    print("\n问题2 完成!")
    
    # ========== 问题3 ==========
    print("\n" + "=" * 60)
    print("问题3: 双突水点水流漫延模拟")
    print("=" * 60)
    
    # 附件1: A1在t=0, B1在t=4
    print("\n--- 附件1 ---")
    A1_coord = (5349.03, 4931.90, 10.00)
    B1 = (3760.40, 3808.33, 10.00)
    node_arrival_3_1, tunnel_fill_3_1, tunnel_q_3_1, tunnel_dir_3_1 = \
        simulate_water_spread(nodes1, tunnels1, [(A1_coord, 0.0), (B1, 4.0)])
    save_result1(f'{template_dir}/result3-1.xlsx', f'{output_dir}/result3-1.xlsx',
                 nodes1, tunnels1, node_arrival_3_1, tunnel_fill_3_1)
    
    # 附件2: A2在t=0, B2在t=5
    print("\n--- 附件2 ---")
    A2_coord = (4143.12, 4376.28, 6.33)
    B2 = (5883.14, 5643.35, 40.37)
    node_arrival_3_2, tunnel_fill_3_2, tunnel_q_3_2, tunnel_dir_3_2 = \
        simulate_water_spread(nodes2, tunnels2, [(A2_coord, 0.0), (B2, 5.0)])
    save_result1(f'{template_dir}/result3-2.xlsx', f'{output_dir}/result3-2.xlsx',
                 nodes2, tunnels2, node_arrival_3_2, tunnel_fill_3_2)
    
    print("\n问题3 完成!")
    
    # ========== 问题4 ==========
    print("\n" + "=" * 60)
    print("问题4: 双突水点逃生路径调整")
    print("=" * 60)
    
    # 附件1: 第二突水点(B1)突水1分钟后通知 = t=5 min
    print("\n--- 附件1 ---")
    escape_start_4_1 = 5.0  # B1在t=4突水，t=5通知
    
    paths_4_1 = []
    for i, wp in enumerate(workers1):
        print(f"\n  工人{i+1}: {wp}")
        path = plan_escape(wp, nodes1, tunnels1, node_arrival_3_1, tunnel_fill_3_1,
                          tunnel_q_3_1, tunnel_dir_3_1, exits1, escape_start_4_1)
        paths_4_1.append(path)
    
    save_result2(f'{template_dir}/result4-1.xlsx', f'{output_dir}/result4-1.xlsx',
                 paths_4_1, ['工人1', '工人2', '工人3'])
    
    # 附件2: 第二突水点(B2)突水1分钟后通知 = t=6 min
    print("\n--- 附件2 ---")
    escape_start_4_2 = 6.0  # B2在t=5突水，t=6通知
    
    paths_4_2 = []
    for i, wp in enumerate(workers2):
        print(f"\n  工人{i+1}: {wp}")
        path = plan_escape(wp, nodes2, tunnels2, node_arrival_3_2, tunnel_fill_3_2,
                          tunnel_q_3_2, tunnel_dir_3_2, exits2, escape_start_4_2)
        paths_4_2.append(path)
    
    save_result2(f'{template_dir}/result4-2.xlsx', f'{output_dir}/result4-2.xlsx',
                 paths_4_2, ['工人1', '工人2', '工人3'])
    
    print("\n问题4 完成!")
    print("\n" + "=" * 60)
    print("全部问题求解完成!")
    print(f"结果文件保存在: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()