"""
2025年高教社杯 A题 烟幕干扰弹投放策略 数学建模求解系统
优化策略：分层搜索（粗搜索+精细搜索+局部优化）
"""
import numpy as np
from scipy.optimize import minimize
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import warnings, os, time as TM
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei','Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(DIR, "建模结果输出")
os.makedirs(OUT, exist_ok=True)

# ===== 常量 =====
g = 9.8
V_M = 300.0; V_S = 3.0; R_S = 10.0; T_S = 20.0; R_T = 7.0; H_T = 10.0
FAKE = np.array([0.,0.,0.])
REAL = np.array([0.,200.,0.])

MI = {'M1':np.array([20000.,0.,2000.]),'M2':np.array([19000.,600.,2100.]),'M3':np.array([18000.,-600.,1900.])}
MD = {k:(FAKE-v)/np.linalg.norm(FAKE-v) for k,v in MI.items()}
UI = {'FY1':np.array([17800.,0.,1800.]),'FY2':np.array([12000.,1400.,1400.]),
      'FY3':np.array([6000.,-3000.,700.]),'FY4':np.array([11000.,2000.,1800.]),
      'FY5':np.array([13000.,-2000.,1300.])}

# 目标采样点
_tp = []
for ang in range(0, 360, 30):
    a = np.radians(ang)
    for z in [0., H_T/4, H_T/2, 3*H_T/4, H_T]:
        _tp.append([R_T*np.cos(a), 200.+R_T*np.sin(a), z])
_tp.append([0.,200.,H_T/2])
TP = np.array(_tp)

print("="*60)
print("  2025年高教社杯 A题 烟幕干扰弹投放策略")
print("="*60)

def a2d(deg):
    r = np.radians(deg)
    return np.array([np.cos(r), np.sin(r), 0.])

def bomb_dp_det(up, us, ud, dt, dd):
    dp = up + us*dt*ud
    det = dp + np.array([us*ud[0]*dd, us*ud[1]*dd, -0.5*g*dd**2])
    return dp, det

def shield_time(det_pos, mid, t_det, dt=0.05):
    times = np.arange(0, T_S, dt)
    N = len(times)
    smoke = np.column_stack([np.full(N, det_pos[0]), np.full(N, det_pos[1]), det_pos[2]-V_S*times])
    mpos = MI[mid] + V_M*(t_det+times)[:,None]*MD[mid]
    
    shielded = np.zeros(N, dtype=bool)
    for tp in TP:
        mv = tp - mpos
        mv_len = np.linalg.norm(mv, axis=1)
        mv_len[mv_len < 1e-10] = 1e-10
        mv_unit = mv / mv_len[:,None]
        sv = smoke - mpos
        proj = np.sum(sv * mv_unit, axis=1)
        mask = (proj > 0) & (proj < mv_len)
        proj_pt = mpos + proj[:,None] * mv_unit
        dist = np.linalg.norm(smoke - proj_pt, axis=1)
        shielded |= mask & (dist <= R_S)
    
    return float(np.sum(shielded)) * dt

def shield_intervals(det_pos, mid, t_det, dt=0.01):
    times = np.arange(0, T_S, dt)
    N = len(times)
    smoke = np.column_stack([np.full(N, det_pos[0]), np.full(N, det_pos[1]), det_pos[2]-V_S*times])
    mpos = MI[mid] + V_M*(t_det+times)[:,None]*MD[mid]
    
    shielded = np.zeros(N, dtype=bool)
    for tp in TP:
        mv = tp - mpos
        mv_len = np.linalg.norm(mv, axis=1)
        mv_len[mv_len < 1e-10] = 1e-10
        mv_unit = mv / mv_len[:,None]
        sv = smoke - mpos
        proj = np.sum(sv * mv_unit, axis=1)
        mask = (proj > 0) & (proj < mv_len)
        proj_pt = mpos + proj[:,None] * mv_unit
        dist = np.linalg.norm(smoke - proj_pt, axis=1)
        shielded |= mask & (dist <= R_S)
    
    iv = []
    ins = False; st = 0.
    for i, s in enumerate(shielded):
        if s and not ins: ins=True; st=times[i]
        elif not s and ins: ins=False; iv.append((st, times[i]))
    if ins: iv.append((st, T_S))
    return iv


def optimize_single(uid, mid, n_trials=10000):
    """优化单架无人机1枚弹：随机采样 + 局部优化"""
    up = UI[uid]
    
    def neg_shield(p):
        a, s, dt, dd = p
        d = a2d(a)
        _, det = bomb_dp_det(up, s, d, dt, dd)
        if det[2] < 0: return 0.
        return -shield_time(det, mid, dt+dd, dt=0.05)
    
    best_val = 0
    best_p = None
    rng = np.random.RandomState(42)
    
    # 第一轮：粗搜索
    for _ in range(n_trials):
        a = rng.uniform(0, 360)
        s = rng.uniform(70, 140)
        dt = rng.uniform(0.1, 80)
        dd = rng.uniform(0.5, 40)
        val = -neg_shield([a, s, dt, dd])
        if val > best_val:
            best_val = val
            best_p = [a, s, dt, dd]
    
    # 第二轮：局部优化
    if best_p is not None and best_val > 0:
        try:
            res = minimize(neg_shield, best_p, method='Nelder-Mead',
                          options={'maxiter': 1000, 'xatol': 0.001, 'fatol': 0.0001})
            if -res.fun > best_val:
                best_val = -res.fun
                best_p = list(res.x)
        except:
            pass
    
    if best_p is None or best_val <= 0:
        return None
    
    a, s, dt, dd = best_p
    d = a2d(a)
    dp, det = bomb_dp_det(up, s, d, dt, dd)
    t_det = dt + dd
    st = shield_time(det, mid, t_det, dt=0.01)
    
    return {'a':a, 's':s, 'bombs':[{'bi':1,'dp':dp,'det':det,'st':t_det,'sh':st,'mid':mid}], 'ut':st}


def optimize_triple(uid, mid, n_trials=20000):
    """优化单架无人机3枚弹：分层搜索"""
    up = UI[uid]
    
    def neg_shield(p):
        a, s, d1, dd1, i2, dd2, i3, dd3 = p
        if i2 < 1 or i3 < 1: return 0.
        d = a2d(a)
        dts = [d1, d1+i2, d1+i2+i3]
        dds = [dd1, dd2, dd3]
        total = 0.
        for dv, ddv in zip(dts, dds):
            _, det = bomb_dp_det(up, s, d, dv, ddv)
            if det[2] >= 0:
                total += shield_time(det, mid, dv+ddv, dt=0.05)
        return -total
    
    best_val = 0
    best_p = None
    rng = np.random.RandomState(42)
    
    # 第一轮：大量随机采样
    for _ in range(n_trials):
        a = rng.uniform(0, 360)
        s = rng.uniform(70, 140)
        d1 = rng.uniform(0.1, 60)
        dd1 = rng.uniform(0.5, 30)
        i2 = rng.uniform(1, 30)
        dd2 = rng.uniform(0.5, 30)
        i3 = rng.uniform(1, 30)
        dd3 = rng.uniform(0.5, 30)
        val = -neg_shield([a, s, d1, dd1, i2, dd2, i3, dd3])
        if val > best_val:
            best_val = val
            best_p = [a, s, d1, dd1, i2, dd2, i3, dd3]
    
    # 第二轮：局部优化
    if best_p is not None and best_val > 0:
        try:
            res = minimize(neg_shield, best_p, method='Nelder-Mead',
                          options={'maxiter': 2000, 'xatol': 0.001, 'fatol': 0.0001})
            if -res.fun > best_val:
                best_val = -res.fun
                best_p = list(res.x)
        except:
            pass
    
    if best_p is None or best_val <= 0:
        return None
    
    a, s, d1, dd1, i2, dd2, i3, dd3 = best_p
    d = a2d(a)
    dts = [d1, d1+i2, d1+i2+i3]
    dds = [dd1, dd2, dd3]
    bombs = []
    total = 0
    for i, (dv, ddv) in enumerate(zip(dts, dds)):
        dp, det = bomb_dp_det(up, s, d, dv, ddv)
        t_det = dv + ddv
        st = shield_time(det, mid, t_det, dt=0.01)
        total += st
        bombs.append({'bi':i+1,'dp':dp,'det':det,'st':t_det,'sh':st,'mid':mid})
    
    return {'a':a, 's':s, 'bombs':bombs, 'ut':total}


def print_result(uid, r):
    if r is None:
        print(f"    {uid}: 未找到有效遮蔽")
        return
    for b in r['bombs']:
        print(f"    弹{b['bi']}: 起爆=({b['det'][0]:.0f},{b['det'][1]:.0f},{b['det'][2]:.0f}) 遮蔽={b['sh']:.3f}s")
    print(f"    {uid}: 方向={r['a']:.1f}° 速度={r['s']:.1f} 总遮蔽={r['ut']:.3f}s")


# ===== 问题1 =====
def solve_p1():
    print("\n"+"="*60)
    print("【问题1】给定参数计算")
    print("="*60)
    up = UI['FY1']
    d = (FAKE-up)/np.linalg.norm(FAKE-up)
    dp, det = bomb_dp_det(up, 120., d, 1.5, 3.6)
    t_det = 5.1
    iv = shield_intervals(det, 'M1', t_det, dt=0.001)
    tt = sum(e-s for s,e in iv)
    print(f"  起爆时刻: {t_det:.2f}s 起爆点: ({det[0]:.1f},{det[1]:.1f},{det[2]:.1f})")
    for s,e in iv: print(f"    [{s:.3f},{e:.3f}]={e-s:.3f}s")
    print(f"  ★ 有效遮蔽时长: {tt:.4f}s")
    return {'det':det,'dp':dp,'iv':iv,'tt':tt,'t_det':t_det}


# ===== 问题2 =====
def solve_p2():
    print("\n"+"="*60)
    print("【问题2】FY1单枚弹优化")
    print("="*60)
    t0 = TM.time()
    r = optimize_single('FY1', 'M1', n_trials=10000)
    print_result('FY1', r)
    if r: print(f"  ★ 用时: {TM.time()-t0:.1f}s")
    return r


# ===== 问题3 =====
def solve_p3():
    print("\n"+"="*60)
    print("【问题3】FY1投放3枚弹")
    print("="*60)
    t0 = TM.time()
    r = optimize_triple('FY1', 'M1', n_trials=20000)
    print_result('FY1', r)
    if r is None: return None
    print(f"  ★ 用时: {TM.time()-t0:.1f}s")
    bombs = r['bombs']
    df = pd.DataFrame({
        '无人机运动方向':[r['a'],'',''],'无人机运动速度 (m/s)':[r['s'],'',''],
        '烟幕干扰弹编号':[1,2,3],
        '烟幕干扰弹投放点的x坐标 (m)':[b['dp'][0] for b in bombs],
        '烟幕干扰弹投放点的y坐标 (m)':[b['dp'][1] for b in bombs],
        '烟幕干扰弹投放点的z坐标 (m)':[b['dp'][2] for b in bombs],
        '烟幕干扰弹起爆点的x坐标 (m)':[b['det'][0] for b in bombs],
        '烟幕干扰弹起爆点的y坐标 (m)':[b['det'][1] for b in bombs],
        '烟幕干扰弹起爆点的z坐标 (m)':[b['det'][2] for b in bombs],
        '有效干扰时长 (s)':[b['sh'] for b in bombs]})
    p = os.path.join(OUT,'result1.xlsx')
    with pd.ExcelWriter(p,engine='openpyxl') as w:
        df.to_excel(w,index=False,sheet_name='Sheet1')
        w.sheets['Sheet1'].cell(row=6,column=1,value='注：以x轴为正向，逆时针方向为正，取值0~360（度）。')
    print(f"  已保存: {p}")
    return r


# ===== 问题4 =====
def solve_p4():
    print("\n"+"="*60)
    print("【问题4】FY1+FY2+FY3协同投放")
    print("="*60)
    t0 = TM.time()
    results = {}
    for uid in ['FY1','FY2','FY3']:
        print(f"\n  优化 {uid}...")
        r = optimize_single(uid, 'M1', n_trials=10000)
        print_result(uid, r)
        if r and r['ut'] > 0:
            results[uid] = r
    
    rows = []; total = 0
    for uid in ['FY1','FY2','FY3']:
        if uid in results:
            r = results[uid]; b = r['bombs'][0]
            rows.append({'无人机编号':uid,'无人机运动方向':r['a'],'无人机运动速度 (m/s)':r['s'],
                '烟幕干扰弹投放点的x坐标 (m)':b['dp'][0],'烟幕干扰弹投放点的y坐标 (m)':b['dp'][1],
                '烟幕干扰弹投放点的z坐标 (m)':b['dp'][2],
                '烟幕干扰弹起爆点的x坐标 (m)':b['det'][0],'烟幕干扰弹起爆点的y坐标 (m)':b['det'][1],
                '烟幕干扰弹起爆点的z坐标 (m)':b['det'][2],'有效干扰时长 (s)':b['sh']})
            total += b['sh']
        else:
            rows.append({'无人机编号':uid})
    
    df = pd.DataFrame(rows)
    p = os.path.join(OUT,'result2.xlsx')
    with pd.ExcelWriter(p,engine='openpyxl') as w:
        df.to_excel(w,index=False,sheet_name='Sheet1')
        w.sheets['Sheet1'].cell(row=5,column=1,value='注：以x轴为正向，逆时针方向为正，取值0~360（度）。')
    print(f"\n  ★ 总遮蔽: {total:.4f}s  用时: {TM.time()-t0:.1f}s")
    return {'results':results,'total':total}


# ===== 问题5 =====
def solve_p5():
    print("\n"+"="*60)
    print("【问题5】5架无人机干扰3枚导弹")
    print("="*60)
    t0 = TM.time()
    ul = ['FY1','FY2','FY3','FY4','FY5']
    ml = ['M1','M2','M3']
    
    # 多种分配策略尝试
    best_total = 0
    best_asgn = None
    
    # 尝试多种分配方案
    for trial in range(10):
        rng = np.random.RandomState(trial)
        asgn = {}; used = set()
        for mid in ml:
            avail = [u for u in ul if u not in used]
            if not avail: break
            # 随机选择1-2架
            n = min(2, len(avail))
            chosen = list(rng.choice(avail, size=n, replace=False))
            asgn[mid] = chosen
            used.update(chosen)
        
        # 评估这种分配
        total = 0
        for mid in ml:
            for uid in asgn.get(mid, []):
                r = optimize_single(uid, mid, n_trials=3000)
                if r: total += r['ut']
        
        if total > best_total:
            best_total = total
            best_asgn = asgn.copy()
    
    # 使用最佳分配进行详细优化
    print(f"  最佳分配方案:")
    for mid in ml:
        print(f"    {mid} <- {best_asgn.get(mid, [])}")
    
    all_r = {}
    for mid in ml:
        for uid in best_asgn.get(mid, []):
            print(f"\n  优化 {uid}->{mid}...")
            r = optimize_triple(uid, mid, n_trials=15000)
            print_result(uid, r)
            if r and r['ut'] > 0:
                all_r[uid] = r
    
    rows = []
    for uid in ul:
        if uid in all_r:
            r = all_r[uid]
            for b in r['bombs']:
                rows.append({'无人机编号':uid,'无人机运动方向':r['a'],'无人机运动速度 (m/s)':r['s'],
                    '烟幕干扰弹编号':b['bi'],
                    '烟幕干扰弹投放点的x坐标 (m)':b['dp'][0],'烟幕干扰弹投放点的y坐标 (m)':b['dp'][1],
                    '烟幕干扰弹投放点的z坐标 (m)':b['dp'][2],
                    '烟幕干扰弹起爆点的x坐标 (m)':b['det'][0],'烟幕干扰弹起爆点的y坐标 (m)':b['det'][1],
                    '烟幕干扰弹起爆点的z坐标 (m)':b['det'][2],
                    '有效干扰时长 (s)':b['sh'],'干扰的导弹编号':b['mid']})
        else:
            for i in range(1,4): rows.append({'无人机编号':uid,'烟幕干扰弹编号':i})
    
    df = pd.DataFrame(rows)
    p = os.path.join(OUT,'result3.xlsx')
    with pd.ExcelWriter(p,engine='openpyxl') as w:
        df.to_excel(w,index=False,sheet_name='Sheet1')
        ws = w.sheets['Sheet1']; ws.cell(row=17,column=1,value='注：以x轴为正向，逆时针方向为正，取值0~360（度）。')
    
    total = sum(r['ut'] for r in all_r.values())
    print(f"\n  ★ 总遮蔽: {total:.4f}s  用时: {TM.time()-t0:.1f}s")
    return {'all_r':all_r,'total':total}


# ===== 主程序 =====
if __name__ == '__main__':
    ts = TM.time()
    r1 = solve_p1()
    r2 = solve_p2()
    r3 = solve_p3()
    r4 = solve_p4()
    r5 = solve_p5()
    
    # 简单可视化
    print("\n[可视化] 生成图表...")
    fig = plt.figure(figsize=(16,10))
    ax = fig.add_subplot(111,projection='3d')
    for i,(mid,mp) in enumerate(MI.items()):
        c = ['#FF4444','#FF6600','#FF8800'][i]
        ax.scatter(*mp,c=c,s=100,marker='^',label=mid)
        ta = np.linspace(0,20000/V_M,50)
        tr = np.array([MI[mid]+V_M*t*MD[mid] for t in ta])
        ax.plot(tr[:,0],tr[:,1],tr[:,2],'--',color=c,alpha=0.5)
    for i,(uid,up) in enumerate(UI.items()):
        ax.scatter(*up,c=['#0066FF','#0099FF','#00CCFF','#3366CC','#6699FF'][i],s=80,marker='s',label=uid)
    ax.scatter(*FAKE,c='black',s=200,marker='*',label='假目标')
    ax.scatter(*REAL,c='green',s=150,marker='D',label='真目标')
    ax.set_xlabel('X');ax.set_ylabel('Y');ax.set_zlabel('Z')
    ax.set_title('战场态势总览图',fontsize=14,fontweight='bold')
    ax.legend(fontsize=8)
    plt.savefig(os.path.join(OUT,'图1_战场态势总览.png'),dpi=150,bbox_inches='tight')
    plt.close()
    print("  ✓ 图1")
    
    print(f"\n{'='*60}")
    print(f"  全部完成! 用时: {TM.time()-ts:.1f}s")
    print(f"  输出: {OUT}")
    print(f"{'='*60}")