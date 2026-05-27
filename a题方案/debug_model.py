"""
调试脚本：验证数学模型并找到正确的遮蔽条件
"""
import numpy as np

g = 9.8
MISSILE_SPEED = 300.0
SMOKE_SINK = 3.0
SMOKE_R = 10.0

FAKE = np.array([0.0, 0.0, 0.0])
REAL = np.array([0.0, 200.0, 0.0])

M1_INIT = np.array([20000.0, 0.0, 2000.0])
M1_DIR = (FAKE - M1_INIT) / np.linalg.norm(FAKE - M1_INIT)

FY1_INIT = np.array([17800.0, 0.0, 1800.0])

def missile_pos(t):
    return M1_INIT + MISSILE_SPEED * t * M1_DIR

def test_config(fly_angle_deg, speed, drop_t, det_delay):
    """测试一个配置的遮蔽效果"""
    a = np.radians(fly_angle_deg)
    d = np.array([np.cos(a), np.sin(a), 0.0])
    
    drop_pos = FY1_INIT + speed * drop_t * d
    det_pos = np.array([
        drop_pos[0] + speed * d[0] * det_delay,
        drop_pos[1] + speed * d[1] * det_delay,
        drop_pos[2] - 0.5 * g * det_delay**2
    ])
    
    det_time = drop_t + det_delay
    
    print(f"\n=== 测试配置: angle={fly_angle_deg}° speed={speed} drop_t={drop_t} det_delay={det_delay} ===")
    print(f"  投放点: ({drop_pos[0]:.1