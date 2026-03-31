import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ================= 字体核心配置 =================
# 设置全局字体为 Arial
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

# 强制数学公式（LaTeX）也使用 Arial
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Arial'
plt.rcParams['mathtext.it'] = 'Arial:italic'
plt.rcParams['mathtext.bf'] = 'Arial:bold'

# 解决负号显示问题
plt.rcParams['axes.unicode_minus'] = False

# 确保坐标轴刻度字体也是 Arial
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
# ===============================================

# 加载数据
file_path = '20260321yanghua.xlsx - 板 1 - Sheet1.csv'
df_raw = pd.read_csv(file_path, skiprows=34)
df_raw = df_raw.dropna(subset=['时间'])

def convert_time(t_str):
    try:
        parts = str(t_str).split(':')
        if len(parts) == 3:
            return int(parts[0]) * 60 + int(parts[1]) + int(parts[2]) / 60
        elif len(parts) == 2:
             return int(parts[0]) + int(parts[1]) / 60
        return float(t_str)
    except:
        return np.nan

df_raw['Time_min'] = df_raw['时间'].apply(convert_time)
df_raw = df_raw.dropna(subset=['Time_min'])
df_raw.columns = [c.strip() for c in df_raw.columns]

groups = {
    'Blank': ['A1', 'A2', 'A3'],
    'N=2': ['B1', 'B2', 'B3'],
    'N=3': ['C1', 'C2', 'C3'],
    'N=4': ['D1', 'D2', 'D3'],
    'N=5': ['E1', 'E2', 'E3'],
    'N=6': ['F1', 'F2', 'F3']
}

results = pd.DataFrame({'Time': df_raw['Time_min']})
for label, wells in groups.items():
    for w in wells:
        df_raw[w] = pd.to_numeric(df_raw[w], errors='coerce')
    results[f'{label}_mean'] = df_raw[wells].mean(axis=1)
    results[f'{label}_std'] = df_raw[wells].std(axis=1)

# 绘图 2: 归一化荧光强度 (F_t / F_0)
plt.figure(figsize=(8, 5))
for label in groups.keys():
    f0 = results[f'{label}_mean'].iloc[0]
    if f0 > 0:
        norm_mean = results[f'{label}_mean'] / f0
        norm_std = results[f'{label}_std'] / f0
        # 显式设置 label 的字体（通常全局已生效，此处双保险）
        plt.errorbar(results['Time'], norm_mean, yerr=norm_std, label=label,
                     capsize=3, marker='s', markersize=4)

plt.xlabel('Time (min)', fontsize=12, fontname='Arial')
plt.ylabel('Normalized Fluorescence ($F_t / F_0$)', fontsize=12, fontname='Arial')
plt.title('Fluorescence Decay (Normalized)', fontsize=14, fontname='Arial', fontweight='bold')

# 设置图例字体
plt.legend(prop={'family': 'Arial', 'size': 10})

plt.grid(False)
plt.tight_layout()
plt.savefig('normalized_fluorescence_arial.png', dpi=300)
plt.show()

# 绘图 1: 绝对荧光强度 (F_t)
plt.figure(figsize=(8, 5))
for label in groups.keys():
    plt.errorbar(results['Time'], results[f'{label}_mean'], yerr=results[f'{label}_std'],
                 label=label, capsize=3, marker='o', markersize=4)

plt.xlabel('Time (min)', fontsize=12, fontname='Arial')
plt.ylabel('Fluorescence Intensity ($F_t$)', fontsize=12, fontname='Arial')
plt.title('Fluorescence vs Time (Absolute)', fontsize=14, fontname='Arial', fontweight='bold')
plt.legend(prop={'family': 'Arial', 'size': 10})
plt.grid(False)
plt.tight_layout()
plt.savefig('absolute_fluorescence_arial.png', dpi=300)
plt.show()

print("所有字体已统一修改为 Arial，并生成了新的图表。")