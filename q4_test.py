import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from q4part1 import run_fully_real_excel_model
from q4part2_1 import run_part2_season_pro_optimization


# --- 全局学术绘图配置 ---
def set_academic_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "savefig.dpi": 300,
        "savefig.bbox": 'tight'
    })


def export_visual_validation():
    set_academic_style()
    print("[系统] 开始生成学术化验证图表...")

    # 1. 数据准备
    model, _, _ = run_fully_real_excel_model()
    run_part2_season_pro_optimization()
    df_res = pd.read_csv('aces_full_season_optimized.csv')

    # --- 图 1: 需求函数系数检验 (LaTeX 修复版) ---
    plt.figure(figsize=(8, 5))
    coef_data = pd.Series({
        r'Price Elasticity ($\beta_{p}$)': model.params['Price_Std'],
        r'Performance Drive ($\beta_{w}$)': model.params.get('Home_Win_Rate', 0)
    })
    colors = ['#B22222' if x < 0 else '#2E8B57' for x in coef_data]
    coef_data.plot(kind='barh', color=colors, alpha=0.8)
    plt.axvline(0, color='black', linewidth=1.2)
    plt.title('Figure 1: Demand Model Coefficient Directionality')
    plt.xlabel('Standardized Coefficient Value')
    plt.tight_layout()
    plt.savefig('fig1_coefficient_validation.png')

    # --- 图 2: 定价策略与战绩关联 ---
    plt.figure(figsize=(8, 6))
    sns.regplot(x='WinRate', y='Price', data=df_res,
                scatter_kws={'s': 60, 'alpha': 0.6, 'color': '#4682B4'},
                line_kws={'color': '#D2691E', 'lw': 2})
    plt.title('Figure 2: Pricing Sensitivity to Win Rate')
    plt.xlabel('Expected Win Rate (Probability)')
    plt.ylabel('Optimized Ticket Price ($)')
    plt.tight_layout()
    plt.savefig('fig2_pricing_sensitivity.png')

    # --- 图 3: 盈利分布与风险暴露 (绿色渐变视觉优化版) ---
    plt.figure(figsize=(8, 6))

    # 计算数据范围用于聚焦
    data = df_res['NetProfit']
    p_min, p_max = data.min(), data.max()
    p_mean = data.mean()
    margin = (p_max - p_min) * 0.5

    # 绘制直方图并获取 patches (即每一个柱子对象)
    n, bins, patches = plt.hist(
        data,
        bins=20,
        edgecolor='white',
        linewidth=0.5,
        density=False
    )

    # 【核心逻辑】为每个柱子应用绿色渐变
    # 使用 Greens 颜色映射表，根据柱子在 X 轴的位置决定颜色深浅
    cm = plt.cm.get_cmap('Greens')
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    col = (bin_centers - min(bin_centers)) / (max(bin_centers) - min(bin_centers))  # 归一化到 0-1

    for c, p in zip(col, patches):
        # 限制颜色区间在 0.3 到 0.9 之间，避免太浅看不清或太黑
        plt.setp(p, 'facecolor', cm(0.3 + c * 0.6))

    # 添加 KDE 曲线 (密度曲线)
    sns.kdeplot(data, color='#1B5E20', linewidth=2.5)

    # 聚焦坐标轴并添加参考线
    plt.xlim(p_min - margin, p_max + margin)
    plt.axvline(0, color='red', linestyle='--', label='Break-even Point')
    plt.axvline(p_mean, color='#FF8F00', linestyle=':', linewidth=2, label=f'Mean: ${p_mean / 1e6:.2f}M')

    plt.title('Figure 3: Net Profit Distribution per Match')
    plt.xlabel('Net Profit (USD)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.tight_layout()
    plt.savefig('fig3_profit_distribution.png')
    print(" -> 所有图表已更新，图 3 已应用绿色渐变聚焦视图")


if __name__ == "__main__":
    export_visual_validation()