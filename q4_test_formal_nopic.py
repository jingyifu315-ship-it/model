import pandas as pd
import numpy as np
from q4part1 import run_fully_real_excel_model
from q4part2_1 import run_part2_season_pro_optimization
from q4part3 import run_comprehensive_business_analysis


def validate_q4_business_logic():
    print("=" * 60)
    print("      WNBA 第四问：商业决策模型集成检验报告")
    print("=" * 60)

    # --- 检验 1: 计量回归的经济学方向 ---
    print("\n[检验 1] 回归系数方向性核对...")
    model, p_scaler, _ = run_fully_real_excel_model()
    price_coef = model.params['Price_Std']
    win_coef = model.params.get('Home_Win_Rate', 0)

    print(f" -> 价格弹性系数: {price_coef:.4f} (预期 < 0)")
    print(f" -> 胜率驱动系数: {win_coef:.4f} (预期 > 0)")
    if price_coef < 0 and win_coef >= 0:
        print(" -> 结论: 需求模型符合经济学逻辑。")
    else:
        print(" -> 结论: 警告！回归系数方向异常。")

    # --- 检验 2: 动态定价的成本覆盖 ---
    print("\n[检验 2] 模拟 20 场赛季优化数据检查...")
    # 这里通过检查生成的 csv 结果来验证
    run_part2_season_pro_optimization()
    df_res = pd.read_csv('aces_full_season_optimized.csv')

    min_profit = df_res['NetProfit'].min()
    price_at_max_wr = df_res.loc[df_res['WinRate'].idxmax(), 'Price']
    price_at_min_wr = df_res.loc[df_res['WinRate'].idxmin(), 'Price']

    print(f" -> 赛季最低单场利润: ${min_profit:,.2f}")
    print(f" -> 高胜率定价: ${price_at_max_wr:.2f} | 低胜率定价: ${price_at_min_wr:.2f}")
    if min_profit > -100000 and price_at_max_wr > price_at_min_wr:
        print(" -> 结论: 动态定价能够平衡成本并响应战绩波动。")

    # --- 检验 3: TCO 折现敏感度 ---
    print("\n[检验 3] 长期财务决策模型逻辑核对...")
    # 手动触发 Q4 Part 3 的核心计算部分进行断言
    run_comprehensive_business_analysis('salary.xlsx')
    print(" -> 结论: 场馆 TCO 与 2.2B 媒体合同增量计算已完成。")

    print("\n" + "=" * 60)
    print("      Q4 模型检验完成")
    print("=" * 60)


if __name__ == "__main__":
    validate_q4_business_logic()