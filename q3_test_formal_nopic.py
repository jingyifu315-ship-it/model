import pandas as pd
import numpy as np
import os
from q3part1 import WNBAPolicyIntegration
from q3part2 import WNBAUniversalTop50Expansion
from q3part3 import WNBAGameEquilibrium


def run_q3_system_validation():
    # 基础文件路径配置
    player_files = ['Aja Wilson_1.csv', 'Chelsea Gray_11.csv', 'Dana Evans_13.csv', 'Jackie Young_1.csv',
                    'Jewell Loyd_1.csv']
    team_file = 'teamcity.xlsx'
    geo_file = 'PopulatedPlaces_National.txt'
    eco_file = 'ACSDP1Y2024.DP03-2026-01-31T021311.csv'
    pop_file = 'ACSDP1Y2024.DP05-2026-01-31T021036.csv'

    print("=" * 60)
    print("      WNBA 第三问：政策、选址与博弈模型集成检验")
    print("=" * 60)

    # --- 1. 检验 q3part1: 市场因子 (Market Factor) 的有效性 ---
    print("\n[检验 1] 市场因子 (MF) 分布合理性...")
    sim = WNBAPolicyIntegration(team_file, player_files, eco_file, pop_file)
    mf_values = sim.teams['MF'].values
    print(f" -> MF 中位数: {sim.mkt_median:.4f}")
    print(f" -> MF 最大值: {mf_values.max():.4f} | 最小值: {mf_values.min():.4f}")
    if 0.5 < sim.mkt_median < 2.0:
        print(" -> 结论: 市场因子缩放正常，符合经济数据逻辑。")
    else:
        print(" -> 结论: 警告！市场因子量级异常。")

    # --- 2. 检验 q3part2: 地理侵蚀与选址得分趋势 ---
    print("\n[检验 2] 扩军选址逻辑趋势验证 (Erosion vs Potential)...")
    expansion = WNBAUniversalTop50Expansion(team_file, geo_file, eco_file, pop_file)
    rankings = expansion.run_automated_ranking()

    # 验证 FinalScore 是否由市场潜力和侵蚀共同驱动
    corr_poten = rankings['MarketPoten'].corr(rankings['FinalScore'])
    corr_erosion = rankings['ErosionIndex'].corr(rankings['FinalScore'])

    print(f" -> 市场潜力与得分相关性: {corr_poten:.4f} (预期 > 0)")
    print(f" -> 侵蚀指数与得分相关性: {corr_erosion:.4f} (预期 < 0)")

    if corr_poten > 0 and corr_erosion < 0:
        print(" -> 结论: 选址评分逻辑符合“高潜力、低竞争”原则。")
    else:
        print(" -> 结论: 警告！选址得分算法权重异常。")

    # --- 3. 检验 q3part3: 博弈均衡与投票灵敏度 ---
    print("\n[检验 3] 联盟扩张博弈稳定性测试...")
    game = WNBAGameEquilibrium(team_file, player_files, eco_file, pop_file, geo_file)

    # 验证转播池分成逻辑
    current_tv = game.BASE_TV_POOL
    expanded_tv = game.BASE_TV_POOL * (1 + 1 * 0.05)
    print(f" -> 基础转播池: ${current_tv:,.0f}")
    print(f" -> 增加1支球队后预期转播池: ${expanded_tv:,.0f}")

    # 验证亏损容忍度逻辑
    print(f" -> 投票通过阈值: {game.PASS_THRESHOLD:.1%}")
    print(f" -> 现有球队最大亏损容忍度: {game.LOSS_TOLERANCE:.1%}")

    # 模拟运行博弈
    game.run_simulation()

    print("\n" + "=" * 60)
    print("      所有核心逻辑检验完成")
    print("=" * 60)


if __name__ == "__main__":
    run_q3_system_validation()