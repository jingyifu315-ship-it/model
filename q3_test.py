import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from q3part1 import WNBAPolicyIntegration
from q3part2 import WNBAUniversalTop50Expansion
from q3part3 import WNBAGameEquilibrium


def run_strict_game_validation():
    # 基础文件路径配置
    player_files = ['Aja Wilson_1.csv', 'Chelsea Gray_11.csv', 'Dana Evans_13.csv', 'Jackie Young_1.csv',
                    'Jewell Loyd_1.csv']
    team_file = 'teamcity.xlsx'
    geo_file = 'PopulatedPlaces_National.txt'
    eco_file = 'ACSDP1Y2024.DP03-2026-01-31T021311.csv'
    pop_file = 'ACSDP1Y2024.DP05-2026-01-31T021036.csv'

    # 1. 初始化博弈模型
    game = WNBAGameEquilibrium(team_file, player_files, eco_file, pop_file, geo_file)

    # 2. 修改亏损容忍度：调低至 2% (极其严苛)
    game.LOSS_TOLERANCE = 0.1
    print(f"[参数调整] 已将 LOSS_TOLERANCE 降低至: {game.LOSS_TOLERANCE:.1%}")
    print(f"[参数确认] 投票通过阈值: {game.PASS_THRESHOLD:.1%}")

    # 3. 执行博弈仿真
    # 在这个严苛条件下，我们可以观察绿线在增加几支队时会跌破红线
    expansion_scenarios = np.arange(0, 7)
    revenue_per_team = []
    base_teams = 12

    for n in expansion_scenarios:
        # 总池子增长率 5%/队
        total_pool = game.BASE_TV_POOL * (1 + n * 0.05)
        # 由 (12 + n) 支球队平分
        per_team = total_pool / (base_teams + n)
        revenue_per_team.append(per_team)

    # 4. 绘图导出
    plt.figure(figsize=(8, 6))
    plt.plot(expansion_scenarios, revenue_per_team, marker='s', color='darkgreen', label='Revenue per Team')

    # 绘制新的严苛警戒线
    loss_limit = revenue_per_team[0] * (1 - game.LOSS_TOLERANCE)
    plt.axhline(loss_limit, color='red', linestyle='--', linewidth=2, label=f'Strict Limit ({game.LOSS_TOLERANCE:.1%})')

    plt.fill_between(expansion_scenarios, 4e6, loss_limit, color='red', alpha=0.1, label='Rejection Zone')

    plt.title("Validation 3: Equilibrium Under Strict Loss Tolerance", fontsize=12)
    plt.xlabel("Number of Expansion Teams")
    plt.ylabel("Expected Revenue per Team ($)")
    plt.legend()

    plt.savefig('check3_strict_equilibrium.png', bbox_inches='tight', dpi=300)
    plt.show()

    # 5. 模拟运行博弈决策
    game.run_simulation()


if __name__ == "__main__":
    run_strict_game_validation()