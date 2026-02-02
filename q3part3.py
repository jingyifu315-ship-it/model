import pandas as pd
import numpy as np
import os
# 导入修改后的 q3part1
from q3part1 import WNBAPolicyIntegration
from q3part2 import WNBAUniversalTop50Expansion


class WNBAGameEquilibrium:
    def __init__(self, team_file, player_files, eco_file, pop_file, geo_file):
        # 这里的 self.sim 会触发 q3part1 中遍历 data 文件夹的逻辑
        self.sim = WNBAPolicyIntegration(team_file, player_files, eco_file, pop_file)
        self.expansion_finder = WNBAUniversalTop50Expansion(team_file, geo_file, eco_file, pop_file)

        # 自动化寻找最具潜力的扩张城市
        self.potential_cities = self.expansion_finder.run_automated_ranking()

        # 博弈准则设置
        self.PASS_THRESHOLD = 0.70  # 需70%球队同意才能通过扩军
        self.LOSS_TOLERANCE = -0.10  # 现有球队利润下降超过10%则投反对票
        self.BASE_TV_POOL = 60000000  # 初始转播费池（6000万美元）

    def _calc_profit_refined(self, teams_df, num_teams, is_expansion=False):
        """
        精细化利润计算：
        1. 考虑新加入城市对转播权价值的拉动（池子扩大）
        2. 基于真实球员池（q3part1）计算平均薪资压力
        """
        results = []
        mkt_median = teams_df['MF'].median()

        # 核心博弈逻辑：新球队加入会增加联盟总转播价值 (假设每增加一个优质市场，池子扩大 5%)
        # 这是吸引现有球队支持扩军的主要动力
        current_tv_pool = self.BASE_TV_POOL * (1 + (num_teams - 13) * 0.05 if num_teams > 13 else 1)
        per_team_share = current_tv_pool / num_teams

        # 从真实球员池中获取平均预期薪资，用于成本估算
        # 这样 part3 的盈亏平衡点会随着 data 文件夹数据的变化而动态调整
        avg_player_salary = self.sim.player_pool['Salary_Exp'].mean()
        # 一支球队通常 12 人
        estimated_roster_cost = avg_player_salary * 12

        for _, team in teams_df.iterrows():
            # 收入 = 本地票房(受市场因子 MF 影响) + 联盟分成(转播权)
            local_rev = 1800000 * team['MF']
            total_rev = local_rev + per_team_share

            # 成本 = 球员薪资(受真实数据驱动) + 固定运营成本(大市场运营成本更高)
            op_cost = 1200000 + (team['MF'] * 300000)

            # 考虑大市场球队通常会溢价 10%-20% 签约球员
            actual_salary_spend = estimated_roster_cost * (0.9 + 0.2 * team['MF'])

            profit = total_rev - actual_salary_spend - op_cost

            results.append({
                'City': team['City'],
                'Is_Small': 1 if team['MF'] <= mkt_median else 0,
                'Profit': profit
            })
        return pd.DataFrame(results)

    def run_simulation(self):
        print("\n### WNBA 联盟扩张博弈分析：寻找纳什均衡点 (基于真实球员数据) ###")

        # 1. 计算当前的利润基准
        baseline_res = self._calc_profit_refined(self.sim.teams, len(self.sim.teams))

        summary = []
        # 模拟增加不同数量球队的情况
        for n in [1, 2, 3, 4, 6]:
            new_sites = self.potential_cities.head(n)
            exp_teams = self.sim.teams.copy()
            for _, site in new_sites.iterrows():
                # 模拟新加入球队的市场属性
                new_row = pd.DataFrame([{
                    'City': site['Rep_City'],
                    'MF': site['MarketPoten'],
                    'State': site['Market_Region']
                }])
                exp_teams = pd.concat([exp_teams, new_row], ignore_index=True)

            # 2. 计算扩张后的预期利润
            exp_res = self._calc_profit_refined(exp_teams, len(exp_teams), True)

            # 3. 模拟原有 13 支球队的投票行为
            votes = []
            for i in range(len(baseline_res)):
                old_p = baseline_res.iloc[i]['Profit']
                new_p = exp_res.iloc[i]['Profit']

                # 计算利润变动百分比
                diff = (new_p - old_p) / (abs(old_p) + 1e-6)

                # 如果利润不降，或下降在可容忍范围内，则投赞成票
                vote = 1 if diff >= self.LOSS_TOLERANCE else 0
                votes.append({'Is_Small': baseline_res.iloc[i]['Is_Small'], 'Vote': vote})

            v_df = pd.DataFrame(votes)
            total_support = v_df['Vote'].mean()
            small_s = v_df[v_df['Is_Small'] == 1]['Vote'].mean()
            large_s = v_df[v_df['Is_Small'] == 0]['Vote'].mean()

            summary.append({
                '新增球队': n,
                '总支持率': f"{total_support:.1%}",
                '小市场支持': f"{small_s:.1%}",
                '大市场支持': f"{large_s:.1%}",
                '博弈结果': "通过提案" if total_support >= self.PASS_THRESHOLD else "否决提案"
            })

        print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    # 基础文件配置
    player_files = ['Aja Wilson_1.csv', 'Chelsea Gray_11.csv', 'Dana Evans_13.csv', 'Jackie Young_1.csv',
                    'Jewell Loyd_1.csv']

    # 实例化博弈模型
    # 注意：确保 data/ 文件夹下存在各球员的 .xlsx 文件
    game = WNBAGameEquilibrium(
        'teamcity.xlsx',
        player_files,
        'ACSDP1Y2024.DP03-2026-01-31T021311.csv',
        'ACSDP1Y2024.DP05-2026-01-31T021036.csv',
        'PopulatedPlaces_National.txt'  # 地理信息文件
    )

    # 执行模拟
    game.run_simulation()