import pandas as pd
import numpy as np
import os

# 导入你提供的基础算法类
from q2_1 import WNBASolverProblem2
from q3part1 import WNBAPolicyIntegration
from q3part2 import WNBAUniversalTop50Expansion


class AcesConsolidatedExpansionManager:
    def __init__(self, core_files, salary_xlsx, data_xlsx, eco, pop, geo):
        # 1. 算法初始化
        self.geo_analyzer = WNBAUniversalTop50Expansion('teamcity.xlsx', geo, eco, pop)
        self.q2_solver = WNBASolverProblem2(core_files)
        self.q2_solver.section3_dynamic_theta()

        # 2. 加载 Excel 并清洗 (解决 A'ja Wilson 命名重复问题)
        self.df_sal = pd.read_excel(salary_xlsx, sheet_name='Sheet1')
        self.df_sal.columns = self.df_sal.columns.str.lower().str.strip()
        self.df_sal['name_clean'] = self.df_sal['name'].str.replace("'", "").str.strip()

        self.df_data = pd.read_excel(data_xlsx, sheet_name='Sheet1')
        self.df_data.columns = self.df_data.columns.str.lower().str.strip()
        self.df_data['player_clean'] = self.df_data['player'].str.replace("'", "").str.strip()

        # 3. 设定 2026 财务硬约束
        self.MAX_INDIVIDUAL_SALARY = 280000  # 2026 预估超级顶薪
        self.TEAM_CAP_LIMIT = 1507100  # 来自 q2_1 的 C_CAP

    def get_roster_7(self, core_files):
        """利用 data.xlsx 选出除核心 5 人外最强的 2 名轮换"""
        core_cleans = [os.path.basename(f).split('_')[0].replace("'", "").strip() for f in core_files]
        others = self.df_data[(self.df_data['team'] == 'LVA') &
                              (~self.df_data['player_clean'].isin(core_cleans))]
        # 依据场均时间和比赛场次综合筛选
        bench = others.sort_values(['min', 'gp'], ascending=False).head(2)['player'].tolist()
        return [os.path.basename(f).split('_')[0] for f in core_files] + bench

    def execute_clamped_strategy(self, target_city="San Francisco"):
        print(f"🚀 启动 2026 扩张防御性定价系统 (目标城市: {target_city})")

        # A. 获取地理稀释率 (来自 Q3 算法)
        rankings = self.geo_analyzer.run_automated_ranking()
        city_data = rankings[rankings['Rep_City'] == target_city]
        erosion_index = city_data['ErosionIndex'].values[0] if not city_data.empty else 1.2
        market_dilution = min(0.20, erosion_index / 10.0)

        # B. 计算核心 7 人调价 (Setting Offers)
        roster = self.get_roster_7(self.q2_solver.core_files)
        final_offers = []
        talent_premium = 1.15  # 人才稀释固定溢价

        # 使用 set 去重（防止 A'ja 和 Aja 重复）
        processed_names = set()

        for name in roster:
            clean_n = name.replace("'", "").strip()
            if clean_n in processed_names: continue
            processed_names.add(clean_n)

            # 获取 Q2_1 能力值
            theta = self.q2_solver.theta_results.get(name, 0.825)

            # 获取原始薪资
            s_match = self.df_sal[self.df_sal['name_clean'] == clean_n]
            base_sal = float(s_match['salary'].iloc[0]) if not s_match.empty else 76297

            # 计算原始建议报价 (博弈论模型)
            raw_offer = base_sal * (1 + market_dilution) * talent_premium * (theta / 0.85)

            # --- Cap-Clamping 核心逻辑 ---
            clamped_offer = min(raw_offer, self.MAX_INDIVIDUAL_SALARY)
            equity_bonus = max(0, raw_offer - self.MAX_INDIVIDUAL_SALARY)

            final_offers.append({
                "Player": name,
                "Theta": theta,
                "Base": base_sal,
                "Cash_Offer": clamped_offer,
                "Equity_Bonus": equity_bonus,
                "Total_Value": raw_offer
            })

        # C. 打印结果
        df = pd.DataFrame(final_offers)
        print("\n" + "=" * 110)
        print(f"{'2026 扩张对策清单 (已应用工资帽截断)':^110}")
        print("-" * 110)
        print(f"{'球员姓名':<20} | {'能力θ':<6} | {'原薪资':<9} | {'现金报价(Cap)':<15} | {'额外股权/奖金建议'}")
        print("-" * 110)
        for _, r in df.iterrows():
            equity_str = f"${r['Equity_Bonus']:,.0f} (Q4方案)" if r['Equity_Bonus'] > 0 else "-"
            print(
                f"{r['Player']:<22} | {r['Theta']:<6.3f} | ${r['Base']:<8,.0f} | ${r['Cash_Offer']:<14,.0f} | {equity_str}")
        print("=" * 110)

        total_cash = df['Cash_Offer'].sum()
        print(f"📊 总现金支出预估: ${total_cash:,.0f} | 2026 工资帽 (C_CAP): ${self.TEAM_CAP_LIMIT:,.0f}")
        if total_cash > self.TEAM_CAP_LIMIT:
            print(f"⚠️ 预警：7人总现金支出已超过工资帽，建议通过削减轮换时间或将更多现金转化为股权。")


if __name__ == "__main__":
    CORES = ['Aja Wilson_1.csv', 'Chelsea Gray_11.csv', 'Jackie Young_1.csv', 'Jewell Loyd_1.csv', 'Dana Evans_13.csv']
    # 文件路径
    ECO, POP, GEO = 'ACSDP1Y2024.DP03-2026-01-31T021311.csv', 'ACSDP1Y2024.DP05-2026-01-31T021036.csv', 'PopulatedPlaces_National.txt'

    manager = AcesConsolidatedExpansionManager(CORES, 'salary.xlsx', 'data.xlsx', ECO, POP, GEO)
    manager.execute_clamped_strategy(target_city="San Francisco")