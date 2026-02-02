import pandas as pd
import numpy as np
import os
from q2_1 import WNBASolverProblem2


class AcesRotationPicker(WNBASolverProblem2):
    def __init__(self, core_files, salary_xlsx, data_xlsx):
        # 1. 加载数据并清洗
        self.df_sal = pd.read_excel(salary_xlsx, sheet_name='Sheet1')
        self.df_data = pd.read_excel(data_xlsx, sheet_name='Sheet1')
        self.df_sal.columns = self.df_sal.columns.str.lower().str.strip()
        self.df_data.columns = self.df_data.columns.str.lower().str.strip()

        # 2. 预处理名字以匹配 A'ja 类型
        self.df_sal['name_clean'] = self.df_sal['name'].str.replace("'", "").str.strip()
        self.df_data['player_clean'] = self.df_data['player'].str.replace("'", "").str.strip()

        # 3. 初始化父类 Q2 逻辑 (处理核心 5 人)
        super().__init__(core_files)
        self.core_names = [os.path.basename(f).split('_')[0] for f in core_files]
        self.core_clean_names = [n.replace("'", "").strip() for n in self.core_names]

    def pick_best_rotation_players(self):
        # A. 计算核心 5 人的 Theta (基于逐场 CSV)
        self.section3_dynamic_theta()

        # B. 扫描除核心外的所有 Aces (LVA) 球员
        bench_pool = self.df_data[(self.df_data['team'] == 'LVA') &
                                  (~self.df_data['player_clean'].isin(self.core_clean_names))].copy()

        results = []
        for _, row in bench_pool.iterrows():
            p_name = row['player']
            # 使用与 complex_bench.py 一致的评估公式
            est_mrp = (row['gp'] / 40) * (row['min'] / 40) * self.config.REVENUE_COEFF * 0.7

            # 匹配薪资
            sal_match = self.df_sal[self.df_sal['name_clean'] == row['player_clean']]
            real_sal = float(sal_match['salary'].iloc[0]) if not sal_match.empty else 76297

            v_net = est_mrp - real_sal
            results.append({'player': p_name, 'v_net': v_net, 'min': row['min'], 'gp': row['gp']})

        # C. 按 V_net 降序排列，选出前两名
        top_2 = pd.DataFrame(results).sort_values('v_net', ascending=False).head(2)

        print("\n" + "=" * 100)
        print(f"{'推荐增补球员':<20} | {'V_net 净值评估':<15} | {'原始场均时间':<12} | {'入选理由'}")
        print("-" * 100)

        for _, r in top_2.iterrows():
            reason = "高性价比资产" if r['v_net'] > 0 else "稳健型轮换补强"
            print(f"{r['player']:<22} | ${r['v_net']:<14,.0f} | {r['min']:<14.1f} | {reason}")
        print("=" * 100)

        print(f"\n💡 最终决策：建议将 {top_2.iloc[0]['player']} 和 {top_2.iloc[1]['player']} 纳入 7 人核心名单 。")
        print(f"💡 逻辑依据：这两名球员在维持低薪资支出的同时，提供了最高的边际净产出 $V_{{net}}$ 。")


if __name__ == "__main__":
    CORE = ['Aja Wilson_1.csv', 'Chelsea Gray_11.csv', 'Jackie Young_1.csv', 'Jewell Loyd_1.csv', 'Dana Evans_13.csv']
    # 自动在 trade 文件的基础上挑选
    picker = AcesRotationPicker(CORE, 'salary.xlsx', 'data.xlsx')
    picker.pick_best_rotation_players()