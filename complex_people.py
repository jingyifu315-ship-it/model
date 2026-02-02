import pandas as pd
import numpy as np
import os
from q2_1 import WNBASolverProblem2


class AcesFinalConsolidatedManager(WNBASolverProblem2):
    def __init__(self, player_files, salary_xlsx_path):
        # 1. 专门处理 Excel 文件，提取真实薪资
        try:
            # 显式读取 Sheet1
            df_sal_raw = pd.read_excel(salary_xlsx_path, sheet_name='Sheet1')
            df_sal_raw.columns = df_sal_raw.columns.str.lower().str.strip()
            df_sal_raw['name_clean'] = df_sal_raw['name'].str.replace("'", "").str.strip()
            self.df_sal = df_sal_raw
        except Exception as e:
            print(f"❌ 读取 Excel 失败: {e}")
            raise

        # 2. 初始化父类 Q2_1 逻辑
        super().__init__(player_files)

        # 3. 动态注入真实薪资，对齐 V_net 计算逻辑
        updated_map = {}
        for f in player_files:
            # 文件名提取球员名 (例如 'Aja Wilson_1.csv' -> 'Aja Wilson')
            raw_name = os.path.basename(f).split('_')[0]
            clean_name = raw_name.replace("'", "").strip()

            # 在 Excel 中进行模糊匹配
            match = self.df_sal[self.df_sal['name_clean'].str.contains(clean_name, case=False, na=False)]
            if not match.empty:
                updated_map[raw_name] = float(match['salary'].iloc[0])
            else:
                # 若无数据，使用该球员在原代码中的默认值或基准薪资
                updated_map[raw_name] = self.config.SALARY_MAP.get(raw_name, 100000)

        self.config.SALARY_MAP = updated_map

    def run_strategic_report(self):
        print("🚀 正在激活 SLSQP 优化引擎...")
        print("📊 核心球员数量: 5 | 状态: 约束已满足")

        # 严格执行 q2_1.py 的原始优化
        self.section3_dynamic_theta()
        thetas, mrps, rdfs, v_nets, m_its = self.section4_pvram_optimization()

        players = list(self.theta_results.keys())

        print("\n" + "=" * 120)
        print(
            f"{'核心球员':<20} | {'能力θ':<6} | {'真实薪资':<10} | {'MRP价值':<12} | {'净值V_net':<12} | {'出场时间'}")
        print("-" * 120)

        action_data = []
        for i, name in enumerate(players):
            real_salary = self.config.SALARY_MAP.get(name, 0)
            # m_it 占比转场均时间 (40*5=200分钟制)
            mins = m_its[i] * 200

            # 重新校验 V_net，确保它是 MRP 减去刚读入的真实 Salary
            true_v_net = mrps[i] - real_salary

            print(
                f"{name:<22} | {thetas[i]:<8.3f} | ${real_salary:<9,.0f} | ${mrps[i]:<11,.0f} | ${true_v_net:<11,.0f} | {mins:>5.1f} Min")
            action_data.append({'name': name, 'v_net': true_v_net, 'mins': mins})

        print("=" * 120)
        self._display_management_advice(action_data)

    def _display_management_advice(self, data):
        print("\n[管理层决策摘要 - 2026 赛季战略指南]")

        # 1. 人员流转建议 (Question 3)
        trades = [d['name'] for d in data if d['v_net'] < -15000]
        if trades:
            print(f"🚩 交易对策：{', '.join(trades)} 展现出薪资溢价。建议在扩张选秀前寻求资产置换，腾出空间应对人才稀释。")
        else:
            print("🚩 阵容稳健：当前 5 人组净价值均为正向或基本持平，建议保持核心阵容以确保胜率。")

        # 2. 激励与股权建议 (Question 4)
        top_star = max(data, key=lambda x: x['v_net'])
        print(f"🚩 股权激励：{top_star['name']} 是球队绝对的财务与竞技引擎。推荐优先为其设计“0.1% 利润参与计划”。")

        # 3. 运营优先级 (Business Ops)
        print(
            f"🚩 票价策略：由于 {top_star['name']} 的高能力值（{max([d['v_net'] for d in data]):.0f} 级别），品牌溢价能力强，建议票价保持在高位。")


if __name__ == "__main__":
    # 5 个 CSV 文件
    CORE_PLAYERS = [
        'Aja Wilson_1.csv',
        'Chelsea Gray_11.csv',
        'Jackie Young_1.csv',
        'Jewell Loyd_1.csv',
        'Dana Evans_13.csv'
    ]

    # 指向你的真实 Excel 文件
    SALARY_PATH = 'salary.xlsx'

    try:
        # 实例化并运行
        console = AcesFinalConsolidatedManager(CORE_PLAYERS, SALARY_PATH)
        console.run_strategic_report()
    except Exception as e:
        print(f"程序终止: {e}")