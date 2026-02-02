import pandas as pd
import numpy as np
import os
from q2_1 import WNBASolverProblem2


class AcesFullRosterStrategicManager(WNBASolverProblem2):
    def __init__(self, core_files, salary_xlsx, data_xlsx):
        # 1. 加载 Excel 数据
        self.df_sal = pd.read_excel(salary_xlsx, sheet_name='Sheet1')
        self.df_data = pd.read_excel(data_xlsx, sheet_name='Sheet1')

        # 统一清洗列名
        self.df_sal.columns = self.df_sal.columns.str.lower().str.strip()
        self.df_data.columns = self.df_data.columns.str.lower().str.strip()

        # 处理人名中的引号，确保 A'ja 匹配 Aja
        self.df_sal['name_clean'] = self.df_sal['name'].str.replace("'", "").str.strip()
        self.df_data['player_clean'] = self.df_data['player'].str.replace("'", "").str.strip()

        # 2. 调用父类 Q2 逻辑
        super().__init__(core_files)

        # 3. 动态对齐 5 个核心的薪资映射
        updated_map = {}
        for f in core_files:
            raw_name = os.path.basename(f).split('_')[0]
            clean_name = raw_name.replace("'", "").strip()
            match = self.df_sal[self.df_sal['name_clean'].str.contains(clean_name, case=False)]
            updated_map[raw_name] = float(match['salary'].iloc[0]) if not match.empty else 160000
        self.config.SALARY_MAP = updated_map

    def execute_trade_analysis(self):
        # --- A. 获取核心 5 人的精准动态结果 ---
        self.section3_dynamic_theta()
        thetas, mrps, rdfs, v_nets, m_its = self.section4_pvram_optimization()
        core_names = list(self.theta_results.keys())
        core_clean_names = [n.replace("'", "").strip() for n in core_names]

        print("\n" + "=" * 120)
        print(f"{'球员姓名':<22} | {'地位':<8} | {'V_net 净值':<15} | {'场均时间':<10} | {'交易/保护决策'}")
        print("-" * 120)

        final_summary = []
        # 输出核心球员
        for i, name in enumerate(core_names):
            info = {'Name': name, 'Type': 'Core', 'V_net': v_nets[i], 'Min': m_its[i] * 200, 'Act': 'PROTECT (核心)'}
            final_summary.append(info)

        # --- B. 从 data.xlsx 扫描 Aces 队内其他所有人 ---
        # 筛选 LVA 且不在核心 5 人名单里的球员
        bench_players = self.df_data[(self.df_data['team'] == 'LVA') &
                                     (~self.df_data['player_clean'].isin(core_clean_names))]

        for _, row in bench_players.iterrows():
            p_name = row['player']
            # 使用 data.xlsx 里的 GP 和 MIN 估算 MRP (静态近似值)
            # 逻辑：MRP = (胜场贡献比) * 收入系数
            # 我们假设这些边缘球员的边际贡献系数约为 0.7 (因为出场不稳定)
            est_mrp = (row['gp'] / 40) * (row['min'] / 40) * self.config.REVENUE_COEFF * 0.7

            # 匹配薪资
            sal_match = self.df_sal[self.df_sal['name_clean'] == p_name.replace("'", "").strip()]
            real_sal = float(sal_match['salary'].iloc[0]) if not sal_match.empty else 76297

            v_net_bench = est_mrp - real_sal

            # 判定策略
            if v_net_bench < -15000:
                action = "TRADE (溢价资产)"
            elif v_net_bench > 15000:
                action = "RETAIN (高性价比)"
            else:
                action = "DRAFT LIST (保护边缘)"

            final_summary.append(
                {'Name': p_name, 'Type': 'Bench', 'V_net': v_net_bench, 'Min': row['min'], 'Act': action})

        # --- C. 按 V_net 降序排列并打印表格 ---
        df_final = pd.DataFrame(final_summary).sort_values('V_net', ascending=False)
        for _, r in df_final.iterrows():
            print(f"{r['Name']:<24} | {r['Type']:<10} | ${r['V_net']:<14,.0f} | {r['Min']:<10.1f} | {r['Act']}")

        print("=" * 120)
        self._generate_text_report(df_final)

    def _generate_text_report(self, df):
        print("\n[Question 3 & 4 综合管理建议]")

        # 1. 核心资产
        top = df.iloc[0]['Name']
        print(f"✅ 重点激励：{top} 的净产值最高，是 Q4 股权方案的核心对象。")

        # 2. 交易流转
        to_sell = df[df['Act'] == 'TRADE (溢价资产)']['Name'].tolist()
        if to_sell:
            print(
                f"✅ 交易指令：{', '.join(to_sell)} 的薪资性价比已降至临界点。建议在 2026 扩张赛季将其移出保护名单，通过‘无损清理’释放薪资空间。")
        else:
            print("✅ 阵容策略：目前无显著溢价球员，建议通过维持现有轮换深度来对齐 Q5 的伤病风险控制。")


if __name__ == "__main__":
    # 配置你的 5 个核心逐场 CSV
    CORE_FILES = [
        'Aja Wilson_1.csv', 'Chelsea Gray_11.csv', 'Jackie Young_1.csv',
        'Jewell Loyd_1.csv', 'Dana Evans_13.csv'
    ]

    # Excel 文件路径
    SALARY_XLSX = 'salary.xlsx'
    DATA_XLSX = 'data.xlsx'

    manager = AcesFullRosterStrategicManager(CORE_FILES, SALARY_XLSX, DATA_XLSX)
    manager.execute_trade_analysis()