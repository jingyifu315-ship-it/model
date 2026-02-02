import pandas as pd
import numpy as np
import os


# 直接复用第二问的配置参数
class PVRAM_Config:
    C_CAP = 1507100
    REVENUE_COEFF = 450000  # 每胜场边际价值
    ETA = 0.15  # 贝叶斯更新步长


class WNBAPolicyIntegration:
    def __init__(self, team_file, player_data_files, eco_file, pop_file):
        self.config = PVRAM_Config()
        self.teams = pd.read_excel(team_file, sheet_name='Sheet1')
        self.eco_data = pd.read_csv(eco_file)
        self.pop_data = pd.read_csv(pop_file)

        # 1. 初始化球员池：调用第二问逻辑生成动态 theta
        self.player_pool = self._initialize_players(player_data_files)

        # 2. 市场因子计算
        self.market_map = self._build_market_factors()
        self.teams['MF'] = self.teams['State'].map(self.market_map).fillna(1.0)
        self.mkt_median = self.teams['MF'].median()

    def _initialize_players(self, files):
        """调用 q2_1.py 的动态 Theta 更新逻辑"""
        results = []
        # 记录已处理的重点球员，避免后续遍历文件夹时重复
        processed_names = set()

        for f in files:
            if not os.path.exists(f): continue
            p_name = os.path.basename(f).split('_')[0]
            df = pd.read_csv(f).sort_values('Date')

            # 执行第二问的 θ 更新过程
            theta = 0.5
            for _, row in df.iterrows():
                m_it = row['MP'] / 200.0
                p_it = 1 / (1 + np.exp(-theta * m_it))
                theta += self.config.ETA * (row['Result'] - p_it)

            # 薪资映射（结合 q1/q2 定义）
            base_salaries = {"Aja Wilson": 200000, "Jewell Loyd": 249032, "Jackie Young": 169950}
            salary = base_salaries.get(p_name, 76297 + (theta * 50000))

            results.append({'Player': p_name, 'theta': theta, 'Salary_Exp': salary})
            processed_names.add(p_name)

        # --- 修改部分：遍历 data 文件夹中的 xlsx 文件 ---
        data_dir = 'data'
        if os.path.exists(data_dir):
            for f_name in os.listdir(data_dir):
                if f_name.endswith('.xlsx'):
                    p_name = f_name.split('_')[0]
                    # 如果该球员不在已处理列表中，则读取数据
                    if p_name not in processed_names:
                        f_path = os.path.join(data_dir, f_name)
                        # 读取 Sheet1 数据
                        df = pd.read_excel(f_path, sheet_name='Sheet1').sort_values('Date')

                        # 沿用同样的贝叶斯更新逻辑
                        theta = 0.5
                        for _, row in df.iterrows():
                            m_it = row['MP'] / 200.0
                            p_it = 1 / (1 + np.exp(-theta * m_it))
                            theta += self.config.ETA * (row['Result'] - p_it)

                        salary = 76297 + (theta * 50000)
                        results.append({'Player': p_name, 'theta': theta, 'Salary_Exp': salary})
        # ----------------------------------------------

        return pd.DataFrame(results).sort_values('theta', ascending=False)

    def _build_market_factors(self):
        """对齐 ACS 经济数据"""
        inc_r = self.eco_data[self.eco_data['Label (Grouping)'].str.contains('Median household income', na=False)].iloc[
            0]
        pop_r = self.pop_data[self.pop_data['Label (Grouping)'].str.contains('Total population', na=False)].iloc[0]
        state_abbr = {
            'NY': 'New York', 'NV': 'Nevada', 'CT': 'Connecticut', 'IN': 'Indiana',
            'IL': 'Illinois', 'MN': 'Minnesota', 'WA': 'Washington', 'AZ': 'Arizona',
            'GA': 'Georgia', 'CA': 'California', 'TX': 'Texas', 'OR': 'Oregon',
            'Washington, D.C.': 'District of Columbia'
        }
        mf = {}
        for s in self.teams['State'].unique():
            full = state_abbr.get(s, s)
            col = f"{full}!!Estimate"
            try:
                # 市场潜力 = 收入 * sqrt(人口)
                mf[s] = float(str(inc_r[col]).replace(',', '')) * (float(str(pop_r[col]).replace(',', '')) ** 0.5)
            except:
                mf[s] = 1.0
        avg = np.mean(list(mf.values()))
        return {k: v / avg for k, v in mf.items()}

    def acquire_roster(self, budget, cap_limit):
        """球员获取模型：在双重约束下模拟 GM 挑选 12 人名单"""
        limit = min(budget, cap_limit)
        pool = self.player_pool.copy()
        # 性价比排序 (Value for Money)
        pool['VFM'] = pool['theta'] / pool['Salary_Exp']
        pool = pool.sort_values('VFM', ascending=False)

        sel_theta, sel_salary, count = 0, 0, 0
        for _, p in pool.iterrows():
            if sel_salary + p['Salary_Exp'] <= limit and count < 12:
                sel_theta += p['theta']
                sel_salary += p['Salary_Exp']
                count += 1
        return sel_theta, sel_salary

    def run_simulation(self, scenario):
        df = self.teams.copy()
        cap, share, tax = self.config.C_CAP, 0.0, 0.0
        if scenario == "S1": cap = 1380000
        if scenario == "S2": share = 0.35
        if scenario == "S3": tax = 1.2
        if scenario == "S4": df = df.head(14)

        results = []
        for _, team in df.iterrows():
            # 大市场预算更高，愿意支付奢侈税
            budget = self.config.C_CAP * (0.8 + 0.8 * team['MF'])
            total_theta, salary = self.acquire_roster(budget, cap)

            # 胜率：基于 theta 聚合（对齐 q1_1 的 sigmoid 思想）
            win_rate = 1 / (1 + np.exp(-(total_theta - 5.5))) + np.random.normal(0, 0.03)
            results.append({
                'Is_Small': 1 if team['MF'] <= self.mkt_median else 0,
                'WinRate': win_rate, 'Salary': salary, 'MF': team['MF']
            })

        res_df = pd.DataFrame(results)
        res_df['WinRate'] = (res_df['WinRate'] * (0.5 / res_df['WinRate'].mean())).clip(0.15, 0.85)

        # 财务模拟 (增加运营成本以产生亏损压力)
        res_df['Rev'] = 1200000 * res_df['MF'] + (res_df['WinRate'] * 82 * self.config.REVENUE_COEFF * 0.1)
        res_df['Shared'] = res_df['Rev'] * share
        pool_payout = res_df['Shared'].sum() / len(res_df)
        res_df['Tax'] = (res_df['Salary'] - 1600000).clip(lower=0) * tax
        res_df['Profit'] = res_df['Rev'] - res_df['Shared'] + pool_payout - res_df['Salary'] - 1200000 - res_df['Tax']

        # 计算指标
        cbi = 1 - (res_df['WinRate'].var() / 0.25)
        # 基尼系数
        p_arr = np.sort(res_df['Profit'].values + abs(res_df['Profit'].min()) + 1)
        gini = (np.sum(np.abs(p_arr[:, None] - p_arr[None, :])) / (2 * len(p_arr) ** 2 * p_arr.mean()))
        small = res_df[res_df['Is_Small'] == 1]

        return {
            'Scenario': scenario,
            'CBI': round(cbi, 4),
            'Profit_Gini': round(gini, 4),
            'Small_Survive': f"{(small['Profit'] > 0).mean():.1%}",
            'Small_Avg_Profit': f"${small['Profit'].mean() / 1e6:.2f}M",
            'Large_WinRate': f"{res_df[res_df['Is_Small'] == 0]['WinRate'].mean():.2%}"
        }



# --- 执行 ---
player_files = ['Aja Wilson_1.csv', 'Chelsea Gray_11.csv', 'Dana Evans_13.csv', 'Jackie Young_1.csv',
                'Jewell Loyd_1.csv']
sim = WNBAPolicyIntegration('teamcity.xlsx', player_files,
                            'ACSDP1Y2024.DP03-2026-01-31T021311.csv',
                            'ACSDP1Y2024.DP05-2026-01-31T021036.csv')

report = [sim.run_simulation(s) for s in ["Baseline", "S1", "S2", "S3", "S4"]]
print(pd.DataFrame(report).to_string(index=False))