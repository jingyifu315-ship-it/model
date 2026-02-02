import os
import pandas as pd
import numpy as np
import scipy.optimize as opt

# 屏蔽环境警告（针对pytensor/anooga相关的编译警告）
os.environ["PYTENSOR_FLAGS"] = "cxx="


class WNBASystemWithDraft:
    """
    WNBA 2025 球员出场配比优化系统（含选秀顺位权重）
    核心逻辑：
    1. 贝叶斯更新球员能力值（结合比赛数据+选秀顺位初始偏置）
    2. 优化出场配比，平衡胜率、薪资帽、选秀顺位商业价值
    """

    def __init__(self, file_list):
        self.file_list = file_list  # 球员数据文件列表
        # 2025 WNBA 联盟薪资帽（官方参考值）
        self.C_CAP = 1507100
        # 权重系数：alpha偏向商业收入，(1-alpha)偏向比赛胜率
        self.alpha = 0.6

        # 1. 球员薪资映射（2025赛季参考值，单位：美元）
        self.salary_map = {
            "Aja Wilson": 200000,
            "Jewell Loyd": 249032,
            "Chelsea Gray": 196267,
            "Jackie Young": 169950,
            "Dana Evans": 89000
        }

        # 2. 选秀顺位映射（数字越小=顺位越高，1=状元）
        self.draft_pick_map = {
            "Aja Wilson": 1,  # 2018 状元
            "Jewell Loyd": 1,  # 2015 状元
            "Jackie Young": 1,  # 2019 状元
            "Chelsea Gray": 11,  # 2014 第11顺位
            "Dana Evans": 13  # 2021 第13顺位
        }

        # 球员能力值（贝叶斯更新后）
        self.player_mu = {}
        # 球员能力值历史（跟踪迭代过程）
        self.performance_history = {}

    def _load_and_process(self, path):
        """
        加载并预处理球员CSV数据文件
        :param path: 数据文件路径
        :return: 预处理后的DataFrame | None（出错时）
        """
        try:
            # 读取CSV文件（兼容不同编码）
            df = pd.read_csv(path, encoding='utf-8-sig')

            # 提取球员名（文件名格式：球员名_顺位.csv）
            p_name = os.path.basename(path).split('_')[0]

            # 数据预处理：转换核心字段为数值型
            df['y_t'] = df['Result'].astype(float)  # 比赛结果（0/1，负/胜）
            df['minutes'] = df['MP'].astype(float)  # 出场分钟数
            df['m_it'] = df['minutes'] / 200.0  # 分钟数归一化（200为赛季总分钟参考值）
            df['Player_Name'] = p_name  # 标记球员名

            return df
        except FileNotFoundError:
            print(f"错误：文件 {path} 不存在")
            return None
        except KeyError as e:
            print(f"错误：文件 {path} 缺少必要字段 {e}")
            return None
        except Exception as e:
            print(f"处理文件 {path} 出错: {str(e)}")
            return None

    def bayesian_update(self, df):
        """
        贝叶斯更新球员能力值（结合选秀顺位初始偏置）
        :param df: 单个球员的预处理数据
        """
        p_name = df['Player_Name'].iloc[0]

        # 初始化球员能力值（首次处理时）
        if p_name not in self.player_mu:
            # 选秀顺位修正初始先验：顺位越靠前，初始能力值越高
            pick = self.draft_pick_map.get(p_name, 20)  # 默认20顺位（末尾）
            if pick <= 3:
                initial_bias = 0.1  # 状元/榜眼/探花 +0.1
            elif pick <= 10:
                initial_bias = 0.05  # 4-10顺位 +0.05
            else:
                initial_bias = 0  # 10顺位后无偏置
            self.player_mu[p_name] = 0.5 + initial_bias  # 基础值0.5
            self.performance_history[p_name] = []  # 初始化能力值历史

        # 按比赛日期排序，保证时间序列更新
        df = df.sort_values('Date', ascending=True)

        # 逐场更新能力值
        for _, row in df.iterrows():
            # 基于当前能力值的期望胜率（sigmoid函数）
            expected_win = 1 / (1 + np.exp(-self.player_mu[p_name]))
            # 学习率：与出场分钟数正相关（归一化后）
            learning_rate = 0.1 * row['m_it']
            # 贝叶斯更新：根据实际比赛结果修正能力值
            self.player_mu[p_name] += learning_rate * (row['y_t'] - expected_win)
            # 记录能力值历史
            self.performance_history[p_name].append(self.player_mu[p_name])

    def solve_rolling_optimization(self):
        """
        求解出场配比优化问题：平衡商业收入、胜率、薪资帽约束
        :return: 球员出场配比字典 | None（优化失败时）
        """
        players = list(self.player_mu.keys())
        if not players:
            print("错误：无可用球员数据")
            return None

        # 提取优化所需的数组
        mus = np.array([self.player_mu[p] for p in players])  # 球员能力值
        sals = np.array([self.salary_map.get(p, 100000) for p in players])  # 球员薪资
        picks = np.array([self.draft_pick_map.get(p, 20) for p in players])  # 球员选秀顺位

        def objective(u):
            """优化目标函数（最小化负收益 = 最大化总收益）"""
            # 1. 团队期望胜率（sigmoid聚合）
            team_prob = 1 / (1 + np.exp(-np.dot(u, mus)))

            # 2. 综合商业收入（薪资占比 + 选秀顺位光环）
            pick_prestige = np.sum(u * (1.0 / picks))  # 顺位光环：1/顺位值（顺位越高，值越大）
            salary_revenue = np.sum(u * (sals / self.C_CAP))  # 薪资占比（相对薪资帽）
            revenue = salary_revenue + 0.1 * pick_prestige  # 顺位光环权重0.1

            # 总目标：alpha*商业收入 + (1-alpha)*胜率（取负用于最小化）
            return -(self.alpha * revenue + (1 - self.alpha) * team_prob)

        # 约束条件
        n = len(players)
        constraints = [
            # 约束1：出场配比总和=1（所有球员出场时间占比之和为100%）
            {'type': 'eq', 'fun': lambda u: np.sum(u) - 1.0},
            # 约束2：薪资帽约束（选中的球员薪资总和 ≤ 薪资帽）
            {'type': 'ineq', 'fun': lambda u: self.C_CAP - np.sum((u > 0) * sals)}
        ]

        # 变量边界：每个球员出场占比 5% ~ 40%
        bounds = [(0.05, 0.4) for _ in range(n)]

        # 求解优化问题（SLSQP算法，适合带约束的非线性优化）
        initial_guess = np.ones(n) / n  # 初始猜测：平均分配
        res = opt.minimize(
            fun=objective,
            x0=initial_guess,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            tol=1e-6,  # 收敛精度
            options={'maxiter': 1000}  # 最大迭代次数
        )

        # 返回优化结果
        if res.success:
            return dict(zip(players, res.x))
        else:
            print(f"优化失败：{res.message}")
            return None

    def run(self):
        """
        运行完整流程：加载数据 → 贝叶斯更新 → 优化求解 → 结果输出
        """
        print("=== WNBA 2025 贝叶斯系统 (含顺位权重) ===")

        # 1. 处理所有球员数据并更新能力值
        for f in self.file_list:
            df = self._load_and_process(f)
            if df is not None:
                self.bayesian_update(df)

        # 2. 输出球员基础信息
        print("\n" + "=" * 55)
        print(f"{'球员':<15} | {'顺位':<4} | {'最终能力值':<10} | {'2025薪资'}")
        print("-" * 55)
        for p in self.player_mu:
            pick = self.draft_pick_map.get(p, 'N/A')
            salary = self.salary_map.get(p, 0)
            mu = self.player_mu[p]
            print(f"{p:<15} | {pick:<4} | {mu:.4f}     | ${salary:,}")

        # 3. 求解并输出出场配比建议
        print("\n--- 下一场出场分配决策 (已平衡胜率、工资与顺位潜力) ---")
        best_u = self.solve_rolling_optimization()
        if best_u:
            # 按出场占比降序输出
            sorted_u = sorted(best_u.items(), key=lambda x: x[1], reverse=True)
            for name, val in sorted_u:
                print(f"建议上场配比: {name:<15} -> {val:.1%}")


if __name__ == "__main__":
    # 数据文件列表（需确保这些CSV文件与脚本同目录）
    # CSV文件格式要求包含：Date(日期), Result(比赛结果0/1), MP(出场分钟)
    files = [
        'Aja Wilson_1.csv',
        'Chelsea Gray_11.csv',
        'Dana Evans_13.csv',
        'Jackie Young_1.csv',
        'Jewell Loyd_1.csv'
    ]

    # 初始化并运行系统
    try:
        manager = WNBASystemWithDraft(files)
        manager.run()
    except Exception as e:
        print(f"系统运行出错: {str(e)}")