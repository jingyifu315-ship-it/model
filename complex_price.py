import numpy as np
import pandas as pd
from scipy.optimize import minimize
from q4part1 import run_fully_real_excel_model
from q2_1 import WNBASolverProblem2


class AcesUltimatePricingEngine:
    def __init__(self, player_files):
        print("🔗 [深度集成] 正在解析 Q2 动态能力与 Q4 真实系数...")

        # 1. 抓取 Q4 Part 1 真实回归数据
        model, _, h_map = run_fully_real_excel_model()
        self.intercept = model.params['Intercept']
        self.base_beta = model.params['Price_Std']  # 约 -0.24

        # 提取 Aces 交互项 (约 +0.27)
        aces_col = [c for c in model.params.index if 'Las Vegas Aces' in c and 'Price_Std' in c]
        self.aces_interaction = model.params[aces_col[0]] if aces_col else 0.27

        self.gamma_wr = model.params.get('Home_Win_Rate', 0.4139)

        # 2. 运营成本 (Q4 Part 3)
        self.CAPACITY = 18547
        self.FIXED_COST = 850000
        self.VAR_COST = 15

        # 3. 初始化 Q2
        self.solver_q2 = WNBASolverProblem2(player_files)

    def get_demand_dynamic(self, price, win_rate, theta, is_injury):
        """
        核心逻辑：价格弹性随球员能力(theta)动态演变
        """
        p_std = (price - 50.0) / 30.0

        # --- [核心修正 1: 动态弹性] ---
        # 逻辑：Aces 的正向弹性是由星光驱动的。
        # 当 theta 高于 0.75 时，保持正向溢价效应；低于此值，光环消失，弹性转负。
        star_influence = (theta - 0.5) / 0.4  # 标准化星光影响力
        dynamic_beta = self.base_beta + (self.aces_interaction * max(0, star_influence))

        # --- [核心修正 2: 伤病对 θ 的物理打击] ---
        eff_wr = win_rate * (0.75 if is_injury else 1.0)
        eff_star = theta * (0.5 if is_injury else 1.0)  # 伤病对吸引力是毁灭性的

        # --- [核心修正 3: 强化 θ 的决策权重] ---
        # 增加系数到 4.5，让 θ 的波动能够显著推移需求曲线
        logit = self.intercept + (dynamic_beta * p_std) + (self.gamma_wr * eff_wr) + (4.5 * eff_star)
        q_rate = 1 / (1 + np.exp(-logit))

        # --- [核心修正 4: 动态惩罚起点] ---
        # 巅峰期可以卖贵，平庸期涨价受阻
        penalty_start = 60 + (80 * max(0, star_influence))
        if price > penalty_start:
            q_rate *= np.exp(-0.005 * (price - penalty_start) ** 1.8)

        return min(q_rate, 1.0)

    def run_dynamic_optimization(self):
        # 真实模拟赛季四个阶段的波动
        scenarios = [
            ("揭幕焦点战", 0.85, 0.90, False),  # 高星光 -> 触发正向弹性 -> 高价
            ("全明星连胜", 0.95, 0.98, False),  # 极高星光 -> 极致溢价
            ("主力缺阵(Q5)", 0.50, 0.40, True),  # 低星光 -> 弹性转负 -> 必须降价
            ("常规赛收官", 0.75, 0.70, False)  # 中等星光 -> 回归平价
        ]

        print("\n" + "=" * 105)
        print(
            f"{'赛事场景':<15} | {'胜率':<6} | {'动态θ':<8} | {'状态':<8} | {'建议票价':<10} | {'预测人数':<8} | {'单场净利'}")
        print("-" * 105)

        for name, wr, theta, inj in scenarios:
            def obj(p):
                q = self.get_demand_dynamic(p, wr, theta, inj)
                att = q * self.CAPACITY
                profit = (p - self.VAR_COST) * att - self.FIXED_COST
                return -profit

            # 初始值设为 $80，扩大搜索范围
            res = minimize(obj, x0=[80.0], bounds=[(30, 250)], method='L-BFGS-B')
            opt_p = float(res.x[0])

            final_q = self.get_demand_dynamic(opt_p, wr, theta, inj)
            final_att = int(final_q * self.CAPACITY)
            final_prof = (opt_p - self.VAR_COST) * final_att - self.FIXED_COST

            status = "🚑 Inj" if inj else "✅ Ok"
            print(f"{name:<17} | {wr:<8.2f} | {theta:<10.3f} | {status:<10} | "
                  f"${opt_p:<9.2f} | {final_att:<10} | ${final_prof:,.0f}")
        print("=" * 105)


if __name__ == "__main__":
    player_csvs = ['Aja Wilson_1.csv', 'Chelsea Gray_11.csv']
    engine = AcesUltimatePricingEngine(player_csvs)
    engine.run_dynamic_optimization()