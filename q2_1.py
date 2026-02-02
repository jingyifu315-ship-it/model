import pandas as pd
import numpy as np
import scipy.optimize as opt
import os


class PVRAM_Config:
    SALARY_MAP = {
        "Aja Wilson": 200000,
        "Jackie Young": 169950,
        "Chelsea Gray": 196267,
        "Dana Evans": 89000,
        "Jewell Loyd": 249032
    }
    C_CAP = 1507100
    ALPHA = 0.4
    ETA = 0.15
    REVENUE_COEFF = 450000
    BENCH_SHARE = 0.25


class WNBASolverProblem2:
    def __init__(self, core_files):
        self.core_files = core_files
        self.config = PVRAM_Config()
        self.theta_results = {}

    def section3_dynamic_theta(self):
        for f in self.core_files:
            if not os.path.exists(f): continue
            p_name = os.path.basename(f).split('_')[0]
            df = pd.read_csv(f).sort_values('Date')
            theta = 0.5
            for _, row in df.iterrows():
                m_it = row['MP'] / 200.0
                p_it = 1 / (1 + np.exp(-theta * m_it))
                theta += self.config.ETA * (row['Result'] - p_it)
            self.theta_results[p_name] = theta

    def section4_pvram_optimization(self):
        players = list(self.theta_results.keys())
        thetas = np.array([self.theta_results[p] for p in players])
        salaries = np.array([self.config.SALARY_MAP.get(p, 76297) for p in players])

        mrp_values = thetas * self.config.REVENUE_COEFF
        rdf_values = np.array([0.15 if t > 0.75 else 0.05 for t in thetas])
        v_net_values = mrp_values * (1 - rdf_values) - salaries

        def objective(u):
            # 保持你原来的目标函数逻辑
            win_prob = 1 / (1 + np.exp(-np.dot(u, thetas)))
            revenue = np.sum(u * (salaries / self.config.C_CAP))
            return -(self.config.ALPHA * revenue + (1 - self.config.ALPHA) * win_prob)

        total_core_share = 1.0 - self.config.BENCH_SHARE
        cons = [{'type': 'eq', 'fun': lambda u: np.sum(u) - total_core_share}]

        # 【物理上限修改点】
        # 一个人最多打 40 分钟，所以上限必须 <= 0.2
        # 我们设定在 0.12 (24分钟) 到 0.19 (38分钟) 之间，以符合真实轮换
        bounds = [(0.12, 0.19) for _ in range(len(players))]

        res = opt.minimize(objective, x0=np.ones(len(players)) * (total_core_share / len(players)),
                           bounds=bounds, constraints=cons, method='SLSQP')

        return thetas, mrp_values, rdf_values, v_net_values, (res.x if res.success else np.zeros(len(players)))

    def run(self):
        self.section3_dynamic_theta()
        thetas, mrps, rdfs, v_nets, m_its = self.section4_pvram_optimization()

        print("\n" + "=" * 115)
        print(
            f"{'核心球员':<15} | {'能力θ':<6} | {'MRP估值':<12} | {'风险RDF':<6} | {'V_net净值':<12} | {'建议份额m_it'} | {'场均时间'}")
        print("-" * 115)

        players = list(self.theta_results.keys())
        for i, p in enumerate(players):
            minutes = m_its[i] * 200  # 换算为场均分钟数
            print(
                f"{p:<15} | {thetas[i]:.4f} | ${mrps[i]:>10,.0f} | {rdfs[i]:>6.2f} | ${v_nets[i]:>10,.0f} | {m_its[i]:>10.2%} | {minutes:>6.1f} min")
        print("=" * 115)
        print(f"核心 5 人总份额: {np.sum(m_its):.2%} | 留给板凳席份额: {1 - np.sum(m_its):.2%}")


if __name__ == "__main__":
    files = ['Aja Wilson_1.csv', 'Chelsea Gray_11.csv', 'Dana Evans_13.csv', 'Jackie Young_1.csv', 'Jewell Loyd_1.csv']
    solver = WNBASolverProblem2(files)
    solver.run()