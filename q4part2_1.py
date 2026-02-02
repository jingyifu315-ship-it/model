import numpy as np
import pandas as pd
from scipy.optimize import minimize
from q4part1 import run_fully_real_excel_model


def run_part2_season_pro_optimization():
    print("🚀 启动 Q4 Part 2: 赛季级动态定价与成本约束模型...")

    # 1. 初始化 Part 1 回归系数
    try:
        model, p_scaler, h_map = run_fully_real_excel_model()
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        return

    # 提取回归参数
    alpha_base = model.params['Intercept']
    beta_aces_std = model.params['Price_Std'] + model.params.get("Price_Std:C(Q('Home/Neutral'))[T.Las Vegas Aces]", 0)
    gamma_win = model.params.get('Home_Win_Rate', 0)

    # --- 赛季经营参数 ---
    CAPACITY = 18547
    MIN_OP_COST = 800000  # 假设单场固定运营成本为 80 万美元 (安保、人工、电力)
    SEASON_GAMES = 20  # 模拟 20 场主场比赛
    SEASON_TICKET_VAL = 2500  # 单个粉丝的赛季全额贡献价值

    aces_base_p = float(h_map.get('Las Vegas Aces', 50.0))

    def get_demand_q(price_dollar, win_rate):
        p_val = float(np.atleast_1d(price_dollar)[0])
        price_std = p_scaler.transform([[p_val]])[0][0]
        q_rate = alpha_base + (beta_aces_std * price_std) + (gamma_win * win_rate)
        return np.clip(q_rate, 0.05, 1.0)

    # 2. 核心优化函数 (带成本硬约束)
    def objective_function(P, win_rate, game_index):
        current_p = float(P[0])
        q_rate = get_demand_q(current_p, win_rate)

        # --- 目标 1: 门票直接收入 ---
        ticket_rev = current_p * (q_rate * CAPACITY)

        # --- 约束条件: 最低运营成本检查 (Penalty Function) ---
        # 如果收入不足以覆盖成本，施加沉重的罚函数，迫使定价在成本线上方
        cost_penalty = 0
        if ticket_rev < MIN_OP_COST:
            cost_penalty = (MIN_OP_COST - ticket_rev) ** 2

        # --- 目标 2: 长期 CLV (摊销到每场的转化贡献) ---
        # 考虑赛季进度，越到赛季末，单场价格对下赛季季票转化的影响越敏感
        season_progress = (game_index + 1) / SEASON_GAMES
        theta_0, theta_1, theta_2 = 1.0, 0.03 * (1 + season_progress), 1.5
        logit_val = theta_0 - (theta_1 * current_p) + (theta_2 * q_rate)
        conv_prob = 1 / (1 + np.exp(-logit_val))
        clv_contribution = conv_prob * SEASON_TICKET_VAL / SEASON_GAMES

        # --- 目标 3: 价格阻力 ---
        resistance = 0
        if current_p > 280:
            resistance = 1.5 * (current_p - 280) ** 2 * (CAPACITY / 100)

        # 动态 Lambda: 赛季末期更看重现金流
        dynamic_lambda = 0.3 + (win_rate * 0.4) + (season_progress * 0.1)

        total_utility = (dynamic_lambda * ticket_rev) + (
                    (1 - dynamic_lambda) * clv_contribution * CAPACITY) - resistance - cost_penalty
        return -total_utility

    # 3. 执行全赛季模拟 (20场)
    print("\n" + "=" * 105)
    print(
        f"{'场次':<5} | {'实时胜率':<10} | {'最优价格':<10} | {'预测人数':<10} | {'单场净利润':<15} | {'累计赛季总收'} ")
    print("-" * 105)

    season_results = []
    cumulative_rev = 0

    # 模拟胜率波动轨迹 (从 0.5 开始，模拟一个先高后低再回升的赛季)
    win_rate_trajectory = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.88, 0.85, 0.8, 0.75,
                           0.7, 0.65, 0.6, 0.55, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]

    for i in range(SEASON_GAMES):
        current_wr = win_rate_trajectory[i]
        res = minimize(
            objective_function,
            x0=np.array([aces_base_p]),
            args=(current_wr, i),
            bounds=[(20, 500)],
            method='L-BFGS-B'
        )

        opt_p = float(res.x[0])
        q_rate = get_demand_q(opt_p, current_wr)
        attendance = int(q_rate * CAPACITY)
        ticket_rev = opt_p * attendance
        net_profit = ticket_rev - MIN_OP_COST
        cumulative_rev += ticket_rev

        print(
            f"G{i + 1:02d}  | {current_wr:<10.2f} | ${opt_p:<9.2f} | {attendance:<10} | ${net_profit:<14,.2f} | ${cumulative_rev:,.2f}")

        season_results.append({
            "Game": i + 1,
            "WinRate": current_wr,
            "Price": opt_p,
            "Attendance": attendance,
            "NetProfit": net_profit
        })

    # 4. 统计赛季汇总
    df_season = pd.DataFrame(season_results)
    print("-" * 105)
    print(f"📊 赛季模拟结束: 总场次 {SEASON_GAMES} | 赛季总票房收入: ${cumulative_rev:,.2f}")
    print(f"💰 平均单场净利润: ${df_season['NetProfit'].mean():,.2f}")

    df_season.to_csv('aces_full_season_optimized.csv', index=False)


if __name__ == "__main__":
    run_part2_season_pro_optimization()