import numpy as np
import pandas as pd
from scipy.optimize import minimize


def run_injury_crisis_closed_loop(salary_file):
    print("🚑 启动问题 5：核心球员伤病对策 (基于 Part 4 成本闭环模型)")

    # --- 1. 数据与成本参数 (基于之前定义的基准) ---
    try:
        df = pd.read_csv(salary_file)
        # 自动识别拉斯维加斯王牌队的核心球员（薪资最高者）
        aces_players = df[df['team'].str.contains('Las Vegas Aces', na=False, case=False)]
        if not aces_players.empty:
            star_player = aces_players.sort_values(by='salary', ascending=False).iloc[0]
            star_name = star_player['name']
        else:
            star_name = "A'ja Wilson"
    except:
        star_name = "A'ja Wilson"

    CAPACITY = 18547
    FIXED_COST = 850000  # 场馆租赁、安保等固定支出
    VARIABLE_COST_PER_FAN = 15  # 👈 引入 Part 4 的边际成本
    BASE_PRICE = 75.0  # 正常票价基准

    # 伤病冲击参数 (假设核心球员缺阵)
    WIN_RATE_IMPACT = 0.20  # 胜率预期下滑 20%
    WTP_IMPACT = 0.25  # 粉丝支付意愿下滑 25%

    def calculate_metrics(is_injured, initial_wr):
        current_wr = max(0.2, initial_wr - (WIN_RATE_IMPACT if is_injured else 0))
        wtp_adj = (1 - WTP_IMPACT) if is_injured else 1.0

        def get_demand(p):
            # 需求函数：集成价格弹性、胜率效应及球星权重
            elasticity_effect = (p / BASE_PRICE) ** -1.5
            winning_effect = 0.65 + (current_wr - 0.5) * 0.4
            return np.clip(winning_effect * elasticity_effect * wtp_adj, 0, 1.0)

        # 利润函数 = (票价 - 边际成本) * 观众人数 - 固定成本
        def objective(p):
            q = get_demand(p[0])
            attendance = q * CAPACITY
            net_per_ticket = p[0] - VARIABLE_COST_PER_FAN
            total_profit = (net_per_ticket * attendance) - FIXED_COST
            return -total_profit

        # 优化求解
        res = minimize(objective, x0=[BASE_PRICE], bounds=[(25, 200)])

        opt_p = float(res.x[0])
        final_q = get_demand(opt_p)
        attendance = int(final_q * CAPACITY)
        total_rev = opt_p * attendance
        total_cost = FIXED_COST + (attendance * VARIABLE_COST_PER_FAN)
        profit = total_rev - total_cost

        return opt_p, attendance, total_rev, profit

    # --- 2. 执行计算 ---
    wr_aces = 0.85  # 假设 Aces 正常胜率
    p_n, att_n, rev_n, prof_n = calculate_metrics(False, wr_aces)
    p_i, att_i, rev_i, prof_i = calculate_metrics(True, wr_aces)

    # --- 3. 结果对比展示 ---
    print("\n" + "=" * 85)
    print(f"伤病压力测试评估: {star_name} 缺阵财务影响分析")
    print("-" * 85)

    results = {
        "分析维度": ["建议最优票价", "预测上座人数", "上座率", "单场总收入", "单场净利润"],
        "全员齐整 (正常)": [f"${p_n:.2f}", att_n, f"{att_n / CAPACITY:.1%}", f"${rev_n:,.0f}", f"${prof_n:,.0f}"],
        "核心受伤 (优化定价)": [f"${p_i:.2f}", att_i, f"{att_i / CAPACITY:.1%}", f"${rev_i:,.0f}", f"${prof_i:,.0f}"],
        "绝对变化": ["-", f"{att_i - att_n}", f"{(att_i - att_n) / CAPACITY:.1%}", f"${rev_i - rev_n:,.0f}",
                     f"${prof_i - prof_n:,.0f}"]
    }

    print(pd.DataFrame(results).to_string(index=False))
    print("-" * 85)

    # --- 4. 商业解读 ---
    print("\n🔍 模型管理层决策建议：")
    if att_i < CAPACITY:
        print(f"⚠️ 预警：加入边际成本后，模型建议不再强求满座。")
        print(f"原因：票价降至 ${p_i:.2f} 时已达到边际利润平衡点，继续降价填补空位将导致总亏损扩大。")

    if prof_i < 0:
        print(f"🚨 财务危机：即便重定价，该场比赛预计仍将亏损 ${abs(prof_i):,.0f}。")
        print(f"对策：建议减少非必要现场开支，或通过 '股权换现金' 引入短期替代球员以挽回胜率。")


if __name__ == "__main__":
    run_injury_crisis_closed_loop('salary.xlsx - Sheet1.csv')