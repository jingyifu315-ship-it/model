import pandas as pd
import numpy as np


def run_comprehensive_business_analysis(file_path):
    print("🚀 启动问题 4：全要素商业决策模型分析...")

    # ---------------------------------------------------------
    # 数据加载：读取 salary.xlsx 的 Sheet1
    # ---------------------------------------------------------
    try:
        # 显式指定读取 Sheet1
        df_salary = pd.read_excel(file_path, sheet_name='Sheet1')
        # 筛选拉斯维加斯王牌队 (Las Vegas Aces) 的数据
        aces_data = df_salary[df_salary['team'].str.contains('Las Vegas Aces', na=False, case=False)]
        if aces_data.empty:
            print("⚠️ 未在文件中找到 Aces 球员数据，将使用行业基准值。")
            top_player_salary = 200000
        else:
            top_player_salary = aces_data['salary'].max()
    except Exception as e:
        print(f"❌ 读取 Excel 失败: {e}")
        return

    # ---------------------------------------------------------
    # 1. 场馆选择：TCO 模型 (自建 vs 租赁)
    # ---------------------------------------------------------
    print("\n--- [模块 1: 场馆 TCO 决策] ---")
    construction_cost = 150_000_000  # 150M
    r = 0.07  # 折现率
    years = 20  # 评估周期
    annual_maint = construction_cost * 0.025  # 维护费 (2.5%)
    non_hoop_rev = 5_500_000  # 年非篮球收入 (演唱会/租赁)
    opp_cost = 1_500_000  # 机会成本

    annual_rent = 165_000 * 20  # 租赁：单场16.5万 * 20场

    # 计算 TCO (总拥有成本)
    tco_build = construction_cost
    tco_lease = 0
    for t in range(1, years + 1):
        # 自建支出流：(维护 + 机会 - 收入) / (1+r)^t
        tco_build += (annual_maint + opp_cost - non_hoop_rev) / ((1 + r) ** t)
        # 租赁支出流
        tco_lease += annual_rent / ((1 + r) ** t)

    print(f"自建场馆 20年 TCO: ${tco_build / 1e6:.2f}M")
    print(f"租赁场馆 20年 TCO (含20%溢价修正): ${tco_lease * 1.2 / 1e6:.2f}M")
    stadium_decision = "自建 (Build)" if tco_build < (tco_lease * 1.2) else "租赁 (Lease)"
    print(f"💡 决策结论: {stadium_decision}")

    # ---------------------------------------------------------
    # 2. 球员股权激励：递延效用模型
    # ---------------------------------------------------------
    print("\n--- [模块 2: 球员股权激励评估] ---")
    # 方案对比：直接涨薪 $100k vs 授予 0.1% 虚拟股权
    cash_bonus = 100_000
    equity_percent = 0.001
    current_valuation = 140_000_000  # 初始估值

    # 受 2.2B 媒体合同刺激，预期年复合增长率 (CAGR)
    cagr = 0.18
    valuation_5yr = current_valuation * ((1 + cagr) ** 5)
    equity_value_gain = (valuation_5yr - current_valuation) * equity_percent

    # 风险折算 (股权流动性差，按 0.7 效用折算)
    equity_utility = equity_value_gain * 0.7

    print(f"方案 A (直接奖金): ${cash_bonus:,.0f}")
    print(f"方案 B (0.1%股权) 5年预期增值: ${equity_value_gain:,.0f} (效用折后: ${equity_utility:,.0f})")
    equity_decision = "推荐股权激励" if equity_utility > cash_bonus else "推荐现金支付"
    print(f"💡 决策结论: {equity_decision}")

    # ---------------------------------------------------------
    # 3. 媒体协议：NPV 评估
    # ---------------------------------------------------------
    print("\n--- [模块 3: 媒体与转播增量评估] ---")
    # 2.2B 合同下的年增量 (200M AVV vs 旧 60M)
    annual_league_increment = 200_000_000 - 60_000_000
    team_share_increment = annual_league_increment / 12  # 12支球队平分

    # 本地流媒体额外收益 (画像数据资产)
    new_active_users = 180_000
    data_value_per_user = 12  # Relo Metrics 参考值 $12
    data_asset_npv = new_active_users * data_value_per_user

    total_increment = (team_share_increment + data_asset_npv) / (1 + r)

    print(f"单支球队媒体收入年增量: ${team_share_increment / 1e6:.2f}M")
    print(f"本地粉丝数据资产估值: ${data_asset_npv / 1e6:.2f}M")
    print(f"总体增量 NPV: ${total_increment / 1e6:.2f}M")
    media_decision = "签约 (Sign)" if total_increment > 2_000_000 else "拒绝 (Reject)"
    print(f"💡 决策结论 (阈值 $2M): {media_decision}")


if __name__ == "__main__":
    # 请确保 salary.xlsx 放在同级目录下
    run_comprehensive_business_analysis('salary.xlsx')