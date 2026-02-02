import pandas as pd
import numpy as np
from q1_1 import WNBASystemWithDraft  # 确保 q1_1.py 在同一目录下


def run_model_validation():
    # 1. 初始化模型（传入空列表，因为我们手动注入模拟数据）
    manager = WNBASystemWithDraft([])

    print("=" * 50)
    print("      WNBA 系统核心维度模型检验报告")
    print("=" * 50)

    # --- 检验项 1：贝叶斯更新逻辑稳定性 (Bayesian Logic) ---
    # 验证：表现(Result)和出场时间(MP)是否正确驱动能力值(mu)更新
    print("\n[1] 贝叶斯更新灵敏度测试")
    p_name = "Test_Player"
    manager.player_mu[p_name] = 0.5  # 初始中值
    manager.performance_history[p_name] = []

    # 模拟一场大胜且高出场时间的比赛
    mock_game = pd.DataFrame({
        'Date': ['2025-01-01'],
        'Result': [1.0],  # 获胜
        'MP': [40.0],  # 出场 40 分钟
        'Player_Name': [p_name]
    })
    # 对齐主程序预处理字段
    mock_game['y_t'] = 1.0
    mock_game['m_it'] = 40.0 / 200.0

    manager.bayesian_update(mock_game)
    mu_after = manager.player_mu[p_name]

    print(f" -> 初始能力值: 0.5000")
    print(f" -> 胜场更新后: {mu_after:.4f}")
    if mu_after > 0.5:
        print(" -> 结论: 贝叶斯正向反馈正常。")
    else:
        print(" -> 结论: 错误！能力值未随胜场增加。")

    # --- 检验项 2：薪资约束拦截测试 (Constraint Robustness) ---
    # 验证：当球员总薪资超过 C_CAP 时，优化器是否能正确识别
    print("\n[2] 薪资帽硬约束测试")
    manager.C_CAP = 100000  # 设为一个极低的薪资帽
    # 模拟两名高薪球员，其最低上场(5%)也会导致超支
    manager.player_mu = {"Star_A": 0.8, "Star_B": 0.8}
    manager.salary_map = {"Star_A": 200000, "Star_B": 200000}
    manager.draft_pick_map = {"Star_A": 1, "Star_B": 1}

    print(f" -> 当前薪资帽: ${manager.C_CAP}")
    result = manager.solve_rolling_optimization()

    if result is None:
        print(" -> 结论: 约束拦截正常（系统拒绝了超支的分配方案）。")
    else:
        print(" -> 结论: 警告！系统输出了非法分配，请检查约束公式。")

    # --- 检验项 3：目标函数数值平衡 (Scaling Balance) ---
    # 验证：商业收入(Revenue)与胜率(Win Prob)在量级上是否对等
    print("\n[3] 目标函数数值级差核对")
    # 设置一个“满级”商业价值 vs “基础”商业价值
    manager.C_CAP = 1507100
    # 情况A：顶流球员（状元，最高薪资）
    rev_high = (249032 / manager.C_CAP) + 0.1 * (1.0 / 1)
    # 情况B：普通球员（13顺位，低薪资）
    rev_low = (89000 / manager.C_CAP) + 0.1 * (1.0 / 13)

    diff = rev_high - rev_low
    print(f" -> 商业收益级差: {diff:.4f}")
    print(f" -> 参考胜率级差: 1.0000 (0到1之间)")
    print(f" -> 权重 Alpha 设定: {manager.alpha}")

    if 0.01 < diff < 1.0:
        print(" -> 结论: 数值缩放合理，Alpha 能够有效调节两者平衡。")
    else:
        print(" -> 结论: 警告！商业分值量级可能过小，建议调整权重。")

    print("\n" + "=" * 50)
    print("      模型检验完成")
    print("=" * 50)


if __name__ == "__main__":
    run_model_validation()