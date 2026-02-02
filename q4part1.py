import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings

# 忽略 openpyxl 的格式警告
warnings.filterwarnings("ignore")


def run_fully_real_excel_model():
    print("🚀 启动全维度真实数据回归分析 (全自动球员映射版)...")

    # 1. 加载所有原始文件
    try:
        # 读取最新的球员数据
        star = pd.read_excel('starpower.xlsx', sheet_name='Sheet1').fillna(0)
        h_price_df = pd.read_excel('home price.xlsx', sheet_name='Sheet1')
        r_price_df = pd.read_excel('road price.xlsx', sheet_name='Sheet1')
        sched = pd.read_csv('schedule.csv')
        attn_df = pd.read_csv('wnba-attendance.csv')
        attn_df.columns = attn_df.columns.str.strip()
        print("✅ 原始数据加载成功")
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return

    # 2. PCA 提取球星特征
    features = ['ins fans(ten thousand)', 'WNBA Champ', 'All Star', 'All WNBA', 'MVP']
    x_std = StandardScaler().fit_transform(star[features].values)
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(x_std)
    star_pca = pd.DataFrame(pcs, columns=['PC1', 'PC2'])

    # 核心：直接使用 Excel 中的 team 列进行聚合
    star_pca['Team'] = star['team'].values
    team_pcs = star_pca.groupby('Team')[['PC1', 'PC2']].sum().to_dict()

    # 3. 实时胜率计算 (保持原逻辑)
    sched['Date'] = pd.to_datetime(sched['Date'], format='mixed')
    sched = sched.sort_values('Date')
    team_wins, team_games = {}, {}
    home_win_rates = []
    for _, row in sched.iterrows():
        ht, vt = row['Home/Neutral'], row['Visitor/Neutral']
        wr = team_wins.get(ht, 0) / team_games.get(ht, 1) if ht in team_games else 0.5
        home_win_rates.append(wr)
        team_games[ht] = team_games.get(ht, 0) + 1
        team_games[vt] = team_games.get(vt, 0) + 1
        if row['PTS.1'] > row['PTS']:
            team_wins[ht] = team_wins.get(ht, 0) + 1
        else:
            team_wins[vt] = team_wins.get(vt, 0) + 1
    sched['Home_Win_Rate'] = home_win_rates

    # 4. 价格整合与标准化 (方案三)
    h_price_df = h_price_df[~h_price_df['Home Team'].astype(str).str.contains('Average', na=False)]
    h_map = h_price_df.set_index('Home Team')['Average Get-In Ticket Price'].to_dict()
    r_price_df = r_price_df[~r_price_df['Away Team'].astype(str).str.contains('Average', na=False)]
    r_map = r_price_df.set_index('Away Team')['Average Get-In Ticket Price'].to_dict()

    sched['P_Base'] = sched['Home/Neutral'].map(h_map)
    sched['P_Road_Power'] = sched['Visitor/Neutral'].map(r_map)
    sched['Price_Eff'] = (sched['P_Base'].fillna(sched['P_Base'].mean()) +
                          sched['P_Road_Power'].fillna(sched['P_Road_Power'].mean())) / 2

    p_scaler = StandardScaler()
    sched['Price_Std'] = p_scaler.fit_transform(sched[['Price_Eff']])

    # 5. 主客星光加权 (现在能自动识别客队球星了)
    for p in ['PC1', 'PC2']:
        sched[f'S_{p}_W'] = (sched['Home/Neutral'].map(team_pcs[p]).fillna(0) * 0.6 +
                             sched['Visitor/Neutral'].map(team_pcs[p]).fillna(0) * 0.4)

    # 6. 焦点战定义
    sched['S_Total'] = sched['S_PC1_W'] + sched['S_PC2_W']
    sched['Is_Focus'] = (sched['S_Total'] > sched['S_Total'].quantile(0.85)).astype(int)

    # 7. 上座率计算
    attn_df['Attendance_Rate'] = attn_df['Average'] / attn_df['High']
    attn_map = attn_df.set_index('Team')['Attendance_Rate'].to_dict()
    sched['Attendance_Rate'] = sched['Home/Neutral'].map(attn_map)

    # 8. 回归模型
    data = sched.dropna(subset=['Price_Std', 'Attendance_Rate'])
    formula = "Attendance_Rate ~ Price_Std + Price_Std:C(Q('Home/Neutral')) + S_PC1_W + S_PC2_W + Is_Focus + Home_Win_Rate"
    model = smf.ols(formula=formula, data=data).fit()

    print("\n" + "=" * 95)
    print("### Q4 Part 1 计量报告 (全自动适配多球员版) ###")
    print("-" * 95)
    print(model.summary().tables[1])
    print("-" * 95)

    return model, p_scaler, h_map


if __name__ == "__main__":
    run_fully_real_excel_model()