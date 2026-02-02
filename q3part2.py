import pandas as pd
import numpy as np
from math import radians, cos, sin, asin, sqrt
import re
import warnings

warnings.filterwarnings("ignore", category=UserWarning)


class WNBAUniversalTop50Expansion:
    def __init__(self, team_file, geo_file, eco_file, pop_file):
        # 1. 数据加载
        try:
            self.teams_df = pd.read_excel(team_file, sheet_name='Sheet1')
        except:
            self.teams_df = pd.read_csv('teamcity.xlsx - Sheet1.csv')

        self.geo_data = pd.read_csv(geo_file, sep='|', low_memory=False)
        self.eco_data = pd.read_csv(eco_file)
        self.pop_data = pd.read_csv(pop_file)

        # 州名缩写映射，用于匹配地理数据库
        self.state_abbr_map = {
            'AL': 'Alabama', 'AK': 'Alaska', 'AZ': 'Arizona', 'AR': 'Arkansas', 'CA': 'California',
            'CO': 'Colorado', 'CT': 'Connecticut', 'DE': 'Delaware', 'FL': 'Florida', 'GA': 'Georgia',
            'HI': 'Hawaii', 'ID': 'Idaho', 'IL': 'Illinois', 'IN': 'Indiana', 'IA': 'Iowa',
            'KS': 'Kansas', 'KY': 'Kentucky', 'LA': 'Louisiana', 'ME': 'Maine', 'MD': 'Maryland',
            'MA': 'Massachusetts', 'MI': 'Michigan', 'MN': 'Minnesota', 'MS': 'Mississippi', 'MO': 'Missouri',
            'MT': 'Montana', 'NE': 'Nebraska', 'NV': 'Nevada', 'NH': 'New Hampshire', 'NJ': 'New Jersey',
            'NM': 'New Mexico', 'NY': 'New York', 'NC': 'North Carolina', 'ND': 'North Dakota', 'OH': 'Ohio',
            'OK': 'Oklahoma', 'OR': 'Oregon', 'PA': 'Pennsylvania', 'RI': 'Rhode Island', 'SC': 'South Carolina',
            'SD': 'South Dakota', 'TN': 'Tennessee', 'TX': 'Texas', 'UT': 'Utah', 'VT': 'Vermont',
            'VA': 'Virginia', 'WA': 'Washington', 'WV': 'West Virginia', 'WI': 'Wisconsin', 'WY': 'Wyoming',
            'DC': 'District of Columbia', 'D.C.': 'District of Columbia'
        }

        # 参数
        self.GAMMA = 1.5
        self.D_MAX = 500
        self.ETA = 0.05

    def _get_coords(self, city_name, state_full_name):
        """通用坐标获取"""
        # 清洗城市名 (如 "Houston-The Woodlands" 取 "Houston")
        main_city = city_name.split('-')[0].split('/')[0].strip()

        match = self.geo_data[
            (self.geo_data['feature_name'].str.fullmatch(main_city, case=False, na=False)) &
            (self.geo_data['state_name'].str.contains(state_full_name, case=False, na=False, regex=False))
            ].head(1)

        return (match['prim_lat_dec'].values[0], match['prim_long_dec'].values[0]) if not match.empty else (None, None)

    def _get_market_metric(self, state_name):
        """计算 Mk = Population * Income (基于州级均值)"""
        col_name = f"{state_name}!!Estimate"
        try:
            inc_row = \
            self.eco_data[self.eco_data['Label (Grouping)'].str.contains('Median household income', na=False)].iloc[0]
            income = float(re.sub(r'[^\d.]', '', str(inc_row[col_name])))
            pop_row = self.pop_data[self.pop_data['Label (Grouping)'].str.contains('Total population', na=False)].iloc[
                0]
            population = float(str(pop_row[col_name]).replace(',', ''))
            return population * income
        except:
            return None

    def haversine(self, lat1, lon1, lat2, lon2):
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        return 6371 * 2 * asin(sqrt(sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2))

    def run_automated_ranking(self):
        # 1. 提取全美所有区域（列名）的人口，找出人口最多的 Top 50 区域
        # 排除 "United States" 和 "Margin of Error" 列
        valid_cols = [c for c in self.pop_data.columns if '!!Estimate' in c and 'United States' not in c]

        # 获取各州人口并排序
        state_populations = []
        for col in valid_cols:
            state_name = col.replace('!!Estimate', '')
            try:
                pop_row = \
                self.pop_data[self.pop_data['Label (Grouping)'].str.contains('Total population', na=False)].iloc[0]
                pop_val = float(str(pop_row[col]).replace(',', ''))
                state_populations.append({'name': state_name, 'pop': pop_val})
            except:
                continue

        top_50_states = pd.DataFrame(state_populations).sort_values('pop', ascending=False).head(50)

        # 2. 准备现有球队坐标进行侵蚀计算
        team_coords = []
        existing_metrics = []
        existing_cities = self.teams_df['City'].apply(lambda x: re.sub(r'\(.*\)', '', str(x)).strip()).tolist()

        for _, row in self.teams_df.iterrows():
            st_abbr = row['State']
            st_full = self.state_abbr_map.get(st_abbr, st_abbr)
            mk = self._get_market_metric(st_full)
            lat, lon = self._get_coords(re.sub(r'\(.*\)', '', row['City']).strip(), st_full)
            if mk: existing_metrics.append(mk)
            if lat: team_coords.append({'lat': lat, 'lon': lon, 'mk_norm': mk})

        avg_mk = np.mean(existing_metrics) if existing_metrics else 1e11
        for t in team_coords: t['mk_norm'] /= avg_mk

        # 3. 对 Top 50 区域（排除已有 WNBA 州/城市）进行评估
        # 这里我们将州的人口核心城市作为评估点
        candidate_results = []

        # 为了更精准，我们定义大州的主要未拥有球队的城市
        # (这步是自动的：逻辑是“如果该州人口大但不在现有球队州里，就取其地理库中人口最大的城市”)
        for _, s_row in top_50_states.iterrows():
            state = s_row['name']

            # 排除已拥有球队的州（根据你的 teamcity 自动判断）
            if state in [self.state_abbr_map.get(s, s) for s in self.teams_df['State'].unique()]:
                continue

            # 在地理库中找该州最著名的点（Populated Place）
            # 我们假设州名匹配到的第一个大点即为该州核心市场点
            potential_cities = self.geo_data[self.geo_data['state_name'] == state].head(20)
            if potential_cities.empty: continue

            # 选一个代表性城市
            city = potential_cities.iloc[0]['feature_name']

            # 计算指标
            raw_mk = self._get_market_metric(state)
            poten = raw_mk / avg_mk
            c_lat, c_lon = potential_cities.iloc[0]['prim_lat_dec'], potential_cities.iloc[0]['prim_long_dec']

            # 计算侵蚀
            erosion = 0
            for team in team_coords:
                dist = self.haversine(c_lat, c_lon, team['lat'], team['lon'])
                if 0 < dist < self.D_MAX:
                    erosion += self.ETA * (team['mk_norm'] / (dist ** self.GAMMA))

            score = (0.7 * poten) - (0.3 * erosion * 10)

            candidate_results.append({
                'Market_Region': state,
                'Rep_City': city,
                'MarketPoten': round(poten, 4),
                'ErosionIndex': round(erosion * 10, 4),
                'FinalScore': round(score, 4)
            })

        return pd.DataFrame(candidate_results).sort_values('FinalScore', ascending=False).head(15)


# --- 运行 ---
if __name__ == "__main__":
    model = WNBAUniversalTop50Expansion(
        'teamcity.xlsx', 'PopulatedPlaces_National.txt',
        'ACSDP1Y2024.DP03-2026-01-31T021311.csv',
        'ACSDP1Y2024.DP05-2026-01-31T021036.csv'
    )
    print("\n### 基于全美人口 Top 50 区域自动筛选的扩军排名 ###")
    print(model.run_automated_ranking().to_string(index=False))