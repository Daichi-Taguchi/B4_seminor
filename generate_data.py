"""
地方創生データサイエンス授業用 - データ生成スクリプト v2
20以上の変数を持つ模擬データを生成します。
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

PREFECTURES = ['A県', 'B県', 'C県', 'D県', 'E県', 'F県']
YEARS = list(range(2000, 2024))
N_YEAR = len(YEARS)

BASE_VITALITY = np.array([0.55, 0.28, 0.70, 0.20, 0.48, 0.38])
AGRI_DEPEND   = np.array([0.40, 0.75, 0.20, 0.80, 0.45, 0.60])
URBAN_PROX    = np.array([0.45, 0.22, 0.80, 0.15, 0.50, 0.30])

def generate_all():
    print("データを生成しています...")
    rng = np.random.default_rng(42)
    def n(scale=1.0): return rng.normal(0, scale)

    rows = []
    for pi, pref in enumerate(PREFECTURES):
        v  = BASE_VITALITY[pi]
        ag = AGRI_DEPEND[pi]
        ur = URBAN_PROX[pi]
        for yi, year in enumerate(YEARS):
            t = yi / (N_YEAR - 1)

            pop_index          = 100*(1-(0.005+(1-v)*0.012)*yi) + n(0.3)
            elderly_ratio      = 20 + (1-v)*15 + t*10 + n(0.8)
            fiscal_index       = 0.30 + v*0.55 + n(0.03)
            avg_income         = 280 + v*180 + ur*60 - t*10 + n(8)
            unemployment       = 3.5 + (1-v)*4.0 - ur*1.5 + n(0.4)
            farm_gdp_share     = 5 + ag*25 - t*3 + n(1.0)
            farm_elder_ratio   = 35 + (1-v)*20 + t*15 + n(2.0)
            doctors_per10k     = 15 + v*12 + ur*8 + n(1.5)
            welfare_cost_ratio = 18 + (1-v)*12 + max(0,elderly_ratio)*0.3 + n(1.0)
            highschool_rate    = 95 + v*4 + n(0.5)
            univ_advance_rate  = 40 + v*30 + ur*15 - ag*10 + n(2.0)
            road_density       = 0.5 + ur*1.2 + n(0.08)
            broadband_rate     = 60 + v*25 + ur*10 + t*8 + n(2.0)
            snow_days          = 10 + ag*50 + (1-ur)*20 + n(3.0)

            # 意外な相関①: 大学進学率が高いほど若者流出率も高い（進学で出る）
            young_outflow_rate = 4 + (1-v)*8 + (1-ur)*3 + n(0.5) + (univ_advance_rate-55)*0.10
            # 意外な相関②: ブロードバンドが高いほど近年は流出が減る
            young_outflow_rate -= max(0, broadband_rate-70)*0.05*t
            retail_sales       = 80 + v*40 - young_outflow_rate*1.8 + n(2.0)
            # 意外な相関③: 農業GDP比率が高く積雪もある地域ほど観光客が多い（景観）
            tourism_visitors   = 50 + v*80 + ag*40 - young_outflow_rate*0.5 + n(5)
            tourism_visitors  += (snow_days-40)*0.3 - ((snow_days-40)**2)*0.003
            # 意外な相関④: 福祉費比率が高い地域は観光客も多い（温泉・保養地）
            tourism_visitors  += (welfare_cost_ratio-25)*0.8

            rows.append({
                '都道府県': pref, '年': year,
                '人口指数':           round(max(60, pop_index), 2),
                '若者流出率':          round(max(1, min(20, young_outflow_rate)), 2),
                '高齢化率':            round(max(15, min(55, elderly_ratio)), 1),
                '財政力指数':          round(max(0.1, min(1.2, fiscal_index)), 3),
                '小売業売上指数':      round(max(40, retail_sales), 1),
                '平均所得_万円':       round(max(200, avg_income), 0),
                '完全失業率':          round(max(1.0, min(10, unemployment)), 2),
                '農業GDP比率':         round(max(1, min(40, farm_gdp_share)), 1),
                '農業従事者高齢化率':  round(max(20, min(80, farm_elder_ratio)), 1),
                '観光客数_万人':       round(max(5, tourism_visitors), 1),
                '医師数_10万人あたり': round(max(8, doctors_per10k), 1),
                '福祉費比率':          round(max(10, min(40, welfare_cost_ratio)), 1),
                '高校進学率':          round(max(88, min(100, highschool_rate)), 1),
                '大学進学率':          round(max(15, min(90, univ_advance_rate)), 1),
                '道路密度':            round(max(0.2, road_density), 3),
                'ブロードバンド普及率': round(max(30, min(100, broadband_rate)), 1),
                '年間積雪日数':        round(max(0, snow_days), 0),
            })

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "panel_data.csv", index=False, encoding='utf-8-sig')
    print(f"  ✓ panel_data.csv  ({len(df)}行 × {len(df.columns)}列)")

    numeric_cols = [c for c in df.columns if c not in ['都道府県', '年']]
    corr = df[numeric_cols].corr().round(4)
    corr.to_csv(DATA_DIR / "correlation_matrix.csv", encoding='utf-8-sig')
    print("  ✓ correlation_matrix.csv")

    meta = [
        {'変数名':'人口指数',           'カテゴリ':'人口',    '単位':'2000年=100',    '説明':'人口を2000年基準で指数化'},
        {'変数名':'若者流出率',          'カテゴリ':'人口',    '単位':'%',             '説明':'15〜29歳の転出超過率'},
        {'変数名':'高齢化率',            'カテゴリ':'人口',    '単位':'%',             '説明':'65歳以上の人口比率'},
        {'変数名':'財政力指数',          'カテゴリ':'経済',    '単位':'0〜1+',         '説明':'地方自治体の財政力（1以上が黒字基調）'},
        {'変数名':'小売業売上指数',      'カテゴリ':'経済',    '単位':'指数',           '説明':'地域内小売業の売上規模の相対指標'},
        {'変数名':'平均所得_万円',       'カテゴリ':'経済',    '単位':'万円/年',        '説明':'地域住民の平均年収'},
        {'変数名':'完全失業率',          'カテゴリ':'経済',    '単位':'%',             '説明':'労働力人口に占める完全失業者の割合'},
        {'変数名':'農業GDP比率',         'カテゴリ':'農業',    '単位':'%',             '説明':'地域GDPに占める農業の割合'},
        {'変数名':'農業従事者高齢化率',  'カテゴリ':'農業',    '単位':'%',             '説明':'農業従事者のうち70歳以上の割合'},
        {'変数名':'観光客数_万人',       'カテゴリ':'観光',    '単位':'万人/年',        '説明':'年間の観光入込客数'},
        {'変数名':'医師数_10万人あたり', 'カテゴリ':'医療',    '単位':'人/10万人',      '説明':'人口10万人あたりの医師数'},
        {'変数名':'福祉費比率',          'カテゴリ':'医療',    '単位':'%',             '説明':'地方財政に占める社会福祉費の割合'},
        {'変数名':'高校進学率',          'カテゴリ':'教育',    '単位':'%',             '説明':'中卒者の高校進学割合'},
        {'変数名':'大学進学率',          'カテゴリ':'教育',    '単位':'%',             '説明':'高卒者の大学・短大進学割合'},
        {'変数名':'道路密度',            'カテゴリ':'インフラ','単位':'km/km²',        '説明':'単位面積あたりの道路延長'},
        {'変数名':'ブロードバンド普及率','カテゴリ':'インフラ','単位':'%',             '説明':'世帯あたりのブロードバンド利用率'},
        {'変数名':'年間積雪日数',        'カテゴリ':'自然',    '単位':'日/年',          '説明':'1cm以上の積雪が観測された日数'},
    ]
    pd.DataFrame(meta).to_csv(DATA_DIR / "variable_meta.csv", index=False, encoding='utf-8-sig')
    print("  ✓ variable_meta.csv")
    print(f"\n変数数: {len(numeric_cols)}個 / データ完了")

if __name__ == "__main__":
    generate_all()
