"""
地方創生 データサイエンス 分析アプリ v2
仮説検証型 DS 思考フロー × 変数自由組み合わせ
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy import stats
from pathlib import Path
import itertools, warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="地方創生 DS分析アプリ", page_icon="🗾", layout="wide")

# ── フォント ─────────────────────────────────────────────────
@st.cache_resource
def setup_font():
    candidates = ['Noto Sans CJK JP','Noto Sans JP','IPAGothic','Yu Gothic','Meiryo',
                  'Hiragino Sans','Hiragino Kaku Gothic Pro','MS Gothic']
    available = {f.name for f in fm.fontManager.ttflist}
    for c in candidates:
        if c in available:
            matplotlib.rcParams['font.family'] = c
            return c
    for f in fm.fontManager.ttflist:
        if any(k in f.name for k in ['CJK','Gothic','Mincho','Noto']):
            matplotlib.rcParams['font.family'] = f.name
            return f.name
    return 'DejaVu Sans'

setup_font()
matplotlib.rcParams['axes.unicode_minus'] = False

# ── カラー・定数 ─────────────────────────────────────────────
PREF_COLORS = {'A県':'#2196F3','B県':'#E53935','C県':'#43A047',
               'D県':'#8E24AA','E県':'#FB8C00','F県':'#00ACC1'}
PREFS = list(PREF_COLORS.keys())
DATA_DIR = Path(__file__).parent / "data"

CAT_COLORS = {
    '人口':'#1565C0','経済':'#2E7D32','農業':'#F57F17',
    '観光':'#6A1B9A','医療':'#C62828','教育':'#00695C',
    'インフラ':'#4527A0','自然':'#37474F'
}

# 意外な組み合わせのヒント定義（手動キュレーション）
SURPRISING_HINTS = [
    {
        'vars': ['大学進学率', '若者流出率'],
        'r_expect': '正の相関（意外）',
        'story': '「教育水準が高い地域ほど若者が流出する」——進学で都市へ出てそのまま戻らない構造を示す可能性',
        'hypothesis': '大学進学率が高い地域では、若者が進学を機に都市部へ転出し、そのまま定住する傾向があるのではないか？',
        'difficulty': '★★☆',
    },
    {
        'vars': ['年間積雪日数', '平均所得_万円'],
        'r_expect': '負の相関（強い）',
        'story': '雪が多い地域ほど所得が低い——気候・地理的不利が経済力の差として表れているのか？',
        'hypothesis': '積雪が多い地域は農業・交通インフラの制約から経済活動が制限され、所得が低くなるのではないか？',
        'difficulty': '★★☆',
    },
    {
        'vars': ['農業GDP比率', '観光客数_万人'],
        'r_expect': '正の相関（意外）',
        'story': '農業が盛んな地域ほど観光客が多い——農業景観や農産物が観光資源になっている可能性',
        'hypothesis': '農業依存度が高い地域は自然・田園景観が豊かで、それが観光吸引力につながるのではないか？',
        'difficulty': '★★★',
    },
    {
        'vars': ['ブロードバンド普及率', '若者流出率'],
        'r_expect': '負の相関',
        'story': 'ブロードバンドが普及している地域ほど若者流出が少ない——テレワーク・リモートワークが地方定着を促す？',
        'hypothesis': 'デジタルインフラが整った地域では、地方にいながら都市並みの仕事ができるため若者が留まりやすい？',
        'difficulty': '★★★',
    },
    {
        'vars': ['福祉費比率', '観光客数_万人'],
        'r_expect': '正の相関（意外）',
        'story': '福祉費が高い地域ほど観光客が多い——高齢者向け施設（温泉・保養地）が観光にも貢献しているかも',
        'hypothesis': '社会福祉費が多い地域には温泉地・保養地が多く、それが観光客数の増加にもつながっているのでは？',
        'difficulty': '★★★',
    },
    {
        'vars': ['医師数_10万人あたり', '農業GDP比率'],
        'r_expect': '負の相関',
        'story': '農業依存度が高い地域ほど医師が少ない——医療過疎と農業過疎が重なる構造',
        'hypothesis': '農業依存度が高い農村地域は都市部より医師が集まりにくく、医療アクセスが制限されているのでは？',
        'difficulty': '★★☆',
    },
    {
        'vars': ['道路密度', '年間積雪日数'],
        'r_expect': '負の相関（意外）',
        'story': '雪が多い地域ほど道路が少ない——山間積雪地域はインフラ整備自体が困難という逆説',
        'hypothesis': '積雪・山間地形が多い地域は道路建設コストが高く、道路ネットワークが発達しにくいのではないか？',
        'difficulty': '★★☆',
    },
    {
        'vars': ['高齢化率', '農業従事者高齢化率', '若者流出率'],
        'r_expect': '3変数の連鎖',
        'story': '若者流出 → 高齢化 → 農業担い手不足 という連鎖を3変数で可視化できる',
        'hypothesis': '若者流出率が高い地域では全体の高齢化と農業従事者の高齢化が同時に進行するのではないか？',
        'difficulty': '★★★',
    },
]

# ── データ読み込み ───────────────────────────────────────────
@st.cache_data
def load_data():
    if not (DATA_DIR / "panel_data.csv").exists():
        import subprocess, sys
        subprocess.run([sys.executable, str(Path(__file__).parent/"generate_data.py")], check=True)
    df   = pd.read_csv(DATA_DIR/"panel_data.csv")
    corr = pd.read_csv(DATA_DIR/"correlation_matrix.csv", index_col=0)
    meta = pd.read_csv(DATA_DIR/"variable_meta.csv")
    return df, corr, meta

DF, CORR, META = load_data()
ALL_VARS = [c for c in DF.columns if c not in ['都道府県','年']]
VAR_META = {row['変数名']: row for _, row in META.iterrows()}

def get_cat(v):
    return VAR_META[v]['カテゴリ'] if v in VAR_META else '?'

def get_unit(v):
    return VAR_META[v]['単位'] if v in VAR_META else ''

# ── ユーティリティ ───────────────────────────────────────────
def badge(text, cat):
    c = CAT_COLORS.get(cat, '#555')
    return f'<span style="background:{c};color:white;padding:2px 10px;border-radius:12px;font-size:12px;font-weight:500">{cat}</span>'

def info_box(text, color="#e3f2fd", icon="📊"):
    st.markdown(f'<div style="background:{color};border-radius:8px;padding:12px 16px;'
                f'margin:6px 0;font-size:14px;line-height:1.7">{icon} {text}</div>',
                unsafe_allow_html=True)

def stat_row(items):
    cols = st.columns(len(items))
    for col,(label,val,sub,color) in zip(cols,items):
        col.markdown(
            f'<div style="background:#f5f5f5;border-radius:10px;padding:12px 14px;text-align:center">'
            f'<div style="font-size:11px;color:#777;margin-bottom:4px">{label}</div>'
            f'<div style="font-size:22px;font-weight:700;color:{color}">{val}</div>'
            f'<div style="font-size:11px;color:#999;margin-top:2px">{sub}</div>'
            f'</div>', unsafe_allow_html=True)

def r_strength(r):
    a = abs(r)
    if a > 0.8: s = "非常に強い"
    elif a > 0.6: s = "強い"
    elif a > 0.4: s = "中程度"
    elif a > 0.2: s = "弱い"
    else: s = "ほぼなし"
    d = "正の" if r > 0 else "負の"
    return f"{s}{d}相関"

def make_ax(h=5):
    fig,ax = plt.subplots(figsize=(10,h))
    ax.set_facecolor('#fafafa'); fig.patch.set_facecolor('#fff')
    return fig,ax


# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🗾 DS 思考フロー")
    st.markdown("---")

    MODE = st.radio("モードを選ぶ", [
        "🔍 ヒントから探索する",
        "🧪 自分で仮説を立てる",
        "📊 相関マップを見る",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("**対象地域**")
    sel_prefs = st.multiselect("地域", PREFS, default=PREFS)
    if not sel_prefs: sel_prefs = PREFS

    st.markdown("**対象期間**")
    yr_range = st.slider("年", 2000, 2023, (2000, 2023))


# ══════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════
st.markdown(
    '<h1 style="font-size:26px;font-weight:700;margin-bottom:2px">🗾 地方創生 データサイエンス 分析アプリ</h1>'
    '<p style="color:#666;font-size:13px;margin-top:0">'
    '17変数 × 6地域 × 24年のパネルデータ｜仮説検証型 DS 思考フロー</p>',
    unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# MODE A: ヒントから探索
# ══════════════════════════════════════════════════════════════
if MODE == "🔍 ヒントから探索する":

    st.markdown("### Step 1　気になるヒントを選ぶ")
    info_box("「えっ、この2つが関係あるの？」と思った組み合わせを選ぼう。選んだら仮説を立てて検証する。", "#e8f5e9", "💡")

    # ヒントカード一覧
    cols = st.columns(2)
    selected_hint = st.session_state.get('selected_hint', None)

    for i, hint in enumerate(SURPRISING_HINTS):
        col = cols[i % 2]
        vstr = ' × '.join(f"[{get_cat(v)}]{v}" for v in hint['vars'])
        is_3var = len(hint['vars']) == 3
        with col:
            clicked = st.button(
                f"**{hint['difficulty']}**　{hint['r_expect']}\n\n"
                f"{'×'.join(hint['vars'])}\n\n"
                f"_{hint['story']}_",
                key=f"hint_{i}",
                use_container_width=True,
            )
            if clicked:
                st.session_state['selected_hint'] = i

    hint_idx = st.session_state.get('selected_hint', None)
    if hint_idx is None:
        st.info("↑ ヒントをクリックすると分析が始まります")
        st.stop()

    hint = SURPRISING_HINTS[hint_idx]
    vars_in_hint = hint['vars']

    st.markdown("---")
    st.markdown(f"### Step 2　仮説を確認する")

    info_box(f"<b>選んだ組み合わせ：</b> {'　×　'.join(vars_in_hint)}", "#fff8e1", "🔬")
    st.markdown(f"**仮説の例：** _{hint['hypothesis']}_")
    user_hyp = st.text_area("あなた自身の仮説を書いてみよう（自由記述）", placeholder="〜だから〜になるのではないか？", height=80)

    st.markdown("---")
    st.markdown("### Step 3　データで検証する")

    df_f = DF[(DF['都道府県'].isin(sel_prefs)) & (DF['年'].between(*yr_range))]
    n_vars = len(vars_in_hint)

    if n_vars == 2:
        vx, vy = vars_in_hint[0], vars_in_hint[1]
        xv = df_f[vx].values; yv = df_f[vy].values
        mask = ~(np.isnan(xv)|np.isnan(yv))
        r, pval = stats.pearsonr(xv[mask], yv[mask])

        stat_row([
            ("相関係数 r", f"{r:+.3f}", r_strength(r), "#e53935" if abs(r)>0.6 else "#555"),
            ("p値", f"{pval:.4f}", "有意" if pval<0.05 else "非有意", "#43a047" if pval<0.05 else "#e53935"),
            ("データ点数", f"{mask.sum()}", "件", "#555"),
            ("期間", f"{yr_range[0]}〜{yr_range[1]}", f"{yr_range[1]-yr_range[0]+1}年", "#555"),
        ])

        fig, ax = make_ax(5.5)
        for p in sel_prefs:
            d = df_f[df_f['都道府県']==p]
            ax.scatter(d[vx], d[vy], color=PREF_COLORS[p], s=50 if p!='B県' else 80,
                       alpha=0.7, label=p, zorder=5 if p=='B県' else 2)
        if mask.sum() > 2:
            xc,yc = xv[mask], yv[mask]
            sl,ic,_,_,se = stats.linregress(xc,yc)
            xl = np.linspace(xc.min(),xc.max(),100)
            ax.plot(xl, sl*xl+ic, 'k--', lw=2, alpha=0.6)
            xm = xc.mean()
            ci = se*np.sqrt(1/len(xc)+(xl-xm)**2/np.sum((xc-xm)**2))
            ax.fill_between(xl, sl*xl+ic-1.96*ci, sl*xl+ic+1.96*ci, alpha=0.08, color='gray')
        ax.text(0.03,0.06, f'r = {r:+.3f}\np = {pval:.4f}',
                transform=ax.transAxes, fontsize=12, bbox=dict(boxstyle='round',facecolor='wheat',alpha=0.6))
        ax.set_xlabel(f"{vx}　（{get_unit(vx)}）", fontsize=12)
        ax.set_ylabel(f"{vy}　（{get_unit(vy)}）", fontsize=12)
        ax.set_title(f"散布図：{vx} × {vy}", fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.2)
        st.pyplot(fig); plt.close()

    else:
        # 3変数の場合：相関行列＋時系列3本並べ
        sub_corr = df_f[vars_in_hint].corr().round(3)
        st.markdown("**変数間の相関行列**")
        st.dataframe(sub_corr.style.background_gradient(cmap='RdBu_r', vmin=-1, vmax=1), use_container_width=True)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        fig.patch.set_facecolor('#fff')
        for ax, var in zip(axes, vars_in_hint):
            for p in sel_prefs:
                d = df_f[df_f['都道府県']==p].sort_values('年')
                lw = 2.5 if p=='B県' else 1.2
                ax.plot(d['年'], d[var], color=PREF_COLORS[p], lw=lw,
                        alpha=1.0 if p=='B県' else 0.5, label=p)
            ax.set_title(f"{var}\n（{get_unit(var)}）", fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.2)
            ax.tick_params(labelsize=9)
        axes[0].legend(fontsize=9, loc='best')
        fig.suptitle("3変数の時系列比較", fontsize=13, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.markdown("---")
    st.markdown("### Step 4　解釈・考察")
    info_box(f"<b>データが示していること：</b> {hint['story']}", "#fce4ec", "📊")
    info_box("<b>⚠️ 注意：相関 ≠ 因果</b>　相関があっても「Aが原因でBが起きた」とは言えません。"
             "第3の変数（交絡変数）や逆因果の可能性も考えましょう。", "#fff3e0", "⚠️")

    next_q = st.text_area("この結果を見て、次に検証したい問いは？", placeholder="例：〜も一緒に見ると何か分かるかも...", height=70)
    if next_q:
        info_box(f"いい問いです！「自分で仮説を立てる」モードに切り替えて検証してみよう。", "#e8f5e9", "🚀")


# ══════════════════════════════════════════════════════════════
# MODE B: 自分で仮説を立てる
# ══════════════════════════════════════════════════════════════
elif MODE == "🧪 自分で仮説を立てる":

    st.markdown("### DS思考フロー：仮説 → 変数選択 → 検証 → 解釈")

    # ── Step 1: 仮説 ─────────────────────────────────────────
    with st.expander("**Step 1　問いと仮説を立てる**", expanded=True):
        st.markdown("分析したい「問い」を自然言語で書いてみよう。")
        hypothesis = st.text_area("仮説を書く", placeholder="例：農業に依存している地域ほど財政が厳しく、医師も少ないのではないか？", height=90, key="hyp_b")

        st.markdown("**変数を最大3つ選ぼう**")
        st.markdown("*カテゴリが異なる変数を組み合わせると面白い発見があるかも*")

        # 変数セレクタ（カテゴリ表示付き）
        cat_groups = {}
        for v in ALL_VARS:
            c = get_cat(v)
            cat_groups.setdefault(c,[]).append(v)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**変数 X（横軸）**")
            cat_x = st.selectbox("カテゴリ X", list(cat_groups.keys()), key="cx")
            var_x = st.selectbox("変数 X", cat_groups[cat_x], key="vx")
            if var_x in VAR_META:
                st.caption(f"📝 {VAR_META[var_x]['説明']}")
        with col2:
            st.markdown("**変数 Y（縦軸）**")
            cat_y = st.selectbox("カテゴリ Y", list(cat_groups.keys()), key="cy")
            var_y = st.selectbox("変数 Y", cat_groups[cat_y], key="vy")
            if var_y in VAR_META:
                st.caption(f"📝 {VAR_META[var_y]['説明']}")
        with col3:
            st.markdown("**変数 Z（色・補助）**")
            use_z = st.checkbox("3変数目を追加する")
            if use_z:
                cat_z = st.selectbox("カテゴリ Z", list(cat_groups.keys()), key="cz")
                var_z = st.selectbox("変数 Z", cat_groups[cat_z], key="vz")
                if var_z in VAR_META:
                    st.caption(f"📝 {VAR_META[var_z]['説明']}")
            else:
                var_z = None

        # カテゴリが同じなら警告
        if get_cat(var_x) == get_cat(var_y):
            info_box("同じカテゴリの変数同士です。カテゴリをまたぐと意外な発見があるかも。", "#fff8e1", "💡")

    # ── Step 2: 予想 ─────────────────────────────────────────
    with st.expander("**Step 2　分析前に予想する**", expanded=True):
        col_pred1, col_pred2 = st.columns(2)
        with col_pred1:
            pred_dir = st.radio("予想する相関の向き", ["正の相関（両方増える）","負の相関（片方が増えると減る）","相関なし"], key="pred_dir")
        with col_pred2:
            pred_str = st.radio("予想する相関の強さ", ["強い（|r|>0.6）","中程度（0.3〜0.6）","弱い（<0.3）"], key="pred_str")
        pred_reason = st.text_input("そう予想した理由は？", placeholder="例：農業が盛んな地域は若者が少ないから…", key="pred_reason")

    # ── Step 3: 検証 ─────────────────────────────────────────
    with st.expander("**Step 3　データで検証する**", expanded=True):
        df_f = DF[(DF['都道府県'].isin(sel_prefs)) & (DF['年'].between(*yr_range))]

        chart_type = st.radio("グラフの種類", ["散布図","時系列（折れ線）","箱ひげ図"], horizontal=True, key="ct_b")

        xv = df_f[var_x].values
        yv = df_f[var_y].values
        mask = ~(np.isnan(xv)|np.isnan(yv))
        r, pval = stats.pearsonr(xv[mask], yv[mask])

        # 予想との一致チェック
        pred_r_correct = (pred_dir=="正の相関（両方増える）" and r>0) or \
                         (pred_dir=="負の相関（片方が増えると減る）" and r<0) or \
                         (pred_dir=="相関なし" and abs(r)<0.3)
        pred_s_correct = (pred_str=="強い（|r|>0.6）" and abs(r)>0.6) or \
                         (pred_str=="中程度（0.3〜0.6）" and 0.3<=abs(r)<=0.6) or \
                         (pred_str=="弱い（<0.3）" and abs(r)<0.3)

        stat_row([
            ("実際の相関係数 r", f"{r:+.3f}", r_strength(r), "#e53935" if abs(r)>0.5 else "#555"),
            ("p値", f"{pval:.4f}", "有意" if pval<0.05 else "非有意", "#43a047" if pval<0.05 else "#e53935"),
            ("方向の予想", "✅ 当たり" if pred_r_correct else "❌ 外れ", pred_dir[:5], "#43a047" if pred_r_correct else "#e53935"),
            ("強さの予想", "✅ 当たり" if pred_s_correct else "❌ 外れ", pred_str[:6], "#43a047" if pred_s_correct else "#e53935"),
        ])

        fig, ax = make_ax(5.5)

        if chart_type == "散布図":
            for p in sel_prefs:
                d = df_f[df_f['都道府県']==p]
                xp = d[var_x].values; yp = d[var_y].values
                sc = d[var_z].values if var_z else None
                if var_z:
                    sc_norm = (sc - sc.min())/(sc.max()-sc.min()+1e-9)
                    for xi,yi,si in zip(xp,yp,sc_norm):
                        ax.scatter(xi,yi,color=PREF_COLORS[p],s=30+si*80,alpha=0.7,
                                   zorder=3 if p=='B県' else 2)
                else:
                    ax.scatter(xp,yp,color=PREF_COLORS[p],s=60 if p=='B県' else 35,
                               alpha=0.7,label=p,zorder=5 if p=='B県' else 2)
            if mask.sum()>2:
                xc,yc = xv[mask],yv[mask]
                sl,ic,_,_,se = stats.linregress(xc,yc)
                xl = np.linspace(xc.min(),xc.max(),100)
                ax.plot(xl,sl*xl+ic,'k--',lw=1.8,alpha=0.6,label='回帰直線')
                xm = xc.mean()
                ci = se*np.sqrt(1/len(xc)+(xl-xm)**2/np.sum((xc-xm)**2))
                ax.fill_between(xl,sl*xl+ic-1.96*ci,sl*xl+ic+1.96*ci,alpha=0.08,color='gray')
            ax.text(0.03,0.06,f'r = {r:+.3f}\np = {pval:.4f}',
                    transform=ax.transAxes,fontsize=11,
                    bbox=dict(boxstyle='round',facecolor='wheat',alpha=0.6))
            ax.set_xlabel(f"{var_x}　（{get_unit(var_x)}）",fontsize=12)
            ax.set_ylabel(f"{var_y}　（{get_unit(var_y)}）",fontsize=12)
            ax.set_title(f"散布図：{var_x} × {var_y}" + (f"\n（点の大きさ：{var_z}）" if var_z else ""), fontsize=13,fontweight='bold')
            if not var_z: ax.legend(fontsize=10)

        elif chart_type == "時系列（折れ線）":
            fig, axes = plt.subplots(1, 2 if not var_z else 3, figsize=(14,4))
            fig.patch.set_facecolor('#fff')
            vars_to_plot = [var_x, var_y] + ([var_z] if var_z else [])
            for ax2, var in zip(axes, vars_to_plot):
                for p in sel_prefs:
                    d = df_f[df_f['都道府県']==p].sort_values('年')
                    ax2.plot(d['年'],d[var],color=PREF_COLORS[p],
                             lw=2.5 if p=='B県' else 1.2,
                             alpha=1.0 if p=='B県' else 0.5,label=p)
                ax2.set_title(f"{var}\n（{get_unit(var)}）",fontsize=11,fontweight='bold')
                ax2.grid(True,alpha=0.2); ax2.tick_params(labelsize=9)
            axes[0].legend(fontsize=9)
            plt.tight_layout()
            st.pyplot(fig); plt.close()
            fig = None

        else:  # 箱ひげ図
            box_data_x = [df_f[df_f['都道府県']==p][var_x].dropna().values for p in sel_prefs]
            box_data_y = [df_f[df_f['都道府県']==p][var_y].dropna().values for p in sel_prefs]
            fig2, (ax2a, ax2b) = plt.subplots(1,2,figsize=(12,5))
            fig2.patch.set_facecolor('#fff')
            for ax2, bdata, var in [(ax2a,box_data_x,var_x),(ax2b,box_data_y,var_y)]:
                bp = ax2.boxplot(bdata,labels=sel_prefs,patch_artist=True)
                for patch,p in zip(bp['boxes'],sel_prefs):
                    patch.set_facecolor(PREF_COLORS[p]); patch.set_alpha(0.7)
                ax2.set_title(f"{var}　の分布",fontsize=12,fontweight='bold')
                ax2.set_ylabel(get_unit(var),fontsize=11)
                ax2.grid(True,alpha=0.2,axis='y')
            plt.tight_layout()
            st.pyplot(fig2); plt.close()
            fig = None

        if fig:
            ax.grid(True, alpha=0.2)
            st.pyplot(fig); plt.close()

    # ── Step 4: 解釈 ─────────────────────────────────────────
    with st.expander("**Step 4　解釈と次の問いへ**", expanded=True):
        info_box("<b>⚠️ 相関 ≠ 因果</b>　必ず「なぜ？」を問いましょう。考えられる理由は3つあります：<br>"
                 "① A → B（AがBの原因）<br>"
                 "② B → A（逆因果）<br>"
                 "③ C → A,B（第3の変数Cが両方に影響）", "#fff3e0", "⚠️")

        c1,c2 = st.columns(2)
        with c1:
            st.text_area("考えられる説明（因果の方向）", height=100, key="interp_b",
                         placeholder="例：農業依存度が高い→若者の就職先が少ない→流出→所得低下...")
        with c2:
            st.text_area("交絡変数として考えられるもの", height=100, key="confound_b",
                         placeholder="例：地理的条件（積雪・山間部）が農業・所得・人口すべてに影響？")

        st.markdown("**次に検証したい変数（追加で調べると面白そうなもの）**")
        next_var = st.multiselect("変数を選ぶ", ALL_VARS, key="next_var_b")
        if next_var:
            sub_corr = df_f[[var_x,var_y]+next_var].corr().round(3)
            st.markdown("**選んだ変数を含めた相関行列**")
            st.dataframe(sub_corr.style.background_gradient(cmap='RdBu_r',vmin=-1,vmax=1), use_container_width=True)


# ══════════════════════════════════════════════════════════════
# MODE C: 相関マップ
# ══════════════════════════════════════════════════════════════
else:
    st.markdown("### 全変数の相関マップ")
    info_box("色が濃いほど相関が強い。青=正の相関、赤=負の相関。気になるマスをクリックしたら「自分で仮説を立てる」モードで深堀りしよう。", "#e3f2fd", "📊")

    df_f = DF[(DF['都道府県'].isin(sel_prefs)) & (DF['年'].between(*yr_range))]
    corr_live = df_f[ALL_VARS].corr().round(3)

    # ヒートマップ
    fig, ax = plt.subplots(figsize=(13, 11))
    fig.patch.set_facecolor('#fff')
    import matplotlib.colors as mcolors
    cmap = plt.get_cmap('RdBu_r')
    im = ax.imshow(corr_live.values, cmap=cmap, vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(len(ALL_VARS))); ax.set_yticks(range(len(ALL_VARS)))
    ax.set_xticklabels(ALL_VARS, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(ALL_VARS, fontsize=10)
    for i in range(len(ALL_VARS)):
        for j in range(len(ALL_VARS)):
            v = corr_live.values[i,j]
            color = 'white' if abs(v) > 0.5 else 'black'
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8, color=color)
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("全変数 相関行列ヒートマップ", fontsize=14, fontweight='bold', pad=12)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.markdown("---")
    st.markdown("### 🌟 意外度の高い組み合わせ TOP10")
    info_box("カテゴリが異なるのに強い相関がある「意外な組み合わせ」を自動抽出しました。", "#e8f5e9", "💡")

    # クロスカテゴリの強相関ペアを抽出
    cat_of = {v: get_cat(v) for v in ALL_VARS}
    surprise_pairs = []
    for i in range(len(ALL_VARS)):
        for j in range(i+1, len(ALL_VARS)):
            va, vb = ALL_VARS[i], ALL_VARS[j]
            r = corr_live.iloc[i,j]
            if cat_of[va] != cat_of[vb] and abs(r) > 0.4:
                # 意外度 = |r| × カテゴリ距離（遠いほど高スコア）
                surprise_pairs.append({'変数A': va, 'カテゴリA': cat_of[va],
                                        '変数B': vb, 'カテゴリB': cat_of[vb],
                                        '相関係数 r': r, '|r|': abs(r),
                                        '強さ': r_strength(r)})
    sp_df = pd.DataFrame(surprise_pairs).sort_values('|r|', ascending=False).head(10)

    if not sp_df.empty:
        disp = sp_df[['変数A','カテゴリA','変数B','カテゴリB','相関係数 r','強さ']].reset_index(drop=True)
        disp.index += 1
        st.dataframe(
            disp.style.background_gradient(subset=['相関係数 r'], cmap='RdBu_r', vmin=-1, vmax=1),
            use_container_width=True
        )
        st.markdown("**👉 気になった行の変数ペアを「自分で仮説を立てる」モードで検証しよう！**")

    st.markdown("---")
    st.markdown("### 変数の詳細")
    st.dataframe(META.set_index('変数名'), use_container_width=True)
