# 地方創生 データサイエンス分析アプリ

Streamlit で作成した、地方創生を題材にした授業用の分析アプリです。

## 概要

- 17 変数 × 6 地域 × 2000〜2023 年の模擬パネルデータを利用
- 相関探索、仮説検証、相関マップ表示に対応
- ブラウザから利用可能

## ローカル実行

### Windows

`start_windows.bat` をダブルクリックしてください。

### macOS / Linux

```bash
chmod +x start_mac_linux.sh
./start_mac_linux.sh
```

### 手動実行

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_data.py
streamlit run app.py --server.port 8501
```

## Streamlit Community Cloud で公開する

このリポジトリは Streamlit Community Cloud での公開を想定しています。

- Entrypoint: `app.py`
- Python dependencies: `requirements.txt`
- Linux packages: `packages.txt`

`packages.txt` には `fonts-noto-cjk` を入れてあり、日本語グラフが文字化けしにくいようにしています。

## ファイル構成

```text
app.py
generate_data.py
requirements.txt
packages.txt
start_windows.bat
start_mac_linux.sh
実行仕様書.md
data/
```
