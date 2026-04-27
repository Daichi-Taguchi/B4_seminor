#!/bin/bash
echo "========================================="
echo " 地方創生 データサイエンス 分析アプリ"
echo "========================================="
echo ""

# Python確認
if ! command -v python3 &> /dev/null; then
    echo "[エラー] python3 が見つかりません。"
    echo "Pythonをインストールしてください: https://www.python.org/downloads/"
    exit 1
fi

PY_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "Python $PY_VER を使用します"

# 仮想環境作成（初回のみ）
if [ ! -d ".venv" ]; then
    echo "[1/3] 仮想環境を作成しています..."
    python3 -m venv .venv
fi

# アクティベート
source .venv/bin/activate

# パッケージインストール
echo "[2/3] 必要なパッケージをインストールしています..."
pip install -q -r requirements.txt

# フォントのインストール確認（Linux）
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    if ! fc-list | grep -i "noto" | grep -i "cjk" > /dev/null 2>&1; then
        echo "  日本語フォントをインストールしています..."
        sudo apt-get install -y fonts-noto-cjk > /dev/null 2>&1 && fc-cache -fv > /dev/null 2>&1
    fi
fi

# データ生成
echo "[3/3] データを準備しています..."
python generate_data.py

echo ""
echo "ブラウザが自動で開きます。開かない場合は http://localhost:8501 にアクセスしてください。"
echo "終了するには Ctrl+C を押してください。"
echo ""

streamlit run app.py --server.port 8501
