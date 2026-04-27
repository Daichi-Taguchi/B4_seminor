@echo off
chcp 65001 > nul
echo =========================================
echo  地方創生 データサイエンス 分析アプリ
echo =========================================
echo.

REM Python の確認
python --version > nul 2>&1
if %errorlevel% neq 0 (
    echo [エラー] Python が見つかりません。
    echo Python 3.10以上をインストールしてください。
    echo https://www.python.org/downloads/
    pause
    exit /b 1
)

REM 仮想環境の作成（初回のみ）
if not exist ".venv" (
    echo [1/3] 仮想環境を作成しています...
    python -m venv .venv
)

REM 仮想環境のアクティベート
call .venv\Scripts\activate.bat

REM パッケージのインストール
echo [2/3] 必要なパッケージをインストールしています...
pip install -q -r requirements.txt

REM データ生成
echo [3/3] データを準備しています...
python generate_data.py

REM アプリ起動
echo.
echo ブラウザが自動で開きます。開かない場合は http://localhost:8501 にアクセスしてください。
echo 終了するには Ctrl+C を押してください。
echo.
streamlit run app.py --server.port 8501 --server.headless false

pause
