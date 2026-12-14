@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -r requirements.txt
if not exist "data\train_BRCpofr.csv" (
    echo.
    echo ERROR: Copy train_BRCpofr.csv into the data folder first.
    pause
    exit /b 1
)
python train_model.py
if errorlevel 1 (
    echo Model training failed. Read the error above.
    pause
    exit /b 1
)
streamlit run app.py
pause
