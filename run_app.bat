@echo off
cd /d "%~dp0"
echo Installing packages...
python -m pip install -r requirements.txt
echo Starting Job Catfish Detector...
python -m streamlit run app.py
pause
