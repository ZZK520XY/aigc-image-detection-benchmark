@echo off
chcp 65001 >nul
cd /d "D:\Users\zzk13\Documents\Default Project\aigc-detect"
echo Starting AIGC detection UI ...
echo Opening browser at http://127.0.0.1:7860 (may take 30-60 seconds on first load)
start "" cmd /c "timeout /t 40 >nul & start http://127.0.0.1:7860"
venv\Scripts\python.exe app.py
pause
