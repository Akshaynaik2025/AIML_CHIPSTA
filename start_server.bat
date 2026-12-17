@echo off
title CHIP-STA ML Timing Violation Analysis Server
echo =======================================================
echo   CHIP-STA // Timing Violation ML Analysis Engine
echo   Model: Random Forest (Accuracy: 98.8%%, ROC-AUC: 0.999)
echo =======================================================
echo.
cd /d "%~dp0"
echo Starting web server at http://localhost:5000 ...
python app.py
pause
