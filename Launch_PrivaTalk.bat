@echo off
:: Force the script to run from its own folder
cd /d "%~dp0"
title Priva-Talk Neural Engine
color 0B

echo ========================================================
echo        PRIVA-TALK : SECURE OFFLINE INTELLIGENCE
echo ========================================================
echo.
echo [1/3] Booting Ollama in background...
start /min "Ollama Engine" cmd /c "ollama run llama3.2"

echo [2/3] Activating Python Environment...
:: Checking if venv exists
if not exist venv\Scripts\activate (
    color 0C
    echo ERROR: Could not find 'venv' folder! 
    echo Make sure this .bat file is inside the 'honors' folder.
    pause
    exit
)
call venv\Scripts\activate

echo [3/3] Launching Streamlit...
streamlit run app.py

echo.
echo [System] If the browser didn't open, look for errors above.
pause