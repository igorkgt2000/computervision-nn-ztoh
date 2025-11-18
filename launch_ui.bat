@echo off
REM denne batch fil starter web UI'et med et dobbeltklik

echo =========================================
echo  BIG CATS AND STRIPES CLASSIFIER
echo =========================================
echo.

REM checker om python er installeret
python --version >nul 2>&1
if errorlevel 1 (
    echo Python ikke fundet
    echo Installer Python fra python.org
    pause
    exit /b 1
)

echo Python fundet
echo.

REM checker om model findes
if not exist "resultat\supersej_model.pth" (
    echo Model ikke fundet
    echo Træn først modellen ved at køre: python train.py
    echo.
    pause
    exit /b 1
)

echo Model fundet
echo.

REM starter appen
echo Starter web UI...
echo UI åbner snart i din browser på http://127.0.0.1:7860
echo.
echo Tryk Ctrl+C for at stoppe serveren
echo.

python app.py

pause
