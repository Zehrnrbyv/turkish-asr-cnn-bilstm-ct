@echo off
chcp 65001 >nul
setlocal
if "%~1"=="" (
  echo Kullanim: tahmin_et.bat ses_dosyasi.wav
  echo Ornek   : tahmin_et.bat data\raw\spk03\spk03_clean_near_normal_S01.wav
  pause
  exit /b 1
)
set "SES=%~f1"
cd /d "%~dp0src"
python predict.py --checkpoint "%~dp0results\checkpoints\best_final.pt" --ck2 "%~dp0results\cv_ft\best.pt" --file "%SES%" --decoder beam --beam-width 20 --lm-order 6 --alpha 0.5 --beta 1.5 --lm-manifest "%~dp0data\processed\manifest_all.csv"
pause
