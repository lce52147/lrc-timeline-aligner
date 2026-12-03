@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHON=%~dp0.venv-asr\Scripts\python.exe"
if defined LRC_VENV_PYTHON if exist "%LRC_VENV_PYTHON%" if not exist "%LRC_VENV_PYTHON%\" set "PYTHON=%LRC_VENV_PYTHON%"
if not exist "%PYTHON%" (
  echo Python runtime not found: "%PYTHON%"
  echo Run setup.ps1 first.
  if not "%LRC_NO_PAUSE%"=="1" pause
  exit /b 2
)
echo Keep this window open. Closing it stops the review server.
set "CHECKLIST=%LRC_REVIEW_CHECKLIST%"
if not defined CHECKLIST if exist "%~dp0review_checklist.cfg" for /f "usebackq eol=# tokens=* delims=" %%L in ("%~dp0review_checklist.cfg") do if not defined CHECKLIST set "CFGL=%%L" & call :cfgline
set "CHECKLIST_DEFAULT="
if not defined CHECKLIST set "CHECKLIST_DEFAULT=1" & set "CHECKLIST=D:\Users\Administrator\Music\LRC tools checked references\DF_checklist.md"
set "CHECKLIST_FILE="
if exist "%CHECKLIST%" if not exist "%CHECKLIST%\" set "CHECKLIST_FILE=%CHECKLIST%"
rem A path the user named (LRC_REVIEW_CHECKLIST or review_checklist.cfg) is passed even when it is missing, so the server shows its missing-checklist banner; only the built-in default is skipped silently.
if not defined CHECKLIST_FILE if not defined CHECKLIST_DEFAULT set "CHECKLIST_FILE=%CHECKLIST%"
if "%~1"=="" (
  if defined CHECKLIST_FILE (
    echo Reviewing the songs the checklist marks as unreviewed or LOSS. Drag a folder or FLAC onto this file to review only those.
    "%PYTHON%" "%~dp0scripts\review_server.py" --report-dir "%~dp0outputs\reports" --checklist "%CHECKLIST_FILE%"
  ) else (
    echo Reviewing every aligned song. Drag a folder or FLAC onto this file to review only those.
    "%PYTHON%" "%~dp0scripts\review_server.py" --report-dir "%~dp0outputs\reports"
  )
) else (
  rem A dropped name with a percent-enclosed word arrives already expanded by cmd.exe: review-lrc.ps1 puts the original back.
  set "LRC_FROM_LAUNCHER=1"
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0review-lrc.ps1" %*
)
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" if not "%LRC_NO_PAUSE%"=="1" pause
exit /b %EXIT_CODE%
:cfgline
rem One line of review_checklist.cfg, already in CFGL (set in the loop: passing it as a call argument would expand its percent signs a second time). A UTF-8 BOM may sit in front of the first line (one character under chcp 65001): try the line as it is, then without its first character.
if defined CHECKLIST exit /b 0
set "CFGB=%CFGL:~1%"
if exist "%CFGL%" if not exist "%CFGL%\" set "CHECKLIST=%CFGL%" & exit /b 0
if not defined CFGB exit /b 0
if exist "%CFGB%" if not exist "%CFGB%\" set "CHECKLIST=%CFGB%" & exit /b 0
if "%CFGB:~0,1%"=="#" exit /b 0
set "CHECKLIST=%CFGL%"
exit /b 0
