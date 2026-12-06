@echo off
cd /d "%~dp0"
if defined FEDERATED_PYTHON (
  "%FEDERATED_PYTHON%" -m dashboard.server
) else if exist "%USERPROFILE%\.venvs\fed-fmnist\Scripts\python.exe" (
  "%USERPROFILE%\.venvs\fed-fmnist\Scripts\python.exe" -m dashboard.server
) else (
  python -m dashboard.server
)
pause
