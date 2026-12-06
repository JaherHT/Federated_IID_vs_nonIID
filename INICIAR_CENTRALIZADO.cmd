@echo off
cd /d "%~dp0"
if defined FEDERATED_PYTHON (
  "%FEDERATED_PYTHON%" -m tools.aggregation_demo --architecture centralized %*
) else if exist "%USERPROFILE%\.venvs\fed-fmnist\Scripts\python.exe" (
  "%USERPROFILE%\.venvs\fed-fmnist\Scripts\python.exe" -m tools.aggregation_demo --architecture centralized %*
) else (
  python -m tools.aggregation_demo --architecture centralized %*
)
pause
