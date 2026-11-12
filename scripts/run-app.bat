@echo off
rem Build (first time only) and start the AIQ web app; the browser opens by itself.
cd /d "%~dp0.."
if not exist target\release\aiq.exe (
  echo Building AIQ (first run, takes a minute)...
  cargo build --release || exit /b 1
)
target\release\aiq.exe
