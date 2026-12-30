@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Wait about a minute the first time...
python\python.exe -W ignore engine\code\studio.py script.json out
if exist out\mix.wav (start "" out\mix.wav) else (echo FAILED: send me a photo of this window)
pause
