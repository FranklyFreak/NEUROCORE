@echo off
call .venv\Scripts\activate
python -m neurocore
if errorlevel 1 pause
