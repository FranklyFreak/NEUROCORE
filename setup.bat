@echo off
py -3 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[embeddings]"
echo.
echo.
echo Установка завершена. Сначала запустите check.bat, затем run.bat.
pause
