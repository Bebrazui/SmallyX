@echo off
echo Запуск SmallyX Web Application
echo ==============================

REM Установка зависимостей
echo Устанавливаем зависимости...
pip install -r requirements.txt

REM Запуск веб-приложения
echo Запускаем веб-сервер...
python app.py

pause



