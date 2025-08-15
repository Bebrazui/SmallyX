@echo off
echo Запуск SmallyX - Псевдо-ИИ для сокращения текста
echo ================================================

REM Попробуем разные команды Python
python example.py
if %errorlevel% neq 0 (
    echo Python не найден, попробуем py...
    py example.py
    if %errorlevel% neq 0 (
        echo py не найден, попробуем python3...
        python3 example.py
        if %errorlevel% neq 0 (
            echo Python3 не найден.
            echo Пожалуйста, установите Python и добавьте его в PATH
            pause
        )
    )
)

pause



