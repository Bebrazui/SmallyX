# -*- coding: utf-8 -*-
"""
Vercel Serverless Function Entry Point
"""
import sys
import os

# Добавляем корневую директорию в путь
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app

# Экспортируем приложение для Vercel
handler = app
