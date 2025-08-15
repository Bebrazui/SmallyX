#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Тест совместимости с Vercel
Проверяет основные функции приложения
"""

import os
import sys
import json
from flask import Flask
from text_summarizer import TextSummarizer
from ai_trainer import AITrainer
from ai_trainer_advanced import AdvancedAITrainer

def test_imports():
    """Тест импорта всех модулей"""
    print("✅ Все модули успешно импортированы")
    return True

def test_text_summarizer():
    """Тест TextSummarizer"""
    try:
        summarizer = TextSummarizer()
        text = "Python — это популярный язык программирования. Он прост в изучении и мощный в использовании. Python используется в веб-разработке, анализе данных, машинном обучении и многих других областях."
        
        # Тест сокращения
        summary = summarizer.summarize(text, 0.5)
        assert len(summary) > 0, "Сокращение не работает"
        
        # Тест расширения
        expanded = summarizer.expand_text(text, 1.5)
        assert len(expanded) > len(text), "Расширение не работает"
        
        # Тест ключевых слов
        keywords = summarizer.extract_keywords(text, 5)
        assert len(keywords) > 0, "Извлечение ключевых слов не работает"
        
        print("✅ TextSummarizer работает корректно")
        return True
    except Exception as e:
        print(f"❌ Ошибка в TextSummarizer: {e}")
        return False

def test_ai_trainer():
    """Тест AITrainer"""
    try:
        trainer = AITrainer()
        
        # Тест создания базы знаний
        articles = [
            {
                'title': 'Python',
                'text': 'Python — это язык программирования высокого уровня.'
            }
        ]
        
        knowledge_base = trainer.build_knowledge_base(articles)
        assert 'articles' in knowledge_base, "Создание базы знаний не работает"
        
        print("✅ AITrainer работает корректно")
        return True
    except Exception as e:
        print(f"❌ Ошибка в AITrainer: {e}")
        return False

def test_advanced_ai_trainer():
    """Тест AdvancedAITrainer"""
    try:
        trainer = AdvancedAITrainer()
        
        # Тест создания модели
        articles = [
            {
                'title': 'Python',
                'text': 'Python — это популярный язык программирования высокого уровня.'
            }
        ]
        
        model_id = trainer.train_ai(articles)
        assert model_id, "Создание модели не работает"
        
        # Тест чата
        response = trainer.chat_with_ai("Что такое Python?", model_id)
        assert len(response) > 0, "Чат не работает"
        
        print("✅ AdvancedAITrainer работает корректно")
        return True
    except Exception as e:
        print(f"❌ Ошибка в AdvancedAITrainer: {e}")
        return False

def test_flask_app():
    """Тест Flask приложения"""
    try:
        from app import app
        
        # Тест создания приложения
        assert app is not None, "Flask приложение не создается"
        
        # Тест маршрутов
        with app.test_client() as client:
            # Тест главной страницы
            response = client.get('/')
            assert response.status_code == 200, "Главная страница не работает"
            
            # Тест API сокращения
            response = client.post('/summarize', 
                                 json={'text': 'Тестовый текст', 'ratio': 0.5})
            assert response.status_code == 200, "API сокращения не работает"
            
        print("✅ Flask приложение работает корректно")
        return True
    except Exception as e:
        print(f"❌ Ошибка в Flask приложении: {e}")
        return False

def test_vercel_compatibility():
    """Тест совместимости с Vercel"""
    try:
        # Проверяем наличие необходимых файлов
        required_files = [
            'requirements.txt',
            'vercel.json',
            'runtime.txt',
            'app.py'
        ]
        
        for file in required_files:
            assert os.path.exists(file), f"Файл {file} отсутствует"
        
        # Проверяем requirements.txt
        with open('requirements.txt', 'r') as f:
            requirements = f.read()
            assert 'Flask' in requirements, "Flask отсутствует в requirements.txt"
        
        # Проверяем vercel.json
        with open('vercel.json', 'r') as f:
            config = json.load(f)
            assert 'builds' in config, "Неверная структура vercel.json"
            assert 'routes' in config, "Неверная структура vercel.json"
        
        print("✅ Совместимость с Vercel подтверждена")
        return True
    except Exception as e:
        print(f"❌ Ошибка совместимости с Vercel: {e}")
        return False

def main():
    """Основная функция тестирования"""
    print("🚀 Запуск тестов совместимости с Vercel...")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_text_summarizer,
        test_ai_trainer,
        test_advanced_ai_trainer,
        test_flask_app,
        test_vercel_compatibility
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Критическая ошибка в тесте {test.__name__}: {e}")
    
    print("=" * 50)
    print(f"📊 Результаты: {passed}/{total} тестов пройдено")
    
    if passed == total:
        print("🎉 Все тесты пройдены! Проект готов к развертыванию на Vercel")
        return 0
    else:
        print("⚠️  Некоторые тесты не пройдены. Проверьте ошибки выше")
        return 1

if __name__ == '__main__':
    sys.exit(main())
