# -*- coding: utf-8 -*-
"""
Vercel-совместимое Flask приложение
"""
from flask import Flask, render_template, request, jsonify, send_file
from text_summarizer import TextSummarizer
from ai_trainer import AITrainer
from ai_trainer_advanced import AdvancedAITrainer
import json
import os
import gzip
import pickle
from datetime import datetime

app = Flask(__name__)
summarizer = TextSummarizer()
ai_trainer = AITrainer()
advanced_ai_trainer = AdvancedAITrainer()

def cleanup_temp_files():
    """Очистка старых временных файлов"""
    try:
        if os.path.exists('temp'):
            for filename in os.listdir('temp'):
                if filename.endswith('.pkl.gz'):
                    file_path = os.path.join('temp', filename)
                    # Удаляем файлы старше 1 часа
                    if os.path.getmtime(file_path) < datetime.now().timestamp() - 3600:
                        os.remove(file_path)
    except Exception as e:
        print(f"Ошибка при очистке временных файлов: {e}")

# Очищаем старые временные файлы при запуске
cleanup_temp_files()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/summarize', methods=['POST'])
def summarize_text():
    try:
        data = request.get_json()
        text = data.get('text', '')
        ratio = float(data.get('ratio', 0.3))
        
        if not text.strip():
            return jsonify({'error': 'Текст не может быть пустым'}), 400
        
        # Создание сокращения
        summary = summarizer.summarize(text, ratio)
        
        # Получение статистики
        stats = summarizer.get_summary_stats(text, summary)
        
        # Извлечение ключевых слов
        keywords = summarizer.extract_keywords(text, 10)
        
        return jsonify({
            'summary': summary,
            'stats': stats,
            'keywords': keywords,
            'success': True
        })
    
    except Exception as e:
        return jsonify({'error': f'Ошибка при обработке: {str(e)}'}), 500

@app.route('/expand', methods=['POST'])
def expand_text():
    try:
        data = request.get_json()
        text = data.get('text', '')
        ratio = float(data.get('ratio', 2.0))
        
        if not text.strip():
            return jsonify({'error': 'Текст не может быть пустым'}), 400
        
        # Создание расширения
        expanded = summarizer.expand_text(text, ratio)
        
        # Получение статистики
        stats = summarizer.get_expansion_stats(text, expanded)
        
        # Извлечение ключевых слов
        keywords = summarizer.extract_keywords(text, 10)
        
        return jsonify({
            'expanded': expanded,
            'stats': stats,
            'keywords': keywords,
            'success': True
        })
    
    except Exception as e:
        return jsonify({'error': f'Ошибка при обработке: {str(e)}'}), 500

@app.route('/ask', methods=['POST'])
def ask_question():
    """Новый endpoint для ответов на вопросы"""
    try:
        data = request.get_json()
        question = data.get('question', '')
        text = data.get('text', '')
        
        if not question.strip() or not text.strip():
            return jsonify({'error': 'Вопрос и текст не могут быть пустыми'}), 400
        
        # Используем базовый AI trainer для ответов на вопросы
        answer = ai_trainer.answer_question(question, text)
        
        return jsonify({
            'answer': answer,
            'success': True
        })
    
    except Exception as e:
        return jsonify({'error': f'Ошибка при обработке: {str(e)}'}), 500

@app.route('/train', methods=['POST'])
def train_ai():
    """Обучение AI на предоставленных статьях"""
    try:
        data = request.get_json()
        articles = data.get('articles', [])
        
        if not articles:
            return jsonify({'error': 'Список статей не может быть пустым'}), 400
        
        # Обучаем AI
        model_id = advanced_ai_trainer.train_ai(articles)
        
        # Загружаем модели после обучения
        advanced_ai_trainer.load_models()
        
        return jsonify({
            'success': True,
            'model_id': model_id,
            'message': f'AI успешно обучен на {len(articles)} статьях. ID модели: {model_id}'
        })
    
    except Exception as e:
        return jsonify({'error': f'Ошибка при обучении ИИ: {str(e)}'}), 500

@app.route('/chat', methods=['POST'])
def chat_with_ai():
    """Чат с обученным AI"""
    try:
        data = request.get_json()
        message = data.get('message', '')
        model_id = data.get('model_id', '')
        
        if not message.strip():
            return jsonify({'error': 'Сообщение не может быть пустым'}), 400
        
        if not model_id:
            return jsonify({'error': 'ID модели не указан'}), 400
        
        # Получаем ответ от AI
        response = advanced_ai_trainer.chat_with_ai(message, model_id)
        
        return jsonify({
            'response': response,
            'success': True
        })
    
    except Exception as e:
        return jsonify({'error': f'Ошибка в чате: {str(e)}'}), 500

@app.route('/models', methods=['GET'])
def get_models():
    """Получение списка доступных моделей"""
    try:
        models = advanced_ai_trainer.get_models()
        return jsonify({
            'models': models,
            'success': True
        })
    
    except Exception as e:
        return jsonify({'error': f'Ошибка при получении моделей: {str(e)}'}), 500

# Для локальной разработки
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

# Для Vercel
app.debug = False
