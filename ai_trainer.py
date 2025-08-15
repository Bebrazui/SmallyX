# -*- coding: utf-8 -*-
import re
import math
from collections import Counter, defaultdict
from typing import List, Dict, Tuple
import json
import pickle
import os

class AITrainer:
    """
    Модуль для обучения персонального ИИ на основе статей
    Использует классические алгоритмы NLP без глубокого обучения
    """
    
    def __init__(self):
        self.stop_words = {
            'и', 'в', 'во', 'не', 'что', 'он', 'на', 'я', 'с', 'со', 'как', 'а', 'то', 'все', 'она',
            'так', 'его', 'но', 'да', 'ты', 'к', 'у', 'же', 'вы', 'за', 'бы', 'по', 'только', 'ее',
            'мне', 'было', 'вот', 'от', 'меня', 'еще', 'нет', 'о', 'из', 'ему', 'теперь', 'когда',
            'даже', 'ну', 'вдруг', 'ли', 'если', 'уже', 'или', 'ни', 'быть', 'был', 'него', 'до',
            'вас', 'нибудь', 'опять', 'уж', 'вам', 'ведь', 'там', 'потом', 'себя', 'ничего', 'ей',
            'может', 'они', 'тут', 'где', 'есть', 'надо', 'ней', 'для', 'мы', 'тебя', 'их', 'чем',
            'была', 'сам', 'чтоб', 'без', 'будто', 'чего', 'раз', 'тоже', 'себе', 'под', 'будет',
            'ж', 'тогда', 'кто', 'этот', 'того', 'потому', 'этого', 'какой', 'совсем', 'ним', 'здесь',
            'этом', 'один', 'почти', 'мой', 'тем', 'чтобы', 'нее', 'сейчас', 'были', 'куда', 'зачем',
            'всех', 'никогда', 'можно', 'при', 'наконец', 'два', 'об', 'другой', 'хоть', 'после',
            'над', 'больше', 'тот', 'через', 'эти', 'нас', 'про', 'всего', 'них', 'какая', 'много',
            'разве', 'три', 'эту', 'моя', 'впрочем', 'хорошо', 'свою', 'этой', 'перед', 'иногда',
            'лучше', 'чуть', 'том', 'нельзя', 'такой', 'им', 'более', 'всегда', 'притом', 'будет',
            'очень', 'мы', 'вместо', 'оно', 'откуда', 'поэтому', 'все', 'которой', 'этих', 'кажется'
        }
        
        self.question_words = {
            'что', 'кто', 'где', 'когда', 'как', 'почему', 'зачем', 'сколько', 'какой', 'какая', 'какие',
            'чей', 'чья', 'чьи', 'откуда', 'куда', 'отчего', 'как', 'насколько', 'сколько', 'каков'
        }
        
        # Модели ИИ (в памяти)
        self.ai_models = {}
        
        # Загружаем сохраненные модели
        self.load_models()
    
    def preprocess_text(self, text: str) -> str:
        """Предобработка текста"""
        text = text.lower()
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s\.]', '', text)
        return text.strip()
    
    def tokenize(self, text: str) -> List[str]:
        """Токенизация текста"""
        return text.split()
    
    def remove_stop_words(self, tokens: List[str]) -> List[str]:
        """Удаление стоп-слов"""
        return [token for token in tokens if token not in self.stop_words]
    
    def extract_keywords(self, text: str, top_k: int = 20) -> List[str]:
        """Извлечение ключевых слов"""
        tokens = self.tokenize(text)
        tokens = self.remove_stop_words(tokens)
        word_freq = Counter(tokens)
        return [word for word, freq in word_freq.most_common(top_k)]
    
    def build_knowledge_base(self, articles: List[Dict]) -> Dict:
        """
        Строит базу знаний из статей
        
        Args:
            articles: Список статей с полями 'title' и 'text'
        
        Returns:
            База знаний с различными индексами
        """
        knowledge_base = {
            'articles': articles,
            'word_index': defaultdict(list),  # слово -> список статей
            'keyword_index': defaultdict(list),  # ключевое слово -> список статей
            'topic_index': defaultdict(list),  # тема -> список статей
            'global_keywords': [],
            'total_words': 0,
            'article_count': len(articles)
        }
        
        # Объединяем все тексты для глобального анализа
        all_text = ' '.join([article['text'] for article in articles])
        knowledge_base['global_keywords'] = self.extract_keywords(all_text, 50)
        knowledge_base['total_words'] = len(all_text.split())
        
        # Индексируем каждую статью
        for i, article in enumerate(articles):
            text = article['text']
            title = article['title']
            
            # Токенизация
            tokens = self.tokenize(text.lower())
            keywords = self.extract_keywords(text, 15)
            
            # Индекс по словам
            for word in set(tokens):
                if len(word) > 2 and word not in self.stop_words:
                    knowledge_base['word_index'][word].append(i)
            
            # Индекс по ключевым словам
            for keyword in keywords:
                knowledge_base['keyword_index'][keyword].append(i)
            
            # Определение темы по заголовку и ключевым словам
            title_tokens = self.tokenize(title.lower())
            title_keywords = [word for word in title_tokens if word in keywords]
            
            if title_keywords:
                main_topic = title_keywords[0]
                knowledge_base['topic_index'][main_topic].append(i)
        
        return knowledge_base
    
    def train_ai(self, articles: List[Dict]) -> str:
        """
        Обучает ИИ на основе статей
        
        Args:
            articles: Список статей
        
        Returns:
            ID обученной модели
        """
        if not articles:
            raise ValueError("Нет статей для обучения")
        
        # Создаем уникальный ID для модели
        model_id = f"ai_model_{len(self.ai_models) + 1}_{int(math.floor(len(articles) / 10))}"
        
        # Строим базу знаний
        knowledge_base = self.build_knowledge_base(articles)
        
        # Сохраняем модель
        self.ai_models[model_id] = knowledge_base
        
        # Сохраняем на диск
        self.save_models()
        
        return model_id
    
    def chat_with_ai(self, message: str, model_id: str) -> str:
        """
        Общение с обученным ИИ
        
        Args:
            message: Сообщение пользователя
            model_id: ID модели ИИ
        
        Returns:
            Ответ ИИ
        """
        if model_id not in self.ai_models:
            return "Модель ИИ не найдена. Пожалуйста, обучите ИИ заново."
        
        knowledge_base = self.ai_models[model_id]
        
        # Анализируем сообщение
        message_lower = message.lower()
        message_tokens = self.tokenize(message_lower)
        
        # Определяем тип запроса
        query_type = self._analyze_query_type(message_lower)
        
        # Ищем релевантные статьи
        relevant_articles = self._find_relevant_articles(message_tokens, knowledge_base, query_type)
        
        if not relevant_articles:
            return "Извините, у меня нет информации по этому вопросу. Попробуйте переформулировать вопрос или добавьте больше статей для обучения."
        
        # Формируем ответ
        response = self._generate_response(relevant_articles, message_lower, query_type, knowledge_base)
        
        return response
    
    def _analyze_query_type(self, message: str) -> str:
        """Анализ типа запроса"""
        tokens = self.tokenize(message)
        
        for word in tokens:
            if word in self.question_words:
                if word in ['что', 'кто']:
                    return 'definition'
                elif word in ['где', 'откуда', 'куда']:
                    return 'location'
                elif word in ['когда', 'сколько']:
                    return 'time'
                elif word in ['как', 'почему', 'зачем']:
                    return 'process'
                elif word in ['какой', 'какая', 'какие']:
                    return 'description'
        
        # Анализ по ключевым словам
        if any(word in message for word in ['расскажи', 'объясни', 'что такое']):
            return 'explanation'
        elif any(word in message for word in ['найди', 'поиск', 'где']):
            return 'search'
        
        return 'general'
    
    def _find_relevant_articles(self, message_tokens: List[str], knowledge_base: Dict, query_type: str) -> List[int]:
        """Поиск релевантных статей"""
        article_scores = defaultdict(float)
        
        for token in message_tokens:
            if len(token) > 2 and token not in self.stop_words:
                # Поиск по словам
                if token in knowledge_base['word_index']:
                    for article_idx in knowledge_base['word_index'][token]:
                        article_scores[article_idx] += 1.0
                
                # Поиск по ключевым словам (больший вес)
                if token in knowledge_base['keyword_index']:
                    for article_idx in knowledge_base['keyword_index'][token]:
                        article_scores[article_idx] += 2.0
                
                # Поиск по темам
                if token in knowledge_base['topic_index']:
                    for article_idx in knowledge_base['topic_index'][token]:
                        article_scores[article_idx] += 1.5
        
        # Выбираем топ-3 статьи
        sorted_articles = sorted(article_scores.items(), key=lambda x: x[1], reverse=True)
        return [idx for idx, score in sorted_articles[:3] if score > 0]
    
    def _generate_response(self, article_indices: List[int], message: str, query_type: str, knowledge_base: Dict) -> str:
        """Генерация ответа на основе найденных статей"""
        if not article_indices:
            return "Извините, не могу найти подходящую информацию."
        
        articles = knowledge_base['articles']
        relevant_articles = [articles[idx] for idx in article_indices]
        
        # Для определения - берем первое предложение первой статьи
        if query_type == 'definition':
            first_article = relevant_articles[0]
            sentences = first_article['text'].split('.')
            if sentences:
                return sentences[0].strip() + '.'
        
        # Для остальных типов - объединяем информацию
        response_parts = []
        
        for article in relevant_articles:
            title = article['title']
            text = article['text']
            
            # Находим предложения, содержащие ключевые слова из сообщения
            sentences = text.split('.')
            relevant_sentences = []
            
            for sentence in sentences:
                sentence_lower = sentence.lower()
                if any(word in sentence_lower for word in message.split() if len(word) > 2):
                    relevant_sentences.append(sentence.strip())
            
            if relevant_sentences:
                response_parts.append(f"📚 {title}: {' '.join(relevant_sentences[:2])}")
            else:
                # Если нет точных совпадений, берем начало статьи
                response_parts.append(f"📚 {title}: {sentences[0].strip()}")
        
        response = ' '.join(response_parts)
        
        # Ограничиваем длину ответа
        if len(response) > 500:
            response = response[:500] + "..."
        
        return response
    
    def get_model_info(self, model_id: str) -> Dict:
        """Получение информации о модели"""
        if model_id not in self.ai_models:
            return None
        
        knowledge_base = self.ai_models[model_id]
        
        return {
            'model_id': model_id,
            'article_count': knowledge_base['article_count'],
            'total_words': knowledge_base['total_words'],
            'top_keywords': knowledge_base['global_keywords'][:10],
            'topics': list(knowledge_base['topic_index'].keys())[:5]
        }
    
    def save_models(self):
        """Сохранение моделей на диск"""
        try:
            with open('ai_models.pkl', 'wb') as f:
                pickle.dump(self.ai_models, f)
        except Exception as e:
            print(f"Ошибка сохранения моделей: {e}")
    
    def load_models(self):
        """Загрузка моделей с диска"""
        try:
            if os.path.exists('ai_models.pkl'):
                with open('ai_models.pkl', 'rb') as f:
                    self.ai_models = pickle.load(f)
        except Exception as e:
            print(f"Ошибка загрузки моделей: {e}")
            self.ai_models = {}
    
    def delete_model(self, model_id: str) -> bool:
        """Удаление модели"""
        if model_id in self.ai_models:
            del self.ai_models[model_id]
            self.save_models()
            return True
        return False
    
    def list_models(self) -> List[Dict]:
        """Список всех моделей"""
        models_info = []
        for model_id in self.ai_models:
            info = self.get_model_info(model_id)
            if info:
                models_info.append(info)
        return models_info


