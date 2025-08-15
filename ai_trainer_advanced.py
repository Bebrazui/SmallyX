# -*- coding: utf-8 -*-
import re
import math
import random
import gzip
import pickle
import json
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional, Set, Union
import os
from datetime import datetime

class AdvancedAITrainer:
    """
    Продвинутый модуль для обучения ИИ с естественным общением
    Включает контекст, разговорные фразы, персонализацию и умные ответы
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
        
        # Разговорные фразы и шаблоны
        self.conversation_patterns = {
            'greetings': [
                'Привет! 👋', 'Здравствуйте! 😊', 'Добрый день! 🌟', 'Приветствую! ✨',
                'Рад вас видеть! 🎉', 'Привет, как дела? 😄'
            ],
            'farewells': [
                'До свидания! 👋', 'Удачи! 🍀', 'Всего доброго! ✨', 'До встречи! 👋',
                'Буду рад помочь снова! 😊', 'Хорошего дня! 🌟'
            ],
            'thinking': [
                'Хмм, давайте подумаем... 🤔', 'Интересный вопрос! 💭', 'Сейчас разберусь... 🧠',
                'Позвольте мне поискать информацию... 🔍', 'Анализирую... 📊'
            ],
            'clarification': [
                'Можете уточнить? 🤔', 'Не совсем понял, что вы имеете в виду? 🤷‍♂️',
                'Расскажите подробнее? 📝', 'Имеете в виду...? 💭'
            ],
            'not_found': [
                'К сожалению, у меня нет информации об этом 😕',
                'Извините, но я не нашел данных по вашему вопросу 🤷‍♂️',
                'Это выходит за рамки моих знаний 📚',
                'Попробуйте переформулировать вопрос или добавьте больше статей 📖'
            ],
            'success': [
                'Отлично! Вот что я нашел: 🎯', 'Вот информация по вашему вопросу: 📋',
                'Нашел несколько интересных фактов: 🔍', 'Вот что удалось выяснить: 💡'
            ]
        }
        
        # Стили общения
        self.conversation_styles = {
            'friendly': {
                'greeting': 'Привет! 👋 Как дела? Чем могу помочь?',
                'tone': 'дружелюбный',
                'emoji': True,
                'formality': 'casual'
            },
            'professional': {
                'greeting': 'Здравствуйте! Готов помочь вам с вопросами.',
                'tone': 'профессиональный',
                'emoji': False,
                'formality': 'formal'
            },
            'enthusiastic': {
                'greeting': 'Привет! 🎉 Очень рад помочь! Что вас интересует?',
                'tone': 'энтузиастичный',
                'emoji': True,
                'formality': 'casual'
            }
        }
        
        # Модели ИИ (в памяти)
        self.ai_models = {}
        
        # Контекст беседы для каждой модели
        self.conversation_contexts = {}
        
        # Глобальная память для всех моделей
        
        # Механизм дообучения
        self.continuous_learning = {
            'enabled': True,
            'learning_rate': 0.1,
            'max_context_length': 1000,
            'adaptation_threshold': 0.7
        }
        
        # Улучшенные шаблоны для развернутых ответов
        self.extended_response_templates = {
            'detailed_explanation': {
                'structure': ['introduction', 'main_content', 'examples', 'conclusion', 'suggestions'],
                'headers': ['📖 Введение', '🔍 Основная информация', '💡 Примеры', '📝 Заключение', '🚀 Рекомендации'],
                'connectors': ['Кроме того,', 'Более того,', 'Важно отметить,', 'Стоит добавить,', 'Интересно, что']
            },
            'comparison': {
                'structure': ['overview', 'similarities', 'differences', 'conclusion'],
                'headers': ['📋 Обзор', '✅ Сходства', '❌ Различия', '📊 Вывод'],
                'connectors': ['С одной стороны,', 'С другой стороны,', 'В отличие от,', 'Аналогично,', 'Однако,']
            },
            'tutorial': {
                'structure': ['prerequisites', 'steps', 'tips', 'examples'],
                'headers': ['📚 Что нужно знать', '🔧 Пошаговое руководство', '💡 Полезные советы', '📖 Примеры'],
                'connectors': ['Сначала,', 'Затем,', 'После этого,', 'Наконец,', 'Важно помнить,']
            }
        }
        self.global_memory = {
            'frequent_topics': Counter(),
            'user_preferences': {},
            'conversation_patterns': Counter(),
            'knowledge_gaps': set(),
            'last_updated': datetime.now().isoformat()
        }
        
        # Загружаем сохраненные модели
        self.load_models()

        # Спец-триггеры (фразы) для особой обработки
        self.special_triggers = [
            {'name': 'what_is', 'regex': r'^\s*что\s+такое\s+(.+)$', 'type': 'definition_exact'},
            {'name': 'how_to', 'regex': r'^\s*как\s+(сделать|написать|создать|настроить|установить)\b(.+)?$', 'type': 'how_to'},
            {'name': 'how_it_works', 'regex': r'^\s*как\s+работает\b(.+)?$', 'type': 'how_it_works'},
            {'name': 'why', 'regex': r'^\s*почему\b(.+)?$', 'type': 'why'},
            {'name': 'what_for', 'regex': r'^\s*(зачем|для\s+чего)\b(.+)?$', 'type': 'purpose'},
            {'name': 'pros', 'regex': r'^\s*(плюсы|преимущества)\b(.+)?$', 'type': 'pros'},
            {'name': 'cons', 'regex': r'^\s*(минусы|недостатки)\b(.+)?$', 'type': 'cons'},
            {'name': 'difference', 'regex': r'^\s*(чем\s+отличается|разница\s+между)\b(.+)?$', 'type': 'difference'},
            {'name': 'types', 'regex': r'^\s*(виды|типы|классификация)\b(.+)?$', 'type': 'types'},
            {'name': 'example', 'regex': r'^\s*(пример|пример\s+кода)\b(.+)?$', 'type': 'example'},
            {'name': 'history', 'regex': r'^\s*(кто\s+придумал|когда\s+появил[ась|ся]|история)\b(.+)?$', 'type': 'history'},
            {'name': 'when_use', 'regex': r'^\s*(когда\s+использовать|в\s+каких\s+случаях)\b(.+)?$', 'type': 'when_use'},
            {'name': 'performance', 'regex': r'^\s*(производительность|скорость)\b(.+)?$', 'type': 'performance'},
            {'name': 'security', 'regex': r'^\s*(безопасность|насколько\s+безопасно)\b(.+)?$', 'type': 'security'},
            {'name': 'installation', 'regex': r'^\s*как\s+установить\b(.+)?$', 'type': 'installation'},
            {'name': 'steps', 'regex': r'^\s*(шаги|пошагово|инструкция)\b(.+)?$', 'type': 'steps'}
        ]
    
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
    
    def compress_article(self, article: Dict) -> Dict:
        """Сжатие статьи для экономии памяти"""
        compressed = {
            'title': article['title'],
            'compressed_text': gzip.compress(article['text'].encode('utf-8')),
            'keywords': self.extract_keywords(article['text'], 15),
            'word_count': len(article['text'].split()),
            'compressed_size': 0
        }
        compressed['compressed_size'] = len(compressed['compressed_text'])
        return compressed
    
    def decompress_article(self, compressed_article: Dict) -> str:
        """Распаковка сжатой статьи"""
        return gzip.decompress(compressed_article['compressed_text']).decode('utf-8')
    
    def build_knowledge_base(self, articles: List[Dict]) -> Dict:
        """Строит базу знаний из статей с сжатием"""
        knowledge_base = {
            'compressed_articles': [],
            'word_index': defaultdict(list),
            'keyword_index': defaultdict(list),
            'topic_index': defaultdict(list),
            'semantic_index': defaultdict(list),  # Семантический индекс
            'global_keywords': [],
            'total_words': 0,
            'article_count': len(articles),
            'created_at': datetime.now().isoformat(),
            'compression_stats': {
                'original_size': 0,
                'compressed_size': 0,
                'compression_ratio': 0.0
            }
        }
        
        original_size = 0
        compressed_size = 0
        
        # Сжимаем и индексируем каждую статью
        for i, article in enumerate(articles):
            original_size += len(article['text'].encode('utf-8'))
            
            # Сжимаем статью
            compressed_article = self.compress_article(article)
            knowledge_base['compressed_articles'].append(compressed_article)
            compressed_size += compressed_article['compressed_size']
            
            # Распаковываем для индексации
            text = self.decompress_article(compressed_article)
            tokens = self.tokenize(text.lower())
            keywords = compressed_article['keywords']
            
            # Индекс по словам
            for word in set(tokens):
                if len(word) > 2 and word not in self.stop_words:
                    knowledge_base['word_index'][word].append(i)
            
            # Индекс по ключевым словам
            for keyword in keywords:
                knowledge_base['keyword_index'][keyword].append(i)
            
            # Определение темы
            title_tokens = self.tokenize(article['title'].lower())
            title_keywords = [word for word in title_tokens if word in keywords]
            
            if title_keywords:
                main_topic = title_keywords[0]
                knowledge_base['topic_index'][main_topic].append(i)
            
            # Семантический индекс (по контексту)
            for keyword in keywords:
                knowledge_base['semantic_index'][keyword].append(i)
        
        # Вычисляем статистику сжатия
        knowledge_base['compression_stats'] = {
            'original_size': original_size,
            'compressed_size': compressed_size,
            'compression_ratio': compressed_size / original_size if original_size > 0 else 0
        }
        
        # Глобальные ключевые слова из всех статей
        all_text = ' '.join([self.decompress_article(comp_art) for comp_art in knowledge_base['compressed_articles']])
        knowledge_base['global_keywords'] = self.extract_keywords(all_text, 50)
        knowledge_base['total_words'] = len(all_text.split())
        
        return knowledge_base
    
    def train_ai(self, articles: List[Dict], style: str = 'friendly') -> str:
        """УЛУЧШЕННОЕ обучение ИИ с умной обработкой статей"""
        if not articles:
            raise ValueError("Нет статей для обучения")
        
        model_id = f"ai_model_{len(self.ai_models) + 1}_{int(math.floor(len(articles) / 10))}"
        
        # Улучшенное создание базы знаний
        knowledge_base = self._build_enhanced_knowledge_base(articles)
        knowledge_base['conversation_style'] = style
        
        # Сохраняем модель с правильной структурой
        model_data = {
            'knowledge_base': knowledge_base,
            'article_count': len(articles),
            'global_keywords': knowledge_base.get('global_keywords', []),
            'conversation_style': style
        }
        
        self.ai_models[model_id] = model_data
        
        # Инициализируем улучшенный контекст беседы
        self.conversation_contexts[model_id] = {
            'messages': [],
            'topics_discussed': set(),
            'conversation_start': datetime.now().isoformat(),
            'message_count': 0,
            'user_interests': Counter(),
            'conversation_flow': [],
            'learning_progress': {
                'articles_processed': len(articles),
                'keywords_extracted': len(knowledge_base.get('global_keywords', [])),
                'topics_identified': len(knowledge_base.get('topic_index', {}))
            }
        }
        
        self.save_models()
        
        # Генерируем улучшенный отчет
        report = self._generate_training_report(model_id, knowledge_base)
        return f"{model_id}\n\n{report}"

    def _build_enhanced_knowledge_base(self, articles: List[Dict]) -> Dict:
        """Улучшенное создание базы знаний"""
        knowledge_base = {
            'articles': articles,
            'compressed_articles': [],
            'global_keywords': [],
            'topic_index': {},
            'article_count': len(articles),
            'total_words': 0,
            'created_at': datetime.now().isoformat(),
            'compression_stats': {},
            'quality_metrics': {}
        }
        
        # Улучшенная обработка каждой статьи
        for i, article in enumerate(articles):
            article_text = article.get('text', '')
            article_title = article.get('title', f"Статья {i+1}")
            
            # Улучшенное сжатие статьи
            compressed_article = self._compress_article_advanced(article_text, article_title)
            knowledge_base['compressed_articles'].append(compressed_article)
            
            # Улучшенное извлечение ключевых слов
            enhanced_keywords = self._extract_enhanced_keywords(article_text, compressed_article['keywords'])
            knowledge_base['global_keywords'].extend(enhanced_keywords)
            
            # Улучшенная индексация по темам
            self._index_article_topics(knowledge_base['topic_index'], enhanced_keywords, i)
            
            # Подсчитываем общее количество слов
            knowledge_base['total_words'] += len(article_text.split())
        
        # Улучшенная обработка ключевых слов
        knowledge_base['global_keywords'] = self._process_global_keywords(knowledge_base['global_keywords'])
        
        # Вычисляем улучшенную статистику
        stats = self._calculate_enhanced_stats(articles, knowledge_base['compressed_articles'])
        knowledge_base['compression_stats'] = stats['compression']
        knowledge_base['quality_metrics'] = stats['quality']
        
        # СОЗДАЕМ ИНДЕКСЫ для поиска
        knowledge_base['word_index'] = self._build_word_index(knowledge_base['compressed_articles'])
        knowledge_base['keyword_index'] = self._build_keyword_index(knowledge_base['compressed_articles'])
        knowledge_base['semantic_index'] = self._build_semantic_index(knowledge_base['compressed_articles'])
        
        print(f"🔍 DEBUG: Созданы индексы - word_index: {len(knowledge_base['word_index'])}, keyword_index: {len(knowledge_base['keyword_index'])}")
        
        return knowledge_base

    def _compress_article_advanced(self, article: str, title: str) -> Dict:
        """Улучшенное сжатие статьи"""
        # Базовое сжатие
        article_dict = {'title': title, 'text': article}
        compressed = self.compress_article(article_dict)
        
        # Дополнительная обработка
        compressed['quality_score'] = self._calculate_article_quality(article)
        compressed['main_topics'] = self._identify_main_topics(article)
        compressed['complexity_level'] = self._assess_complexity(article)
        
        return compressed

    def _extract_enhanced_keywords(self, article: str, base_keywords: List[str]) -> List[str]:
        """Улучшенное извлечение ключевых слов"""
        enhanced_keywords = base_keywords.copy()
        
        # Добавляем технические термины
        tech_terms = self._extract_technical_terms(article)
        enhanced_keywords.extend(tech_terms)
        
        # Добавляем концептуальные слова
        concept_terms = self._extract_concept_terms(article)
        enhanced_keywords.extend(concept_terms)
        
        return enhanced_keywords

    def _extract_technical_terms(self, article: str) -> List[str]:
        """Извлечение технических терминов"""
        tech_patterns = [
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',  # CamelCase термины
            r'\b[A-Z]{2,}\b',  # Аббревиатуры
            r'\b\w+\.\w+\b',  # Точки в терминах
            r'\b\w+-\w+\b'  # Дефисы в терминах
        ]
        
        tech_terms = []
        for pattern in tech_patterns:
            matches = re.findall(pattern, article)
            tech_terms.extend([term.lower() for term in matches if len(term) > 2])
        
        return list(set(tech_terms))

    def _extract_concept_terms(self, article: str) -> List[str]:
        """Извлечение концептуальных слов"""
        concept_keywords = [
            'система', 'технология', 'метод', 'подход', 'решение', 'архитектура',
            'платформа', 'фреймворк', 'библиотека', 'алгоритм', 'протокол',
            'стандарт', 'интерфейс', 'модуль', 'компонент', 'функция'
        ]
        
        found_concepts = []
        article_lower = article.lower()
        for concept in concept_keywords:
            if concept in article_lower:
                found_concepts.append(concept)
        
        return found_concepts

    def _index_article_topics(self, topic_index: Dict, keywords: List[str], article_id: int):
        """Улучшенная индексация по темам"""
        for keyword in keywords:
            if keyword not in topic_index:
                topic_index[keyword] = []
            if article_id not in topic_index[keyword]:
                topic_index[keyword].append(article_id)

    def _process_global_keywords(self, keywords: List[str]) -> List[str]:
        """Улучшенная обработка глобальных ключевых слов"""
        # Подсчитываем частоту
        keyword_freq = Counter(keywords)
        
        # Фильтруем по частоте и длине
        filtered_keywords = []
        for word, freq in keyword_freq.most_common(100):
            if freq >= 1 and len(word) > 2 and word not in self.stop_words:
                filtered_keywords.append(word)
        
        return filtered_keywords[:50]

    def _calculate_enhanced_stats(self, articles: List[Dict], compressed_articles: List[Dict]) -> Dict:
        """Вычисление улучшенной статистики"""
        total_original_size = sum(len(article.get('text', '')) for article in articles)
        total_compressed_size = sum(len(str(comp)) for comp in compressed_articles)
        compression_ratio = total_compressed_size / total_original_size if total_original_size > 0 else 0
        
        # Качественные метрики
        avg_quality = sum(comp.get('quality_score', 0) for comp in compressed_articles) / len(compressed_articles) if compressed_articles else 0
        total_keywords = sum(len(comp.get('keywords', [])) for comp in compressed_articles)
        
        return {
            'compression': {
                'original_size': total_original_size,
                'compressed_size': total_compressed_size,
                'compression_ratio': compression_ratio,
                'space_saved': total_original_size - total_compressed_size
            },
            'quality': {
                'average_quality_score': avg_quality,
                'total_keywords_extracted': total_keywords,
                'articles_processed': len(articles)
            }
        }

    def _calculate_article_quality(self, article: str) -> float:
        """Оценка качества статьи"""
        score = 0.0
        
        # Длина статьи
        if 100 <= len(article) <= 5000:
            score += 0.3
        elif len(article) > 5000:
            score += 0.2
        
        # Наличие технических терминов
        tech_terms = self._extract_technical_terms(article)
        if tech_terms:
            score += 0.2
        
        # Структурированность (наличие заголовков, списков)
        if re.search(r'\d+\.', article) or re.search(r'[•\-*]', article):
            score += 0.2
        
        # Информативность (количество уникальных слов)
        unique_words = len(set(article.lower().split()))
        if unique_words > 50:
            score += 0.1
        
        return min(score, 1.0)

    def _identify_main_topics(self, article: str) -> List[str]:
        """Определение основных тем статьи"""
        topics = []
        article_lower = article.lower()
        
        topic_patterns = {
            'программирование': ['python', 'код', 'программирование', 'разработка'],
            'алгоритмы': ['алгоритм', 'структура данных', 'сложность'],
            'веб-разработка': ['веб', 'сайт', 'html', 'css', 'javascript'],
            'базы данных': ['база данных', 'sql', 'nosql', 'запрос'],
            'искусственный интеллект': ['искусственный интеллект', 'машинное обучение', 'нейронная сеть']
        }
        
        for topic, keywords in topic_patterns.items():
            if any(keyword in article_lower for keyword in keywords):
                topics.append(topic)
        
        return topics

    def _assess_complexity(self, article: str) -> str:
        """Оценка сложности статьи"""
        word_count = len(article.split())
        sentence_count = len(article.split('.'))
        
        if word_count < 100:
            return 'простая'
        elif word_count < 500:
            return 'средняя'
        else:
            return 'сложная'

    def _generate_training_report(self, model_id: str, knowledge_base: Dict) -> str:
        """Генерация улучшенного отчета об обучении"""
        compression = knowledge_base.get('compression_stats', {})
        quality = knowledge_base.get('quality_metrics', {})
        
        report = f"""🎓 **ИИ успешно обучен!**

📋 **Модель:** {model_id}
📚 **Статей обработано:** {knowledge_base['article_count']}
🔑 **Ключевых слов извлечено:** {len(knowledge_base.get('global_keywords', []))}
📊 **Тем идентифицировано:** {len(knowledge_base.get('topic_index', {}))}

💾 **Сжатие данных:**
   • Исходный размер: {compression.get('original_size', 0):,} символов
   • Сжатый размер: {compression.get('compressed_size', 0):,} символов
   • Экономия места: {compression.get('space_saved', 0):,} символов ({compression.get('compression_ratio', 0):.1%})

⭐ **Качество обучения:**
   • Средний балл качества: {quality.get('average_quality_score', 0):.2f}/1.0
   • Всего ключевых слов: {quality.get('total_keywords_extracted', 0)}
   • Стиль общения: {knowledge_base.get('conversation_style', 'friendly')}

🚀 **Готов к общению!**"""
        
        return report
    
    def _build_word_index(self, compressed_articles: List[Dict]) -> Dict[str, List[int]]:
        """Создает индекс слов для быстрого поиска"""
        word_index = defaultdict(list)
        
        for i, article in enumerate(compressed_articles):
            text = self.decompress_article(article).lower()
            words = text.split()
            
            for word in words:
                if len(word) > 2 and word not in self.stop_words:
                    word_index[word].append(i)
        
        return dict(word_index)
    
    def _build_keyword_index(self, compressed_articles: List[Dict]) -> Dict[str, List[int]]:
        """Создает индекс ключевых слов"""
        keyword_index = defaultdict(list)
        
        for i, article in enumerate(compressed_articles):
            keywords = article.get('keywords', [])
            
            for keyword in keywords:
                keyword_index[keyword.lower()].append(i)
        
        return dict(keyword_index)
    
    def _build_semantic_index(self, compressed_articles: List[Dict]) -> Dict[str, List[int]]:
        """Создает семантический индекс"""
        semantic_index = defaultdict(list)
        
        for i, article in enumerate(compressed_articles):
            text = self.decompress_article(article).lower()
            words = text.split()
            
            # Добавляем семантически связанные слова
            for word in words:
                if len(word) > 3:
                    semantic_index[word].append(i)
        
        return dict(semantic_index)
    
    def analyze_sentiment(self, message: str) -> str:
        """УЛУЧШЕННЫЙ анализ настроения сообщения"""
        positive_words = {
            'хорошо', 'отлично', 'круто', 'супер', 'класс', 'нравится', 'люблю', 'рад', 'счастлив',
            'великолепно', 'прекрасно', 'замечательно', 'потрясающе', 'восхитительно', 'блестяще',
            'удивительно', 'фантастически', 'чудесно', 'изумительно', 'невероятно', 'потрясающе'
        }
        negative_words = {
            'плохо', 'ужасно', 'отстой', 'не нравится', 'ненавижу', 'грустно', 'злой', 'разочарован',
            'ужасно', 'отвратительно', 'мерзко', 'гадко', 'противно', 'неприятно', 'грустно',
            'печально', 'тоскливо', 'уныло', 'мрачно', 'депрессивно', 'безнадежно'
        }
        neutral_words = {
            'нормально', 'обычно', 'стандартно', 'типично', 'обыкновенно', 'заурядно',
            'посредственно', 'средне', 'умеренно', 'спокойно', 'нейтрально'
        }
        
        message_lower = message.lower()
        
        # Подсчитываем слова с весами
        positive_score = sum(2 for word in positive_words if word in message_lower)
        negative_score = sum(2 for word in negative_words if word in message_lower)
        neutral_score = sum(1 for word in neutral_words if word in message_lower)
        
        # Анализируем пунктуацию и эмодзи
        if '!' in message:
            positive_score += 1
        if '?' in message:
            neutral_score += 1
        if '😊' in message or '😄' in message or '👍' in message:
            positive_score += 2
        if '😢' in message or '😭' in message or '👎' in message:
            negative_score += 2
        
        # Определяем доминирующее настроение
        if positive_score > negative_score and positive_score > neutral_score:
            return 'positive'
        elif negative_score > positive_score and negative_score > neutral_score:
            return 'negative'
        else:
            return 'neutral'
    
    def generate_natural_response(self, base_response: str, query_type: str, sentiment: str, style: str) -> str:
        """УЛУЧШЕННАЯ генерация естественного ответа с персонализацией"""
        style_config = self.conversation_styles.get(style, self.conversation_styles['friendly'])
        
        # Алгоритм 1: Выбор префикса на основе типа запроса
        if style_config['emoji']:
            query_prefixes = {
                'definition': ['📖 ', '💡 ', '🔍 ', '📚 '],
                'explanation': ['📚 ', '🎯 ', '✨ ', '💭 '],
                'process': ['⚙️ ', '🔧 ', '📝 ', '👣 '],
                'comparison': ['⚖️ ', '🔄 ', '📊 ', '📈 '],
                'search': ['🔎 ', '🔍 ', '📋 ', '💡 '],
                'general': ['📋 ', '🔎 ', '💭 ', '✨ ']
            }
            prefix = random.choice(query_prefixes.get(query_type, ['💡 ']))
        else:
            prefix = ''
        
        # Алгоритм 2: Адаптация под настроение
        sentiment_adapters = {
            'positive': {
                'emoji': ['😊 ', '🎉 ', '✨ ', '🌟 '],
                'text': ['Отлично! ', 'Превосходно! ', 'Замечательно! ', 'Блестяще! ']
            },
            'negative': {
                'emoji': ['🤗 ', '💪 ', '🌟 ', '💡 '],
                'text': ['Понимаю... ', 'Не переживайте... ', 'Давайте разберемся... ', 'Все будет хорошо... ']
            },
            'neutral': {
                'emoji': ['💭 ', '📝 ', '🔍 ', '💡 '],
                'text': ['Хорошо, ', 'Итак, ', 'Давайте посмотрим, ', 'Интересно, ']
            }
        }
        
        sentiment_config = sentiment_adapters.get(sentiment, sentiment_adapters['neutral'])
        if style_config['emoji']:
            prefix += random.choice(sentiment_config['emoji'])
        else:
            prefix += random.choice(sentiment_config['text'])
        
        # Алгоритм 3: Стилистическая адаптация
        if style_config['formality'] == 'formal':
            # Формальный стиль
            response = f"{prefix}{base_response}"
        elif style_config['formality'] == 'casual':
            # Неформальный стиль
            response = f"{prefix}{base_response}"
        else:
            # Дружеский стиль
            response = f"{prefix}{base_response}"
        
        # Алгоритм 4: Добавление персонализированных элементов
        if style_config['emoji']:
            # Добавляем случайные эмодзи в конец
            ending_emojis = ['✨', '💡', '🎯', '📚', '🚀', '🌟', '💪', '🎉']
            response += f" {random.choice(ending_emojis)}"
        
        return response
    
    def chat_with_ai(self, message: str, model_id: str) -> str:
        """Общение с обученным ИИ с улучшенным контекстом"""
        print(f"🔍 DEBUG: Начинаем чат с моделью {model_id}")
        print(f"🔍 DEBUG: Сообщение: {message}")
        
        if model_id not in self.ai_models:
            print(f"❌ DEBUG: Модель {model_id} не найдена в {list(self.ai_models.keys())}")
            return "Модель ИИ не найдена. Пожалуйста, обучите ИИ заново."
        
        print(f"✅ DEBUG: Модель {model_id} найдена")
        
        model_data = self.ai_models[model_id]
        knowledge_base = model_data.get('knowledge_base', {})
        context = self.conversation_contexts.get(model_id, {})
        
        # Обновляем контекст
        if 'messages' not in context:
            context['messages'] = []
        
        # Добавляем сообщение пользователя
        context['messages'].append({
            'user': message,
            'timestamp': datetime.now().isoformat(),
            'message_number': context.get('message_count', 0) + 1
        })
        context['message_count'] = context.get('message_count', 0) + 1
        
        # Анализируем сообщение
        message_lower = message.lower()
        message_tokens = self.tokenize(message_lower)
        
        # Проверяем на приветствие/прощание
        if self._is_greeting(message_lower):
            return self._handle_greeting(context, knowledge_base)
        
        if self._is_farewell(message_lower):
            return self._handle_farewell(context, knowledge_base)
        
        # УЛУЧШЕННАЯ ОБРАБОТКА КОНТЕКСТА
        enhanced_message = self._enhance_message_with_context(message, context)
        
        # Анализируем настроение
        sentiment = self.analyze_sentiment(enhanced_message)

        # Проверяем команду /base
        if enhanced_message.strip().lower() == '/base':
            base_info = self._get_knowledge_base_info(knowledge_base)
            context['messages'].append({
                'ai': base_info,
                'timestamp': datetime.now().isoformat()
            })
            self.conversation_contexts[model_id] = context
            return base_info
        
        # Спец-обработка триггеров с учетом контекста
        special_response, forced_query_type = self._handle_special_trigger_with_context(enhanced_message, knowledge_base, context)
        if special_response:
            style = knowledge_base.get('conversation_style', 'friendly')
            natural_response = self.generate_natural_response(special_response, forced_query_type or 'general', sentiment, style)
            # Обновляем контекст
            context['messages'].append({
                'ai': natural_response,
                'timestamp': datetime.now().isoformat()
            })
            self.conversation_contexts[model_id] = context
            return natural_response

        # Определяем тип запроса
        query_type = self._analyze_query_type(enhanced_message)
        
        # Ищем релевантные статьи
        print(f"🔍 DEBUG: Ищем статьи для типа запроса: {query_type}")
        try:
            relevant_articles = self._find_relevant_articles_advanced(message_tokens, knowledge_base, query_type, context)
            print(f"✅ DEBUG: Найдено {len(relevant_articles)} релевантных статей")
        except Exception as e:
            print(f"❌ DEBUG: Ошибка при поиске статей: {e}")
            import traceback
            traceback.print_exc()
            return f"Ошибка при обработке запроса: {str(e)}"
        
        if not relevant_articles:
            return "Извините, но у меня нет информации об этом. Попробуйте переформулировать вопрос или добавьте больше статей для обучения! 📚"
        
        # Формируем ответ
        print(f"🔍 DEBUG: Генерируем ответ для {len(relevant_articles)} статей")
        try:
            base_response = self._generate_response_advanced(relevant_articles, enhanced_message, query_type, knowledge_base, context)
            print(f"✅ DEBUG: Базовый ответ сгенерирован: {len(base_response)} символов")
        except Exception as e:
            print(f"❌ DEBUG: Ошибка при генерации ответа: {e}")
            import traceback
            traceback.print_exc()
            return f"Ошибка при генерации ответа: {str(e)}"
        
        # Генерируем естественный ответ
        style = knowledge_base.get('conversation_style', 'friendly')
        natural_response = self.generate_natural_response(base_response, query_type, sentiment, style)
        
        # Обновляем контекст
        context['messages'].append({
            'ai': natural_response,
            'timestamp': datetime.now().isoformat()
        })
        
        self.conversation_contexts[model_id] = context
        
        # ДООБУЧЕНИЕ: Анализируем качество ответа и адаптируем модель
        self.continuous_learn(model_id, message, natural_response, feedback_score=1.0)
        
        return natural_response

    def _enhance_message_with_context(self, message: str, context: Dict) -> str:
        """Улучшение сообщения с учетом контекста беседы и понимания"""
        if not context.get('messages'):
            return message
        
        # Получаем последние сообщения
        recent_messages = context['messages'][-3:]  # Последние 3 сообщения
        
        # Анализируем контекст для лучшего понимания
        enhanced_message = self._analyze_context_and_enhance(message, recent_messages, context)
        
        return enhanced_message
    
    def _analyze_context_and_enhance(self, message: str, recent_messages: List[Dict], context: Dict) -> str:
        """Анализирует контекст и улучшает понимание сообщения"""
        enhanced_message = message
        
        # Анализируем тип предыдущих сообщений
        user_messages = [msg.get('user', '') for msg in recent_messages if 'user' in msg]
        ai_messages = [msg.get('ai', '') for msg in recent_messages if 'ai' in msg]
        
        # Если это короткое сообщение после длинного ответа ИИ, добавляем контекст
        if len(message.split()) <= 3 and ai_messages:
            last_ai_response = ai_messages[-1]
            enhanced_message = self._add_context_from_ai_response(message, last_ai_response)
        
        # Если пользователь использует местоимения, заменяем их на конкретные термины
        enhanced_message = self._resolve_pronouns(message, user_messages, ai_messages)
        
        # Если это уточняющий вопрос, добавляем контекст
        if self._is_clarification_question(message):
            enhanced_message = self._add_clarification_context(message, user_messages)
        
        return enhanced_message
    
    def _add_context_from_ai_response(self, message: str, ai_response: str) -> str:
        """Добавляет контекст из предыдущего ответа ИИ"""
        # Извлекаем ключевые термины из ответа ИИ
        keywords = self.extract_keywords(ai_response)
        
        # Если сообщение короткое, добавляем контекст
        if len(message.split()) <= 3 and keywords:
            main_topic = keywords[0] if keywords else ""
            return f"{message} {main_topic}"
        
        return message
    
    def _resolve_pronouns(self, message: str, user_messages: List[str], ai_messages: List[str]) -> str:
        """Разрешает местоимения в сообщении"""
        pronouns_map = {
            'это': '',
            'этот': '',
            'эта': '',
            'эти': '',
            'он': '',
            'она': '',
            'оно': '',
            'они': '',
            'такой': '',
            'такая': '',
            'такие': ''
        }
        
        # Ищем последний упомянутый объект
        last_object = self._find_last_mentioned_object(user_messages, ai_messages)
        
        if last_object:
            for pronoun in pronouns_map:
                if pronoun in message.lower():
                    message = message.replace(pronoun, last_object, 1)
                    break
        
        return message
    
    def _find_last_mentioned_object(self, user_messages: List[str], ai_messages: List[str]) -> str:
        """Находит последний упомянутый объект в беседе"""
        all_messages = user_messages + ai_messages
        
        # Ищем существительные в последних сообщениях
        for msg in reversed(all_messages):
            words = msg.split()
            for word in words:
                if len(word) > 3 and word[0].isupper():  # Потенциальное существительное
                    return word
        
        return ""
    
    def _is_clarification_question(self, message: str) -> bool:
        """Определяет, является ли сообщение уточняющим вопросом"""
        clarification_patterns = [
            r'а\s+что\s+это',
            r'а\s+как\s+это',
            r'а\s+почему',
            r'а\s+зачем',
            r'а\s+когда',
            r'а\s+где',
            r'а\s+кто',
            r'расскажи\s+подробнее',
            r'объясни\s+детальнее',
            r'что\s+имеется\s+в\s+виду'
        ]
        
        message_lower = message.lower()
        for pattern in clarification_patterns:
            if re.search(pattern, message_lower):
                return True
        
        return False
    
    def _add_clarification_context(self, message: str, user_messages: List[str]) -> str:
        """Добавляет контекст для уточняющих вопросов"""
        if not user_messages:
            return message
        
        # Ищем последний вопрос пользователя
        last_question = ""
        for msg in reversed(user_messages):
            if any(word in msg.lower() for word in ['что', 'как', 'почему', 'зачем', 'когда', 'где', 'кто']):
                last_question = msg
                break
        
        if last_question:
            # Извлекаем ключевые слова из последнего вопроса
            keywords = self.extract_keywords(last_question)
            if keywords:
                return f"{message} {keywords[0]}"
        
        return message

    def _handle_special_trigger_with_context(self, message: str, knowledge_base: Dict, context: Dict) -> tuple:
        """Обработка спец-триггеров с учетом контекста"""
        # Сначала проверяем обычные триггеры
        special_response, forced_query_type = self._handle_special_trigger(message, knowledge_base)
        
        if special_response:
            return special_response, forced_query_type
        
        # Если не нашли, проверяем контекстные триггеры
        context_response = self._handle_contextual_triggers(message, knowledge_base, context)
        if context_response:
            return context_response, 'contextual'
        
        return None, None

    def _handle_contextual_triggers(self, message: str, knowledge_base: Dict, context: Dict) -> str:
        """Обработка контекстных триггеров"""
        message_lower = message.lower()
        
        # Получаем последние сообщения для контекста
        recent_messages = context.get('messages', [])[-2:]
        
        for msg in recent_messages:
            if 'user' in msg:
                prev_message = msg['user'].lower()
                
                # Если предыдущее сообщение было "что такое X", а текущее "какой"
                if 'что такое' in prev_message and 'какой' in message_lower:
                    # Извлекаем термин из предыдущего сообщения
                    term_match = re.search(r'что такое\s+(\w+)', prev_message)
                    if term_match:
                        term = term_match.group(1)
                        # Ищем определение этого термина
                        definition = self._build_definition_answer(term, knowledge_base)
                        if definition:
                            return f"📖 **{term}** — это **{definition}** ✨"
                
                # Если предыдущее сообщение содержало термин, а текущее короткое
                if len(message.split()) <= 2 and any(word in message_lower for word in ['какой', 'что', 'как', 'где', 'когда']):
                    # Ищем ключевые слова в предыдущем сообщении
                    prev_words = [word for word in prev_message.split() if len(word) > 3 and word not in self.stop_words]
                    if prev_words:
                        # Ищем информацию о последнем ключевом слове
                        last_keyword = prev_words[-1]
                        definition = self._build_definition_answer(last_keyword, knowledge_base)
                        if definition:
                            return f"📖 **{last_keyword}** — это **{definition}** ✨"
        
        return None

    def _analyze_query_type_with_context(self, message: str, context: Dict) -> str:
        """Анализ типа запроса с учетом контекста"""
        # Базовый анализ
        query_type = self._analyze_query_type(message)
        
        # Если запрос короткий, анализируем контекст
        if len(message.split()) <= 3:
            recent_messages = context.get('messages', [])[-2:]
            for msg in recent_messages:
                if 'user' in msg:
                    prev_message = msg['user'].lower()
                    # Если предыдущее сообщение было определением, текущее может быть уточнением
                    if 'что такое' in prev_message:
                        return 'definition'
                    elif 'как' in prev_message:
                        return 'process'
                    elif 'где' in prev_message:
                        return 'location'
        
        return query_type

    def _handle_no_information_with_context(self, context: Dict, knowledge_base: Dict, message: str) -> str:
        """Обработка отсутствия информации с учетом контекста"""
        # Получаем последние сообщения
        recent_messages = context.get('messages', [])[-3:]
        
        for msg in recent_messages:
            if 'user' in msg:
                prev_message = msg['user'].lower()
                
                # Если предыдущее сообщение содержало термин, предлагаем уточнить
                if 'что такое' in prev_message:
                    term_match = re.search(r'что такое\s+(\w+)', prev_message)
                    if term_match:
                        term = term_match.group(1)
                        return f"🤔 Извините, но у меня нет подробной информации о **{term}**. Попробуйте переформулировать вопрос или добавьте больше статей для обучения! 📚"
                
                # Если это короткий вопрос после определения
                if len(message.split()) <= 3:
                    return f"🤷‍♂️ Не совсем понял ваш вопрос. Можете уточнить, что именно вас интересует? 💭"
        
        # Стандартный ответ
        return "Извините, но у меня нет информации об этом. Попробуйте переформулировать вопрос или добавьте больше статей для обучения! 📚"

    def _handle_special_trigger(self, message: str, knowledge_base: Dict) -> tuple:
        """Проверяет спец-триггеры и формирует особый ответ. Возвращает (ответ, тип_запроса) или (None, None)."""
        text = message.strip()
        for trig in self.special_triggers:
            m = re.match(trig['regex'], text, flags=re.IGNORECASE)
            if not m:
                continue
            trig_type = trig['type']
            # Обработка «Что такое ...»
            if trig_type == 'definition_exact':
                term = m.group(1).strip().strip('?!.:;"').strip()
                if not term:
                    return None, None
                definition = self._build_definition_answer(term, knowledge_base)
                if definition:
                    return definition, 'definition'
                # если не нашли, мягкий фолбэк с смайликом
                return f"📖 **{self._normalize_term(term)}** — это объект или понятие, требующее уточнения в базе знаний. 🤔", 'definition'
            
            # Базовые шаблоны для прочих триггеров с смайликами
            if trig_type in ['how_to', 'how_it_works', 'why', 'purpose', 'when_use', 'installation', 'steps']:
                label_emoji = {
                    'how_to': ('⚙️ Шаги', '🔧'),
                    'how_it_works': ('⚙️ Принцип работы', '🔬'),
                    'why': ('❓ Причина', '💭'),
                    'purpose': ('🎯 Назначение', '📋'),
                    'when_use': ('⏰ Когда использовать', '📅'),
                    'installation': ('📦 Установка', '🔧'),
                    'steps': ('📝 Пошагово', '👣')
                }.get(trig_type, ('ℹ️ Информация', '📚'))
                
                label, emoji = label_emoji
                base = self._build_labeled_brief_answer(text, knowledge_base, label)
                return f"{base} {emoji}", 'process'
            
            if trig_type in ['pros', 'cons', 'difference', 'types', 'example', 'history', 'performance', 'security']:
                label_emoji = {
                    'pros': ('✅ Плюсы', '👍'),
                    'cons': ('❌ Минусы', '👎'),
                    'difference': ('⚖️ Разница', '🔄'),
                    'types': ('📂 Виды', '🗂️'),
                    'example': ('💡 Пример', '🎯'),
                    'history': ('📜 История', '🏛️'),
                    'performance': ('⚡ Производительность', '🚀'),
                    'security': ('🔒 Безопасность', '🛡️')
                }.get(trig_type, ('ℹ️ Информация', '📚'))
                
                label, emoji = label_emoji
                base = self._build_labeled_brief_answer(text, knowledge_base, label)
                return f"{base} {emoji}", 'explanation'
        return None, None

    def _build_definition_answer(self, term: str, knowledge_base: Dict) -> str:
        """УЛУЧШЕННЫЙ поиск определения с смайликами и Markdown"""
        term_norm = self._normalize_term(term)
        
        # Улучшенные маркеры определений
        def_patterns = [
            rf"\b{re.escape(term_norm.lower())}\s*[—\-]\s*это\s+(.+?)(?:\.|$)",
            rf"\b{re.escape(term_norm.lower())}\s+это\s+(.+?)(?:\.|$)",
            rf"\b{re.escape(term_norm.lower())}\s+является\s+(.+?)(?:\.|$)",
            rf"\b{re.escape(term_norm.lower())}\s+представляет собой\s+(.+?)(?:\.|$)",
            rf"\b{re.escape(term_norm.lower())}\s+есть\s+(.+?)(?:\.|$)",
            rf"\b{re.escape(term_norm.lower())}\s*[—\-]\s*(.+?)(?:\.|$)"
        ]
        
        best_definition = None
        best_score = 0
        
        # Просматриваем статьи
        for comp in knowledge_base.get('compressed_articles', []):
            text = self.decompress_article(comp)
            sentences = re.split(r'[\.!?]+\s*', text)
            
            for sent in sentences:
                sent_strip = sent.strip()
                if not sent_strip or len(sent_strip) < 10:
                    continue
                
                low = sent_strip.lower()
                
                # Проверяем, содержит ли предложение термин
                if term_norm.lower() not in low:
                    continue
                
                # Ищем определения по паттернам
                for pattern in def_patterns:
                    match = re.search(pattern, low)
                    if match:
                        definition = match.group(1).strip()
                        
                        # Оцениваем качество определения
                        score = self._evaluate_definition_quality(definition, term_norm)
                        
                        if score > best_score and len(definition) > 5:
                            best_score = score
                            best_definition = definition
                
                # Если не нашли по паттернам, но предложение содержит термин
                if not best_definition and any(marker in low for marker in ['это', 'является', 'представляет собой']):
                    # Извлекаем часть после термина
                    term_pos = low.find(term_norm.lower())
                    if term_pos != -1:
                        after_term = sent_strip[term_pos + len(term_norm):].strip()
                        if len(after_term) > 10:
                            # Ищем определение в части после термина
                            for pattern in def_patterns[1:]:  # Пропускаем первый паттерн
                                match = re.search(pattern, after_term.lower())
                                if match:
                                    definition = match.group(1).strip()
                                    score = self._evaluate_definition_quality(definition, term_norm)
                                    if score > best_score and len(definition) > 5:
                                        best_score = score
                                        best_definition = definition
        
        # Если нашли хорошее определение
        if best_definition and best_score > 0.3:
            # Очищаем определение от лишнего
            clean_definition = self._clean_definition(best_definition)
            return f"📖 **{term_norm}** — это **{clean_definition}** ✨"
        
        # Фолбэк: ищем любое предложение с термином
        for comp in knowledge_base.get('compressed_articles', []):
            text = self.decompress_article(comp)
            sentences = re.split(r'[\.!?]+\s*', text)
            
            for sent in sentences:
                sent_strip = sent.strip()
                if term_norm.lower() in sent_strip.lower() and len(sent_strip) > 20:
                    # Извлекаем осмысленную часть
                    clean_sent = self._extract_meaningful_part(sent_strip, term_norm)
                    if clean_sent:
                        return f"📖 **{term_norm}** — это **{clean_sent}** 💡"
        
        return None

    def _evaluate_definition_quality(self, definition: str, term: str) -> float:
        """Оценка качества определения"""
        score = 0.0
        
        # Длина определения (не слишком короткое, не слишком длинное)
        if 10 <= len(definition) <= 200:
            score += 0.3
        
        # Не содержит сам термин в определении
        if term.lower() not in definition.lower():
            score += 0.2
        
        # Содержит ключевые слова определения
        def_keywords = ['система', 'технология', 'метод', 'процесс', 'инструмент', 'язык', 'фреймворк', 'библиотека', 'алгоритм', 'протокол', 'стандарт', 'платформа']
        for keyword in def_keywords:
            if keyword in definition.lower():
                score += 0.1
                break
        
        # Не содержит технических артефактов
        if not re.search(r'\b(особенно|актуально|системах|навигации)\b', definition.lower()):
            score += 0.2
        
        # Грамматическая корректность
        if definition.endswith('.') or definition.endswith('!') or definition.endswith('?'):
            score += 0.1
        
        return score

    def _clean_definition(self, definition: str) -> str:
        """Очистка определения от лишнего"""
        # Убираем лишние пробелы
        definition = re.sub(r'\s+', ' ', definition).strip()
        
        # Убираем технические артефакты
        definition = re.sub(r'\b(особенно это актуально|актуально|системах|навигации)\b', '', definition, flags=re.IGNORECASE)
        
        # Убираем лишние знаки препинания в конце
        definition = re.sub(r'[\.!?]+$', '', definition)
        
        # Убираем лишние пробелы в начале
        definition = re.sub(r'^[^\w]*', '', definition)
        
        return definition

    def _extract_meaningful_part(self, sentence: str, term: str) -> str:
        """Извлечение осмысленной части предложения"""
        # Ищем термин в предложении
        term_pos = sentence.lower().find(term.lower())
        if term_pos == -1:
            return ""
        
        # Берем часть после термина
        after_term = sentence[term_pos + len(term):].strip()
        
        # Ищем определение
        for pattern in [
            r'^[—\-]\s*(.+?)(?:\.|$)',
            r'^это\s+(.+?)(?:\.|$)',
            r'^является\s+(.+?)(?:\.|$)',
            r'^представляет собой\s+(.+?)(?:\.|$)',
            r'^есть\s+(.+?)(?:\.|$)',
            r'^(.+?)(?:\.|$)'
        ]:
            match = re.search(pattern, after_term, re.IGNORECASE)
            if match:
                part = match.group(1).strip()
                if len(part) > 5:
                    return self._clean_definition(part)
        
        return ""

    def _build_labeled_brief_answer(self, message: str, knowledge_base: Dict, label: str) -> str:
        """Строит краткий ответ с меткой и смайликами, собирая 1-2 релевантных предложения."""
        message_lower = message.lower()
        tokens = self.tokenize(message_lower)
        # Временный пустой контекст для расчёта
        dummy_context = {'user_interests': Counter()}
        idxs = self._find_relevant_articles_advanced(tokens, knowledge_base, 'general', dummy_context)
        if not idxs:
            return f"{label}: недостаточно данных. 📚"
        # Собираем 1-2 предложения
        sentences = []
        for idx in idxs:
            text = self.decompress_article(knowledge_base['compressed_articles'][idx])
            for sent in re.split(r'[\.!?]+\s*', text):
                if not sent.strip():
                    continue
                score = 0
                low = sent.lower()
                for w in tokens:
                    if len(w) > 2 and w in low:
                        score += 1
                if score > 0:
                    sentences.append((sent.strip(), score))
        sentences.sort(key=lambda x: x[1], reverse=True)
        picked = [s for s, _ in sentences[:2]] if sentences else []
        if not picked:
            # fallback: первые предложения из статьи
            text = self.decompress_article(knowledge_base['compressed_articles'][idxs[0]])
            first = re.split(r'[\.!?]+\s*', text)[0].strip()
            picked = [first] if first else []
        joined = ' '.join(picked)
        return f"{label}: {joined}" if joined else f"{label}: недостаточно данных."

    def _normalize_term(self, term: str) -> str:
        """Нормализует термин для красивого отображения в ответе."""
        if not term:
            return term
        term = term.strip()
        # Сохраняем регистр, если первая буква уже заглавная; иначе капитализуем первую
        return term if term[:1].isupper() else term[:1].upper() + term[1:]
    
    def _find_relevant_articles_advanced(self, tokens: List[str], knowledge_base: Dict, query_type: str, context: Dict) -> List[int]:
        """УЛУЧШЕННЫЙ поиск релевантных статей с интеллектуальным анализом"""
        print(f"🔍 DEBUG: _find_relevant_articles_advanced - начало")
        print(f"🔍 DEBUG: Токены: {tokens[:5]}...")
        print(f"🔍 DEBUG: Тип запроса: {query_type}")
        
        if not tokens:
            print(f"❌ DEBUG: Нет токенов для поиска")
            return []
        
        # Получаем контекстные ключевые слова
        context_keywords = self._extract_context_keywords(context)
        
        # Объединяем текущие токены с контекстными
        all_tokens = tokens + context_keywords
        
        # Убираем дубликаты
        all_tokens = list(set(all_tokens))
        
        article_scores = {}
        
        # Алгоритм 1: TF-IDF поиск с весами
        tf_idf_scores = self._calculate_tf_idf_scores(all_tokens, knowledge_base)
        
        # Алгоритм 2: Поиск по ключевым словам с приоритетом
        keyword_scores = self._calculate_keyword_scores(all_tokens, knowledge_base)
        
        # Алгоритм 3: Семантический поиск
        semantic_scores = self._calculate_semantic_scores(all_tokens, knowledge_base)
        
        # Алгоритм 4: Контекстный поиск
        context_scores = self._calculate_context_scores(all_tokens, knowledge_base, context)
        
        # Алгоритм 5: Тематический поиск
        thematic_scores = self._calculate_thematic_scores(all_tokens, knowledge_base, query_type)
        
        # Алгоритм 6: Интеллектуальное объединение с адаптивными весами
        # Проверяем, есть ли compressed_articles в базе знаний
        compressed_articles = knowledge_base.get('compressed_articles', [])
        if not compressed_articles:
            return []
            
        for i in range(len(compressed_articles)):
            # Базовые веса
            base_weights = {
                'tf_idf': 0.25,
                'keyword': 0.25,
                'semantic': 0.20,
                'context': 0.15,
                'thematic': 0.15
            }
            
            # Адаптируем веса в зависимости от типа запроса
            if query_type == 'definition':
                base_weights['keyword'] += 0.1
                base_weights['thematic'] += 0.1
                base_weights['tf_idf'] -= 0.1
                base_weights['semantic'] -= 0.1
            elif query_type == 'process':
                base_weights['semantic'] += 0.1
                base_weights['context'] += 0.1
                base_weights['keyword'] -= 0.1
            elif query_type == 'comparison':
                base_weights['thematic'] += 0.15
                base_weights['semantic'] += 0.05
                base_weights['tf_idf'] -= 0.1
                base_weights['keyword'] -= 0.1
            
            # Нормализуем веса
            total_weight = sum(base_weights.values())
            normalized_weights = {k: v / total_weight for k, v in base_weights.items()}
            
            # Вычисляем итоговую оценку
            article_scores[i] = (
                tf_idf_scores[i] * normalized_weights['tf_idf'] +
                keyword_scores[i] * normalized_weights['keyword'] +
                semantic_scores[i] * normalized_weights['semantic'] +
                context_scores.get(i, 0) * normalized_weights['context'] +
                thematic_scores.get(i, 0) * normalized_weights['thematic']
            )
        
        # Сортируем по релевантности
        sorted_articles = sorted(article_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Возвращаем индексы лучших статей с динамическим порогом
        threshold = 0.05 if query_type == 'definition' else 0.1
        return [idx for idx, score in sorted_articles[:5] if score > threshold]

    def _extract_context_keywords(self, context: Dict) -> List[str]:
        """Извлечение ключевых слов из контекста"""
        context_keywords = []
        
        if not context.get('messages'):
            return context_keywords
        
        # Получаем последние 3 сообщения
        recent_messages = context['messages'][-3:]
        
        for msg in recent_messages:
            if 'user' in msg:
                user_msg = msg['user'].lower()
                # Извлекаем существительные и важные слова
                words = [word for word in user_msg.split() if len(word) > 3 and word not in self.stop_words]
                context_keywords.extend(words)
        
        return list(set(context_keywords))

    def _calculate_context_scores(self, tokens: List[str], knowledge_base: Dict, context: Dict) -> Dict[int, float]:
        """Вычисление контекстных оценок"""
        context_scores = {}
        
        if not context.get('messages'):
            return context_scores
        
        # Получаем последние сообщения
        recent_messages = context['messages'][-2:]
        
        # Проверяем, есть ли compressed_articles в базе знаний
        compressed_articles = knowledge_base.get('compressed_articles', [])
        if not compressed_articles:
            return context_scores
            
        for i, article in enumerate(compressed_articles):
            score = 0.0
            
            # Проверяем, содержат ли статьи термины из контекста
            article_text = self.decompress_article(article).lower()
            
            for msg in recent_messages:
                if 'user' in msg:
                    user_msg = msg['user'].lower()
                    user_words = [word for word in user_msg.split() if len(word) > 3]
                    
                    for word in user_words:
                        if word in article_text:
                            score += 1.0
            
            if score > 0:
                context_scores[i] = score
        
        return context_scores
    
    def _calculate_tf_idf_scores(self, message_tokens: List[str], knowledge_base: Dict) -> List[float]:
        """Вычисляет TF-IDF оценки для статей"""
        # Проверяем наличие необходимых ключей
        word_index = knowledge_base.get('word_index', {})
        article_count = knowledge_base.get('article_count', 0)
        
        if not word_index or article_count == 0:
            print(f"❌ DEBUG: Отсутствует word_index или article_count")
            return [0.0] * max(1, article_count)
        
        scores = [0.0] * article_count
        
        for token in message_tokens:
            if len(token) > 2 and token not in self.stop_words:
                if token in word_index:
                    for article_idx in word_index[token]:
                        if article_idx < len(scores):
                            scores[article_idx] += 1.0
        
        return scores
    
    def _calculate_keyword_scores(self, message_tokens: List[str], knowledge_base: Dict) -> List[float]:
        """Вычисляет оценки по ключевым словам"""
        # Проверяем наличие необходимых ключей
        keyword_index = knowledge_base.get('keyword_index', {})
        article_count = knowledge_base.get('article_count', 0)
        
        if not keyword_index or article_count == 0:
            print(f"❌ DEBUG: Отсутствует keyword_index или article_count")
            return [0.0] * max(1, article_count)
        
        scores = [0.0] * article_count
        
        for token in message_tokens:
            if token in keyword_index:
                for article_idx in keyword_index[token]:
                    if article_idx < len(scores):
                        scores[article_idx] += 2.0
        
        return scores
    
    def _calculate_semantic_scores(self, message_tokens: List[str], knowledge_base: Dict) -> List[float]:
        """Вычисляет семантические оценки"""
        scores = [0.0] * knowledge_base['article_count']
        
        # Проверяем, есть ли semantic_index в базе знаний
        semantic_index = knowledge_base.get('semantic_index', {})
        
        for token in message_tokens:
            if token in semantic_index:
                for article_idx in semantic_index[token]:
                    scores[article_idx] += 1.5
        
        return scores
    
    def _calculate_thematic_scores(self, message_tokens: List[str], knowledge_base: Dict, query_type: str) -> Dict[int, float]:
        """Вычисляет тематические оценки"""
        scores = {}
        
        # Проверяем, есть ли compressed_articles в базе знаний
        compressed_articles = knowledge_base.get('compressed_articles', [])
        if not compressed_articles:
            return scores
            
        for i, article in enumerate(compressed_articles):
            score = 0.0
            
            # Проверяем, содержит ли статья ключевые слова для данного типа запроса
            if 'keywords' in article:
                if query_type == 'definition':
                    if any(word in article['keywords'] for word in ['система', 'технология', 'метод', 'решение', 'архитектура', 'платформа', 'фреймворк', 'библиотека', 'алгоритм', 'протокол', 'стандарт', 'интерфейс', 'модуль', 'компонент', 'функция']):
                        score += 1.0
                elif query_type == 'process':
                    if any(word in article['keywords'] for word in ['шаг', 'этап', 'процесс', 'сначала', 'затем', 'после']):
                        score += 1.0
                elif query_type == 'comparison':
                    if any(word in article['keywords'] for word in ['в отличие', 'сравнивая', 'по сравнению', 'лучше', 'хуже']):
                        score += 1.0
            
            scores[i] = score
        
        return scores
    
    def _generate_response_advanced(self, article_indices: List[int], message: str, query_type: str, knowledge_base: Dict, context: Dict) -> str:
        """УЛУЧШЕННАЯ генерация ответа с смайликами, Markdown и способностью додумывать"""
        print(f"🔍 DEBUG: _generate_response_advanced - начало")
        print(f"🔍 DEBUG: Индексы статей: {article_indices}")
        print(f"🔍 DEBUG: Тип запроса: {query_type}")
        
        if not article_indices:
            print(f"❌ DEBUG: Нет индексов статей")
            return "Извините, но у меня нет информации об этом. Попробуйте переформулировать вопрос или добавьте больше статей для обучения! 📚"
        
        compressed_articles = knowledge_base['compressed_articles']
        relevant_articles = []
        
        # Распаковываем релевантные статьи
        for idx in article_indices:
            if idx < len(compressed_articles):
                text = self.decompress_article(compressed_articles[idx])
                relevant_articles.append({
                    'title': compressed_articles[idx]['title'],
                    'text': text,
                    'keywords': compressed_articles[idx].get('keywords', [])
                })
        
        # Определяем стиль общения
        style = knowledge_base.get('conversation_style', 'friendly')
        use_emoji = self.conversation_styles[style]['emoji']
        
        if query_type == 'definition':
            # Алгоритм 1: Извлечение определения с улучшениями
            response = self._generate_definition_response(relevant_articles[0], use_emoji)
        else:
            # Алгоритм 2: Комбинированный ответ с додумыванием
            response = self._generate_combined_response(relevant_articles, message, use_emoji, context)
        
        # Ограничиваем длину
        if len(response) > 800:
            response = response[:800] + "..."
        
        return response

    def _generate_not_found_response(self, context: Dict) -> str:
        """Генерация ответа когда информация не найдена"""
        import random
        
        responses = [
            "😕 Извините, но у меня нет информации об этом. Попробуйте переформулировать вопрос или добавьте больше статей для обучения! 📚",
            "🤷‍♂️ К сожалению, это выходит за рамки моих знаний. Может быть, стоит добавить статьи по этой теме? 📖",
            "❓ Не нашел данных по вашему вопросу. Попробуйте использовать другие ключевые слова или расширить базу знаний! 🔍"
        ]
        
        return random.choice(responses)

    def _generate_definition_response(self, article: Dict, use_emoji: bool) -> str:
        """Генерация профессионального ответа-определения"""
        text = article['text']
        title = article['title']
        
        # Извлекаем ключевую информацию
        sentences = text.split('.')
        if not sentences:
            return "Извините, не удалось обработать информацию."
        
        # Основное определение
        main_definition = sentences[0].strip()
        
        # Ищем дополнительные детали
        additional_info = []
        for sentence in sentences[1:3]:  # Берем 2-3 предложения
            sentence = sentence.strip()
            if len(sentence) > 20 and any(word in sentence.lower() for word in ['используется', 'применяется', 'создан', 'разработан', 'позволяет']):
                additional_info.append(sentence)
        
        # Ищем примеры использования
        examples = []
        for sentence in sentences:
            sentence = sentence.strip()
            if any(word in sentence.lower() for word in ['например', 'скажем', 'к примеру', 'таких как', 'включая']):
                examples.append(sentence)
        
        # Формируем профессиональный ответ
        response_parts = []
        
        # Основное определение
        if use_emoji:
            response_parts.append(f"🐍 **{title}** — {main_definition}")
        else:
            response_parts.append(f"**{title}** — {main_definition}")
        
        # Дополнительная информация
        if additional_info:
            response_parts.append(f"\n{additional_info[0]}")
        
        # Примеры
        if examples:
            response_parts.append(f"\n{examples[0]}")
        
        # Завершающий вопрос для вовлечения
        if use_emoji:
            response_parts.append(f"\n\nХотите, расскажу подробнее о его особенностях? 🚀")
        else:
            response_parts.append(f"\n\nХотите, расскажу подробнее о его особенностях?")
        
        return "\n".join(response_parts)
    
    def _generate_professional_definition(self, article: Dict, use_emoji: bool) -> str:
        """Генерация профессионального определения"""
        text = article['text']
        title = article['title']
        
        # Извлекаем ключевую информацию
        sentences = text.split('.')
        if not sentences:
            return "Извините, не удалось обработать информацию."
        
        # Основное определение
        main_definition = sentences[0].strip()
        
        # Ищем применение
        applications = []
        for sentence in sentences[1:]:
            sentence = sentence.strip()
            if any(word in sentence.lower() for word in ['используется', 'применяется', 'широко', 'области']):
                applications.append(sentence)
                break
        
        # Ищем примеры
        examples = []
        for sentence in sentences:
            sentence = sentence.strip()
            if any(word in sentence.lower() for word in ['например', 'скажем', 'таких как', 'включая', 'django', 'flask', 'pandas', 'tensorflow']):
                examples.append(sentence)
                break
        
        # Формируем ответ
        response_parts = []
        
        # Основное определение
        if use_emoji:
            response_parts.append(f"🐍 **{title}** — {main_definition}")
        else:
            response_parts.append(f"**{title}** — {main_definition}")
        
        # Применение
        if applications:
            response_parts.append(f"\n{applications[0]}")
        
        # Примеры
        if examples:
            response_parts.append(f"\n{examples[0]}")
        
        # Завершающий вопрос
        if use_emoji:
            response_parts.append(f"\n\nХотите, расскажу, почему его синтаксис считается одним из самых дружелюбных для новичков? 🚀")
        else:
            response_parts.append(f"\n\nХотите, расскажу, почему его синтаксис считается одним из самых дружелюбных для новичков?")
        
        return "\n".join(response_parts)
    
    def _generate_professional_comparison(self, articles: List[Dict], use_emoji: bool) -> str:
        """Генерация профессионального сравнения"""
        if len(articles) < 2:
            return self._generate_professional_definition(articles[0], use_emoji)
        
        # Извлекаем информацию о каждом объекте
        object1 = articles[0]
        object2 = articles[1] if len(articles) > 1 else articles[0]
        
        response_parts = []
        
        if use_emoji:
            response_parts.append(f"🔍 **Сравнение {object1['title']} и {object2['title']}**")
        else:
            response_parts.append(f"**Сравнение {object1['title']} и {object2['title']}**")
        
        # Основные характеристики
        text1 = object1['text']
        text2 = object2['text']
        
        # Извлекаем ключевые особенности
        features1 = self._extract_key_features(text1)
        features2 = self._extract_key_features(text2)
        
        if features1:
            response_parts.append(f"\n**{object1['title']}:** {features1}")
        if features2:
            response_parts.append(f"\n**{object2['title']}:** {features2}")
        
        # Завершающий вопрос
        if use_emoji:
            response_parts.append(f"\n\nКакой из них больше подходит для ваших задач? 🤔")
        else:
            response_parts.append(f"\n\nКакой из них больше подходит для ваших задач?")
        
        return "\n".join(response_parts)
    
    def _generate_professional_process(self, articles: List[Dict], use_emoji: bool) -> str:
        """Генерация профессионального описания процесса"""
        article = articles[0]
        text = article['text']
        
        # Извлекаем шаги процесса
        sentences = text.split('.')
        process_steps = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if any(word in sentence.lower() for word in ['сначала', 'затем', 'после', 'шаг', 'этап', 'процесс']):
                process_steps.append(sentence)
        
        response_parts = []
        
        if use_emoji:
            response_parts.append(f"🔧 **{article['title']}**")
        else:
            response_parts.append(f"**{article['title']}**")
        
        # Основное описание
        main_desc = sentences[0].strip() if sentences else ""
        if main_desc:
            response_parts.append(f"\n{main_desc}")
        
        # Шаги процесса
        if process_steps:
            response_parts.append(f"\n**Основные этапы:**")
            for i, step in enumerate(process_steps[:3], 1):
                response_parts.append(f"{i}. {step}")
        
        # Завершающий вопрос
        if use_emoji:
            response_parts.append(f"\n\nГотовы начать практику? 💪")
        else:
            response_parts.append(f"\n\nГотовы начать практику?")
        
        return "\n".join(response_parts)
    
    def _generate_professional_general(self, articles: List[Dict], message: str, use_emoji: bool) -> str:
        """Генерация профессионального общего ответа"""
        article = articles[0]
        text = article['text']
        title = article['title']
        
        # Извлекаем ключевую информацию
        sentences = text.split('.')
        if not sentences:
            return "Извините, не удалось обработать информацию."
        
        # Основная информация
        main_info = sentences[0].strip()
        
        # Дополнительные детали
        details = []
        for sentence in sentences[1:3]:
            sentence = sentence.strip()
            if len(sentence) > 20:
                details.append(sentence)
        
        response_parts = []
        
        # Основная информация
        if use_emoji:
            response_parts.append(f"💡 **{title}** — {main_info}")
        else:
            response_parts.append(f"**{title}** — {main_info}")
        
        # Дополнительные детали
        if details:
            response_parts.append(f"\n{details[0]}")
        
        # Завершающий вопрос
        if use_emoji:
            response_parts.append(f"\n\nХотите узнать больше деталей? 🚀")
        else:
            response_parts.append(f"\n\nХотите узнать больше деталей?")
        
        return "\n".join(response_parts)
    
    def _extract_key_features(self, text: str) -> str:
        """Извлечение ключевых особенностей из текста"""
        sentences = text.split('.')
        features = []
        
        for sentence in sentences[:3]:
            sentence = sentence.strip()
            if len(sentence) > 20 and any(word in sentence.lower() for word in ['характеризуется', 'отличается', 'обладает', 'имеет', 'является']):
                features.append(sentence)
                break
        
        return features[0] if features else ""
    
    def _generate_combined_response(self, articles: List[Dict], message: str, use_emoji: bool, context: Dict) -> str:
        """Генерация профессионального комбинированного ответа"""
        if not articles:
            return "Извините, но у меня нет информации об этом. Попробуйте переформулировать вопрос или добавьте больше статей для обучения! 📚"
        
        # Анализируем тип запроса
        query_type = self._analyze_query_type(message)
        
        # Генерируем профессиональный ответ
        if query_type == 'definition':
            # Для определений используем улучшенную функцию
            return self._generate_professional_definition(articles[0], use_emoji)
        elif query_type == 'comparison':
            # Для сравнений
            return self._generate_professional_comparison(articles, use_emoji)
        elif query_type == 'process':
            # Для процессов
            return self._generate_professional_process(articles, use_emoji)
        else:
            # Для общих вопросов
            return self._generate_professional_general(articles, message, use_emoji)
    
    def _generate_extended_response(self, articles: List[Dict], query_type: str, message: str, response_style: str, use_emoji: bool) -> str:
        """Генерирует развернутый ответ с заголовками и структурированным содержанием"""
        
        # Выбираем шаблон для развернутого ответа
        template = self._select_extended_template(query_type, response_style)
        
        # Извлекаем основную информацию
        main_info = self._extract_main_information(articles)
        
        # Извлекаем ключевые слова для анализа
        query_keywords = self._extract_query_keywords(articles)
        
        # Создаем структурированный ответ
        response_parts = []
        
        # Введение
        if 'introduction' in template['structure']:
            intro = self._create_introduction(main_info, query_type, use_emoji)
            if intro:
                intro_index = template['structure'].index('introduction')
                response_parts.append(f"{template['headers'][intro_index]}\n{intro}")
        
        # Основное содержание
        if 'main_content' in template['structure']:
            main_content = self._create_main_content(main_info, articles, use_emoji)
            if main_content:
                main_index = template['structure'].index('main_content')
                response_parts.append(f"{template['headers'][main_index]}\n{main_content}")
        
        # Примеры
        if 'examples' in template['structure']:
            examples = self._create_examples(articles, use_emoji)
            if examples:
                examples_index = template['structure'].index('examples')
                response_parts.append(f"{template['headers'][examples_index]}\n{examples}")
        
        # Заключение
        if 'conclusion' in template['structure']:
            conclusion = self._create_conclusion(main_info, query_type, use_emoji)
            if conclusion:
                conclusion_index = template['structure'].index('conclusion')
                response_parts.append(f"{template['headers'][conclusion_index]}\n{conclusion}")
        
        # Объединяем части
        response_text = "\n\n".join(response_parts)
        
        # Добавляем таблицы для сравнений и списков (временно отключено для стабильности)
        # if query_type in ['comparison', 'list', 'features']:
        #     table_content = self._create_comparison_table(articles, query_keywords)
        #     if table_content:
        #         response_text += "\n\n" + table_content
        
        return response_text
    
    def _select_extended_template(self, query_type: str, response_style: str) -> Dict:
        """Выбирает шаблон для развернутого ответа"""
        if query_type in ['definition', 'explanation']:
            return self.extended_response_templates['detailed_explanation']
        elif query_type in ['comparison', 'difference']:
            return self.extended_response_templates['comparison']
        elif query_type in ['process', 'tutorial', 'how_to']:
            return self.extended_response_templates['tutorial']
        else:
            return self.extended_response_templates['detailed_explanation']
    
    def _extract_main_information(self, articles: List[Dict]) -> Dict:
        """Извлекает основную информацию из релевантных статей"""
        main_info = {
            'key_concepts': set(),
            'definitions': [],
            'examples': [],
            'facts': [],
            'topics': set()
        }
        
        for article in articles:
            text = article.get('text', '')
            title = article.get('title', '')
            
            # Извлекаем ключевые концепции
            keywords = self.extract_keywords(text)
            main_info['key_concepts'].update(keywords[:10])
            
            # Извлекаем определения
            definitions = re.findall(r'([А-Я][^.]*?—\s*[^.]*?\.)', text)
            main_info['definitions'].extend(definitions[:3])
            
            # Извлекаем примеры
            examples = re.findall(r'(например[^.]*?\.|к примеру[^.]*?\.)', text)
            main_info['examples'].extend(examples[:2])
            
            # Определяем темы
            topic = self._identify_article_topic(text, title)
            main_info['topics'].add(topic)
        
        return main_info
    
    def _create_introduction(self, main_info: Dict, query_type: str, use_emoji: bool) -> str:
        """Создает качественное введение для ответа"""
        
        # Выбираем шаблон в зависимости от типа запроса
        if query_type == 'definition':
            intro_templates = [
                "Основываясь на изученных материалах, могу дать подробное определение и объяснение этой концепции.",
                "Проанализировав доступные источники, представлю развернутое объяснение данного понятия.",
                "Исходя из изученной информации, дам детальное определение и характеристику."
            ]
        elif query_type == 'comparison':
            intro_templates = [
                "Сравнительный анализ показывает ключевые различия и сходства между рассматриваемыми концепциями.",
                "На основе изученных материалов проведу детальное сравнение основных аспектов.",
                "Проанализировав доступные данные, представлю структурированное сравнение."
            ]
        elif query_type == 'process':
            intro_templates = [
                "Пошаговый процесс включает несколько важных этапов, которые необходимо рассмотреть детально.",
                "Процедура состоит из последовательных шагов, каждый из которых имеет свое значение.",
                "Методика включает комплексный подход с четко определенными этапами."
            ]
        else:
            intro_templates = [
                "Основываясь на изученной информации, могу рассказать о ключевых аспектах этой темы.",
                "Проанализировав доступные материалы, выделю главные моменты по вашему вопросу.",
                "Исходя из изученных источников, представлю структурированную информацию по теме."
            ]
        
        intro = random.choice(intro_templates)
        
        # Добавляем ключевые концепции, если они есть
        if main_info['key_concepts']:
            concepts = list(main_info['key_concepts'])[:3]
            concept_text = ', '.join(concepts)
            intro += f" Основные концепции включают: **{concept_text}**."
        
        # Добавляем контекстную информацию
        if main_info['topics']:
            topics = list(main_info['topics'])[:2]
            topic_text = ' и '.join(topics)
            intro += f" Данная тема относится к области **{topic_text}**."
        
        return intro
    
    def _create_main_content(self, main_info: Dict, articles: List[Dict], use_emoji: bool) -> str:
        """Создает основное содержание ответа с улучшенной структурой"""
        content_parts = []
        
        # Анализируем тип запроса для лучшего ответа
        query_keywords = self._extract_query_keywords(articles)
        
        # Создаем структурированный ответ (упрощенная версия)
        if query_keywords:
            # Основные характеристики
            try:
                characteristics = self._extract_characteristics(articles, query_keywords)
                if characteristics:
                    content_parts.append("**Основные характеристики:**\n" + characteristics)
            except:
                pass
            
            # Преимущества и недостатки (упрощенно)
            try:
                pros_cons = self._extract_pros_and_cons(articles, query_keywords)
                if pros_cons:
                    content_parts.append("**Преимущества и недостатки:**\n" + pros_cons)
            except:
                pass
            
            # Применение и использование
            try:
                applications = self._extract_applications(articles, query_keywords)
                if applications:
                    content_parts.append("**Применение:**\n" + applications)
            except:
                pass
        
        # Если не нашли структурированную информацию, используем общие предложения
        if not content_parts:
            for article in articles[:2]:
                text = article.get('text', '')
                sentences = re.split(r'[.!?]+', text)
                important_sentences = [s.strip() for s in sentences if len(s.strip()) > 30 and len(s.strip()) < 200]
                
                if important_sentences:
                    selected_sentence = random.choice(important_sentences)
                    # Улучшаем предложение
                    improved_sentence = self._improve_sentence(selected_sentence, query_keywords)
                    content_parts.append(improved_sentence)
        
        return "\n\n".join(content_parts)
    
    def _extract_query_keywords(self, articles: List[Dict]) -> List[str]:
        """Извлекает ключевые слова из запроса на основе статей"""
        all_keywords = []
        for article in articles:
            text = article.get('text', '')
            keywords = self.extract_keywords(text)
            all_keywords.extend(keywords[:5])
        
        # Возвращаем уникальные ключевые слова
        return list(set(all_keywords))[:8]
    
    def _extract_characteristics(self, articles: List[Dict], keywords: List[str]) -> str:
        """Извлекает характеристики объекта"""
        characteristics = []
        
        for article in articles:
            text = article.get('text', '')
            sentences = re.split(r'[.!?]+', text)
            
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) > 20 and any(keyword in sentence.lower() for keyword in keywords):
                    # Ищем характеристики
                    if any(word in sentence.lower() for word in ['является', 'представляет', 'характеризуется', 'отличается', 'обладает']):
                        characteristics.append(sentence)
                        if len(characteristics) >= 3:
                            break
            
            if len(characteristics) >= 3:
                break
        
        return "\n".join(characteristics) if characteristics else ""
    
    def _extract_pros_and_cons(self, articles: List[Dict], keywords: List[str]) -> str:
        """Извлекает преимущества и недостатки"""
        pros = []
        cons = []
        
        try:
            for article in articles:
                text = article.get('text', '')
                if not text:
                    continue
                    
                sentences = re.split(r'[.!?]+', text)
                
                for sentence in sentences:
                    sentence = sentence.strip()
                    if len(sentence) > 20 and any(keyword in sentence.lower() for keyword in keywords):
                        # Определяем позитивность/негативность
                        positive_words = ['преимущество', 'плюс', 'достоинство', 'хорошо', 'эффективно', 'быстро', 'просто']
                        negative_words = ['недостаток', 'минус', 'проблема', 'сложно', 'медленно', 'ограничение']
                        
                        if any(word in sentence.lower() for word in positive_words):
                            pros.append(sentence)
                        elif any(word in sentence.lower() for word in negative_words):
                            cons.append(sentence)
            
            result = []
            if pros:
                result.append("**Преимущества:**\n" + "\n".join(pros[:2]))
            if cons:
                result.append("**Недостатки:**\n" + "\n".join(cons[:2]))
            
            return "\n\n".join(result)
        except Exception as e:
            return "**Анализ:** Информация требует дополнительного изучения."
    
    def _extract_applications(self, articles: List[Dict], keywords: List[str]) -> str:
        """Извлекает области применения"""
        applications = []
        
        for article in articles:
            text = article.get('text', '')
            sentences = re.split(r'[.!?]+', text)
            
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) > 20 and any(keyword in sentence.lower() for keyword in keywords):
                    # Ищем предложения об использовании
                    if any(word in sentence.lower() for word in ['используется', 'применяется', 'применение', 'область', 'сфера']):
                        applications.append(sentence)
                        if len(applications) >= 2:
                            break
            
            if len(applications) >= 2:
                break
        
        return "\n".join(applications) if applications else ""
    
    def _improve_sentence(self, sentence: str, keywords: List[str]) -> str:
        """Улучшает предложение, добавляя контекст"""
        # Убираем лишние пробелы
        sentence = sentence.strip()
        
        # Добавляем связки для лучшего понимания
        connectors = ['Кроме того,', 'Также важно отметить,', 'Стоит подчеркнуть,', 'Важно понимать, что']
        
        if not any(connector in sentence for connector in connectors):
            sentence = random.choice(connectors) + " " + sentence.lower()
        
        return sentence
    
    def _create_examples(self, articles: List[Dict], use_emoji: bool) -> str:
        """Создает качественные примеры для ответа"""
        examples = []
        
        # Ищем конкретные примеры в тексте
        for article in articles:
            text = article.get('text', '')
            
            # Ищем примеры с "например", "к примеру", "скажем"
            found_examples = re.findall(r'(например[^.]*?\.|к примеру[^.]*?\.|скажем[^.]*?\.)', text)
            examples.extend(found_examples[:2])
            
            # Ищем примеры с конкретными названиями
            specific_examples = re.findall(r'([А-Я][а-я]+(?:\s+[А-Я][а-я]+)*\s+(?:—\s*|:\s*)[^.]*?\.)', text)
            examples.extend(specific_examples[:2])
        
        if examples:
            # Улучшаем найденные примеры
            improved_examples = []
            for example in examples[:3]:
                improved_example = self._improve_example(example)
                improved_examples.append(improved_example)
            return "\n".join(improved_examples)
        else:
            # Создаем примеры на основе контекста
            contextual_examples = self._create_contextual_examples(articles)
            if contextual_examples:
                return contextual_examples
        
        return ""
    
    def _improve_example(self, example: str) -> str:
        """Улучшает найденный пример"""
        # Убираем лишние пробелы
        example = example.strip()
        
        # Добавляем структуру, если её нет
        if not example.startswith('**'):
            # Ищем ключевое слово в примере
            words = example.split()
            if len(words) > 3:
                key_word = words[0] if words[0][0].isupper() else words[1]
                example = f"**{key_word}** — {example}"
        
        return example
    
    def _create_contextual_examples(self, articles: List[Dict]) -> str:
        """Создает контекстные примеры на основе статей"""
        examples = []
        
        for article in articles:
            text = article.get('text', '')
            title = article.get('title', '')
            
            # Извлекаем ключевые концепции
            keywords = self.extract_keywords(text)
            
            if keywords:
                # Создаем примеры на основе ключевых слов
                main_concepts = keywords[:3]
                
                for concept in main_concepts:
                    # Ищем предложения с этим концептом
                    sentences = re.split(r'[.!?]+', text)
                    for sentence in sentences:
                        if concept in sentence.lower() and len(sentence.strip()) > 20:
                            example = f"**{concept.title()}** — {sentence.strip()}"
                            examples.append(example)
                            break
                
                if len(examples) >= 2:
                    break
        
        if examples:
            return "\n".join(examples[:3])
        
        return ""
    
    def _create_conclusion(self, main_info: Dict, query_type: str, use_emoji: bool) -> str:
        """Создает качественное заключение для ответа"""
        
        # Выбираем шаблон в зависимости от типа запроса
        if query_type == 'definition':
            conclusion_templates = [
                "Таким образом, данная концепция представляет собой важный элемент в своей области знаний.",
                "Подводя итоги, можно сказать, что понимание этого понятия является фундаментальным для дальнейшего изучения.",
                "В заключение отметим, что данное определение охватывает ключевые аспекты и характеристики."
            ]
        elif query_type == 'comparison':
            conclusion_templates = [
                "Таким образом, сравнительный анализ показывает как различия, так и сходства между рассматриваемыми концепциями.",
                "Подводя итоги сравнения, можно выделить ключевые особенности каждого подхода.",
                "В заключение отметим, что каждый из сравниваемых элементов имеет свои уникальные преимущества."
            ]
        elif query_type == 'process':
            conclusion_templates = [
                "Таким образом, описанный процесс представляет собой систематический подход к решению задачи.",
                "Подводя итоги, можно сказать, что соблюдение всех этапов процесса обеспечивает успешный результат.",
                "В заключение отметим, что понимание каждого шага процесса критически важно для достижения цели."
            ]
        else:
            conclusion_templates = [
                "Таким образом, данная тема охватывает множество важных аспектов и требует внимательного изучения.",
                "Подводя итоги, можно сказать, что данная область знаний весьма обширна и интересна.",
                "В заключение отметим, что понимание этих концепций поможет в дальнейшем изучении."
            ]
        
        conclusion = random.choice(conclusion_templates)
        
        # Добавляем практическую значимость
        practical_additions = [
            " Понимание этих концепций поможет в практическом применении.",
            " Эти знания можно эффективно использовать в реальных проектах.",
            " Данная информация имеет важное практическое значение."
        ]
        
        conclusion += random.choice(practical_additions)
        
        return conclusion
    
    def _create_comparison_table(self, articles: List[Dict], keywords: List[str]) -> str:
        """Создает таблицу сравнения для ответа"""
        if not keywords or len(keywords) < 2:
            return ""
        
        # Создаем заголовок таблицы
        table = "**Сравнительная таблица:**\n\n"
        table += "| Характеристика | Описание |\n"
        table += "|----------------|----------|\n"
        
        # Извлекаем характеристики из статей
        characteristics = []
        
        for article in articles:
            text = article.get('text', '')
            sentences = re.split(r'[.!?]+', text)
            
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) > 15 and any(keyword in sentence.lower() for keyword in keywords):
                    # Ищем характеристики
                    if any(word in sentence.lower() for word in ['является', 'характеризуется', 'отличается', 'обладает', 'имеет']):
                        # Упрощаем предложение для таблицы
                        simplified = self._simplify_for_table(sentence)
                        if simplified:
                            characteristics.append(simplified)
                            if len(characteristics) >= 5:
                                break
            
            if len(characteristics) >= 5:
                break
        
        # Добавляем характеристики в таблицу
        for i, char in enumerate(characteristics[:5], 1):
            table += f"| {i}. {char} |\n"
        
        return table
    
    def _simplify_for_table(self, sentence: str) -> str:
        """Упрощает предложение для таблицы"""
        # Убираем лишние слова
        sentence = sentence.strip()
        
        # Ищем ключевые слова
        key_words = ['является', 'характеризуется', 'отличается', 'обладает', 'имеет']
        
        for word in key_words:
            if word in sentence.lower():
                # Берем часть после ключевого слова
                parts = sentence.split(word)
                if len(parts) > 1:
                    simplified = parts[1].strip()
                    # Убираем лишние символы
                    simplified = re.sub(r'[^\w\s\-]', '', simplified)
                    if len(simplified) > 5:
                        return simplified[:50] + "..." if len(simplified) > 50 else simplified
        
        # Если не нашли ключевые слова, берем первые слова
        words = sentence.split()
        if len(words) > 3:
            return ' '.join(words[:8]) + "..."
        
        return ""
    
    def _generate_suggestions_and_recommendations(self, articles: List[Dict], message: str, use_emoji: bool) -> str:
        """Генерирует предложения и рекомендации"""
        suggestions = []
        
        # Анализируем темы статей
        topics = set()
        for article in articles:
            topic = self._identify_article_topic(article.get('text', ''), article.get('title', ''))
            topics.add(topic)
        
        # Предлагаем связанные темы
        if topics:
            topic_list = list(topics)[:3]
            suggestions.append(f"**Связанные темы для изучения:** {', '.join(topic_list)}")
        
        # Предлагаем дополнительные вопросы
        question_suggestions = [
            "Хотите узнать больше о практическом применении?",
            "Интересуют ли вас продвинутые аспекты этой темы?",
            "Может быть, вас заинтересует сравнение с другими технологиями?"
        ]
        
        suggestions.append(f"**Дополнительные вопросы:** {random.choice(question_suggestions)}")
        
        # Добавляем рекомендации по изучению
        study_recommendations = [
            "Рекомендую начать с основ и постепенно углубляться в детали.",
            "Попробуйте применить полученные знания на практике.",
            "Изучите примеры и попробуйте создать собственные."
        ]
        
        suggestions.append(f"**Рекомендации:** {random.choice(study_recommendations)}")
        
        if use_emoji:
            return "🚀 **Дополнительно:**\n\n" + "\n\n".join(suggestions)
        else:
            return "**Дополнительно:**\n\n" + "\n\n".join(suggestions)
    
    def _select_response_style(self, context: Dict, query_type: str) -> str:
        """Выбор стиля ответа для разнообразия"""
        styles = ['informative', 'conversational', 'detailed', 'concise', 'educational']
        
        # Анализируем контекст для выбора стиля
        message_count = context.get('message_count', 0)
        
        if message_count < 3:
            return 'informative'  # Первые сообщения - информативные
        elif query_type == 'definition':
            return 'educational'  # Определения - образовательные
        elif query_type == 'process':
            return 'detailed'     # Процессы - детальные
        elif query_type == 'comparison':
            return 'conversational'  # Сравнения - разговорные
        else:
            return random.choice(styles)  # Случайный стиль для разнообразия
    
    def _format_response_text_diverse(self, sentences: List[str], query_type: str, style: str) -> str:
        """Форматирование текста ответа с разнообразием"""
        if not sentences:
            return ""
        
        # Различные способы объединения предложений
        connectors = {
            'informative': ['Кроме того, ', 'Также ', 'Дополнительно ', 'Важно отметить, '],
            'conversational': ['Кстати, ', 'Между прочим, ', 'К слову, ', 'Интересно, что '],
            'detailed': ['Более подробно: ', 'Детально: ', 'Расширенно: ', 'Подробнее: '],
            'concise': ['Кратко: ', 'В двух словах: ', 'Суть: ', 'Главное: '],
            'educational': ['Объясню: ', 'Поясню: ', 'Разберем: ', 'Рассмотрим: ']
        }
        
        style_connectors = connectors.get(style, connectors['informative'])
        
        if len(sentences) == 1:
            return sentences[0]
        elif len(sentences) == 2:
            connector = random.choice(style_connectors)
            return f"{sentences[0]}. {connector}{sentences[1].lower()}"
        else:
            # Для нескольких предложений используем разные связки
            result = sentences[0]
            for i, sentence in enumerate(sentences[1:], 1):
                if i == len(sentences) - 1:
                    connector = random.choice(['Наконец, ', 'В итоге, ', 'Таким образом, '])
                else:
                    connector = random.choice(style_connectors)
                result += f". {connector}{sentence.lower()}"
            return result
    
    def _get_response_prefix(self, style: str, use_emoji: bool) -> str:
        """Получение префикса ответа в зависимости от стиля"""
        prefixes = {
            'informative': '📚' if use_emoji else '📚',
            'conversational': '💬' if use_emoji else '💬',
            'detailed': '🔍' if use_emoji else '🔍',
            'concise': '⚡' if use_emoji else '⚡',
            'educational': '🎓' if use_emoji else '🎓'
        }
        return prefixes.get(style, '📚' if use_emoji else '📚')
    
    def _combine_responses_diverse(self, response_parts: List[str], style: str, use_emoji: bool) -> str:
        """Разнообразное объединение ответов"""
        if not response_parts:
            return ""
        
        if len(response_parts) == 1:
            return response_parts[0]
        
        # Различные способы объединения
        separators = {
            'informative': ['\n\n', '\n', ' '],
            'conversational': ['\n\n', ' ', '\n'],
            'detailed': ['\n\n', '\n', ' '],
            'concise': [' ', '\n', '\n\n'],
            'educational': ['\n\n', '\n', ' ']
        }
        
        style_separators = separators.get(style, separators['informative'])
        separator = random.choice(style_separators)
        
        # Добавляем разнообразие в порядок
        if random.random() < 0.3:  # 30% шанс изменить порядок
            response_parts = response_parts[::-1]
        
        return separator.join(response_parts)

    def _find_best_sentences(self, text: str, message: str, query_type: str) -> List[str]:
        """Умный поиск лучших предложений"""
        sentences = text.split('.')
        scored_sentences = []
        
        # Ключевые слова из запроса
        query_words = [word.lower() for word in message.split() if len(word) > 2]
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence or len(sentence) < 10:
                continue
            
            sentence_lower = sentence.lower()
            score = 0
            
            # Базовый подсчет совпадений
            for word in query_words:
                if word in sentence_lower:
                    score += 1
            
            # Дополнительные бонусы в зависимости от типа запроса
            if query_type == 'definition':
                if any(marker in sentence_lower for marker in ['это', 'является', 'представляет собой', 'есть']):
                    score += 2
            elif query_type == 'process':
                if any(marker in sentence_lower for marker in ['шаг', 'этап', 'процесс', 'сначала', 'затем', 'после']):
                    score += 2
            elif query_type == 'comparison':
                if any(marker in sentence_lower for marker in ['в отличие', 'сравнивая', 'по сравнению', 'лучше', 'хуже']):
                    score += 2
            
            # Бонус за длину (предпочитаем средние предложения)
            if 20 <= len(sentence) <= 150:
                score += 0.5
            
            # Штраф за слишком длинные предложения
            if len(sentence) > 200:
                score -= 1
            
            if score > 0:
                scored_sentences.append((sentence, score))
        
        # Сортируем по релевантности и берем лучшие
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        return [sent for sent, score in scored_sentences[:2]]

    def _format_response_text(self, sentences: List[str], query_type: str) -> str:
        """Форматирование текста ответа в зависимости от типа запроса"""
        if not sentences:
            return ""
        
        # Для определений берем первое предложение
        if query_type == 'definition':
            return sentences[0]
        
        # Для процессов объединяем с логическими связками
        if query_type == 'process':
            if len(sentences) > 1:
                return f"{sentences[0]}. Затем {sentences[1].lower()}"
            else:
                return sentences[0]
        
        # Для сравнений добавляем связки
        if query_type == 'comparison':
            if len(sentences) > 1:
                return f"{sentences[0]}. Кроме того, {sentences[1].lower()}"
            else:
                return sentences[0]
        
        # Для остальных типов просто объединяем
        return '. '.join(sentences)

    def _get_first_meaningful_sentence(self, text: str) -> str:
        """Получение первого осмысленного предложения"""
        sentences = text.split('.')
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 15 and not sentence.startswith('В статье') and not sentence.startswith('Автор'):
                return sentence
        return sentences[0].strip() if sentences else ""

    def _get_topic_emoji(self, title: str, query_type: str) -> str:
        """Получение эмодзи в зависимости от темы и типа запроса"""
        title_lower = title.lower()
        
        # Эмодзи по типу запроса
        query_emojis = {
            'definition': '📖',
            'process': '⚙️',
            'comparison': '⚖️',
            'description': '📋',
            'search': '🔍'
        }
        
        base_emoji = query_emojis.get(query_type, '💡')
        
        # Дополнительные эмодзи по теме
        if any(word in title_lower for word in ['python', 'программирование', 'код']):
            return f"{base_emoji} 🐍"
        elif any(word in title_lower for word in ['алгоритм', 'структура']):
            return f"{base_emoji} 🧮"
        elif any(word in title_lower for word in ['база', 'данные']):
            return f"{base_emoji} 🗄️"
        elif any(word in title_lower for word in ['веб', 'сайт']):
            return f"{base_emoji} 🌐"
        elif any(word in title_lower for word in ['искусственный', 'интеллект']):
            return f"{base_emoji} 🤖"
        
        return base_emoji

    def _apply_markdown_formatting(self, response: str, query_type: str, use_emoji: bool) -> str:
        """Применение Markdown форматирования"""
        import re
        
        # Выделяем ключевые термины
        response = re.sub(r'\b(важно|ключевой|основной|главный)\b', r'**\1**', response, flags=re.IGNORECASE)
        
        # Выделяем списки
        if '•' in response or '-' in response:
            lines = response.split('. ')
            formatted_lines = []
            for line in lines:
                if line.startswith('•') or line.startswith('-'):
                    formatted_lines.append(f"  {line}")
                else:
                    formatted_lines.append(line)
            response = '. '.join(formatted_lines)
        
        # Добавляем заголовки для разных типов запросов
        if query_type == 'definition':
            if use_emoji:
                response = f"🎯 **Определение:**\n{response}"
            else:
                response = f"**Определение:**\n{response}"
        elif query_type == 'process':
            if use_emoji:
                response = f"⚙️ **Процесс:**\n{response}"
            else:
                response = f"**Процесс:**\n{response}"
        elif query_type == 'comparison':
            if use_emoji:
                response = f"⚖️ **Сравнение:**\n{response}"
            else:
                response = f"**Сравнение:**\n{response}"
        
        return response

    def _add_logical_inferences(self, response: str, message: str, articles: List[Dict], context: Dict) -> str:
        """Добавление логических выводов и додумывания"""
        import random
        
        # Анализируем контекст для добавления логических выводов
        inferences = []
        
        # Если говорим о программировании, добавляем практические советы
        if any('программирование' in article['text'].lower() or 'код' in article['text'].lower() for article in articles):
            programming_tips = [
                "💡 **Совет:** Попробуйте начать с простых примеров и постепенно усложняйте задачи!",
                "🚀 **Рекомендация:** Изучайте документацию и практикуйтесь на реальных проектах!",
                "📚 **Полезно:** Присоединяйтесь к сообществам разработчиков для обмена опытом!"
            ]
            inferences.append(random.choice(programming_tips))
        
        # Если говорим о науке, добавляем исследовательские выводы
        if any('исследование' in article['text'].lower() or 'эксперимент' in article['text'].lower() for article in articles):
            science_inferences = [
                "🔬 **Интересный факт:** Это направление активно развивается в современной науке!",
                "📊 **Статистика:** Подобные исследования проводятся во многих лабораториях мира!",
                "🌍 **Перспективы:** Эта область имеет большой потенциал для будущих открытий!"
            ]
            inferences.append(random.choice(science_inferences))
        
        # Если говорим о бизнесе, добавляем практические рекомендации
        if any('бизнес' in article['text'].lower() or 'компания' in article['text'].lower() for article in articles):
            business_inferences = [
                "💼 **Практический совет:** Многие компании уже успешно применяют эти принципы!",
                "📈 **Тренд:** Это направление становится все более популярным в бизнесе!",
                "🎯 **Стратегия:** Рекомендуется постепенное внедрение для лучших результатов!"
            ]
            inferences.append(random.choice(business_inferences))
        
        # Добавляем общие логические выводы на основе контекста
        if context.get('conversation_history'):
            history = context['conversation_history']
            if len(history) > 2:
                # Если пользователь задает много вопросов, предлагаем помощь
                if len(history) % 3 == 0:
                    inferences.append("🤝 **Кстати:** Если у вас есть еще вопросы, я готов помочь! Просто спрашивайте!")
        
        # Добавляем выводы к ответу
        if inferences:
            response += "\n\n" + "\n".join(inferences)
        
        return response
    
    def _update_global_memory(self, message_tokens: List[str], query_type: str, context: Dict):
        """Обновляет глобальную память"""
        # Обновляем частые темы
        for token in message_tokens:
            if len(token) > 3:
                self.global_memory['frequent_topics'][token] += 1
        
        # Обновляем паттерны беседы
        self.global_memory['conversation_patterns'][query_type] += 1
        
        # Обновляем время
        self.global_memory['last_updated'] = datetime.now().isoformat()
    
    def _is_greeting(self, message: str) -> bool:
        """Проверка на приветствие"""
        greetings = {'привет', 'здравствуй', 'добрый день', 'доброе утро', 'добрый вечер', 'hi', 'hello'}
        return any(greeting in message for greeting in greetings)
    
    def _is_farewell(self, message: str) -> bool:
        """Проверка на прощание"""
        farewells = {'пока', 'до свидания', 'до встречи', 'прощай', 'bye', 'goodbye'}
        return any(farewell in message for farewell in farewells)
    
    def _handle_greeting(self, context: Dict, knowledge_base: Dict) -> str:
        """Обработка приветствия"""
        style = knowledge_base.get('conversation_style', 'friendly')
        style_config = self.conversation_styles[style]
        
        greeting = style_config['greeting']
        
        # Добавляем информацию о знаниях
        article_count = knowledge_base['article_count']
        topics = list(knowledge_base['topic_index'].keys())[:3]
        compression_ratio = knowledge_base['compression_stats']['compression_ratio']
        
        if topics:
            greeting += f" Я обучен на {article_count} статьях по темам: {', '.join(topics)}. "
        
        greeting += f"База знаний сжата на {int((1 - compression_ratio) * 100)}% для экономии памяти! "
        greeting += "Задавайте любые вопросы! 😊"
        
        return greeting
    
    def _handle_farewell(self, context: Dict, knowledge_base: Dict) -> str:
        """Обработка прощания"""
        style = knowledge_base.get('conversation_style', 'friendly')
        style_config = self.conversation_styles[style]
        
        farewell = random.choice(self.conversation_patterns['farewells'])
        
        # Добавляем статистику беседы
        message_count = context.get('message_count', 0)
        topics_discussed = len(context.get('topics_discussed', set()))
        
        if message_count > 0:
            farewell += f" Мы обменялись {message_count} сообщениями, обсудили {topics_discussed} тем. "
        
        farewell += "Буду рад помочь снова! 👋"
        
        return farewell
    
    def _handle_no_information(self, context: Dict, knowledge_base: Dict) -> str:
        """Обработка отсутствия информации"""
        style = knowledge_base.get('conversation_style', 'friendly')
        
        if style == 'professional':
            response = "К сожалению, у меня нет информации по этому вопросу. "
        else:
            response = random.choice(self.conversation_patterns['not_found'])
        
        # Предлагаем альтернативы
        topics = list(knowledge_base['topic_index'].keys())[:3]
        if topics:
            response += f"Могу рассказать о: {', '.join(topics)}. "
        
        response += "Или добавьте больше статей для обучения! 📚"
        
        return response
    
    def _analyze_query_type(self, message: str) -> str:
        """УЛУЧШЕННЫЙ анализ типа запроса с контекстным пониманием"""
        message_lower = message.lower()
        tokens = self.tokenize(message_lower)
        
        # Алгоритм 1: Анализ вопросительных слов
        question_patterns = {
            'definition': ['что', 'кто', 'что такое', 'кто такой', 'определение', 'означает'],
            'process': ['как', 'почему', 'зачем', 'каким образом', 'пошагово', 'алгоритм'],
            'location': ['где', 'откуда', 'куда', 'местоположение', 'адрес'],
            'time': ['когда', 'сколько', 'длительность', 'время', 'период'],
            'description': ['какой', 'какая', 'какие', 'описание', 'характеристика'],
            'comparison': ['чем отличается', 'сравнение', 'разница', 'против', 'лучше', 'хуже'],
            'example': ['пример', 'примеры', 'иллюстрация', 'демонстрация'],
            'advantage': ['плюсы', 'преимущества', 'достоинства', 'сильные стороны'],
            'disadvantage': ['минусы', 'недостатки', 'слабые стороны', 'проблемы']
        }
        
        # Проверяем паттерны
        for query_type, patterns in question_patterns.items():
            if any(pattern in message_lower for pattern in patterns):
                return query_type
        
        # Алгоритм 2: Анализ ключевых фраз
        phrase_patterns = {
            'explanation': ['расскажи', 'объясни', 'поясни', 'раскрой', 'опиши подробно'],
            'search': ['найди', 'поиск', 'ищи', 'найти информацию'],
            'tutorial': ['обучение', 'учебник', 'курс', 'изучение', 'мастер-класс'],
            'review': ['обзор', 'отзыв', 'рецензия', 'анализ', 'оценка'],
            'prediction': ['будущее', 'прогноз', 'перспективы', 'развитие', 'тренды']
        }
        
        for query_type, patterns in phrase_patterns.items():
            if any(pattern in message_lower for pattern in patterns):
                return query_type
        
        # Алгоритм 3: Анализ контекста
        if len(tokens) <= 3:
            # Короткие запросы - скорее всего поиск или определение
            if any(word in message_lower for word in ['что', 'как', 'где']):
                return 'definition'
            else:
                return 'search'
        
        # Алгоритм 4: Анализ структуры предложения
        if '?' in message:
            # Вопросительное предложение
            if any(word in message_lower for word in ['что', 'кто', 'что такое']):
                return 'definition'
            elif any(word in message_lower for word in ['как', 'почему', 'зачем']):
                return 'process'
            elif any(word in message_lower for word in ['где', 'когда']):
                return 'location'
        
        # По умолчанию
        return 'general'
    
    def get_model_info(self, model_id: str) -> Dict:
        """Получение информации о модели"""
        if model_id not in self.ai_models:
            return None
        
        model_data = self.ai_models[model_id]
        knowledge_base = model_data.get('knowledge_base', {})
        context = self.conversation_contexts.get(model_id, {})
        
        return {
            'model_id': model_id,
            'article_count': model_data.get('article_count', 0),
            'total_words': knowledge_base.get('total_words', 0),
            'top_keywords': model_data.get('global_keywords', [])[:10],
            'topics': list(knowledge_base.get('topic_index', {}).keys())[:5],
            'conversation_style': model_data.get('conversation_style', 'friendly'),
            'created_at': knowledge_base.get('created_at', ''),
            'compression_stats': knowledge_base.get('compression_stats', {}),
            'conversation_stats': {
                'message_count': context.get('message_count', 0),
                'topics_discussed': len(context.get('topics_discussed', set())),
                'conversation_start': context.get('conversation_start', ''),
                'user_interests': dict(context.get('user_interests', {}).most_common(5))
            }
        }
    
    def save_models(self):
        """Сохранение моделей на диск с сжатием"""
        try:
            # Создаем папку для моделей если её нет
            os.makedirs('models', exist_ok=True)
            
            # Сохраняем модели
            models_data = {
                'models': self.ai_models,
                'contexts': self.conversation_contexts,
                'global_memory': self.global_memory,
                'version': '2.0',
                'saved_at': datetime.now().isoformat()
            }
            
            # Сохраняем в сжатом виде
            with gzip.open('models/ai_models_advanced_v2.pkl.gz', 'wb') as f:
                pickle.dump(models_data, f)
            
            # Также сохраняем в JSON для читаемости
            with open('models/ai_models_info.json', 'w', encoding='utf-8') as f:
                json.dump({
                    'model_count': len(self.ai_models),
                    'global_memory': {
                        'frequent_topics': dict(self.global_memory['frequent_topics']),
                        'conversation_patterns': dict(self.global_memory['conversation_patterns']),
                        'knowledge_gaps': list(self.global_memory['knowledge_gaps']),
                        'last_updated': self.global_memory['last_updated']
                    },
                    'version': '2.0',
                    'saved_at': datetime.now().isoformat()
                }, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            print(f"Ошибка сохранения моделей: {e}")
    
    def load_models(self):
        """Загрузка моделей с диска"""
        try:
            # Пробуем загрузить сжатую версию
            if os.path.exists('models/ai_models_advanced_v2.pkl.gz'):
                with gzip.open('models/ai_models_advanced_v2.pkl.gz', 'rb') as f:
                    data = pickle.load(f)
                    self.ai_models = data.get('models', {})
                    self.conversation_contexts = data.get('contexts', {})
                    self.global_memory = data.get('global_memory', self.global_memory)
                    print(f"✅ Загружено {len(self.ai_models)} моделей (версия {data.get('version', '1.0')})")
            # Fallback на старую версию
            elif os.path.exists('ai_models_advanced.pkl'):
                with open('ai_models_advanced.pkl', 'rb') as f:
                    data = pickle.load(f)
                    self.ai_models = data.get('models', {})
                    self.conversation_contexts = data.get('contexts', {})
                    print(f"✅ Загружено {len(self.ai_models)} моделей (старая версия)")
        except Exception as e:
            print(f"Ошибка загрузки моделей: {e}")
            self.ai_models = {}
            self.conversation_contexts = {}
    
    def delete_model(self, model_id: str) -> bool:
        """Удаление модели"""
        if model_id in self.ai_models:
            del self.ai_models[model_id]
            if model_id in self.conversation_contexts:
                del self.conversation_contexts[model_id]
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
    
    def get_conversation_history(self, model_id: str) -> List[Dict]:
        """Получение истории беседы"""
        if model_id in self.conversation_contexts:
            return self.conversation_contexts[model_id].get('messages', [])
        return []
    
    def clear_conversation_history(self, model_id: str) -> bool:
        """Очистка истории беседы"""
        if model_id in self.conversation_contexts:
            self.conversation_contexts[model_id]['messages'] = []
            self.conversation_contexts[model_id]['topics_discussed'] = set()
            self.conversation_contexts[model_id]['message_count'] = 0
            self.conversation_contexts[model_id]['user_interests'] = Counter()
            self.save_models()
            return True
        return False
    
    def get_global_memory_stats(self) -> Dict:
        """Получение статистики глобальной памяти"""
        return {
            'frequent_topics': dict(self.global_memory['frequent_topics'].most_common(10)),
            'conversation_patterns': dict(self.global_memory['conversation_patterns'].most_common(5)),
            'knowledge_gaps': list(self.global_memory['knowledge_gaps']),
            'last_updated': self.global_memory['last_updated']
        }
    
    def _get_knowledge_base_info(self, knowledge_base: Dict) -> str:
        """Получение подробной информации о базе знаний"""
        articles = knowledge_base.get('compressed_articles', [])
        total_articles = len(articles)
        
        if total_articles == 0:
            return "📚 **База знаний пуста!**\n\nДобавьте статьи в разделе 'Обучение' для создания базы знаний! 📖"
        
        # Анализируем статьи
        article_stats = []
        total_words = 0
        topics = set()
        
        for i, article in enumerate(articles):
            # Распаковываем статью для анализа
            text = self.decompress_article(article)
            word_count = len(text.split())
            total_words += word_count
            
            # Определяем тему статьи
            topic = self._identify_article_topic(text)
            topics.add(topic)
            
            # Получаем ключевые слова
            keywords = article.get('keywords', [])
            top_keywords = keywords[:5] if keywords else []
            
            article_stats.append({
                'index': i + 1,
                'title': article.get('title', f'Статья {i + 1}'),
                'word_count': word_count,
                'topic': topic,
                'keywords': top_keywords,
                'quality_score': article.get('quality_score', 0)
            })
        
        # Сортируем по количеству слов
        article_stats.sort(key=lambda x: x['word_count'], reverse=True)
        
        # Формируем отчет
        report = f"📚 **База знаний ИИ**\n\n"
        report += f"📊 **Общая статистика:**\n"
        report += f"• Всего статей: **{total_articles}**\n"
        report += f"• Общее количество слов: **{total_words:,}**\n"
        report += f"• Среднее слов на статью: **{total_words // total_articles:,}**\n"
        report += f"• Темы: **{', '.join(sorted(topics))}**\n"
        report += f"• Сжатие данных: **{int((1 - knowledge_base.get('compression_stats', {}).get('compression_ratio', 0)) * 100)}%**\n\n"
        
        report += f"📋 **Детальная информация по статьям:**\n"
        for stat in article_stats[:10]:  # Показываем топ-10 статей
            report += f"**{stat['index']}. {stat['title']}**\n"
            report += f"   📝 Слов: {stat['word_count']:,} | 🏷️ Тема: {stat['topic']} | ⭐ Качество: {stat['quality_score']:.2f}\n"
            if stat['keywords']:
                report += f"   🔑 Ключевые слова: {', '.join(stat['keywords'][:3])}\n"
            report += "\n"
        
        if total_articles > 10:
            report += f"... и еще **{total_articles - 10}** статей\n\n"
        
        # Добавляем рекомендации
        report += f"💡 **Рекомендации:**\n"
        if total_articles < 5:
            report += f"• Добавьте больше статей для лучшего обучения\n"
        if len(topics) < 3:
            report += f"• Разнообразьте темы статей\n"
        
        avg_quality = sum(stat['quality_score'] for stat in article_stats) / total_articles
        if avg_quality < 0.6:
            report += f"• Статьи имеют низкое качество, добавьте более информативные тексты\n"
        
        report += f"\n🎯 **Готов к общению!** Задавайте любые вопросы по изученным темам!"
        
        return report
    
    def _identify_article_topic(self, text: str, title: str = "") -> str:
        """Определение темы статьи"""
        text_lower = text.lower()
        title_lower = title.lower() if title else ""
        
        topic_patterns = {
            'Программирование': ['python', 'код', 'программирование', 'разработка', 'функция', 'класс', 'алгоритм'],
            'Веб-разработка': ['веб', 'сайт', 'html', 'css', 'javascript', 'фронтенд', 'бэкенд', 'api'],
            'Базы данных': ['база данных', 'sql', 'nosql', 'запрос', 'таблица', 'индекс'],
            'Искусственный интеллект': ['искусственный интеллект', 'машинное обучение', 'нейронная сеть', 'алгоритм'],
            'Наука': ['исследование', 'эксперимент', 'теория', 'научный', 'анализ'],
            'Бизнес': ['бизнес', 'компания', 'стартап', 'маркетинг', 'экономика'],
            'Технологии': ['технология', 'инновация', 'система', 'платформа', 'решение']
        }
        
        for topic, keywords in topic_patterns.items():
            if any(keyword in text_lower or keyword in title_lower for keyword in keywords):
                return topic
        
        return 'Общие знания'
    
    def _analyze_learning_patterns(self, articles: List[Dict]) -> Dict:
        """Анализ паттернов обучения из статей"""
        learning_insights = {
            'knowledge_domains': {},
            'difficulty_distribution': {},
            'concept_relationships': {},
            'learning_progression': {},
            'practical_applications': [],
            'common_misconceptions': [],
            'prerequisites': set(),
            'advanced_topics': set()
        }
        
        # Анализируем каждую статью
        for article in articles:
            text = article.get('text', '')
            title = article.get('title', '')
            
            # Определяем домен знаний
            domain = self._identify_knowledge_domain(text, title)
            learning_insights['knowledge_domains'][domain] = learning_insights['knowledge_domains'].get(domain, 0) + 1
            
            # Анализируем сложность
            difficulty = self._assess_learning_difficulty(text)
            learning_insights['difficulty_distribution'][difficulty] = learning_insights['difficulty_distribution'].get(difficulty, 0) + 1
            
            # Извлекаем концепции
            concepts = self._extract_learning_concepts(text)
            for concept in concepts:
                if concept not in learning_insights['concept_relationships']:
                    learning_insights['concept_relationships'][concept] = []
                learning_insights['concept_relationships'][concept].append(title)
            
            # Анализируем практические применения
            applications = self._extract_practical_applications(text)
            learning_insights['practical_applications'].extend(applications)
            
            # Ищем предварительные требования
            prereqs = self._extract_prerequisites(text)
            learning_insights['prerequisites'].update(prereqs)
            
            # Ищем продвинутые темы
            advanced = self._identify_advanced_topics(text)
            learning_insights['advanced_topics'].update(advanced)
        
        return learning_insights
    
    def _identify_knowledge_domain(self, text: str, title: str) -> str:
        """Определение домена знаний"""
        text_lower = text.lower()
        title_lower = title.lower()
        
        domains = {
            'Основы программирования': ['переменная', 'функция', 'цикл', 'условие', 'массив', 'строка'],
            'Объектно-ориентированное программирование': ['класс', 'объект', 'наследование', 'полиморфизм', 'инкапсуляция'],
            'Алгоритмы и структуры данных': ['алгоритм', 'сортировка', 'поиск', 'дерево', 'граф', 'хеш'],
            'Веб-разработка': ['html', 'css', 'javascript', 'веб', 'сайт', 'браузер'],
            'Базы данных': ['sql', 'база данных', 'таблица', 'запрос', 'индекс'],
            'Машинное обучение': ['машинное обучение', 'нейронная сеть', 'алгоритм', 'модель', 'обучение'],
            'Системное администрирование': ['система', 'сервер', 'сеть', 'безопасность', 'конфигурация'],
            'Мобильная разработка': ['мобильное', 'приложение', 'android', 'ios', 'смартфон']
        }
        
        for domain, keywords in domains.items():
            if any(keyword in text_lower or keyword in title_lower for keyword in keywords):
                return domain
        
        return 'Общие знания'
    
    def _assess_learning_difficulty(self, text: str) -> str:
        """Оценка сложности обучения"""
        word_count = len(text.split())
        sentence_count = len(text.split('.'))
        avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0
        
        # Анализируем технические термины
        tech_terms = self._extract_technical_terms(text)
        tech_density = len(tech_terms) / word_count if word_count > 0 else 0
        
        # Определяем сложность
        if tech_density > 0.1 or avg_sentence_length > 25:
            return 'Продвинутый'
        elif tech_density > 0.05 or avg_sentence_length > 20:
            return 'Средний'
        else:
            return 'Начальный'
    
    def _extract_learning_concepts(self, text: str) -> List[str]:
        """Извлечение концепций обучения"""
        concepts = []
        text_lower = text.lower()
        
        concept_patterns = [
            r'\b(функция|метод|процедура)\b',
            r'\b(класс|объект|экземпляр)\b',
            r'\b(алгоритм|алгоритмизация)\b',
            r'\b(структура данных|массив|список)\b',
            r'\b(база данных|таблица|запрос)\b',
            r'\b(сеть|протокол|интерфейс)\b',
            r'\b(безопасность|шифрование|аутентификация)\b'
        ]
        
        for pattern in concept_patterns:
            matches = re.findall(pattern, text_lower)
            concepts.extend(matches)
        
        return list(set(concepts))
    
    def _extract_practical_applications(self, text: str) -> List[str]:
        """Извлечение практических применений"""
        applications = []
        text_lower = text.lower()
        
        application_patterns = [
            r'используется для\s+([^.]*)',
            r'применяется в\s+([^.]*)',
            r'позволяет\s+([^.]*)',
            r'дает возможность\s+([^.]*)',
            r'используется при\s+([^.]*)'
        ]
        
        for pattern in application_patterns:
            matches = re.findall(pattern, text_lower)
            applications.extend(matches)
        
        return applications
    
    def _extract_prerequisites(self, text: str) -> Set[str]:
        """Извлечение предварительных требований"""
        prereqs = set()
        text_lower = text.lower()
        
        prereq_patterns = [
            r'требуется знать\s+([^.]*)',
            r'необходимо понимать\s+([^.]*)',
            r'предварительно изучить\s+([^.]*)',
            r'базовые знания\s+([^.]*)',
            r'основы\s+([^.]*)'
        ]
        
        for pattern in prereq_patterns:
            matches = re.findall(pattern, text_lower)
            prereqs.update(matches)
        
        return prereqs
    
    def _identify_advanced_topics(self, text: str) -> Set[str]:
        """Определение продвинутых тем"""
        advanced_topics = set()
        text_lower = text.lower()
        
        advanced_patterns = [
            r'продвинутый\s+([^.]*)',
            r'сложный\s+([^.]*)',
            r'оптимизация\s+([^.]*)',
            r'архитектура\s+([^.]*)',
            r'масштабирование\s+([^.]*)'
        ]
        
        for pattern in advanced_patterns:
            matches = re.findall(pattern, text_lower)
            advanced_topics.update(matches)
        
        return advanced_topics

    # МЕХАНИЗМ ДООБУЧЕНИЯ
    def continuous_learn(self, model_name: str, user_message: str, ai_response: str, feedback_score: float = 1.0):
        """
        Механизм дообучения на основе обратной связи
        """
        if not self.continuous_learning['enabled']:
            return
        
        if model_name not in self.ai_models:
            return
        
        # Анализируем качество ответа
        response_quality = self._analyze_response_quality(user_message, ai_response)
        
        # Если качество ниже порога, адаптируем модель
        if response_quality < self.continuous_learning['adaptation_threshold']:
            self._adapt_model(model_name, user_message, ai_response, feedback_score)
        
        # Обновляем контекстную память
        self._update_contextual_memory(model_name, user_message, ai_response)
        
        # Сохраняем модель после дообучения
        self.save_models()
    
    def _analyze_response_quality(self, user_message: str, ai_response: str) -> float:
        """Анализирует качество ответа ИИ"""
        quality_score = 0.0
        
        # Проверяем релевантность
        user_keywords = set(re.findall(r'\b\w+\b', user_message.lower()))
        response_keywords = set(re.findall(r'\b\w+\b', ai_response.lower()))
        relevance = len(user_keywords & response_keywords) / max(len(user_keywords), 1)
        quality_score += relevance * 0.4
        
        # Проверяем длину ответа
        response_length = len(ai_response.split())
        if 10 <= response_length <= 200:
            quality_score += 0.3
        elif response_length > 200:
            quality_score += 0.2
        
        # Проверяем структуру ответа
        if any(header in ai_response for header in ['📖', '🔍', '💡', '📝', '🚀']):
            quality_score += 0.2
        
        # Проверяем наличие примеров
        if any(word in ai_response.lower() for word in ['например', 'пример', 'к примеру', 'скажем']):
            quality_score += 0.1
        
        return min(quality_score, 1.0)
    
    def _adapt_model(self, model_name: str, user_message: str, ai_response: str, feedback_score: float):
        """Адаптирует модель на основе обратной связи"""
        model = self.ai_models[model_name]
        
        # Извлекаем ключевые слова из сообщения пользователя
        user_keywords = self.extract_keywords(user_message)
        
        # Обновляем веса ключевых слов
        for keyword in user_keywords:
            if keyword in model['keyword_weights']:
                model['keyword_weights'][keyword] += self.continuous_learning['learning_rate'] * feedback_score
            else:
                model['keyword_weights'][keyword] = self.continuous_learning['learning_rate'] * feedback_score
        
        # Обновляем паттерны ответов
        if feedback_score > 0.5:
            self._update_response_patterns(model, user_message, ai_response)
    
    def _update_response_patterns(self, model: Dict, user_message: str, ai_response: str):
        """Обновляет паттерны ответов на основе успешных взаимодействий"""
        if 'response_patterns' not in model:
            model['response_patterns'] = []
        
        # Анализируем тип вопроса
        query_type = self._analyze_query_type(user_message)
        
        # Создаем новый паттерн
        pattern = {
            'query_type': query_type,
            'user_keywords': self.extract_keywords(user_message),
            'response_structure': self._analyze_response_structure(ai_response),
            'success_count': 1,
            'timestamp': datetime.now().isoformat()
        }
        
        # Добавляем или обновляем паттерн
        existing_pattern = None
        for p in model['response_patterns']:
            if p['query_type'] == query_type and len(set(p['user_keywords']) & set(pattern['user_keywords'])) > 0:
                existing_pattern = p
                break
        
        if existing_pattern:
            existing_pattern['success_count'] += 1
        else:
            model['response_patterns'].append(pattern)
    
    def _analyze_response_structure(self, response: str) -> Dict:
        """Анализирует структуру ответа"""
        structure = {
            'has_headers': any(header in response for header in ['📖', '🔍', '💡', '📝', '🚀']),
            'has_examples': any(word in response.lower() for word in ['например', 'пример', 'к примеру']),
            'has_suggestions': any(word in response.lower() for word in ['рекомендую', 'советую', 'стоит']),
            'length_category': 'short' if len(response.split()) < 50 else 'medium' if len(response.split()) < 150 else 'long'
        }
        return structure
    
    def _update_contextual_memory(self, model_name: str, user_message: str, ai_response: str):
        """Обновляет контекстную память модели"""
        if model_name not in self.conversation_contexts:
            self.conversation_contexts[model_name] = {}
        
        if 'conversation_history' not in self.conversation_contexts[model_name]:
            self.conversation_contexts[model_name]['conversation_history'] = []
        
        context_entry = {
            'user_message': user_message,
            'ai_response': ai_response,
            'timestamp': datetime.now().isoformat(),
            'keywords': self.extract_keywords(user_message)
        }
        
        self.conversation_contexts[model_name]['conversation_history'].append(context_entry)
        
        # Ограничиваем размер контекста
        max_context = self.continuous_learning['max_context_length']
        if len(self.conversation_contexts[model_name]['conversation_history']) > max_context:
            self.conversation_contexts[model_name]['conversation_history'] = self.conversation_contexts[model_name]['conversation_history'][-max_context:]

    # НОВЫЕ ФУНКЦИИ ДЛЯ УЛУЧШЕНИЯ ОТВЕТОВ

    def _enhance_response_with_inferences(self, response: str, message: str, context: Dict, knowledge_base: Dict) -> str:
        """Улучшение ответа с логическими выводами и додумыванием"""
        import random
        
        # Анализируем контекст беседы
        conversation_history = context.get('messages', [])
        user_interests = context.get('user_interests', Counter())
        
        # Определяем стиль общения
        style = knowledge_base.get('conversation_style', 'friendly')
        use_emoji = self.conversation_styles[style]['emoji']
        
        # Добавляем контекстные выводы
        contextual_additions = []
        
        # Если это не первый вопрос, добавляем связки
        if len(conversation_history) > 2:
            contextual_additions.append(self._get_contextual_connector(conversation_history, use_emoji))
        
        # Если пользователь интересуется определенной темой, добавляем связанную информацию
        if user_interests:
            top_interests = user_interests.most_common(3)
            if top_interests:
                contextual_additions.append(self._get_related_info_suggestion(top_interests, use_emoji))
        
        # Добавляем практические советы на основе темы
        practical_tips = self._get_practical_tips(message, knowledge_base, use_emoji)
        if practical_tips:
            contextual_additions.append(practical_tips)
        
        # Добавляем прогнозы и перспективы
        future_insights = self._get_future_insights(message, knowledge_base, use_emoji)
        if future_insights:
            contextual_additions.append(future_insights)
        
        # Объединяем все дополнения
        if contextual_additions:
            response += "\n\n" + "\n".join(contextual_additions)
        
        return response

    def _get_contextual_connector(self, conversation_history: List[Dict], use_emoji: bool) -> str:
        """Получение контекстной связки на основе истории беседы"""
        import random
        
        if len(conversation_history) < 4:
            return ""
        
        # Анализируем последние сообщения
        recent_messages = conversation_history[-4:]
        user_messages = [msg.get('user', '') for msg in recent_messages if 'user' in msg]
        
        if len(user_messages) >= 2:
            # Если пользователь задает много вопросов, предлагаем помощь
            if use_emoji:
                return "🤝 **Кстати:** Если у вас есть еще вопросы по этой теме, я готов помочь! Просто спрашивайте! 💬"
            else:
                return "**Кстати:** Если у вас есть еще вопросы по этой теме, я готов помочь! Просто спрашивайте!"
        
        return ""

    def _get_related_info_suggestion(self, top_interests: List[Tuple[str, int]], use_emoji: bool) -> str:
        """Предложение связанной информации на основе интересов пользователя"""
        import random
        
        if not top_interests:
            return ""
        
        main_interest = top_interests[0][0]
        
        suggestions = {
            'python': 'программированию на Python, веб-разработке, машинному обучению',
            'программирование': 'различным языкам программирования, алгоритмам, разработке',
            'алгоритм': 'структурам данных, оптимизации, сложности алгоритмов',
            'база': 'системам управления базами данных, SQL, NoSQL',
            'веб': 'фронтенд и бэкенд разработке, фреймворкам, API',
            'машинное': 'искусственному интеллекту, нейронным сетям, анализу данных'
        }
        
        suggestion = suggestions.get(main_interest.lower(), 'связанным темам')
        
        if use_emoji:
            return f"💡 **Интересно:** Возможно, вас также заинтересует {suggestion}! 🔍"
        else:
            return f"**Интересно:** Возможно, вас также заинтересует {suggestion}!"

    def _get_practical_tips(self, message: str, knowledge_base: Dict, use_emoji: bool) -> str:
        """Получение практических советов на основе темы"""
        import random
        
        message_lower = message.lower()
        
        tips = []
        
        # Советы по программированию
        if any(word in message_lower for word in ['python', 'программирование', 'код', 'разработка']):
            programming_tips = [
                "💻 **Практический совет:** Начните с простых проектов и постепенно усложняйте задачи!",
                "📚 **Рекомендация:** Изучайте документацию и практикуйтесь на реальных проектах!",
                "🚀 **Совет:** Присоединяйтесь к сообществам разработчиков для обмена опытом!"
            ]
            tips.append(random.choice(programming_tips))
        
        # Советы по обучению
        if any(word in message_lower for word in ['изучить', 'научиться', 'обучение', 'курс']):
            learning_tips = [
                "📖 **Совет по обучению:** Практика - лучший способ закрепить знания!",
                "🎯 **Рекомендация:** Ставьте конкретные цели и отслеживайте прогресс!",
                "⏰ **Совет:** Выделяйте регулярное время для изучения!"
            ]
            tips.append(random.choice(learning_tips))
        
        # Советы по бизнесу
        if any(word in message_lower for word in ['бизнес', 'компания', 'стартап', 'предприятие']):
            business_tips = [
                "💼 **Бизнес-совет:** Начните с анализа рынка и конкурентов!",
                "📈 **Рекомендация:** Разработайте четкий бизнес-план!",
                "🤝 **Совет:** Стройте сеть контактов в своей отрасли!"
            ]
            tips.append(random.choice(business_tips))
        
        if not use_emoji:
            # Убираем смайлики если не нужны
            tips = [tip.replace('💻 ', '').replace('📚 ', '').replace('🚀 ', '').replace('📖 ', '').replace('🎯 ', '').replace('⏰ ', '').replace('💼 ', '').replace('📈 ', '').replace('🤝 ', '') for tip in tips]
        
        return "\n".join(tips) if tips else ""

    def _get_future_insights(self, message: str, knowledge_base: Dict, use_emoji: bool) -> str:
        """Получение прогнозов и перспектив на основе темы"""
        import random
        
        message_lower = message.lower()
        
        insights = []
        
        # Прогнозы по технологиям
        if any(word in message_lower for word in ['python', 'искусственный интеллект', 'машинное обучение']):
            tech_insights = [
                "🔮 **Перспективы:** Эта технология активно развивается и имеет большое будущее!",
                "📊 **Тренд:** Интерес к этой области растет с каждым годом!",
                "🌍 **Прогноз:** В ближайшие годы эта сфера будет очень востребована!"
            ]
            insights.append(random.choice(tech_insights))
        
        # Прогнозы по бизнесу
        if any(word in message_lower for word in ['бизнес', 'рынок', 'экономика']):
            business_insights = [
                "📈 **Тренд:** Этот сегмент рынка показывает стабильный рост!",
                "🎯 **Перспективы:** Многие компании инвестируют в это направление!",
                "💡 **Прогноз:** В будущем эта область станет еще более важной!"
            ]
            insights.append(random.choice(business_insights))
        
        if not use_emoji:
            # Убираем смайлики если не нужны
            insights = [insight.replace('🔮 ', '').replace('📊 ', '').replace('🌍 ', '').replace('📈 ', '').replace('🎯 ', '').replace('💡 ', '') for insight in insights]
        
        return "\n".join(insights) if insights else ""
