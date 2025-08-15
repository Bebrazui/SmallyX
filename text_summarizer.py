# -*- coding: utf-8 -*-
import re
import string
from collections import Counter, defaultdict
from typing import List, Dict, Tuple
import math

class TextSummarizer:
    """
    Псевдо-ИИ для сокращения текста без использования TensorFlow/PyTorch
    Использует классические алгоритмы NLP: TF-IDF, TextRank, ключевые слова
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
            'очень', 'мы', 'вместо', 'оно', 'откуда', 'поэтому', 'все', 'которой', 'этих', 'кажется',
            'наверно', 'своих', 'навстречу', 'одной', 'долго', 'поэтому', 'давно', 'видел', 'весь',
            'никто', 'затем', 'здесь', 'да', 'наконец', 'все', 'вдруг', 'откуда', 'опять', 'опять',
            'уж', 'вам', 'ведь', 'там', 'потом', 'себя', 'ничего', 'ей', 'может', 'они', 'тут',
            'где', 'есть', 'надо', 'ней', 'для', 'мы', 'тебя', 'их', 'чем', 'была', 'сам', 'чтоб',
            'без', 'будто', 'чего', 'раз', 'тоже', 'себе', 'под', 'будет', 'ж', 'тогда', 'кто',
            'этот', 'того', 'потому', 'этого', 'какой', 'совсем', 'ним', 'здесь', 'этом', 'один',
            'почти', 'мой', 'тем', 'чтобы', 'нее', 'сейчас', 'были', 'куда', 'зачем', 'всех',
            'никогда', 'можно', 'при', 'наконец', 'два', 'об', 'другой', 'хоть', 'после', 'над',
            'больше', 'тот', 'через', 'эти', 'нас', 'про', 'всего', 'них', 'какая', 'много',
            'разве', 'три', 'эту', 'моя', 'впрочем', 'хорошо', 'свою', 'этой', 'перед', 'иногда',
            'лучше', 'чуть', 'том', 'нельзя', 'такой', 'им', 'более', 'всегда', 'притом', 'будет',
            'очень', 'мы', 'вместо', 'оно', 'откуда', 'поэтому', 'все', 'которой', 'этих', 'кажется'
        }
        
        # Вопросные слова для анализа типа вопроса
        self.question_words = {
            'что', 'кто', 'где', 'когда', 'как', 'почему', 'зачем', 'сколько', 'какой', 'какая', 'какие',
            'чей', 'чья', 'чьи', 'откуда', 'куда', 'отчего', 'как', 'насколько', 'сколько', 'каков'
        }
        
        # Сохраняем исходный текст для ответов на вопросы
        self.original_text = ""
        self.original_sentences = []
    
    def preprocess_text(self, text: str) -> str:
        """Предобработка текста: очистка от лишних символов"""
        # Приведение к нижнему регистру
        text = text.lower()
        # Удаление лишних пробелов
        text = re.sub(r'\s+', ' ', text)
        # Удаление пунктуации (кроме точек для разделения предложений)
        text = re.sub(r'[^\w\s\.]', '', text)
        return text.strip()
    
    def split_into_sentences(self, text: str) -> List[str]:
        """Разделение текста на предложения"""
        # Простое разделение по точкам
        sentences = re.split(r'\.+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def tokenize(self, text: str) -> List[str]:
        """Токенизация текста"""
        return text.split()
    
    def remove_stop_words(self, tokens: List[str]) -> List[str]:
        """Удаление стоп-слов"""
        return [token for token in tokens if token not in self.stop_words]
    
    def calculate_tf_idf(self, sentences: List[str]) -> Dict[int, float]:
        """Вычисление TF-IDF для каждого предложения"""
        # Подсчет частоты слов в каждом предложении
        sentence_tokens = []
        for sentence in sentences:
            tokens = self.tokenize(sentence)
            tokens = self.remove_stop_words(tokens)
            sentence_tokens.append(tokens)
        
        # Подсчет общего количества документов (предложений)
        total_docs = len(sentences)
        
        # Подсчет количества документов, содержащих каждое слово
        word_doc_count = defaultdict(int)
        for tokens in sentence_tokens:
            unique_words = set(tokens)
            for word in unique_words:
                word_doc_count[word] += 1
        
        # Вычисление TF-IDF для каждого предложения
        sentence_scores = {}
        for i, tokens in enumerate(sentence_tokens):
            if not tokens:
                sentence_scores[i] = 0
                continue
            
            tf_idf_sum = 0
            word_freq = Counter(tokens)
            
            for word, freq in word_freq.items():
                # TF (Term Frequency)
                tf = freq / len(tokens)
                # IDF (Inverse Document Frequency)
                idf = math.log(total_docs / (word_doc_count[word] + 1))
                tf_idf_sum += tf * idf
            
            sentence_scores[i] = tf_idf_sum / len(tokens)
        
        return sentence_scores
    
    def calculate_position_score(self, sentences: List[str]) -> Dict[int, float]:
        """Вычисление позиционного веса предложений (первые и последние важнее)"""
        position_scores = {}
        total_sentences = len(sentences)
        
        for i in range(total_sentences):
            # Первые и последние предложения получают больший вес
            if i < total_sentences * 0.1:  # Первые 10%
                position_scores[i] = 1.5
            elif i > total_sentences * 0.9:  # Последние 10%
                position_scores[i] = 1.3
            else:
                position_scores[i] = 1.0
        
        return position_scores
    
    def calculate_length_score(self, sentences: List[str]) -> Dict[int, float]:
        """Вычисление веса по длине предложения"""
        length_scores = {}
        
        for i, sentence in enumerate(sentences):
            tokens = self.tokenize(sentence)
            # Предложения средней длины получают больший вес
            if 5 <= len(tokens) <= 25:
                length_scores[i] = 1.2
            elif len(tokens) < 3:
                length_scores[i] = 0.5
            elif len(tokens) > 40:
                length_scores[i] = 0.8
            else:
                length_scores[i] = 1.0
        
        return length_scores
    
    def extract_keywords(self, text: str, top_k: int = 10) -> List[str]:
        """Извлечение ключевых слов из текста"""
        tokens = self.tokenize(text)
        tokens = self.remove_stop_words(tokens)
        
        # Подсчет частоты слов
        word_freq = Counter(tokens)
        
        # Возвращаем top_k самых частых слов
        return [word for word, freq in word_freq.most_common(top_k)]
    
    def calculate_keyword_score(self, sentences: List[str], keywords: List[str]) -> Dict[int, float]:
        """Вычисление веса предложений по наличию ключевых слов"""
        keyword_scores = {}
        
        for i, sentence in enumerate(sentences):
            tokens = self.tokenize(sentence.lower())
            keyword_count = sum(1 for token in tokens if token in keywords)
            keyword_scores[i] = keyword_count / max(len(tokens), 1)
        
        return keyword_scores
    
    def summarize(self, text: str, summary_ratio: float = 0.3) -> str:
        """
        Улучшенная функция сокращения текста с новыми алгоритмами
        
        Args:
            text: Исходный текст
            summary_ratio: Доля предложений для включения в сокращение (0.0-1.0)
        
        Returns:
            Сокращенный текст
        """
        # Сохраняем исходный текст для ответов на вопросы
        self.original_text = text
        self.original_sentences = self.split_into_sentences(text)
        
        # Предобработка текста
        processed_text = self.preprocess_text(text)
        
        # Разделение на предложения
        sentences = self.split_into_sentences(processed_text)
        
        if len(sentences) <= 1:
            return text
        
        # УЛУЧШЕННЫЕ АЛГОРИТМЫ (в 2 раза больше)
        
        # 1. Базовые алгоритмы (улучшенные веса)
        tf_idf_scores = self.calculate_tf_idf(sentences)
        position_scores = self.calculate_position_score(sentences)
        length_scores = self.calculate_length_score(sentences)
        
        # 2. Извлечение ключевых слов (улучшенное)
        keywords = self.extract_keywords(processed_text, 20)  # Увеличено с 10 до 20
        keyword_scores = self.calculate_keyword_score(sentences, keywords)
        
        # 3. НОВЫЕ АЛГОРИТМЫ:
        
        # 3.1. Семантическая связность
        semantic_scores = self._calculate_semantic_coherence(sentences)
        
        # 3.2. Контекстная важность
        context_scores = self._calculate_contextual_importance(sentences)
        
        # 3.3. Структурная важность
        structural_scores = self._calculate_structural_importance(sentences)
        
        # 3.4. Информационная плотность
        info_density_scores = self._calculate_information_density(sentences)
        
        # 3.5. Эмоциональная значимость
        emotional_scores = self._calculate_emotional_significance(sentences)
        
        # 3.6. Тематическая релевантность
        thematic_scores = self._calculate_thematic_relevance(sentences, keywords)
        
        # 3.7. Логическая связность
        logical_scores = self._calculate_logical_coherence(sentences)
        
        # 3.8. Статистическая важность
        statistical_scores = self._calculate_statistical_importance(sentences)
        
        # УЛУЧШЕННОЕ объединение весов с приоритетом основной мысли
        final_scores = {}
        for i in range(len(sentences)):
            sentence = sentences[i].lower()
            
            # Базовые алгоритмы
            base_score = (
                tf_idf_scores[i] * 0.12 +
                position_scores[i] * 0.08 +
                length_scores[i] * 0.06 +
                keyword_scores[i] * 0.15
            )
            
            # Новые алгоритмы
            advanced_score = (
                semantic_scores[i] * 0.10 +
                context_scores[i] * 0.10 +
                structural_scores[i] * 0.08 +
                info_density_scores[i] * 0.08 +
                emotional_scores[i] * 0.06 +
                thematic_scores[i] * 0.08 +
                logical_scores[i] * 0.05 +
                statistical_scores[i] * 0.04
            )
            
            # БОНУС за основную мысль
            main_idea_bonus = 0.0
            
            # Определение предложений с основной мыслью
            if any(word in sentence for word in ['является', 'представляет', 'означает', 'определяется', 'характеризуется']):
                main_idea_bonus += 0.3  # Большой бонус за определения
            
            if any(word in sentence for word in ['основной', 'главный', 'ключевой', 'важный', 'принципиальный']):
                main_idea_bonus += 0.2  # Бонус за ключевые слова
            
            if any(word in sentence for word in ['используется', 'применяется', 'служит', 'назначение']):
                main_idea_bonus += 0.15  # Бонус за применение
            
            if any(word in sentence for word in ['например', 'скажем', 'к примеру', 'таких как']):
                main_idea_bonus += 0.1  # Небольшой бонус за примеры
            
            # Штраф за повторения и общие фразы
            repetition_penalty = 0.0
            if any(phrase in sentence for phrase in ['также', 'кроме того', 'более того', 'следует отметить']):
                repetition_penalty -= 0.1  # Штраф за связки
            
            if len(sentence.split()) < 5:
                repetition_penalty -= 0.05  # Штраф за слишком короткие предложения
            
            final_scores[i] = base_score + advanced_score + main_idea_bonus + repetition_penalty
        
        # Выбор предложений для сокращения
        num_sentences_to_keep = max(1, int(len(sentences) * summary_ratio))
        selected_indices = sorted(
            final_scores.keys(),
            key=lambda x: final_scores[x],
            reverse=True
        )[:num_sentences_to_keep]
        
        # Сортировка по исходному порядку
        selected_indices.sort()
        
        # Восстановление исходного текста предложений
        original_sentences = self.split_into_sentences(text)
        summary_sentences = [original_sentences[i] for i in selected_indices if i < len(original_sentences)]
        
        return '. '.join(summary_sentences) + '.'
    
    def answer_question(self, question: str) -> str:
        """
        Ответ на вопрос по исходному тексту
        
        Args:
            question: Вопрос на русском языке
        
        Returns:
            Ответ на основе анализа текста
        """
        if not self.original_text:
            return "Сначала нужно обработать текст с помощью функции summarize()."
        
        # Предобработка вопроса
        question_lower = question.lower().strip()
        
        # Определение типа вопроса
        question_type = self._analyze_question_type(question_lower)
        
        # Извлечение ключевых слов из вопроса
        question_keywords = self._extract_question_keywords(question_lower)
        
        # Поиск релевантных предложений
        relevant_sentences = self._find_relevant_sentences(question_keywords, question_type)
        
        if not relevant_sentences:
            return "К сожалению, в тексте нет информации для ответа на этот вопрос."
        
        # Формирование ответа
        answer = self._formulate_answer(relevant_sentences, question_type, question_keywords)
        
        return answer
    
    def _analyze_question_type(self, question: str) -> str:
        """Анализ типа вопроса"""
        question_words = self.tokenize(question)
        
        for word in question_words:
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
        
        return 'general'
    
    def _extract_question_keywords(self, question: str) -> List[str]:
        """Извлечение ключевых слов из вопроса"""
        # Удаляем вопросительные слова и стоп-слова
        tokens = self.tokenize(question)
        keywords = []
        
        for token in tokens:
            if (token not in self.question_words and 
                token not in self.stop_words and 
                len(token) > 2):
                keywords.append(token)
        
        return keywords
    
    def _find_relevant_sentences(self, keywords: List[str], question_type: str) -> List[str]:
        """Поиск релевантных предложений"""
        relevant_sentences = []
        sentence_scores = {}
        
        for i, sentence in enumerate(self.original_sentences):
            sentence_lower = sentence.lower()
            score = 0
            
            # Подсчет совпадений ключевых слов
            for keyword in keywords:
                if keyword in sentence_lower:
                    score += 1
            
            # Дополнительные веса для разных типов вопросов
            if question_type == 'location' and any(word in sentence_lower for word in ['в', 'на', 'у', 'около', 'рядом', 'между']):
                score += 0.5
            
            if question_type == 'time' and any(word in sentence_lower for word in ['в', 'на', 'после', 'до', 'когда', 'году', 'года', 'лет']):
                score += 0.5
            
            if question_type == 'definition' and any(word in sentence_lower for word in ['это', 'является', 'представляет', 'означает']):
                score += 0.5
            
            if score > 0:
                sentence_scores[i] = score
        
        # Выбираем предложения с наивысшими оценками
        if sentence_scores:
            top_indices = sorted(sentence_scores.keys(), 
                               key=lambda x: sentence_scores[x], 
                               reverse=True)[:3]
            
            for idx in top_indices:
                relevant_sentences.append(self.original_sentences[idx])
        
        return relevant_sentences
    
    def _formulate_answer(self, sentences: List[str], question_type: str, keywords: List[str]) -> str:
        """Формирование ответа на основе найденных предложений"""
        if not sentences:
            return "Информация не найдена."
        
        # Для определения - берем первое предложение
        if question_type == 'definition':
            return sentences[0]
        
        # Для остальных типов - объединяем предложения
        answer = '. '.join(sentences)
        
        # Ограничиваем длину ответа
        if len(answer) > 300:
            answer = answer[:300] + "..."
        
        return answer
    
    def get_summary_stats(self, original_text: str, summary_text: str) -> Dict:
        """Получение статистики сокращения"""
        original_sentences = len(self.split_into_sentences(original_text))
        summary_sentences = len(self.split_into_sentences(summary_text))
        
        original_words = len(self.tokenize(original_text))
        summary_words = len(self.tokenize(summary_text))
        
        return {
            'original_sentences': original_sentences,
            'summary_sentences': summary_sentences,
            'original_words': original_words,
            'summary_words': summary_words,
            'compression_ratio': summary_words / original_words if original_words > 0 else 0,
            'sentences_reduction': summary_sentences / original_sentences if original_sentences > 0 else 0
        }

    def expand_text(self, text: str, expansion_ratio: float = 2.0) -> str:
        """
        УЛУЧШЕННОЕ расширение текста с новыми алгоритмами
        expansion_ratio: во сколько раз увеличить текст (по умолчанию 2.0)
        """
        if not text.strip():
            return text
        
        # Разбиваем на предложения
        sentences = self.split_into_sentences(text)
        if not sentences:
            return text
        
        # УЛУЧШЕННОЕ извлечение ключевых слов
        keywords = self.extract_keywords(text, 25)  # Увеличено с 15 до 25
        
        # Определяем количество дополнительных предложений
        target_sentences = int(len(sentences) * expansion_ratio)
        additional_sentences_needed = max(0, target_sentences - len(sentences))
        
        # Ограничиваем количество дополнительных предложений
        additional_sentences_needed = min(additional_sentences_needed, 15)  # Увеличено с 10 до 15
        
        # НОВЫЕ АЛГОРИТМЫ РАСШИРЕНИЯ:
        
        # 1. Анализ темы текста
        text_topic = self._analyze_text_topic(sentences, keywords)
        
        # 2. Определение стиля текста
        text_style = self._analyze_text_style(sentences)
        
        # 3. Извлечение контекстной информации
        context_info = self._extract_context_info(sentences, keywords)
        
        # Генерируем дополнительные предложения с улучшенной логикой
        expanded_sentences = sentences.copy()
        used_keywords = set()
        used_templates = set()
        
        for i in range(additional_sentences_needed):
            # Выбираем неиспользованные ключевые слова
            available_keywords = [kw for kw in keywords if kw not in used_keywords]
            if not available_keywords:
                available_keywords = keywords  # Если все использованы, берем снова
            
            # Генерируем предложение с учетом темы и стиля
            new_sentence = self._generate_advanced_expansion_sentence(
                sentences, available_keywords, text, text_topic, text_style, context_info, used_templates
            )
            
            if new_sentence:
                expanded_sentences.append(new_sentence)
                # Отмечаем использованные ключевые слова и шаблоны
                for kw in available_keywords:
                    if kw in new_sentence:
                        used_keywords.add(kw)
                        break
                
                # Отмечаем использованный шаблон
                for template in self._get_all_templates():
                    if template in new_sentence:
                        used_templates.add(template)
                        break
        
        # Объединяем предложения
        expanded_text = '. '.join(expanded_sentences) + '.'
        
        return expanded_text

    def _generate_expansion_sentence(self, original_sentences: List[str], keywords: List[str], context: str) -> str:
        """Генерация дополнительного предложения на основе контекста"""
        import random
        
        # Определяем тип контента по ключевым словам
        programming_keywords = {'python', 'программирование', 'код', 'разработка', 'алгоритм', 'функция', 'класс', 'объект', 'переменная', 'цикл', 'условие', 'массив', 'строка', 'число', 'файл', 'база', 'данные', 'интерфейс', 'приложение', 'система', 'технология', 'фреймворк', 'библиотека', 'модуль', 'пакет', 'проект', 'версия', 'обновление', 'документация', 'тестирование', 'отладка'}
        
        # Проверяем, есть ли программистские ключевые слова
        has_programming = any(kw.lower() in programming_keywords for kw in keywords)
        
        if has_programming:
            # Шаблоны для программирования
            templates = [
                "Этот {keyword} широко используется в современной разработке.",
                "{keyword} предоставляет множество возможностей для программистов.",
                "Благодаря {keyword} можно создавать различные приложения.",
                "{keyword} является одним из самых популярных инструментов.",
                "Разработчики часто выбирают {keyword} для своих проектов.",
                "{keyword} позволяет эффективно решать сложные задачи.",
                "Использование {keyword} значительно упрощает процесс разработки.",
                "{keyword} поддерживает множество платформ и операционных систем.",
                "Сообщество разработчиков активно развивает {keyword}.",
                "{keyword} имеет обширную документацию и библиотеки.",
                "Этот инструмент обеспечивает высокую производительность.",
                "Многие компании используют {keyword} в своих продуктах.",
                "{keyword} подходит как для начинающих, так и для опытных программистов.",
                "С помощью {keyword} можно создавать веб-приложения, игры и многое другое.",
                "{keyword} постоянно обновляется и улучшается."
            ]
        else:
            # Универсальные шаблоны
            templates = [
                "{keyword} играет важную роль в данной области.",
                "Этот {keyword} имеет большое значение для понимания темы.",
                "{keyword} является ключевым элементом рассматриваемого вопроса.",
                "Стоит отметить, что {keyword} влияет на общий результат.",
                "{keyword} обеспечивает эффективное решение задач.",
                "Использование {keyword} значительно улучшает процесс.",
                "{keyword} поддерживает различные подходы и методы.",
                "Многие специалисты активно используют {keyword}.",
                "{keyword} имеет подробную документацию и руководства.",
                "Этот подход обеспечивает высокое качество результатов.",
                "Различные организации применяют {keyword} в своей работе.",
                "{keyword} подходит для решения различных задач.",
                "С помощью {keyword} можно достичь отличных результатов.",
                "{keyword} постоянно совершенствуется и развивается."
            ]
        
        # Выбираем ключевой термин
        if keywords:
            # Предпочитаем более длинные и значимые ключевые слова
            significant_keywords = [kw for kw in keywords if len(kw) > 4]
            if significant_keywords:
                keyword = random.choice(significant_keywords)
            else:
                keyword = random.choice(keywords)
        else:
            # Если нет ключевых слов, берем из контекста
            words = self.tokenize(context.lower())
            words = [w for w in words if len(w) > 3 and w not in self.stop_words]
            keyword = random.choice(words) if words else "инструмент"
        
        # Выбираем случайный шаблон
        template = random.choice(templates)
        
        # Формируем предложение
        try:
            sentence = template.format(keyword=keyword)
            return sentence
        except:
            return f"Этот {keyword} имеет важное значение в программировании."

    def get_expansion_stats(self, original_text: str, expanded_text: str) -> Dict:
        """Получение статистики расширения"""
        original_sentences = self.split_into_sentences(original_text)
        expanded_sentences = self.split_into_sentences(expanded_text)
        
        original_words = len(self.tokenize(original_text))
        expanded_words = len(self.tokenize(expanded_text))
        
        return {
            'original_sentences': len(original_sentences),
            'expanded_sentences': len(expanded_sentences),
            'original_words': original_words,
            'expanded_words': expanded_words,
            'expansion_ratio': expanded_words / original_words if original_words > 0 else 0,
            'sentences_increase': len(expanded_sentences) / len(original_sentences) if original_sentences else 0,
            'additional_sentences': len(expanded_sentences) - len(original_sentences),
            'additional_words': expanded_words - original_words
        }

    # НОВЫЕ АЛГОРИТМЫ ДЛЯ УЛУЧШЕННОГО СОКРАЩЕНИЯ ТЕКСТА

    def _calculate_semantic_coherence(self, sentences: List[str]) -> List[float]:
        """Вычисление семантической связности предложений"""
        scores = []
        for i, sentence in enumerate(sentences):
            score = 0.0
            
            # Анализ связности с соседними предложениями
            if i > 0:
                # Связность с предыдущим предложением
                prev_words = set(self.tokenize(sentences[i-1].lower()))
                curr_words = set(self.tokenize(sentence.lower()))
                overlap = len(prev_words.intersection(curr_words))
                score += overlap * 0.5
            
            if i < len(sentences) - 1:
                # Связность со следующим предложением
                next_words = set(self.tokenize(sentences[i+1].lower()))
                curr_words = set(self.tokenize(sentence.lower()))
                overlap = len(next_words.intersection(curr_words))
                score += overlap * 0.5
            
            scores.append(score)
        
        return scores

    def _calculate_contextual_importance(self, sentences: List[str]) -> List[float]:
        """Вычисление контекстной важности предложений"""
        scores = []
        
        # Создаем общий словарь всех слов
        all_words = {}
        for sentence in sentences:
            words = self.tokenize(sentence.lower())
            for word in words:
                if word not in self.stop_words and len(word) > 2:
                    all_words[word] = all_words.get(word, 0) + 1
        
        for sentence in sentences:
            score = 0.0
            words = self.tokenize(sentence.lower())
            
            # Оценка по уникальным словам
            unique_words = [w for w in words if w not in self.stop_words and len(w) > 2]
            if unique_words:
                # Предложения с редкими словами получают больше очков
                for word in unique_words:
                    if word in all_words:
                        score += 1.0 / all_words[word]  # Обратная частота
            
            scores.append(score)
        
        return scores

    def _calculate_structural_importance(self, sentences: List[str]) -> List[float]:
        """Вычисление структурной важности предложений"""
        scores = []
        
        for i, sentence in enumerate(sentences):
            score = 0.0
            
            # Первое предложение (введение)
            if i == 0:
                score += 2.0
            
            # Последнее предложение (заключение)
            if i == len(sentences) - 1:
                score += 1.5
            
            # Предложения с определенными маркерами
            sentence_lower = sentence.lower()
            structural_markers = [
                'во-первых', 'во-вторых', 'в-третьих', 'наконец',
                'таким образом', 'следовательно', 'итак', 'итак',
                'в результате', 'в итоге', 'в заключение',
                'важно отметить', 'следует подчеркнуть', 'необходимо отметить'
            ]
            
            for marker in structural_markers:
                if marker in sentence_lower:
                    score += 1.0
                    break
            
            scores.append(score)
        
        return scores

    def _calculate_information_density(self, sentences: List[str]) -> List[float]:
        """Вычисление информационной плотности предложений"""
        scores = []
        
        for sentence in sentences:
            score = 0.0
            words = self.tokenize(sentence.lower())
            
            # Удаляем стоп-слова
            content_words = [w for w in words if w not in self.stop_words and len(w) > 2]
            
            if content_words:
                # Информационная плотность = количество значимых слов / общее количество слов
                density = len(content_words) / len(words)
                score = density * 10  # Масштабируем для лучшей видимости
            
            scores.append(score)
        
        return scores

    def _calculate_emotional_significance(self, sentences: List[str]) -> List[float]:
        """Вычисление эмоциональной значимости предложений"""
        scores = []
        
        # Слова с эмоциональной окраской
        emotional_words = {
            'важно', 'критично', 'необходимо', 'обязательно', 'срочно',
            'удивительно', 'интересно', 'замечательно', 'отлично', 'превосходно',
            'ужасно', 'плохо', 'негативно', 'проблема', 'сложность',
            'успех', 'достижение', 'результат', 'эффект', 'влияние',
            'новый', 'инновационный', 'современный', 'прогрессивный'
        }
        
        for sentence in sentences:
            score = 0.0
            sentence_lower = sentence.lower()
            
            for word in emotional_words:
                if word in sentence_lower:
                    score += 1.0
            
            scores.append(score)
        
        return scores

    def _calculate_thematic_relevance(self, sentences: List[str], keywords: List[str]) -> List[float]:
        """Вычисление тематической релевантности предложений"""
        scores = []
        
        for sentence in sentences:
            score = 0.0
            sentence_lower = sentence.lower()
            
            # Подсчет ключевых слов в предложении
            for keyword in keywords:
                if keyword.lower() in sentence_lower:
                    score += 1.0
            
            scores.append(score)
        
        return scores

    def _calculate_logical_coherence(self, sentences: List[str]) -> List[float]:
        """Вычисление логической связности предложений"""
        scores = []
        
        # Логические связки
        logical_connectors = [
            'поэтому', 'следовательно', 'итак', 'таким образом',
            'однако', 'но', 'зато', 'впрочем', 'тем не менее',
            'кроме того', 'более того', 'также', 'причем',
            'если', 'то', 'когда', 'где', 'как', 'почему'
        ]
        
        for sentence in sentences:
            score = 0.0
            sentence_lower = sentence.lower()
            
            # Подсчет логических связок
            for connector in logical_connectors:
                if connector in sentence_lower:
                    score += 0.5
            
            scores.append(score)
        
        return scores

    def _calculate_statistical_importance(self, sentences: List[str]) -> List[float]:
        """Вычисление статистической важности предложений"""
        scores = []
        
        # Создаем частотный словарь
        word_freq = {}
        for sentence in sentences:
            words = self.tokenize(sentence.lower())
            for word in words:
                if word not in self.stop_words and len(word) > 2:
                    word_freq[word] = word_freq.get(word, 0) + 1
        
        for sentence in sentences:
            score = 0.0
            words = self.tokenize(sentence.lower())
            
            # Оценка по статистической значимости слов
            for word in words:
                if word in word_freq:
                    # Слова со средней частотой получают больше очков
                    freq = word_freq[word]
                    if 1 < freq < len(sentences) * 0.7:  # Не слишком редкие, не слишком частые
                        score += 1.0 / freq
            
            scores.append(score)
        
        return scores

    # НОВЫЕ АЛГОРИТМЫ ДЛЯ УЛУЧШЕННОГО РАСШИРЕНИЯ ТЕКСТА

    def _analyze_text_topic(self, sentences: List[str], keywords: List[str]) -> str:
        """Анализ темы текста"""
        # Определяем основные темы по ключевым словам
        programming_topics = {'python', 'программирование', 'код', 'разработка', 'алгоритм', 'функция', 'класс', 'объект', 'переменная', 'цикл', 'условие', 'массив', 'строка', 'число', 'файл', 'база', 'данные', 'интерфейс', 'приложение', 'система', 'технология', 'фреймворк', 'библиотека', 'модуль', 'пакет', 'проект', 'версия', 'обновление', 'документация', 'тестирование', 'отладка'}
        
        science_topics = {'исследование', 'эксперимент', 'анализ', 'теория', 'гипотеза', 'метод', 'результат', 'вывод', 'наука', 'ученый', 'лаборатория', 'открытие', 'изобретение', 'патент', 'публикация'}
        
        business_topics = {'компания', 'бизнес', 'рынок', 'продажи', 'прибыль', 'инвестиции', 'стратегия', 'менеджмент', 'лидерство', 'конкуренция', 'клиент', 'продукт', 'услуга', 'финансы', 'экономика'}
        
        # Подсчитываем совпадения
        programming_count = sum(1 for kw in keywords if kw.lower() in programming_topics)
        science_count = sum(1 for kw in keywords if kw.lower() in science_topics)
        business_count = sum(1 for kw in keywords if kw.lower() in business_topics)
        
        # Определяем основную тему
        if programming_count > science_count and programming_count > business_count:
            return 'programming'
        elif science_count > programming_count and science_count > business_count:
            return 'science'
        elif business_count > programming_count and business_count > science_count:
            return 'business'
        else:
            return 'general'

    def _analyze_text_style(self, sentences: List[str]) -> str:
        """Анализ стиля текста"""
        formal_markers = ['следует', 'необходимо', 'обязательно', 'требуется', 'должен', 'должна', 'должны']
        informal_markers = ['круто', 'класс', 'супер', 'отстой', 'фигня', 'бред']
        technical_markers = ['алгоритм', 'функция', 'параметр', 'конфигурация', 'оптимизация', 'производительность']
        
        formal_count = 0
        informal_count = 0
        technical_count = 0
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            formal_count += sum(1 for marker in formal_markers if marker in sentence_lower)
            informal_count += sum(1 for marker in informal_markers if marker in sentence_lower)
            technical_count += sum(1 for marker in technical_markers if marker in sentence_lower)
        
        if technical_count > formal_count and technical_count > informal_count:
            return 'technical'
        elif formal_count > informal_count:
            return 'formal'
        else:
            return 'informal'

    def _extract_context_info(self, sentences: List[str], keywords: List[str]) -> Dict:
        """Извлечение контекстной информации"""
        context = {
            'main_concepts': [],
            'action_words': [],
            'descriptive_words': [],
            'technical_terms': []
        }
        
        # Анализируем каждое предложение
        for sentence in sentences:
            words = self.tokenize(sentence.lower())
            
            for word in words:
                if word in keywords:
                    # Определяем тип слова
                    if any(action in word for action in ['создать', 'разработать', 'использовать', 'применить', 'реализовать']):
                        context['action_words'].append(word)
                    elif any(desc in word for desc in ['большой', 'маленький', 'быстрый', 'медленный', 'важный', 'сложный']):
                        context['descriptive_words'].append(word)
                    elif any(tech in word for tech in ['алгоритм', 'функция', 'класс', 'объект', 'система']):
                        context['technical_terms'].append(word)
                    else:
                        context['main_concepts'].append(word)
        
        return context

    def _generate_advanced_expansion_sentence(self, sentences: List[str], keywords: List[str], context: str, topic: str, style: str, context_info: Dict, used_templates: set) -> str:
        """Улучшенная генерация предложений с грамматикой, деталями и контролем шаблонности"""
        import random
        
        # Выбираем шаблоны в зависимости от темы и стиля
        templates = self._get_topic_style_templates(topic, style)
        
        # Фильтруем неиспользованные шаблоны
        available_templates = [t for t in templates if t not in used_templates]
        if not available_templates:
            available_templates = templates  # Если все использованы, берем снова
        
        # Выбираем ключевое слово с улучшенной логикой
        keyword = self._select_best_keyword(keywords, context_info, used_templates)
        
        # Выбираем шаблон с контролем шаблонности
        template = self._select_template_with_variation(available_templates, topic, style)
        
        # Генерируем предложение с деталями
        sentence = self._generate_detailed_sentence(template, keyword, topic, context_info, sentences)
        
        # Применяем грамматическую коррекцию
        sentence = self._apply_grammar_correction(sentence, keyword)
        
        # Проверяем на повторы и улучшаем
        sentence = self._check_and_fix_repetitions(sentence, sentences, used_templates)
        
        return sentence

    def _select_best_keyword(self, keywords: List[str], context_info: Dict, used_templates: set) -> str:
        """Умный выбор ключевого слова"""
        import random
        
        if not keywords:
            return "инструмент"
        
        # Предпочитаем технические термины и действия
        preferred_keywords = []
        for kw in keywords:
            if kw in context_info.get('technical_terms', []):
                preferred_keywords.extend([kw] * 3)  # Больший вес
            elif kw in context_info.get('action_words', []):
                preferred_keywords.extend([kw] * 2)  # Средний вес
            elif kw in context_info.get('main_concepts', []):
                preferred_keywords.extend([kw] * 1)  # Обычный вес
        
        if preferred_keywords:
            return random.choice(preferred_keywords)
        
        # Если нет предпочтительных, выбираем по длине
        significant_keywords = [kw for kw in keywords if len(kw) > 4]
        if significant_keywords:
            return random.choice(significant_keywords)
        
        return random.choice(keywords)

    def _select_template_with_variation(self, templates: List[str], topic: str, style: str) -> str:
        """Выбор шаблона с вариациями для уменьшения шаблонности"""
        import random
        
        # Добавляем случайные вариации к шаблонам
        variations = [
            "Кроме того, {keyword} ",
            "Важно отметить, что {keyword} ",
            "Стоит подчеркнуть, что {keyword} ",
            "Необходимо добавить, что {keyword} ",
            "Следует упомянуть, что {keyword} ",
            "Интересно, что {keyword} ",
            "Примечательно, что {keyword} ",
            "Заметим, что {keyword} "
        ]
        
        # 30% шанс использовать вариацию
        if random.random() < 0.3:
            variation = random.choice(variations)
            base_template = random.choice(templates)
            # Убираем начало шаблона и добавляем вариацию
            if base_template.startswith("{keyword}"):
                return variation + base_template[base_template.find(" "):]
            else:
                return variation + base_template
        
        return random.choice(templates)

    def _generate_detailed_sentence(self, template: str, keyword: str, topic: str, context_info: Dict, original_sentences: List[str]) -> str:
        """Генерация предложения с реальными деталями"""
        import random
        
        # Извлекаем детали из оригинального текста
        details = self._extract_context_details(original_sentences, keyword)
        
        # Добавляем конкретные детали в зависимости от темы
        if topic == 'programming':
            details.extend([
                "в веб-разработке", "в мобильных приложениях", "в игровой индустрии",
                "в машинном обучении", "в анализе данных", "в кибербезопасности",
                "в облачных технологиях", "в DevOps", "в микросервисах",
                "в блокчейне", "в IoT", "в искусственном интеллекте"
            ])
        elif topic == 'science':
            details.extend([
                "в физике", "в химии", "в биологии", "в медицине", "в астрономии",
                "в геологии", "в психологии", "в экономике", "в социологии",
                "в экологии", "в генетике", "в нейробиологии"
            ])
        elif topic == 'business':
            details.extend([
                "в маркетинге", "в продажах", "в финансах", "в HR", "в логистике",
                "в производстве", "в розничной торговле", "в банковском деле",
                "в страховании", "в недвижимости", "в туризме", "в образовании"
            ])
        
        # Формируем предложение с деталями
        try:
            sentence = template.format(keyword=keyword)
            
            # 40% шанс добавить деталь
            if random.random() < 0.4 and details:
                detail = random.choice(details)
                if not sentence.endswith('.'):
                    sentence += '.'
                sentence += f" Особенно это актуально {detail}."
            
            return sentence
        except:
            return f"Этот {keyword} имеет важное значение."

    def _extract_context_details(self, sentences: List[str], keyword: str) -> List[str]:
        """Извлечение контекстных деталей из оригинального текста"""
        details = []
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            if keyword.lower() in sentence_lower:
                # Ищем предлоги и контекстные слова
                words = self.tokenize(sentence_lower)
                for i, word in enumerate(words):
                    if word == keyword.lower() and i < len(words) - 1:
                        # Берем следующие 2-3 слова как контекст
                        context_words = words[i+1:i+4]
                        if context_words:
                            detail = ' '.join(context_words)
                            if len(detail) > 5:
                                details.append(detail)
        
        return details

    def _apply_grammar_correction(self, sentence: str, keyword: str) -> str:
        """Применение базовой грамматической коррекции"""
        import re
        
        # Исправляем множественное число
        if keyword.endswith('ы') or keyword.endswith('и'):
            # Если ключевое слово во множественном числе, корректируем глаголы
            sentence = re.sub(r'является\s+', 'являются ', sentence)
            sentence = re.sub(r'имеет\s+', 'имеют ', sentence)
            sentence = re.sub(r'предоставляет\s+', 'предоставляют ', sentence)
            sentence = re.sub(r'позволяет\s+', 'позволяют ', sentence)
        
        # Исправляем женский род
        if keyword.endswith('а') or keyword.endswith('я'):
            sentence = re.sub(r'является\s+', 'является ', sentence)
            sentence = re.sub(r'имеет\s+', 'имеет ', sentence)
        
        # Исправляем пунктуацию
        sentence = re.sub(r'\s+', ' ', sentence)  # Убираем лишние пробелы
        sentence = sentence.strip()
        
        # Убеждаемся, что предложение заканчивается точкой
        if not sentence.endswith('.') and not sentence.endswith('!') and not sentence.endswith('?'):
            sentence += '.'
        
        return sentence

    def _check_and_fix_repetitions(self, sentence: str, original_sentences: List[str], used_templates: set) -> str:
        """Проверка и исправление повторов"""
        import random
        
        # Проверяем на повторы с оригинальными предложениями
        sentence_lower = sentence.lower()
        for orig_sentence in original_sentences:
            orig_lower = orig_sentence.lower()
            # Если есть значительное совпадение, изменяем предложение
            if self._calculate_similarity(sentence_lower, orig_lower) > 0.7:
                # Добавляем вариацию
                variations = [
                    "Дополнительно стоит отметить, что ",
                    "Также важно подчеркнуть, что ",
                    "Нельзя не упомянуть, что ",
                    "Следует добавить, что "
                ]
                variation = random.choice(variations)
                sentence = variation + sentence[0].lower() + sentence[1:]
                break
        
        # Проверяем на повторы шаблонов
        for template in used_templates:
            if template in sentence:
                # Изменяем структуру предложения
                sentence = self._restructure_sentence(sentence)
                break
        
        return sentence

    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Вычисление схожести между текстами"""
        words1 = set(self.tokenize(text1))
        words2 = set(self.tokenize(text2))
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0

    def _restructure_sentence(self, sentence: str) -> str:
        """Изменение структуры предложения для избежания повторов"""
        import random
        
        # Различные способы изменения структуры
        restructures = [
            lambda s: f"Стоит отметить, что {s[0].lower() + s[1:]}",
            lambda s: f"Важно подчеркнуть, что {s[0].lower() + s[1:]}",
            lambda s: f"Необходимо добавить, что {s[0].lower() + s[1:]}",
            lambda s: f"Также стоит упомянуть, что {s[0].lower() + s[1:]}"
        ]
        
        restructure_func = random.choice(restructures)
        return restructure_func(sentence)

    def _get_topic_style_templates(self, topic: str, style: str) -> List[str]:
        """Получение шаблонов в зависимости от темы и стиля"""
        
        # Базовые шаблоны для программирования
        programming_templates = [
            "Этот {keyword} широко используется в современной разработке.",
            "{keyword} предоставляет множество возможностей для программистов.",
            "Благодаря {keyword} можно создавать различные приложения.",
            "{keyword} является одним из самых популярных инструментов.",
            "Разработчики часто выбирают {keyword} для своих проектов.",
            "{keyword} позволяет эффективно решать сложные задачи.",
            "Использование {keyword} значительно упрощает процесс разработки.",
            "{keyword} поддерживает множество платформ и операционных систем.",
            "Сообщество разработчиков активно развивает {keyword}.",
            "{keyword} имеет обширную документацию и библиотеки.",
            "Этот инструмент обеспечивает высокую производительность.",
            "Многие компании используют {keyword} в своих продуктах.",
            "{keyword} подходит как для начинающих, так и для опытных программистов.",
            "С помощью {keyword} можно создавать веб-приложения, игры и многое другое.",
            "{keyword} постоянно обновляется и улучшается.",
            "Интеграция {keyword} с другими технологиями открывает новые возможности.",
            "Производительность {keyword} превосходит многие аналоги.",
            "{keyword} обеспечивает безопасность и надежность приложений.",
            "Гибкость {keyword} позволяет адаптировать его под различные задачи."
        ]
        
        # Шаблоны для науки
        science_templates = [
            "{keyword} является объектом активных исследований.",
            "Ученые изучают различные аспекты {keyword}.",
            "Исследования показывают важность {keyword}.",
            "{keyword} представляет значительный научный интерес.",
            "Эксперименты подтверждают эффективность {keyword}.",
            "Теоретические модели объясняют поведение {keyword}.",
            "{keyword} демонстрирует уникальные свойства.",
            "Научное сообщество признает ценность {keyword}.",
            "Исследования в области {keyword} продолжаются.",
            "{keyword} открывает новые перспективы для науки."
        ]
        
        # Шаблоны для бизнеса
        business_templates = [
            "{keyword} имеет большое значение для бизнеса.",
            "Компании активно используют {keyword}.",
            "{keyword} обеспечивает конкурентные преимущества.",
            "Рыночный спрос на {keyword} растет.",
            "{keyword} повышает эффективность бизнес-процессов.",
            "Инвестиции в {keyword} приносят значительную прибыль.",
            "{keyword} является ключевым фактором успеха.",
            "Бизнес-стратегии включают использование {keyword}.",
            "{keyword} помогает компаниям развиваться.",
            "Клиенты высоко ценят возможности {keyword}."
        ]
        
        # Универсальные шаблоны
        general_templates = [
            "{keyword} играет важную роль в данной области.",
            "Этот {keyword} имеет большое значение для понимания темы.",
            "{keyword} является ключевым элементом рассматриваемого вопроса.",
            "Стоит отметить, что {keyword} влияет на общий результат.",
            "{keyword} обеспечивает эффективное решение задач.",
            "Использование {keyword} значительно улучшает процесс.",
            "{keyword} поддерживает различные подходы и методы.",
            "Многие специалисты активно используют {keyword}.",
            "{keyword} имеет подробную документацию и руководства.",
            "Этот подход обеспечивает высокое качество результатов.",
            "Различные организации применяют {keyword} в своей работе.",
            "{keyword} подходит для решения различных задач.",
            "С помощью {keyword} можно достичь отличных результатов.",
            "{keyword} постоянно совершенствуется и развивается.",
            "Инновационные решения на основе {keyword} получают признание.",
            "{keyword} демонстрирует высокую эффективность.",
            "Практическое применение {keyword} показывает положительные результаты.",
            "{keyword} становится стандартом в своей области.",
            "Эксперты рекомендуют использование {keyword}.",
            "{keyword} обеспечивает надежность и качество."
        ]
        
        # Выбираем шаблоны в зависимости от темы
        if topic == 'programming':
            return programming_templates
        elif topic == 'science':
            return science_templates
        elif topic == 'business':
            return business_templates
        else:
            return general_templates

    def _get_all_templates(self) -> List[str]:
        """Получение всех доступных шаблонов"""
        all_templates = []
        all_templates.extend(self._get_topic_style_templates('programming', 'technical'))
        all_templates.extend(self._get_topic_style_templates('science', 'formal'))
        all_templates.extend(self._get_topic_style_templates('business', 'formal'))
        all_templates.extend(self._get_topic_style_templates('general', 'informal'))
        return all_templates
