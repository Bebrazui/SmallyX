# 🚀 Руководство по развертыванию SmallyX на Vercel

## 📋 Предварительные требования

### 1. Аккаунты
- ✅ **GitHub аккаунт** - для хранения кода
- ✅ **Vercel аккаунт** - для развертывания (можно войти через GitHub)

### 2. Локальная подготовка
- ✅ **Python 3.9+** установлен
- ✅ **Git** установлен
- ✅ **Node.js** (для Vercel CLI, опционально)

## 🔧 Шаг 1: Подготовка проекта

### Проверка файлов
Убедитесь, что у вас есть все необходимые файлы:

```
SmallyX/
├── app.py                 # ✅ Flask приложение
├── text_summarizer.py     # ✅ Алгоритмы обработки текста
├── ai_trainer.py          # ✅ Базовый AI trainer
├── ai_trainer_advanced.py # ✅ Продвинутый AI trainer
├── requirements.txt       # ✅ Зависимости Python
├── vercel.json           # ✅ Конфигурация Vercel
├── runtime.txt           # ✅ Версия Python
├── .gitignore           # ✅ Исключения Git
├── templates/
│   └── index.html       # ✅ Веб-интерфейс
├── README.md            # ✅ Документация
└── DEPLOYMENT.md        # ✅ Это руководство
```

### Запуск тестов
```bash
py test_vercel.py
```
**Ожидаемый результат:** `🎉 Все тесты пройдены! Проект готов к развертыванию на Vercel`

## 📦 Шаг 2: Создание GitHub репозитория

### 2.1 Создание репозитория
1. Перейдите на [github.com](https://github.com)
2. Нажмите "New repository"
3. Название: `SmallyX`
4. Описание: `Псевдо-ИИ для обработки текста без глубокого обучения`
5. Выберите "Public" или "Private"
6. **НЕ** ставьте галочки на README, .gitignore, license
7. Нажмите "Create repository"

### 2.2 Загрузка кода
```bash
# В папке проекта
git init
git add .
git commit -m "Initial commit: SmallyX ready for Vercel deployment"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/SmallyX.git
git push -u origin main
```

## 🌐 Шаг 3: Развертывание на Vercel

### Вариант A: Через веб-интерфейс (Рекомендуется)

#### 3.1 Подключение к Vercel
1. Перейдите на [vercel.com](https://vercel.com)
2. Нажмите "Continue with GitHub"
3. Авторизуйтесь через GitHub

#### 3.2 Создание проекта
1. Нажмите "New Project"
2. Найдите и выберите репозиторий `SmallyX`
3. Нажмите "Import"

#### 3.3 Настройка проекта
```
Framework Preset: Other
Root Directory: ./ (оставьте пустым)
Build Command: (оставьте пустым)
Output Directory: (оставьте пустым)
Install Command: pip install -r requirements.txt
```

#### 3.4 Переменные окружения
Добавьте в раздел "Environment Variables":
```
FLASK_ENV=production
FLASK_DEBUG=false
```

#### 3.5 Развертывание
1. Нажмите "Deploy"
2. Дождитесь завершения сборки (2-3 минуты)

### Вариант B: Через Vercel CLI

#### 3.1 Установка CLI
```bash
npm i -g vercel
```

#### 3.2 Вход в аккаунт
```bash
vercel login
```

#### 3.3 Развертывание
```bash
vercel
```

Следуйте инструкциям в терминале:
- Link to existing project? → No
- Project name → SmallyX
- Directory → ./
- Override settings? → No

## ✅ Шаг 4: Проверка развертывания

### 4.1 Получение URL
После успешного развертывания вы получите URL вида:
```
https://smallyx-xxxxx.vercel.app
```

### 4.2 Тестирование функций
1. **Главная страница**: Откройте URL в браузере
2. **Сокращение текста**: Вставьте текст и нажмите "Сократить"
3. **Расширение текста**: Перейдите на вкладку "Расширить текст"
4. **Вопрос-ответ**: Вставьте текст и задайте вопрос
5. **Обучение ИИ**: Перейдите в чат и обучите модель

### 4.3 Проверка API
```bash
# Тест сокращения
curl -X POST https://your-app.vercel.app/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "Тестовый текст", "ratio": 0.5}'

# Тест получения моделей
curl https://your-app.vercel.app/models
```

## 🔧 Шаг 5: Настройка домена (Опционально)

### 5.1 Кастомный домен
1. В Vercel Dashboard → Settings → Domains
2. Добавьте ваш домен
3. Настройте DNS записи согласно инструкциям

### 5.2 Переименование проекта
1. В Vercel Dashboard → Settings → General
2. Измените "Project Name" на желаемое
3. URL станет: `https://new-name.vercel.app`

## 📊 Шаг 6: Мониторинг и аналитика

### 6.1 Vercel Analytics
1. В Vercel Dashboard → Analytics
2. Включите "Web Analytics"
3. Добавьте код отслеживания в `templates/index.html`

### 6.2 Логи и отладка
1. **Логи функций**: Vercel Dashboard → Functions → View Function Logs
2. **Логи сборки**: Vercel Dashboard → Deployments → View Build Logs
3. **Метрики**: Vercel Dashboard → Analytics → Performance

## 🚨 Важные ограничения Vercel

### Файловая система
- ❌ **Нет постоянного хранилища** - файлы удаляются после выполнения функции
- ❌ **Ограничения на запись** - только `/tmp` директория доступна для записи
- ✅ **Решение**: Используйте внешние сервисы (S3, MongoDB, PostgreSQL)

### Время выполнения
- ⏱️ **Максимум 10 секунд** для Hobby плана
- ⏱️ **Максимум 60 секунд** для Pro плана
- ✅ **Решение**: Оптимизируйте код, используйте кэширование

### Размер функции
- 📦 **Максимум 50MB** для Hobby плана
- 📦 **Максимум 300MB** для Pro плана
- ✅ **Решение**: Минимизируйте зависимости

## 🔄 Шаг 7: Обновления и переразвертывание

### Автоматические обновления
При каждом push в GitHub репозиторий Vercel автоматически переразвертывает приложение.

### Ручное обновление
```bash
# Через CLI
vercel --prod

# Или через веб-интерфейс
# Vercel Dashboard → Deployments → Redeploy
```

### Откат к предыдущей версии
1. Vercel Dashboard → Deployments
2. Выберите предыдущую версию
3. Нажмите "Promote to Production"

## 🛠 Шаг 8: Оптимизация для продакшена

### 8.1 Внешнее хранилище
Для сохранения моделей между сессиями:

```python
# Пример с AWS S3
import boto3

s3 = boto3.client('s3')
# Сохранение модели
s3.put_object(Bucket='your-bucket', Key='models/model.pkl', Body=model_data)
# Загрузка модели
response = s3.get_object(Bucket='your-bucket', Key='models/model.pkl')
```

### 8.2 Кэширование
```python
# Пример с Redis
import redis

r = redis.Redis(host='localhost', port=6379, db=0)
# Сохранение в кэш
r.setex('model_data', 3600, model_data)
# Получение из кэша
cached_data = r.get('model_data')
```

### 8.3 Ограничение размера файлов
```python
# В app.py
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
```

## 🆘 Устранение неполадок

### Проблема: "Module not found"
**Решение:**
1. Проверьте `requirements.txt`
2. Убедитесь, что все зависимости указаны
3. Проверьте логи сборки в Vercel

### Проблема: "Function timeout"
**Решение:**
1. Оптимизируйте код
2. Уменьшите размер обрабатываемых данных
3. Обновитесь до Pro плана

### Проблема: "File not found"
**Решение:**
1. Проверьте пути к файлам
2. Используйте относительные пути
3. Убедитесь, что файлы включены в репозиторий

### Проблема: "Memory limit exceeded"
**Решение:**
1. Оптимизируйте использование памяти
2. Обрабатывайте данные по частям
3. Обновитесь до Pro плана

## 📞 Поддержка

### Полезные ссылки
- [Vercel Documentation](https://vercel.com/docs)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [Vercel Community](https://github.com/vercel/vercel/discussions)

### Логи и отладка
```bash
# Локальная отладка
python app.py

# Проверка совместимости
python test_vercel.py

# Логи Vercel
vercel logs
```

---

## 🎉 Поздравляем!

Ваше приложение SmallyX успешно развернуто на Vercel! 

**Следующие шаги:**
1. ✅ Протестируйте все функции
2. ✅ Настройте мониторинг
3. ✅ Добавьте внешнее хранилище (при необходимости)
4. ✅ Настройте кастомный домен (при желании)

**URL вашего приложения:** `https://your-app-name.vercel.app`

Удачного использования! 🚀
