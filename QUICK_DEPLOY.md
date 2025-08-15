# ⚡ Быстрое развертывание SmallyX на Vercel

## 🚀 5 минут до запуска

### 1. Подготовка (1 минута)
```bash
# Проверьте, что все файлы на месте
py test_vercel.py
```

### 2. GitHub (2 минуты)
1. Создайте репозиторий на GitHub: `SmallyX`
2. Загрузите код:
```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/SmallyX.git
git push -u origin main
```

### 3. Vercel (2 минуты)
1. Перейдите на [vercel.com](https://vercel.com)
2. Войдите через GitHub
3. Нажмите "New Project"
4. Выберите репозиторий `SmallyX`
5. Настройки:
   - Framework Preset: `Other`
   - Install Command: `pip install -r requirements.txt`
6. Нажмите "Deploy"

### 4. Готово! 🎉
Ваше приложение доступно по адресу: `https://your-app.vercel.app`

## 📋 Что работает
- ✅ Сокращение текста
- ✅ Расширение текста  
- ✅ Вопрос-ответ
- ✅ Чат с ИИ
- ✅ Обучение моделей
- ✅ Экспорт/импорт

## ⚠️ Ограничения
- Модели сохраняются только в памяти сессии
- Максимум 10 секунд на запрос (Hobby план)
- Нет постоянного хранилища файлов

## 🔧 Если что-то не работает
1. Проверьте логи в Vercel Dashboard
2. Убедитесь, что `requirements.txt` корректен
3. Проверьте, что все файлы загружены в GitHub

---
**Подробная инструкция:** [DEPLOYMENT.md](DEPLOYMENT.md)
