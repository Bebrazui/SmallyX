# -*- coding: utf-8 -*-
try:
    print("Тестируем импорт ai_trainer_advanced...")
    from ai_trainer_advanced import AdvancedAITrainer
    print("✅ ai_trainer_advanced импортирован успешно")
    
    print("Тестируем создание экземпляра...")
    trainer = AdvancedAITrainer()
    print("✅ Экземпляр создан успешно")
    
    print("Тестируем импорт app...")
    import app
    print("✅ app импортирован успешно")
    
    print("Все импорты работают корректно!")
    
except Exception as e:
    print(f"❌ Ошибка: {e}")
    import traceback
    traceback.print_exc()


