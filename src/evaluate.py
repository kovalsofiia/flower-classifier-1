import torch
# Імпорт функцій для завантаження даних, побудови моделі та оцінки точності
from src.dataset import get_dataloaders
from src.model_builder import build_model
from src.utils import get_device, evaluate_accuracy

# Основна функція для запуску процесу оцінки
def evaluate_model():
    data_dir = "data"
    
    # Завантаження валідаційного завантажувача (val_loader) та назв класів.
    # Тренувальний завантажувач (train_loader, що позначається як _) ігнорується.
    _, val_loader, class_names = get_dataloaders(data_dir)
    
    # Визначення пристрою (CPU або GPU)
    device = get_device()
    
    # Побудова архітектури моделі, що відповідає кількості класів
    model = build_model(num_classes=len(class_names))
    
    # Завантаження збережених, навчених ваг моделі
    model.load_state_dict(torch.load("models/best_model.pt", map_location=device))
    
    # Переміщення моделі на визначений пристрій
    model.to(device)
    
    # Виклик утиліти для обчислення точності на валідаційному наборі
    acc = evaluate_accuracy(model, val_loader, device)
    
    # Виведення фінальної точності валідації
    print(f"Validation Accuracy: {acc:.4f}")

if __name__ == "__main__":
    evaluate_model()