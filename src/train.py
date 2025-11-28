import torch
from torch import nn, optim
from tqdm import tqdm
# Імпорт необхідних функцій з внутрішніх модулів
from src.dataset import get_dataloaders
from src.model_builder import build_model
from src.utils import get_device, save_checkpoint, evaluate_accuracy

def train_model():
    # === Налаштування Гіперпараметрів ===
    data_dir = "data"     # Шлях до кореневої директорії з даними
    batch_size = 32       # Кількість зразків у кожному міні-батчі
    lr = 1e-3             # Швидкість навчання (Learning Rate)
    epochs = 15           # Загальна кількість епох тренування

    # === Підготовка Даних ===
    # Отримання завантажувачів даних та назв класів
    train_loader, val_loader, class_names = get_dataloaders(data_dir, batch_size)
    num_classes = len(class_names)
    print(f"Detected classes: {class_names}")

    # === Ініціалізація Моделі ===
    # Побудова архітектури моделі відповідно до кількості класів
    model = build_model(num_classes)
    # Визначення пристрою (GPU або CPU)
    device = get_device()
    # Переміщення моделі на визначений пристрій
    model.to(device)

    # === Налаштування Оптимізації ===
    criterion = nn.CrossEntropyLoss()           # Функція втрат для класифікації
    optimizer = optim.Adam(model.parameters(), lr=lr) # Оптимізатор Adam

    best_val_acc = 0.0 # Зберігання найкращої точності валідації для чекпоінта

    print(f"Training on device: {device}")
    print(f"Is CUDA available? {torch.cuda.is_available()}")
    # Додаткова інформація про GPU, якщо доступний
    if torch.cuda.is_available():
        print(f"Current CUDA device: {torch.cuda.current_device()}")
        print(f"Device name: {torch.cuda.get_device_name(torch.cuda.current_device())}")


    # === Головний Цикл Тренування ===
    for epoch in range(epochs):
        model.train() # Встановлення моделі в режим тренування
        running_loss = 0.0
        # Використання tqdm для відображення прогресу
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")

        for imgs, labels in loop:
            # Переміщення даних на пристрій
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad() # Обнулення градієнтів перед новим батчем

            # Прямий прохід
            out = model(imgs)
            # Обчислення втрат
            loss = criterion(out, labels)
            # Зворотний прохід (обчислення градієнтів)
            loss.backward()
            # Оновлення ваг моделі
            optimizer.step()

            running_loss += loss.item()
            # Оновлення відображення втрат у tqdm
            loop.set_postfix(loss=loss.item())

        # === Валідація та Збереження ===
        # Оцінка точності на валідаційному наборі
        val_acc = evaluate_accuracy(model, val_loader, device)
        print(f"Val Accuracy: {val_acc:.4f}")

        # Перевірка: якщо поточна точність краща за попередню, зберігаємо модель
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model) # Збереження ваг
            print("✅ Saved new best model")

    print("Training complete. Best val acc:", best_val_acc)

if __name__ == "__main__":
    train_model()