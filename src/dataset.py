import torch
from torchvision import datasets
from torch.utils.data import DataLoader
# Імпорт функції для отримання конвеєрів трансформації даних (з transforms.py)
from .transforms import get_transforms

# Основна функція для ініціалізації завантажувачів даних
def get_dataloaders(data_dir="data", batch_size=32, num_workers=2):
    """
    Створює завантажувачі даних (DataLoaders) для тренувального та валідаційного наборів.

    Args:
        data_dir (str): Коренева директорія, де знаходяться підпапки 'train' та 'val'.
        batch_size (int): Розмір міні-батчу для навчання.
        num_workers (int): Кількість потоків для паралельного завантаження даних.
    """
    # Отримання окремих конвеєрів трансформації для тренування та валідації
    train_t, val_t = get_transforms()
    
    # Використання datasets.ImageFolder: PyTorch автоматично знаходить класи 
    # за назвами підпапок у директорії {data_dir}/train
    train_ds = datasets.ImageFolder(f"{data_dir}/train", transform=train_t)
    # Те саме для валідаційного набору
    val_ds = datasets.ImageFolder(f"{data_dir}/val", transform=val_t)

    # Створення Train DataLoader:
    # shuffle=True (перемішування) критично важливе для тренування моделі
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    
    # Створення Validation DataLoader:
    # shuffle=False (перемішування вимкнено), оскільки порядок не має значення для оцінки
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # Зберігання назв класів, які ImageFolder автоматично виявив 
    # (назви папок, наприклад, 'dahlia', 'roses')
    class_names = train_ds.classes
    
    return train_loader, val_loader, class_names