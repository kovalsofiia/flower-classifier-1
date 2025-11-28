import torch
from torch import nn
from torchvision import models

# Функція для побудови моделі класифікації з використанням Transfer Learning
def build_model(num_classes):
    """
    Створює попередньо навчену модель ResNet50 та замінює класифікаційний шар.
    
    Args:
        num_classes (int): Кількість класів, які повинна розпізнавати модель.
        
    Returns:
        torch.nn.Module: Модель ResNet50, готову до донавчання.
    """
    # 1. Завантаження попередньо навченої моделі ResNet50 з вагами ImageNet
    model = models.resnet50(pretrained=True)
    
    # 2. Заморожування параметрів бекбону (Feature Extractor)
    for param in model.parameters():
        param.requires_grad = False  # Ваги не будуть оновлюватися під час тренування
        
    # 3. Реконфігурація фінального класифікаційного шару
    
    # Визначення кількості вхідних ознак до фінального шару
    in_features = model.fc.in_features
    
    # Заміна оригінального шару 'fc' на нову послідовність (голова класифікації)
    model.fc = nn.Sequential(
        # Повністю зв'язаний шар, що зменшує розмірність
        nn.Linear(in_features, 512),
        # Функція активації ReLU
        nn.ReLU(),
        # Шар Dropout для запобігання перенавчанню (регуляризація)
        nn.Dropout(0.3),
        # Фінальний повністю зв'язаний шар з кількістю виходів, що дорівнює num_classes
        nn.Linear(512, num_classes)
    )
    return model