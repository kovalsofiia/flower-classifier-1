import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2

from src.model_builder import build_model
from src.utils import get_device

# === Ініціалізація ===
device = get_device()
class_names = ['dahlia', 'dianthus','herber', 'lilies', 'lotos', 'roses', 'sunflowers', 'tulips']

model = build_model(num_classes=len(class_names))
model.load_state_dict(torch.load("models/best_model.pt", map_location=device))
model.to(device)
model.eval()


# === Додавання шуму ===
def add_gaussian_noise(img: Image.Image, mean=0.0, std=0.03):
    img_arr = np.array(img).astype(np.float32) / 255.0
    noise = np.random.normal(mean, std, img_arr.shape).astype(np.float32)

    noisy = np.clip(img_arr + noise, 0, 1)
    noisy_img = (noisy * 255).astype(np.uint8)

    return Image.fromarray(noisy_img)


# === ЯКІСНЕ ВИДАЛЕННЯ ШУМУ (OpenCV fastNlMeansDenoisingColored) ===
def denoise_image(img: Image.Image):
    img_np = np.array(img)

    denoised = cv2.fastNlMeansDenoisingColored(
        img_np,
        None,
        h=10,
        hColor=10,
        templateWindowSize=7,
        searchWindowSize=21
    )

    return Image.fromarray(denoised)


# === Преобробка (тепер з шумом та денойзингом) ===
def preprocess_with_noise(image: Image.Image):
    noisy = add_gaussian_noise(image)
    denoised = denoise_image(noisy)
    return denoised


transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# === Прогноз ===
def predict_image(image: Image.Image, top_k: int = 3):

    image = preprocess_with_noise(image)

    img_t = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_t)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        top_prob, top_indices = torch.topk(probabilities, top_k)

    results = []
    for i in range(top_k):
        class_index = top_indices[0][i].item()
        probability = top_prob[0][i].item()

        results.append({
            "flower_type": class_names[class_index],
            "confidence": f"{probability:.4f}"
        })

    return results
