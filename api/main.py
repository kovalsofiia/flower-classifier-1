# Імпорт основних класів та функцій із фреймворку FastAPI
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
# Імпорт Middleware для обробки Cross-Origin Resource Sharing (CORS)
from fastapi.middleware.cors import CORSMiddleware
# Імпорт бібліотеки для роботи із зображеннями
from PIL import Image
# Імпорт для роботи з бінарними даними в пам'яті (замість файлів на диску)
from io import BytesIO
# Імпорт користувацької функції для отримання прогнозу з навченої моделі
from api.predict import predict_image


# Ініціалізація FastAPI додатку з назвою та версією
app = FastAPI(title="Flower Classifier API", version="1.0")

# === КОНФІГУРАЦІЯ CORS ===
# CORS (Cross-Origin Resource Sharing) потрібен, 
# щоб дозволити фронтенду (наприклад, index.html, відкритому локально)
# надсилати запити на цей API-сервер.

origins = [
    "null", 
    "http://127.0.0.1",
    "http://localhost",
    "http://127.0.0.1:8000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,       # Список дозволених джерел запитів
    allow_credentials=True,      # Дозволити cookie-файли (якщо використовуються)
    allow_methods=["*"],         # Дозволити всі HTTP методи (POST, GET тощо)
    allow_headers=["*"],         # Дозволити всі HTTP заголовки
)
# ==================================


# Визначення кореневого маршруту (endpoint) для перевірки працездатності API
@app.get("/")
def home():
    return {"message": "Flower classification API is running 🌼"}

# Визначення маршруту для прогнозування. Приймає зображення як файл.
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Читання вмісту завантаженого файлу асинхронно
        contents = await file.read()
        
        # Відкриття зображення з бінарних даних у пам'яті (BytesIO)
        # та конвертація його в RGB формат для моделі
        image = Image.open(BytesIO(contents)).convert("RGB")
        
        # Виклик функції прогнозування.
        # top_k=3 вказує моделі повернути 3 найбільш ймовірні класи (Top-K Prediction).
        predictions = predict_image(image, top_k=3)
        
        # Повернення результатів у форматі JSON. 
        # Поле "predictions" містить список об'єктів {flower_type, confidence}.
        return JSONResponse({"predictions": predictions})
        
    except Exception as e:
        # Обробка помилок (наприклад, якщо модель не завантажилася або файл пошкоджено)
        # Повертає статус 500 (Internal Server Error)
        return JSONResponse({"error": str(e)}, status_code=500)