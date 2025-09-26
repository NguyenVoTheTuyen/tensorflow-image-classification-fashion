import argparse
from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from keras.datasets import fashion_mnist
from PIL import Image


MODEL_PATH = Path("model_fashion_mnist.keras")
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

# Lazily initialized global model for API usage
_MODEL: Optional[tf.keras.Model] = None


def load_dataset() -> Tuple[tuple, tuple]:
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()
    x_train = (x_train / 255.0)[..., tf.newaxis]
    x_test = (x_test / 255.0)[..., tf.newaxis]
    return (x_train, y_train), (x_test, y_test)


def build_model() -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate(epochs: int, batch_size: int) -> None:
    (x_train, y_train), (x_test, y_test) = load_dataset()
    model = build_model()

    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

    model.save(MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH}")


def evaluate_only() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train first.")

    (_, _), (x_test, y_test) = load_dataset()
    model = tf.keras.models.load_model(MODEL_PATH)
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")


def preprocess_image(image_path: Path) -> np.ndarray:
    # Open and convert to grayscale
    original = Image.open(image_path).convert("L")

    # Resize while preserving aspect ratio, then pad to 28x28 with black background
    target_size = 28
    img = original.copy()
    img.thumbnail((target_size, target_size), Image.LANCZOS)

    canvas = Image.new("L", (target_size, target_size), color=0)
    paste_x = (target_size - img.width) // 2
    paste_y = (target_size - img.height) // 2
    canvas.paste(img, (paste_x, paste_y))

    img_array = np.array(canvas, dtype=np.float32) / 255.0

    # Auto-invert if background is light (common for real photos); Fashion-MNIST expects dark background
    if float(img_array.mean()) > 0.5:
        img_array = 1.0 - img_array

    # Simple contrast normalization to better match dataset distribution
    low, high = np.percentile(img_array, (5, 95))
    if high - low > 1e-6:
        img_array = np.clip((img_array - low) / (high - low), 0.0, 1.0)

    img_array = np.expand_dims(img_array, axis=-1)  # (28, 28, 1)
    img_array = np.expand_dims(img_array, axis=0)   # (1, 28, 28, 1)
    return img_array


def preprocess_pil(image: Image.Image) -> np.ndarray:
    """Preprocess a PIL image into a (1, 28, 28, 1) tensor suitable for the model."""
    target_size = 28
    img = image.convert("L")
    img = img.copy()
    img.thumbnail((target_size, target_size), Image.LANCZOS)

    canvas = Image.new("L", (target_size, target_size), color=0)
    paste_x = (target_size - img.width) // 2
    paste_y = (target_size - img.height) // 2
    canvas.paste(img, (paste_x, paste_y))

    img_array = np.array(canvas, dtype=np.float32) / 255.0

    if float(img_array.mean()) > 0.5:
        img_array = 1.0 - img_array

    low, high = np.percentile(img_array, (5, 95))
    if high - low > 1e-6:
        img_array = np.clip((img_array - low) / (high - low), 0.0, 1.0)

    img_array = np.expand_dims(img_array, axis=-1)  # (28, 28, 1)
    img_array = np.expand_dims(img_array, axis=0)   # (1, 28, 28, 1)
    return img_array


def predict_image(image_path: Path) -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train first.")
    model = tf.keras.models.load_model(MODEL_PATH)
    input_tensor = preprocess_image(image_path)
    probs = model.predict(input_tensor, verbose=0)[0]
    top_class_idx = int(np.argmax(probs))
    top_prob = float(probs[top_class_idx])
    print(f"Predicted: {CLASS_NAMES[top_class_idx]} (class {top_class_idx}) | confidence: {top_prob:.4f}")


def _get_model() -> tf.keras.Model:
    """Return a lazily loaded singleton model for API requests."""
    global _MODEL
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Train the model before serving."
            )
        _MODEL = tf.keras.models.load_model(MODEL_PATH)
    return _MODEL


# FastAPI application
app = FastAPI(title="Fashion-MNIST Classifier API", version="1.0.0")

# CORS for local development and simple hosting scenarios
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost",
        "http://localhost:8000",
        "http://127.0.0.1",
        "http://127.0.0.1:8000",
        "http://0.0.0.0",
        "http://0.0.0.0:8000",
        "*",  # relax for demo; tighten in production
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)) -> JSONResponse:
    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Invalid image file") from exc

    try:
        model = _get_model()
        input_tensor = preprocess_pil(image)
        probs = model.predict(input_tensor, verbose=0)[0]
        top_class_idx = int(np.argmax(probs))
        top_prob = float(probs[top_class_idx])
        response = {
            "classIndex": top_class_idx,
            "className": CLASS_NAMES[top_class_idx],
            "confidence": top_prob,
            "probabilities": [float(p) for p in probs.tolist()],
        }
        return JSONResponse(content=response)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail="Prediction failed") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fashion-MNIST CNN: train/eval/predict")
    parser.add_argument(
        "--mode",
        choices=["train", "eval", "predict", "serve"],
        default="serve",
        help="Operation mode",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--image", type=str, default=None, help="Path to image for prediction")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host for API server (serve mode)")
    parser.add_argument("--port", type=int, default=8000, help="Port for API server (serve mode)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload (serve mode)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "train":
        train_and_evaluate(epochs=args.epochs, batch_size=args.batch_size)
    elif args.mode == "eval":
        evaluate_only()
    elif args.mode == "predict":
        if args.image is None:
            raise ValueError("--image is required in predict mode")
        predict_image(Path(args.image))
    elif args.mode == "serve":
        # Start FastAPI using uvicorn programmatically
        try:
            import uvicorn  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "uvicorn is required to serve the API. Install with `pip install uvicorn`."
            ) from exc
        uvicorn.run("main:app", host=args.host, port=args.port, reload=args.reload)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()