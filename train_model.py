from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import joblib
import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s > %(asctime)s] %(message)s",
    datefmt='%H:%M:%S',
)

logger = logging.getLogger(__name__)

os.makedirs("app", exist_ok=True)
os.makedirs("artifacts", exist_ok=True)

def train_and_save_model():
    logger.info("Loading the dataset...")
    iris = load_iris()
    X, y = iris.data, iris.target

    logger.info("Training the model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    model_path = os.path.join("artifacts", "model.joblib")
    joblib.dump(model, model_path)

    logger.info(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_and_save_model()
    