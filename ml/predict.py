import pickle
import os

# --------------------------------------------------
# Load trained model
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "ml", "cyberbullying_model.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)


# --------------------------------------------------
# Prediction function
# --------------------------------------------------
def predict_text(text: str):
    """
    Predict cyberbullying.

    Returns:
        label (int): 
            1 -> bullying
            0 -> non-bullying
        confidence (float):
            probability of bullying
    """

    # predict_proba returns [non-bullying, bullying]
    probabilities = model.predict_proba([text])[0]
    bullying_prob = probabilities[1]

    # threshold chosen to improve bullying recall
    label = 1 if bullying_prob >= 0.35 else 0

    return label, bullying_prob