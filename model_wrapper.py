import tensorflow as tf
import model as model_module


def load_or_train_model(model_path=None):
    if model_path:
        print(f"Loading model from: {model_path}")
        return tf.keras.models.load_model(model_path)
    print("No model path — returning untrained skeleton.")
    return model_module.get_model()
