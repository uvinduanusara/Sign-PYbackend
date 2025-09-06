import tensorflow as tf
print(f"TensorFlow version: {tf.__version__}")

try:
    model = tf.keras.models.load_model('model/action.h5', compile=False)
    print("Model loaded successfully!")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")
except Exception as e:
    print(f"Error: {e}")