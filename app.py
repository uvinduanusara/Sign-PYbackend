from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import cv2
import base64
import io
from PIL import Image
import logging
import os
import mediapipe as mp
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Initialize MediaPipe Holistic for comprehensive feature extraction
mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(
    static_image_mode=True,
    model_complexity=2,
    enable_segmentation=False,
    refine_face_landmarks=False
)

# Fallback to hands if holistic fails
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

class SignLanguageModel:
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.class_names = [
            'Hello', 'Thanks', 'I Love You', 'space', 'del', 'nothing'
        ]  # Update with your actual class names
        self.sequence_length = 30  # Number of frames in a sequence
        self.feature_count = 258  # Model expects 258 features
        self.load_model()
        self.sequence = []  # To store frames for sequence processing
    
    def load_model(self):
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            logger.info(f"LSTM model loaded successfully from {self.model_path}")
            
            # Print model summary for debugging
            self.model.summary(print_fn=logger.info)
            
            # Verify input shape
            expected_shape = self.model.input_shape
            logger.info(f"Model expects input shape: {expected_shape}")
            
            if expected_shape[1] != self.sequence_length:
                logger.warning(f"Sequence length mismatch: expected {expected_shape[1]}, got {self.sequence_length}")
                self.sequence_length = expected_shape[1]
                
            if expected_shape[2] != self.feature_count:
                logger.warning(f"Feature count mismatch: expected {expected_shape[2]}, got {self.feature_count}")
                self.feature_count = expected_shape[2]
                
        except Exception as e:
            logger.error(f"Error loading LSTM model: {str(e)}")
            raise e
    
    def extract_comprehensive_landmarks(self, image):
        """Extract comprehensive landmarks using MediaPipe Holistic"""
        try:
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            
            # Process with holistic model
            results = holistic.process(image_rgb)
            
            landmarks = []
            
            # Extract pose landmarks (33 landmarks × 4 coordinates = 132 features)
            if results.pose_landmarks:
                for landmark in results.pose_landmarks.landmark:
                    landmarks.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
            else:
                landmarks.extend([0.0] * 132)  # 33 * 4
            
            # Extract left hand landmarks (21 landmarks × 3 coordinates = 63 features)
            if results.left_hand_landmarks:
                for landmark in results.left_hand_landmarks.landmark:
                    landmarks.extend([landmark.x, landmark.y, landmark.z])
            else:
                landmarks.extend([0.0] * 63)  # 21 * 3
            
            # Extract right hand landmarks (21 landmarks × 3 coordinates = 63 features)
            if results.right_hand_landmarks:
                for landmark in results.right_hand_landmarks.landmark:
                    landmarks.extend([landmark.x, landmark.y, landmark.z])
            else:
                landmarks.extend([0.0] * 63)  # 21 * 3
            
            # Total so far: 132 + 63 + 63 = 258 features
            return np.array(landmarks[:self.feature_count])
            
        except Exception as e:
            logger.error(f"Error with holistic model: {str(e)}")
            # Fallback to hands-only detection
            return self.extract_hand_landmarks_fallback(image)
    
    def extract_hand_landmarks_fallback(self, image):
        """Fallback hand landmarks extraction"""
        try:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            
            results = hands.process(image_rgb)
            
            landmarks = []
            
            # Initialize with zeros for 2 hands
            left_hand = [0.0] * 63
            right_hand = [0.0] * 63
            
            if results.multi_hand_landmarks and results.multi_handedness:
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    hand_coords = []
                    for landmark in hand_landmarks.landmark:
                        hand_coords.extend([landmark.x, landmark.y, landmark.z])
                    
                    # Determine if it's left or right hand
                    if handedness.classification[0].label == 'Left':
                        left_hand = hand_coords
                    else:
                        right_hand = hand_coords
            
            # Combine features: pose (132) + left hand (63) + right hand (63) = 258
            pose_landmarks = [0.0] * 132  # Placeholder for pose landmarks
            landmarks.extend(pose_landmarks)
            landmarks.extend(left_hand)
            landmarks.extend(right_hand)
            
            return np.array(landmarks[:self.feature_count])
            
        except Exception as e:
            logger.error(f"Error in fallback hand detection: {str(e)}")
            return np.array([0.0] * self.feature_count)
    
    def preprocess_frame(self, image):
        """Preprocess a single frame to extract features"""
        try:
            # Resize image to consistent size
            if image.shape[0] != 480 or image.shape[1] != 640:
                image = cv2.resize(image, (640, 480))
            
            # Extract comprehensive landmarks
            landmarks = self.extract_comprehensive_landmarks(image)
            
            # Ensure exact feature count
            if len(landmarks) < self.feature_count:
                landmarks = np.pad(landmarks, (0, self.feature_count - len(landmarks)))
            elif len(landmarks) > self.feature_count:
                landmarks = landmarks[:self.feature_count]
            
            return landmarks.astype(np.float32)
            
        except Exception as e:
            logger.error(f"Error preprocessing frame: {str(e)}")
            return np.array([0.0] * self.feature_count, dtype=np.float32)
    
    def build_sequence(self, frame_features):
        """Build a sequence of frames for LSTM prediction"""
        # Add current frame to sequence
        self.sequence.append(frame_features)
        
        # Keep only the last N frames
        if len(self.sequence) > self.sequence_length:
            self.sequence = self.sequence[-self.sequence_length:]
        
        # If we don't have enough frames yet, pad with zeros
        if len(self.sequence) < self.sequence_length:
            padding = [np.zeros(self.feature_count, dtype=np.float32) for _ in range(self.sequence_length - len(self.sequence))]
            current_sequence = padding + self.sequence
        else:
            current_sequence = self.sequence
        
        # Convert to numpy array with correct shape for LSTM input
        # Shape should be (batch_size, sequence_length, features)
        sequence_array = np.array(current_sequence, dtype=np.float32)  # Shape: (sequence_length, features)
        sequence_array = np.expand_dims(sequence_array, axis=0)  # Shape: (1, sequence_length, features)
        
        return sequence_array
    
    def predict(self, image):
        """Make prediction on the current frame (as part of a sequence)"""
        try:
            if self.model is None:
                raise ValueError("Model not loaded")
            
            # Preprocess the current frame
            frame_features = self.preprocess_frame(image)
            
            # Build the sequence
            sequence_input = self.build_sequence(frame_features)
            
            # Debug: Print shapes
            logger.info(f"Input shape to model: {sequence_input.shape}")
            logger.info(f"Expected model input shape: {self.model.input_shape}")
            
            # Validate input shape
            if sequence_input.shape[1:] != self.model.input_shape[1:]:
                raise ValueError(f"Input shape mismatch: got {sequence_input.shape}, expected {self.model.input_shape}")
            
            # Make prediction
            predictions = self.model.predict(sequence_input, verbose=0)
            
            # Get the predicted class index
            predicted_class_index = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_index])
            
            # Get class name
            predicted_class = self.class_names[predicted_class_index] if predicted_class_index < len(self.class_names) else "Unknown"
            
            return {
                'success': True,
                'prediction': predicted_class,
                'confidence': confidence,
                'all_predictions': {
                    self.class_names[i]: float(predictions[0][i]) 
                    for i in range(min(len(self.class_names), len(predictions[0])))
                },
                'sequence_length': len(self.sequence),
                'input_shape': sequence_input.shape,
                'features_extracted': int(np.count_nonzero(frame_features))
            }
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def reset_sequence(self):
        """Reset the sequence buffer"""
        self.sequence = []
        logger.info("Sequence buffer reset")

# Initialize model
MODEL_PATH = 'model/action.h5'  # Update with your LSTM model path
try:
    sign_model = SignLanguageModel(MODEL_PATH)
    logger.info("Model initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize model: {str(e)}")
    sign_model = None

@app.route('/')
def home():
    return jsonify({
        'message': 'Sign Language Recognition API (LSTM)',
        'status': 'running',
        'model_loaded': sign_model is not None,
        'model_type': 'LSTM',
        'sequence_length': sign_model.sequence_length if sign_model else None,
        'feature_count': sign_model.feature_count if sign_model else None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if sign_model is None:
            return jsonify({'success': False, 'error': 'Model not loaded'}), 500
        
        # Get image from request
        data = request.get_json()
        if 'image' not in data:
            return jsonify({'success': False, 'error': 'No image provided'}), 400
        
        # Decode base64 image
        image_data = data['image']
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        # Convert base64 to image
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        image_np = np.array(image)
        
        # Convert to BGR (OpenCV format)
        if len(image_np.shape) == 3 and image_np.shape[2] == 4:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
        elif len(image_np.shape) == 3:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        
        # Make prediction
        result = sign_model.predict(image_np)
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error in predict endpoint: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/reset_sequence', methods=['POST'])
def reset_sequence():
    """Endpoint to reset the sequence buffer"""
    try:
        if sign_model is None:
            return jsonify({'success': False, 'error': 'Model not loaded'}), 500
        
        sign_model.reset_sequence()
        return jsonify({'success': True, 'message': 'Sequence reset', 'sequence_length': 0})
    except Exception as e:
        logger.error(f"Error resetting sequence: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': sign_model is not None,
        'tensorflow_version': tf.__version__,
        'mediapipe_version': mp.__version__,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/model-info', methods=['GET'])
def model_info():
    try:
        if sign_model is None:
            return jsonify({'success': False, 'error': 'Model not loaded'}), 500
        
        lstm_layers = []
        for i, layer in enumerate(sign_model.model.layers):
            if isinstance(layer, tf.keras.layers.LSTM):
                lstm_layers.append({
                    'layer_index': i,
                    'units': layer.units,
                    'return_sequences': layer.return_sequences,
                    'activation': layer.activation.__name__ if hasattr(layer.activation, '__name__') else str(layer.activation)
                })
        
        return jsonify({
            'success': True,
            'model_path': sign_model.model_path,
            'input_shape': sign_model.model.input_shape,
            'output_shape': sign_model.model.output_shape,
            'class_names': sign_model.class_names,
            'num_classes': len(sign_model.class_names),
            'sequence_length': sign_model.sequence_length,
            'feature_count': sign_model.feature_count,
            'lstm_layers': lstm_layers,
            'total_layers': len(sign_model.model.layers),
            'current_sequence_length': len(sign_model.sequence),
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"Error getting model info: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/debug_frame', methods=['POST'])
def debug_frame():
    """Endpoint to debug frame processing"""
    try:
        if sign_model is None:
            return jsonify({'success': False, 'error': 'Model not loaded'}), 500
            
        data = request.get_json()
        if 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
        
        # Decode base64 image
        image_data = data['image']
        if image_data.startswith('data:image'):
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        image_np = np.array(image)
        
        # Convert to BGR
        if len(image_np.shape) == 3 and image_np.shape[2] == 4:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
        elif len(image_np.shape) == 3:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        
        # Check holistic detection
        image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        results = holistic.process(image_rgb)
        
        detection_info = {
            'pose_detected': results.pose_landmarks is not None,
            'left_hand_detected': results.left_hand_landmarks is not None,
            'right_hand_detected': results.right_hand_landmarks is not None,
            'face_detected': results.face_landmarks is not None
        }
        
        # Get features
        features = sign_model.preprocess_frame(image_np)
        
        return jsonify({
            'success': True,
            'image_shape': image_np.shape,
            'detection_info': detection_info,
            'features_shape': features.shape,
            'features_non_zero': int(np.count_nonzero(features)),
            'feature_range': {
                'min': float(np.min(features)),
                'max': float(np.max(features)),
                'mean': float(np.mean(features))
            },
            'sequence_length': len(sign_model.sequence),
            'expected_features': sign_model.feature_count,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"Error in debug_frame: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/sequence_status', methods=['GET'])
def sequence_status():
    """Get current sequence status"""
    try:
        if sign_model is None:
            return jsonify({'success': False, 'error': 'Model not loaded'}), 500
        
        return jsonify({
            'success': True,
            'current_sequence_length': len(sign_model.sequence),
            'max_sequence_length': sign_model.sequence_length,
            'sequence_full': len(sign_model.sequence) >= sign_model.sequence_length,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)