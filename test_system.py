"""
Test Script to Verify ASL Detection System
Run this BEFORE the main application to check if everything works
"""

import sys

print("\n" + "="*70)
print("🧪 TESTING ASL DETECTION SYSTEM")
print("="*70 + "\n")

# Test 1: Python Version
print("1️⃣  Testing Python version...")
if sys.version_info >= (3, 8) and sys.version_info < (3, 12):
    print(f"   ✅ Python {sys.version_info.major}.{sys.version_info.minor} - OK")
else:
    print(f"   ⚠️  Python {sys.version_info.major}.{sys.version_info.minor} - May have issues")
    print("   Recommended: Python 3.8 - 3.11")

# Test 2: OpenCV
print("\n2️⃣  Testing OpenCV...")
try:
    import cv2
    print(f"   ✅ OpenCV {cv2.__version__} - OK")
    
    # Test webcam
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print("   ✅ Webcam accessible - OK")
        else:
            print("   ❌ Cannot read from webcam")
        cap.release()
    else:
        print("   ❌ Cannot open webcam")
except ImportError:
    print("   ❌ OpenCV not installed")
    print("   Install: pip install opencv-python")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 3: MediaPipe
print("\n3️⃣  Testing MediaPipe...")
try:
    import mediapipe as mp
    print(f"   ✅ MediaPipe {mp.__version__} - OK")
except ImportError:
    print("   ❌ MediaPipe not installed")
    print("   Install: pip install mediapipe")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 4: TensorFlow
print("\n4️⃣  Testing TensorFlow...")
try:
    import tensorflow as tf
    print(f"   ✅ TensorFlow {tf.__version__} - OK")
    
    # Check if GPU available
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"   ✅ GPU detected: {len(gpus)} device(s)")
    else:
        print("   ℹ️  Running on CPU (this is fine)")
except ImportError:
    print("   ❌ TensorFlow not installed")
    print("   Install: pip install tensorflow")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 5: NumPy
print("\n5️⃣  Testing NumPy...")
try:
    import numpy as np
    print(f"   ✅ NumPy {np.__version__} - OK")
except ImportError:
    print("   ❌ NumPy not installed")
    print("   Install: pip install numpy")

# Test 6: Model File
print("\n6️⃣  Testing Model File...")
import os
model_path = "models/best_cnn_asl_model.keras"
if os.path.exists(model_path):
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"   ✅ Model found ({size_mb:.1f} MB)")
else:
    print("   ⚠️  Model not found (will download on first run)")
    print(f"   Expected location: {model_path}")

# Test 7: Quick Model Load Test
print("\n7️⃣  Testing Model Loading...")
try:
    import tensorflow as tf
    import os
    
    if os.path.exists(model_path):
        model = tf.keras.models.load_model(model_path, compile=False)
        print(f"   ✅ Model loaded successfully")
        print(f"   ℹ️  Input shape: {model.input_shape}")
        print(f"   ℹ️  Output shape: {model.output_shape}")
        print(f"   ℹ️  Expected: 29 classes (A-Z, del, nothing, space)")
    else:
        print("   ⚠️  Model not found, will download on first run")
except Exception as e:
    print(f"   ❌ Error loading model: {e}")

# Summary
print("\n" + "="*70)
print("📊 SUMMARY")
print("="*70)

all_ok = True
try:
    import cv2
    import mediapipe
    import tensorflow
    import numpy
except:
    all_ok = False

if all_ok:
    print("✅ All core packages installed!")
    print("✅ System ready to run ASL Detection!")
    print("\n🚀 Next step: Run the main application")
    print("   python asl_detector.py")
else:
    print("❌ Some packages are missing")
    print("\n📦 Install missing packages:")
    print("   pip install opencv-python mediapipe tensorflow numpy")
    print("\nThen run this test again:")
    print("   python test_system.py")

print("="*70 + "\n")

# Quick benchmark
print("8️⃣  Quick Performance Test...")
try:
    import cv2
    import mediapipe as mp
    import time
    
    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5
    )
    
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        print("   Testing FPS for 30 frames...")
        start = time.time()
        for _ in range(30):
            ret, frame = cap.read()
            if ret:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)
        end = time.time()
        fps = 30 / (end - start)
        print(f"   ✅ Average FPS: {fps:.1f}")
        if fps > 20:
            print("   ✅ Performance is GOOD!")
        elif fps > 10:
            print("   ⚠️  Performance is OK (may be slow)")
        else:
            print("   ❌ Performance is LOW (close other apps)")
        cap.release()
    hands.close()
except Exception as e:
    print(f"   ⚠️  Could not test performance: {e}")

print("\n✅ Testing complete!\n")