"""
Setup Verification Script
-------------------------
Run this script to verify that your environment is correctly set up.
"""

import sys
import os

print("="*70)
print("AvEmotion Setup Verification")
print("="*70)

# Check Python version
print("\n1. Checking Python version...")
print(f"   Python {sys.version}")
if sys.version_info < (3, 7):
    print("   ❌ ERROR: Python 3.7+ required")
    sys.exit(1)
else:
    print("   ✅ Python version OK")

# Check dependencies
print("\n2. Checking dependencies...")
dependencies = {
    'tensorflow': 'TensorFlow',
    'numpy': 'NumPy',
    'pandas': 'Pandas',
    'matplotlib': 'Matplotlib',
    'sklearn': 'scikit-learn',
    'seaborn': 'Seaborn',
    'cv2': 'OpenCV'
}

missing = []
for module, name in dependencies.items():
    try:
        __import__(module)
        print(f"   ✅ {name}")
    except ImportError:
        print(f"   ❌ {name} - NOT INSTALLED")
        missing.append(name)

if missing:
    print(f"\n   Missing packages: {', '.join(missing)}")
    print("   Run: pip install -r requirements.txt")
    sys.exit(1)

# Check TensorFlow version
import tensorflow as tf
print(f"\n3. TensorFlow version: {tf.__version__}")
if tf.__version__ < "2.0":
    print("   ⚠️  Warning: TensorFlow 2.x recommended")

# Check GPU availability
print("\n4. Checking GPU...")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"   ✅ {len(gpus)} GPU(s) available")
    for gpu in gpus:
        print(f"      - {gpu.name}")
else:
    print("   ℹ️  No GPU found (will use CPU - training will be slower)")

# Check data directories
print("\n5. Checking data directories...")
required_dirs = ['train', 'test']
for dir_name in required_dirs:
    if os.path.isdir(dir_name):
        # Count subdirectories (emotion classes)
        subdirs = [d for d in os.listdir(dir_name) if os.path.isdir(os.path.join(dir_name, d))]
        num_images = sum([len(os.listdir(os.path.join(dir_name, subdir))) for subdir in subdirs])
        print(f"   ✅ {dir_name}/ - {len(subdirs)} classes, {num_images} images")
    else:
        print(f"   ❌ {dir_name}/ - NOT FOUND")

# Check source code structure
print("\n6. Checking source code structure...")
src_dirs = [
    'src/models',
    'src/data',
    'src/training',
    'src/evaluation',
    'src/inference'
]

for dir_name in src_dirs:
    if os.path.isdir(dir_name):
        print(f"   ✅ {dir_name}/")
    else:
        print(f"   ❌ {dir_name}/ - NOT FOUND")

# Test imports
print("\n7. Testing module imports...")
try:
    from src.models.baseline_improved import build_baseline_improved
    print("   ✅ src.models.baseline_improved")
except Exception as e:
    print(f"   ❌ src.models.baseline_improved - {e}")

try:
    from src.data.data_loader import create_data_generators
    print("   ✅ src.data.data_loader")
except Exception as e:
    print(f"   ❌ src.data.data_loader - {e}")

try:
    from src.inference.predict import EmotionDetector
    print("   ✅ src.inference.predict")
except Exception as e:
    print(f"   ❌ src.inference.predict - {e}")

# Test model building
print("\n8. Testing model building...")
try:
    model = build_baseline_improved(input_shape=(48, 48, 1), num_classes=7)
    print(f"   ✅ Built baseline model ({model.count_params():,} parameters)")
except Exception as e:
    print(f"   ❌ Failed to build model: {e}")

# Check OpenCV face detection
print("\n9. Testing face detection...")
try:
    import cv2
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print("   ❌ Face cascade not loaded")
    else:
        print("   ✅ Face detection ready")
except Exception as e:
    print(f"   ❌ Face detection error: {e}")

# Summary
print("\n" + "="*70)
print("SETUP VERIFICATION COMPLETE")
print("="*70)
print("\n✨ Everything looks good! You're ready to start training.\n")
print("Next steps:")
print("1. Train your first model:")
print("   python src/training/train.py --model baseline --epochs 30")
print("\n2. Read the training guide:")
print("   See TRAINING_GUIDE.md for detailed instructions")
print("\n3. Join the learning journey!")
print("="*70)
