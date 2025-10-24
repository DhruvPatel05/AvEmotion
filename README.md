# AvEmotion - AI-Powered Emotion Detection

This project develops an AI model capable of detecting human emotions by analyzing facial expressions (visual input) and vocal cues (audio input). The system uses computer vision techniques to capture and interpret facial features such as micro-expressions and eye movement, while audio processing models analyze tone and speech patterns.

## Project Status

### ✅ Completed (Phase 1: Visual Emotion Detection)
- Facial emotion recognition using CNNs
- Multiple model architectures (Baseline, Deep CNN, Transfer Learning)
- Comprehensive training pipeline with callbacks
- Detailed evaluation metrics and visualizations
- Real-time webcam inference
- Video processing capabilities

### 🚧 In Progress (Phase 2: Audio & Multimodal)
- Audio emotion recognition
- Multimodal fusion (visual + audio)

## Quick Start

### Installation

```bash
# Clone repository
git clone <your-repo-url>
cd AvEmotion

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Mac/Linux
# venv\Scripts\activate   # On Windows

# Install dependencies
pip install -r requirements.txt
```

### Train a Model

```bash
# Train baseline model (recommended for first run)
python src/training/train.py --model baseline --epochs 30

# Train deep CNN
python src/training/train.py --model deep --epochs 50

# Train transfer learning model
python src/training/train.py --model mobilenet --epochs 40
```

### Evaluate

```bash
# Evaluate model performance
python src/evaluation/evaluate.py --model models/saved/baseline_TIMESTAMP_best.h5

# Visualize training history
python src/evaluation/visualize.py --csv outputs/baseline_TIMESTAMP_training.csv
```

### Real-Time Detection

```bash
# Run webcam emotion detection
python src/inference/predict.py --model models/saved/baseline_TIMESTAMP_best.h5 --mode webcam

# Detect emotion in single image
python src/inference/predict.py --model models/saved/baseline_TIMESTAMP_best.h5 --mode image --input path/to/image.jpg
```

## Project Structure

```
AvEmotion/
├── src/
│   ├── models/              # Model architectures
│   │   ├── baseline_improved.py
│   │   ├── deep_cnn.py
│   │   └── transfer_learning.py
│   ├── data/                # Data loading & augmentation
│   │   └── data_loader.py
│   ├── training/            # Training pipeline
│   │   └── train.py
│   ├── evaluation/          # Evaluation & visualization
│   │   ├── evaluate.py
│   │   └── visualize.py
│   └── inference/           # Real-time inference
│       └── predict.py
├── train/                   # Training dataset
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
├── test/                    # Test dataset (same structure)
├── models/saved/            # Trained models (created during training)
├── outputs/                 # Evaluation results (created during training)
├── logs/                    # TensorBoard logs (created during training)
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── TRAINING_GUIDE.md       # Detailed training guide
└── main.py                 # Original baseline script
```

## Model Architectures

### 1. Baseline Improved
- **3 convolutional blocks** (64, 128, 256 filters)
- Batch normalization
- Data augmentation
- Expected accuracy: **60-65%**

### 2. Deep CNN
- **4 convolutional blocks** (64, 128, 256, 512 filters)
- Global Average Pooling
- Extensive regularization
- Expected accuracy: **68-72%**

### 3. Transfer Learning (MobileNetV2)
- Pre-trained on ImageNet
- Fine-tuned for emotions
- Lightweight and fast
- Expected accuracy: **72-75%**

## Dataset

The project uses the **FER2013** dataset:
- **Training**: 28,709 images
- **Test**: 7,178 images
- **7 emotion classes**: angry, disgust, fear, happy, neutral, sad, surprise
- **Image size**: 48×48 grayscale

## Key Features

### Training Pipeline
✅ Data augmentation (rotation, shift, flip, zoom)
✅ Callbacks (ModelCheckpoint, EarlyStopping, ReduceLROnPlateau)
✅ TensorBoard logging
✅ CSV metrics export

### Evaluation
✅ Confusion matrix (raw & normalized)
✅ Per-class accuracy visualization
✅ Classification report (precision, recall, F1)
✅ Overfitting analysis

### Inference
✅ Real-time webcam detection
✅ Single image prediction
✅ Video processing
✅ Face detection integration (Haar Cascade)

## Results

### Expected Performance

| Model | Accuracy | Training Time (GPU) | Parameters |
|-------|----------|-------------------|------------|
| Baseline Improved | 60-65% | ~30 min | ~850K |
| Deep CNN | 68-72% | ~60 min | ~2.5M |
| MobileNetV2 | 72-75% | ~45 min | ~2.3M (mostly frozen) |

**Note**: FER2013 is challenging. Human agreement is ~65%. State-of-the-art is ~75%.

### Common Confusions
- Fear ↔ Surprise (both have wide eyes)
- Sad ↔ Neutral (subtle differences)
- Angry ↔ Disgust (similar facial muscle patterns)

## Learning Objectives

This project teaches:

### Computer Vision Fundamentals
- Convolutional Neural Networks (CNNs)
- Feature hierarchies (edges → textures → objects)
- Image preprocessing and normalization

### Deep Learning Best Practices
- Data augmentation strategies
- Overfitting prevention (dropout, batch norm)
- Training callbacks and learning rate schedules
- Transfer learning

### Model Evaluation
- Confusion matrix interpretation
- Precision, recall, F1-score
- Per-class performance analysis
- Identifying model weaknesses

### Software Engineering
- Project structure and modularity
- Command-line interfaces (argparse)
- Experiment tracking
- Code documentation

### Real-World Deployment
- Real-time inference
- Face detection integration
- Video processing
- Model optimization

## Future Roadmap

### Phase 2: Audio Emotion Recognition
- [ ] Audio feature extraction (MFCCs, spectrograms)
- [ ] Audio CNN/LSTM model
- [ ] Audio dataset integration (RAVDESS, TESS)

### Phase 3: Multimodal Fusion
- [ ] Early fusion (concatenate features)
- [ ] Late fusion (average predictions)
- [ ] Attention-based fusion
- [ ] Joint training

### Phase 4: Deployment
- [ ] REST API (FastAPI/Flask)
- [ ] Web interface
- [ ] Mobile app (TensorFlow Lite)
- [ ] Edge deployment (Raspberry Pi)

### Phase 5: Advanced Features
- [ ] Temporal emotion tracking (video sequences)
- [ ] Attention mechanisms (Grad-CAM visualization)
- [ ] Explainable AI (LIME, SHAP)
- [ ] Multi-face tracking

## Documentation

- **[TRAINING_GUIDE.md](TRAINING_GUIDE.md)**: Comprehensive training guide
- **Code documentation**: Detailed docstrings in all modules
- **Inline comments**: Explaining complex concepts

## Contributing

This is an educational project. Students should:
1. Experiment with different architectures
2. Try various hyperparameters
3. Document findings
4. Share insights with the team

## Resources

### Learning Materials
- [CS231n: CNNs for Visual Recognition](http://cs231n.stanford.edu/)
- [3Blue1Brown: Neural Networks](https://www.youtube.com/watch?v=aircAruvnKk)
- [Fast.ai: Practical Deep Learning](https://course.fast.ai/)

### Papers
- FER2013 Dataset: "Challenges in Representation Learning" (Goodfellow et al.)
- ResNet: "Deep Residual Learning" (He et al.)
- MobileNet: "Efficient Convolutional Neural Networks" (Howard et al.)

### Tools
- TensorFlow/Keras Documentation
- OpenCV Face Detection
- Matplotlib/Seaborn Visualization

## Troubleshooting

See [TRAINING_GUIDE.md](TRAINING_GUIDE.md) for:
- Common errors and solutions
- Training tips
- Hyperparameter tuning
- Performance optimization

## License

Educational project - feel free to learn and adapt!

## Acknowledgments

- FER2013 dataset creators
- TensorFlow and Keras teams
- OpenCV community

---

**Built with ❤️ for learning AI/ML fundamentals**
