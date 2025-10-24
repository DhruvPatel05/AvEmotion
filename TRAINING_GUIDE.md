# AvEmotion Training Guide

Complete guide for training and evaluating emotion detection models.

## Quick Start

### 1. Setup Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Mac/Linux)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Your First Model

```bash
# Train baseline improved model
python src/training/train.py \
    --model baseline \
    --epochs 30 \
    --batch-size 64 \
    --train-dir train \
    --test-dir test
```

### 3. Evaluate the Model

```bash
# Evaluate trained model
python src/evaluation/evaluate.py \
    --model models/saved/baseline_YYYYMMDD_HHMMSS_best.h5 \
    --test-dir test
```

### 4. Visualize Training

```bash
# Visualize training history
python src/evaluation/visualize.py \
    --csv outputs/baseline_YYYYMMDD_HHMMSS_training.csv
```

### 5. Run Inference

```bash
# Webcam inference (real-time)
python src/inference/predict.py \
    --model models/saved/baseline_YYYYMMDD_HHMMSS_best.h5 \
    --mode webcam

# Single image
python src/inference/predict.py \
    --model models/saved/baseline_YYYYMMDD_HHMMSS_best.h5 \
    --mode image \
    --input path/to/image.jpg
```

---

## Model Architectures

### Baseline Improved
- **Complexity**: Low
- **Training time**: ~30 min (on GPU)
- **Expected accuracy**: 60-65%
- **Best for**: Learning fundamentals

```bash
python src/training/train.py --model baseline
```

### Deep CNN
- **Complexity**: Medium
- **Training time**: ~60 min (on GPU)
- **Expected accuracy**: 68-72%
- **Best for**: Better performance

```bash
python src/training/train.py --model deep --epochs 50
```

### Transfer Learning (MobileNetV2)
- **Complexity**: High
- **Training time**: ~45 min (on GPU)
- **Expected accuracy**: 72-75%
- **Best for**: State-of-the-art results

```bash
python src/training/train.py \
    --model mobilenet \
    --epochs 40 \
    --learning-rate 0.0001
```

---

## Training Parameters

### Key Hyperparameters

| Parameter | Default | Description | Tips |
|-----------|---------|-------------|------|
| `--epochs` | 30 | Max training epochs | Use 30-50 for baseline, 40-60 for deep models |
| `--batch-size` | 64 | Images per batch | Reduce if out of memory (32, 16) |
| `--learning-rate` | 0.001 | Initial LR | Use 0.0001 for transfer learning |
| `--img-size` | 48 | Image dimension | Keep at 48 for FER2013 dataset |

### Data Augmentation

**Enabled by default**. To disable:

```bash
python src/training/train.py --model baseline --no-augmentation
```

**Warning**: Disabling augmentation will cause severe overfitting!

---

## Understanding Results

### 1. Training Curves

After training, check `outputs/training_history.png`:

**Good training:**
```
Train acc:     ──────────── (steadily increasing)
Val acc:       ───────────  (following train acc)
Small gap between train/val
```

**Overfitting:**
```
Train acc:     ──────────── (keeps increasing)
Val acc:       ────────     (plateaus or decreases)
Large gap (>15%)
```

**Underfitting:**
```
Train acc:     ────────     (plateaus early)
Val acc:       ────────     (plateaus early)
Both low (<60%)
```

### 2. Confusion Matrix

Check `outputs/evaluation/confusion_matrix.png`:

- **Diagonal = correct predictions** (should be bright)
- **Off-diagonal = confusions** (should be dark)

**Common confusions:**
- Fear ↔ Surprise (both have wide eyes)
- Sad ↔ Neutral (subtle differences)
- Angry ↔ Disgust (similar facial features)

### 3. Per-Class Accuracy

Check `outputs/evaluation/per_class_accuracy.png`:

- Green bars: Good (>70%)
- Orange bars: Medium (50-70%)
- Red bars: Poor (<50%)

**If a class is performing poorly:**
- Check if it has fewer training samples
- Look at confusion matrix to see what it's confused with
- Consider collecting more data for that emotion

---

## Troubleshooting

### Issue: "Out of memory" error

**Solution**: Reduce batch size

```bash
python src/training/train.py --model baseline --batch-size 32
```

### Issue: Model not improving after 5 epochs

**Possible causes:**
1. Learning rate too low → Increase to 0.01
2. Model too simple → Try `--model deep`
3. No data augmentation → Remove `--no-augmentation`

### Issue: High training accuracy but low validation accuracy

**This is overfitting!**

**Solutions:**
1. Enable data augmentation (default)
2. Add more dropout
3. Use simpler model
4. Get more training data

### Issue: Both train and val accuracy are low

**This is underfitting!**

**Solutions:**
1. Train for more epochs (--epochs 50)
2. Use deeper model (--model deep)
3. Increase learning rate (--learning-rate 0.01)
4. Check if data is loading correctly

---

## Experiment Tracking

### Organized Workflow

1. **Train model** → Saves to `models/saved/`
2. **Training logs** → Saved to `outputs/`
3. **Evaluate** → Results in `outputs/evaluation/`
4. **Visualize** → Plots in `outputs/visualization/`

### Compare Multiple Runs

Keep track of your experiments:

```bash
# Run 1: Baseline
python src/training/train.py --model baseline --epochs 30

# Run 2: Baseline with more epochs
python src/training/train.py --model baseline --epochs 50

# Run 3: Deep model
python src/training/train.py --model deep --epochs 50

# Compare results by looking at CSV files in outputs/
```

---

## Advanced Topics

### Fine-Tuning Transfer Learning

1. **First**: Train with frozen base model

```bash
python src/training/train.py --model mobilenet --epochs 20
```

2. **Then**: Fine-tune (manually edit code to unfreeze layers)

### Custom Callbacks

Edit `src/training/train.py` to add:
- Custom learning rate schedules
- Gradient clipping
- Custom metrics

### Ensemble Models

Train multiple models and average predictions for better accuracy.

---

## Next Steps

After getting good results:

1. **Deploy** → Create web app with Flask/FastAPI
2. **Optimize** → Quantize model for mobile/edge devices
3. **Multimodal** → Add audio emotion detection
4. **Improve** → Collect more data, try different architectures

---

## Common Questions

**Q: How long does training take?**
A: On GPU: 30-60 min. On CPU: 3-6 hours.

**Q: What's a good accuracy?**
A: FER2013 is challenging:
- 60-65%: Good for baseline
- 68-72%: Very good
- 72-75%: State-of-the-art
- 65%: Human agreement level

**Q: Should I use grayscale or RGB?**
A: Grayscale for baseline/deep models (faster). RGB for transfer learning (required).

**Q: Can I use my own dataset?**
A: Yes! Just organize it like:
```
data/
  train/
    emotion1/
    emotion2/
  test/
    emotion1/
    emotion2/
```

---

For more help, see:
- Model architectures: `src/models/`
- Data loading: `src/data/data_loader.py`
- Training script: `src/training/train.py`
