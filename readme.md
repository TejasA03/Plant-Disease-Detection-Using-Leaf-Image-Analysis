# Plant Disease Detection

A deep learning-based system for detecting plant diseases using PyTorch and ResNet18. This project uses transfer learning to classify plant leaf diseases with high accuracy.

## Features

- **Transfer Learning**: Leverages pre-trained ResNet18 for efficient training
- **Image Processing**: Automatic image resizing and augmentation for training
- **GPU Support**: CUDA-enabled training for faster convergence
- **Model Persistence**: Trained model saved for inference
- **Batch Processing**: DataLoader for efficient batch training and validation

## Requirements

- Python 3.7+
- PyTorch
- torchvision
- NumPy
- Pillow (PIL)
- Matplotlib

## Installation

```bash
pip install torch torchvision numpy pillow matplotlib
```

## Project Structure

```
Plant Disease Detection/
├── Plant_disease.py      # Main training and inference script
├── readme.md             # This file
└── dataset/
    ├── train/            # Training images organized by class
    └── val/              # Validation images organized by class
```

## Usage

### Training

1. Organize your dataset in the following structure:
   ```
   dataset/
   ├── train/
   │   ├── class1/
   │   ├── class2/
   │   └── ...
   └── val/
       ├── class1/
       ├── class2/
       └── ...
   ```

2. Run the training script:
   ```bash
   python Plant_disease.py
   ```

### Inference

The script includes a `predict_image()` function for making predictions on new images:

```python
result = predict_image("test_leaf.jpg", model)
print("Prediction:", result)
```

## Model Architecture

- **Base Model**: ResNet18 (pretrained on ImageNet)
- **Input Size**: 224x224 pixels
- **Output**: Plant disease classification
- **Training**: Adam optimizer with learning rate 0.001
- **Epochs**: 15

## Configuration

- **Batch Size**: 32
- **Learning Rate**: 0.001
- **Image Size**: 224x224
- **Device**: GPU (CUDA) if available, else CPU

## Output

The trained model is saved as `plant_disease_model.pth` and can be loaded for inference on new images.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Author

Tejas Agrawal

## Acknowledgments

- PyTorch community for the excellent deep learning framework
- ImageNet pretrained models for transfer learning