# Diabetic Retinopathy Detection - Edge AI Assignment Report

## Project Overview

This project implements an **Edge AI-based Diabetic Retinopathy (DR) Detection System** using a Flutter mobile application with an on-device TensorFlow Lite model. The system enables real-time detection of diabetic retinopathy severity from retinal images.

---

## Problem Statement

Diabetic Retinopathy is a diabetes complication that affects the eyes and can lead to blindness if not detected early. Early detection through screening is crucial for preventing vision loss. This project aims to provide an accessible, mobile-based solution for DR screening.

---

## Dataset

- **Source**: APTOS 2019 Blindness Detection (Kaggle Competition)
- **Total Images**: ~4,000+ retinal images
- **Training Set**: 3,824 images
- **Testing Set**: 275 images
- **Classes**: 5 severity levels

| Class | Label | Description |
|-------|-------|-------------|
| 0 | No DR | No diabetic retinopathy |
| 1 | Mild | Mild non-proliferative DR |
| 2 | Moderate | Moderate non-proliferative DR |
| 3 | Severe | Severe non-proliferative DR |
| 4 | Proliferative DR | Proliferative diabetic retinopathy |

---

## Model Architecture

### Convolutional Neural Network (CNN) - Sequential Model

The model uses a custom CNN architecture built with TensorFlow/Keras:

```
Input Layer: 224x224x3 (RGB Image)
    ↓
Conv2D (64 filters, 3x3) + ReLU
MaxPooling2D (2x2)
    ↓
Conv2D (64 filters, 3x3) + ReLU
MaxPooling2D (2x2)
    ↓
Conv2D (128 filters, 3x3) + ReLU
MaxPooling2D (2x2)
    ↓
Conv2D (128 filters, 3x3) + ReLU
MaxPooling2D (2x2)
    ↓
Flatten
Dropout (0.5)
    ↓
Dense (512 neurons) + ReLU
    ↓
Dense (5 neurons) + Softmax
    ↓
Output: 5 class probabilities
```

### Model Configuration
- **Input Size**: 224 × 224 × 3
- **Optimizer**: RMSprop
- **Loss Function**: Categorical Cross-entropy
- **Regularization**: Dropout (50%)
- **Training Epochs**: 10+

---

## Data Preprocessing

- **Image Rescaling**: Normalized pixel values to [0, 1] range
- **Target Size**: Resized to 224×224 pixels
- **Data Generator**: Keras `ImageDataGenerator` with rescaling

```python
training_datagen = ImageDataGenerator(rescale=1./255)
testing_datagen = ImageDataGenerator(rescale=1./255)
```

---

## Model Conversion for Edge Deployment

### TensorFlow Lite Conversion

The trained Keras model was converted to TensorFlow Lite format for mobile deployment:

```python
converter = tf.lite.TFLiteConverter.from_keras_model_file(keras_model)
tflite_model = converter.convert()
```

### CoreML Conversion (iOS)

For iOS deployment, the model was also converted to CoreML format:

```python
coreml_model = coremltools.converters.keras.convert(
    model, 
    input_names="image",
    image_input_names="image",
    class_labels=target_names
)
```

---

## Mobile Application

### Technology Stack

| Component | Technology |
|-----------|------------|
| Framework | Flutter |
| Language | Dart |
| ML Runtime | TensorFlow Lite (`tflite_flutter`) |
| Image Processing | `image` package |
| Camera | `camera` plugin |
| Gallery | `image_picker` plugin |

### Features

1. **Real-time Camera Capture**: Capture retinal images using device camera
2. **Gallery Upload**: Upload existing retinal images from gallery
3. **On-device Inference**: Run TFLite model locally without internet
4. **Severity Classification**: Classify into 5 DR severity levels
5. **Confidence Display**: Show prediction confidence percentage
6. **Color-coded Results**: Visual indicators for severity levels

### Application Flow

```
┌─────────────────┐
│   App Launch    │
└────────┬────────┘
         ↓
┌─────────────────┐
│ Initialize      │
│ - Camera        │
│ - TFLite Model  │
│ - Labels        │
└────────┬────────┘
         ↓
┌─────────────────┐
│ Capture/Upload  │
│ Retinal Image   │
└────────┬────────┘
         ↓
┌─────────────────┐
│ Preprocessing   │
│ - Resize 224x224│
│ - Normalize     │
└────────┬────────┘
         ↓
┌─────────────────┐
│ TFLite Inference│
└────────┬────────┘
         ↓
┌─────────────────┐
│ Display Result  │
│ - Class Label   │
│ - Confidence %  │
└─────────────────┘
```

---

## Project Structure

```
drdr/
├── lib/
│   └── main.dart           # Flutter application code
├── model/
│   ├── modelUltra.tflite   # TFLite model for inference
│   ├── converted_model.tflite
│   ├── labels.txt          # Class labels
│   └── Sequential_Model.ipynb  # Training notebook
├── android/                # Android platform files
├── ios/                    # iOS platform files
├── pubspec.yaml           # Flutter dependencies
└── README.md
```

---

## Dependencies

```yaml
dependencies:
  flutter: sdk
  camera: ^0.11.0+2
  tflite_flutter: ^0.11.0
  image: ^4.1.7
  permission_handler: ^11.3.1
  image_picker: ^1.0.7
```

---

## Key Implementation Details

### Image Preprocessing (Mobile)

```dart
// Resize to 224x224
img.Image resizedImage = img.copyResize(
  originalImage,
  width: 224,
  height: 224,
);

// Normalize pixel values to [0, 1]
var input = List.generate(224, (y) => 
  List.generate(224, (x) {
    final pixel = resizedImage.getPixel(x, y);
    return [
      pixel.r / 255.0,
      pixel.g / 255.0,
      pixel.b / 255.0,
    ];
  }),
);
```

### TFLite Inference

```dart
// Run inference
_interpreter.run([input], output);

// Get prediction with highest probability
List<double> probabilities = output[0].cast<double>();
int maxIndex = probabilities.indexOf(probabilities.reduce(max));
```

---

## Advantages of Edge AI Approach

| Advantage | Description |
|-----------|-------------|
| **Privacy** | Patient data stays on device |
| **Offline** | Works without internet connectivity |
| **Low Latency** | Real-time inference |
| **Cost Effective** | No server infrastructure needed |
| **Accessibility** | Can be used in remote areas |

---

## Limitations & Future Work

### Current Limitations
- Model accuracy depends on image quality
- Limited to 5 severity classifications
- Single model architecture

### Future Improvements
- Implement data augmentation for better generalization
- Add model quantization for smaller model size
- Implement transfer learning with pretrained models (ResNet, EfficientNet)
- Add batch inference capability
- Implement model versioning and updates

---

## Conclusion

This project successfully demonstrates the implementation of an Edge AI solution for Diabetic Retinopathy detection. The combination of a CNN model trained on the APTOS dataset and a Flutter mobile application enables accessible, offline, and privacy-preserving DR screening. The TensorFlow Lite conversion allows efficient on-device inference, making this solution suitable for deployment in resource-constrained environments.

---

## References

1. APTOS 2019 Blindness Detection - Kaggle Competition
2. TensorFlow Lite Documentation
3. Flutter Documentation
4. tflite_flutter package

---

