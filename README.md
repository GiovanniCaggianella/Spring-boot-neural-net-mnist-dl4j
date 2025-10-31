# Spring Boot Neural Network - MNIST

Spring Boot project with Java 17 that implements a neural network using DeepLearning4J (DL4J) to classify the MNIST dataset (handwritten digits from 0 to 9).

## 🎯 Features

- **Framework**: Spring Boot 3.1.5
- **Deep Learning**: DeepLearning4J 1.0.0-M2.1
- **Dataset**: MNIST (60,000 training images, 10,000 test images)
- **Architecture**: Feed-forward neural network with 3 layers
  - Input: 784 neurons (28x28 pixels)
  - Hidden Layer 1: 512 neurons (ReLU)
  - Hidden Layer 2: 256 neurons (ReLU)
  - Output: 10 neurons (Softmax)
- **Automatic loading**: Saved model is automatically loaded at startup
- **Image prediction**: Image upload with automatic preprocessing

## 📋 Prerequisites

- Java 17 (JDK 17) or higher
- Maven 3.x

## 📁 Project Structure

```
spring-neural-net/
├── src/
│   └── main/
│       ├── java/com/neuralove/neuralnet/
│       │   ├── NeuralNetApplication.java
│       │   ├── config/
│       │   │   └── NeuralNetworkConfig.java
│       │   ├── controller/
│       │   │   └── MnistController.java
│       │   └── service/
│       │       ├── MnistService.java
│       │       └── ImagePreprocessingService.java
│       └── resources/
│           └── application.properties
├── processed_images/          # Preprocessed saved images
├── mnist-model.zip           # Saved model (after training)
├── pom.xml
```

## 🚀 Installation and Execution

### 1. Clone and build

```bash
git clone <repository-url>
cd "Spring neural net"
mvn clean install
```

### 2. Start the application

```bash
mvn spring-boot:run
```

The application will be available at `http://localhost:8080`

**On startup**: If a `mnist-model.zip` file exists, it is automatically loaded, otherwise train the model.

## 🔌 API Endpoints

### 1. Train Model

Trains the neural network on the MNIST dataset (includes evaluation and automatic saving).

```bash
POST http://localhost:8080/api/mnist/train
```

**Response**:
```json
{
  "accuracy": 97.85,
  "correct": 9785,
  "total": 10000,
  "trainingTimeSeconds": 145,
  "epochs": 10,
  "batchSize": 128,
  "modelSaved": true,
  "modelFilename": "mnist-model.zip"
}
```

**Notes**: 
- Training takes a few minutes
- Automatically saves the model as `mnist-model.zip`
- Automatically evaluates on the test set

### 2. Predict Image

Predicts the digit from an uploaded image.

```bash
POST http://localhost:8080/api/mnist/predict
Content-Type: multipart/form-data
Body: image (file)
```

**Response**:
```json
{
  "filename": "cinque.jpg",
  "predictedClass": 5,
  "predictedLabel": "5",
  "confidence": 98.76,
  "processedImagePath": "processed_images/cinque_28x28_inverted_20251026_143022.jpg",
  "probabilities": {
    "0": 0.02,
    "1": 0.15,
    "2": 0.08,
    "3": 0.12,
    "4": 0.05,
    "5": 98.76,
    "6": 0.32,
    "7": 0.25,
    "8": 0.15,
    "9": 0.10
  }
}
```

## 💻 Usage Examples

### PowerShell (Windows)

```powershell
# Start training
curl.exe -X POST http://localhost:8080/api/mnist/train

# Predict an image
curl.exe -X POST http://localhost:8080/api/mnist/predict -F "image=@example_images/tre.jpeg"
```

### Bash (Linux/Mac)

```bash
# Start training
curl -X POST http://localhost:8080/api/mnist/train

# Predict an image
curl -X POST http://localhost:8080/api/mnist/predict \
  -F "image=@example_images/tre.jpeg" \
  -H "Accept: application/json" | python -m json.tool
```

## 🖼️ Image Preprocessing

The `ImagePreprocessingService` automatically processes uploaded images:

1. **Conversion**: Converts to grayscale
2. **Resize**: Resizes to 28x28 pixels
3. **Binarization**: Applies dynamic threshold to separate foreground/background
4. **Centering**: Centers the image using the center of mass
5. **Normalization**: Normalized pixel values (0-1)
6. **Saving**: Saves the preprocessed image in `processed_images/`

**Supported formats**: JPEG, PNG, BMP, and other common formats.

## ⚙️ Configuration

### Model Parameters

Editable in `MnistService.java`:
- **Epochs**: `EPOCHS = 10`
- **Batch Size**: `BATCH_SIZE = 128`
- **Model Filename**: `MODEL_FILENAME = "mnist-model.zip"`

Editable in `NeuralNetworkConfig.java`:
- **Learning Rate**: `LEARNING_RATE = 0.001`
- **Hidden Layer 1**: `HIDDEN_LAYER_1 = 512`
- **Hidden Layer 2**: `HIDDEN_LAYER_2 = 256`
- **Weight Initialization**: `WeightInit.XAVIER`
- **Optimizer**: `Adam`

## 🎓 Technical Notes

- **Typical accuracy**: 97-98% on test set
- **Training time**: 2-3 minutes on modern CPU (depends on hardware)
- **Saved model size**: ~7MB
- **Backend**: CPU (ND4J), configurable for GPU
- **Weight initialization**: Xavier
- **Loss function**: Negative Log Likelihood
- **Activation functions**: ReLU (hidden), Softmax (output)

## 📦 Main Dependencies

- Spring Boot 3.1.5
- DeepLearning4J 1.0.0-M2.1
- ND4J (CPU backend)
- SLF4J for logging

## 📄 License

This project is provided as an educational example.

## 👤 Author

Giovanni Caggianella
