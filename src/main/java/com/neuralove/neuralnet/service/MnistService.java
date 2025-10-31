package com.neuralove.neuralnet.service;

import org.deeplearning4j.datasets.iterator.impl.MnistDataSetIterator;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import jakarta.annotation.PostConstruct;
import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.HashMap;
import java.util.Map;

@Service
public class MnistService {

    private static final Logger log = LoggerFactory.getLogger(MnistService.class);
    
    private final MultiLayerNetwork model;
    private final ImagePreprocessingService preprocessingService;
    
    private static final int BATCH_SIZE = 128;
    private static final int EPOCHS = 10;
    private static final String MODEL_FILENAME = "mnist-model.zip";
    private static final String OUTPUT_DIR = "processed_images";
    
    // MNIST class labels (digits 0-9)
    private static final String[] MNIST_LABELS = {
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"
    };

    public MnistService(MultiLayerNetwork model, ImagePreprocessingService preprocessingService) {
        this.model = model;
        this.preprocessingService = preprocessingService;
        
        // Create output directory if not exists
        try {
            Files.createDirectories(Paths.get(OUTPUT_DIR));
        } catch (IOException e) {
            log.error("Failed to create output directory", e);
        }
    }

    /**
     * Load model at startup if exists
     */
    @PostConstruct
    public void init() {
        File modelFile = new File(MODEL_FILENAME);
        if (modelFile.exists()) {
            try {
                log.info("Found existing model file: {}", MODEL_FILENAME);
                loadModel(MODEL_FILENAME);
                log.info("Model loaded successfully at startup");
            } catch (IOException e) {
                log.warn("Could not load model at startup: {}", e.getMessage());
            }
        } else {
            log.info("No existing model found. Train the model using POST /api/mnist/train");
        }
    }

    /**
     * Train the model on MNIST dataset
     */
    public Map<String, Object> trainModel() throws IOException {
        log.info("========================================");
        log.info("Starting MNIST model training");
        log.info("Configuration: {} epochs, batch size: {}", EPOCHS, BATCH_SIZE);
        log.info("========================================");
        
        long startTime = System.currentTimeMillis();
        
        // Load MNIST training data
        log.info("Loading MNIST training dataset (60,000 examples)...");
        DataSetIterator trainIterator = new MnistDataSetIterator(BATCH_SIZE, 60000, false);
        
        // Set up listener to monitor training
        model.setListeners(new ScoreIterationListener(10));
        
        // Train the model
        log.info("Beginning training process...");
        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            long epochStart = System.currentTimeMillis();
            log.info(">>> Starting epoch {}/{}", epoch + 1, EPOCHS);
            
            model.fit(trainIterator);
            trainIterator.reset();
            
            long epochTime = (System.currentTimeMillis() - epochStart) / 1000;
            log.info(">>> Completed epoch {}/{} in {} seconds", epoch + 1, EPOCHS, epochTime);
        }
        
        long trainingTime = (System.currentTimeMillis() - startTime) / 1000;
        log.info("Training completed in {} seconds ({} minutes)", trainingTime, trainingTime / 60);
        
        // Evaluate the model
        log.info("========================================");
        log.info("Evaluating model on test set...");
        Map<String, Object> results = evaluateModel();
        results.put("trainingTimeSeconds", trainingTime);
        results.put("epochs", EPOCHS);
        results.put("batchSize", BATCH_SIZE);
        
        // Save the model automatically
        log.info("========================================");
        log.info("Saving trained model to: {}", MODEL_FILENAME);
        saveModel(MODEL_FILENAME);
        results.put("modelSaved", true);
        results.put("modelFilename", MODEL_FILENAME);
        
        log.info("========================================");
        log.info("Training process completed successfully!");
        log.info("Accuracy: {}%", String.format("%.2f", results.get("accuracy")));
        log.info("========================================");
        
        return results;
    }

    /**
     * Evaluate model on test set
     */
    private Map<String, Object> evaluateModel() throws IOException {
        log.info("Evaluating model on test set...");
        
        // Load MNIST test data
        // Constructor: MnistDataSetIterator(batchSize, numExamples, useFashion)
        DataSetIterator testIterator = new MnistDataSetIterator(BATCH_SIZE, 10000, false);
        
        int correct = 0;
        int total = 0;
        
        while (testIterator.hasNext()) {
            DataSet testData = testIterator.next();
            INDArray features = testData.getFeatures();
            INDArray labels = testData.getLabels();
            
            INDArray predicted = model.output(features);
            
            for (int i = 0; i < predicted.rows(); i++) {
                int predictedClass = predicted.getRow(i).argMax().getInt(0);
                int actualClass = labels.getRow(i).argMax().getInt(0);
                
                if (predictedClass == actualClass) {
                    correct++;
                }
                total++;
            }
        }
        
        double accuracy = (double) correct / total * 100;
        
        log.info("Model accuracy: {}%", String.format("%.2f", accuracy));
        
        Map<String, Object> results = new HashMap<>();
        results.put("accuracy", accuracy);
        results.put("correct", correct);
        results.put("total", total);
        
        return results;
    }

    /**
     * Predict image from uploaded file
     */
    public Map<String, Object> predictImage(MultipartFile imageFile) throws IOException {
        log.info("Processing image: {}", imageFile.getOriginalFilename());
        
        String timestamp = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss"));
        String baseName = imageFile.getOriginalFilename() != null ? 
            imageFile.getOriginalFilename().replaceFirst("[.][^.]+$", "") : "image";
        
        // 1. Read original image
        BufferedImage originalImage = ImageIO.read(imageFile.getInputStream());
        
        // 2. Preprocess image
        INDArray imageArray = preprocessingService.preprocessImage(originalImage);
        
        // 3. Save preprocessed image
        BufferedImage processedImage = preprocessingService.preprocessToInvertedImage(originalImage);
        String processedPath = OUTPUT_DIR + "/" + baseName + "_28x28_inverted_" + timestamp + ".png";
        ImageIO.write(processedImage, "png", new File(processedPath));
        log.info("Saved preprocessed image to: {}", processedPath);
        
        // 4. Make prediction
        INDArray output = model.output(imageArray);
        int predictedClass = output.argMax(1).getInt(0);
        double confidence = output.getDouble(predictedClass) * 100;
        
        log.info("Prediction: {} ({}%) for image: {}", 
                MNIST_LABELS[predictedClass], String.format("%.2f", confidence), imageFile.getOriginalFilename());
        
        // Log all probabilities
        StringBuilder probabilitiesLog = new StringBuilder("\nClass probabilities:");
        for (int i = 0; i < MNIST_LABELS.length; i++) {
            double probability = output.getDouble(i) * 100;
            probabilitiesLog.append(String.format("\n  %s: %.2f%%", MNIST_LABELS[i], probability));
        }
        log.info(probabilitiesLog.toString());
        
        // 5. Build response
        Map<String, Object> result = new HashMap<>();
        result.put("filename", imageFile.getOriginalFilename());
        result.put("predictedClass", predictedClass);
        result.put("predictedLabel", MNIST_LABELS[predictedClass]);
        result.put("confidence", confidence);
        result.put("processedImagePath", processedPath);
        
        // Add all probabilities
        Map<String, Double> probabilities = new HashMap<>();
        for (int i = 0; i < MNIST_LABELS.length; i++) {
            probabilities.put(MNIST_LABELS[i], output.getDouble(i) * 100);
        }
        result.put("probabilities", probabilities);
        
        return result;
    }

    /**
     * Save the trained model to file
     */
    private void saveModel(String filepath) throws IOException {
        File file = new File(filepath);
        model.save(file);
        log.info("Model saved to: {}", filepath);
    }

    /**
     * Load a previously trained model
     */
    private void loadModel(String filepath) throws IOException {
        File file = new File(filepath);
        MultiLayerNetwork loadedModel = MultiLayerNetwork.load(file, true);
        model.setParams(loadedModel.params());
        log.info("Model loaded from: {}", filepath);
    }
}
