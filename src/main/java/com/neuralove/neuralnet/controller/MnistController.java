package com.neuralove.neuralnet.controller;

import com.neuralove.neuralnet.service.MnistService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.util.HashMap;
import java.util.Map;

@RestController
@RequestMapping("/api/mnist")
public class MnistController {

    private static final Logger log = LoggerFactory.getLogger(MnistController.class);
    
    private final MnistService mnistService;

    public MnistController(MnistService mnistService) {
        this.mnistService = mnistService;
    }

    /**
     * Train the neural network model
     */
    @PostMapping("/train")
    public ResponseEntity<Map<String, Object>> trainModel() {
        try {
            log.info("Received request to train MNIST model");
            Map<String, Object> results = mnistService.trainModel();
            return ResponseEntity.ok(results);
        } catch (Exception e) {
            log.error("Error training model", e);
            Map<String, Object> error = new HashMap<>();
            error.put("error", "Failed to train model");
            error.put("message", e.getMessage());
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR).body(error);
        }
    }

    /**
     * Predict the class of an uploaded image
     */
    @PostMapping("/predict")
    public ResponseEntity<Map<String, Object>> predictImage(@RequestParam("image") MultipartFile imageFile) {
        try {
            if (imageFile.isEmpty()) {
                Map<String, Object> error = new HashMap<>();
                error.put("error", "No image file provided");
                return ResponseEntity.badRequest().body(error);
            }

            log.info("Received prediction request for image: {}", imageFile.getOriginalFilename());

            Map<String, Object> prediction = mnistService.predictImage(imageFile);
            return ResponseEntity.ok(prediction);

        } catch (Exception e) {
            log.error("Error predicting image", e);
            Map<String, Object> error = new HashMap<>();
            error.put("error", "Failed to predict image");
            error.put("message", e.getMessage());
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR).body(error);
        }
    }
}
