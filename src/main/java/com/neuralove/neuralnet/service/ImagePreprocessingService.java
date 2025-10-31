package com.neuralove.neuralnet.service;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.springframework.stereotype.Service;

import java.awt.*;
import java.awt.image.BufferedImage;

@Service
public class ImagePreprocessingService {

    private static final int TARGET_SIZE = 28;

    /**
     * Preprocess image and convert to INDArray for model input
     */
    public INDArray preprocessImage(BufferedImage originalImage) {
        BufferedImage processedImage = preprocessToInvertedImage(originalImage);
        return imageToArray(processedImage);
    }

    /**
     * Preprocess image and return as BufferedImage (for saving)
     */
    public BufferedImage preprocessToInvertedImage(BufferedImage originalImage) {
        // 1. Convert to grayscale and resize to 28x28
        BufferedImage gray28x28 = convertAndResize(originalImage);
        
        // 2. Apply dynamic thresholding (binarization)
        BufferedImage binarized = binarize(gray28x28);

        // 3. Center the image using center of mass
        return centerImage(binarized);
    }

    /**
     * Convert to grayscale and resize to 28x28
     */
    private BufferedImage convertAndResize(BufferedImage original) {
        // Convert to grayscale
        BufferedImage gray = new BufferedImage(
            original.getWidth(),
            original.getHeight(),
            BufferedImage.TYPE_BYTE_GRAY
        );
        Graphics2D g = gray.createGraphics();
        g.drawImage(original, 0, 0, null);
        g.dispose();

        // Resize to 28x28
        Image scaled = gray.getScaledInstance(TARGET_SIZE, TARGET_SIZE, Image.SCALE_SMOOTH);
        BufferedImage resized = new BufferedImage(TARGET_SIZE, TARGET_SIZE, BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D g2 = resized.createGraphics();
        g2.drawImage(scaled, 0, 0, null);
        g2.dispose();

        return resized;
    }

    /**
     * Apply dynamic thresholding to binarize the image
     */
    private BufferedImage binarize(BufferedImage gray28x28) {
        // Calculate average brightness for dynamic threshold
        long sum = 0;
        for (int y = 0; y < TARGET_SIZE; y++) {
            for (int x = 0; x < TARGET_SIZE; x++) {
                int rgb = gray28x28.getRGB(x, y);
                int gray = rgb & 0xFF;
                sum += gray;
            }
        }
        int avgBrightness = (int)(sum / (TARGET_SIZE * TARGET_SIZE));
        int threshold = avgBrightness - 5;
        
        BufferedImage bin = new BufferedImage(TARGET_SIZE, TARGET_SIZE, BufferedImage.TYPE_BYTE_GRAY);

        for (int y = 0; y < TARGET_SIZE; y++) {
            for (int x = 0; x < TARGET_SIZE; x++) {
                int rgb = gray28x28.getRGB(x, y);
                int gray = rgb & 0xFF;

                // Darker parts become black (digit), lighter parts become white (background)
                int binaryGray = gray < threshold ? 0 : 255;
                int binaryRgb = (binaryGray << 16) | (binaryGray << 8) | binaryGray;
                bin.setRGB(x, y, binaryRgb);
            }
        }

        return bin;
    }

    /**
     * Center the foreground (black pixels) using center of mass
     */
    private BufferedImage centerImage(BufferedImage src) {
        int w = src.getWidth();
        int h = src.getHeight();
        
        // Calculate center of mass
        long sumX = 0, sumY = 0, count = 0;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int v = src.getRGB(x, y) & 0xFF;
                if (v == 0) { // black pixel = foreground
                    sumX += x;
                    sumY += y;
                    count++;
                }
            }
        }
        
        if (count == 0) return src; // nothing to center

        int cx = (int)(sumX / count);
        int cy = (int)(sumY / count);

        int shiftX = (w / 2) - cx;
        int shiftY = (h / 2) - cy;

        // Create centered image
        BufferedImage out = new BufferedImage(w, h, BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D g = out.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, w, h);
        g.drawImage(src, shiftX, shiftY, null);
        g.dispose();

        return out;
    }

    /**
     * Convert BufferedImage to INDArray for model input
     */
    private INDArray imageToArray(BufferedImage image) {
        double[] pixels = new double[TARGET_SIZE * TARGET_SIZE];

        for (int y = 0; y < TARGET_SIZE; y++) {
            for (int x = 0; x < TARGET_SIZE; x++) {
                int rgb = image.getRGB(x, y);
                int gray = rgb & 0xFF;
                // Invert values: white background (255) -> 0, black digit (0) -> 1
                pixels[y * TARGET_SIZE + x] = (255 - gray) / 255.0;
            }
        }

        return Nd4j.create(pixels, new int[]{1, TARGET_SIZE * TARGET_SIZE});
    }
}
