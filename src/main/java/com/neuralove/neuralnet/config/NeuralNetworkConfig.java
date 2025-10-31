package com.neuralove.neuralnet.config;

import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.layers.DenseLayer;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class NeuralNetworkConfig {

    private static final int INPUT_SIZE = 28 * 28; // 28*28 = 784
    private static final int NUM_CLASSES = 10;
    private static final int HIDDEN_LAYER_1 = 512;
    private static final int HIDDEN_LAYER_2 = 256;
    private static final double LEARNING_RATE = 0.001;

    @Bean
    public MultiLayerNetwork mnistModel() {
        MultiLayerConfiguration config = new NeuralNetConfiguration.Builder()
                .seed(42)
                .weightInit(WeightInit.XAVIER)
                .updater(new Adam(LEARNING_RATE))
                .list()
                .layer(0, new DenseLayer.Builder()
                        .nIn(INPUT_SIZE)
                        .nOut(HIDDEN_LAYER_1)
                        .activation(Activation.RELU)
                        .build())
                .layer(1, new DenseLayer.Builder()
                        .nIn(HIDDEN_LAYER_1)
                        .nOut(HIDDEN_LAYER_2)
                        .activation(Activation.RELU)
                        .build())
                .layer(2, new OutputLayer.Builder(LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
                        .nIn(HIDDEN_LAYER_2)
                        .nOut(NUM_CLASSES)
                        .activation(Activation.SOFTMAX)
                        .build())
                .build();

        MultiLayerNetwork model = new MultiLayerNetwork(config);
        model.init();
        
        return model;
    }
    
}
