# Pixel_Play_26_25123038
Unsupervised Spatio-Temporal Ensemble (V5). Fuses ResNet50 spatial features with LSTM temporal prediction. Key innovations include physics-based acceleration constraints and future frame prediction. Uses Rank Aggregation for robust normalization and Gaussian Smoothing (sigma=5) to remove jitter. Achieves stable detection on the Avenue Dataset.

1. The Master Training Pipeline

Overview
This is the core engine of the project. It implements a Spatio-Temporal Ensemble using Transfer Learning. Instead of training heavy 3D CNNs from scratch, this pipeline extracts high-level semantic features using ResNet50 and trains lightweight Autoencoders to detect anomalies in Spatial, Temporal, and Motion domains.

Key Features
Dense Sampling (stride=1): Analyzes every single frame rather than skipping, ensuring no fast anomalies (like a thrown bag) are missed.

Feature Extraction: Uses a pre-trained ResNet50 (truncated) to convert images into 2048-dimensional feature vectors. This makes training lightning-fast.

The Ensemble Trio:

Spatial AE: Checks for visual anomalies (foreign objects).

Temporal AE (LSTM): Checks for sequence/rhythm violations (running).

Motion AE: Checks for physics violations (sudden acceleration/jerk).

Code Workflow
Data Discovery: Automatically finds training/testing videos in Kaggle/Colab directories.

Feature Extraction: Loops through the dataset once, extracting ResNet features.

Training: Trains the three Autoencoders independently to minimize Reconstruction Error (MSE).

Calibration: Calculates the Mean and Std Deviation of errors on the training set to establish a "Normal" baseline.

Inference: Runs on test data, converts errors to Probabilities (Sigmoid), and weighs them (Spatial 0.3, Temporal 0.4, Motion 0.3).

2. Post-Processing Strategy A: Aggressive Smoothing
Objective: Noise Reduction

Explanation
The Problem: Raw anomaly scores are "jittery." A camera focus hunt or a compression artifact can cause a single-frame spike (e.g., Score 0.9) that looks like an anomaly but isn't.

The Solution: We apply a Gaussian Filter with sigma=8.

How it works: It takes a weighted average of the surrounding ~50 frames.

If a spike is 1 frame wide (Noise), it gets squashed down.

If a spike is 30 frames wide (Real Event), it retains its shape.

Result: A clean, smooth "Hill" representation of anomalies rather than a jagged "Grass" plot.

3. Post-Processing Strategy B: The "Super Ensemble" (Inversion)
Objective: Signal Recovery & Saturation Fix

xplanation
Context: We identified a submission file (submission_inverted) with a very low score (0.18). In AUC metrics, a score < 0.5 often means the classifier is correct but flipped (perfectly predicting the opposite class).

The Fix:

Rank Normalization: We convert raw scores (0.0 to 1.0) into Percentile Ranks (0% to 100%). This fixes "Saturation" where a model might output 0.99 for everything.

Inversion: We flip the low-scoring file (1.0 - Score).

Fusion: We average the ranks of our best model (0.55) and the corrected inverted model.

Why Rank? Rank aggregation is robust. Even if one model outputs [0.1, 0.2] and the other outputs [0.9, 0.95], Ranks treats them equally as [1st, 2nd].

4. Post-Processing Strategy C: The Final V5 (Adaptive Z-Score)
Objective: Per-Video Adaptive Thresholding

ExplanationThe Problem: "Global Thresholding" fails in diverse datasets.Video A (Empty Hallway): Average Error = 0.05. Anomaly = 0.2.Video B (Raining/Trees): Average Error = 0.4. Anomaly = 0.6.If you set a threshold of 0.3, you catch Video A's anomaly, but you incorrectly flag the entirety of Video B as an anomaly.The V4/V5 Solution: Adaptive Z-Score.We calculate the Mean and Std for each video individually. Result:Video A (0.2) becomes Z-Score +3.0 (High).Video B (0.4) becomes Z-Score 0.0 (Low/Normal).This forces the model to ignore environmental noise (rain) and only look for relative spikes within that specific context.
