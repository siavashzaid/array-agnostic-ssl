# Towards Microphone Array Geometry Agnostic Sound Source Characterization: A Message Passing Neural Network Approach

A deep learning model for **microphone array agnostic sound source localization and characterization (SSL / SSC)**: a single trained model that works with arbitrary microphone array geometries and numbers of microphones (tested with up to 128), without retraining.

This repository contains the code for the paper *"Towards Microphone Array Geometry Agnostic Sound Source Characterization: A Message Passing Neural Network Approach"* by Siavash Zaid, Adam Kujawski and Ennes Sarradj (Technische Universität Berlin), published in the *Proceedings of Forum Acusticum 2026* and presented at Forum Acusticum 2026 (Graz, Austria). It includes data generation, the proposed MPNN–Transformer model for sound source localization and characterization, the fixed-geometry baseline, training, hyperparameter tuning and evaluation scripts.

## Abstract

Sound Source Characterization (SSC) with microphone arrays has seen significant advances through deep learning. However, most data-driven methods are trained on data from a single, fixed microphone array geometry, making the resulting models geometry-specific and difficult to transfer to other configurations. Moreover, many architectures do not explicitly use sensor position information. To overcome this limitation, a Transformer architecture that uses a Message Passing Neural Network for array-agnostic SSC is proposed. The proposed model operates on a graph constructed from spatial and spectral information of the microphones, from which the location and strength of the dominant sound source in the region of interest is estimated. The model is evaluated across multiple array geometry classes, such as spiral, grid and randomized layouts, and different numbers of channels outside the training distribution, demonstrating robust generalization where a fixed-geometry baseline fails entirely. Furthermore, training with a variable number of microphones is shown to improve performance. To the authors' knowledge, this is the first work on grid-free SSC generalizing across large-scale array geometries of up to 128 microphones.

## Citation

```bibtex
@inproceedings{zaid2026geometryagnostic,
  title     = {Towards Microphone Array Geometry Agnostic Sound Source Characterization: A Message Passing Neural Network Approach},
  author    = {Zaid, Siavash and Kujawski, Adam and Sarradj, Ennes},
  booktitle = {Proceedings of Forum Acusticum 2026},
  address   = {Graz, Austria},
  year      = {2026}
}
