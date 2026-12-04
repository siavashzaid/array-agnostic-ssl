# Towards Microphone Array Geometry Agnostic Sound Source Characterization: A Message Passing Neural Network Approach

A single neural network that localizes a sound source and estimates its strength from microphone array data, for **arbitrary array geometries and numbers of microphones** (tested with up to 128) without retraining.

This repository contains the code for our paper presented at Forum Acusticum 2026 (Graz, Austria), see [Citation](#citation): the MPNN–Transformer model, the fixed-geometry baseline, data generation with [AcouPipe](https://github.com/adku1173/acoupipe), training, evaluation and the hyperparameter search.

## Abstract

Sound Source Characterization (SSC) with microphone arrays has seen significant advances through deep learning. However, most data-driven methods are trained on data from a single, fixed microphone array geometry, making the resulting models geometry-specific and difficult to transfer to other configurations. Moreover, many architectures do not explicitly use sensor position information. To overcome this limitation, a Transformer architecture that uses a Message Passing Neural Network for array-agnostic SSC is proposed. The proposed model operates on a graph constructed from spatial and spectral information of the microphones, from which the location and strength of the dominant sound source in the region of interest is estimated. The model is evaluated across multiple array geometry classes, such as spiral, grid and randomized layouts, and different numbers of channels outside the training distribution, demonstrating robust generalization where a fixed-geometry baseline fails entirely. Furthermore, training with a variable number of microphones is shown to improve performance. To the authors' knowledge, this is the first work on grid-free SSC generalizing across large-scale array geometries of up to 128 microphones.

## Installation

```bash
conda env create -f environment.yml
conda activate array-agnostic-ssl
pip install -e .            # installs the ssc package from src/
pip install -e ".[hpo]"     # optional: Ray Tune for the hyperparameter search
```

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{zaid2026geometryagnostic,
  title     = {Towards Microphone Array Geometry Agnostic Sound Source Characterization: A Message Passing Neural Network Approach},
  author    = {Zaid, Siavash and Kujawski, Adam and Sarradj, Ennes},
  booktitle = {Proceedings of Forum Acusticum 2026},
  address   = {Graz, Austria},
  year      = {2026}
}
```

## License

This project is licensed under the BSD 3-Clause License, see [LICENSE](LICENSE).
