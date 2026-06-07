# AG-Voxel2Mesh:Robust Attention- and Gating-Enhanced Voxel2Mesh Architecture for Pulmonary Nodule Malignancy Prediction

This project is based on the CIRDataset and Voxel2Mesh framework, targeting the task of pulmonary nodule malignancy prediction, with a focus on addressing the limitations of existing methods in modeling high-frequency pathological structures and weak cross-center generalization.
We introduce Robust Channel Attention (RCA) and a lightweight Feature Gating Module (FGM) into the encoder. With nearly no increase in computational cost, our approach simultaneously improves diagnostic performance and structural interpretability, and enables integrated training for 3D nodule mesh reconstruction, structure classification, and malignancy prediction.

We have open-sourced the complete training and testing code, preprocessing pipeline, as well as pre-trained models to facilitate reproduction and comparison by researchers.

Dataset
The CIRDataset used in this work was proposed by Nadeem et al. at MICCAI 2022 (https://github.com/nadeemlab/CIR). It is the first large-scale, expert-annotated interpretable radiomics dataset for pulmonary nodules, comprising:

LIDC-IDRI: 883 nodules with radiologist-provided malignancy scores (RM) and vertex-level spiculation/lobulation annotations.

LUNGx: 73 pathologically confirmed nodules used for zero-tuning cross-center generalization testing.

This dataset generates spiculation and lobulation annotations through a semi-automated spherical parameterization method, followed by radiologist QA/QC verification, providing a reliable foundation for structure modeling and malignancy prediction experiments in this study.

./AG_voxel2mesh/images/samples.png

Left: Input CT image; Middle: Overlay of regional deformation map and structural contours; Right: 3D mesh model (red: spiculation, blue: lobulation, white: nodule body)

Network Architecture
AG-Voxel2Mesh extends the multi-class Voxel2Mesh framework, with the overall architecture as follows:

The network follows an Encoder–Decoder design. The encoder retains the hierarchical feature extraction approach from the original CIR model, which uses 3×3×3 convolutional kernels and max pooling. RCA and FGM modules are introduced at each level of the encoded features. The decoder is based on the Voxel2Mesh framework, starting from an initial mesh with fixed topology and progressively receiving multi-scale voxel features from the encoder. At each decoding stage, a feature fusion module (Feature2Vertex) maps voxel features to the vertex feature space, and three layers of graph convolution (GraphConv) predict mesh deformations to achieve adaptive geometric reconstruction of the nodule surface. In the feature discrimination stage, this work follows the feature classifier design of the original CIR framework to predict structural categories (lobulation/spiculation) and malignancy risk from the reconstructed 3D mesh features.

./AG_voxel2mesh/images/AG-Voxel2Mesh.png

Installation
It is highly recommended to install the dependencies in a Python virtual environment or an Anaconda environment. Instructions for the Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
(venv) pip install torch==1.11.0 torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu113
(venv) pip install --no-index --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py38_cu113_pyt1110/download.html
(venv) pip install wandb sklearn scikit-image ipython ninja pandas opencv-python tqdm
```
For detailed information on installing PyTorch3D, please visit:
https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md#3-install-wheels-for-linux

Usage
The following describes in detail how to train and test the model.

Step 1: Update your config.py file to set the dataset paths and save directories. All ready-to-use data for training/testing can be obtained from:
https://zenodo.org/records/6762573

Step 2: You must first perform data preprocessing. python data_preprocess.py

Step 3: Now execute this to start training the network. python main.py

Step 4: Test the trained model. python test.py

Dataset Preprocessing
Detailed instructions on processing the CIR dataset can be found at:
https://github.com/nadeemlab/CIR

Pretrained Models
AG-Voxel2Mesh model is available at:
https://github.com/huanhuan291/AG_voxel2mesh

Parameters of Compared Models
Shared via cloud storage: Link: https://pan.baidu.com/s/16qcNWP9_dQXe5HcuzCMoZQ Extraction code: 1234

Experimental Results
Malignancy Prediction Performance

| Dataset | Model | AUC(%) | ACC(%) | SEN(%) | SPE(%) | F1(%) |
| LIDC-PM | Voxel2Mesh | 79.07 | 75.00 | 68.29 | 83.87 | 75.68 |
| LIDC-PM | AG-Voxel2Mesh | 81.04| 77.78 | 75.61| 80.65 | 79.49 |
| LUNGx | Voxel2Mesh | 71.32 | 63.01 | 83.33 | 43.24 | 68.97 |
| LUNGx | AG-Voxel2Mesh| 75.15 | 65.75|88.89| 43.24 | 71.91 |

Structure Reconstruction Performance
| Dataset | Model | Chamfer Weighted Symmetric ↓ | Jaccard Index ↑ |
| LIDC-PM | Voxel2Mesh | 0.012 | 0.011| 0.013 | 0.534 | 0.516 |0.469 |
| LIDC-PM |AG-Voxel2Mesh | 0.011 | 0.010 | 0.013 | 0.537 | 0.518 |0.481 |
| LUNGx | Voxel2Mesh | 0.019	| 0.025 | 0.026 | 0.404 | 0.429 | 0.401 |
| LUNGx | AG-Voxel2Mesh| 0.036 |  0.035 | 0.037 | 0.456 | 0.476 | 0.476 | 
---
Acknowledgements
This code references [Voxel2Mesh](https://github.com/cvlab-epfl/voxel2mesh).和[CIRDataset](https://github.com/nadeemlab/CIR)

