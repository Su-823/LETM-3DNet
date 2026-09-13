
Official repository for LETM-3DNet: A Language-Enhanced Transformer-Mamba Network for Esophageal Cancer Segmentation

<p align="center">
  <img src="image/arch.JPG" alt="LETM-3DNet Architecture" width="600"/>
</p>

## Description of the Proposed Framework

### Purpose of the Framework
This framework is designed to perform esophageal cancer (EC) segmentation on CT images guided by clinical text. By leveraging textual information to supplement morphological features of EC, the model aims to enhance segmentation accuracy and robustness.

### Overview of the Architecture
**Vision Branch**:  
This branch adopts an encoder-decoder structure based on the CNN-Mamba architecture. It takes 3D CT images of esophageal cancer as input and outputs the corresponding segmentation masks.

**Clinical Text Branch**:  
Structured clinical text information is first encoded and the encoded vision features from the Vision Branch are then adopted for cross-modal fusion and alignment. The decoder in this branch processes the fused features and transmits them to the fusion module.

**Fusion Module**:  
This module receives encoded features from the Vision Branch and decoded features from the text branch. Through skipping connections, the fused features are passed to the decoder of the Vision Branch to refine segmentation performance.


## Installation 

Requirements: `Ubuntu 20.04`, `CUDA 11.8`

1. Create a virtual environment: `conda create -n latm python=3.10 -y` and `conda activate latm `
2. Install [Pytorch](https://pytorch.org/get-started/previous-versions/#linux-and-windows-4) 2.0.1: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`
3. Install [Mamba](https://github.com/state-spaces/mamba): `pip install causal-conv1d>=1.2.0` and `pip install mamba-ssm --no-cache-dir`
4. Download code: `git clone https://github.com/LETM-3DNet`
5. `cd LETM-3DNet/umamba` and run `pip install -e .`


sanity test: Enter python command-line interface and run

```bash
import torch
import mamba_ssm
```


## Model Training
Simply place your dataset into the data folder. To ensure compatibility, make sure it's formatted according to the instructions in this guideline [guideline](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md). 

### Preprocessing
- Preprocessing the CT image
```bash
nnUNetv2_plan_and_preprocess -d DATASET_ID --verify_dataset_integrity
```

- Preprocessing the cinial text data (need to change the data path of cilnic data)
```bash
python LETM-3DNet/EC_embedding.py
```

### Train 3D models


```bash
nnUNetv2_train DATASET_ID 3d_fullres all -tr nnUNetTrainerUMambaEnc    #need to change the clinical data path in Trainer
```


## Model Inference

```bash
python LETM-3DNet/inference/test.py    #need to change the model path and test data path
```

## Checkpoint

[https://huggingface.co/Smqqqq/LETM_3DNet/tree/main](https://huggingface.co/Smqqqq/LETM_3DNet/tree/main)



## Remarks

1. Path settings

The default data directory for the module is preset to /data. Users with existing nnUNet setups who wish to use alternative directories for `nnUNet_raw`, `nnUNet_preprocessed`, and `nnUNet_results` can easily adjust these paths in umamba/nnunetv2/path.py to update your specific nnUNet data directory locations, as demonstrated below:

```python
# An example to set other data path,
base = '/home/user_name/Documents/LETM-3DNet/data'
nnUNet_raw = join(base, 'nnUNet_raw') # or change to os.environ.get('nnUNet_raw')
nnUNet_preprocessed = join(base, 'nnUNet_preprocessed') # or change to os.environ.get('nnUNet_preprocessed')
nnUNet_results = join(base, 'nnUNet_results') # or change to os.environ.get('nnUNet_results')
```



## Acknowledgements

We sincerely thank our collaborating hospital for providing valuable data support for this study. The dataset is publicly available and we encourage the research community to utilize it for further scientific exploration. We also thank the authors of [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) and [Mamba](https://github.com/state-spaces/mamba) for making their valuable code publicly available. We also extend our appreciation to all our partners and collaborators who contributed to this work, as well as to the researchers whose insights and open-source contributions have supported and inspired our development. 

