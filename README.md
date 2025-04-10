
Official repository for LATM-ECS: A Language-Aware Transformer-Mamba Model for Esophageal Cancer Segmentation

## Abstract

Esophageal cancer (EC) is one of the most lethal cancers worldwide, ranking seventh in incidence and sixth in mortality globally. With the acceleration of population aging, the disease burden of EC is expected to increase further. Improving diagnostic accuracy and long-term treatment outcomes has become an urgent challenge. Precise lesion segmentation plays a crucial role in enhancing the diagnosis and treatment of EC by accurately delineating tumor boundaries and providing critical guidance for surgical and therapeutic planning. In recent years, machine learning has shown great promise in EC lesion segmentation. However, challenges such as limited data availability, complex and diverse tumor morphology, unclear boundaries, and insufficient multimodal data fusion have hindered the performance of existing methods. To address these issues, we propose an attention-enhanced Mamba model for referencing segmentation of EC, which incorporates key morphological features such as spatial location, lesion length, and T staging to support accurate localization and boundary determination, thereby significantly improving segmentation accuracy and robustness. Within this model, we design a pluggable multimodal fusion module that leverages cross-modal alignment constraints and attention mechanisms to effectively integrate clinical text and medical image features, focusing on the morphological characteristics of EC. We further construct a pixel-level multimodal-aware loss function tailored to EC, which mitigates class imbalance and long-tail distribution problems, substantially enhancing segmentation performance. Experimental results demonstrate that our model outperforms existing methods on both validation and test datasets in terms of segmentation accuracy. To facilitate further research in EC referencing segmentation and multimodal learning, we also build the first esophageal cancer semantic segmentation dataset that integrates clinical text and CT images, with precisely annotated ground truth, filling a critical gap in multimodal data resources for this domain.

## Installation 

Requirements: `Ubuntu 20.04`, `CUDA 11.8`

1. Create a virtual environment: `conda create -n latm python=3.10 -y` and `conda activate latm `
2. Install [Pytorch](https://pytorch.org/get-started/previous-versions/#linux-and-windows-4) 2.0.1: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`
3. Install [Mamba](https://github.com/state-spaces/mamba): `pip install causal-conv1d>=1.2.0` and `pip install mamba-ssm --no-cache-dir`
4. Download code: `git clone https://github.com/LATM_ECS`
5. `cd LATM_ECS/umamba` and run `pip install -e .`


sanity test: Enter python command-line interface and run

```bash
import torch
import mamba_ssm
```

![network](https://github.com/bowang-lab/U-Mamba/blob/main/assets/U-Mamba-network.png)



https://github.com/bowang-lab/U-Mamba/assets/19947331/1ac552d6-4ffd-4909-ba31-7b48644fd104




## Model Training
Put your own dataset into the `data` folder. Our module is built based on U-Mamaba [U-Mamba](https://github.com/bowang-lab/U-Mamba) framework. If you want to train the model on your own dataset, please follow this [guideline](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md) to prepare the dataset. 

### Preprocessing
- Preprocessing the CT image
```bash
nnUNetv2_plan_and_preprocess -d DATASET_ID --verify_dataset_integrity
```

- Preprocessing the cinial text data (need to change the data path of cilnic data)
```bash
python EC_embedding.py
```

### Train 3D models


```bash
nnUNetv2_train DATASET_ID 3d_fullres all -tr nnUNetTrainerUMambaEnc
```
You need to change the clinical data path in Trainer by yourself!

## Inference

```bash
python umamba/nnunetv2/inference/test.py
```
you need to change the model path and test data path by yourself!


## Remarks

1. Path settings

The default data directory for the module is preset to /data. Users with existing nnUNet setups who wish to use alternative directories for `nnUNet_raw`, `nnUNet_preprocessed`, and `nnUNet_results` can easily adjust these paths in umamba/nnunetv2/path.py to update your specific nnUNet data directory locations, as demonstrated below:

```python
# An example to set other data path,
base = '/home/user_name/Documents/LATM_ECS/data'
nnUNet_raw = join(base, 'nnUNet_raw') # or change to os.environ.get('nnUNet_raw')
nnUNet_preprocessed = join(base, 'nnUNet_preprocessed') # or change to os.environ.get('nnUNet_preprocessed')
nnUNet_results = join(base, 'nnUNet_results') # or change to os.environ.get('nnUNet_results')
```



## Acknowledgements

We acknowledge all the authors of the employed public datasets, allowing the community to use these valuable resources for research purposes. We also thank the authors of [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) and [Mamba](https://github.com/state-spaces/mamba) for making their valuable code publicly available.

