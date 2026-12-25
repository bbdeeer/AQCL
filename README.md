# AQCL — TCSVT 2026

Official implementation of **[Adaptive Quantization for Stable Knowledge Acquisition in Quantization-Aware Continual Learning](https://doi.org/10.1109/TCSVT.2026.3715272)** (IEEE TCSVT 2026).

De Cheng, Kun Gu, Lingfeng He, Huaijie Wang, Di Xu, Nannan Wang, and Xinbo Gao.

AQCL adapts the bit widths of weights and activations across layers to help low-precision networks learn new tasks while retaining knowledge from previous tasks. This repository includes the core implementation and training scripts for Split CIFAR-100 and Split Tiny ImageNet.

## Environment

The original environment uses Python 3.7 and PyTorch 1.5. Training requires an NVIDIA GPU. The following example uses CUDA 10.2.

```bash
git clone https://github.com/bbdeeer/AQCL_TCSVT.git
cd AQCL_TCSVT

conda create -n aqcl python=3.7 -y
conda activate aqcl
conda install pytorch==1.5.0 torchvision==0.6.0 cudatoolkit=10.2 -c pytorch -y
python -m pip install numpy scipy tensorboardX
```

See the [PyTorch installation archive](https://pytorch.org/get-started/previous-versions/#v150) for other CUDA builds.

## Dataset preparation

torchvision downloads CIFAR-100 to `./datasets` on the first run. Set `--dataroot` to use a different directory.

## Train: Split CIFAR-100 (10 tasks)

For CIFAR-100:

```bash
python -u main.py --gpuid 0 --dataset CIFAR100 --dataroot ./datasets \
  --first_split_size 10 --other_split_size 10 \
  --model_lr 1e-4 --batch_size 32 --schedule 30 60 80
```

This setting trains a quantized ResNet-20 on 10 tasks with 10 classes per task and a separate classifier for each task. After each task, the model is evaluated on all tasks seen so far. The training summary reports average accuracy and backward transfer (BWT).

The corresponding shell script [`scripts_svd/adamnscl.sh`](scripts_svd/adamnscl.sh) saves the console output to `outputs_svd/rehearsal/outputs.log`.

[`svd_agent/svd_agent.py`](svd_agent/svd_agent.py) handles task-wise training and bit-width selection. [`models/quantization.py`](models/quantization.py) implements weight and activation quantization.

## Citation

```bibtex
@article{cheng2026aqcl,
  title   = {Adaptive Quantization for Stable Knowledge Acquisition in Quantization-Aware Continual Learning},
  author  = {Cheng, De and Gu, Kun and He, Lingfeng and Wang, Huaijie and Xu, Di and Wang, Nannan and Gao, Xinbo},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  year    = {2026},
  volume  = {36},
  number  = {11},
  pages   = {16859--16873},
  doi     = {10.1109/TCSVT.2026.3715272}
}
```
