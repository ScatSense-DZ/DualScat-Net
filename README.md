# DualScat-Net

A TensorFlow/Keras implementation of a dual-branch, multiscale fusion network for terrain clutter backscatter prediction.

The network takes a digital elevation model (DEM), grazing angle (GA), and shadowing probability (SP) as inputs and predicts a single-channel backscatter map at the same spatial resolution.

1. Network Architecture
DualScatNet contains two independent feature extraction branches:
- Terrain branch: processes DEM data and uses MTCE modules to extract multiscale terrain context.
- Geometry branch: processes two-channel geometry data, ordered as GA followed by SP, and uses CLDE modules to enhance local details.
- Feature fusion: DGF modules combine terrain and geometry features at multiple scales.
- Prediction head: upsamples and concatenates the fused features, then produces a backscatter map using a linear convolution.
The default encoder channel widths are [32, 64, 128, 256, 512].


2. Environment and Dependencies

- Python	3.6.13
- TensorFlow GPU	2.4.0
- NumPy	1.16.0
- SciPy	1.5.2
- h5py	2.10.0


3. Data Preparation

&emsp;&emsp;MAT File Format: Files with the same sample ID across the four data directories represent one aligned sample.



4. Training

&emsp;&emsp;Run the following command from the project root:

&emsp;&emsp;python train.py --output runs/run01

&emsp;&emsp;Specify training parameters:

&emsp;&emsp;python train.py --output runs/run02 --epochs 400 --batch-size 8 --learning-rate 0.00006


&emsp;&emsp;Use a different dataset root:

&emsp;&emsp;python train.py --data-dir /path/to/dataset --output runs/run03




