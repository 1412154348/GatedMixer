


## Installation
```
conda create -n GatedMixer python=3.10 -y
conda activate GatedMixer

pip install torch==2.1.0+cu118 torchvision==0.16.0+cu118 torchaudio==2.1.0+cu118 

pip install -U openmim
mim install mmcv-full

pip install -r requirements.txt

cd VMamba/models/kernels/selective_scan/
python setup.py install

pip install numpy==1.23
```




### Train 

You can modify the parameters in the main.py file and run it with the following command:
```
python main.py --dataset_path [your_dataset_path]
```

### Test
You can perform inference on checkpoints using the following command. **Note:** Please set the dataset file at line 17 of test.py, and specify the checkpoint location at line 24:
```
python test.py
```
Calculate performance metrics using the following command. Please ensure to configure your result path:
```
python eval/evaluate.py --result_path [your_results_path]
```

### Datasets 
- The datasets used in our work: [CamCrack79, DeepCrack, Crack500 and CrackMap](https://drive.google.com/drive/folders/1H-YwfW6gc--23bDyC92kQzTFK1a4KGmW?dmr=1&ec=wgc-drive-%5Bmodule%5D-goto).




## Acknowledgment
This project is based on [SCSegamba](https://github.com/Karl1109/SCSegamba), [VMamba](https://github.com/MzeroMiko/VMamba), [HiddenMambaAttn](https://github.com/AmeenAli/HiddenMambaAttn), [LongMamba](https://github.com/GATECH-EIC/LongMamba) and [DeciMamba](https://github.com/assafbk/DeciMamba), thanks for their excellent works.







