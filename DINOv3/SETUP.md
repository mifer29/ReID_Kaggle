# Fresh-machine setup (the GPU computer resets on shutdown)

Needed from outside the machine: the Kaggle dataset zip, and UrbAM-ReID if you use it
(keep both on a USB drive or in your cloud storage).

Everything goes in one folder: `/media/DiscoLocal/MUDLAVSP/Miguel/Imagen`.

## 1. Code and environment
```bash
export BASE=/media/DiscoLocal/MUDLAVSP/Miguel/Imagen
cd $BASE
git clone https://github.com/mifer29/ReID_Kaggle.git

# only if "conda: command not found"
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p ~/miniconda3
source ~/miniconda3/etc/profile.d/conda.sh

conda create -n pat python=3.10 -y -c conda-forge --override-channels
conda activate pat
cd $BASE/ReID_Kaggle/DINOv3
bash enviroments.sh
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
The last line must print `True` and the GPU name.

## 2. Data
Download the dataset zip into the base folder, then:
```bash
cd $BASE
unzip -q dlivp-2026-2027-urban-elements-re-id-challenge.zip
ls Urban2026        # image_train image_query image_test and the .csv files
```
Put UrbAM-ReID in `$BASE/UrbAM-ReID`.

The configs already point to these two folders.

## 3. Train and submit
```bash
cd /media/DiscoLocal/MUDLAVSP/Miguel/Imagen/ReID_Kaggle/DINOv3
conda activate pat
export HF_HOME=/media/DiscoLocal/MUDLAVSP/Miguel/Imagen/hf_cache   # keeps the downloaded weights on this disk
nohup python train.py --config_file "config/UrbanElementsReID_train.yml" > train.out 2>&1 &
tail -f train.out          # Ctrl+C stops watching, not the training

python update.py --config_file "config/UrbanElementsReID_test.yml" --track "results/dinov3_A/track"
```
Without UrbAM-ReID add `DATASETS.TRAIN "('UrbanElementsReID',)"` to the train command.
The pretrained weights (~1.2 GB) download automatically on the first run. Set `HF_HOME` in every new
terminal; if the disk keeps its files, they are not downloaded again.

## 4. BEFORE turning the computer off
Unless you have checked that this disk survives a shutdown, copy to USB / cloud:

| What | Why |
|---|---|
| `models/<run>/dinov3_reid_<epoch>.pth` | trained model, needed for `update.py` |
| `models/<run>/train_log.txt`, `config.yaml` | needed for the paper |
| `results/` | submissions and distance matrices (ensemble) |
| `models/<run>/checkpoint_last.pth` | only if training is unfinished |

```bash
cd /media/DiscoLocal/MUDLAVSP/Miguel/Imagen/ReID_Kaggle/DINOv3
tar -cf /media/DiscoLocal/MUDLAVSP/Miguel/Imagen/backup_$(date +%F_%H%M).tar models results   # then copy it off the machine
```
Also commit and push any change to the code or configs, and your Kaggle scores in `experiments.md`.

## 5. Restore a backup
After steps 1 and 2:
```bash
cd /media/DiscoLocal/MUDLAVSP/Miguel/Imagen/ReID_Kaggle/DINOv3
tar -xf /media/DiscoLocal/MUDLAVSP/Miguel/Imagen/backup_<date>.tar
# only to continue an unfinished training:
python train.py --config_file "config/UrbanElementsReID_train.yml" SOLVER.RESUME models/dinov3_A/checkpoint_last.pth
```
Resume with the same config and options as the original run. The checkpoint is written every 10 epochs
(5 in variant B), so work after the last one is repeated.
