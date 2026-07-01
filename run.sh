#!/bin/bash
#SBATCH --job-name=EDIP_Net
#SBATCH --output=logs/edip_%j.log
#SBATCH --error=logs/edip_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=0-12:00:00

# 激活你的虚拟环境
source /home/dengxiaogui/NTSR/venv/bin/activate

# 创建日志和检查点文件夹
mkdir -p logs
mkdir -p checkpoints

echo "=========================================================="
echo "Starting EDIP-Net Job"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "=========================================================="

# ================= 实验控制区 =================
# 想要跑哪个数据集，就把对应的注释(#)删掉，并给另外两个加上注释即可。

# 【1】PU 数据集 (缩放系数 4)
#python main.py --data_name PU --scale_factor 4 --noise No

# 【2】WDC 数据集 (缩放系数 4)
#python main.py --data_name WDC --scale_factor 4 --noise No

# 【3】Chikusei 数据集 (缩放系数 8)
#python main.py --data_name Chikusei --scale_factor 8 --noise No
python main_LN.py

echo "Job finished."