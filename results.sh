#!/bin/bash
#SBATCH --job-name=EDIP_Plot
#SBATCH --output=logs/plot_%j.log
#SBATCH --error=logs/plot_%j.err
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=2
#SBATCH --time=0-00:30:00

# 激活你的虚拟环境
source /home/dengxiaogui/NTSR/venv/bin/activate

# 确保日志文件夹存在
mkdir -p logs

echo "=========================================================="
echo "Starting Plotting Job (CPU Only)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "=========================================================="

# 运行你的快速出图脚本
python results.py

echo "Plotting finished."