import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as io
import h5py
import skimage.io as sk_io  # 新增：用于读取 tif 图像

# ==================== 配置区 (只需取消注释你想运行的实验) ====================

# --- 实验 1: PU 数据集 ---
data_name = 'PU'
# 请将下面这个路径替换为你截图里实际完整的 PU 文件夹名
expr_dir = r"checkpoints/PUSF4_band240_S1_0.001_2000_2000_S2_0.004_2000_2000_S3_0.004_7000_7000" 
vis_bands = [29, 19, 9] 

# --- 实验 2: WDC 数据集 ---
# data_name = 'WDC'
# expr_dir = r"checkpoints/WDCSF4_band64..."  # 替换为 WDC 的 checkpoint 文件夹
# vis_bands = [60, 27, 17]

# --- 实验 3: Chikusei 数据集 ---
# data_name = 'Chikusei'
# expr_dir = r"checkpoints/ChikuseiSF4_band..." # 替换为 Chikusei 的 checkpoint 文件夹
# vis_bands = [56, 36, 17]

# ==============================================================================

def load_mat_auto(path):
    """万能 mat 读取器，兼容 scipy.io 和 h5py(用于读取 v7.3 格式如 Chikusei)"""
    target_keys = ['data', 'gt', 'REF', 'R', 'F', 'srf_out']
    try:
        mat_data = io.loadmat(path)
        valid_keys = [k for k in mat_data.keys() if not k.startswith('__')]
        key_to_use = next((k for k in target_keys if k in valid_keys), valid_keys[0])
        return mat_data[key_to_use]
    except NotImplementedError:
        with h5py.File(path, 'r') as mat_data:
            valid_keys = list(mat_data.keys())
            key_to_use = next((k for k in target_keys if k in valid_keys), valid_keys[0])
            data = np.array(mat_data[key_to_use])
            if data.ndim == 3:
                data = data.transpose(2, 1, 0) # 还原 matlab 的维度顺序
            elif data.ndim == 2:
                data = data.T
            return data

def matlab_style_rgb(img_3d, bands):
    """将高光谱转换为可视化的 RGB 图像"""
    safe_bands = [min(b, img_3d.shape[2]-1) for b in bands]
    rgb = img_3d[:, :, safe_bands].copy().astype(np.float32)
    for i in range(3):
        c_min, c_max = rgb[:, :, i].min(), rgb[:, :, i].max()
        rgb[:, :, i] = (rgb[:, :, i] - c_min) / (c_max - c_min + 1e-8)
    return rgb

def main():
    print(f"正在处理数据集: {data_name}...")
    
    # 1. 路径映射判断 
    folder_map = {'PU': 'PU', 'WDC': 'WDC', 'Chikusei': 'chikusei'}
    pred_path = os.path.join(expr_dir, 'srf_Out_S4.mat') 

    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"找不到预测结果文件: {pred_path}\n请检查 checkpoint 文件夹名是否完整，且该实验是否跑完了 Stage 4！")

    # 2. 读取保存的预测结果
    pred_img = load_mat_auto(pred_path)

    # 3. 读取真值 (GT) 并执行严格的维度对齐
    if data_name == 'PU':
        gt_path = os.path.join('data/EDIP-Net', folder_map[data_name], 'original_rosis.tif')
        if not os.path.exists(gt_path):
            raise FileNotFoundError(f"找不到TIF文件: {gt_path}")
            
        gt_img = sk_io.imread(gt_path)
        if len(gt_img.shape) == 3 and gt_img.shape[0] < gt_img.shape[1]:
            gt_img = gt_img.transpose(1, 2, 0)
        gt_img = gt_img.astype(np.float64)
        
        # 完美对齐训练时的裁剪逻辑：截取 256x256 并舍弃前 10 个波段
        gt_img = gt_img[:256, :256, 10:]
    else:
        gt_path = os.path.join('data/EDIP-Net', folder_map[data_name], f'{data_name}.mat')
        gt_img = load_mat_auto(gt_path)
        
        # 对齐 WDC 和 Chikusei 的裁剪逻辑
        if data_name == 'WDC':
            gt_img = gt_img[:256, :256, :]
        elif data_name == 'Chikusei':
            gt_img = gt_img[:512, :512, :]

    # 安全对齐波段数 (以防预测结果和GT在波段数上有细微差异)
    min_b = min(gt_img.shape[2], pred_img.shape[2])
    gt_img = gt_img[:, :, :min_b]
    pred_img = pred_img[:, :, :min_b]

    # 4. 归一化 GT
    gt_img = gt_img.astype(np.float64)
    max_val = np.max(gt_img)
    if max_val > 1.0: 
        gt_img = gt_img / max_val

    # 5. 生成 RGB 和 误差图
    gt_rgb = matlab_style_rgb(gt_img, vis_bands)
    pred_rgb = matlab_style_rgb(pred_img, vis_bands)
    err_map = np.mean(np.abs(gt_img - pred_img), axis=2)

    # 6. 保存结果
    vis_save_dir = os.path.join(expr_dir, 'Visual_Results_Fast')
    os.makedirs(vis_save_dir, exist_ok=True)

    plt.imsave(os.path.join(vis_save_dir, 'GT_RGB.png'), gt_rgb)
    plt.imsave(os.path.join(vis_save_dir, 'Recon_RGB.png'), pred_rgb)
    plt.imsave(os.path.join(vis_save_dir, 'Error_Map.png'), err_map, cmap='jet', vmin=0, vmax=0.05)

    print(f"✓ 快速出图完成！\n使用的波段: {vis_bands}\n图片已保存至: {vis_save_dir}")

if __name__ == '__main__':
    main()