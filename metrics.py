import os
import numpy as np
import scipy.io as io
import h5py
import skimage.io as sk_io
from skimage.metrics import structural_similarity as ssim

# ==================== 配置区 ====================
# --- 请在这里选择你要评估的数据集和实验路径 ---

data_name = 'PU'      # 'PU', 'WDC', 或 'Chikusei'
scale_factor = 4      # 缩放尺度 (计算 ERGAS 必须用到)

# 替换为你实际跑完的实验结果文件夹路径
expr_dir = r"checkpoints/PUSF4_band240_S1_0.001_2000_2000_S2_0.004_2000_2000_S3_0.004_7000_7000" 

# 预测结果的文件名，EDIP-Net 默认是 'srf_Out_S4.mat'
pred_file_name = 'srf_Out_S4.mat' 

# ================================================

# ---------------------- 1. 评估指标函数库 ----------------------
def bandwise_psnr(img_real, img_fake, data_range=1.0):
    """逐波段计算 PSNR 然后求均值 (Band-wise Mean PSNR)"""
    mse_bands = np.mean((img_real - img_fake) ** 2, axis=(0, 1))
    psnr_bands = np.zeros_like(mse_bands)
    zero_mask = (mse_bands == 0)
    non_zero_mask = ~zero_mask
    psnr_bands[non_zero_mask] = 10 * np.log10((data_range ** 2) / mse_bands[non_zero_mask])
    psnr_bands[zero_mask] = 100.0
    return np.mean(psnr_bands)

def ergas(img_fake, img_real, scale_factor):
    img_fake, img_real = np.clip(img_fake, 0.0, 1.0), np.clip(img_real, 0.0, 1.0)
    channels = img_real.shape[2]
    inner_sum = 0
    for i in range(channels):
        band_real = img_real[:, :, i]
        band_fake = img_fake[:, :, i]
        rmse = np.sqrt(np.mean((band_real - band_fake) ** 2))
        mean_real = np.mean(band_real)
        if mean_real != 0:
            inner_sum += (rmse / mean_real) ** 2
    return 100 / scale_factor * np.sqrt(inner_sum / channels)

def cross_correlation(img_fake, img_real):
    channels = img_real.shape[2]
    cc_val = 0
    for i in range(channels):
        v1 = img_fake[:, :, i].flatten()
        v2 = img_real[:, :, i].flatten()
        v1 = v1 - np.mean(v1)
        v2 = v2 - np.mean(v2)
        numerator = np.sum(v1 * v2)
        denominator = np.sqrt(np.sum(v1 ** 2) * np.sum(v2 ** 2))
        if denominator != 0:
            cc_val += numerator / denominator
    return cc_val / channels

def sam(img1, img2):
    img1 = img1.reshape(-1, img1.shape[-1])
    img2 = img2.reshape(-1, img2.shape[-1])
    n1, n2 = np.linalg.norm(img1, axis=1), np.linalg.norm(img2, axis=1)
    valid_mask = n1 > 1e-4 # 忽略极暗背景
    if np.sum(valid_mask) > 0:
        dot = np.sum(img1[valid_mask] * img2[valid_mask], axis=1)
        cos = np.clip(dot / (n1[valid_mask] * n2[valid_mask] + 1e-8), -1, 1)
        return np.mean(np.arccos(cos)) * 180 / np.pi
    else:
        return 0.0

def degree_of_distortion(img_fake, img_real):
    img_fake = np.clip(img_fake, 0.0, 1.0)
    img_real = np.clip(img_real, 0.0, 1.0)
    diff = np.abs(img_fake - img_real) * 255.0 # 映射回 255 空间便于对比
    return np.mean(diff)

def quality_assessment(S_true, Z_pred, sf):
    Z_pred = np.clip(Z_pred, 0.0, 1.0)
    S_true = np.clip(S_true, 0.0, 1.0)
    psnr_val = bandwise_psnr(S_true, Z_pred, data_range=1.0)
    ssim_val = ssim(S_true, Z_pred, channel_axis=-1, data_range=1.0)
    sam_val = sam(S_true, Z_pred)
    ergas_val = ergas(Z_pred, S_true, sf)
    cc_val = cross_correlation(Z_pred, S_true)
    dd_val = degree_of_distortion(Z_pred, S_true)
    return psnr_val, ssim_val, sam_val, ergas_val, cc_val, dd_val

# ---------------------- 2. 数据读取与对齐模块 ----------------------
def load_mat_auto(path):
    """万能 mat 读取器"""
    target_keys = ['data', 'gt', 'REF', 'R', 'F', 'srf_out', 'Out']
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
                data = data.transpose(2, 1, 0)
            elif data.ndim == 2:
                data = data.T
            return data

def main():
    print(f"\n=======================================================")
    print(f" 开始独立评估脚本 | 数据集: {data_name} | 缩放尺度: {scale_factor}")
    print(f"=======================================================")

    folder_map = {'PU': 'PU', 'WDC': 'WDC', 'Chikusei': 'chikusei'}
    pred_path = os.path.join(expr_dir, pred_file_name)

    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"找不到预测结果文件: {pred_path}\n请检查 expr_dir 路径是否正确！")

    # 1. 读取预测结果
    print(f"正在加载预测结果: {pred_path} ...")
    pred_img = load_mat_auto(pred_path)

    # 2. 读取真值 (GT) 并执行物理级对齐
    print(f"正在加载真值数据 ({data_name}) ...")
    if data_name == 'PU':
        gt_path = os.path.join('data/EDIP-Net', folder_map[data_name], 'original_rosis.tif')
        if not os.path.exists(gt_path):
            raise FileNotFoundError(f"找不到TIF真值文件: {gt_path}")
        gt_img = sk_io.imread(gt_path)
        
        # 稳健维度转置
        if gt_img.ndim == 3:
            if gt_img.shape[0] < gt_img.shape[1] and gt_img.shape[0] < gt_img.shape[2]:
                gt_img = gt_img.transpose(1, 2, 0)
            elif gt_img.shape[1] < gt_img.shape[0] and gt_img.shape[1] < gt_img.shape[2]:
                gt_img = gt_img.transpose(0, 2, 1)
                
        gt_img = gt_img.astype(np.float64)
        # 对齐物理裁剪逻辑：截取 256x256 并舍弃前 10 个波段
        gt_img = gt_img[:256, :256, 10:]
    else:
        gt_path = os.path.join('data/EDIP-Net', folder_map[data_name], f'{data_name}.mat')
        gt_img = load_mat_auto(gt_path)
        if data_name == 'WDC':
            gt_img = gt_img[:256, :256, :]
        elif data_name == 'Chikusei':
            gt_img = gt_img[:512, :512, :]

    # 3. 对齐波段并归一化
    min_b = min(gt_img.shape[2], pred_img.shape[2])
    if gt_img.shape[2] != pred_img.shape[2]:
         print(f"[警告] GT波段数({gt_img.shape[2]})与预测波段数({pred_img.shape[2]})不一致，已截断至 {min_b}！")
         
    gt_img = gt_img[:, :, :min_b]
    pred_img = pred_img[:, :, :min_b]

    gt_img = gt_img.astype(np.float64)
    pred_img = pred_img.astype(np.float64)

    max_val = np.max(gt_img)
    if max_val > 1.0: 
        gt_img = gt_img / max_val

    # 由于某些模型输出可能未严格限制在[0, 1]，为防溢出先做个保护
    pred_img = np.clip(pred_img, 0.0, 1.0) 

    # 4. 执行指标计算
    print("\n正在计算 6 大评估指标 (Band-wise PSNR) ...\n")
    psnr_v, ssim_v, sam_v, ergas_v, cc_v, dd_v = quality_assessment(gt_img, pred_img, scale_factor)

    print(f"{'='*15} 最终评估结果 {'='*15}")
    print(f"{'PSNR (Band-wise)':<16} | {psnr_v:<10.4f}")
    print(f"{'SSIM':<16} | {ssim_v:<10.4f}")
    print(f"{'SAM':<16} | {sam_v:<10.4f}")
    print(f"{'ERGAS':<16} | {ergas_v:<10.4f}")
    print(f"{'CC':<16} | {cc_v:<10.4f}")
    print(f"{'DD':<16} | {dd_v:<10.5f}")
    print(f"{'='*46}\n")

if __name__ == '__main__':
    main()