# -*- coding: utf-8 -*-
"""
❗❗❗❗❗❗李嘉鑫 作者微信 BatAug
空天信息创新研究院20-25直博生，导师高连如
"""
"""
❗❗❗❗❗❗#主文件 (已加入对比指标评估)
"""

import torch
import time
import numpy as np
import random
from model.config import args

# --- 新增：导入你使用的评估指标库 ---
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# ----------------- 新增：你的评估指标函数 -----------------
def ergas(img_fake, img_real, scale_factor):
    img_fake, img_real = np.clip(img_fake, 0.0, 1.0), np.clip(img_real, 0.0, 1.0)
    channels = img_real.shape[2]
    inner_sum = sum(((np.sqrt(np.mean((img_real[:, :, i] - img_fake[:, :, i]) ** 2)) / np.mean(img_real[:, :, i])) ** 2) for i in range(channels) if np.mean(img_real[:, :, i]) != 0)
    return 100 / scale_factor * np.sqrt(inner_sum / channels)

def cross_correlation(img_fake, img_real):
    channels = img_real.shape[2]
    cc_val = 0
    for i in range(channels):
        v1, v2 = img_fake[:, :, i].flatten(), img_real[:, :, i].flatten()
        v1, v2 = v1 - np.mean(v1), v2 - np.mean(v2)
        den = np.sqrt(np.sum(v1 ** 2) * np.sum(v2 ** 2))
        if den != 0: cc_val += np.sum(v1 * v2) / den
    return cc_val / channels

def sam(img1, img2):
    img1, img2 = img1.reshape(-1, img1.shape[-1]), img2.reshape(-1, img2.shape[-1])
    n1, n2 = np.linalg.norm(img1, axis=1), np.linalg.norm(img2, axis=1)
    
    # 使用你建议的掩码机制过滤掉背景
    valid_mask = n1 > 1e-4
    if np.sum(valid_mask) > 0:
        dot = np.sum(img1[valid_mask] * img2[valid_mask], axis=1)
        cos = np.clip(dot / (n1[valid_mask] * n2[valid_mask] + 1e-8), -1, 1)
        return np.mean(np.arccos(cos)) * 180 / np.pi
    else:
        return 0.0

def quality_assessment(S_true, Z_pred, sf):
    Z_pred, S_true = np.clip(Z_pred, 0.0, 1.0), np.clip(S_true, 0.0, 1.0)
    return (psnr(S_true, Z_pred, data_range=1.0), 
            ssim(S_true, Z_pred, channel_axis=-1, data_range=1.0), 
            sam(S_true, Z_pred), ergas(Z_pred, S_true, sf), 
            cross_correlation(Z_pred, S_true), np.mean(np.abs(Z_pred - S_true) * 255.0))
# --------------------------------------------------------

# 设置随机种子
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def get_parameter_number(net):
    total_num = sum(p.numel() for p in net.parameters())
    trainable_num = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return {'Total': total_num, 'Trainable': trainable_num}

def main():
    setup_seed(args.seed) 

    print("="*40)
    print(f"Starting EDIP-Net. Device: {args.device}, Data: {args.data_name}")
    print("="*40)

    '''第一阶段'''
    print("\n--- Stage 1: Blind Estimation ---")
    from model.srf_psf_layer import Blind       
    blind = Blind(args)

    start = time.perf_counter() 
    lr_msi_fhsi_est, lr_msi_fmsi_est = blind.train() 
    blind.get_save_result() 
    
    psf = blind.model.psf.data.cpu().detach().numpy()[0,0,:,:] 
    srf = blind.model.srf.data.cpu().detach().numpy()[:,:,0,0].T 
    psf_gt = blind.psf_gt 
    srf_gt = blind.srf_gt  

    end = time.perf_counter()   
    elapsed_S1 = end - start    

    '''第二阶段'''
    print("\n--- Stage 2: Spectral Super-Resolution ---")
    from model.spectral_up import spectral_SR
        
    spectral_sr = spectral_SR(args, lr_msi_fhsi_est.clone().detach(), lr_msi_fmsi_est.clone().detach(), 
                              blind.tensor_lr_hsi, blind.tensor_hr_msi, blind.gt) 
    start = time.perf_counter() 
    Out_fhsi_s2, Out_fmsi_s2 = spectral_sr.train() 
    end = time.perf_counter()   
    elapsed_S2 = end - start          

    '''第三阶段''' 
    print("\n--- Stage 3: Deep Image Prior ---")
    from model.dip import dip 
    DIP = dip(args, Out_fhsi_s2, Out_fmsi_s2, psf, srf, blind)
    start = time.perf_counter()   
    out_fhsi_s3, out_fmsi_s3 = DIP.train() 
    end = time.perf_counter()   
    elapsed_S3 = end - start        

    '''第四阶段'''
    print("\n--- Stage 4: Fusion Selection ---")
    from model.select import select_decision
    start = time.perf_counter() 
    srf_out = select_decision(out_fhsi_s3, out_fmsi_s3, blind, decide='rmse') # srf_out 是最终预测结果
    end = time.perf_counter()   
    elapsed_S4 = end - start        

    print("\n" + "="*40)
    print("Network Parameters:")
    print(f"Blind Model (S1): {get_parameter_number(blind.model)}")
    print(f"Spectral SR (S2): {get_parameter_number(spectral_sr.two_stream)}")
    print(f"DIP Net (S3): {get_parameter_number(DIP.net)}")
    
    print("\nExecution Time:")
    print("training time S1:{:.2f}s, S2:{:.2f}s, S3:{:.2f}s, S4:{:.2f}s".format(
        elapsed_S1, elapsed_S2, elapsed_S3, elapsed_S4))
    
    # ================= 新增：指标评测模块 =================
    print("\n--- 启动评测: 正在计算与你自定义指标的对比结果 ---")
    
    # 提取并确保数据格式为 numpy
    gt_img = blind.gt
    if torch.is_tensor(gt_img):
        gt_img = gt_img.cpu().detach().numpy()
        
    pred_img = srf_out
    if torch.is_tensor(pred_img):
        pred_img = pred_img.cpu().detach().numpy()

    # 安全检查：确保维度为 [H, W, C]，如果是 [C, H, W] 则进行转换
    if gt_img.shape[0] < gt_img.shape[1] and gt_img.shape[0] < gt_img.shape[2]:
        gt_img = np.transpose(gt_img, (1, 2, 0))
    if pred_img.shape[0] < pred_img.shape[1] and pred_img.shape[0] < pred_img.shape[2]:
        pred_img = np.transpose(pred_img, (1, 2, 0))

    # 计算指标并输出
    sf = args.scale_factor
    psnr_v, ssim_v, sam_v, ergas_v, cc_v, dd_v = quality_assessment(gt_img, pred_img, sf)
    
    print(f"\n{'='*20} EDIP-Net 最终评估结果 {'='*20}")
    print(f"{'PSNR':<10} | {psnr_v:<10.4f}")
    print(f"{'SSIM':<10} | {ssim_v:<10.4f}")
    print(f"{'SAM':<10} | {sam_v:<10.4f}")
    print(f"{'ERGAS':<10} | {ergas_v:<10.4f}")
    print(f"{'CC':<10} | {cc_v:<10.4f}")
    print(f"{'DD':<10} | {dd_v:<10.5f}")
    print(f"{'='*63}\n")
    # ======================================================

if __name__ == '__main__':
    main()