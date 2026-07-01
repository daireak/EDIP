# -*- coding: utf-8 -*-
"""
❗❗针对 LN (真实数据集) 的主文件
去除了所有与 GT (Ground Truth) 相关的评价指标计算，替换为结果自动保存逻辑
"""

import torch
import time
import numpy as np
import random
import os
import scipy.io as sio
import matplotlib.pyplot as plt
from model.config import args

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
    
    # 为了防止路径找不到，强制把 scale_factor 改为 LN 的 3
    args.scale_factor = 3
    args.data_name = 'LN01'
    
    # ================= 新增：修改各阶段的训练轮数 =================
    # 第三阶段（核心融合生成）总轮数 = 1000 + 1000 = 2000 轮
    args.niter3_dip = 600
    args.niter_decay3_dip = 600

    print("="*40)
    print(f"Starting EDIP-Net on Real Data. Device: {args.device}, Data: {args.data_name}")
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
    
    end = time.perf_counter()   
    elapsed_S1 = end - start    

    '''第二阶段'''
    print("\n--- Stage 2: Spectral Super-Resolution ---")
    from model.spectral_up import spectral_SR
        
    # 真实数据中 blind.gt 为 None，传进去也没关系，只要 Stage 2 不去算Loss就行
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
    # srf_out 是最终预测结果，是一个 H x W x C 的 numpy 数组
    srf_out = select_decision(out_fhsi_s3, out_fmsi_s3, blind, decide='rmse') 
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
    
    # ================= 保存真实数据结果 (删除了原来的GT评测代码) =================
    print("\n--- 启动保存: 正在导出融合后的全分辨率 HSI ---")
    
    # 动态获取保存目录
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    SAVE_DIR = os.path.join(SCRIPT_DIR, 'LN_results')  
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # 1. 保存 .mat 文件
    mat_save_path = os.path.join(SAVE_DIR, 'EDIP_LN01_Fused_HSI.mat')
    srf_out_clipped = np.clip(srf_out, 0.0, 1.0) # 确保范围安全
    sio.savemat(mat_save_path, {'Fused_HSI': srf_out_clipped})
    print(f"✓ 最终融合高光谱数据已成功保存至: {mat_save_path}")

    # 2. 生成 RGB 预览图
    try:
        rgb_bands = [30, 18, 8]
        # 防止波段不够报错
        if srf_out_clipped.shape[-1] > max(rgb_bands):
            final_rgb = srf_out_clipped[:, :, rgb_bands].copy()
            
            # 1% - 99% 百分位数拉伸，让图像对比度更好看
            for i in range(3):
                c_min = np.percentile(final_rgb[:, :, i], 1)
                c_max = np.percentile(final_rgb[:, :, i], 99)
                if c_max > c_min:
                    final_rgb[:, :, i] = (final_rgb[:, :, i] - c_min) / (c_max - c_min + 1e-8)
                    
            png_save_path = os.path.join(SAVE_DIR, 'EDIP_LN01_Preview.png')
            plt.imsave(png_save_path, np.clip(final_rgb, 0.0, 1.0))
            print(f"✓ 最终 RGB 预览图已成功保存至: {png_save_path}")
    except Exception as e:
        print(f"RGB 预览图保存失败: {e}")
    print("="*60 + "\n")
    # ==============================================================

if __name__ == '__main__':
    main()