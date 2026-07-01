# -*- coding: utf-8 -*-
"""
针对 LN (真实数据集) 的纯净版读取脚本
完全依赖 EDIP 的 Stage 1 进行盲估计，我们只提供真实的 HSI 和 MSI，以及用于初始化的 Prior。
"""
import torch
import os
import scipy.io as sio
import numpy as np

class readdata_LN():
    def __init__(self, args):
        self.args = args
        self.scale_factor = 3
        args.scale_factor = 3 # 强制设为 LN 的 3 倍率
        
        # 1. 路径配置
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.hsi_path = os.path.join(self.base_dir, 'data', 'LN01', 'HSI', 'LN01_HSI.mat')
        self.msi_path = os.path.join(self.base_dir, 'data', 'LN01', 'MSI', 'LN01_MSI.mat')
        self.est_rp_path = os.path.join(self.base_dir, 'LN_results', 'LN01_Estimated_R_PSF.mat')
        
        # 2. 读取真实的 LrHSI 和 HrMSI
        self.lr_hsi, self.hr_msi = self.load_ln_data()
        
        # 3. 读取预估参数【仅仅为了提取 sp_range 供网络初始化】
        self.est_srf, self.est_psf = self.load_estimated_prior()
        self.sp_range = self.get_sp_range(self.est_srf)
        
        # 4. 【核心】：清空 GT，不人为干预交叉退化
        self.gt = None 
        # 为了防止第一阶段算 RMSE 时因为找不到变量而报错（虽然算出来的RMSE没意义），我们用预估值占位
        self.srf_gt = self.est_srf 
        self.psf_gt = self.est_psf 
        
        # 以下变量在 Stage 1 训练过程中才会产生，所以原有的占位置空
        self.lr_msi_fmsi = None
        self.lr_msi_fhsi = None
        
        # 5. 转 Tensor 丢到 GPU (只给真实的输入)
        self.tensor_lr_hsi = torch.from_numpy(self.lr_hsi.transpose(2,0,1).copy()).unsqueeze(0).float().to(args.device) 
        self.tensor_hr_msi = torch.from_numpy(self.hr_msi.transpose(2,0,1).copy()).unsqueeze(0).float().to(args.device) 
        
        # GT 占位符设为空
        self.tensor_gt = None
        self.tensor_lr_msi_fmsi = None
        self.tensor_lr_msi_fhsi = None
        
        self.print_options()
        print("✓ LN 数据加载完成！完全依靠 EDIP 第一阶段自己训练 SRF 和 PSF！")

    def load_ln_data(self):
        print("-> 正在加载 LN01 真实数据集...")
        HSI = sio.loadmat(self.hsi_path)['HSI'].astype(np.float64) # 替换为你的真实key
        MSI = sio.loadmat(self.msi_path)['MSI'].astype(np.float64) # 替换为你的真实key
        
        # 维度对齐与截取 (复刻你原代码)
        if HSI.shape[0] < HSI.shape[-1]: HSI = HSI.transpose(1, 2, 0)
        if MSI.shape[0] < MSI.shape[-1]: MSI = MSI.transpose(1, 2, 0)

        MSI = MSI[0:300, 300:600, :]
        HSI = HSI[0:100, 100:200, :147]
        
        HSI = HSI / (np.max(HSI) + 1e-8)
        MSI = MSI / (np.max(MSI) + 1e-8)
        return HSI, MSI

    def load_estimated_prior(self):
        """读取粗略估计的 R 和 PSF 作为网络初始化的先验边界"""
        mat = sio.loadmat(self.est_rp_path)
        srf = mat['R'].astype(np.float64)
        psf = mat['PSF'].astype(np.float64)
        if srf.shape[0] < srf.shape[1]: srf = srf.T 
        srf = srf / (srf.sum(axis=0) + 1e-8)
        return srf, psf

    def get_sp_range(self, srf_prior):
        """提取初始化边界"""
        HSI_bands, MSI_bands = srf_prior.shape
        sp_range = np.zeros([MSI_bands,2])
        for i in range(0, MSI_bands):
            index_dim_0, _ = np.where(srf_prior[:,i].reshape(-1,1)>0)
            if len(index_dim_0) > 0:
                sp_range[i,0] = index_dim_0[0]
                sp_range[i,1] = index_dim_0[-1]
        return sp_range

    def print_options(self):
        if not os.path.exists(self.args.expr_dir): os.makedirs(self.args.expr_dir)