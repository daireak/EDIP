# -*- coding: utf-8 -*-
"""
❗❗针对 LN (真实数据集) 修改版：
1. 完全移除了 GT 依赖 (blind.gt 和 MetricsCal)。
2. 保留了其基于 HrMSI 重构误差的逐像素无监督融合机制。
3. 替换了基于 GT 的维度获取方式。
"""

import os
import scipy.io as sio
import numpy as np

# 我们不再导入 MetricsCal，删除了基于 GT 的 evaluate

def compute_sammap(x_true, x_pred):
    assert x_true.ndim ==3 and x_true.shape == x_pred.shape
    w, h, c = x_true.shape
    x_true = x_true.reshape(-1, c) 
    x_pred = x_pred.reshape(-1, c)

    sam_all = (x_true * x_pred).sum(axis=1) / (np.linalg.norm(x_true, 2, 1) * np.linalg.norm(x_pred, 2, 1)+1e-7)
    sam_all = np.arccos(np.clip(sam_all, -1.0, 1.0)) * 180 / np.pi
    sammap  = sam_all.reshape(w, h)
    return  sammap

def compute_rmsemap(x_true, x_pred):
    assert x_true.ndim ==3 and x_true.shape == x_pred.shape
    w, h, c = x_true.shape
    x_true = x_true.reshape(-1, c) 
    x_pred = x_pred.reshape(-1, c)

    rmse_all = np.sqrt(np.mean((x_true - x_pred)**2, 1))
    rmsemap = rmse_all.reshape(w, h)
    return  rmsemap

def decision_srf(Out_fhsi, Out_fmsi, blind, decide='rmse'):
    
    Out_fhsi_numpy = Out_fhsi.data.cpu().numpy()[0].transpose(1,2,0)
    Out_fmsi_numpy = Out_fmsi.data.cpu().numpy()[0].transpose(1,2,0)
    
    hr_msi = blind.tensor_hr_msi.data.cpu().numpy()[0].transpose(1,2,0) # H W C
    
    # 【修复雷点】不能用 gt 获取 shape，直接用 Out_fhsi_numpy
    w, h, c_hsi = Out_fhsi_numpy.shape
    _, _, c_msi = hr_msi.shape
    
    # 估计的 srf
    srf = blind.model.srf 
    srf_est = np.squeeze(srf.data.cpu().detach().numpy()).T                  

    '''计算SRF对two candidates生成HrMSI与真值的差距'''
    if srf_est.shape[0] == c_hsi:
        # 降维到 MSI 空间，比较重构质量
        hr_msi_est_fhsi_numpy = np.dot(Out_fhsi_numpy.reshape(w*h, c_hsi), srf_est).reshape(w,h, c_msi) 
        hr_msi_est_fmsi_numpy = np.dot(Out_fmsi_numpy.reshape(w*h, c_hsi), srf_est).reshape(w,h, c_msi) 
        
    if decide != 'rmse':
        #### 计算 sammap ####
        sammap_fhsi = compute_sammap(hr_msi, hr_msi_est_fhsi_numpy)
        sammap_fmsi = compute_sammap(hr_msi, hr_msi_est_fmsi_numpy)
        
        ## 根据 hrmsi 每个像素的 sam 选择 hrhsi 对应像素曲线 ##
        sammap_diff = sammap_fhsi - sammap_fmsi
        sammap_diff_mark = np.zeros(sammap_diff.shape)
        sammap_diff_mark[sammap_diff<=0] = 1 # 该像素 fhsi 重建质量更好
        sammap_diff_mark[sammap_diff>0] = 2  # 该像素 fmsi 重建质量更好
        
        hr_hsi_srf_sam = np.ones(Out_fhsi_numpy.shape)
        
        for i in range(w):
            for j in range(h):
                if sammap_diff_mark[i,j] == 1:
                    hr_hsi_srf_sam[i,j,:] = Out_fhsi_numpy[i,j,:]
                if sammap_diff_mark[i,j] == 2:
                    hr_hsi_srf_sam[i,j,:] = Out_fmsi_numpy[i,j,:]

        # 【记录选择比例，替代原来的 GT RMSE】
        p_fhsi = np.sum(sammap_diff_mark == 1)
        p_fmsi = np.sum(sammap_diff_mark == 2)
        info_str = f"SAM 融合决策完毕: {p_fhsi} 像素来自 fhsi 支路, {p_fmsi} 像素来自 fmsi 支路"
        print(info_str)
        
        file_name = os.path.join(blind.args.expr_dir, 'Stage4.txt')
        with open(file_name, 'a') as opt_file:
            opt_file.write(info_str + '\n')
        
    if decide == 'rmse':
        #### 计算 rmsemap ####
        rmsemap_fhsi = compute_rmsemap(hr_msi, hr_msi_est_fhsi_numpy)
        rmsemap_fmsi = compute_rmsemap(hr_msi, hr_msi_est_fmsi_numpy)
        
        ## 根据 hrmsi 每个像素的 rmse 选择 hrhsi 对应像素曲线 ##
        rmsemap_diff = rmsemap_fhsi - rmsemap_fmsi
        rmsemap_diff_mark = np.zeros(rmsemap_diff.shape)
        rmsemap_diff_mark[rmsemap_diff<=0] = 1 # 该像素 fhsi 重建质量更好
        rmsemap_diff_mark[rmsemap_diff>0] = 2  # 该像素 fmsi 重建质量更好
        
        hr_hsi_srf_rmse = np.ones(Out_fhsi_numpy.shape) 
        
        for i in range(w):
            for j in range(h):
                if rmsemap_diff_mark[i,j] == 1:
                    hr_hsi_srf_rmse[i,j,:] = Out_fhsi_numpy[i,j,:]
                if rmsemap_diff_mark[i,j] == 2:
                    hr_hsi_srf_rmse[i,j,:] = Out_fmsi_numpy[i,j,:]

        # 【记录选择比例，替代原来的 GT RMSE】
        p_fhsi = np.sum(rmsemap_diff_mark == 1)
        p_fmsi = np.sum(rmsemap_diff_mark == 2)
        info_str = f"RMSE 融合决策完毕: {p_fhsi} 像素来自 fhsi 支路, {p_fmsi} 像素来自 fmsi 支路"
        print(info_str)
        
        file_name = os.path.join(blind.args.expr_dir, 'Stage4.txt')
        with open(file_name, 'a') as opt_file:
            opt_file.write(info_str + '\n')
          
    if decide != 'rmse':
        return hr_hsi_srf_sam
    else:
        return hr_hsi_srf_rmse, rmsemap_fhsi, rmsemap_fmsi, rmsemap_diff_mark 
    
def select_decision(Out_fhsi, Out_fmsi, blind, decide): 
    
    '''决策融合'''
    # 解包返回值
    if decide == 'rmse':
        srf_out, rmsemap_fhsi, rmsemap_fmsi, rmsemap_diff_mark = decision_srf(Out_fhsi, Out_fmsi, blind, decide) 
    else:
        srf_out = decision_srf(Out_fhsi, Out_fmsi, blind, decide)
        
    # 保存决策结果
    sio.savemat(os.path.join(blind.args.expr_dir, 'srf_Out_S4.mat'), {'Out':srf_out})

    return srf_out