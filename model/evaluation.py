# -*- coding: utf-8 -*-
"""
❗❗❗❗❗❗李嘉鑫 作者微信 BatAug
空天信息创新研究院20-25直博生，导师高连如

"""
"""
❗❗❗❗❗❗#此py作用：计算精度
"""

#说明l:输出的是W H C大小的numpy格式数据
import numpy as np
import os
import scipy.io as io

def compute_sam(x_true, x_pred):
    assert x_true.ndim == 3 and x_true.shape == x_pred.shape

    w, h, c = x_true.shape
    v1 = x_true.reshape(-1, c)
    v2 = x_pred.reshape(-1, c)

    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)

    # 引入 valid_mask，过滤掉纯黑背景区域，防止出现 NaN
    valid_mask = n1 > 1e-4
    if np.sum(valid_mask) > 0:
        dot = np.sum(v1[valid_mask] * v2[valid_mask], axis=1)
        cos = np.clip(dot / (n1[valid_mask] * n2[valid_mask] + 1e-8), -1, 1)
        mSAM = np.mean(np.arccos(cos)) * 180 / np.pi
    else:
        mSAM = 0.0
    
    return mSAM

def compute_psnr(x_true, x_pred):
    assert x_true.ndim == 3 and x_pred.ndim ==3

    img_w, img_h, img_c = x_true.shape
    ref = x_true.reshape(-1, img_c)
    tar = x_pred.reshape(-1, img_c)
    msr = np.mean((ref - tar)**2, 0) #列和
    max2 = np.max(ref,0)**2
    psnrall = 10*np.log10(max2/msr)
    m_psnr = np.mean(psnrall)
    return m_psnr

def compute_ergas(x_true, x_pred, scale_factor):
    assert x_true.ndim == 3 and x_pred.ndim ==3 and x_true.shape == x_pred.shape
    
    img_w, img_h, img_c = x_true.shape

    err = x_true - x_pred
    ERGAS = 0
    for i in range(img_c):
        ERGAS = ERGAS + np.mean(  err[:,:,i] **2 / np.mean(x_true[:,:,i]) ** 2  )
    
    ERGAS = (100 / scale_factor) * np.sqrt((1/img_c) * ERGAS)
    return ERGAS


def compute_cc(x_true, x_pred):
    img_w, img_h, img_c = x_true.shape
    result=np.ones((img_c,))
    for i in range(0,img_c):
        CCi=np.corrcoef(x_true[:,:,i].flatten(),x_pred[:,:,i].flatten())
        result[i]=CCi[0,1]
    return result.mean()

def compute_rmse(x_true, x_pre):
     img_w, img_h, img_c = x_true.shape
     return np.sqrt(  ((x_true-x_pre)**2).sum()/(img_w*img_h*img_c)   )
    
      
def MetricsCal(x_true,x_pred, scale):# c,w,h

    sam=compute_sam(x_true, x_pred)
    psnr=compute_psnr(x_true, x_pred)
    ergas=compute_ergas(x_true, x_pred, scale)
    cc=compute_cc(x_true, x_pred)
    rmse=compute_rmse(x_true, x_pred)
    
    from skimage.metrics import structural_similarity as ssim
    ssims = []
    for i in range(x_true.shape[2]):
        ssimi = ssim(x_true[:,:,i], x_pred[:,:,i], data_range=x_pred[:,:,i].max() - x_pred[:,:,i].min())
        ssims.append(ssimi)
    Ssim = np.mean(ssims)
    
    from sewar.full_ref import uqi
    Uqi= uqi(x_true,  x_pred)
    
    return sam,psnr,ergas,cc,rmse,Ssim,Uqi
    

if __name__ == "__main__":
    pass