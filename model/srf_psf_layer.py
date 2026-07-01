# -*- coding: utf-8 -*-
"""
❗❗针对 LN (真实数据集) 修改版：
1. 完全移除了 MetricsCal 和对 GT、预生成 LrMSI 的依赖。
2. 仅保留计算交叉退化的一致性 L1 Loss 打印。
"""
import numpy as np
import scipy.io as sio
import os
import torch
import torch.nn.functional as fun
import torch.nn as nn
import torch.optim as optim

# 强制加载我们写的真实数据加载器
from .readdata_LN import readdata_LN as readdata
from torch.optim import lr_scheduler

class BlurDown(object):
    def __init__(self):
        pass

    def __call__(self, input_tensor: torch.Tensor, psf, groups, ratio):
        if psf.shape[0] == 1:
            psf = psf.repeat(groups, 1, 1, 1) 
       
        output_tensor = fun.conv2d(input_tensor, psf, None, (ratio, ratio), groups=groups) 
        return output_tensor
    
class BlindNet(nn.Module):
    def __init__(self, hs_bands, ms_bands, ker_size, ratio):
        super().__init__()
        self.hs_bands = hs_bands
        self.ms_bands = ms_bands
        self.ker_size = ker_size 
        self.ratio = ratio 
        
        psf = torch.ones([1, 1, self.ker_size, self.ker_size]) * (1.0 / (self.ker_size ** 2))
        self.psf = nn.Parameter(psf)
        
        srf = torch.ones([self.ms_bands, self.hs_bands, 1, 1]) * (1.0 / self.hs_bands) 
        self.srf = nn.Parameter(srf)
        self.blur_down = BlurDown()

    def forward(self, lr_hsi, hr_msi):
        srf_div = torch.sum(self.srf, dim=1, keepdim=True) 
        srf_div = torch.div(1.0, srf_div)     
        srf_div = torch.transpose(srf_div, 0, 1)  
        
        lr_msi_fhsi = fun.conv2d(lr_hsi, self.srf, None) 
        lr_msi_fhsi = torch.mul(lr_msi_fhsi, srf_div) 
        lr_msi_fhsi = torch.clamp(lr_msi_fhsi, 0.0, 1.0)
        
        lr_msi_fmsi = self.blur_down(hr_msi, self.psf, self.ms_bands, self.ratio)
        lr_msi_fmsi = torch.clamp(lr_msi_fmsi, 0.0, 1.0)
        return lr_msi_fhsi, lr_msi_fmsi


class Blind(readdata):
    def __init__(self, args):
        super().__init__(args)
        
        self.S1_lr = self.args.lr_stage1
        self.ker_size = self.args.scale_factor  
        self.ratio    = self.args.scale_factor 
        # 这里用的是 read_data_LN 里初始化塞入的估计范围
        self.hs_bands = self.srf_gt.shape[0]
        self.ms_bands = self.srf_gt.shape[1]
        
        self.model = BlindNet(self.hs_bands, self.ms_bands, self.ker_size, self.ratio).to(self.args.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.S1_lr)
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch +  1 - args.niter1) / float(args.niter_decay1 + 1)
            return lr_l
        self.scheduler = lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda_rule)
        

    def train(self):
        lr_hsi, hr_msi = self.tensor_lr_hsi.to(self.args.device), self.tensor_hr_msi.to(self.args.device)
        
        for epoch in range(1, self.args.niter1 + self.args.niter_decay1 + 1):
            
            self.optimizer.zero_grad()
            
            lr_msi_fhsi_est, lr_msi_fmsi_est = self.model(lr_hsi, hr_msi)
            # 无监督核心：交叉退化的一致性 Loss
            loss = torch.sum(torch.abs(lr_msi_fhsi_est - lr_msi_fmsi_est))
            loss.backward()
                        
            self.optimizer.step()
            self.scheduler.step()
                    
            self.model.apply(self.check_weight)
         
            if epoch % 100 == 0:
                with torch.no_grad():
                    print("____________________________________________")
                    print('epoch:{} lr:{}'.format(epoch, self.optimizer.param_groups[0]['lr']))
                    print('************')

                    # 仅保留无监督可见的交叉评估：两个生成的 LrMSI 是否越来越像
                    lr_msi_fhsi_est_numpy = lr_msi_fhsi_est.data.cpu().detach().numpy()[0].transpose(1,2,0)
                    lr_msi_fmsi_est_numpy = lr_msi_fmsi_est.data.cpu().detach().numpy()[0].transpose(1,2,0)
                    
                    L1_cross = np.mean(np.abs(lr_msi_fhsi_est_numpy - lr_msi_fmsi_est_numpy))
                    information1 = "盲估计阶段：空间退化和光谱退化的自洽误差 | L1: {:.6f}".format(L1_cross)
                    print(information1)
                    print('************')

        PATH = os.path.join(self.args.expr_dir, self.model.__class__.__name__ + '.pth')
        torch.save(self.model.state_dict(), PATH)
        
        file_name = os.path.join(self.args.expr_dir, 'Stage1.txt')
        with open(file_name, 'a') as opt_file:
            opt_file.write("--- 盲估计完成 (Stage 1) ---\n")
            opt_file.write(information1 + '\n')
            
        lr_msi_fhsi_est_numpy = lr_msi_fhsi_est.data.cpu().detach().numpy()[0].transpose(1,2,0)
        lr_msi_fmsi_est_numpy = lr_msi_fmsi_est.data.cpu().detach().numpy()[0].transpose(1,2,0)
        
        sio.savemat(os.path.join(self.args.expr_dir , 'estimated_lr_msi.mat'), 
                    {'lr_msi_fhsi': lr_msi_fhsi_est_numpy, 'lr_msi_fmsi': lr_msi_fmsi_est_numpy})
        
        return lr_msi_fhsi_est, lr_msi_fmsi_est
    
    def get_save_result(self):
        psf = self.model.psf.data.cpu().detach().numpy() 
        srf = self.model.srf.data.cpu().detach().numpy() 
        psf = np.squeeze(psf)  
        srf = np.squeeze(srf).T  
        sio.savemat(os.path.join(self.args.expr_dir , 'estimated_psf_srf.mat'), {'psf_est': psf, 'srf_est': srf})
       
    @staticmethod
    def check_weight(model):
        if hasattr(model, 'psf'):
            w = model.psf.data
            w.clamp_(0.0, 1.0)
            psf_div = torch.sum(w)     
            psf_div = torch.div(1.0, psf_div + 1e-8)   # 防 0 崩溃                                                          
            w.mul_(psf_div)        
        
        if hasattr(model, 'srf'):
            w = model.srf.data        
            w.clamp_(0.0, 10.0)
            srf_div = torch.sum(w, dim=1, keepdim=True) 
            srf_div = torch.div(1.0, srf_div + 1e-8) # 防 0 崩溃
            w.mul_(srf_div)