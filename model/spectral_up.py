# -*- coding: utf-8 -*-
"""
❗❗❗❗❗❗李嘉鑫 作者微信 BatAug
空天信息创新研究院20-25直博生，导师高连如
"""
"""
❗❗针对 LN (真实数据集) 修改版：
移除了所有与 GT (Ground Truth) 相关的评价指标计算。
使用 LrHSI 的重构损失 (L1 Loss) 作为筛选 Best Epoch 的标准。
"""
import torch
import torch.nn as nn
import numpy as np
from torch.optim import lr_scheduler
import torch.optim as optim
import os
import scipy

from .network_s2 import def_two_stream_interactive

class spectral_SR():
    def __init__(self,args,lr_msi_fhsi,lr_msi_fmsi,lr_hsi,hr_msi,gt):
        self.args=args
        self.hs_band=lr_hsi.shape[1]  
        self.ms_band=lr_msi_fhsi.shape[1] 
        
        self.lr_msi_fhsi=lr_msi_fhsi 
        self.lr_msi_fmsi=lr_msi_fmsi 
        self.lr_hsi=lr_hsi   
        self.hr_msi=hr_msi   
        self.gt=gt # 此时 gt 为 None
            
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch +  1 - self.args.niter2_SPe) / float(self.args.niter_decay2_SPe + 1)
            return lr_l
        
        self.two_stream= def_two_stream_interactive(self.ms_band,self.hs_band,self.args.device)
        
        self.optimizer=optim.Adam(self.two_stream.parameters(), lr=self.args.lr_stage2_SPe) 
        self.scheduler=lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda_rule)
        

    def train(self):
        # [最佳重构Loss, 预留位置, 最佳Tensor]
        flag_best_fhsi = [float('inf'), 0.0, None] 
        flag_best_fmsi = [float('inf'), 0.0, None] 
        
        L1Loss = nn.L1Loss(reduction='mean')
        
        information_a_fhsi, information_b_fhsi = "", ""
        information_a_fmsi, information_b_fmsi = "", ""
        
        for epoch in range(1, self.args.niter2_SPe + self.args.niter_decay2_SPe + 1):
             
            self.optimizer.zero_grad()

            lr_hsi_est_fhsi,lr_hsi_est_fmsi=self.two_stream(self.lr_msi_fhsi,self.lr_msi_fmsi)    
            
            loss = L1Loss(lr_hsi_est_fhsi, self.lr_hsi) + L1Loss(lr_hsi_est_fmsi, self.lr_hsi)  
          
            loss.backward()
           
            self.optimizer.step()
            self.scheduler.step()
           
            if epoch % 100 == 0:
                with torch.no_grad():
                    print("____________________________________________")
                    print('epoch:{} lr:{}'.format(epoch, self.optimizer.param_groups[0]['lr']))
                    print('************')
                    
                    lr_hsi_numpy = self.lr_hsi.data.cpu().detach().numpy()[0].transpose(1,2,0).astype(np.float64)
                    lr_hsi_est_fhsi_numpy = lr_hsi_est_fhsi.data.cpu().detach().numpy()[0].transpose(1,2,0).astype(np.float64)
                    lr_hsi_est_fmsi_numpy = lr_hsi_est_fmsi.data.cpu().detach().numpy()[0].transpose(1,2,0).astype(np.float64)

                    gt_est_fhsi, gt_est_fmsi = self.two_stream(self.hr_msi, self.hr_msi)
                 
                    # 用 L1 重构误差代替 SAM/PSNR 挑选最优模型
                    L1_fhsi = np.mean(np.abs(lr_hsi_numpy - lr_hsi_est_fhsi_numpy))
                    information1 = "生成 lr_hsi_est_fhsi 与输入 LrHSI 的重构误差 | L1: {:.6f}".format(L1_fhsi)
                    print(information1) 
                    print('************')
                    
                    L1_fmsi = np.mean(np.abs(lr_hsi_numpy - lr_hsi_est_fmsi_numpy))
                    information2 = "生成 lr_hsi_est_fmsi 与输入 LrHSI 的重构误差 | L1: {:.6f}".format(L1_fmsi)
                    print(information2) 
                    print('************')
                    
                    # 选最优 fhsi
                    if flag_best_fhsi[2] is None or L1_fhsi < flag_best_fhsi[0]:        
                        flag_best_fhsi[0] = L1_fhsi
                        flag_best_fhsi[2] = gt_est_fhsi
                        information_a_fhsi = information1
                        information_b_fhsi = f"✓ 已在 epoch {epoch} 保存 fhsi 最优重构结果"
                    
                    # 选最优 fmsi
                    if flag_best_fmsi[2] is None or L1_fmsi < flag_best_fmsi[0]:        
                        flag_best_fmsi[0] = L1_fmsi
                        flag_best_fmsi[2] = gt_est_fmsi
                        information_a_fmsi = information2
                        information_b_fmsi = f"✓ 已在 epoch {epoch} 保存 fmsi 最优重构结果"
                        
        gt_est_fhsi_numpy = flag_best_fhsi[2].data.cpu().numpy()[0].transpose(1,2,0).astype('float64')
        gt_est_fmsi_numpy = flag_best_fmsi[2].data.cpu().numpy()[0].transpose(1,2,0).astype('float64')

        scipy.io.savemat(os.path.join(self.args.expr_dir, 'Out_fhsi_S2.mat'), {'Out':gt_est_fhsi_numpy})
        scipy.io.savemat(os.path.join(self.args.expr_dir, 'Out_fmsi_S2.mat'), {'Out':gt_est_fmsi_numpy})
        
        file_name = os.path.join(self.args.expr_dir, 'Stage2.txt') 
        with open(file_name, 'a') as opt_file:
            opt_file.write(information_a_fhsi + '\n')
            opt_file.write(information_b_fhsi + '\n')
            opt_file.write(information_a_fmsi + '\n')
            opt_file.write(information_b_fmsi + '\n')
           
        return flag_best_fhsi[2], flag_best_fmsi[2]