# -*- coding: utf-8 -*-
"""
❗❗❗❗❗❗李嘉鑫 作者微信 BatAug
空天信息创新研究院20-25直博生，导师高连如
"""
"""
❗❗针对 LN (真实数据集) 修改版：
1. 修复了 self.gt.shape 导致的死机问题，通过 lr_hsi 和 hr_msi 推导形状。
2. 彻底移除了无监督场景下无法运行的 MetricsCal (PSNR/SAM) 计算。
"""
import torch
import torch.nn as nn
import numpy as np
from torch.optim import lr_scheduler
import torch.optim as optim
import os
import scipy
import torch.nn.functional as fun

from .network_s3 import double_U_net_skip

class PSF_down():
    def __call__(self, input_tensor, psf, ratio): 
            _,C,_,_=input_tensor.shape[0],input_tensor.shape[1],input_tensor.shape[2],input_tensor.shape[3]
            if psf.shape[0] == 1:
                psf = psf.repeat(C, 1, 1, 1) 
            output_tensor = fun.conv2d(input_tensor, psf, None, (ratio, ratio),  groups=C) 
            return output_tensor
    
class SRF_down(): 
    def __call__(self, input_tensor, srf):   
            output_tensor = fun.conv2d(input_tensor, srf, None)
            return output_tensor
        
class dip():
    def __init__(self,args,Out_fhsi,Out_fmsi,psf,srf,blind):
     
        assert(Out_fhsi.shape == Out_fmsi.shape)
        
        self.Out_fhsi=Out_fhsi
        self.Out_fmsi=Out_fmsi
        self.args=args
        
        self.hr_msi=blind.tensor_hr_msi 
        self.lr_hsi=blind.tensor_lr_hsi 
        self.gt=blind.gt # 此时为 None
        
        psf_est = np.reshape(psf, newshape=(1, 1, self.args.scale_factor, self.args.scale_factor)) 
        self.psf_est = torch.tensor(psf_est).to(self.args.device).float()
        srf_est = np.reshape(srf.T, newshape=(srf.shape[1], srf.shape[0], 1, 1)) 
        self.srf_est = torch.tensor(srf_est).to(self.args.device).float()             
        
        self.psf_down=PSF_down() 
        self.srf_down=SRF_down() 
            
        # ================= 致命崩溃修复区 =================
        # 原版依赖 gt.shape, 真实数据无 GT 会报错。
        # 这里改用 lr_hsi 的通道数(C_hsi) 和 hr_msi 的空间尺寸(H_hr, W_hr) 来初始化
        hs_channels = self.lr_hsi.shape[1]
        hr_height = self.hr_msi.shape[2]
        hr_width = self.hr_msi.shape[3]
        
        self.noise1 = self.get_noise(hs_channels, (hr_height, hr_width)).to(self.args.device).float()
        self.noise2 = self.get_noise(hs_channels, (hr_height, hr_width)).to(self.args.device).float()
        # ===================================================

        self.net=double_U_net_skip(Out_fhsi,Out_fmsi,self.args)
        
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch +  1 - self.args.niter3_dip) / float(self.args.niter_decay3_dip + 1)
            return lr_l
        
        self.optimizer=optim.Adam(self.net.parameters(), lr=self.args.lr_stage3_dip)
        self.scheduler=lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda_rule)
        
    def get_noise(self,input_depth, spatial_size, method='2D',noise_type='u', var=1./10):
            def fill_noise(x, noise_type):
                if noise_type == 'u':
                    x.uniform_()
                elif noise_type == 'n':
                    x.normal_() 
                else:
                    assert False
            
            if isinstance(spatial_size, int): spatial_size = (spatial_size, spatial_size)
                
            if method == '2D': shape = [1, input_depth, spatial_size[0], spatial_size[1]] 
            elif method == '3D': shape = [1, 1, input_depth, spatial_size[0], spatial_size[1]]
            else: assert False
        
            net_input = torch.zeros(shape)
            fill_noise(net_input, noise_type)
            net_input *= var            
            return net_input
    
    def train(self):
        # [总L1重构误差, 预留位置, 最佳Tensor, 最佳Epoch]
        flag_best_fhsi=[float('inf'), 0, None, 0] 
        flag_best_fmsi=[float('inf'), 0, None, 0]
        
        L1Loss = nn.L1Loss(reduction='mean')
        
        information_a, information_b = "", ""
        information_d, information_e = "", ""
        
        for epoch in range(1, self.args.niter3_dip + self.args.niter_decay3_dip + 1):
        
            self.optimizer.zero_grad()
            self.hrhsi_fhsi,self.hrhsi_fmsi=self.net(self.Out_fhsi,self.Out_fmsi)
            
            ''' generate hr_msi_est '''
            self.hr_msi_hrhsi_fhsi = self.srf_down(self.hrhsi_fhsi,self.srf_est)
            self.hr_msi_hrhsi_fmsi = self.srf_down(self.hrhsi_fmsi,self.srf_est)
            
            ''' generate lr_hsi_est '''
            self.lr_hsi_hrhsi_fhsi = self.psf_down(self.hrhsi_fhsi, self.psf_est, self.args.scale_factor)
            self.lr_hsi_hrhsi_fmsi = self.psf_down(self.hrhsi_fmsi, self.psf_est, self.args.scale_factor)
            
            loss_fhsi= L1Loss(self.hr_msi,self.hr_msi_hrhsi_fhsi) + L1Loss(self.lr_hsi,self.lr_hsi_hrhsi_fhsi)
            loss_fmsi= L1Loss(self.hr_msi,self.hr_msi_hrhsi_fmsi) + L1Loss(self.lr_hsi,self.lr_hsi_hrhsi_fmsi)
            loss = loss_fhsi + loss_fmsi
            loss.backward()
            
            self.optimizer.step()
            self.scheduler.step()
            
            if epoch % 50 == 0:
                with torch.no_grad():
                    print('epoch:{} lr:{}'.format(epoch,self.optimizer.param_groups[0]['lr']))
                    print('************')


                    # ================= 新增：每 100 轮保存一张预览图 (500-2000轮) =================
                    if epoch >= 500 and epoch % 100 == 0:
                        import matplotlib.pyplot as plt
                        # 提取当前生成的 hrhsi_fhsi (空间支路的生成结果通常纹理最好)
                        curr_hsi = self.hrhsi_fhsi.data.cpu().detach().numpy()[0].transpose(1,2,0)
                        rgb_bands = [30, 18, 8] # 你常用的真彩色波段
                        
                        if curr_hsi.shape[-1] > max(rgb_bands):
                            curr_rgb = curr_hsi[:, :, rgb_bands].copy()
                            
                            # 1%-99% 百分位数拉伸，确保图片不发黑
                            for i in range(3):
                                c_min = np.percentile(curr_rgb[:, :, i], 1)
                                c_max = np.percentile(curr_rgb[:, :, i], 99)
                                if c_max > c_min:
                                    curr_rgb[:, :, i] = (curr_rgb[:, :, i] - c_min) / (c_max - c_min + 1e-8)
                            
                            # 创建专用的预览图文件夹
                            save_dir = os.path.join(self.args.expr_dir, 'Epoch_Previews')
                            os.makedirs(save_dir, exist_ok=True)
                            
                            png_path = os.path.join(save_dir, f'DIP_Epoch_{epoch:04d}.png')
                            plt.imsave(png_path, np.clip(curr_rgb, 0.0, 1.0))
                            print(f"📸 视觉监控: 成功截取第 {epoch} 轮进展，已保存至 {png_path}")
                            print('************')
                    # ==============================================================================


                    hr_msi_numpy=self.hr_msi.data.cpu().detach().numpy()[0].transpose(1,2,0)
                    hr_msi_estfhsi_numpy=self.hr_msi_hrhsi_fhsi.data.cpu().detach().numpy()[0].transpose(1,2,0)
                    hr_msi_estfmsi_numpy=self.hr_msi_hrhsi_fmsi.data.cpu().detach().numpy()[0].transpose(1,2,0)
                    
                    lr_hsi_numpy=self.lr_hsi.data.cpu().detach().numpy()[0].transpose(1,2,0)
                    lr_hsi_estfhsi_numpy=self.lr_hsi_hrhsi_fhsi.data.cpu().detach().numpy()[0].transpose(1,2,0)
                    lr_hsi_estfmsi_numpy=self.lr_hsi_hrhsi_fmsi.data.cpu().detach().numpy()[0].transpose(1,2,0)

                    ''' for fhsi '''
                    L1_lr_fhsi = np.mean(np.abs(lr_hsi_numpy - lr_hsi_estfhsi_numpy))
                    L1_hr_fhsi = np.mean(np.abs(hr_msi_numpy - hr_msi_estfhsi_numpy))
                    total_l1_fhsi = L1_lr_fhsi + L1_hr_fhsi
                    
                    info1_fhsi = "fhsi 重构 LrHSI 误差 | L1: {:.6f}".format(L1_lr_fhsi)
                    info2_fhsi = "fhsi 重构 HrMSI 误差 | L1: {:.6f}".format(L1_hr_fhsi)
                    print(info1_fhsi); print(info2_fhsi)
                    print('************')

                    if flag_best_fhsi[2] is None or total_l1_fhsi < flag_best_fhsi[0]:         
                        flag_best_fhsi[0] = total_l1_fhsi
                        flag_best_fhsi[2] = self.hrhsi_fhsi 
                        flag_best_fhsi[3] = epoch
                        information_a = info1_fhsi
                        information_b = info2_fhsi
                                               
                    ''' for fmsi '''
                    L1_lr_fmsi = np.mean(np.abs(lr_hsi_numpy - lr_hsi_estfmsi_numpy))
                    L1_hr_fmsi = np.mean(np.abs(hr_msi_numpy - hr_msi_estfmsi_numpy))
                    total_l1_fmsi = L1_lr_fmsi + L1_hr_fmsi
                    
                    info1_fmsi = "fmsi 重构 LrHSI 误差 | L1: {:.6f}".format(L1_lr_fmsi)
                    info2_fmsi = "fmsi 重构 HrMSI 误差 | L1: {:.6f}".format(L1_hr_fmsi)
                    print(info1_fmsi); print(info2_fmsi)
                    print('————————————————————————————————')
                    
                    if flag_best_fmsi[2] is None or total_l1_fmsi < flag_best_fmsi[0]:         
                        flag_best_fmsi[0] = total_l1_fmsi
                        flag_best_fmsi[2] = self.hrhsi_fmsi
                        flag_best_fmsi[3] = epoch
                        information_d = info1_fmsi
                        information_e = info2_fmsi                   
                        
        # 保存最好的结果
        scipy.io.savemat(os.path.join(self.args.expr_dir, 'Out_fhsi_S3.mat'), {'Out':flag_best_fhsi[2].data.cpu().numpy()[0].transpose(1,2,0)})
        scipy.io.savemat(os.path.join(self.args.expr_dir, 'Out_fmsi_S3.mat'), {'Out':flag_best_fmsi[2].data.cpu().numpy()[0].transpose(1,2,0)})

        # 保存精度信息
        file_name = os.path.join(self.args.expr_dir, 'Stage3.txt')
        with open(file_name, 'a') as opt_file:
            opt_file.write('————————————最终结果————————————\n')
            opt_file.write(f'epoch_fhsi_best:{flag_best_fhsi[3]}\n')
            opt_file.write(information_a + '\n')
            opt_file.write(information_b + '\n')
            opt_file.write(f'epoch_fmsi_best:{flag_best_fmsi[3]}\n')
            opt_file.write(information_d + '\n')
            opt_file.write(information_e + '\n')
            
        return flag_best_fhsi[2] ,flag_best_fmsi[2]