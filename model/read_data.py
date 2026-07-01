# -*- coding: utf-8 -*-
"""
❗❗❗❗❗❗李嘉鑫 作者微信 BatAug
空天信息创新研究院20-25直博生，导师高连如
"""
import torch
import os
import scipy.io as io
import numpy as np
import h5py

class readdata():
    def __init__(self, args):
        self.args = args
        
        # 1. 统一读取 R.mat 光谱响应
        self.srf_gt = self.get_spectral_response(self.args.data_name) 
        self.psf_gt = self.matlab_style_gauss2D(shape=(self.args.scale_factor,self.args.scale_factor),sigma=self.args.sigma)
        self.sp_range = self.get_sp_range(self.srf_gt)
        
        # 2. 路径映射判断 
        folder_map = {'PU': 'PU', 'WDC': 'WDC', 'Chikusei': 'chikusei'}
        folder_name = folder_map.get(args.data_name, args.data_name)
        data_folder = os.path.join(self.args.default_datapath, folder_name)
        
        if not os.path.exists(data_folder):
            raise Exception(f"Error: Folder {data_folder} not found!")

        # 3. 稳健地读取数据内容并处理空间裁剪
        try:
            # =======================================================
            # 💥 核心修复：完美融合 train_pu.py 的 TIF 读取逻辑
            # =======================================================
            if args.data_name == 'PU':
                tif_path = os.path.join(data_folder, 'original_rosis.tif')
                mat_path = os.path.join(data_folder, f"{args.data_name}.mat")
                
                # 优先尝试读取 tif 文件
                if os.path.exists(tif_path):
                    print(f"-> 💡 识别到 PU 数据集，正在加载 TIF 文件: {tif_path}")
                    self.gt = self.load_original_rosis(tif_path)
                else:
                    print(f"-> 💡 识别到 PU 数据集，加载 MAT 文件: {mat_path}")
                    self.gt = self._load_mat_auto(mat_path)
                    
                    if self.gt.shape[2] == 103:
                        print("-> 💡 正在裁掉 PU 图像的【前 10 个波段】...")
                        self.gt = self.gt[:, :, 10:]
                        
                    self.gt = self.gt[:256, :256, :]
                    self.gt = self.gt.astype(np.float64) 
                    max_val = np.max(self.gt)
                    if max_val > 1.0: 
                        self.gt = self.gt / max_val

                # 同步对齐 SRF 矩阵，去掉后 10 个波段
                if self.srf_gt.shape[0] == 103:
                    print("-> 💡 正在裁掉 PU R.mat 的【后 10 个波段】并重新归一化...")
                    self.srf_gt = self.srf_gt[:93, :]
                    # ⚠️ 致命修复：只要裁剪了 R 矩阵，就必须重新归一化！
                    self.srf_gt = self.srf_gt / (self.srf_gt.sum(axis=0) + 1e-8)
            
            else:
                # WDC 和 Chikusei 正常走 MAT 读取流程
                data_path = os.path.join(data_folder, f"{args.data_name}.mat")
                self.gt = self._load_mat_auto(data_path)
                
                if args.data_name == 'WDC':
                    self.gt = self.gt[:256, :256, :]
                elif args.data_name == 'Chikusei':
                    self.gt = self.gt[:512, :512, :]
                    
                # 强制归一化
                self.gt = self.gt.astype(np.float64) 
                max_val = np.max(self.gt)
                if max_val > 1.0: 
                    print(f"检测到原始数据 (Max={max_val})，正在执行归一化...")
                    self.gt = self.gt / max_val

            # 再次检查并保底对齐
            img_bands = self.gt.shape[2]
            srf_bands = self.srf_gt.shape[0]
            
            if img_bands != srf_bands:
                print(f"\n[⚠️ 自动对齐] 图像波段({img_bands})与 R.mat 波段({srf_bands})依然不匹配！")
                min_b = min(img_bands, srf_bands)
                print(f"-> 已自动将它们统一截断至 {min_b} 个波段以确保正常运行...\n")
                self.gt = self.gt[:, :, :min_b]
                self.srf_gt = self.srf_gt[:min_b, :]
                # 重新归一化
                self.srf_gt = self.srf_gt / (self.srf_gt.sum(axis=0) + 1e-8)

        except Exception as e:
            print(f"Error loading data from {data_folder}: {e}")
            raise e

        'low HSI'
        self.lr_hsi=self.generate_low_HSI(self.gt, self.args.scale_factor)
        'high MSI'
        self.hr_msi=self.generate_MSI(self.gt, self.srf_gt)
        '从msi空间降采样'
        self.lr_msi_fmsi = self.generate_low_HSI(self.hr_msi, self.args.scale_factor)
        '从lrhsi光谱降采样'
        self.lr_msi_fhsi= self.generate_MSI(self.lr_hsi, self.srf_gt)
     
        if args.noise == 'Yes':
            sigmam_hsi=np.sqrt( (self.lr_hsi**2).sum() / (10**(args.nSNR/10)) / (self.lr_hsi.size) )
            t=np.random.randn(self.lr_hsi.shape[0],self.lr_hsi.shape[1],self.lr_hsi.shape[2])
            self.lr_hsi=self.lr_hsi+sigmam_hsi*t
        
            sigmam_msi=np.sqrt( (self.hr_msi**2).sum() / (10**(args.nSNR/10)) / (self.hr_msi.size) )
            t=np.random.randn(self.hr_msi.shape[0],self.hr_msi.shape[1],self.hr_msi.shape[2])
            self.hr_msi=self.hr_msi+sigmam_msi*t
            
        self.tensor_gt = torch.from_numpy(self.gt.transpose(2,0,1).copy()).unsqueeze(0).float().to(args.device) 
        self.tensor_lr_hsi = torch.from_numpy(self.lr_hsi.transpose(2,0,1).copy()).unsqueeze(0).float().to(args.device) 
        self.tensor_hr_msi = torch.from_numpy(self.hr_msi.transpose(2,0,1).copy()).unsqueeze(0).float().to(args.device) 
        self.tensor_lr_msi_fmsi = torch.from_numpy(self.lr_msi_fmsi.transpose(2,0,1).copy()).unsqueeze(0).float().to(args.device) 
        self.tensor_lr_msi_fhsi = torch.from_numpy(self.lr_msi_fhsi.transpose(2,0,1).copy()).unsqueeze(0).float().to(args.device) 
        
        self.print_options()
        self.save_psf_srf()
        self.save_lrhsi_hrmsi()
        print("readdata over")  

    def load_original_rosis(self, path):
        """兼容 train_pu.py 中的 TIF 读取与裁剪逻辑"""
        try:
            import tifffile
            img = tifffile.imread(path)
        except:
            import skimage.io as sk_io
            img = sk_io.imread(path)
            
        img = np.array(img, dtype=np.float32)
        
        # 1. 【核心修复】：绝对稳健地先将维度转化为 (H, W, C)
        # TIF 读进来极大可能是 (103, 610, 340)
        if img.ndim == 3:
            if img.shape[0] < img.shape[1] and img.shape[0] < img.shape[2]:
                img = img.transpose(1, 2, 0)
            elif img.shape[1] < img.shape[0] and img.shape[1] < img.shape[2]:
                img = img.transpose(0, 2, 1)
        
        # 2. 此时一定变成了 (H, W, C)，即 (610, 340, 103)
        # 安全裁剪前 10 个波段
        if img.shape[2] == 103:
            img = img[:, :, 10:]  
            
        # 3. 再进行空间维度裁剪 256x256
        img = img[:256, :256, :]
        
        # 4. 归一化逻辑
        if img.max() > 100:
            img = img / 8000.0  
        else:
            img = img / img.max()
            
        return img

    def _load_mat_auto(self, path):
        target_keys = ['data', 'gt', 'REF', 'R', 'F']
        try:
            mat_data = io.loadmat(path)
            valid_keys = [k for k in mat_data.keys() if not k.startswith('__')]
            key_to_use = valid_keys[0]
            for k in target_keys:
                if k in valid_keys:
                    key_to_use = k
                    break
            return mat_data[key_to_use]
        except NotImplementedError:
            print(f"[数据提示] 检测到 v7.3 格式文件，正在使用 h5py 加载: {path}")
            with h5py.File(path, 'r') as mat_data:
                valid_keys = list(mat_data.keys())
                key_to_use = valid_keys[0]
                for k in target_keys:
                    if k in valid_keys:
                        key_to_use = k
                        break
                data = np.array(mat_data[key_to_use])
                if data.ndim == 3:
                    data = data.transpose(2, 1, 0)
                elif data.ndim == 2:
                    data = data.T
                return data
                
    def matlab_style_gauss2D(self,shape=(3,3),sigma=2): 
            m,n = [(ss-1.)/2. for ss in shape]
            y,x = np.ogrid[-m:m+1,-n:n+1]
            h = np.exp( -(x*x + y*y) / (2.*sigma*sigma) )
            h[ h < np.finfo(h.dtype).eps*h.max() ] = 0
            sumh = h.sum()
            if sumh != 0: h /= sumh
            return h   
            
    def get_spectral_response(self, data_name):
        mat_path = os.path.join(self.args.sp_root_path, 'R.mat')
        if not os.path.exists(mat_path):
            raise Exception(f"CRITICAL ERROR: Cannot find SRF file at: {mat_path}")
        
        sp_data = self._load_mat_auto(mat_path)
        
        if sp_data.shape[0] < sp_data.shape[1]: 
            sp_data = sp_data.T 
            
        sp_data = sp_data / (sp_data.sum(axis=0) + 1e-8)
        return sp_data
    
    def get_sp_range(self,srf_gt):
        HSI_bands, MSI_bands = srf_gt.shape
        sp_range = np.zeros([MSI_bands,2])
        for i in range(0,MSI_bands):
            index_dim_0, index_dim_1 = np.where(srf_gt[:,i].reshape(-1,1)>0)
            if len(index_dim_0) > 0:
                sp_range[i,0] = index_dim_0[0]
                sp_range[i,1] = index_dim_0[-1]
            else:
                sp_range[i,0] = 0
                sp_range[i,1] = 0
        return sp_range
    
    def downsamplePSF(self, img,sigma,stride):
        def matlab_style_gauss2D(shape=(3,3),sigma=0.5):
            m,n = [(ss-1.)/2. for ss in shape]
            y,x = np.ogrid[-m:m+1,-n:n+1]
            h = np.exp( -(x*x + y*y) / (2.*sigma*sigma) )
            h[ h < np.finfo(h.dtype).eps*h.max() ] = 0
            sumh = h.sum()
            if sumh != 0: h /= sumh
            return h
        h = matlab_style_gauss2D((stride,stride),sigma)
        if img.ndim == 3: img_w,img_h,img_c = img.shape
        elif img.ndim == 2:
            img_c = 1
            img_w,img_h = img.shape
            img = img.reshape((img_w,img_h,1))
        from scipy import signal
        out_img = np.zeros((img_w//(stride), img_h//(stride), img_c))
        for i in range(img_c):
            out = signal.convolve2d(img[:,:,i],h,'valid')
            out_img[:,:,i] = out[::stride,::stride]
        return out_img

    def generate_low_HSI(self, img, scale_factor):
        (h, w, c) = img.shape
        img_lr = self.downsamplePSF(img, sigma=self.args.sigma, stride=scale_factor)
        return img_lr 

    def generate_MSI(self, img, srf_gt):
        w,h,c = img.shape
        self.msi_channels = srf_gt.shape[1]
        if srf_gt.shape[0] == c:
            img_msi = np.dot(img.reshape(w*h,c), srf_gt).reshape(w,h,srf_gt.shape[1])
        else:
            raise Exception(f"Shape mismatch: Image bands {c} != SRF HSI bands {srf_gt.shape[0]}")
        return img_msi
        
    def print_options(self):
        message = ''
        message += '----------------- Options ---------------\n'
        for k, v in sorted(vars(self.args ).items()):
            comment = ''
            message += '{:>25}: {:<30}{}\n'.format(str(k), str(v), comment)
        message += '----------------- End -------------------'
        print(message)
        if not os.path.exists(self.args.expr_dir): os.makedirs(self.args.expr_dir)
        file_name = os.path.join(self.args.expr_dir, 'opt.txt')
        with open(file_name, 'wt') as opt_file:
            opt_file.write(message)
            opt_file.write('\n')
            
    def save_psf_srf(self):
        psf_name = os.path.join(self.args.expr_dir, 'psf_gt.mat')
        srf_name = os.path.join(self.args.expr_dir, 'srf_gt.mat')
        io.savemat(psf_name,{'psf_gt': self.psf_gt})
        io.savemat(srf_name,{'srf_gt': self.srf_gt})
        
    def save_lrhsi_hrmsi(self):
        lr_hsi_name = os.path.join(self.args.expr_dir, 'lr_hsi.mat')
        hr_msi_name = os.path.join(self.args.expr_dir, 'hr_msi.mat')
        io.savemat(lr_hsi_name,{'lr_hsi': self.lr_hsi})
        io.savemat(hr_msi_name,{'hr_msi': self.hr_msi})
        io.savemat(os.path.join(self.args.expr_dir , 'gt_lr_msi.mat'), {'lr_msi_fhsi_gt': self.lr_msi_fhsi, 'lr_msi_fmsi_gt': self.lr_msi_fmsi})