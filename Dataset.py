import torch
import numpy as np
import torch.utils.data as data
import scipy.io as sio
import copy
import torch.nn.functional as F
import random
from option import args
import SR_util
import os
from PIL import Image,ImageOps
import matplotlib.pyplot as plt

names_KAIST_train = ['scene01', 'scene02','scene05','scene06','scene07','scene08','scene09','scene10','scene13','scene15',
                    'scene16','scene17','scene18','scene19','scene22','scene25','scene26','scene27','scene28','scene29']

names_KAIST_test = ['scene03','scene04', 'scene11', 'scene12','scene14',
                    'scene20','scene21','scene23','scene24','scene30']
names_CAVE_train = [
    'balloons_ms','thread_spools_ms', 'fake_and_real_food_ms', 'face_ms','feathers_ms', 'cd_ms', 'real_and_fake_peppers_ms',
    'stuffed_toys_ms', 'sponges_ms', 'oil_painting_ms', 'fake_and_real_strawberries_ms', 'fake_and_real_beers_ms',
    'real_and_fake_apples_ms', 'superballs_ms', 'chart_and_stuffed_toy_ms', 'hairs_ms',  'fake_and_real_lemons_ms',
    'fake_and_real_lemon_slices_ms', 'fake_and_real_sushi_ms', 'egyptian_statue_ms'
]
names_CAVE_test = ['glass_tiles_ms', 'jelly_beans_ms','fake_and_real_peppers_ms', 'clay_ms', 'pompoms_ms', 'watercolors_ms', 'fake_and_real_tomatoes_ms', 
                   'flowers_ms', 'paints_ms', 'photo_and_face_ms', 'cloth_ms', 'beads_ms'
]

def create_P():
    P_ = [[2,  1,  1,  1,  1,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  2,  6, 11, 17, 21, 22, 21, 20, 20, 19, 19, 18, 18, 17, 17],
          [1,  1,  1,  1,  1,  1,  2,  4,  6,  8, 11, 16, 19, 21, 20, 18, 16, 14, 11,  7,  5,  3,  2,  2,  1,  1,  2,  2,  2,  2,  2],
          [7, 10, 15, 19, 25, 29, 30, 29, 27, 22, 16,  9,  2,  0,  0,  0,  0,  0,  0,  0,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1]]
    P = np.array(P_, dtype=np.float32)
    div_t = np.sum(P, axis=1)
    for i in range(3):
        P[i,] = P[i,]/div_t[i]
    return P


class LoadDataset(data.Dataset):
    def __init__(self, Path, datasets='CAVE', patch_size=64, Data_Aug=True, up_mode='bicubic', Train_image_num=12, scale=4):
        super(LoadDataset, self).__init__()

        if datasets == 'CAVE':
            self.names = names_CAVE_train
        if datasets == 'KAIST':
            self.names = names_KAIST_train
        else:
            assert 'wrong dataset name'

        self.path = Path                                #The path of HR HSI
        self.Image_size = 512                           #The size of original HR HSI 
        self.P_S = patch_size                           #We devide the HR HSI into patches at first and this indicate the size of patch
        self.DA = Data_Aug                              #Use the data augmentation or not. 
        self.up_mode = up_mode                          #The upsample mode. 
        self.img_num = Train_image_num                  #The number of images in training set.
        self.P = torch.Tensor(create_P()).cuda()
        self.scale = scale


        fft_B,fft_BT = SR_util.para_setting('gaussian_blur',8,[patch_size, patch_size],delta=2)
        self.fft_B = torch.cat( (torch.Tensor(np.real(fft_B)).unsqueeze(2), torch.Tensor(np.imag(fft_B)).unsqueeze(2)) ,2 ).cuda()
        self.fft_BT = torch.cat( (torch.Tensor(np.real(fft_BT)).unsqueeze(2), torch.Tensor(np.imag(fft_BT)).unsqueeze(2)) ,2 ).cuda()
        self.data = []
        for i in range(len(self.names)):
            Data = sio.loadmat(self.path+self.names[i]+'.mat')
            if datasets == 'CAVE':
                HSI = Data['data'].transpose(2,0,1)
                HSI = torch.tensor(HSI, dtype=torch.float32)
            if datasets == 'KAIST':
                HSI = Data['data'].transpose(2,0,1)
                HSI = torch.tensor(HSI, dtype=torch.float32)
            self.data.append(HSI)

    def __getitem__(self, Index):


        GT = self.get_patch(self.data[Index])
        # Data augmantation
        if self.DA :
            if torch.randint(0,2,(1,))%2 == 1:
                a = torch.randint(0,4,(1,))
                if a[0] == 0:
                    GT = torch.flip(GT, dims=[1])  # flip the array upside down
                elif a[0] == 1:
                    GT = torch.flip(GT, dims=[2])  # flip the array left to right
                elif a[0] == 2:
                    GT = torch.rot90(GT, 1, [1, 2])  # Rotate 90 degrees clockwise
                elif a[0] == 3:
                    GT = torch.rot90(GT, -1, [1, 2]) # Rotate 90 degrees counterclockwise

        GT = GT.cuda()
        Y = torch.tensordot(self.P, GT, dims=([1],[0]))
        X = SR_util.H_z(GT, args.scale, self.fft_B)
        return X, Y, GT

    def __len__(self):

        return len(self.names)
    
    def get_patch(self, GT):
        l_stride = self.P_S
        w, h = GT.shape[1:]
        x = random.randint(0, w - l_stride)
        y = random.randint(0, h - l_stride)
        GT = GT[:, x:x+l_stride, y:y+l_stride]
        return GT



class LoadDatasettest(data.Dataset):
    def __init__(self, Path, datasets='CAVE', patch_size=512, Data_Aug=True, up_mode='bicubic', Train_image_num=12, scale=4):
        super(LoadDatasettest, self).__init__()

        if datasets == 'CAVE':
            self.names = names_CAVE_test
            patch_size1 = 512
            patch_size2 = 512
        if datasets == 'KAIST':
            self.names = names_KAIST_test
            patch_size1 = 512
            patch_size2 = 512
        else:
            assert 'wrong dataset name'

        self.path = Path                                #The path of HR HSI
        self.Image_size = 512                           #The size of original HR HSI 
        self.P_S = patch_size                           #We devide the HR HSI into patches at first and this indicate the size of patch
        self.DA = Data_Aug                              #Use the data augmentation or not. 
        self.up_mode = up_mode                          #The upsample mode. 
        self.img_num = Train_image_num                  #The number of images in training set.
        self.P = torch.Tensor(create_P()).cuda()
        self.scale = scale
        fft_B,fft_BT = SR_util.para_setting('gaussian_blur',8,[patch_size1, patch_size2],delta=2)
        self.fft_B = torch.cat( (torch.Tensor(np.real(fft_B)).unsqueeze(2), torch.Tensor(np.imag(fft_B)).unsqueeze(2)) ,2 ).cuda()
        self.fft_BT = torch.cat( (torch.Tensor(np.real(fft_BT)).unsqueeze(2), torch.Tensor(np.imag(fft_BT)).unsqueeze(2)) ,2 ).cuda()
        self.data = []
        for i in range(len(self.names)):
            Data = sio.loadmat(self.path+self.names[i]+'.mat')
            if datasets == 'CAVE':
                HSI = Data['data'].transpose(2,0,1)
                HSI = torch.tensor(HSI, dtype=torch.float32)
            if datasets == 'KAIST':
                HSI = Data['data'].transpose(2,0,1)
                HSI = torch.tensor(HSI, dtype=torch.float32)
            self.data.append(HSI)

    def __getitem__(self, Index):

        GT = self.data[Index]
        GT = GT.cuda()
        Y = torch.tensordot(self.P, GT, dims=([1],[0]))
        X = SR_util.H_z(GT, args.scale, self.fft_B)
        return X, Y, GT


    def __len__(self):

        return len(self.names)
