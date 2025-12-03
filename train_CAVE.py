import torch
import numpy as np
import torch.nn as nn
import torch.nn as np
from option import args
from torch.utils.data import DataLoader
from torch.autograd import Variable
import os
from utils1 import *
import time
from torch.nn.functional import upsample
from torch.optim import lr_scheduler
from Dataset import *
import matplotlib.pyplot as plt
import tqdm
import datetime
# from model import VSR_CAS
import argparse
import math
import random
from schedulers import get_cosine_schedule_with_warmup
from architecture import *
from pytorch_wavelets import DWTInverse
from pytorch_wavelets import DWTForward
from loss_utils import *
torch.backends.cudnn.enabled = True
seed_everything(
    seed = 3407,
    deterministic = True, 
)
os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
if not torch.cuda.is_available():
    raise Exception('NO GPU!')
# saving path
date_time = str(datetime.datetime.now())
date_time = time2file_name(date_time)
model_path = args.out_f + date_time + '/model/'
result_path = args.out_f + date_time + '/result/'
if not os.path.exists(result_path):
    os.makedirs(result_path)
if not os.path.exists(model_path):
    os.makedirs(model_path)

# model
model = model_generator(args.method, args.pretrained_model_path, args.scale).cuda()

# optimizing
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
if args.scheduler=='MultiStepLR':
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=args.gamma)
elif args.scheduler=='CosineAnnealingLR':
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.max_epoch, eta_min=1e-5)
l1 = nn.L1Loss().cuda()

# dataset
dataset = LoadDataset(Path=args.dir_data, datasets='CAVE', patch_size=args.patch_size, Data_Aug=True, up_mode='bilinear', scale=args.scale)
data_loader = DataLoader(dataset=dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

testdataset = LoadDatasettest(Path=args.dir_data, datasets='CAVE', patch_size=512, Data_Aug=True, up_mode='bilinear', scale=args.scale)
testdata_loader = DataLoader(dataset=testdataset, batch_size=1, shuffle=False, num_workers=0)

def train(epoch, logger):
    epoch_loss = 0
    begin = time.time()
    batch_num = int(np.floor(args.epoch_sam_num / args.batch_size))
    for i in range(batch_num):
        for X, Y, gt in data_loader:
            optimizer.zero_grad()

            if args.method.find('CAUWT') >= 0:
                out, model_out = model(X, Y)
                loss = l1(model_out, gt)
                for ii in range(len(out)):
                    loss = loss + 0.1*l1(out[ii], gt)
            else:
                model_out = model(X, Y)
                loss = l1(model_out, gt)

            epoch_loss += loss.data
            loss.backward()
            optimizer.step()
    end = time.time()
    logger.info("===> Epoch {} Complete: Avg. Loss: {:.6f} time: {:.2f}".
                format(epoch, epoch_loss / batch_num, (end - begin)))
    return 0

def test(epoch, logger, pred, truth):
    # psnr_list, ssim_list, sam_list, ergas_list, time_list = [], [], [], [], []
    psnr_list, ssim_list, time_list = [], [], []
    model.eval()
    with torch.no_grad():
        for idx, (X, Y, gt) in enumerate(testdata_loader):
            begin = time.time()
            if args.method.find('CAUWT') >= 0:
                _, model_out = model(X, Y)
            else:
                model_out = model(X, Y)
            end = time.time()
            model_out = model_out.clip(0, 1)
            psnr_val = torch_psnr(model_out[0, :, :, :], gt[0, :, :, :])
            ssim_val = torch_ssim(model_out[0, :, :, :], gt[0, :, :, :])
            psnr_list.append(psnr_val.detach().cpu().numpy())
            ssim_list.append(ssim_val.detach().cpu().numpy())
            time_list.append(end - begin)
            pred[idx, :, :, :] = np.transpose(model_out[0, :, :, :].detach().squeeze().cpu().numpy(), (1, 2, 0)).astype(np.float32)
            if epoch == 1:
                truth[idx, :, :, :] = np.transpose(gt[0, :, :, :].detach().squeeze().cpu().numpy(), (1, 2, 0)).astype(np.float32)
    
    psnr_mean = np.mean(np.asarray(psnr_list))
    ssim_mean = np.mean(np.asarray(ssim_list))
    time_mean = np.mean(np.asarray(time_list))
    logger.info('===> Epoch {}: testing psnr = {:.2f}, ssim = {:.3f}, time: {:.2f}'
                .format(epoch, psnr_mean, ssim_mean, time_mean))
    model.train()
    return pred, truth, psnr_list, ssim_list, psnr_mean, ssim_mean
        

def create_P():
    P_ = [[2,  1,  1,  1,  1,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  2,  6, 11, 17, 21, 22, 21, 20, 20, 19, 19, 18, 18, 17, 17],
          [1,  1,  1,  1,  1,  1,  2,  4,  6,  8, 11, 16, 19, 21, 20, 18, 16, 14, 11,  7,  5,  3,  2,  2,  1,  1,  2,  2,  2,  2,  2],
          [7, 10, 15, 19, 25, 29, 30, 29, 27, 22, 16,  9,  2,  0,  0,  0,  0,  0,  0,  0,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1]]
    P = np.array(P_, dtype=np.float32)
    div_t = np.sum(P, axis=1)
    for i in range(3):
        P[i,] = P[i,]/div_t[i]
    return P


def main():
    logger = gen_log(model_path)
    logger.info("Learning rate:{}, batch_size:{}.\n".format(args.lr, args.batch_size))
    psnr_max = 0
    pred = np.zeros([12, 512, 512, 31], dtype=np.float32)
    truth = np.zeros([12, 512, 512, 31], dtype=np.float32)
    for epoch in range(1, args.max_epoch + 1):
        train(epoch, logger)
        (pred, truth, psnr_all, ssim_all, psnr_mean, ssim_mean) = test(epoch, logger, pred, truth)
        scheduler.step()
        if psnr_mean > psnr_max and psnr_mean < 80:
            psnr_max = psnr_mean
            if (psnr_mean > 40 and args.scale == 8) or (psnr_mean > 50 and args.scale == 4):
                name = result_path + '/' + 'Test_{}_{:.2f}_{:.3f}'.format(epoch, psnr_max, ssim_mean) + '.mat'
                if epoch == 1:
                    sio.savemat(name, {'truth': truth, 'pred': pred, 'psnr_list': psnr_all, 'ssim_list': ssim_all})
                else:
                    sio.savemat(name, {'pred': pred, 'psnr_list': psnr_all, 'ssim_list': ssim_all})
                checkpoint(model, epoch, model_path, logger)
                
if __name__ == "__main__":
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    main()









    
