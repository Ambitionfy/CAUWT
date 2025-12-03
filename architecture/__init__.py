import torch

from .CAUWT import CAUWT



def model_generator(method, pretrained_model_path=None, scale=8):

    if 'CAUWT' in method:
        num_iterations = int(method.split('_')[1][0])
        model = CAUWT(num_iterations=num_iterations, scale=scale).cuda()

    if pretrained_model_path is not None:
        print(f'load model from {pretrained_model_path}')
        checkpoint = torch.load(pretrained_model_path)
        model.load_state_dict({k.replace('module.', ''): v for k, v in checkpoint.items()},
                              strict=True)
    return model