import argparse
import template

parser = argparse.ArgumentParser(description='Net')

# train para

parser.add_argument('--model_path', type=str, default='CAVE/', help='trained model directory.')
parser.add_argument('--dir_data', type=str, default='dir_CAVE/', help='training dataset directory.')
parser.add_argument('--dir_kaist', type=str, default='dir_KAIST/', help='training dataset directory.')
parser.add_argument('--lr', type=float, default=0.0002, help='learning rate.')
parser.add_argument('--batch_size', type=int, default=8, help='batch size.')
parser.add_argument('--patch_size', type=int, default=64, help='patch size.')


parser.add_argument('--method', type=str, default='CAUWT', help='method name')
parser.add_argument('--template', type=str, default='CAY=UWT', help='method name')
parser.add_argument('--pretrained_model_path', type=str, default=None, help='pretrained model directory')
parser.add_argument("--scheduler", type=str, default='CosineAnnealingLR', help='MultiStepLR or CosineAnnealingLR')
parser.add_argument("--milestones", type=int, default=[500], help='milestones for MultiStepLR')
parser.add_argument("--gamma", type=float, default=0.5, help='learning rate decay for MultiStepLR')
parser.add_argument("--max_epoch", type=int, default=300, help='total epoch')
parser.add_argument("--epoch_sam_num", type=int, default=5000, help='the number of samples per epoch')

parser.add_argument('--test_dir', type=str, default='data/', help='test dataset directory.')
parser.add_argument('--out_f', type=str, default='exp/wavenet_3stg/')
parser.add_argument('--gpu_id', type=str, default='0')

# model para
parser.add_argument('--scale', type=int, default=8, help='super resolution scale.')
args = parser.parse_args()

template.set_template(args)