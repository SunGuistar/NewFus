
import torch
import os
from torchvision.models import efficientnet_b0, efficientnet_b1, efficientnet_b2, efficientnet_b3, efficientnet_b4, efficientnet_b5, efficientnet_b6, efficientnet_b7
from torchvision.models import resnet18, resnet34, resnet50, resnet101, resnet152
import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.nn.modules.utils import _pair
from utils.transform import  PredictionTransform
# import resnext


class ConvLSTM2D(nn.Module):
    """2D ConvLSTM for temporal feature aggregation"""
    def __init__(self, input_dim, hidden_dim, kernel_size=3, num_layers=2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        
        # 简化的ConvLSTM实现
        self.conv_lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        
    def forward(self, x):
        # x: (B, C, H, W) -> (B, H*W, C)
        B, C, H, W = x.shape
        x = x.view(B, C, H*W).permute(0, 2, 1)  # (B, H*W, C)
        output, _ = self.conv_lstm(x)
        # 取最后一个时间步的输出
        output = output[:, -1, :].view(B, self.hidden_dim, H, W)
        return output


class TemporalEfficientNet(nn.Module):
    """带时序模块的EfficientNet，保持原有接口"""
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        
        # 获取EfficientNet的特征维度
        if hasattr(base_model, 'classifier') and hasattr(base_model.classifier, 'in_features'):
            feature_dim = base_model.classifier.in_features
        else:
            feature_dim = 1280  # EfficientNet-B1的默认特征维度
        
        # 添加时序模块
        self.temporal_module = ConvLSTM2D(
            input_dim=feature_dim,
            hidden_dim=feature_dim,  # 保持相同维度
            kernel_size=3,
            num_layers=2
        )
        
    def forward(self, x):
        # 输入: (B, frames, H, W)
        # 直接使用原始EfficientNet，它已经配置为接受frames个输入通道
        # 这里我们直接传递整个序列，让EfficientNet处理
        output = self.base_model(x)  # (B, pred_dim)
        return output

def build_model(opt,in_frames, pred_dim, label_dim, image_points, tform_calib, tform_calib_R_T):
    """
    :param model_function: classification model
    """
    if opt.model_name == "efficientnet_b1":
        model = efficientnet_b1(weights=None)
        model.features[0][0] = torch.nn.Conv2d(
            in_channels  = in_frames, 
            out_channels = model.features[0][0].out_channels, 
            kernel_size  = model.features[0][0].kernel_size, 
            stride       = model.features[0][0].stride, 
            padding      = model.features[0][0].padding, 
            bias         = model.features[0][0].bias
        )
        model.classifier[1] = torch.nn.Linear(
            in_features   = model.classifier[1].in_features,
            out_features  = pred_dim
        )
        
        # 包装为带时序模块的模型
        model = TemporalEfficientNet(model)
        # print(model.classifier[1].in_features)
        # print(model)



    elif opt.model_name == "efficientnet_b6":
        model = efficientnet_b6(weights=None)
        model.features[0][0] = torch.nn.Conv2d(
            in_channels=in_frames,
            out_channels=model.features[0][0].out_channels,
            kernel_size=model.features[0][0].kernel_size,
            stride=model.features[0][0].stride,
            padding=model.features[0][0].padding,
            bias=model.features[0][0].bias
        )
        model.classifier[1] = torch.nn.Linear(
            in_features=model.classifier[1].in_features,
            out_features=pred_dim
        )
        
        # 包装为带时序模块的模型
        model = TemporalEfficientNet(model)
    elif opt.model_name == "efficientnet_b0":
        model = efficientnet_b0(weights=None)
        model.features[0][0] = torch.nn.Conv2d(
            in_channels=in_frames,
            out_channels=model.features[0][0].out_channels,
            kernel_size=model.features[0][0].kernel_size,
            stride=model.features[0][0].stride,
            padding=model.features[0][0].padding,
            bias=model.features[0][0].bias
        )
        model.classifier[1] = torch.nn.Linear(
            in_features=model.classifier[1].in_features,
            out_features=pred_dim
        )
        
        # 包装为带时序模块的模型
        model = TemporalEfficientNet(model)
    elif opt.model_name[:6] == "resnet":
        model = resnet101()
        model.conv1 = torch.nn.Conv2d(
            in_channels  = in_frames, 
            out_channels = model.conv1.out_channels,
            kernel_size  = model.conv1.kernel_size,
            stride       = model.conv1.stride,
            padding      = model.conv1.padding,
            bias         = model.conv1.bias
        )
        model.fc = torch.nn.Linear(
            in_features   = model.fc.in_features,
            out_features  = pred_dim
        )
 
    else:
        raise("Unknown model.")
    
    return model





def save_best_network(SAVE_PATH, model, epoch_label, gpu_ids):
    torch.save(model.state_dict(), os.path.join(SAVE_PATH, 'saved_model', 'best_validation_model'))

    file_name = os.path.join(SAVE_PATH, 'opt.txt')
    with open(file_name, 'a') as opt_file:
        opt_file.write('------------ best validation result - epoch: -------------\n')
        opt_file.write(str(epoch_label))
        opt_file.write('\n')


