from transformers import AutoFeatureExtractor
from transformers import AutoConfig, ViTConfig, AutoModelForImageClassification
from functools import partial
from itertools import repeat
import numpy as np
from transformers import AutoModel, AutoConfig
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
class ViT3D_CLS_NoPosv2(nn.Module):
    def __init__(self, in_dim=128, num_tokens=8*8*8, num_layers=6, num_heads=8, hidden_dim=256, dropout=0.1, attn_dropout=0.1):
        """
        in_dim: 각 토큰의 차원 (CNN의 채널 수)
        num_tokens: spatial token의 개수 (8*8*8 = 512)
        """
        super(ViT3D_CLS_NoPosv2, self).__init__()
        self.num_tokens = num_tokens  # 512
        self.token_dim = in_dim       # 128
        
        # learnable CLS token (1, 1, 128)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, in_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=in_dim, nhead=num_heads,
                                                   dim_feedforward=hidden_dim, dropout=dropout,
                                                   activation='gelu',
                                                   batch_first=True)
        
        # Fix: Apply attention dropout correctly
        encoder_layer.self_attn = nn.MultiheadAttention(embed_dim=in_dim, num_heads=num_heads,
                                                        dropout=attn_dropout, batch_first=True)
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, x):
        # x: (B, 128, 8, 8, 8)
        B, C, D, H, W = x.shape
        # flatten spatial dimensions: (B, 128, 512)
        tokens = x.view(B, C, D * H * W)
        # Permute to (B, 512, 128)
        tokens = tokens.permute(0, 2, 1)
        
        # expand CLS token for each batch: (B, 1, 128)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        # concatenate CLS token at the beginning: (B, 513, 128)
        tokens = torch.cat((cls_tokens, tokens), dim=1)
        
        # Transformer expects shape (B, S, C)
        tokens = self.transformer(tokens)
        
        # CLS token is the first token
        cls_output = tokens[:, 0, :]  # (B, 128)
        return cls_output

class Feature3DCNN(nn.Module):
    def __init__(self, in_channels, feature_vector_size=128 * 8 * 8 * 8):
        super(Feature3DCNN, self).__init__()
        # Layer 1: 입력 (B, 1, 180, 220, 180) -> (B, 32, 90, 110, 90)
        self.layer1 = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )
        # Layer 2: (B, 32, 90, 110, 90) -> (B, 64, 45, 55, 45)
        self.layer2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )
        # Layer 3: (B, 64, 45, 55, 45) -> (B, 128, 23, 28, 23) (대략)
        self.layer3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )
        # Adaptive Pooling: feature map을 정육면체 (8, 8, 8)로 강제 조정
        self.adaptive_pool = nn.AdaptiveAvgPool3d((8, 8, 8))
        # Spatial positional embedding: (1, 1, 8, 8, 8) shape으로 채널 독립적으로 적용
        self.pos_embedding = nn.Parameter(torch.zeros(1, 1, 8, 8, 8))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        
        self.feature_vector_size = feature_vector_size

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.adaptive_pool(out)  # 결과: (B, 128, 8, 8, 8)
        # Spatial positional encoding 추가: pos_embedding shape은 (1,1,8,8,8) -> 브로드캐스트
        out = out + self.pos_embedding
        # Flatten하여 feature vector로 변환
        return out


#CNN + ViT(dropout)
class CNN_ViT_3D_Classifier_drop(nn.Module):
    def __init__(self, in_channels=1, num_classes=3, num_vit_layers=4, num_vit_heads=8, 
                 vit_hidden_dim=256, vit_dropout=0.0, attn_dropout=0.0, classifier_dropout=0.0):
        super(CNN_ViT_3D_Classifier_drop, self).__init__()
        
        self.cnn = Feature3DCNN(in_channels=in_channels)
        
        self.vit = ViT3D_CLS_NoPosv2(
            in_dim=128, num_tokens=8*8*8,
            num_layers=num_vit_layers,
            num_heads=num_vit_heads,
            hidden_dim=vit_hidden_dim,
            dropout=vit_dropout,  # FFN dropout
            attn_dropout=attn_dropout  # Attention dropout 추가
        )
        
        # 분류 head: CLS 토큰을 이용해 3-class 예측
        self.dropout = nn.Dropout(classifier_dropout)  # 분류기 dropout 추가
        self.classifier = nn.Linear(128, num_classes)
        
    def forward(self, x):
        # CNN: (B, 1, 180, 220, 180) -> (B, 128, 8, 8, 8)
        features = self.cnn(x)
        
        # ViT: CLS 토큰 출력 (B, 128)
        cls_feature = self.vit(features)
        
        # Dropout 적용 후 분류 logits: (B, 3)
        logits = self.classifier(self.dropout(cls_feature))
        return logits
    
    def add_classifier(self):
        if self.classifier is None:
            self.classifier = nn.Linear(128, self.num_classes).to(next(self.parameters()).device)
    
    def classify(self, x):
        # CNN: (B, 1, 180, 220, 180) -> (B, 128, 8, 8, 8)
        features = self.cnn(x)
        
        # ViT: CLS 토큰 출력 (B, 128)
        cls_feature = self.vit(features)
        
        # Dropout 적용 후 분류 logits: (B, 3)
        logits = self.classifier(self.dropout(cls_feature))
        return logits, cls_feature
    

#only CNN
class Feature3DCNNCLS(nn.Module):
    def __init__(self, in_channels=1, num_classes=3, feature_vector_size=128 * 8 * 8 * 8):
        super(Feature3DCNNCLS, self).__init__()
        # Layer 1: (B, 1, 64, 64, 64) -> (B, 32, 32, 32, 32)
        self.layer1 = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )
        # Layer 2: (B, 32, 32, 32, 32) -> (B, 64, 16, 16, 16)
        self.layer2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )
        # Layer 3: (B, 64, 16, 16, 16) -> (B, 128, 8, 8, 8)
        self.layer3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )
        # Adaptive Pooling 유지
        # self.adaptive_pool = nn.AdaptiveAvgPool3d((8, 8, 8))
        # Spatial positional embedding 추가
        self.pos_embedding = nn.Parameter(torch.zeros(1, 1, 8, 8, 8))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        
        # Classifier 추가
        self.fc = nn.Sequential(
            nn.Linear(feature_vector_size, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        # out = self.adaptive_pool(out)  # 결과: (B, 128, 8, 8, 8)
        # Spatial positional encoding 추가
        out = out + self.pos_embedding
        # Flatten하여 feature vector로 변환
        out = out.view(out.size(0), -1)  # (B, feature_vector_size)
        out = self.fc(out)  # (B, num_classes)
        return out



class ViTwith3Dembedding(nn.Module):
    def __init__(self, num_classes=3):
        super(ViTwith3Dembedding, self).__init__()
        model_name = "andrei-teodor/vit-base-brain-mri"
        config = AutoConfig.from_pretrained(model_name)
        
        vit = AutoModel.from_pretrained(model_name, config=config)

        # 🔥필요한 모듈만 선택적으로 가져오기🔥
        self.cls_token = vit.embeddings.cls_token
        self.position_embeddings = vit.embeddings.position_embeddings
        self.encoder = vit.encoder
        
        del vit  # 나머지 모듈 전부 삭제 (pooler, patch_embeddings 등)

        self.num_classes = num_classes
        self.classifier = nn.Linear(768, num_classes)

    def forward(self, x):
        cls_token = self.cls_token.expand(x.size(0), -1, -1)
        x = x.squeeze()
        input_with_cls = torch.cat([cls_token, x], dim=1)

        input_with_pos = input_with_cls + self.position_embeddings[:, :input_with_cls.size(1), :]

        encoder_output = self.encoder(input_with_pos)
        cls_token_output = encoder_output.last_hidden_state[:, 0]

        logits = self.classifier(cls_token_output)
        return logits

    
# 3D pooling feature to pretrained ViT
class Pretrained2dViT(nn.Module):
    def __init__(self, num_classes=3):
        super(Pretrained2dViT, self).__init__()
        model_name = "andrei-teodor/vit-base-brain-mri"
        self.embedding = nn.Linear(64, 3)
        config = AutoConfig.from_pretrained(model_name)
        self.vit = AutoModel.from_pretrained(model_name, config=config)
        self.num_classes = num_classes
        self.classifier = nn.Linear(768, self.num_classes)
        
    def forward(self, x):
        x = self.embedding(x)
        x = x.squeeze(1)
        x = x.permute(0, 3, 1, 2)
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        
        vit_output = self.vit(x)  # vit_output is a BaseModelOutputWithPooling
        
        # Extract the correct tensor before passing to classifier
        if vit_output.pooler_output is not None:
            x = vit_output.pooler_output  # Recommended for classification
        else:
            x = vit_output.last_hidden_state[:, 0, :]  # Use CLS token if pooler_output is None
        
        pred = self.classifier(x)
        return pred
    
class Custom3DCNN(nn.Module):
    def __init__(self):
        super(Custom3DCNN, self).__init__()
        
        self.conv1 = nn.Conv3d(1, 64, kernel_size=3, stride=1)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu1 = nn.ReLU()
        self.maxpool1 = nn.MaxPool3d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv3d(64, 64, kernel_size=5, stride=1)
        self.bn2 = nn.BatchNorm3d(64)
        self.relu2 = nn.ReLU()
        self.maxpool2 = nn.MaxPool3d(kernel_size=2, stride=3)
        
        self.conv3 = nn.Conv3d(64, 64, kernel_size=7, stride=1)
        self.bn3 = nn.BatchNorm3d(64)
        self.relu3 = nn.ReLU()
        
        self.fc1 = nn.Linear(1728, 864)
        self.dropout1 = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(864, 100)
        self.dropout2 = nn.Dropout(p=0.5)
        self.fc3 = nn.Linear(100, 3)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        out = self.maxpool1(self.relu1(self.bn1(self.conv1(x))))
        out = self.maxpool2(self.relu2(self.bn2(self.conv2(out))))
        out = self.relu3(self.bn3(self.conv3(out)))
        
        out = out.view(-1, 64*3*3*3)
        out = self.dropout1(self.fc1(out))
        out = self.dropout2(self.fc2(out))
        out = self.softmax(self.fc3(out))
        
        return out
    

class ConvNet3D4(nn.Module):
    """Shallow 3D CNN Model with 4 Conv-BN-MaxPool-LeakyReLU-Dropout blocks"""
    def __init__(self, num_classes=2):
        super(ConvNet3D4, self).__init__()
        self.conv1 = nn.Conv3d(1, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.InstanceNorm3d(128)
        self.pool1 = nn.MaxPool3d(3, stride=3)
        
        self.conv2 = nn.Conv3d(128, 192, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.InstanceNorm3d(192)
        self.pool2 = nn.MaxPool3d(3, stride=3)
        
        self.conv3 = nn.Conv3d(192, 256, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.InstanceNorm3d(256)
        self.pool3 = nn.MaxPool3d(3, stride=3)
        
        self.conv4 = nn.Conv3d(256, 512, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn4 = nn.InstanceNorm3d(512)
        self.pool4 = nn.MaxPool3d(3, stride=3)
        
        self.fc1 = nn.Linear(512 * 2 * 2 * 2, 512)  # Adjusted for correct flattening
        self.fc2 = nn.Linear(512, num_classes)  # Adjusted for correct flattening
        self.dropout = nn.Dropout3d(0.4)
    
    def forward(self, x):
        x = self.dropout(F.leaky_relu(self.pool1(self.bn1(self.conv1(x))), negative_slope=0.2))
        x = self.dropout(F.leaky_relu(self.pool2(self.bn2(self.conv2(x))), negative_slope=0.2))
        x = self.dropout(F.leaky_relu(self.pool3(self.bn3(self.conv3(x))), negative_slope=0.2))
        x = self.dropout(F.leaky_relu(self.pool4(self.bn4(self.conv4(x))), negative_slope=0.2))
        x = torch.flatten(x, 1)
        x = self.fc2(self.fc1(x))
        return x

class ConvNet3D5(nn.Module):
    """3D CNN Model with (2,2,2) before FC layers"""
    def __init__(self, num_classes=3):
        super(ConvNet3D5, self).__init__()
        self.conv1 = nn.Conv3d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.InstanceNorm3d(64)
        self.pool1 = nn.MaxPool3d(3, stride=3)  # (64 → 32)

        self.conv2 = nn.Conv3d(64, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.InstanceNorm3d(128)
        self.pool2 = nn.MaxPool3d(3, stride=3)  # (32 → 16)

        self.conv3 = nn.Conv3d(128, 192, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.InstanceNorm3d(192)
        self.pool3 = nn.MaxPool3d(3, stride=3)  # (16 → 8)
        
        self.fc1 = nn.Linear(192 * 2 * 2 * 2, 512)  # (256 * 2 * 2 * 2 = 2048)
        self.fc2 = nn.Linear(512, num_classes)
        self.dropout = nn.Dropout3d(0.4)

    def forward(self, x):
        x = self.dropout(F.leaky_relu(self.pool1(self.bn1(self.conv1(x))), negative_slope=0.2))
        x = self.dropout(F.leaky_relu(self.pool2(self.bn2(self.conv2(x))), negative_slope=0.2))
        x = self.dropout(F.leaky_relu(self.pool3(self.bn3(self.conv3(x))), negative_slope=0.2))
        # x = self.dropout(F.leaky_relu(self.pool4(self.bn4(self.conv4(x))), negative_slope=0.2))
        x = torch.flatten(x, 1)  # (2,2,2)에서 Flatten
        x = self.fc2(self.fc1(x))
        return x

class FeatureExtractor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.features = None

        # Hook을 설정하여 fc1의 출력을 저장
        def hook_fn(module, input, output):
            self.features = output.clone().detach()

        self.model.fc1.register_forward_hook(hook_fn)

    def forward(self, x):
        _ = self.model(x)  # 모델을 실행하면 fc1 feature가 hook에 저장됨
        return self.features  # fc1 feature 반환

from torch.autograd import Function

class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None

def grad_reverse(x, lambd=1.0):
    return GradientReversalFunction.apply(x, lambd)

class ConvNet3D5_DANN(nn.Module):
    """3D CNN Model with Domain-Adversarial Training"""
    def __init__(self, num_classes=3, num_domains=8):
        super(ConvNet3D5_DANN, self).__init__()
        
        # Feature Extractor (기존 ConvNet3D5)
        self.conv1 = nn.Conv3d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.InstanceNorm3d(64)
        self.pool1 = nn.MaxPool3d(3, stride=3)

        self.conv2 = nn.Conv3d(64, 128, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.InstanceNorm3d(128)
        self.pool2 = nn.MaxPool3d(3, stride=3)

        self.conv3 = nn.Conv3d(128, 192, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.InstanceNorm3d(192)
        self.pool3 = nn.MaxPool3d(3, stride=3)

        self.dropout = nn.Dropout3d(0.4)
        self.feature_dim = 192 * 2 * 2 * 2  # Flatten 할 때의 feature 크기
        
        # Classifier (기존 FC layer)
        self.fc1 = nn.Linear(self.feature_dim, 512)
        self.fc2 = nn.Linear(512, num_classes)

        # Domain Classifier 추가
        self.domain_classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Linear(512, num_domains)  # 두 개의 도메인 (e.g., subject A, subject B)
        )

    def forward(self, x, lambd=1.0):
        # Feature Extractor 부분
        x = self.dropout(F.leaky_relu(self.pool1(self.bn1(self.conv1(x))), negative_slope=0.2))
        x = self.dropout(F.leaky_relu(self.pool2(self.bn2(self.conv2(x))), negative_slope=0.2))
        x = self.dropout(F.leaky_relu(self.pool3(self.bn3(self.conv3(x))), negative_slope=0.2))
        
        x = torch.flatten(x, 1)  # Flatten
        
        # Classification 예측
        class_output = self.fc2(self.fc1(x))

        # Domain Classifier 예측 (GRL 적용)
        # domain_input = grad_reverse(x, lambd)
        domain_output = self.domain_classifier(x)

        return class_output, domain_output

class DivNet3D(nn.Module):
    def __init__(self, in_channels=1, num_classes=3, dropout_prob=0.5):
        super(DivNet3D, self).__init__()
        
        # Convolutional Layers (Diverging filter sizes and strides)
        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=3, stride=1, padding=1)  # 64x64x64
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=1)                           # 63x63x63

        self.conv2 = nn.Conv3d(64, 64, kernel_size=5, stride=2, padding=2)           # 32x32x32
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)                           # 16x16x16

        self.conv3 = nn.Conv3d(64, 64, kernel_size=7, stride=2, padding=3)           # 8x8x8
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)                           # 4x4x4

        self.conv4 = nn.Conv3d(64, 64, kernel_size=9, stride=2, padding=4)           # 2x2x2
        self.pool4 = nn.MaxPool3d(kernel_size=2, stride=2)                           # 1x1x1

        # Fully Connected Layers
        self.fc1 = nn.Linear(64 * 1 * 1 * 1, 256)
        self.dropout1 = nn.Dropout(p=dropout_prob)
        self.fc2 = nn.Linear(256, 100)
        self.dropout2 = nn.Dropout(p=dropout_prob)
        self.fc3 = nn.Linear(100, num_classes)

        # BatchNorm for conv layers
        self.bn1 = nn.BatchNorm3d(64)
        self.bn2 = nn.BatchNorm3d(64)
        self.bn3 = nn.BatchNorm3d(64)
        self.bn4 = nn.BatchNorm3d(64)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool4(x)
        
        x = x.view(x.size(0), -1)  # Flatten
        x = self.dropout1(F.relu(self.fc1(x)))
        x = self.dropout2(F.relu(self.fc2(x)))
        x = self.fc3(x)
        return x
    
class Scratch2dViT(nn.Module):
    def __init__(self, num_classes=3):
        super(Scratch2dViT, self).__init__()
        self.embedding = nn.Linear(64, 3)
        self.num_classes = num_classes
        
        # ViT from scratch: no pretrained weights
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=False)
        
        # Replace the head with custom classifier
        self.vit.head = nn.Linear(self.vit.head.in_features, self.num_classes)

    def forward(self, x):
        x = self.embedding(x)  # [B, T, 64] → [B, T, 3]
        x = x.squeeze(1)       # [B, 1, 3] → [B, 3] if T=1
        x = x.permute(0, 3, 1, 2)  # [B, H, W, C] → [B, C, H, W]
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)

        pred = self.vit(x)  # Directly outputs [B, num_classes]
        return pred