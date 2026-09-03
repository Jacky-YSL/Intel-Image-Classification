from torch import nn
from torchvision import models
import torch

import config


def create_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    #Freeze Backbone
    #for param in model.parameters():
        #param.requires_grad = False

    #Unfreeze Last Layer
    model.fc = nn.Linear(model.fc.in_features, config.NUM_CLASSES)
    return model
