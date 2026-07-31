from torch import nn
from torchvision.models import resnet18

import config


def create_model():
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, config.NUM_CLASSES)
    return model
