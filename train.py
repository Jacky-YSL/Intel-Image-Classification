import torch
from torch import nn
from src.engine.trainer import train_one_epoch
from src.engine.evaluator import validate
from src.models.resnet import create_model
from src.datasets.dataset import create_dataloader
import config
import os
import pandas as pd

os.makedirs("outputs/logs",exist_ok=True)
os.makedirs("outputs/figures",exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using {device} device")

train_loader,val_loader = create_dataloader()

model = create_model().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(),lr = config.LEARNING_RATE)

best_acc = 0

train_losses = []
train_accs = []
val_losses = []
val_accs = []
epochs = []

for epoch in range(config.NUM_EPOCHS):
    train_loss,train_acc = train_one_epoch(model,train_loader,criterion,optimizer,device)
    val_loss,val_acc = validate(model,val_loader,criterion,device)
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    val_losses.append(val_loss)
    val_accs.append(val_acc)
    epochs.append(epoch+1)
    
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(),"checkpoints/best_model.pth")
        print("Best model saved")

    print(
        f"Epoch {epoch+1}/{config.NUM_EPOCHS}\n"
        f"Train_Loss:{train_loss:.4f}\n"
        f"Train_Acc:{train_acc:.4f}\n"
        f"Val_Loss:{val_loss:.4f}\n"
        f"Val_Acc:{val_acc:.4f}"
        )
        
log = pd.DataFrame({
    "epoch":epochs,
    "train_acc":train_accs,
    "train_loss":train_losses,
    "val_loss":val_losses,
    "val_acc":val_accs
})
log.to_csv("outputs/logs/training_log.csv",index = False)
