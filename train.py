import torch
from torch import nn
from src.engine.trainer import train_one_epoch
from src.engine.evaluator import validate
from src.models.resnet import create_model
from src.datasets.dataset import create_dataloader
import config
import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("outputs/logs",exist_ok=True)
os.makedirs("outputs/figures",exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using {device} device")

train_loader,val_loader = create_dataloader()

model = create_model().to(device)


trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

total_params = sum(p.numel() for p in model.parameters())

print(f"Trainable parameters: {trainable_params:,}")
print(f"Total parameters: {total_params:,}")


criterion = nn.CrossEntropyLoss(label_smoothing = 0.1)

optimizer = torch.optim.Adam(model.parameters(),lr = config.LEARNING_RATE)

best_acc = 0

model_path = f"checkpoints/lr_{config.EXPERIMENT_NAME}_best.pth"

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
        torch.save(model.state_dict(),model_path)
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
log_path = f"outputs/logs/training_log_lr_{config.EXPERIMENT_NAME}.csv"
log.to_csv(log_path,index = False)

log = pd.read_csv(log_path)
plt.plot(log["epoch"],log["train_loss"],"r",label = "Training Loss")
plt.plot(log["epoch"],log["val_loss"],"b",label = "Validation Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid()
plt.legend()
plt.savefig(
    f"outputs/figures/{config.EXPERIMENT_NAME}_loss.png",
    dpi = 300,
    bbox_inches = "tight"
    )
plt.close()

plt.plot(log["epoch"],log["train_acc"],"r",label = "Training Accuracy")
plt.plot(log["epoch"],log["val_acc"],"b",label = "Validation Accuracy")
plt.title("Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid()
plt.legend()
plt.savefig(
    f"outputs/figures/{config.EXPERIMENT_NAME}_acc.png",
    dpi=300,
    bbox_inches="tight"
     )