import torch
from torch import nn,optim
from torch.utils.data import DataLoader,random_split
from loaddata import load_data
from model import Conv2d_model
import time
import matplotlib.pyplot as plt
from new_model import models

def train(file_path, epochs):
    dataset = load_data(file_path=file_path)
    train_ratio = 0.8
    train_size = int(len(dataset) * train_ratio)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset,batch_size=32,shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=True)
    
    model = Conv2d_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(),lr=0.005)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    best_acc = 0.0
    losses = []
    val_losses = []
    accuracies = []
    val_accuracies = []

    for epoch in range(epochs):
        start_time = time.time()
        running_loss = 0.0
        correct = 0.0
        total = 0.0
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data,target = data.to(device),target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output,target)
            loss.backward()
            optimizer.step()
            

            running_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100.0 * correct / total
        losses.append(epoch_loss)
        accuracies.append(epoch_acc)

        model.eval()
        val_loss = 0.0
        val_correct = 0.0
        val_total = 0.0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                val_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                val_total += target.size(0)
                val_correct += (predicted == target).sum().item()
        val_epoch_loss = val_loss / len(val_loader)
        val_epoch_acc = 100.0 * val_correct / val_total
        val_losses.append(val_epoch_loss)
        val_accuracies.append(val_epoch_acc)

        end_time = time.time()
        epoch_time = end_time - start_time
        print(f"轮次：{epoch+1}/{epochs},训练集损失：{epoch_loss:.4f},训练集正确率：{epoch_acc:.2f}%,验证集损失：{val_epoch_loss:.4f},验证机正确率：{val_epoch_acc:.2f}%,轮次耗时：{epoch_time:.2f}秒")

        scheduler.step()
        
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            torch.save(model.state_dict(),'/kaggle/working/best_model.pth')
    torch.save(model.state_dict(),'/kaggle/working/last_model.pth')

    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(losses, label='Training Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title('训练集损失率')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(accuracies, label='Training Accuracy')
    plt.plot(val_accuracies, label='Val Accuracy')
    plt.title('训练集正确率')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    file_path = ''
    train(file_path=file_path,epochs=20)
    