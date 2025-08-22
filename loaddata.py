import torch
from torch import nn
from torchvision import transforms,datasets

def load_data(file_path):
#     transform = transforms.Compose([
#         transforms.Resize((512,512)),
#         transforms.ToTensor(),
#         transforms.Normalize((0.8, 0.8, 0.8),(0.8, 0.8, 0.8))
#     ])
    transform = transforms.Compose([
        transforms.RandomResizedCrop(256),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize((0.4788, 0.4547, 0.3919), (0.2245, 0.2203, 0.2187))
    ])
    train_dataset = datasets.ImageFolder(
        root=file_path,
        transform=transform
    )
    print(f"数据集数量为：{len(train_dataset)}")
    return train_dataset