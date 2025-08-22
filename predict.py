import torch 
from torch import nn
from model import Conv2d_model
from new_model import models
from loaddata import load_data
import os, sys
from PIL import Image
from torchvision import transforms
import sqlite3

def get_data():
    base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    db_path = os.path.join(base_path,'dog.db')
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn

def to_transform():
    transform = transforms.Compose([
        transforms.Resize((512,512)),
        transforms.ToTensor(),
        transforms.Normalize((0.8, 0.8, 0.8), (0.8, 0.8, 0.8))
        # transforms.Normalize((0.4788, 0.4547, 0.3919), (0.7245, 0.4203, 0.6187))
    ])
    # transform = transforms.Compose([
    #     transforms.RandomResizedCrop(256),
    #     transforms.RandomHorizontalFlip(),
    #     transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    #     transforms.RandomRotation(15),
    #     transforms.ToTensor(),
    #     transforms.Normalize((0.4788, 0.4547, 0.3919), (0.2245, 0.2203, 0.2187))
    # ])
    return transform

def model_load():
    model = Conv2d_model()
    state_dict = torch.load('./Test8/best_model.pth')
    if 'module.' in list(state_dict.keys())[0]:
        new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(state_dict)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device=device)
    model.eval()
    return model,device

def predict_folder(folder_path):
    """对文件夹进行推理，输入路径需为文件夹"""
    model,device = model_load()

    transform = to_transform()

    conn = get_data()
    cursor = conn.cursor()

    image_flies = [f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.jpeg', '.png', '.webp'))]
    if not image_flies:
        err = f"{folder_path}中没有图片，或者图片格式不正确。"
        return err
    else:
        predicted_classes = []
        for image_file in image_flies:
            image_path = os.path.join(folder_path, image_file)
            image = Image.open(image_path).convert('RGB')
            image = transform(image).unsqueeze(0).to(device)
        
            with torch.no_grad():
                output = model(image)
                _, predicted = torch.max(output, dim=1)
                predicted_class = predicted.item()
                cursor.execute('SELECT class_name FROM dogs WHERE class_id = ?',(predicted_class,))
                class_name = cursor.fetchone()
                if class_name:
                    class_name = class_name['class_name']
                    text = f"{image_path}的推理结果为{class_name}"
            predicted_classes.append(text)
        cursor.close()
        return predicted_classes

def predict_image(file_path):
    """对单张图片进行推理，输入路径需为单张图片路径"""
    model, device = model_load()

    transform = to_transform()

    conn = get_data()
    cursor = conn.cursor()

    if file_path.endswith(('.jpg', '.jpeg', '.png', '.webp')):
        image = Image.open(file_path).convert('RGB')
        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image)
            _, predicted = torch.max(output, dim=1)
            image_class = predicted.item()
            cursor.execute('SELECT class_name, intoduction FROM dogs WHERE class_id = ?',(image_class,))
            text = cursor.fetchone()
            cursor.close()
            if text:
                text = dict(text)
        return text
    else:
        err = f"{file_path}不是正确的图片格式或者路径"
        return err

if __name__ == '__main__':
    # folder_path = './Test8/val'
    # result = predict_folder(folder_path)
    # print(result)
    file_path = './Test8/yorkshire_terrier_1.jpg'
    result = predict_image(file_path)
    print(result['class_name'],result['intoduction'])

