import tkinter as tk
from tkinter import filedialog
from PIL import Image,ImageTk
import re
from predict import predict_image,predict_folder


file_path = ''
folder_path = ''

def switch_to_file_frame():
    """跳转到页面1"""
    main_frame.pack_forget()
    file_frame.pack(fill='both', expand=True)

def switch_to_folder_frame():
    """跳转到页面2"""
    main_frame.pack_forget()
    folder_frame.pack(fill='both', expand=True)
    
def back_main():
    """返回主界面"""
    file_frame.pack_forget()
    folder_frame.pack_forget()
    main_frame.pack(fill='both', expand=True)

def select_file():
    """选择文件"""
    global file_path
    format_img = r'\.(jpg|jpeg|png|webp)$'
    file_path = filedialog.askopenfilename(title="选择文件", filetypes=[("Image files", "*.jpg *.png *.jpeg *.webp")])
    if file_path:
        if re.search(format_img, file_path, re.IGNORECASE):
            file_label_1.config(text=f"已选择文件{file_path}")
            image = Image.open(file_path)
            image.thumbnail((200,200))
            photo = ImageTk.PhotoImage(image)
            image_label.config(image=photo)
            image_label.image = photo
            return file_path
        else:
            err = f"{file_path}的格式不正确"
            file_label_1.config(text=err)
    else:
        err = "未选择文件"
        file_label_1.config(text=err)

def predict_file(file_path):
    """推理选中文件"""
    result = predict_image(file_path)
    file_text_1.delete(1.0, tk.END)
    file_text_1.insert(tk.END, f"犬类名称：{result['class_name']}\n")
    file_text_1.insert(tk.END, f"犬类介绍：{result['intoduction']}")


def select_folder():
    """选择文件夹"""
    global folder_path
    folder_path = filedialog.askdirectory(title="选择文件夹")
    if folder_path:
        folder_label_1.config(text=f"已选择文件夹{folder_path}")
    else:
        folder_label_1.config(text="未选择文件夹")

def predict_folder_text(folder_path):
    result = predict_folder(folder_path)
    folder_text_1.delete(1.0, tk.END)
    for i in result:
        folder_text_1.insert(tk.END, i+'\n')

root = tk.Tk()
root.title("犬种分类器")
root.geometry("400x300")
root.wm_iconbitmap('./Test8/icon.ico')

#主界面
main_frame = tk.Frame(root)
main_frame.pack(fill='both', expand=True)
start_label = tk.Label(main_frame, text="结果仅供参考，仅学习使用无商业价值")
start_label.pack(pady=20)

file_frame_btn = tk.Button(main_frame, text="推理图片", command=switch_to_file_frame)
file_frame_btn.pack()

folder_frame_btn = tk.Button(main_frame, text="推理文件夹", command=switch_to_folder_frame)
folder_frame_btn.pack()

#文件选择页面
file_frame = tk.Frame(root)
file_label_1 = tk.Label(file_frame, text="请选择文件", fg='blue')
file_label_1.grid(row=0, column=1, pady=10)

image_label = tk.Label(file_frame)
image_label.grid(row=0, column=0, padx=10, pady=10)

file_btn_1 = tk.Button(file_frame, text="选择文件", command=select_file)
file_btn_1.grid(row=1, column=1, pady=10)

file_text_1 = tk.Text(file_frame, width=50, height=10, fg='blue')
file_text_1.grid(row=0, column=2, rowspan=3, padx=10, pady=10)

file_btn_2 = tk.Button(file_frame, text="开始预测", command=lambda:predict_file(file_path))
file_btn_2.grid(row=2, column=1, pady=10)

back_btn = tk.Button(file_frame, text="返回主界面", command=back_main)
back_btn.grid(row=3, column=1, pady=10)

#文件夹选择页面
folder_frame = tk.Frame(root)

folder_label_1 = tk.Label(folder_frame, text="请选择文件夹", fg='blue')
folder_label_1.pack(pady=10)

folder_btn_1 = tk.Button(folder_frame, text="选择文件夹", command=select_folder)
folder_btn_1.pack(pady=10)

folder_text_1 = tk.Text(folder_frame, width=70, height=20, fg='blue')
folder_text_1.pack(pady=10)

folder_btn_2 = tk.Button(folder_frame, text="开始预测", command=lambda:predict_folder_text(folder_path))
folder_btn_2.pack(pady=10)

back_btn = tk.Button(folder_frame, text="返回主界面", command=back_main)
back_btn.pack(pady=10)

root.mainloop()