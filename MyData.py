import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt # Dùng thư viện này để hiển thị ảnh trên Kaggle
from torch.utils.data import Dataset
from torchvision.transforms import transforms

class MyData(Dataset):
    def __init__(self, option, root):
        self.root = root
        # Kaggle input thường là read-only, nên ta chỉ đọc
        if option == "train":
            path = os.path.join(self.root, "train")
        elif option == "test":
            path = os.path.join(self.root, "test")
        elif option == "valid":
            path = os.path.join(self.root, "valid")
        else:
            raise ValueError("Option phải là 'train', 'test', hoặc 'valid'")

        self.categories = ["background", 'anger', 'content', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        
        # Đường dẫn tới ảnh và nhãn
        self.imgs_path = os.path.join(path, "images")
        self.labels_path = os.path.join(path, "labels")
        
        # Kiểm tra xem thư mục có tồn tại không
        if not os.path.exists(self.imgs_path) or not os.path.exists(self.labels_path):
            raise FileNotFoundError(f"Không tìm thấy thư mục: {self.imgs_path} hoặc {self.labels_path}")

        # Sắp xếp để đảm bảo đồng bộ
        imgs_name = sorted(os.listdir(self.imgs_path))
        labels_name = sorted(os.listdir(self.labels_path))

        self.all_imgs_link = []
        self.all_labels_link = []

        # Ghép cặp ảnh và nhãn
        for img_name in imgs_name:
            if img_name.endswith((".jpg", ".png", ".jpeg")):
                label_name = os.path.splitext(img_name)[0] + ".txt"
                if label_name in labels_name:
                    self.all_imgs_link.append(os.path.join(self.imgs_path, img_name))
                    self.all_labels_link.append(os.path.join(self.labels_path, label_name))

        print(f"Dataset {option}: Đã tìm thấy {len(self.all_imgs_link)} ảnh.")

    def __len__(self):
        return len(self.all_labels_link)

    def __getitem__(self, item):
        link_img = self.all_imgs_link[item]
        link_label = self.all_labels_link[item]
        
        # Đọc ảnh
        img = cv2.imread(link_img)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Chuyển sang RGB
        height_org, width_org, _ = img.shape

        boxes = []
        labels = []
        target_size = 416 

        # Đọc file label
        with open(link_label, "r") as fo:
            lines = fo.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5: continue

                # Class ID (Lưu ý: background là 0, nên cảm xúc bắt đầu từ 1)
                class_id = int(parts[0]) + 1 
                
                # Tọa độ YOLO (x_center, y_center, w, h) đã chuẩn hóa (0-1)
                x_center, y_center, w, h = map(float, parts[1:])

                # Chuyển sang tọa độ pixel thực (xmin, ymin, xmax, ymax)
                xmin_org = (x_center - w/2) * width_org
                ymin_org = (y_center - h/2) * height_org
                xmax_org = (x_center + w/2) * width_org
                ymax_org = (y_center + h/2) * height_org

                # Resize tọa độ theo kích thước ảnh target (416x416)
                scale_x = target_size / width_org
                scale_y = target_size / height_org

                xmin = xmin_org * scale_x
                ymin = ymin_org * scale_y
                xmax = xmax_org * scale_x
                ymax = ymax_org * scale_y

                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(class_id)

        # Transform ảnh
        data_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((target_size, target_size)),
            transforms.ToTensor()
        ])
        img_tensor = data_transform(img)

        # Tạo target
        target = {}
        target["boxes"] = torch.as_tensor(boxes, dtype=torch.float32)
        target["labels"] = torch.as_tensor(labels, dtype=torch.int64)
        target["image_id"] = torch.tensor([item])
        
        # Nếu không có box nào (ảnh background), tạo box rỗng để tránh lỗi
        if len(boxes) == 0:
             target["boxes"] = torch.zeros((0, 4), dtype=torch.float32)

        return img_tensor, target

# Hàm hỗ trợ hiển thị ảnh trên Kaggle (Thay thế cv2.imshow)
def show_sample(img_tensor, target):
    # Chuyển từ Tensor về Numpy
    img_np = img_tensor.permute(1, 2, 0).numpy().copy()
    
    # Vẽ Box
    boxes = target["boxes"].numpy()
    labels = target["labels"].numpy()
    
    height, width, _ = img_np.shape
    
    for box, label in zip(boxes, labels):
        xmin, ymin, xmax, ymax = box
        # Vẽ hình chữ nhật (màu đỏ)
        cv2.rectangle(img_np, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (1, 0, 0), 2)
        # Ghi tên class (tùy chọn)
        cv2.putText(img_np, str(label), (int(xmin), int(ymin)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (1, 0, 0), 2)

    plt.figure(figsize=(10, 10))
    plt.imshow(img_np)
    plt.axis('off')
    plt.show()