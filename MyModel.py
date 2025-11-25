import torch
import torch.nn as nn
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

class MyModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # 1. Tải mô hình Pre-trained MobileNetV3 Large
        self.model = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
        
        # 2. Lấy số lượng đặc trưng đầu vào của lớp phân loại hiện tại
        # (Thường là 1024 với MobileNetV3 Large, nhưng lấy động cho chắc chắn)
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        
        # 3. Thay thế đầu ra (Head) bằng FastRCNNPredictor mới
        # num_classes: số lớp cần phân loại (bao gồm cả background)
        self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    def forward(self, images, targets=None):
        # Lưu ý quan trọng:
        # - Khi training: Cần truyền cả images và targets. Hàm trả về Dict chứa các giá trị Loss.
        # - Khi eval/test: Chỉ cần truyền images. Hàm trả về List các dự đoán (boxes, labels, scores).
        return self.model(images, targets)

# --- Test thử Class (Block này để kiểm tra, không chạy khi import) ---
if __name__ == '__main__':
    # Giả lập input: 4 ảnh, kích thước bất kỳ
    images = [torch.rand(3, 320, 320), torch.rand(3, 480, 640)]
    
    # Khởi tạo mô hình với 9 lớp (1 background + 8 cảm xúc)
    my_model_wrapper = MyModel(num_classes=9)
    model = my_model_wrapper.model
    
    # In cấu trúc lớp cuối để kiểm tra
    print("Lớp dự đoán cuối cùng:")
    print(model.roi_heads.box_predictor)
    
    # Kiểm tra output
    print("\nKiểm tra forward (chế độ Eval):")
    my_model_wrapper.eval()
    with torch.no_grad():
        output = my_model_wrapper(images)
        print("Output type:", type(output)) # Phải là list
        print("Số lượng dự đoán:", len(output))