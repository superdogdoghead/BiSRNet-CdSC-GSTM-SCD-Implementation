import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

# SECOND colormap (RGB) -> class id (0..6)
ST_COLORMAP = [
    [255, 255, 255],  # 0 unchanged
    [0, 0, 255],      # 1 water
    [128, 128, 128],  # 2 ground
    [0, 128, 0],      # 3 low veg
    [0, 255, 0],      # 4 tree
    [128, 0, 0],      # 5 building
    [255, 0, 0],      # 6 sports field
]

# lookup table
cm2lbl = np.zeros(256**3, dtype=np.uint8)
for i, (r, g, b) in enumerate(ST_COLORMAP):
    cm2lbl[(r * 256 + g) * 256 + b] = i

def rgb2label(img_rgb: np.ndarray) -> np.ndarray:
    """RGB label -> index (0..6). If already 2D, return directly."""
    if img_rgb.ndim == 2:
        return img_rgb.astype(np.uint8)
    data = img_rgb.astype(np.int32)
    idx = (data[:, :, 0] * 256 + data[:, :, 1]) * 256 + data[:, :, 2]
    return cm2lbl[idx]

class SECOND_Folder_Dataset(Dataset):
    def __init__(self, root, mode="train", size=512):
        super().__init__()
        self.root = root
        self.mode = mode
        self.size = size

        self.im1_dir = os.path.join(root, mode, "im1")
        self.im2_dir = os.path.join(root, mode, "im2")
        self.label1_dir = os.path.join(root, mode, "label1")
        self.label2_dir = os.path.join(root, mode, "label2")

        self.files = sorted([f for f in os.listdir(self.im1_dir) if f.lower().endswith(".png")])
        if len(self.files) == 0:
            raise RuntimeError(f"No png in {self.im1_dir}")
        print(f"[{mode}] Loaded {len(self.files)} images from {self.im1_dir}")

        # IMPORTANT: declare additional_targets for multi-image/multi-mask
        additional_targets = {"image2": "image", "mask2": "mask"}

        if mode == "train":
            self.transform = A.Compose([
                A.Resize(size, size,
                         interpolation=cv2.INTER_LINEAR,
                         mask_interpolation=cv2.INTER_NEAREST),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Normalize(mean=(0.485, 0.456, 0.406),
                            std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ], additional_targets=additional_targets)
        else:
            self.transform = A.Compose([
                A.Resize(size, size,
                         interpolation=cv2.INTER_LINEAR,
                         mask_interpolation=cv2.INTER_NEAREST),
                A.Normalize(mean=(0.485, 0.456, 0.406),
                            std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ], additional_targets=additional_targets)

    def __getitem__(self, idx):
        name = self.files[idx]

        p1 = os.path.join(self.im1_dir, name)
        p2 = os.path.join(self.im2_dir, name)
        pl1 = os.path.join(self.label1_dir, name)
        pl2 = os.path.join(self.label2_dir, name)

        img1 = cv2.imread(p1, cv2.IMREAD_COLOR)
        img2 = cv2.imread(p2, cv2.IMREAD_COLOR)
        lbl1 = cv2.imread(pl1, cv2.IMREAD_COLOR)
        lbl2 = cv2.imread(pl2, cv2.IMREAD_COLOR)

        if img1 is None: raise FileNotFoundError(p1)
        if img2 is None: raise FileNotFoundError(p2)
        if lbl1 is None: raise FileNotFoundError(pl1)
        if lbl2 is None: raise FileNotFoundError(pl2)

        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
        lbl1 = cv2.cvtColor(lbl1, cv2.COLOR_BGR2RGB)
        lbl2 = cv2.cvtColor(lbl2, cv2.COLOR_BGR2RGB)

        lbl1 = rgb2label(lbl1)
        lbl2 = rgb2label(lbl2)

        transformed = self.transform(image=img1, image2=img2, mask=lbl1, mask2=lbl2)

        return {
            "image": transformed["image"],      # [3,H,W] float
            "image2": transformed["image2"],    # [3,H,W] float
            "label1": transformed["mask"].long(),   # [H,W] long
            "label2": transformed["mask2"].long(),  # [H,W] long
            "name": name,
        }import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

# -------------------------------------------------------------------------
# 1. SECOND 数据集颜色定义 (RGB) -> 类别索引 (0..6)
# -------------------------------------------------------------------------
# 0: Unchanged (White)
# 1: Water (Blue)
# 2: Ground (Gray)
# 3: Low Veg (Dark Green)
# 4: Tree (Bright Green)
# 5: Building (Dark Red)
# 6: Sports Field (Red)
ST_COLORMAP = [
    [255, 255, 255],
    [0, 0, 255],
    [128, 128, 128],
    [0, 128, 0],
    [0, 255, 0],
    [128, 0, 0],
    [255, 0, 0],
]

# 预计算颜色查找表，加速 RGB -> Label 转换
cm2lbl = np.zeros(256**3, dtype=np.uint8)
for i, (r, g, b) in enumerate(ST_COLORMAP):
    cm2lbl[(r * 256 + g) * 256 + b] = i

def rgb2label(img_rgb: np.ndarray) -> np.ndarray:
    """
    将 RGB 标签图转换为 0-6 的索引图
    输入: (H, W, 3)
    输出: (H, W)
    """
    if img_rgb.ndim == 2:
        return img_rgb.astype(np.uint8)
    # 转换为 int32 防止计算溢出
    data = img_rgb.astype(np.int32)
    idx = (data[:, :, 0] * 256 + data[:, :, 1]) * 256 + data[:, :, 2]
    return cm2lbl[idx]

# -------------------------------------------------------------------------
# 2. 数据集类定义
# -------------------------------------------------------------------------
class SECOND_Folder_Dataset(Dataset):
    def __init__(self, root, mode="train", size=512):
        super().__init__()
        self.root = root
        self.mode = mode
        self.size = size

        # 定义 7 个类别，train_second.py 需要读取 len(self.CLASSES)
        self.CLASSES = [
            'unchanged', 'water', 'ground', 'low vegetation', 
            'tree', 'building', 'sports field'
        ]

        # 路径拼接
        self.im1_dir = os.path.join(root, mode, "im1")
        self.im2_dir = os.path.join(root, mode, "im2")
        self.label1_dir = os.path.join(root, mode, "label1")
        self.label2_dir = os.path.join(root, mode, "label2")

        # 读取文件列表
        if not os.path.exists(self.im1_dir):
            raise RuntimeError(f"路径不存在: {self.im1_dir}")
            
        self.files = sorted([f for f in os.listdir(self.im1_dir) if f.lower().endswith(".png")])
        if len(self.files) == 0:
            raise RuntimeError(f"在 {self.im1_dir} 中没有找到 png 图片")
            
        print(f"[{mode}] 已加载 {len(self.files)} 张图片 | 路径: {self.im1_dir}")

        # 声明额外的数据增强目标
        additional_targets = {"image2": "image", "mask2": "mask"}

        # 定义数据增强 (Albumentations)
        if mode == "train":
            self.transform = A.Compose([
                A.Resize(size, size, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ], additional_targets=additional_targets)
        else:
            self.transform = A.Compose([
                A.Resize(size, size, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ], additional_targets=additional_targets)

    def __getitem__(self, idx):
        name = self.files[idx]

        # 1. 拼接完整路径
        p1 = os.path.join(self.im1_dir, name)
        p2 = os.path.join(self.im2_dir, name)
        pl1 = os.path.join(self.label1_dir, name)
        pl2 = os.path.join(self.label2_dir, name)

        # 2. 读取图片 (BGR)
        img1 = cv2.imread(p1, cv2.IMREAD_COLOR)
        img2 = cv2.imread(p2, cv2.IMREAD_COLOR)
        lbl1 = cv2.imread(pl1, cv2.IMREAD_COLOR)
        lbl2 = cv2.imread(pl2, cv2.IMREAD_COLOR)

        # 检查是否读取成功
        if img1 is None: raise FileNotFoundError(f"无法读取图片: {p1}")
        if img2 is None: raise FileNotFoundError(f"无法读取图片: {p2}")
        if lbl1 is None: raise FileNotFoundError(f"无法读取标签: {pl1}")
        if lbl2 is None: raise FileNotFoundError(f"无法读取标签: {pl2}")

        # 3. 转为 RGB
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
        lbl1 = cv2.cvtColor(lbl1, cv2.COLOR_BGR2RGB)
        lbl2 = cv2.cvtColor(lbl2, cv2.COLOR_BGR2RGB)

        # 4. 标签 RGB 转 Index (0-6)
        lbl1 = rgb2label(lbl1)
        lbl2 = rgb2label(lbl2)

        # 5. 执行数据增强
        transformed = self.transform(image=img1, image2=img2, mask=lbl1, mask2=lbl2)
        
        img1 = transformed["image"]       # Tensor [3, H, W]
        img2 = transformed["image2"]      # Tensor [3, H, W]
        lbl1 = transformed["mask"].long() # Tensor [H, W], dtype=long
        lbl2 = transformed["mask2"].long()# Tensor [H, W], dtype=long

        # 6. 生成二值变化掩码 mask_bn (0:不变, 1:变化)
        # 逻辑：只要前后语义标签不一致，即视为变化
        mask_bn = (lbl1 != lbl2).float()  # Tensor [H, W], dtype=float32

        # 7. 返回 6 个值，严格对应 train_second.py 的解包顺序
        # (img1, img2, mask1, mask2, mask_bn, id)
        return img1, img2, lbl1, lbl2, mask_bn, name

    def __len__(self):
        return len(self.files)

    def __len__(self):
        return len(self.files)
