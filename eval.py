import os
import argparse
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from tqdm import tqdm
from skimage import io

# === 引用项目模块 ===
from datasets.change_detection import ChangeDetection_SECOND
from models.GSTM_SCD_BiSCD import GSTMSCD_Bitemporal_samll as Net
from utils.metric import IOUandSek

# === 定义类别和颜色 ===
CLASSES = ['unchanged', 'water', 'ground', 'low vegetation', 'tree', 'building', 'sports field']
ST_COLORMAP = [[255, 255, 255], [0, 0, 255], [128, 128, 128],
               [0, 128, 0], [0, 255, 0], [128, 0, 0], [255, 0, 0]]

def Index2Color(pred):
    colormap = np.asarray(ST_COLORMAP, dtype='uint8')
    x = np.asarray(pred, dtype='int32')
    return colormap[x, :]

def fast_hist(a, b, n):
    """快速计算混淆矩阵直方图"""
    k = (a >= 0) & (a < n)
    return np.bincount(n * a[k].astype(int) + b[k], minlength=n**2).reshape(n, n)

def plot_confusion_matrix(cm, classes, save_path):
    """绘制并保存混淆矩阵热力图"""
    # 归一化混淆矩阵 (按行归一化，显示Recall/Accuracy)
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-10)
    
    plt.figure(figsize=(10, 8))
    sns.set(font_scale=1.2)
    ax = sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', 
                     xticklabels=classes, yticklabels=classes)
    plt.title('Normalized Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def evaluate():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root', type=str, required=True)
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--split', type=str, default='test', choices=['val', 'test'])
    parser.add_argument('--out_dir', type=str, default='TEST_REPORT')
    parser.add_argument('--vis_list', type=str, default=None, help="可视化列表txt")
    args = parser.parse_args()

    # === 1. 目录准备 ===
    metrics_dir = os.path.join(args.out_dir, 'metrics')
    vis_dir = os.path.join(args.out_dir, 'vis10')
    
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    # === 2. 加载数据与模型 ===
    print(f"Loading dataset from {args.dataset_root}...")
    dataset = ChangeDetection_SECOND(root=args.dataset_root, mode=args.split)
    # 打印数据集大小，再次确认是全量测试
    print(f"Total samples in {args.split} set: {len(dataset)}")
    
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    
    print(f"Loading model from {args.ckpt}...")
    model = Net(
        "resnet34", False, len(dataset.CLASSES), False, 6, 0.00005,
        first_channel=96, depths=[2, 2, 13, 2]
    )
    checkpoint = torch.load(args.ckpt, map_location='cpu')
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model = model.cuda().eval()

    # === 3. 准备统计 ===
    metric_tool = IOUandSek(num_classes=len(dataset.CLASSES)) 
    total_hist = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.float32) 
    
    vis_files = []
    if args.vis_list and os.path.exists(args.vis_list):
        with open(args.vis_list, 'r') as f:
            vis_files = [line.strip().split(',')[0].strip() for line in f.readlines()]

    # === 4. 推理循环 ===
    tbar = tqdm(dataloader, desc="Evaluating")
    with torch.no_grad():
        for batch in tbar:
            img1, img2, mask1, mask2, mask_bn, name_list = batch
            img1, img2 = img1.cuda().float(), img2.cuda().float()
            
            out1, out2, out_bn = model(img1, img2)
            
            pred1 = torch.argmax(out1, dim=1).cpu().numpy() + 1
            pred2 = torch.argmax(out2, dim=1).cpu().numpy() + 1
            pred_bn = (out_bn > 0.5).cpu().numpy().astype(np.uint8)
            
            if len(pred_bn.shape) == 4: pred_bn = pred_bn.squeeze(1)
            
            # 过滤
            pred1[pred_bn == 0] = 0
            pred2[pred_bn == 0] = 0
            
            # 累积指标 (全量)
            metric_tool.add_batch(pred1, mask1.numpy())
            metric_tool.add_batch(pred2, mask2.numpy())
            
            # 累积混淆矩阵 (全量)
            total_hist += fast_hist(mask1.numpy().flatten(), pred1.flatten(), len(CLASSES))
            total_hist += fast_hist(mask2.numpy().flatten(), pred2.flatten(), len(CLASSES))

            # 可视化 (仅 vis_list)
            name = name_list[0]
            if vis_files and name in vis_files:
                io.imsave(os.path.join(vis_dir, f"{name}_changeMask.png"), (pred_bn[0]*255).astype(np.uint8))
                io.imsave(os.path.join(vis_dir, f"{name}_label1.png"), Index2Color(mask1.numpy()[0]).astype(np.uint8))
                io.imsave(os.path.join(vis_dir, f"{name}_label2.png"), Index2Color(mask2.numpy()[0]).astype(np.uint8))
                io.imsave(os.path.join(vis_dir, f"{name}_pred1.png"), Index2Color(pred1[0]).astype(np.uint8))
                io.imsave(os.path.join(vis_dir, f"{name}_pred2.png"), Index2Color(pred2[0]).astype(np.uint8))

    # === 5. 计算指标 ===
    # 从工具类获取所有指标 (包含 SC_Precision, SC_Recall)
    change_ratio, score, miou_bin, sek, Fscd, OA, SC_Precision, SC_Recall = metric_tool.evaluate_SECOND()
    
    # 手动计算 IoU
    iu = np.diag(total_hist) / (total_hist.sum(axis=1) + total_hist.sum(axis=0) - np.diag(total_hist) + 1e-10)
    mean_iou_7 = np.nanmean(iu) * 100
    mean_iou_no0 = np.nanmean(iu[1:]) * 100
    
    # === 6. 保存报告文件 (Metrics) ===
    
    # 保存 confusion matrix
    cm_df = pd.DataFrame(total_hist, index=CLASSES, columns=CLASSES)
    cm_df.to_csv(os.path.join(metrics_dir, 'confusion_test.csv'))
    plot_confusion_matrix(total_hist, CLASSES, os.path.join(metrics_dir, 'confusion_test.png'))
    
    # 保存 per-class IoU
    iou_df = pd.DataFrame({'Class': CLASSES, 'IoU': iu * 100})
    iou_df.to_csv(os.path.join(metrics_dir, 'per_class_iou_test.csv'), index=False, float_format='%.2f')
    
    # 保存 summary.txt (已添加 SC_Precision, SC_Recall)
    summary_content = (
        f"split: {args.split}\n"
        f"Fscd: {Fscd * 100:.2f}\n"
        f"mIoU(2-class): {miou_bin * 100:.2f}\n"
        f"Sek: {sek * 100:.4f}\n"
        f"OA: {OA * 100:.2f}\n"
        f"SC_Precision: {SC_Precision * 100:.2f}\n"
        f"SC_Recall: {SC_Recall * 100:.2f}\n"
        f"mean IoU(7-class): {mean_iou_7:.2f}\n"
        f"mean IoU(no0): {mean_iou_no0:.2f}\n"
    )
    
    summary_path = os.path.join(metrics_dir, 'summary_test.txt')
    with open(summary_path, 'w') as f:
        f.write(summary_content)
        
    # 终端打印
    print("\n" + "="*40)
    print(summary_content)
    print(f"Results saved to {args.out_dir}")
    print("="*40)

if __name__ == '__main__':
    evaluate()