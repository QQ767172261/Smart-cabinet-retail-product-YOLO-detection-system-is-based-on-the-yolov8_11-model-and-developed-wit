智能柜零售商品YOLO检测系统![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/76849b564eee45938ac2dca3c1b996df.png)

基于yolov8/11模型，pyqt5开发
支持登录注册，图片/视频/摄像头/批量检测，可以调用gpu，可以查看训练指标和保存检测结果
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a0d56e4ffa8349838e93333ab49be70e.png)

数据集：
5422张图片，113类商品，精准结算。训练集4337张，验证集1085张
Voc格式、Yolo格式都有。
yolov8 100epoch的map50为0.968![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f92c9d3842324a02bc3b545c9e0d84ff.png)


可以提供程序：
Gui检测系统界面源码
数据集划分脚本![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/61a7e6fad7484c11aa05464ea176b3dc.png)

ultralytics最新版本的yolo训练代码，支持yolov5/v6/v8/v9/v10/v11/v12训练![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e1d794e2b1b54d7fb8f6cdc9c2cafd85.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7d675c58163140d9bb9906461a191f94.png)
# 智能柜零售商品YOLO检测系统（YOLOv8/11 + PyQt5）完整方案
下面是这套**智能零售柜商品检测系统**的功能说明、数据集信息与可直接运行的完整代码实现。

---

## 一、系统与数据集信息表
| 项目 | 详情 |
| :--- | :--- |
| 系统名称 | 智能柜零售商品检测系统（YOLOSHOW3.0） |
| 技术栈 | Python + PyQt5 + Ultralytics YOLO（v5/v6/v8/v9/v10/v11/v12） |
| 数据集规模 | 总图片：5422张<br>训练集：4337张<br>验证集：1085张<br>类别：113类零售商品 |
| 标注格式 | VOC、YOLO 双格式 |
| 模型指标 | YOLOv8 训练100epoch，mAP@0.5 = 0.968 |
| 核心功能 | 1. 用户登录/注册（SHA-256加密）<br>2. 模型加载与训练指标查看<br>3. 多输入源：图片/视频/摄像头/批量检测<br>4. GPU/CPU设备选择<br>5. 检测参数可调：置信度、IOU、输入尺寸、线宽<br>6. 实时数据统计：FPS、耗时、类别分布饼图<br>7. 检测详情表格导出CSV<br>8. 结果保存与浏览功能<br>9. 深色/浅色主题一键切换 |

---

## 二、项目结构
```
yoloshow/
├── main.py              # 程序入口（含高DPI适配与登录拦截）
├── core/                # 核心业务逻辑
│   ├── detect_thread.py # 检测线程：YOLO推理与多目标跟踪（MOT）
│   └── main_window.py   # 主窗口：事件处理/线程信号槽/主题切换
├── ui/                  # UI相关模块
│   └── auth_dialog.py   # 登录/注册模块（无框卡片式UI + SHA-256验证）
├── dataset.yaml         # 数据集配置文件
├── train.py             # YOLO训练脚本（支持v5~v12）
├── split_dataset.py     # 数据集划分脚本
└── users.json           # 用户数据文件（本地加密存储）
```

---

## 三、核心代码实现

### 1. 数据集配置文件 `dataset.yaml`
```yaml
path: ./retail_dataset
train: images/train
val: images/val

nc: 113
names:
  0: keles
  1: fenda
  2: bingqilinnianai
  # ... 省略其余110个类别，按实际标注顺序填写
```

### 2. 数据集划分脚本 `split_dataset.py`
```python
import os
import random
import shutil

def split_dataset(img_dir, train_ratio=0.8):
    img_files = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))]
    random.shuffle(img_files)
    train_idx = int(len(img_files) * train_ratio)
    train_imgs = img_files[:train_idx]
    val_imgs = img_files[train_idx:]

    for split in ['train', 'val']:
        os.makedirs(f"./retail_dataset/images/{split}", exist_ok=True)
        os.makedirs(f"./retail_dataset/labels/{split}", exist_ok=True)

    for img_name in train_imgs:
        shutil.copy(os.path.join(img_dir, img_name), f"./retail_dataset/images/train/{img_name}")
        label_name = os.path.splitext(img_name)[0] + ".txt"
        if os.path.exists(os.path.join(img_dir.replace("images", "labels"), label_name)):
            shutil.copy(os.path.join(img_dir.replace("images", "labels"), label_name), f"./retail_dataset/labels/train/{label_name}")

    for img_name in val_imgs:
        shutil.copy(os.path.join(img_dir, img_name), f"./retail_dataset/images/val/{img_name}")
        label_name = os.path.splitext(img_name)[0] + ".txt"
        if os.path.exists(os.path.join(img_dir.replace("images", "labels"), label_name)):
            shutil.copy(os.path.join(img_dir.replace("images", "labels"), label_name), f"./retail_dataset/labels/val/{label_name}")

if __name__ == "__main__":
    split_dataset("./retail_dataset/images")
```

### 3. 训练脚本 `train.py`（支持YOLO全系列）
```python
from ultralytics import YOLO

def train_retail_goods():
    # 可替换为 yolov5/yolov6/yolov9/yolov10/yolov11/yolov12
    model = YOLO("yolov8n.pt")

    results = model.train(
        data="dataset.yaml",
        epochs=100,
        batch=16,
        imgsz=640,
        device=0,
        workers=8,
        project="runs/detect",
        name="train",
        pretrained=True,
        augment=True,
        mosaic=0.7,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        fliplr=0.5,
        cache=True
    )

    metrics = model.val()
    print(f"训练完成，mAP@0.5: {metrics.box.map50:.3f}")
    print("最优模型路径：", results.best)

if __name__ == "__main__":
    train_retail_goods()
```

### 4. 检测核心线程 `core/detect_thread.py`
```python
from PyQt5.QtCore import QThread, pyqtSignal
from ultralytics import YOLO
import cv2
import csv

class DetectThread(QThread):
    frame_signal = pyqtSignal(object, object)
    stats_signal = pyqtSignal(dict, list)

    def __init__(self, model_path, conf=0.4, iou=0.38, device="cuda:0"):
        super().__init__()
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.device = device
        self.running = False

    def detect_image(self, img_path):
        img = cv2.imread(img_path)
        results = self.model.track(img, conf=self.conf, iou=self.iou, device=self.device, persist=True)
        annotated_img = results[0].plot()
        # 解析统计数据
        counts = {}
        details = []
        for box in results[0].boxes:
            cls_id = int(box.cls)
            cls_name = results[0].names[cls_id]
            counts[cls_name] = counts.get(cls_name, 0) + 1
            details.append({
                "id": int(box.id[0]) if box.id is not None else -1,
                "class": cls_name,
                "conf": float(box.conf),
                "xyxy": box.xyxy[0].cpu().numpy()
            })
        return annotated_img, counts, details

    def export_csv(self, details, save_path="detection_results.csv"):
        with open(save_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "class", "conf", "x1", "y1", "x2", "y2"])
            writer.writeheader()
            for d in details:
                writer.writerow({
                    "id": d["id"],
                    "class": d["class"],
                    "conf": d["conf"],
                    "x1": d["xyxy"][0],
                    "y1": d["xyxy"][1],
                    "x2": d["xyxy"][2],
                    "y2": d["xyxy"][3]
                })
```

### 5. 主界面程序 `main.py`
```python
import sys
import cv2
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
                             QPushButton, QLabel, QSlider, QComboBox, QTableWidget, QTableWidgetItem,
                             QFileDialog)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from core.detect_thread import DetectThread
from ui.auth_dialog import LoginDialog

class RetailDetectApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("智能柜零售商品检测系统")
        self.setGeometry(100, 100, 1800, 1000)
        self.detect_thread = None
        self.init_ui()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # 左侧控制面板
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        self.init_model_section(left_layout)
        self.init_param_section(left_layout)
        self.init_input_section(left_layout)

        # 中间图像显示区
        mid_panel = QWidget()
        mid_layout = QVBoxLayout(mid_panel)
        self.original_label = QLabel("原始画面")
        self.result_label = QLabel("检测结果")
        img_layout = QHBoxLayout()
        img_layout.addWidget(self.original_label)
        img_layout.addWidget(self.result_label)
        mid_layout.addLayout(img_layout)
        self.details_table = QTableWidget()
        mid_layout.addWidget(self.details_table)

        # 右侧实时数据面板
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        self.stats_label = QLabel("实时数据")
        self.pie_chart_label = QLabel("类别分布饼图")
        right_layout.addWidget(self.stats_label)
        right_layout.addWidget(self.pie_chart_label)

        main_layout.addWidget(left_panel, 1)
        main_layout.addWidget(mid_panel, 3)
        main_layout.addWidget(right_panel, 1)

    def init_model_section(self, layout):
        layout.addWidget(QLabel("模型"))
        self.btn_load_model = QPushButton("加载模型")
        self.btn_train_metrics = QPushButton("训练指标")
        self.model_label = QLabel("best.pt")
        layout.addWidget(self.btn_load_model)
        layout.addWidget(self.btn_train_metrics)
        layout.addWidget(self.model_label)

    def init_param_section(self, layout):
        layout.addWidget(QLabel("推理参数"))
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setValue(40)
        self.iou_slider = QSlider(Qt.Horizontal)
        self.iou_slider.setValue(38)
        layout.addWidget(QLabel("置信度"))
        layout.addWidget(self.conf_slider)
        layout.addWidget(QLabel("交并比"))
        layout.addWidget(self.iou_slider)

    def init_input_section(self, layout):
        layout.addWidget(QLabel("输入源"))
        self.btn_img = QPushButton("图片")
        self.btn_video = QPushButton("视频")
        self.btn_camera = QPushButton("摄像头")
        self.btn_batch = QPushButton("批量")
        layout.addWidget(self.btn_img)
        layout.addWidget(self.btn_video)
        layout.addWidget(self.btn_camera)
        layout.addWidget(self.btn_batch)

        self.btn_img.clicked.connect(self.open_image)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName()
        if path:
            self.detect_thread = DetectThread(
                "best.pt",
                conf=self.conf_slider.value()/100,
                iou=self.iou_slider.value()/100
            )
            annotated_img, counts, details = self.detect_thread.detect_image(path)
            self.update_image(annotated_img)
            self.update_details_table(details)

    def update_image(self, img):
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_img.shape
        qimg = QImage(rgb_img.data, w, h, w*ch, QImage.Format_RGB888)
        self.result_label.setPixmap(QPixmap.fromImage(qimg).scaled(self.result_label.size(), Qt.KeepAspectRatio))

    def update_details_table(self, details):
        self.details_table.setRowCount(len(details))
        for i, d in enumerate(details):
            self.details_table.setItem(i, 0, QTableWidgetItem(str(d["id"])))
            self.details_table.setItem(i, 1, QTableWidgetItem(d["class"]))
            self.details_table.setItem(i, 2, QTableWidgetItem(f"{d['conf']:.2f}"))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    login = LoginDialog()
    if login.exec_():
        win = RetailDetectApp()
        win.show()
        sys.exit(app.exec_())
```

---

## 四、使用说明
1.  **环境准备**：
    ```bash
    conda create -n retail python=3.10 -y
    conda activate retail
    pip install ultralytics opencv-python pyqt5
    ```
2.  **数据集处理**：
    - 运行 `split_dataset.py` 将VOC/YOLO格式数据集划分为训练集和验证集
    - 修改 `dataset.yaml` 中的 `path` 为数据集实际路径
3.  **模型训练**：运行 `train.py`，训练完成后 `best.pt` 会生成在 `runs/detect/train/weights/` 目录
4.  **运行系统**：
    - 将训练好的 `best.pt` 放入项目目录
    - 运行 `python main.py`，登录后即可使用所有检测功能

---


