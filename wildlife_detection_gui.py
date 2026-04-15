import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QPushButton, QLabel, QFileDialog, QTabWidget, QScrollArea,
    QSlider, QGroupBox, QStatusBar, QSplitter, QFrame
)
from PyQt5.QtGui import QImage, QPixmap, QFont, QPalette, QColor
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QUrl
from PyQt5.QtWebEngineWidgets import QWebEngineView
from ultralytics import YOLO
from pathlib import Path
import datetime
import json

class DetectionThread(QThread):
    """检测线程"""
    update_signal = pyqtSignal(np.ndarray)
    finished_signal = pyqtSignal(object)  # 传递检测结果
    
    def __init__(self, model, source_type, source=None, conf_threshold=0.5):
        super().__init__()
        self.model = model
        self.source_type = source_type
        self.source = source
        self.conf_threshold = conf_threshold
        self.running = True
        self.last_results = None
    
    def run(self):
        cap = None
        try:
            if self.source_type == "image":
                results = self.model.predict(self.source, conf=self.conf_threshold)
                for result in results:
                    if self.running:
                        self.update_signal.emit(result.plot())
                self.last_results = results
            elif self.source_type == "video":
                cap = cv2.VideoCapture(self.source)
                while cap.isOpened() and self.running:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    results = self.model.predict(frame, conf=self.conf_threshold)
                    for result in results:
                        if self.running:
                            self.update_signal.emit(result.plot())
                self.last_results = []
            elif self.source_type == "webcam":
                cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                while cap.isOpened() and self.running:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    results = self.model.predict(frame, conf=self.conf_threshold)
                    for result in results:
                        if self.running:
                            self.update_signal.emit(result.plot())
                            # 保存最后一次检测结果
                            self.last_results = results
        except Exception as e:
            print(f"检测线程错误: {str(e)}")
        finally:
            if cap:
                cap.release()
            self.finished_signal.emit(self.last_results)
    
    def stop(self):
        self.running = False

class WildlifeDetectionGUI(QMainWindow):
    """野生动物检测GUI"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("野生动物检测系统")
        self.setGeometry(100, 100, 1200, 800)
        self.setMinimumSize(1000, 700)
        
        # 置信度阈值
        self.conf_threshold = 0.5
        
        # 历史记录文件
        self.history_file = "history.json"
        self.init_history()
        
        # 创建主布局
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)
        
        # 创建标题栏
        self.create_title_bar()
        
        # 创建标签页
        self.tab_widget = QTabWidget()
        self.main_layout.addWidget(self.tab_widget)
        
        # 创建图像检测标签页
        self.image_tab = QWidget()
        self.create_image_tab()
        self.tab_widget.addTab(self.image_tab, "图像检测")
        
        # 创建视频检测标签页
        self.video_tab = QWidget()
        self.create_video_tab()
        self.tab_widget.addTab(self.video_tab, "视频检测")
        
        # 创建摄像头检测标签页
        self.webcam_tab = QWidget()
        self.create_webcam_tab()
        self.tab_widget.addTab(self.webcam_tab, "摄像头检测")
        
        # 创建历史记录标签页
        self.history_tab = QWidget()
        self.create_history_tab()
        self.tab_widget.addTab(self.history_tab, "历史记录")
        
        # 创建统计分析标签页
        self.stats_tab = QWidget()
        self.create_stats_tab()
        self.tab_widget.addTab(self.stats_tab, "统计分析")
        
        # 创建状态栏
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")
        
        # 检测线程
        self.detection_thread = None
        
        # 存储当前文件路径和检测结果
        self.current_image = None
        self.current_video = None
        self.image_detection_result = None
        self.video_detection_result = None
        
        # 下载处理标记
        self.is_processing_download = False
        
        # 应用样式
        self.apply_styles()
        
        # 加载模型
        self.model = self.load_model("yolov8x")
    
    def load_model(self, model_type):
        """加载YOLO模型"""
        # 检查当前目录
        current_dir = Path.cwd()
        print(f"当前目录: {current_dir}")
        
        # 检查模型文件是否存在（model目录）
        best_model_path = current_dir / "model" / "best.pt"
        print(f"检查模型文件: {best_model_path}")
        print(f"模型文件是否存在: {best_model_path.exists()}")
        
        # 使用训练好的模型best.pt
        if best_model_path.exists():
            model_path = best_model_path
            print("使用训练好的模型: model/best.pt")
            self.status_bar.showMessage("正在加载训练好的模型...")
        else:
            # 检查根目录
            root_model_path = current_dir / "best.pt"
            if root_model_path.exists():
                model_path = root_model_path
                print("使用训练好的模型: best.pt")
                self.status_bar.showMessage("正在加载训练好的模型...")
            else:
                model_path = current_dir / f"{model_type}.pt"
                print(f"使用默认模型: {model_type}.pt")
                self.status_bar.showMessage("模型文件不存在，正在使用默认模型...")
        
        # 加载模型
        model = YOLO(str(model_path))
        print(f"模型加载成功: {model_path}")
        print(f"模型类别: {model.names}")
        self.status_bar.showMessage("模型加载完成")
        return model
    
    def init_history(self):
        """初始化历史记录"""
        if not Path(self.history_file).exists():
            with open(self.history_file, "w") as f:
                json.dump([], f)
    
    def create_title_bar(self):
        """创建标题栏"""
        title_frame = QFrame()
        title_frame.setFrameShape(QFrame.NoFrame)
        title_layout = QHBoxLayout(title_frame)
        title_layout.setContentsMargins(20, 10, 20, 10)
        
        title_label = QLabel("野生动物检测系统")
        title_label.setFont(QFont("Segoe UI", 18, QFont.Bold))
        title_label.setStyleSheet("color: #2c3e50;")
        title_layout.addWidget(title_label)
        
        # 添加置信度设置
        conf_group = QGroupBox("置信度阈值")
        conf_group.setStyleSheet("QGroupBox { border: none; }")
        conf_layout = QHBoxLayout(conf_group)
        conf_layout.setContentsMargins(0, 0, 0, 0)
        
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(10, 90)
        self.conf_slider.setValue(int(self.conf_threshold * 100))
        self.conf_slider.setFixedWidth(150)
        self.conf_slider.valueChanged.connect(self.update_conf_threshold)
        
        self.conf_label = QLabel(f"{self.conf_threshold:.1f}")
        self.conf_label.setMinimumWidth(40)
        self.conf_label.setAlignment(Qt.AlignCenter)
        
        conf_layout.addWidget(self.conf_slider)
        conf_layout.addWidget(self.conf_label)
        
        title_layout.addWidget(conf_group, alignment=Qt.AlignRight)
        
        self.main_layout.addWidget(title_frame)
    
    def update_conf_threshold(self, value):
        """更新置信度阈值"""
        self.conf_threshold = value / 100.0
        self.conf_label.setText(f"{self.conf_threshold:.1f}")
    
    def create_image_tab(self):
        """创建图像检测标签页"""
        layout = QVBoxLayout(self.image_tab)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # 控制区
        control_layout = QHBoxLayout()
        control_layout.setSpacing(10)
        
        self.image_button = QPushButton("选择图像")
        self.image_button.clicked.connect(self.select_image)
        
        self.detect_image_button = QPushButton("开始检测")
        self.detect_image_button.clicked.connect(self.detect_image)
        self.detect_image_button.setEnabled(False)
        
        # 下载按钮
        self.download_image_button = QPushButton("下载结果")
        self.download_image_button.clicked.connect(self.download_image_result)
        self.download_image_button.setEnabled(False)
        
        control_layout.addWidget(self.image_button)
        control_layout.addWidget(self.detect_image_button)
        control_layout.addWidget(self.download_image_button)
        control_layout.addStretch()
        
        # 预览区
        preview_frame = QFrame()
        preview_frame.setFrameShape(QFrame.StyledPanel)
        preview_frame.setStyleSheet("QFrame { border: 1px solid #e0e0e0; border-radius: 8px; background-color: #f8f9fa; }")
        
        preview_layout = QVBoxLayout(preview_frame)
        
        # 分割器
        splitter = QSplitter(Qt.Horizontal)
        
        # 原始图像
        original_frame = QFrame()
        original_layout = QVBoxLayout(original_frame)
        
        original_label = QLabel("原始图像")
        original_label.setFont(QFont("Segoe UI", 12, QFont.Medium))
        original_label.setStyleSheet("color: #495057;")
        original_layout.addWidget(original_label)
        
        self.image_preview = QLabel()
        self.image_preview.setAlignment(Qt.AlignCenter)
        self.image_preview.setMinimumHeight(400)
        self.image_preview.setStyleSheet("background-color: #ffffff; border: 1px solid #e0e0e0; border-radius: 4px;")
        original_layout.addWidget(self.image_preview)
        
        # 结果图像
        result_frame = QFrame()
        result_layout = QVBoxLayout(result_frame)
        
        result_label = QLabel("检测结果")
        result_label.setFont(QFont("Segoe UI", 12, QFont.Medium))
        result_label.setStyleSheet("color: #495057;")
        result_layout.addWidget(result_label)
        
        self.image_result = QLabel()
        self.image_result.setAlignment(Qt.AlignCenter)
        self.image_result.setMinimumHeight(400)
        self.image_result.setStyleSheet("background-color: #ffffff; border: 1px solid #e0e0e0; border-radius: 4px;")
        result_layout.addWidget(self.image_result)
        
        splitter.addWidget(original_frame)
        splitter.addWidget(result_frame)
        splitter.setSizes([600, 600])
        
        preview_layout.addWidget(splitter)
        
        layout.addLayout(control_layout)
        layout.addWidget(preview_frame, 1)
        
        # 存储当前图像路径
        self.current_image = None
    
    def select_image(self):
        """选择图像"""
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(
            self, "选择图像", "", "图像文件 (*.jpg *.jpeg *.png *.bmp)"
        )
        if file_path:
            self.current_image = file_path
            self.show_image_preview(file_path)
            self.detect_image_button.setEnabled(True)
            self.status_bar.showMessage(f"已选择图像: {Path(file_path).name}")
    
    def show_image_preview(self, file_path):
        """显示图像预览"""
        image = cv2.imread(file_path)
        if image is not None:
            # 调整图像大小以适应预览区域
            height, width = image.shape[:2]
            max_size = 500
            if width > max_size or height > max_size:
                scale = min(max_size / width, max_size / height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                image = cv2.resize(image, (new_width, new_height))
            
            # 转换为Qt图像
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)
            
            self.image_preview.setPixmap(pixmap)
    
    def detect_image(self):
        """检测图像"""
        if self.current_image:
            self.status_bar.showMessage("正在检测...")
            
            # 运行检测
            results = self.model.predict(self.current_image, conf=self.conf_threshold)
            
            # 显示结果
            for result in results:
                annotated_image = result.plot()
                self.show_detection_result(annotated_image)
                # 存储检测结果
                self.image_detection_result = annotated_image
            
            # 更新历史记录
            self.update_history("image", self.current_image, results)
            
            # 启用下载按钮
            self.download_image_button.setEnabled(True)
            
            self.status_bar.showMessage("检测完成")
    
    def show_detection_result(self, image):
        """显示检测结果"""
        # 调整图像大小以适应结果区域
        height, width = image.shape[:2]
        max_size = 500
        if width > max_size or height > max_size:
            scale = min(max_size / width, max_size / height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height))
        
        # 转换为Qt图像
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        
        self.image_result.setPixmap(pixmap)
    
    def download_image_result(self):
        """下载图像检测结果"""
        if self.image_detection_result is not None:
            file_dialog = QFileDialog()
            file_path, _ = file_dialog.getSaveFileName(
                self, "保存检测结果", f"detection_result_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg", "JPEG文件 (*.jpg)"
            )
            if file_path:
                # 保存图像
                cv2.imwrite(file_path, self.image_detection_result)
                self.status_bar.showMessage(f"检测结果已保存到: {file_path}")
    
    def create_video_tab(self):
        """创建视频检测标签页"""
        layout = QVBoxLayout(self.video_tab)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # 控制区
        control_layout = QHBoxLayout()
        control_layout.setSpacing(10)
        
        self.video_button = QPushButton("选择视频")
        self.video_button.clicked.connect(self.select_video)
        
        self.play_video_button = QPushButton("播放并检测")
        self.play_video_button.clicked.connect(self.play_video)
        self.play_video_button.setEnabled(False)
        
        self.stop_video_button = QPushButton("停止")
        self.stop_video_button.clicked.connect(self.stop_video)
        self.stop_video_button.setEnabled(False)
        
        # 下载按钮
        self.download_video_button = QPushButton("下载结果")
        self.download_video_button.clicked.connect(self.download_video_result)
        self.download_video_button.setEnabled(False)
        
        control_layout.addWidget(self.video_button)
        control_layout.addWidget(self.play_video_button)
        control_layout.addWidget(self.stop_video_button)
        control_layout.addWidget(self.download_video_button)
        control_layout.addStretch()
        
        # 预览区
        preview_frame = QFrame()
        preview_frame.setFrameShape(QFrame.StyledPanel)
        preview_frame.setStyleSheet("QFrame { border: 1px solid #e0e0e0; border-radius: 8px; background-color: #f8f9fa; }")
        
        preview_layout = QVBoxLayout(preview_frame)
        
        video_label = QLabel("视频检测")
        video_label.setFont(QFont("Segoe UI", 12, QFont.Medium))
        video_label.setStyleSheet("color: #495057;")
        preview_layout.addWidget(video_label)
        
        self.video_preview = QLabel()
        self.video_preview.setAlignment(Qt.AlignCenter)
        self.video_preview.setMinimumHeight(500)
        self.video_preview.setStyleSheet("background-color: #ffffff; border: 1px solid #e0e0e0; border-radius: 4px;")
        
        preview_layout.addWidget(self.video_preview)
        
        layout.addLayout(control_layout)
        layout.addWidget(preview_frame, 1)
        
        # 存储当前视频路径
        self.current_video = None
    
    def select_video(self):
        """选择视频"""
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(
            self, "选择视频", "", "视频文件 (*.mp4 *.avi *.mov *.wmv)"
        )
        if file_path:
            self.current_video = file_path
            self.play_video_button.setEnabled(True)
            self.status_bar.showMessage(f"已选择视频: {Path(file_path).name}")
    
    def play_video(self):
        """播放并检测视频"""
        if self.current_video:
            self.status_bar.showMessage("正在检测视频...")
            self.play_video_button.setEnabled(False)
            self.stop_video_button.setEnabled(True)
            self.download_video_button.setEnabled(False)
            
            # 创建并启动检测线程
            self.detection_thread = DetectionThread(self.model, "video", self.current_video, self.conf_threshold)
            self.detection_thread.update_signal.connect(self.update_video_preview)
            self.detection_thread.finished_signal.connect(self.video_detection_finished)
            self.detection_thread.start()
    
    def stop_video(self):
        """停止视频检测"""
        if self.detection_thread:
            self.detection_thread.stop()
            self.detection_thread.wait()
            self.status_bar.showMessage("视频检测已停止")
            self.play_video_button.setEnabled(True)
            self.stop_video_button.setEnabled(False)
            # 清除检测线程引用
            self.detection_thread = None
    
    def update_video_preview(self, frame):
        """更新视频预览"""
        # 如果正在处理下载或检测线程不存在/已停止，不更新预览
        if self.is_processing_download or not self.detection_thread or not self.detection_thread.isRunning():
            return
            
        # 调整帧大小以适应预览区域
        height, width = frame.shape[:2]
        max_height = 500
        if height > max_height:
            scale = max_height / height
            new_width = int(width * scale)
            new_height = int(height * scale)
            frame = cv2.resize(frame, (new_width, new_height))
        
        # 转换为Qt图像
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        
        self.video_preview.setPixmap(pixmap)
    
    def video_detection_finished(self, results):
        """视频检测完成"""
        self.status_bar.showMessage("视频检测完成")
        self.play_video_button.setEnabled(True)
        self.stop_video_button.setEnabled(False)
        
        # 启用下载按钮
        self.download_video_button.setEnabled(True)
        
        # 更新历史记录
        if self.current_video:
            self.update_history("video", self.current_video, results)
    
    def download_video_result(self):
        """下载视频检测结果"""
        if self.current_video:
            file_dialog = QFileDialog()
            file_path, _ = file_dialog.getSaveFileName(
                self, "保存检测结果", f"detection_result_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4", "MP4文件 (*.mp4)"
            )
            if file_path:
                # 检查是否有正在进行的视频检测
                if self.detection_thread and self.detection_thread.isRunning():
                    self.status_bar.showMessage("请先停止视频检测再下载结果")
                    return
                
                self.status_bar.showMessage("正在处理视频...")
                
                # 在后台线程中处理视频
                import threading
                # 标记正在处理下载
                self.is_processing_download = True
                threading.Thread(target=self._process_video_download, args=(file_path,), daemon=True).start()
    
    def _process_video_download(self, file_path):
        """处理视频下载（在后台线程中）"""
        cap = None
        out = None
        try:
            # 打开原始视频
            cap = cv2.VideoCapture(self.current_video)
            if not cap.isOpened():
                raise Exception("无法打开视频文件")
            
            # 获取视频属性
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # 创建视频写入器
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(file_path, fourcc, fps, (width, height))
            
            if not out.isOpened():
                raise Exception("无法创建输出视频文件")
            
            # 处理视频帧
            frame_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 进行检测
                results = self.model.predict(frame, conf=self.conf_threshold)
                for result in results:
                    annotated_frame = result.plot()
                    out.write(annotated_frame)
                
                frame_count += 1
                # 每100帧更新一次状态
                if frame_count % 100 == 0:
                    self.status_bar.showMessage(f"正在处理视频... 已处理 {frame_count} 帧")
            
            # 清除下载标记
            self.is_processing_download = False
            
            # 使用Qt信号在主线程中更新状态
            from PyQt5.QtCore import QTimer
            QTimer.singleShot(100, lambda: self.status_bar.showMessage(f"视频检测结果已保存到: {file_path}"))
        except Exception as e:
            print(f"视频处理失败: {str(e)}")
            # 清除下载标记
            self.is_processing_download = False
            # 使用Qt信号在主线程中更新状态
            from PyQt5.QtCore import QTimer
            QTimer.singleShot(100, lambda: self.status_bar.showMessage(f"视频处理失败: {str(e)}"))
        finally:
            if cap:
                cap.release()
            if out:
                out.release()
    
    def create_webcam_tab(self):
        """创建摄像头检测标签页"""
        layout = QVBoxLayout(self.webcam_tab)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # 控制区
        control_layout = QHBoxLayout()
        control_layout.setSpacing(10)
        
        self.start_webcam_button = QPushButton("启动摄像头")
        self.start_webcam_button.clicked.connect(self.start_webcam)
        
        self.stop_webcam_button = QPushButton("停止摄像头")
        self.stop_webcam_button.clicked.connect(self.stop_webcam)
        self.stop_webcam_button.setEnabled(False)
        
        control_layout.addWidget(self.start_webcam_button)
        control_layout.addWidget(self.stop_webcam_button)
        control_layout.addStretch()
        
        # 预览区
        preview_frame = QFrame()
        preview_frame.setFrameShape(QFrame.StyledPanel)
        preview_frame.setStyleSheet("QFrame { border: 1px solid #e0e0e0; border-radius: 8px; background-color: #f8f9fa; }")
        
        preview_layout = QVBoxLayout(preview_frame)
        
        webcam_label = QLabel("摄像头检测")
        webcam_label.setFont(QFont("Segoe UI", 12, QFont.Medium))
        webcam_label.setStyleSheet("color: #495057;")
        preview_layout.addWidget(webcam_label)
        
        self.webcam_preview = QLabel()
        self.webcam_preview.setAlignment(Qt.AlignCenter)
        self.webcam_preview.setMinimumHeight(500)
        self.webcam_preview.setStyleSheet("background-color: #ffffff; border: 1px solid #e0e0e0; border-radius: 4px;")
        
        preview_layout.addWidget(self.webcam_preview)
        
        layout.addLayout(control_layout)
        layout.addWidget(preview_frame, 1)
    
    def start_webcam(self):
        """启动摄像头"""
        self.status_bar.showMessage("正在启动摄像头...")
        self.start_webcam_button.setEnabled(False)
        self.stop_webcam_button.setEnabled(True)
        
        # 创建并启动检测线程
        self.detection_thread = DetectionThread(self.model, "webcam", conf_threshold=self.conf_threshold)
        self.detection_thread.update_signal.connect(self.update_webcam_preview)
        self.detection_thread.finished_signal.connect(self.webcam_detection_finished)
        self.detection_thread.start()
    
    def stop_webcam(self):
        """停止摄像头"""
        if self.detection_thread:
            self.detection_thread.stop()
            self.detection_thread.wait()
            self.status_bar.showMessage("摄像头检测已停止")
            self.start_webcam_button.setEnabled(True)
            self.stop_webcam_button.setEnabled(False)
            # 清除检测线程引用
            self.detection_thread = None
    
    def update_webcam_preview(self, frame):
        """更新摄像头预览"""
        # 如果检测线程不存在/已停止，不更新预览
        if not self.detection_thread or not self.detection_thread.isRunning():
            return
            
        # 调整帧大小以适应预览区域
        height, width = frame.shape[:2]
        max_height = 500
        if height > max_height:
            scale = max_height / height
            new_width = int(width * scale)
            new_height = int(height * scale)
            frame = cv2.resize(frame, (new_width, new_height))
        
        # 转换为Qt图像
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        
        self.webcam_preview.setPixmap(pixmap)
    
    def webcam_detection_finished(self, results):
        """摄像头检测完成"""
        self.status_bar.showMessage("摄像头检测已停止")
        self.start_webcam_button.setEnabled(True)
        self.stop_webcam_button.setEnabled(False)
        
        # 更新历史记录
        if results:
            self.update_history("webcam", "摄像头", results)
    
    def create_stats_tab(self):
        """创建统计分析标签页"""
        layout = QVBoxLayout(self.stats_tab)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # 创建WebEngineView来显示HTML内容
        self.web_view = QWebEngineView()
        
        # 生成HTML内容
        html_content = self.generate_stats_html()
        
        # 加载HTML内容
        self.web_view.setHtml(html_content)
        
        # 添加刷新按钮
        refresh_button = QPushButton("刷新统计")
        refresh_button.clicked.connect(self.refresh_stats)
        
        # 添加到布局
        layout.addWidget(refresh_button)
        layout.addWidget(self.web_view)
    
    def generate_stats_html(self):
        """生成统计分析的HTML内容"""
        # 加载历史记录数据
        try:
            with open(self.history_file, "r") as f:
                history = json.load(f)
        except Exception:
            history = []
        
        # 统计数据
        total_detections = len(history)
        animal_counts = {}
        
        for entry in history:
            prediction = entry.get("prediction", {})
            animal = prediction.get("animal", "未知")
            if animal != "未知":
                if animal in animal_counts:
                    animal_counts[animal] += 1
                else:
                    animal_counts[animal] = 1
        
        # 生成动物计数的HTML
        animal_counts_html = ""
        for animal, count in animal_counts.items():
            animal_counts_html += f"<li>{animal}: {count}次</li>"
        
        # 生成HTML
        html = f"""
        <!DOCTYPE html>
        <html lang="zh-CN">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>野生动物检测统计分析</title>
            <style>
                * {{
                    margin: 0;
                    padding: 0;
                    box-sizing: border-box;
                }}
                
                body {{
                    font-family: 'Segoe UI', Arial, sans-serif;
                    background-color: #f5f5f5;
                    color: #2c3e50;
                    line-height: 1.6;
                }}
                
                .container {{
                    max-width: 1000px;
                    margin: 20px auto;
                    padding: 20px;
                    background-color: #ffffff;
                    border-radius: 8px;
                    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
                }}
                
                h1 {{
                    color: #3498db;
                    margin-bottom: 20px;
                    text-align: center;
                }}
                
                h2 {{
                    color: #2c3e50;
                    margin: 20px 0 10px 0;
                    border-bottom: 2px solid #3498db;
                    padding-bottom: 5px;
                }}
                
                .stats-card {{
                    background-color: #f8f9fa;
                    padding: 20px;
                    border-radius: 6px;
                    margin: 10px 0;
                    border-left: 4px solid #3498db;
                }}
                
                .stats-grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 15px;
                    margin: 20px 0;
                }}
                
                .stat-item {{
                    background-color: #e3f2fd;
                    padding: 15px;
                    border-radius: 6px;
                    text-align: center;
                    transition: transform 0.3s ease;
                }}
                
                .stat-item:hover {{
                    transform: translateY(-5px);
                    box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
                }}
                
                .stat-value {{
                    font-size: 24px;
                    font-weight: bold;
                    color: #3498db;
                }}
                
                .stat-label {{
                    font-size: 14px;
                    color: #666;
                    margin-top: 5px;
                }}
                
                ul {{
                    list-style: none;
                    margin: 10px 0;
                }}
                
                li {{
                    padding: 8px 0;
                    border-bottom: 1px solid #e0e0e0;
                }}
                
                li:hover {{
                    background-color: #f0f0f0;
                    padding-left: 10px;
                }}
                
                .chart-container {{
                    margin: 20px 0;
                    padding: 20px;
                    background-color: #f8f9fa;
                    border-radius: 6px;
                }}
                
                .pie-chart {{
                    width: 300px;
                    height: 300px;
                    margin: 0 auto;
                }}
                
                @media (max-width: 768px) {{
                    .stats-grid {{
                        grid-template-columns: 1fr;
                    }}
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>野生动物检测统计分析</h1>
                
                <div class="stats-grid">
                    <div class="stat-item">
                        <div class="stat-value">{total_detections}</div>
                        <div class="stat-label">总检测次数</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">{len(animal_counts)}</div>
                        <div class="stat-label">检测动物种类</div>
                    </div>
                </div>
                
                <h2>动物检测分布</h2>
                <div class="stats-card">
                    <ul>
                        {animal_counts_html}
                    </ul>
                </div>
                
                <h2>系统信息</h2>
                <div class="stats-card">
                    <p><strong>模型版本：</strong>YOLOv8x</p>
                    <p><strong>检测模式：</strong>图像、视频、摄像头</p>
                    <p><strong>更新时间：</strong>{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        return html
    
    def refresh_stats(self):
        """刷新统计分析页面"""
        html_content = self.generate_stats_html()
        self.web_view.setHtml(html_content)
        self.status_bar.showMessage("统计分析已刷新")
    
    def create_history_tab(self):
        """创建历史记录标签页"""
        layout = QVBoxLayout(self.history_tab)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # 标题和刷新按钮
        header_layout = QHBoxLayout()
        history_label = QLabel("检测历史")
        history_label.setFont(QFont("Segoe UI", 12, QFont.Medium))
        history_label.setStyleSheet("color: #495057;")
        
        self.refresh_history_button = QPushButton("刷新")
        self.refresh_history_button.clicked.connect(self.load_history)
        self.refresh_history_button.setStyleSheet("QPushButton { padding: 5px 15px; font-size: 12px; }")
        
        header_layout.addWidget(history_label)
        header_layout.addStretch()
        header_layout.addWidget(self.refresh_history_button)
        
        layout.addLayout(header_layout)
        
        self.history_list = QScrollArea()
        self.history_content = QWidget()
        self.history_content_layout = QVBoxLayout(self.history_content)
        self.history_content_layout.setContentsMargins(0, 0, 0, 0)
        self.history_content_layout.setSpacing(10)
        
        self.history_list.setWidget(self.history_content)
        self.history_list.setWidgetResizable(True)
        self.history_list.setStyleSheet("QScrollArea { border: 1px solid #e0e0e0; border-radius: 8px; }")
        
        layout.addWidget(self.history_list, 1)
        
        # 加载历史记录
        self.load_history()
    
    def load_history(self):
        """加载历史记录"""
        # 清空现有内容
        for i in reversed(range(self.history_content_layout.count())):
            widget = self.history_content_layout.itemAt(i).widget()
            if widget:
                widget.deleteLater()
        
        # 加载历史记录
        try:
            with open(self.history_file, "r") as f:
                history = json.load(f)
            
            if not history:
                empty_label = QLabel("暂无历史记录")
                empty_label.setAlignment(Qt.AlignCenter)
                empty_label.setStyleSheet("color: #666; font-style: italic; padding: 50px;")
                self.history_content_layout.addWidget(empty_label)
            else:
                # 倒序显示，最新的在前面
                for entry in reversed(history):
                    history_item = QFrame()
                    history_item.setFrameShape(QFrame.StyledPanel)
                    history_item.setStyleSheet("QFrame { border: 1px solid #e0e0e0; border-radius: 6px; background-color: #ffffff; padding: 10px; }")
                    
                    history_item_layout = QVBoxLayout(history_item)
                    history_item_layout.setContentsMargins(10, 10, 10, 10)
                    
                    timestamp = entry.get("timestamp", "未知时间")
                    file_name = entry.get("filename", "未知文件")
                    entry_type = entry.get("type", "未知类型")
                    prediction = entry.get("prediction", {})
                    
                    header_label = QLabel(f"{timestamp} - {file_name} ({entry_type})")
                    header_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
                    header_label.setStyleSheet("color: #2c3e50;")
                    
                    if entry_type == "image":
                        if "animals" in prediction:
                            animals = prediction["animals"]
                            count = prediction.get("count", len(animals))
                            animal_list = ", ".join([f"{a['animal']}({a['confidence']}%)" for a in animals])
                            result_label = QLabel(f"检测到 {count} 种动物: {animal_list}")
                        else:
                            result_label = QLabel(f"状态: {prediction.get('status', '未知')}")
                    elif entry_type == "video":
                        status = prediction.get("status", "未知")
                        result_label = QLabel(f"状态: {status}")
                    elif entry_type == "webcam":
                        if "animals" in prediction:
                            animals = prediction["animals"]
                            count = prediction.get("count", len(animals))
                            animal_list = ", ".join([f"{a['animal']}({a['confidence']:.2f})" for a in animals])
                            result_label = QLabel(f"检测到 {count} 种动物: {animal_list}")
                        else:
                            result_label = QLabel(f"状态: {prediction.get('status', '未知')}")
                    else:
                        result_label = QLabel("未知结果")
                    
                    result_label.setFont(QFont("Segoe UI", 9))
                    result_label.setStyleSheet("color: #495057;")
                    result_label.setWordWrap(True)
                    
                    history_item_layout.addWidget(header_label)
                    history_item_layout.addWidget(result_label)
                    self.history_content_layout.addWidget(history_item)
        except Exception as e:
            error_label = QLabel(f"加载历史记录失败: {str(e)}")
            error_label.setStyleSheet("color: #e74c3c; padding: 20px;")
            self.history_content_layout.addWidget(error_label)
    
    def update_history(self, entry_type, file_path, results):
        """更新历史记录"""
        try:
            # 读取现有历史
            if Path(self.history_file).exists():
                with open(self.history_file, "r") as f:
                    history = json.load(f)
            else:
                history = []
            
            # 创建新条目
            new_entry = {
                "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "filename": Path(file_path).name,
                "type": entry_type,
                "prediction": {}
            }
            
            # 根据类型添加预测结果
            if entry_type == "image":
                detected_animals = []
                for result in results:
                    boxes = result.boxes
                    if boxes:
                        for box in boxes:
                            class_id = int(box.cls[0])
                            confidence = float(box.conf[0])
                            label = self.model.names[class_id]
                            detected_animals.append({
                                "animal": label,
                                "confidence": round(confidence * 100, 1)
                            })
                
                if detected_animals:
                    new_entry["prediction"] = {
                        "animals": detected_animals,
                        "count": len(detected_animals)
                    }
                else:
                    new_entry["prediction"] = {
                        "status": "未检测到动物"
                    }
            elif entry_type == "video":
                new_entry["prediction"] = {"status": "视频处理完成"}
            elif entry_type == "webcam":
                detected_animals = []
                if results:
                    for result in results:
                        boxes = result.boxes
                        if boxes:
                            for box in boxes:
                                class_id = int(box.cls[0])
                                confidence = float(box.conf[0])
                                label = self.model.names[class_id]
                                detected_animals.append({
                                    "animal": label,
                                    "confidence": confidence
                                })
                
                if detected_animals:
                    new_entry["prediction"] = {
                        "animals": detected_animals,
                        "count": len(detected_animals)
                    }
                else:
                    new_entry["prediction"] = {
                        "status": "未检测到动物"
                    }
            
            # 添加到历史记录
            history.append(new_entry)
            
            # 保存历史记录
            with open(self.history_file, "w") as f:
                json.dump(history, f, indent=2)
            
            # 如果当前在历史记录标签页，刷新显示
            if self.tab_widget.currentWidget() == self.history_tab:
                self.load_history()
        except Exception as e:
            print(f"更新历史记录失败: {str(e)}")
    
    def apply_styles(self):
        """应用样式"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f5f5;
            }
            QWidget {
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QTabWidget {
                background-color: #ffffff;
                border: none;
            }
            QTabBar::tab {
                background-color: #f0f0f0;
                color: #495057;
                padding: 12px 24px;
                border: none;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background-color: #ffffff;
                color: #3498db;
                font-weight: 600;
            }
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 6px;
                font-size: 14px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:disabled {
                background-color: #bdc3c7;
                color: #7f8c8d;
            }
            QStatusBar {
                background-color: #ffffff;
                color: #495057;
                border-top: 1px solid #e0e0e0;
            }
            QSlider::groove:horizontal {
                height: 6px;
                background: #e0e0e0;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #3498db;
                width: 16px;
                height: 16px;
                border-radius: 8px;
                margin: -5px 0;
            }
            QSlider::handle:horizontal:hover {
                background: #2980b9;
            }
            QLabel {
                color: #2c3e50;
            }
        """)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # 设置应用样式
    app.setStyle("Fusion")
    
    # 设置颜色主题
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(245, 245, 245))
    palette.setColor(QPalette.WindowText, QColor(44, 62, 80))
    palette.setColor(QPalette.Base, QColor(255, 255, 255))
    palette.setColor(QPalette.AlternateBase, QColor(248, 249, 250))
    palette.setColor(QPalette.ToolTipBase, QColor(255, 255, 255))
    palette.setColor(QPalette.ToolTipText, QColor(44, 62, 80))
    palette.setColor(QPalette.Text, QColor(44, 62, 80))
    palette.setColor(QPalette.Button, QColor(255, 255, 255))
    palette.setColor(QPalette.ButtonText, QColor(44, 62, 80))
    palette.setColor(QPalette.Highlight, QColor(52, 152, 219))
    palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)
    
    window = WildlifeDetectionGUI()
    window.show()
    sys.exit(app.exec_())
