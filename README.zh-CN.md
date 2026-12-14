# SEP742 双边界 RC 小车仿真

[English](README.md) · **简体中文**

这套桌面仿真把虚拟相机的画面交给 SEP742 的车道识别和路径规划代码。小车沿两条白色胶带驶过 S 弯，每帧算出的转向和油门都会改变下一帧看到的画面。

[![双边界赛道上的 RC 小车、跟拍视角和带标记的车载相机画面](media/preview.jpg)](media/sep742-demo.mp4)

[观看或下载 17 秒 MP4](media/sep742-demo.mp4)

## 工作流程

1. 虚拟相机把带纹理的地面和两条白色胶带投影成图像。
2. SEP742 裁取感兴趣区域，用 HSV 掩膜、Canny 边缘检测和 Hough 线段检测提取胶带，再按水平带估计左右边界和转向目标。
3. SEP742 规划器把目标转换为转向和油门。仿真使用运动学自行车模型计算小车移动，并加入简化的转向和加速延迟。
4. 视频并排显示 3D 跟拍画面、带标记的车载相机画面和控制输出。

蓝点和橙点是识别出的左右边界，绿点是估算的行驶路线，绿色十字标记用于转向的水平目标。默认策略在看得到左边界时，使用左边界加 180 像素作为参考。受透视影响，即使两条胶带都识别到了，固定偏移也可能让远处的绿点贴近右边界。可以加 `--midpoint` 对比 SEP742 已有的双边界中点策略。

## 本地运行

已在 Apple Silicon macOS 的 Python 3.12 环境验证。把整个 `car_sim/` 文件夹放进 SEP742 仓库，与 `autonomy/` 并列，然后在 SEP742 仓库根目录运行：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r car_sim/requirements.txt
python car_sim/sep742_demo.py
```

视频默认生成在 `car_sim/outputs/sep742-demo.mp4`。运行双边界中点版本：

```bash
python car_sim/sep742_demo.py --midpoint --output car_sim/outputs/midpoint.mp4
```

如果仿真文件与 SEP742 仓库分开放，用 `--project /path/to/SEP742-FinalProject-SelfDrivingCar` 指定仓库位置。仿真直接导入该仓库中的 `autonomy/camera.py`、`autonomy/perception.py` 和 `autonomy/planning.py`。`sep742_demo.py` 负责仿真与录像，`rc_render.py` 绘制车辆和跟拍视角。

## 仿真范围

渲染用 Python、NumPy 和 OpenCV 实现，录像由 ImageIO 生成。场景只提供 RGB 图像，转向延迟、加速延迟和车体尺寸是演示参数。深度避障以及真实舵机、电机和轮胎表现需要单独验证。
