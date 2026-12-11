# 双目三维相机

用两台 USB 相机完成双目标定、实时测深和可旋转彩色点云。适合在 Windows 上逐步观察棋盘如何变成可测量的三维数据。

[观看动画介绍](https://zhenggen-deng.github.io/stereo-3d-camera/) · [播放 MP4 视频](https://zhenggen-deng.github.io/stereo-3d-camera/software-intro.mp4)

软件右上角的「软件介绍视频」可以直接播放内置视频。

## 功能

- **实时三维**：查看校正后的彩色图、可点击读取毫米值的深度图和可旋转的彩色点云，支持导出 PLY。
- **标定动画与采样引导**：演示如何移动和倾斜棋盘，提示左右画面中的棋盘宽度和整批采样覆盖。
- **逐对验收**：每对图展示采样角点、单目内参、双目外参和校正验收。点红色结果看数值，点编号看原图。首页显示整轮结论。
- **来源与复用**：保存双目标定和采样来源。下次连接同一对相机时，自动载入上次成功载入的标定文件。
- **毫米误差测试**：支持用已知距离验证 Z 深度。可选用 Gemini 335L 与双目系统分别拍摄同一目标，比较尺寸偏差和深度覆盖。

## 运行

需要 Windows、64 位 Python 3.9–3.12（含 Tk）和两台支持 **1280×720、30 fps、MJPEG** 的 USB 相机。接好相机后，双击 [start.cmd](start.cmd)。脚本在仓库目录创建 Python 虚拟环境并安装依赖。

从终端运行，方便查看报错：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\stereo_workbench.py
```

需要 Gemini 335L 对比时，在同一个环境安装 [奥比中光 Python SDK](https://github.com/orbbec/pyorbbecsdk)：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-gemini.txt
```

## 第一次标定

1. 把两台相机并排固定，保持相对位置和镜头设置。将 **9×6 内角点、20 mm/格** 的棋盘纸贴平在硬板上，确认打印比例。
2. 打开「采样动画」，按提示采不同位置、倾角和距离的棋盘图。建议 15 对，至少 11 对，其中留出一对作检查。
3. 依次点「计算左右内参」和「计算双目 R、t」。通过「分步看图」检查左右角点编号、极线和相机间距。
4. 换一个棋盘姿态，点「验收双目标定」。校正检查要求纵向 RMS ≤ 1 px、P95 ≤ 2 px，且 54 个角点都在左右校正图内。整轮验收还需要覆盖与实物基线核对。
5. 保存标定，切换到「彩色、深度与点云」并启用实时预览。每套支架的标定由使用者现场采集。

标定像素误差用于检查几何关系。要确定绝对测深误差，需要独立量出的参考距离。介绍动画使用示意数据。
