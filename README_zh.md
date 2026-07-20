# VibeBeamProfiler

用低成本工业相机充当实验室光束分析仪。浏览器 GUI，实时高斯拟合、D4σ 宽度、
光斑对准、本底扣除。实用工具，非计量设备。

> **注意：** 所有光束指标（D4σ、高斯拟合、FWHM）未经过 ISO 11146 验证或计量
> 校准。这些数值适用于光路对准和相对比较，请勿用于认证测量。

支持相机：海康威视 USB3/GigE (MVS SDK) · Teledyne Photometrics PCIe sCMOS
(PVCAM/PyVCAM)

[English](README.md)

## 环境准备

### Python 环境

本项目使用 **uv** 管理依赖（Python 3.12）：

```
uv sync
```

所有依赖锁定在 `uv.lock` 中，实验室成员可复现安装。
运行：`.venv\Scripts\python live_profiler_web.py`

### 相机 SDK（按需安装）

至少需要安装一种相机 SDK。程序会自动检测已安装的 SDK。

#### 海康威视 (MVS SDK)

在 Windows 上下载安装 [海康机器人 MVS](https://www.hikrobotics.com/cn/machinevision/service/download/?module=0)。
设置环境变量：
```
MVCAM_COMMON_RUNENV=C:\Program Files (x86)\MVS\Development
```
无需额外 Python 包（MVS Python 绑定随 SDK 一起安装）。

#### Teledyne Photometrics (PVCAM)

1. 安装 [PVCAM 驱动](https://www.teledynevisionsolutions.com/products/pvcam-sdk-amp-driver/)
2. PyVCAM 已包含在 `pyproject.toml` 中，`uv sync` 自动安装

PVCAM 运行时 DLL 随驱动一起提供，无需设置环境变量。

## 快速开始

```
# 浏览器 GUI（推荐）— 从顶部相机选择器选取相机
python live_profiler_web.py --camera 1

# 使用合成数据（无需相机）
python live_profiler_web.py --demo

# 使用指定的服务器端口
python live_profiler_web.py --port 8090

# 原生桌面窗口（而非浏览器）
python live_profiler_web.py --native
```

打开终端中打印的 URL（通常为 `http://localhost:8080`）。如果 8080 已被
占用，浏览器模式会自动依次尝试 8081 至 8179。显式指定的 `--port` 会被
严格使用，如果该端口已被占用，程序将直接报告错误。未指定 `--port` 时，
原生模式仍会自动选择空闲端口。

## 光束指标

| 指标 | 方法 |
|------|------|
| **质心 (Centroid)** | 强度分布的质心 |
| **D4σ 宽度** | 二阶矩 (4σ) 光斑宽度 |
| **高斯拟合** | 2D 椭圆高斯，Levenberg-Marquardt 算法——对近高斯光束最为稳健 |
| **1/e² 宽度** | 椭圆高斯长/短轴半宽 |
| **FWHM** | 穿过质心的水平和垂直切片半高宽 |
| **椭圆率** | 短轴 / 长轴比（始终 ≤ 1） |

## 功能说明 (`live_profiler_web.py`)

**顶部栏：** 相机选择器（品牌、序号、序列号）+ 刷新 · 重连 · 连接状态 · 设置开关 · 退出

- **刷新（Refresh）** 会重新扫描所有已安装的相机后端，不会中断正常采集；后端枚举错误与“未发现设备”会分别提示。
- 采集停止或 SDK 连续报错时，程序会在第 0、5、15、30、60 秒重新扫描，并只按序列号/MAC 重连原相机，绝不会静默切换到其他相机。故障判定及每次恢复尝试都会输出到终端。
- 五次失败后保持 **Disconnected** 状态，用户仍可拔插设备后手动刷新和重连。启动时没有相机也不会再被强制切入 Demo 模式。
- 同一相机恢复时会尽量还原曝光、增益、读出模式、像素格式、ROI、本底和对准参考；不兼容的本底或参考会清除并给出警告。

**右侧面板：**

| 区域 | 控制项 |
|------|--------|
| **Results** | 指标下拉 (D4σ / FWHM / 1/e²) + 单位选择。显示质心、长/短轴、旋转角 θ、椭圆率、峰值、总功率、R²（仅高斯拟合）。 |
| **Alignment** | Set Ref 记录当前光束的质心 + 宽度 + 峰值。Delta (Δ) 实时显示与参考的偏差——位置、尺寸、角度——适用于双光束对准和焦点寻找。Overlay 下拉菜单可切换大字显示 ΔXY、ΔSize 或 Δθ。Target X/Y 可放置手动十字准线。 |
| **Camera** | Exp (us) + Auto Exp — 曝光控制，自动曝光至约 90% 动态范围 |
| **Background** | Bg 采集 / Clr 清除本底。Thr（阈值）在本底扣除*之后*将低于阈值的像素归零——抑制残余噪声，提升 D4σ 和质心精度。 |
| **FPS** | 相机 / UI / 绘图帧率 |
| **Profiles / Histogram** | 可折叠的 X/Y 切片轮廓和强度直方图 |

**设置面板**（通过顶部 ⚙ 按钮切换，4 个标签页）：
- **Camera：** 像素格式、读出配置 (sCMOS)、增益、曝光范围、配置保存/加载
- **ROI：** 中心 CX/CY + 宽/高 (px)，对传感器范围进行校验
- **Display：** 色彩映射、最大显示像素
- **Analysis：** 计算复选框 (D4σ、FWHM、高斯拟合)、分析分辨率、像素尺寸、Delta 字体大小

## 使用指南

### 日常光斑测量流程

1. 启动程序：`python live_profiler_web.py --camera 3`（省略 `--camera` 可从顶部栏运行时选择）
2. 点击 **Auto Exp** — 曝光自动收敛至传感器动态范围的约 90%
3. 遮挡激光，点击 Background 区域的 **Bg** 采集本底帧，然后恢复激光。本底扣除即生效
4. 如 D4σ 噪声较大，设置 **Thr**（阈值，位于 Background 控件旁）抑制残余本底噪声——例如 3–5 counts。阈值在本底扣除*之后*将低值像素归零，可提升 D4σ 精度。阈值上限自动适配相机位深（8-bit → 255，12-bit → 4095，16-bit → 65535）
5. 单位默认 µm（根据相机型号自动检测像素尺寸）。通过 Results 旁的下拉菜单切换 px 或 mm
6. 从 Results 面板读取光斑宽度。切换**指标下拉**（D4σ / FWHM / 1/e²）可比较不同宽度度量。在 Settings → Analysis 中启用高斯拟合以查看 1/e² 和 R²

### 利用参考叠加进行光路对准

**Alignment** 区域可记录参考光束，用于对准和调焦：

- **Set Ref：** 对第一个光束可见时，点击 **Set Ref** 记录其位置、尺寸和角度。Ref 信息行显示记录值。
- **位置对准：** 切换到第二个光束——Delta (Δ) 行实时显示位移 (Δx, Δy) 和尺寸差异 (ΔMaj, ΔMin, Δθ)。调整直到所有 delta 趋近于零。
- **焦点寻找：** 在调好焦的光束上 Set Ref，然后调节焦点——观察 ΔMaj/ΔMin 以最小化光斑尺寸。
- **手动目标：** 输入 Target X/Y 坐标放置固定十字准线。
- **Overlay 模式：** 在 Alignment 区使用 overlay 下拉菜单选择图像上的大字内容：ΔXY、ΔSize 或 Δθ。手动目标只定义位置，因此 ΔSize 和 Δθ 会显示 N/A。
- 点击 **Clear** 移除参考。Delta 字体大小可在 **Settings → Analysis** → _Delta font_ 中调整。

### 物理单位测量

- 单位下拉菜单（px / µm / mm）实时转换所有空间结果
- 像素尺寸在 **Settings** → _Pixel size (µm)_ 中设置
- 已知相机型号自动检测（如 MV-CS200-10UM → 2.4 µm）；未知型号默认 px 单位——请在 Settings 中手动设置像素尺寸

## 项目结构

```
beam_profiler/               # 核心库
├── _camera_base.py          # 共享基类、数据结构、工厂函数
├── camera.py                # 导入门面 + 向后兼容重导出
├── camera_hikvision.py      # 海康威视 MVS 后端
├── camera_photometrics.py   # Teledyne PVCAM 后端
├── beam_analysis.py         # 质心、高斯拟合、D4σ、FWHM
└── utils.py                 # 像素格式转换工具
live_profiler_web.py         # NiceGUI 浏览器端光束分析仪（主入口）
```

## 许可证

MIT
