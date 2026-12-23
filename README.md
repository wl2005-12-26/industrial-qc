[README.md](https://github.com/user-attachments/files/36745883/README.md)


# Industrial QC · 工业产品多模态质检

**从一张工件照片或一段水泵录音，追溯到模型证据和人工复核记录。** 在本地工作台切换模型版本，查看检出框、热图或频谱，按检测编号找回原始输入，导出 JSON 或打印报告。

*Industrial visual inspection · Defect detection · Audio anomaly detection · Human review*

[运行演示](#运行演示) · [模型效果](#模型效果) · [技术架构](#技术架构) · [配置数据与权重](#配置数据与权重) · [许可证](LICENSE)

![工序质检总览：六个任务入口，一次 DEMO-RECT 检测等待人工复核](docs/overview.svg)

**运行示例** · 根据本地 Vue 页面与 `demo.py` 实测记录重排的静态快照。合成矩形宽 **200 px**，按 **0.1 mm/px** 换算为 **20 mm**。即使误差为零，系统仍返回 `REVIEW`：软件换算不能代替实物复测。

> 仅供本地教学和实验。源码不含外部数据集、训练权重或用户记录。服务没有用户鉴权，请勿直接暴露到公网；模型结论不能用于工业自动放行。

## 模型效果

![D03 卷积网络在两张合成圆环上的输入与 Grad-CAM 对比，完整环为 OK，右缘缺口环为 NG](docs/grad-cam.webp)

| 同一几何底图 | 异常分数 | 判定 | 证据怎么读 |
| :--- | ---: | :---: | :--- |
| 完整圆环 | 0.0048 | **OK** | 下缘也有局部热区，不能把亮点当成缺陷标注。 |
| 右缘缺口 | 0.8670 | **NG** | 右侧热区靠近缺口，应回到原图核对轮廓。 |

这是**合成样本教学实验**，不是 Casting 数据集或产线基准。用 [D03 的 CNN](learn.py) 在 128 张程序生成的圆环上训练 8 轮，调用 [原推理与 Grad-CAM 实现](engine.py) 处理两张未参与训练的样例。阈值为 0.5，临界分数另走复核规则。分数不是准确率，也不是校准后的缺陷概率。每张热图单独归一化，不能跨图比较颜色强度。

安装依赖后执行 `python docs/synthetic_demo.py` 可[复现实验](docs/synthetic_demo.py)。脚本把临时权重与项目模型隔离，原图和热图写入 `runtime/synthetic-rings/`。不同平台的数值可能略有差异。

| 任务 | 方法 | 工作台里能看到什么 |
| :--- | :--- | :--- |
| D01 · PCB 缺陷 | YOLOv8 | 六类检出框、类别与置信度；无框仍需复核 |
| D02 · 螺丝异常 | Wide ResNet 特征近邻 | 距离热图；对齐版显示旋转后的坐标 |
| D03 · 铸件外观 | CNN / ResNet18 | 原图、异常分数与 Grad-CAM 关注区域 |
| D04 · 水泵声音 | Log-Mel + CNN | 波形、频谱、五段预测及峰值时段，整条分数取均值 |
| M · 尺寸估测 | OpenCV 轮廓 / 平面标定 | 测宽边界、毫米值和误差，必须复测 |
| F · 模拟融合 | D03 + D04 | 两路各占 50%，冲突优先复核；不代表同一实物 |

## 技术架构

```mermaid
flowchart TD
    UI["Vue 3 工作台 · 选样 / 上传 / 查看证据"] --> API["FastAPI · POST /api/inspect"]
    API --> V["视觉 D01–D03<br/>YOLO / 特征近邻 / CNN"]
    API --> A["声音 D04<br/>波形与 Log-Mel"]
    API --> M["测量 M<br/>轮廓或标定测宽"]
    V --> P["engine.py + policy.json<br/>单项判定或 D03 + D04 模拟融合"]
    A --> P
    M --> P
    P --> D["diagnosis.py · 规程检索与报告校验"]
    D --> R["OK / NG / REVIEW · 结果与人工复核"]
    R --> DB[("SQLite · 检测与复核记录")]
    R --> OUT["JSON / 打印报告"]
    API --> FS["runtime/events · 原图、录音和证据图"]
    classDef core fill:#15365c,stroke:#15365c,color:#fff
    classDef decision fill:#e8f5ef,stroke:#268366,color:#0b513d
    class UI,API core
    class P,R decision
```

[前端](ui.js) 通过 [FastAPI](app.py) 读取本地状态。[判定策略](policy.json) 控制分支权重、阈值和复核区间；[诊断模块](diagnosis.py) 按任务检索[教学规程](review-guide.md)。可选的图像描述不参与打分，描述与任务不符时转人工核对。

## 运行演示

建议 Python 3.10 或 3.11。先克隆仓库，进入根目录：

```bash
git clone https://github.com/wl2005-12-26/industrial-qc.git
cd industrial-qc
```

**Windows · PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

**Linux / macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

打开 [工作台](http://127.0.0.1:8765/)。保持服务运行，在同一目录另开终端，Windows 执行 `.\.venv\Scripts\python.exe demo.py`，Linux / macOS 执行 `.venv/bin/python demo.py`。

```text
PASS <inspection_id> 200 px / 20 mm / REVIEW
```

在 **历史追溯 → 刷新 → DEMO-RECT → 查看** 中核对原图和边界。也可以在 **模型验证 → 尺寸估测** 上传 `runtime/demo.png`，填写 `0.1 mm/px`、目标 `20 mm`、公差 `0.1 mm`。该演示不需要模型权重。按 `Ctrl+C` 停止服务。

本机接口：[交互文档](http://127.0.0.1:8765/docs) · [健康检查](http://127.0.0.1:8765/health) · [Prometheus 指标](http://127.0.0.1:8765/metrics)

## 配置数据与权重

各任务独立。先核对资源许可并自行获取数据与可信权重。训练脚本在项目根目录运行，会写入模型和评测结果，请先备份；更换权重后重启服务。

| 任务与来源 | 本地布局 | 脚本顺序 |
| :--- | :--- | :--- |
| D01 · [DeepPCB](https://github.com/tangsanli5201/DeepPCB) | `PCBData` 的内容放入 `raw/pcb_small/`，含 `trainval.txt`、`test.txt` 和 group 目录。训练默认使用 CUDA 设备 0。 | `pcb_manifest.py` → `pcb.py` → `pcb_long.py` |
| D02 · [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) | `raw/screw/` 保留 `train/good`、`test`、`ground_truth`；另需 `raw/wide_resnet50_2-95faca4d.pth`。 | `patch.py` → `patch_multi.py` → `aligned.py` |
| D03 · [Casting](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) | `raw/casting/casting_data/casting_data/{train,test}/{ok_front,def_front}/*.jpeg` | `learn.py` → `resnet.py` |
| D04 · [MIMII Pump](https://zenodo.org/records/3384388) | 6 dB 的 `id_00` 放入 `raw/pump/pump/id_00/{normal,abnormal}/`。取编号小于 24 的录音，按整条录音划分。 | `audio_model.py` → `robust.py` |
| 辅助描述 · [SmolVLM](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) | 完整本地模型和处理器放入 `raw/SmolVLM/`。 | 检测后选择「辅助图像描述」 |

## 复现与存储

- **评测**：固定原始数据和训练、验证、测试分组，保留 `golden/` 清单。数据齐备后运行 `audit.py`，用 `assessment.py` 复算模拟配对与加噪对照。PCB 的框级 mAP 不与分类准确率直接比较。
- **回归检查**：全部模型可用后启动服务，依次运行 `verify.py`、`checks.py`；`caption_test.py` 另需视觉语言模型。测试会写入本地 QA 记录。
- **证据与隐私**：`runtime/qc.db` 存储记录，`runtime/events/` 保存原始上传与证据。不要提交用户记录、私有样本、权重、评测输出或凭据。
- **标定**：`metrology.py` 接受标定目录、棋盘内角点列数、行数和毫米格距。至少提供 10 张 `pose*.png` 及工作面 `plane.png`，输出 `runtime/calibration.json`。换工位后重新标定。
- **容器**：[Docker Compose](compose.yaml) 是可选本地实验配置，默认只绑定本机端口；容器不含训练权重，需自行挂载。实际工位和生产系统须独立验证。

## 许可

原创代码采用 [GNU AGPL-3.0-only](LICENSE)。随附 Vue 3.5.13 浏览器构建采用 [MIT](VUE-LICENSE.txt)。Ultralytics 等依赖、外部数据集与权重各自适用原有许可，本仓库不授予这些外部资源的使用权。
