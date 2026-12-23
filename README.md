# Industrial QC · 工业产品多模态质检

面向本地教学与实验的 Vue 3 + FastAPI 工作台。可以比较模型版本、检查原始证据、记录人工复核并导出 JSON 或打印报告。包含 PCB 检测、螺丝异常定位、铸件分类、水泵录音分析、尺寸估测与模拟融合。

**源码版不附带数据、权重或用户记录。** 无需训练即可运行尺寸演示。此版本没有用户鉴权，请仅在本机使用，不要直接暴露到公网。模型输出不能作为工业放行依据。

## 本地启动

建议 Python 3.10 或 3.11。在仓库根目录运行以下命令。Windows PowerShell 示例：

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
~~~

Linux 或 macOS 将解释器路径改为 .venv/bin/python。打开 http://127.0.0.1:8765/ 。交互接口文档位于 /docs，健康检查位于 /health，监控指标位于 /metrics。按 Ctrl+C 停止。

另开终端，在同一目录执行：

~~~powershell
.\.venv\Scripts\python.exe demo.py
~~~

脚本生成一幅模拟矩形并调用实际检测接口。预期输出 200 px / 20 mm / REVIEW。刷新历史追溯可看到 DEMO-RECT 记录。也可在尺寸估测页上传 runtime/demo.png，设置每像素 0.1 毫米、目标 20 毫米、公差 0.1 毫米。换算只验证软件计算，不能证明实物精度。

## 配置其他任务

请先阅读各来源的使用条件，按许可自行取得数据和权重。在仓库根目录运行脚本。训练会写入权重和评测文件，请先备份。以下任务彼此独立，新增模型后重启服务。

|任务|数据布局与准备|训练顺序|
|---|---|---|
|D01 PCB|将 [DeepPCB](https://github.com/tangsanli5201/DeepPCB) 的 PCBData 内容放入 raw/pcb_small/，含 trainval.txt、test.txt 和 group 目录。训练默认需要 CUDA 设备 0。|pcb_manifest.py → pcb.py → pcb_long.py|
|D02 螺丝|[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) 的 screw 目录放到 raw/screw/，保留 train/good、test、ground_truth。另需 torchvision Wide ResNet50-2 的 wide_resnet50_2-95faca4d.pth 放在 raw/。|patch.py → patch_multi.py → aligned.py|
|D03 铸件|[Casting](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) 解压到 raw/casting/，图像路径为 casting_data/casting_data/{train,test}/{ok_front,def_front}/*.jpeg。|learn.py → resnet.py|
|D04 声音|[MIMII Pump](https://zenodo.org/records/3384388) 的 6 dB 录音，仅将 id_00 的 normal 和 abnormal 目录放入 raw/pump/pump/id_00/。小样本脚本取编号小于 24 的录音并按整条录音划分。|audio_model.py → robust.py|
|辅助图像描述|将 [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) 的完整本地模型及处理器放入 raw/SmolVLM/。|检测后按需点击辅助图像描述|

模型只从本地加载，请勿使用不可信权重。D02 对齐版的热图在旋转后的坐标系中显示。D04 分数是分段预测的平均值。F 使用 D03 与 D04 模拟配对，不能用来证明同一实物的质量。权重及复核阈值在 policy.json 配置。知识库为 review-guide.md 的教学示例，检索使用 TF-IDF 与任务筛选，描述可能出错。

## 复现与存储

- golden 目录包含生成的测试清单。重跑各模型时保持训练、验证和测试分组一致。生成清单前建议冻结原始目录。
- 数据齐备后用 audit.py 复查文件与指标，assessment.py 复算模拟配对和加噪对照。全部模型可用后启动服务，依次执行 verify.py 和 checks.py。caption_test.py 另需视觉语言模型。测试会写入本地 QA 记录。
- runtime/qc.db 存储记录，runtime/events 保存原始上传与证据。不要提交上述目录、私有样本、评测输出或凭据。
- metrology.py 接受标定目录、棋盘内角点列数、行数、格距毫米。输入至少 10 张 pose*.png 及工作面 plane.png，输出 runtime/calibration.json。更换工位须重新标定。
- Docker Compose 为可选实验配置，默认只绑定本机端口。容器不含训练权重，需自行挂载。实际工位、企业质量系统和生产环境需独立验证。

## 许可

项目原创代码以 [GNU AGPL-3.0-only](LICENSE) 发布。随附 Vue 3.5.13 浏览器构建采用 [MIT](VUE-LICENSE.txt)。Ultralytics 等依赖、外部数据集和权重各自适用其原有许可，本仓库不授予这些外部资源的使用权。

