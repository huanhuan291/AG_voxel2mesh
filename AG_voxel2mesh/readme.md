# AG-Voxel2Mesh: 用于肺结节恶性预测的注意力和门控增强型Voxel2Mesh模型
**毛刺（spiculation）** 与 **分叶（lobulation）** 是肺结节恶性程度的重要影像学指征，已被纳入 Lung-RADS 等临床评分体系。  
由于三维结节形态的复杂性以及人工标注成本高，目前尚缺乏大规模公开数据集支持对毛刺/分叶结构特征的系统性建模。  

本项目基于 **CIRDataset** 与 **Voxel2Mesh**，面向肺结节恶性预测任务，重点解决现有方法在高频病理结构建模能力不足、跨中心泛化性弱的问题。  
我们在编码器中引入 **鲁棒通道注意力（RCA）** 与 **轻量特征门控模块（FGM）**，在几乎不增加计算量的前提下，同时提升诊断性能与结构可解释性，并实现结节三维网格重建、结构分类与恶性预测的一体化训练。  

我们开源了完整的训练、测试代码、预处理流程以及预训练模型，方便研究者复现与对比。

## 数据集
本工作使用的 **CIRDataset** 由 **Nadeem 等人于 MICCAI 2022 提出**，(https://github.com/nadeemlab/CIR)
是目前首个大规模、带专家标注的肺结节可解释影像组学数据集，包含：
- **LIDC-IDRI**：883 例结节，含放射科医师恶性评分（RM）及毛刺/分叶顶点级标注  
- **LUNGx**：73 例病理确诊结节，用于零微调跨中心泛化测试  

该数据集通过半自动化球形参数化方法生成毛刺与分叶标注，并经放射科医师 QA/QC 校验，为本研究的结构建模与恶性预测实验提供了可靠基础。

![示例](./images/samples.png)

*左：输入 CT 图像；中：叠加区域形变图与结构轮廓；右：三维网格模型（红色：毛刺，蓝色：分叶，白色：结节主体）*

## 网络结构
**AG-Voxel2Mesh** 在 **多类 Voxel2Mesh** 框架基础上扩展，整体结构如下：
网络整体遵循Encoder–Decoder架构设计。编码器部分沿用原始CIR模型中基于3×3×3卷积核与最大池化的层级式特征提取方式，并在每一层编码特征上引入RCA和FGM模块。解码器基于Voxel2Mesh框架，以固定拓扑的初始网格作为起始形状，逐层接收来自编码器的多尺度体素特征。每个解码阶段通过特征融合模块（Feature2Vertex）将体素特征映射至顶点特征空间，并通过三层图卷积（GraphConv）进行网格形变预测，实现结节表面的自适应几何重建。在特征判别阶段，本文沿用原始CIR框架中的特征分类器设计，对重建得到的三维网格特征进行结构类别（分叶/毛刺）及恶性风险预测。
![示例](./images/AG-Voxel2Mesh.png)

## 安装
强烈建议在 Python 虚拟环境或 Anaconda 环境中安装依赖。Python 虚拟环境的说明：
```bash
python3 -m venv venv
source venv/bin/activate
(venv) pip install torch==1.11.0 torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu113
(venv) pip install --no-index --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py38_cu113_pyt1110/download.html
(venv) pip install wandb sklearn scikit-image ipython ninja pandas opencv-python tqdm
```
有关pytorch3d安装的详细信息，请点击此 [链接](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md#3-install-wheels-for-linux) 

## 用法

下面将详细介绍如何对模型进行训练和测试

步骤1：更新你的 config.py文件，设置数据集的路径和保存位置，所有可训练/测试的现成数据均可在此获取（还未有链接）。

步骤2：你必须先进行数据预处理。`python data_preprocess.py`

步骤3：现在执行，这将开始训练网络。`python main.py`

步骤4：测试训练好的模型。`python test.py`

## 数据集预处理
[链接](https://github.com/nadeemlab/CIR)有对CIR数据集处理的详细说明。

## 允许预训练模型
AG-Voxel2Mesh模型[链接](还没有)

## 实验结果

### 恶性预测性能

| 数据集 | 模型 | AUC(%) | ACC(%) | SEN(%) | SPE(%) | F1(%) |
|:------:|:----:|:------:|:------:|:------:|:------:|:-----:|
| LIDC-PM | Voxel2Mesh | 79.07 | 75.00 | 68.29 | 83.87 | 75.68 |
| LIDC-PM | **AG-Voxel2Mesh** | **81.04** | **77.78** | **75.61** | **80.65** | **79.49** |
| LUNGx | Voxel2Mesh | 71.32 | 63.01 | 83.33 | 43.24 | 68.97 |
| LUNGx | **AG-Voxel2Mesh** | **75.15** | **65.75** | **88.89** | **43.24** | **71.91** |

### 结构重建性能

| 数据集 | 模型 | Chamfer Weighted Symmetric ↓ | Jaccard Index ↑ |
|:------:|:----:|:---------------------------:|:---------------:|
| LIDC-PM | Voxel2Mesh | 0.012 / 0.011 / 0.013 | 0.534 / 0.516 / 0.469 |
| LIDC-PM | **AG-Voxel2Mesh** | **0.011 / 0.010 / 0.013** | **0.537 / 0.518 / 0.481** |

---

## 致谢
这个代码引用了[Voxel2Mesh](https://github.com/cvlab-epfl/voxel2mesh).和[CIRDataset](https://github.com/nadeemlab/CIR)

## 参考文献
