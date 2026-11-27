# 心叶烟草半叶枯斑抑制率分析

面向心叶烟草病毒接种半叶对照试验的本地分析 skill，支持病斑面积测量、主脉与反光复核，以及使用自己的照片继续标注、训练和评估模型。

**先自动识别，再人工核对。照片、标注和训练均在本机处理，无需上传图片或提供 API 密钥。**

## 主要功能

- **半叶药效计算**：分开统计 CK 和处理半叶的病斑面积，输出枯斑抑制率。
- **主脉与方向调整**：叶尖朝下显示，支持多点曲线主脉、控制点拖动和方向校正。
- **反光复核**：疑似反光提示、紫色橡皮擦、本图一键去除及撤销；修正逐张保存。
- **标签与叶片照片**：标签 OCR 候选、人工核名和 R 编号，确认名称后可导出裁去标签的叶片副本。
- **自动预标注**：本地标注网页先生成候选，用户修正并保存，不必从零逐个描画病斑。
- **继续训练**：恢复已保存工程，合并新旧标注，训练新的本地模型并检查独立验证报告。
- **结果可复核**：导出 CSV、标注图、掩膜与可再次打开的 `session.json` 工程。

## 指标与分侧规则

```text
枯斑抑制率（%）=（CK 半叶病斑面积 − 处理半叶病斑面积）÷ CK 半叶病斑面积 × 100
```

叶尖朝下时，**右侧为 CK**（仅病毒液），**左侧为处理**（病毒液加药）。面积单位为 px²；CK 病斑面积为零时不计算，处理病斑更多时保留负值。按病斑占比计算的辅助指标不替代上述面积公式。

## 安装与使用 skill

本仓库根目录就是一个完整 skill，入口为 [SKILL.md](SKILL.md)。

1. 使用 **Code → Download ZIP** 下载，或克隆本仓库。
2. 将解压后的文件夹改名为 `tobacco-half-leaf-efficacy`，保留 `SKILL.md`、`scripts/`、`references/`、`agents/`、`assets/` 和 `LICENSE`。
3. 放入客户端的 skills 目录。Codex 使用 `$CODEX_HOME/skills`；未设置时通常为用户目录下的 `.codex/skills`。
4. 准备 Python 3.11；在 skill 文件夹内安装基础依赖：

```powershell
python -m pip install -r assets/runtime/requirements.txt
python scripts/leaf_tool.py --help
```

可以向支持 skill 的助手发起任务：

> 使用 $tobacco-half-leaf-efficacy 分析这个照片文件夹，先生成病斑候选和枯斑抑制率，保留原图，供我逐张复核。

> 使用 $tobacco-half-leaf-efficacy 为新照片生成自动预标注，让我修正；再与旧标注合并，训练新模型并报告验证结果。

也可以直接使用命令：

```powershell
# 分析根目录照片，不递归旧导出文件夹
python scripts/leaf_tool.py analyze --folder "D:\leaf-photos" --output "D:\leaf-work\results"

# 打开源码图形界面
python scripts/leaf_tool.py gui
```

桌面界面需要 Python 的 Tk。可选离线 OCR 的依赖见 `assets/runtime/requirements-ocr.txt`；基础图像分析和训练不需要该可选依赖。

## 用自己的照片继续训练

```powershell
# 建立工作副本，原照片不变
python scripts/leaf_tool.py prepare "D:\leaf-photos" "D:\leaf-work\dataset"

# 打开本地自动预标注与人工核对页面
python scripts/leaf_tool.py serve --dataset "D:\leaf-work\dataset" --port 8766 --open

# 完成人工核对并保存后，检查数据并训练
python scripts/leaf_tool.py inspect "D:\leaf-work\dataset"
python scripts/leaf_tool.py train "D:\leaf-work\dataset" "D:\leaf-work\models"
```

不用把全部照片标完才试训；只使用已核对且包含有效标签的照片，未核对和全未知记录会跳过。同一片叶的连拍应填写同一叶片组，避免训练和验证混用同一叶片。

新照片另建标注集并修正后，可合并新旧标注再训练：

```powershell
python scripts/leaf_tool.py merge-datasets "D:\leaf-work\combined" "D:\leaf-work\old-dataset" "D:\leaf-work\new-dataset"
python scripts/leaf_tool.py train "D:\leaf-work\combined" "D:\leaf-work\models"
```

显式选择具体的新模型目录预测，并导出桌面软件可打开的复核工程：

```powershell
python scripts/leaf_tool.py predict --model-dir "D:\leaf-work\models\rtrees_实际生成的目录" --folder "D:\new-leaves" --out "D:\leaf-work\predictions" --export-efficacy
```

仅有病斑头模型时加 `--head lesion`。每张图片的工程位于预测子目录的 `review/` 下，总目录的 `batch_report.json` 记录具体路径。完整流程见 [标注与训练指南](references/training.md)。

## 标注与模型边界

病斑 `lesion` 与反光 `glare` 是两个独立二元头，各使用 **0=未知、1=否、2=是**，可以重叠。未涂区域不当作健康；反光不自动从病斑中扣除。

**真实枯斑的白色中心仍属于病斑；白色绒毛不是病斑。** 组织被反光遮住、看不清时保持未知，不自动当健康。模型当前为 CPU 随机森林，继续训练是使用新增和修正标注重新拟合新版本，不是深度网络权重微调。训练完成不等于真实叶片识别精度已经通过验证。

当前 Windows 1.5 软件保留颜色候选算法和原有界面，不自动加载新模型。新模型通过上面的显式预测命令使用，病斑候选可导入软件复核；软件内紫色反光提示仍来自其原有算法，模型反光掩膜另存。

## Windows 软件

免安装包由维护者作为 [Releases 附件](https://github.com/gphuang-star/tobacco-half-leaf/releases) 发布；页面为空时表示尚未发布软件附件。

下载 Windows 包后保留完整的 `TobaccoHalfLeafV15` 文件夹及 `_internal`，双击 `TobaccoHalfLeafV15.exe`。GitHub 自动生成的源码 ZIP 不等同于免安装软件包。

## 仓库结构

```text
SKILL.md                 助手使用说明
scripts/leaf_tool.py      统一命令入口
references/              运行环境与标注训练指南
agents/                  skill 显示信息
assets/runtime/src/      桌面界面与面积分析源码
assets/runtime/training/ 标注网页、训练、推理及测试
LICENSE                  MIT 许可
```

## 适用范围与许可

推荐一张照片一片平展叶片、黑背景、均匀照明。叶脉、伤口、绒毛、反光和药害可能混入病斑候选；自动结果须逐张核对，不用于鉴定病斑成因。无标尺时不输出 mm²，照片 R 编号也不自动代表独立生物学重复。

本项目原创代码采用 [MIT License](LICENSE)。第三方组件保留各自许可。用户照片、标注和自行训练的模型不会因使用本工具自动公开。
