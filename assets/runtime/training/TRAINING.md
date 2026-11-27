# 本地标注与继续训练

从仓库根目录运行以下命令。使用 Python 3.11，先安装仓库 `requirements.txt`；训练只需要 NumPy、Pillow 和 OpenCV，不需要 GPU、账号或云端上传。

## 首次标注

```powershell
python training/cli.py prepare "D:\photos" "D:\leaf-work\dataset"
python training/server.py --dataset "D:\leaf-work\dataset" --port 8766 --open
```

`prepare` 默认只选照片文件夹根目录的图片；需要子目录时明确加 `--recursive`，最长工作边默认 2048（可用 `--max-side`）。它创建工作副本，原始照片不变。输出数据集已有时会保留标注，不自动追加新照片。照片读取失败会在清单 `errors` 中记录。

本地网页会先生成病斑、疑似反光与少量正常组织候选。候选未采用时不进入训练。逐图采用候选，修正错漏，对照原图核对正常负样本，然后勾选“已核对”并保存。标签可以重叠：病斑中间的白色坏死组织仍是病斑，不能因其发白就删为反光；确认正常的白色绒毛应标为非病斑，无法看清时保持未知。同一物理叶片的连拍填写相同“叶片组”，不同实验中的组名应能区分。

网页只监听 `127.0.0.1`。若 8766 被占用，会尝试后续端口，打开日志显示的实际地址。按 Ctrl+C 停止本地服务；已保存的工作图和标注仍在数据集目录内。

`病斑与反光训练标注.html` 是无需 Python 即可打开的手工标注/离线 JSON 工程查看备用页，不包含任何原用户图片或预标注，也不能独立运行训练。新图片自动预标注请使用上面的本地服务，避免手工逐个描画。

## 恢复已有工程

```powershell
python training/cli.py import-project "D:\backup\叶片标注工程.zip" "D:\leaf-work\restored"
python training/server.py --dataset "D:\leaf-work\restored" --open
```

支持本工具在线导出的 ZIP（`dataset/dataset.json`）和离线 HTML 导出的 `leaf-annotation-project-v1` JSON。目标必须是新目录；原工程不变。ZIP 恢复会生成缺失的缩略图。导入不自动确认任何样本，保留原来的人工核对状态、两通道掩膜及辅助预标注来源。格式、图像身份或尺寸不匹配时会拒绝；失败时可能留下不完整的新目录，请换一个新目录重试。

在线网页的“打开工程”按钮支持离线 JSON。ZIP 请用上述导入命令后重新启动服务。在线模式直接点击“添加照片”会切换为单独的离线工程，不会把图片追加到服务器数据集。

## 检查并训练

```powershell
python training/cli.py inspect "D:\leaf-work\dataset"
python training/cli.py train "D:\leaf-work\dataset" "D:\leaf-work\models"
```

不必标完所有照片。只有 `reviewed=true`、身份尺寸校验通过且至少一头存在已知像素的照片参与；全未知或未核对照片会列为跳过。每个待训练头还需要正、负两类人工标签。原始预标注、一键去紫或未涂背景不会自动变成训练真值。

训练是本地 CPU 随机森林像素分类基线，分别学习 `lesion`（病斑）和 `glare`（反光）两个二元头。每个头的 PNG 掩膜：0=未知、1=明确否、2=明确是；未知像素不参与该头训练，允许病斑与反光同时为阳性。缺少正负标签的头会跳过。

输出会新建 `models/rtrees_日期_时间_随机码/`，包含模型 XML、特征配置和 `report.json`。可配置 `--seed 42 --trees 80 --max-depth 14 --validation-fraction .2 --samples-per-image 8000 --samples-per-head 200000`。网页“开始训练模型”也调用同一训练器，但其快照与模型保存在数据集旁的 `training_runs/时间/model/rtrees_...`。

验证按物理叶片组隔离；相同原始 SHA256 的组自动归并。同一叶片连拍必须手动同组，程序无法仅凭文件名判断叶片身份。只有一个组或无法保留有效正负标签时只进行试训，报告会明确没有独立验证。报告中的 precision、recall、IoU 和 confusion matrix 仅针对保留组的抽样已知人工像素，不等于整叶病斑面积或枯斑抑制率的精度，也不代表一定优于旧算法。

## 追加新照片后继续训练

先为新照片创建另一个数据集，使用服务自动预标注、修正并保存，然后合并新旧项目：

```powershell
python training/cli.py prepare "D:\new-photos" "D:\leaf-work\new-dataset"
python training/server.py --dataset "D:\leaf-work\new-dataset" --open
# 完成标注并保存后，停止服务或等当前保存完成：
python training/cli.py merge-datasets "D:\leaf-work\merged" "D:\leaf-work\dataset" "D:\leaf-work\new-dataset"
python training/cli.py inspect "D:\leaf-work\merged"
python training/cli.py train "D:\leaf-work\merged" "D:\leaf-work\models"
```

合并只写新目录，旧项目不变，保留未核对状态。同一原图若工作图和标签完全一致会去重；标注内容、核对状态或叶片组冲突会拒绝，请先选择正确版本。训练会从合并后的全部有效标签重新训练一个新版本；该随机森林不做旧 XML 权重的增量微调。

## 使用自己训练的模型

`MODEL` 必须选择具体的 `rtrees_...` 子目录，不是模型总目录。默认要求双头都有 XML；只训练了病斑头时加 `--head lesion`。

```powershell
python training/cli.py predict --model-dir "D:\leaf-work\models\rtrees_..." --folder "D:\test-photos" --out "D:\leaf-work\predictions" --export-efficacy
```

单张可用 `--image "D:\test-photos\leaf.jpg"`。默认只选根目录照片，需要递归时加 `--recursive`。原图不覆盖；输出新建 `预测_时间_随机码/`，每张包含叶片、病斑和反光掩膜、叠加图以及 `prediction.json`，总目录有 `batch_report.json`。推理在最长边 2048 的 EXIF 转正工作图上分块进行，不自动用反光扣掉病斑。

`--export-efficacy` 在每张预测子目录的 `review/` 下生成一个独立的桌面版复核工程（包含 `session.json`、`results.csv` 和原图坐标的标注图），总报告逐张列出 `review_session`。在当前桌面软件点击“打开复核工程”选择其中一个 `session.json`，可继续调整曲线主脉、病斑和反光误检。

这些复核工程使用模型病斑候选，叶片与病斑掩膜按最近邻映射回原始分辨率；放大不会恢复工作图遗漏的细节。默认叶尖朝下时右 CK、左处理，自动方向和主脉仍需复核；必要时单图加 `--swap-ck` 交换。枯斑抑制率仍为 `(CK病斑面积−处理病斑面积)/CK病斑面积×100%`，负值保留，CK 为0时为空。

**现有 1.5 版 EXE 界面与默认识别算法保持不变，没有模型选择按钮。** 新模型需要通过上述明确命令使用。模型反光掩膜保存在预测目录；桌面复核工程中的反光提示仍来自 1.5 内置算法，不会伪装为新模型效果。当前所有模型预测都保持“未人工复核”状态。检查病斑中心、绒毛、叶脉、反光及损伤后再决定采用，不能仅因训练完成就替换既有实验结果。

## 自检

```powershell
python -m unittest discover -s training -p "test_*.py" -q
python training/cli.py --help
python training/cli.py train --help
python training/cli.py predict --help
```

测试均在临时目录构造合成图片与标签，只检查流程、数据身份和公式等，不用于声称真实图片识别准确率。发布仓库不包含个人实验照片、标注工程或此前试训模型。
