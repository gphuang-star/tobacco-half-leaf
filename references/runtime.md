# 运行环境与入口

推荐Windows 10/11、Python 3.11。分析/训练使用numpy、Pillow、opencv-python-headless；GUI还需要Python自带Tk。Linux可使用命令行，桌面GUI需系统Tk和图形环境，Windows OCR不可用。

独立skill包中运行 `python -m pip install -r assets/runtime/requirements.txt`；仓库中运行 `python -m pip install -r requirements.txt`。可在虚拟环境安装。安装后用该环境的Python执行脚本。首次安装依赖需要联网，照片分析、标注和训练在本地完成。

`python scripts/leaf_tool.py --help` 列出入口，后接各命令 `--help`。`gui` 使用Tk打开桌面界面，不使用浏览器。可执行软件为独立的Windows便携包，保留整个TobaccoHalfLeafV15文件夹及_internal，exe没有训练入口。

源码的可选OCR运行 `pip install -r requirements-ocr.txt`（独立skill为assets/runtime/下对应文件）；已有Windows包内含离线OCR。识别候选需人工核名，不根据相似手写字自动合并浓度。

训练模型不是当前exe的默认算法。模型推理工程以显式修正掩膜保存模型候选，重新分析时仍保留这项修正；“清空手工修正”会清除它并恢复当前颜色算法。保留导出的模型结果副本以比较。
