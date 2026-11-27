"""Local desktop review application for paired tobacco half-leaf images."""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import queue
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import traceback

import cv2
import numpy as np
from PIL import Image, ImageTk

from leaf_analysis import AnalysisSettings, analyze, load_rgb, make_overlay
from export_results import export_batch, load_session
from label_ocr import recognize_label
from label_naming import apply_label
from midrib_editor import drag_points, hit_test, valid_points, sample_curve
from review_dialog import NameReviewDialog
from orientation import tip_down_transform, warp_rgb
from glare_ui import ReflectionSelectionMixin, REFLECTION_TOOLS
from reflection_tools import undo_last_correction
from reflection_tools import erasable_glare_mask


def _optional_mask(result, name):
    """Old projects/results have no reflection masks; treat those as empty."""
    value = getattr(result, name, None)
    return np.zeros_like(result.leaf_mask, dtype=bool) if value is None else np.asarray(value, dtype=bool)


def _paint_target(tool):
    if tool.startswith("反光排除"):
        return "exclusion_override"
    return "lesion_override" if tool.startswith("病斑") else "leaf_override"


def _sample_visible_curve(app, controls):
    mode = (app.current or {}).get("midrib_mode", "polyline")
    # During a drag two handles may briefly overlap; retain a harmless draft
    # preview and let release validation reject that position.
    return sample_curve(controls, mode=mode) if valid_points(controls) else controls


def _midrib_hit(app, controls, event):
    location = (event.x, event.y)
    hit = hit_test([app.to_canvas(p) for p in controls], location)
    if hit is not None and hit[0] == "point":
        return hit
    dense = _sample_visible_curve(app, controls)
    hit = hit_test([app.to_canvas(p) for p in dense], location)
    if hit is None:
        return None
    dense_index = hit[1]
    # The sampler passes through each control point. Locate segment boundaries
    # in the same dense curve used by analysis, rather than a straight chord.
    segment = 0
    previous = 0
    for index in range(1, len(controls) - 1):
        px, py = controls[index]
        boundary = min(range(previous, len(dense)), key=lambda j: (dense[j][0] - px) ** 2 + (dense[j][1] - py) ** 2)
        if dense_index >= boundary:
            segment = index
        previous = boundary
    return "line", segment


def _write_error_log(details):
    try:
        log_dir = Path.home() / "AppData" / "Local" / "TobaccoHalfLeaf"
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / "app.log"
        with path.open("a", encoding="utf-8") as log:
            log.write(details + "\n")
        return path
    except OSError:
        return None


class LeafApp(ReflectionSelectionMixin, tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("烟草半叶病斑药效分析 1.5")
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(1460, screen_w - 80)}x{min(940, screen_h - 100)}")
        self.minsize(min(1100, screen_w - 80), min(740, screen_h - 100))
        self.configure(background="#f1f4f6")
        self.records: list[dict] = []
        self.current: dict | None = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="leaf-analysis")
        self.events = queue.Queue()
        self.active_jobs = 0
        self.exporting = False
        self._loading = False
        self._render_pending = None
        self._last_point = None
        self._painting = False
        self._pan_start = None
        self.draft_midrib: list[list[float]] = []
        self.edit_midrib = None
        self._midrib_drag = None
        self._label_roi_drag = None
        self.reflection_selection = None
        self._reflection_gesture = None
        self._original_compare_view = None
        self._glare_erase_gesture = None
        self.label_number_ledger = {}
        self.zoom = 1.0
        self.pan = [0.0, 0.0]
        self.scale = 1.0
        self.offset = [0.0, 0.0]
        self.view_transform = None
        self.photo = None
        self.status = tk.StringVar(value="导入照片开始分析。自动识别后，请核对主叶脉、CK方向和病斑范围。")
        self.view = tk.StringVar(value="叠加图")
        self.tool = tk.StringVar(value="浏览")
        self.brush_size = tk.IntVar(value=16)
        self.reviewed = tk.BooleanVar(value=False)
        self.selection_status = tk.StringVar(value="未选择区域 · 只修正当前照片")
        self.show_reflection_advanced = tk.BooleanVar(value=False)
        self.sample_id = tk.StringVar()
        self.treatment = tk.StringVar()
        self.label_candidate = tk.StringVar()
        self.auto_label = tk.BooleanVar(value=False)
        self.midrib_mode = tk.StringVar(value="smooth")
        self._name_review_dialog = None
        self.param_vars = {
            "sensitivity": tk.DoubleVar(value=0),
            "min_spot_area": tk.IntVar(value=12),
            "vein_exclusion_px": tk.IntVar(value=4),
            "edge_exclusion_px": tk.IntVar(value=3),
            "glare_sensitivity": tk.IntVar(value=50),
        }
        self._build_style()
        self._build_ui()
        self.sample_id.trace_add("write", self._metadata_changed)
        self.treatment.trace_add("write", self._metadata_changed)
        self.label_candidate.trace_add("write", self._candidate_changed)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.bind("<Escape>", lambda event: self._cancel_tool())
        self.bind("<Return>", lambda event: self.finish_midrib() if self.tool.get() == "主脉" else None)
        self.bind("<KeyPress-space>", self.begin_original_compare)
        self.bind("<KeyRelease-space>", self.end_original_compare)
        self.after(80, self._poll)
        if len(sys.argv) > 1:
            self.after(250, lambda: self.add_paths([p for p in sys.argv[1:] if Path(p).is_file()]))

    def _build_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", font=("Microsoft YaHei UI", 10), background="#f1f4f6", foreground="#243341")
        style.configure("TButton", padding=(10, 7), background="#ffffff", bordercolor="#d7e0e6")
        style.map("TButton", background=[("active", "#e5f0ef"), ("disabled", "#eff1f3")])
        style.configure("Accent.TButton", background="#147d78", foreground="#ffffff", bordercolor="#147d78")
        style.map("Accent.TButton", background=[("active", "#10635f"), ("disabled", "#c6d5d3")])
        style.configure("TLabel", background="#f1f4f6")
        style.configure("Card.TFrame", background="#ffffff")
        style.configure("Card.TLabel", background="#ffffff")
        style.configure("Muted.TLabel", foreground="#607786", background="#ffffff")
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 15, "bold"), foreground="#173b43")
        style.configure("TLabelframe", background="#ffffff", bordercolor="#dce4e9")
        style.configure("TLabelframe.Label", background="#ffffff", font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("TCheckbutton", background="#ffffff")
        style.configure("TRadiobutton", background="#ffffff")
        style.configure("Treeview", background="#ffffff", fieldbackground="#ffffff", rowheight=29)
        style.configure("Treeview.Heading", font=("Microsoft YaHei UI", 9, "bold"))
        style.map("Treeview", background=[("selected", "#d9efec")], foreground=[("selected", "#163f43")])

    def _build_ui(self):
        header = ttk.Frame(self, padding=(18, 13))
        header.pack(fill="x")
        ttk.Label(header, text="烟草半叶病斑药效分析", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="叶尖朝下：左侧处理 · 右侧 CK", foreground="#526b79").pack(side="left", padx=22)
        ttk.Button(header, text="使用说明", command=self.show_help).pack(side="right")
        bar = ttk.Frame(self, padding=(18, 0, 18, 12))
        bar.pack(fill="x")
        ttk.Button(bar, text="＋ 导入照片", style="Accent.TButton", command=self.import_images).pack(side="left")
        ttk.Button(bar, text="导入文件夹", command=self.import_folder).pack(side="left", padx=6)
        ttk.Button(bar, text="打开复核工程", command=self.open_session).pack(side="left")
        ttk.Button(bar, text="识别全部", command=self.analyze_all).pack(side="left", padx=6)
        ttk.Button(bar, text="核对名称 / 导出叶片", style="Accent.TButton", command=self.open_name_review).pack(side="left", padx=(3, 0))
        self.export_button = ttk.Button(bar, text="导出结果与复核工程", style="Accent.TButton", command=self.export)
        self.export_button.pack(side="right")

        content = ttk.Frame(self, padding=(18, 0, 18, 0))
        content.pack(fill="both", expand=True)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)

        left = ttk.Frame(content, style="Card.TFrame", padding=9, width=220)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.grid_propagate(False)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        ttk.Label(left, text="照片批次", style="Card.TLabel", font=("Microsoft YaHei UI", 11, "bold")).grid(row=0, column=0, sticky="w", pady=(0, 8))
        self.tree = ttk.Treeview(left, columns=("state",), show="tree headings", selectmode="browse")
        self.tree.heading("#0", text="原始照片")
        self.tree.heading("state", text="状态")
        self.tree.column("#0", width=120, minwidth=65)
        self.tree.column("state", width=65, minwidth=55, stretch=False)
        self.tree.grid(row=1, column=0, sticky="nsew")
        self.tree.bind("<<TreeviewSelect>>", self._select_event)
        scroll = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        scroll.grid(row=1, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        ttk.Button(left, text="移除选中照片", command=self.remove_current).grid(row=2, column=0, sticky="ew", pady=(9, 0))
        self.batch_label = ttk.Label(left, text="0 张照片", style="Muted.TLabel", wraplength=190)
        self.batch_label.grid(row=3, column=0, sticky="w", pady=(9, 0))

        center = ttk.Frame(content, style="Card.TFrame", padding=10)
        center.grid(row=0, column=1, sticky="nsew")
        center.columnconfigure(0, weight=1)
        center.rowconfigure(2, weight=1)
        views = ttk.Frame(center, style="Card.TFrame")
        views.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        view_options = ttk.Frame(views, style="Card.TFrame")
        view_options.pack(fill="x")
        for label in ("原图", "叠加图", "病斑掩膜", "叶片分区", "反光检查"):
            ttk.Radiobutton(view_options, text=label, variable=self.view, value=label, command=self.on_view_changed).pack(side="left", padx=(0, 10))
        ttk.Button(view_options, text="适应窗口", command=self.fit_view).pack(side="right")
        view_actions = ttk.Frame(views, style="Card.TFrame")
        view_actions.pack(fill="x", pady=(6, 0))
        quick = ttk.LabelFrame(view_actions, text="直接去紫色（仅当前照片）", padding=6)
        quick.pack(fill="x")
        quick.columnconfigure(2, weight=1)
        ttk.Radiobutton(quick, text="橡皮擦紫色", value="反光橡皮擦", variable=self.tool, command=self.set_glare_eraser).grid(row=0, column=0, sticky="w")
        size = ttk.Frame(quick, style="Card.TFrame")
        size.grid(row=0, column=1, padx=5)
        ttk.Label(size, text="半径", style="Card.TLabel").pack(side="left")
        ttk.Spinbox(size, from_=1, to=160, textvariable=self.brush_size, width=4).pack(side="left", padx=(3, 0))
        ttk.Button(quick, text="本图一键去除紫色", style="Accent.TButton", command=self.erase_all_glare).grid(row=0, column=2, sticky="ew", padx=(0, 4))
        ttk.Button(quick, text="撤销", command=self.undo_reflection_or_paint).grid(row=0, column=3, padx=(0, 4))
        direct_original = ttk.Button(quick, text="按住看原图")
        direct_original.grid(row=0, column=4)
        direct_original.bind("<ButtonPress-1>", self.begin_original_compare)
        direct_original.bind("<ButtonRelease-1>", self.end_original_compare)
        direct_original.bind("<Leave>", self.end_original_compare)
        ttk.Label(quick, text="在紫色上直接擦，松开即更新；一键按钮立即处理本图。无需再选区或确认。", style="Muted.TLabel", wraplength=520).grid(row=1, column=0, columnspan=5, sticky="w", pady=(5, 0))
        ttk.Checkbutton(view_actions, text="高级选区工具（可选）", variable=self.show_reflection_advanced, command=self.toggle_reflection_advanced).pack(anchor="w", pady=(4, 0))
        reflection_bar = ttk.LabelFrame(view_actions, text="本张反光修正：先选择，再确认", padding=6)
        self.reflection_advanced_bar = reflection_bar
        for column in range(5):
            reflection_bar.columnconfigure(column, weight=1)
        for column, (label, mode, value) in enumerate((("点选候选", "point", "反光点选"), ("矩形选择", "rectangle", "反光矩形"), ("自由圈选", "lasso", "反光圈选"))):
            ttk.Radiobutton(reflection_bar, text=label, value=value, variable=self.tool, command=lambda m=mode: self.set_reflection_tool(m)).grid(row=0, column=column, sticky="w", pady=(0, 5))
        original_button = ttk.Button(reflection_bar, text="按住看原图")
        original_button.grid(row=0, column=3, sticky="ew", padx=(3, 0), pady=(0, 5))
        original_button.bind("<ButtonPress-1>", self.begin_original_compare)
        original_button.bind("<ButtonRelease-1>", self.end_original_compare)
        original_button.bind("<Leave>", self.end_original_compare)
        ttk.Button(reflection_bar, text="看叠加", command=self.show_overlay_view).grid(row=0, column=4, sticky="ew", padx=(3, 0), pady=(0, 5))
        for column, (label, command) in enumerate((("确认误检", lambda: self.confirm_reflection("false_positive")),
                                                  ("设不可判读", lambda: self.confirm_reflection("unreadable")),
                                                  ("清除所选修正", lambda: self.confirm_reflection("restore")),
                                                  ("撤销", self.undo_reflection_or_paint),
                                                  ("取消选择", self.cancel_reflection_selection))):
            ttk.Button(reflection_bar, text=label, command=command).grid(row=1, column=column, sticky="ew", padx=(0 if column == 0 else 3, 0))
        ttk.Label(reflection_bar, textvariable=self.selection_status, style="Muted.TLabel", wraplength=500).grid(row=2, column=0, columnspan=5, sticky="w", pady=(5, 0))
        ttk.Label(reflection_bar, text="确认误检：看清是健康反光，仅删病斑；不可判读：面积与病斑同时扣除。", style="Muted.TLabel", wraplength=500).grid(row=3, column=0, columnspan=5, sticky="w", pady=(3, 0))
        ttk.Label(center, text="紫色可直接擦除；灰色是已有不可判读区。一键与橡皮擦都只作用本图。", style="Muted.TLabel", wraplength=520).grid(row=1, column=0, sticky="w", pady=(0, 8))
        self.canvas = tk.Canvas(center, background="#101b21", highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=2, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda event: self.request_render())
        self.canvas.bind("<Button-1>", self.canvas_press)
        self.canvas.bind("<B1-Motion>", self.canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.canvas_release)
        self.canvas.bind("<Double-Button-1>", self.canvas_double_click)
        self.canvas.bind("<Button-3>", self.canvas_delete_control)
        self.canvas.bind("<Motion>", self.canvas_motion)
        self.canvas.bind("<MouseWheel>", self.canvas_wheel)
        self.canvas.bind("<ButtonPress-2>", self.pan_start)
        self.canvas.bind("<B2-Motion>", self.pan_move)
        self.canvas.bind("<ButtonRelease-2>", lambda event: setattr(self, "_pan_start", None))
        self.canvas.bind("<Leave>", lambda event: self.canvas.delete("brush-cursor"))
        ttk.Label(center, text="照片统一显示为叶尖朝下；测量坐标保留原图。滚轮缩放，浏览模式拖动平移。", style="Muted.TLabel", wraplength=630).grid(row=3, column=0, sticky="w", pady=(8, 0))

        right_outer = ttk.Frame(content, width=308)
        right_outer.grid(row=0, column=2, sticky="nsew", padx=(10, 0))
        right_outer.grid_propagate(False)
        self.right_canvas = tk.Canvas(right_outer, background="#f1f4f6", highlightthickness=0, width=290)
        self.right_canvas.pack(side="left", fill="both", expand=True)
        right_scroll = ttk.Scrollbar(right_outer, orient="vertical", command=self.right_canvas.yview)
        right_scroll.pack(side="right", fill="y")
        self.right_canvas.configure(yscrollcommand=right_scroll.set)
        right = ttk.Frame(self.right_canvas, style="Card.TFrame", padding=11)
        window = self.right_canvas.create_window(0, 0, anchor="nw", window=right)
        right.bind("<Configure>", lambda event: self.right_canvas.configure(scrollregion=self.right_canvas.bbox("all")))
        self.right_canvas.bind("<Configure>", lambda event: self.right_canvas.itemconfigure(window, width=event.width))
        right.columnconfigure(0, weight=1)

        self.efficacy = ttk.Label(right, text="—", font=("Microsoft YaHei UI", 28, "bold"), foreground="#147d78", style="Card.TLabel")
        self.efficacy.grid(row=0, column=0, sticky="w")
        ttk.Label(right, text="枯斑抑制率（主结果）", style="Card.TLabel", font=("Microsoft YaHei UI", 11, "bold")).grid(row=1, column=0, sticky="w")
        ttk.Label(right, text="(CK病斑面积 − 处理病斑面积)\n÷ CK病斑面积 × 100%", style="Muted.TLabel", justify="left").grid(row=2, column=0, sticky="w", pady=(5, 8))
        self.metric_label = ttk.Label(right, text="尚未识别", style="Card.TLabel", justify="left", wraplength=265)
        self.metric_label.grid(row=3, column=0, sticky="ew", pady=(0, 7))
        self.warning_label = ttk.Label(right, text="请逐图人工复核", style="Muted.TLabel", foreground="#9b6223", wraplength=265, justify="left")
        self.warning_label.grid(row=4, column=0, sticky="ew", pady=(0, 8))
        self.review_check = ttk.Checkbutton(right, text="已核对方向、病斑与反光修正\n并知悉不可判读区域的限制", variable=self.reviewed, command=self.set_reviewed)
        self.review_check.grid(row=5, column=0, sticky="w", pady=(0, 10))

        identity = ttk.LabelFrame(right, text="样本信息", padding=8)
        identity.grid(row=6, column=0, sticky="ew", pady=(0, 9))
        identity.columnconfigure(1, weight=1)
        ttk.Label(identity, text="样本编号", style="Card.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 7))
        ttk.Entry(identity, textvariable=self.sample_id, width=15).grid(row=0, column=1, sticky="ew")
        ttk.Label(identity, text="处理 / 浓度", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(identity, textvariable=self.treatment, width=15).grid(row=1, column=1, sticky="ew", pady=(6, 0))
        ttk.Checkbutton(identity, text="导入后自动识别图片标签", variable=self.auto_label).grid(row=2, column=0, columnspan=2, sticky="w", pady=(7, 0))
        ocr_buttons = ttk.Frame(identity, style="Card.TFrame")
        ocr_buttons.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(ocr_buttons, text="识别当前标签", command=self.ocr_current).pack(side="left", expand=True, fill="x")
        ttk.Button(ocr_buttons, text="识别全部标签", command=self.ocr_all).pack(side="left", expand=True, fill="x", padx=(4, 0))
        region_buttons = ttk.Frame(identity, style="Card.TFrame")
        region_buttons.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        ttk.Button(region_buttons, text="框选标签识别", command=self.start_label_region).pack(side="left", expand=True, fill="x")
        ttk.Button(region_buttons, text="全图重试", command=self.ocr_current_full).pack(side="left", expand=True, fill="x", padx=(4, 0))
        ttk.Label(identity, text="标签候选", style="Card.TLabel").grid(row=5, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(identity, textvariable=self.label_candidate, width=15).grid(row=5, column=1, sticky="ew", pady=(6, 0))
        ttk.Button(identity, text="采用候选并编R号（照片名待确认）", command=self.adopt_label).grid(row=6, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        ttk.Button(identity, text="按当前处理名编 R1、R2…", command=self.number_from_treatment).grid(row=7, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        self.label_status = ttk.Label(identity, text="标签未识别；支持中文、字母和数字。", style="Muted.TLabel", wraplength=240)
        self.label_status.grid(row=8, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(identity, text="批量按导入顺序、逐张按采用顺序编R号；仅文件编号，不判定生物学重复。自动识别保留手动填写。", style="Muted.TLabel", wraplength=240).grid(row=9, column=0, columnspan=2, sticky="w", pady=(4, 0))

        direction = ttk.LabelFrame(right, text="1  核对主叶脉与方向", padding=8)
        direction.grid(row=7, column=0, sticky="ew", pady=(0, 9))
        modes = ttk.Frame(direction, style="Card.TFrame")
        modes.pack(fill="x", pady=(0, 5))
        ttk.Radiobutton(modes, text="平滑曲线", value="smooth", variable=self.midrib_mode, command=self.change_midrib_mode).pack(side="left")
        ttk.Radiobutton(modes, text="折线", value="polyline", variable=self.midrib_mode, command=self.change_midrib_mode).pack(side="left", padx=(7, 0))
        ttk.Button(direction, text="重画主脉：从叶基点到叶尖", command=self.start_midrib).pack(fill="x")
        line = ttk.Frame(direction, style="Card.TFrame")
        line.pack(fill="x", pady=(6, 0))
        ttk.Button(line, text="完成主脉", command=self.finish_midrib).pack(side="left", expand=True, fill="x")
        ttk.Button(line, text="自动主脉", command=self.reset_midrib).pack(side="left", expand=True, fill="x", padx=(5, 0))
        ttk.Button(direction, text="拖动微调：端点拉伸 / 整线移动", command=self.start_midrib_edit).pack(fill="x", pady=(6, 0))
        ttk.Label(direction, text="曲线穿过控制点。建议3–8点；拖点或整线，双击加点，右键删点，Esc取消拖动。", style="Muted.TLabel", wraplength=245).pack(anchor="w", pady=(5, 0))
        ttk.Button(direction, text="交换 CK / 处理", command=self.swap_sides).pack(fill="x", pady=(6, 0))
        ttk.Button(direction, text="反转叶基 / 叶尖并重算", command=self.reverse_midrib_direction).pack(fill="x", pady=(6, 0))
        self.direction_label = ttk.Label(direction, text="叶尖朝下时：右 CK / 左处理", style="Muted.TLabel", wraplength=245)
        self.direction_label.pack(anchor="w", pady=(6, 0))

        tools = ttk.LabelFrame(right, text="2  修正识别范围", padding=8)
        tools.grid(row=8, column=0, sticky="ew", pady=(0, 9))
        for row, values in enumerate((("浏览", "浏览 / 平移"), ("病斑增加", "补画病斑"), ("病斑删除", "擦除误识别病斑"), ("叶片增加", "补画叶片范围"), ("叶片删除", "擦除叶片范围"))):
            ttk.Radiobutton(tools, text=values[1], value=values[0], variable=self.tool, command=self.tool_changed).grid(row=row // 2, column=row % 2, sticky="w", padx=(0, 7), pady=2)
        size_row = ttk.Frame(tools, style="Card.TFrame")
        size_row.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Label(size_row, text="画笔半径(px)", style="Card.TLabel").pack(side="left")
        ttk.Spinbox(size_row, from_=2, to=160, textvariable=self.brush_size, width=5).pack(side="right")
        ttk.Button(tools, text="撤回上一笔修正", command=self.undo_paint).grid(row=4, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        ttk.Button(tools, text="清除手工修正并重新识别", command=self.clear_corrections).grid(row=5, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        ttk.Label(tools, text="画笔半径按原图像素计；释放鼠标后更新面积。支持撤回最近8笔。", style="Muted.TLabel", wraplength=240).grid(row=6, column=0, columnspan=2, sticky="w", pady=(5, 0))

        glare = ttk.LabelFrame(right, text="3  反光检查与排除", padding=8)
        glare.grid(row=9, column=0, sticky="ew", pady=(0, 9))
        ttk.Button(glare, text="查看疑似反光", command=self.show_glare_check).grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Radiobutton(glare, text="补画反光排除", value="反光排除增加", variable=self.tool, command=self.tool_changed).grid(row=1, column=0, sticky="w", pady=(5, 0))
        ttk.Radiobutton(glare, text="恢复测量区", value="反光排除删除", variable=self.tool, command=self.tool_changed).grid(row=1, column=1, sticky="w", pady=(5, 0))
        ttk.Button(glare, text="清空反光排除区", command=self.clear_glare_exclusion).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Label(glare, text="紫色仅提示，也可能是真实白斑。请对照原图手工标记不可判读区，不能当健康；明显反光建议重拍。画笔可撤回。", style="Muted.TLabel", wraplength=240).grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))

        params = ttk.LabelFrame(right, text="4  识别参数", padding=8)
        params.grid(row=10, column=0, sticky="ew", pady=(0, 5))
        params.columnconfigure(1, weight=1)
        for i, (key, label, low, high) in enumerate((("sensitivity", "病斑灵敏度", -30, 30), ("min_spot_area", "最小病斑(px²)", 0, 2000), ("vein_exclusion_px", "主脉每侧排除(px)", 0, 100), ("edge_exclusion_px", "叶缘排除(px)", 0, 100), ("glare_sensitivity", "反光提示灵敏度", 0, 100))):
            ttk.Label(params, text=label, style="Card.TLabel").grid(row=i, column=0, sticky="w", pady=3)
            ttk.Spinbox(params, from_=low, to=high, textvariable=self.param_vars[key], width=7).grid(row=i, column=1, sticky="e", pady=3)
        ttk.Button(params, text="应用到当前照片", command=self.apply_parameters).grid(row=5, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(params, text="将当前参数应用到全部", command=self.apply_parameters_all).grid(row=6, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        self.override_label = ttk.Label(params, text="", style="Muted.TLabel", wraplength=240)
        self.override_label.grid(row=7, column=0, columnspan=2, sticky="w", pady=(5, 0))
        def bind_panel_scroll(widget):
            if not isinstance(widget, (ttk.Entry, ttk.Spinbox)):
                widget.bind("<MouseWheel>", self._scroll_right, add="+")
            for child in widget.winfo_children():
                bind_panel_scroll(child)
        self.right_canvas.bind("<MouseWheel>", self._scroll_right)
        bind_panel_scroll(right)

        footer = ttk.Frame(self, padding=(18, 8, 18, 10))
        footer.pack(fill="x")
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=100)
        self.progress.pack(side="right", padx=(12, 0))
        ttk.Label(footer, textvariable=self.status, wraplength=1180).pack(side="left", fill="x", expand=True)
        self._update_metrics()

    def import_images(self):
        paths = filedialog.askopenfilenames(title="选择烟草叶片照片", filetypes=[("叶片照片", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("所有文件", "*.*")])
        self.add_paths(paths)

    def import_folder(self):
        folder = filedialog.askdirectory(title="选择照片文件夹（不包含子文件夹）")
        if folder:
            extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
            self.add_paths(sorted(str(p) for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in extensions))

    def add_paths(self, paths):
        existing = {str(Path(r["path"]).resolve()).casefold() for r in self.records}
        added = []
        for path in paths:
            resolved = str(Path(path).resolve())
            if resolved.casefold() in existing:
                continue
            existing.add(resolved.casefold())
            rec = dict(path=resolved, source_path=resolved, rgb=None, result=None, settings=AnalysisSettings(), reviewed=False,
                       ck_side="right", midrib=None, midrib_mode="smooth", leaf_override=None, lesion_override=None, exclusion_override=None, false_positive_override=None,
                       sample_id=Path(path).stem, treatment="", revision=0, pending=False, error=None,
                       metadata_manual=False, metadata_revision=0, label_reviewed=False, photo_name_confirmed=False,
                       _auto_label_requested=self.auto_label.get())
            rec["iid"] = self.tree.insert("", "end", text=Path(path).name, values=("排队",))
            self.records.append(rec)
            added.append(rec)
        if added:
            self.tree.selection_set(added[0]["iid"])
            self.tree.see(added[0]["iid"])
            self.select_record(added[0])
            for rec in added:
                self.submit_analysis(rec)
        self._update_batch()
        if not added and paths:
            self.status.set("这些照片已在当前批次中。")

    def _select_event(self, event=None):
        ids = self.tree.selection()
        if ids:
            rec = next((r for r in self.records if r["iid"] == ids[0]), None)
            if rec is not None and rec is not self.current:
                self.select_record(rec)

    def select_record(self, rec):
        self.cancel_reflection_selection(quiet=True)
        self.end_original_compare()
        self.current = rec
        self._loading = True
        self.sample_id.set(rec.get("sample_id", Path(rec["path"]).stem))
        self.treatment.set(rec.get("treatment", ""))
        self.label_candidate.set(self._candidate_value(rec))
        self.reviewed.set(rec.get("reviewed", False))
        self.midrib_mode.set(rec.get("midrib_mode", "polyline"))
        for key, var in self.param_vars.items():
            var.set(getattr(rec["settings"], key, getattr(AnalysisSettings(), key)))
        self._loading = False
        self.tool.set("浏览")
        self.draft_midrib = []
        self.edit_midrib = None
        self._midrib_drag = None
        self._label_roi_drag = None
        self.zoom, self.pan = 1.0, [0.0, 0.0]
        self.view_transform = None
        self._update_metrics()
        self._update_label_status()
        self.request_render()
        if rec.get("error"):
            self.status.set("识别失败：" + rec["error"])
        elif rec.get("result") is not None:
            self.status.set("请核对黄色主叶脉的叶基→叶尖方向，并检查两侧病斑。")

    def remove_current(self):
        rec = self.current
        if rec is None:
            return
        if hasattr(self, "cancel_reflection_selection"):
            self.cancel_reflection_selection(quiet=True)
        index = next(i for i, item in enumerate(self.records) if item is rec)
        rec["revision"] += 1
        self.tree.delete(rec["iid"])
        self.records.pop(index)
        self.current = None
        if self.records:
            target = self.records[min(index, len(self.records) - 1)]
            self.tree.selection_set(target["iid"])
            self.select_record(target)
        else:
            self.sample_id.set("")
            self.treatment.set("")
            self.label_candidate.set("")
            self._update_metrics()
            self._update_label_status()
            self.request_render()
        self._update_batch()

    def submit_analysis(self, rec):
        rec["revision"] += 1
        version = rec["revision"]
        rec["pending"] = True
        rec["reviewed"] = False
        rec["error"] = None
        self._update_row(rec)
        if rec is self.current:
            self.reviewed.set(False)
            self._update_metrics()
        settings = copy.deepcopy(rec["settings"])
        args = (rec["path"], rec.get("rgb"), settings, copy.deepcopy(rec.get("midrib")), rec.get("ck_side", "right"),
                None if rec.get("leaf_override") is None else rec["leaf_override"].copy(),
                None if rec.get("lesion_override") is None else rec["lesion_override"].copy(),
                None if rec.get("exclusion_override") is None else rec["exclusion_override"].copy(),
                rec.get("midrib_mode", "polyline"),
                None if rec.get("false_positive_override") is None else rec["false_positive_override"].copy())
        self.active_jobs += 1
        self.progress.start(12)
        self.status.set("正在分析照片，完成后请逐张核对方向与病斑范围…")

        def worker():
            path, rgb, settings, midrib, ck_side, leaf, lesion, exclusion, midrib_mode, false_positive = args
            try:
                rgb = load_rgb(path) if rgb is None else rgb
                result = analyze(rgb, settings, midrib=midrib, ck_side=ck_side, leaf_override=leaf,
                                 lesion_override=lesion, exclusion_override=exclusion,
                                 midrib_mode=midrib_mode, false_positive_override=false_positive)
                self.events.put(("analysis", rec, version, rgb, result, None))
            except Exception as exc:
                self.events.put(("analysis", rec, version, rgb, None, f"{type(exc).__name__}: {exc}"))
                _write_error_log(traceback.format_exc())
        self.executor.submit(worker)
        self._update_batch()

    def analyze_all(self):
        for rec in self.records:
            if not rec.get("pending"):
                self.submit_analysis(rec)
        if not self.records:
            self.import_images()

    def _poll(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                self.active_jobs = max(0, self.active_jobs - 1)
                if kind == "analysis":
                    _, rec, version, rgb, result, error = event
                    if any(item is rec for item in self.records) and rec["revision"] == version:
                        rec["pending"] = False
                        rec["error"] = error
                        if rgb is not None:
                            rec["rgb"] = rgb
                        if result is not None:
                            rec["rgb"], rec["result"] = rgb, result
                        self._update_row(rec)
                        if rec is self.current:
                            self._update_metrics()
                            self.request_render()
                        if error:
                            self.status.set("识别失败：" + Path(rec["path"]).name + "；" + error)
                        if rec.get("_auto_label_requested") and not rec.get("_auto_label_started") and rgb is not None:
                            rec["_auto_label_started"] = True
                            self.submit_ocr(rec)
                elif kind == "ocr":
                    _, rec, version, metadata_revision, payload = event
                    self._complete_ocr(rec, version, metadata_revision, payload)
                elif kind == "export":
                    self.exporting = False
                    _, output, error = event
                    if error:
                        messagebox.showerror("导出失败", error, parent=self)
                    else:
                        self.status.set(f"结果已导出：{output}")
                        messagebox.showinfo("导出完成", f"已保存结果表、叠加图、掩膜与可再次打开的复核工程。\n\n{output}", parent=self)
                elif kind == "session":
                    _, records, error = event
                    if error:
                        messagebox.showerror("打开工程失败", error, parent=self)
                    else:
                        self._accept_session(records)
                self._update_batch()
        except queue.Empty:
            pass
        if self.active_jobs == 0:
            self.progress.stop()
        self.after(80, self._poll)

    def _update_row(self, rec):
        if not self.tree.exists(rec.get("iid", "")):
            return
        state = "分析中" if rec.get("pending") else "读标签" if rec.get("ocr_pending") else "失败" if rec.get("error") else "已复核" if rec.get("reviewed") else "待复核" if rec.get("result") is not None else "待识别"
        display_name = rec.get("sample_id") if rec.get("name_source") else Path(rec.get("source_path") or rec["path"]).name
        self.tree.item(rec["iid"], text=display_name, values=(state,))

    def _scroll_right(self, event):
        self.right_canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    def _update_batch(self):
        total = len(self.records)
        done = sum(r.get("result") is not None for r in self.records)
        checked = sum(bool(r.get("reviewed")) for r in self.records)
        self.batch_label.configure(text=f"{total} 张照片 · {done} 张已识别\n{checked} 张已复核")
        valid = total and all(r.get("result") is not None and not r.get("pending") and not r.get("ocr_pending") and not r.get("error") for r in self.records)
        self.export_button.configure(state="normal" if valid and not self.exporting else "disabled")

    def _metadata_changed(self, *args):
        if not self._loading and self.current is not None:
            self.current["sample_id"] = self.sample_id.get()
            self.current["treatment"] = self.treatment.get()
            self.current["metadata_manual"] = True
            self.current["metadata_revision"] = self.current.get("metadata_revision", 0) + 1
            self.current["label_reviewed"] = False
            self.current["photo_name_confirmed"] = False
            self.current["name_source"] = "manual"
            self._update_row(self.current)
            self._update_label_status()

    @staticmethod
    def _candidate_value(rec):
        if "label_candidate_text" in rec:
            return rec["label_candidate_text"]
        if rec.get("label_reviewed") and rec.get("label_text"):
            return rec["label_text"]
        return (rec.get("label_ocr") or {}).get("text", rec.get("label_text", ""))

    def _candidate_changed(self, *args):
        if not self._loading and self.current is not None:
            self.current["label_candidate_text"] = self.label_candidate.get()
            self.current["_candidate_revision"] = self.current.get("_candidate_revision", 0) + 1
            self._update_label_status()

    def _sync_label_fields(self, rec):
        if rec is not self.current:
            return
        self._loading = True
        self.sample_id.set(rec.get("sample_id", ""))
        self.treatment.set(rec.get("treatment", ""))
        self.label_candidate.set(self._candidate_value(rec))
        self._loading = False
        self._update_label_status()

    def _update_label_status(self):
        rec = self.current
        if rec is None:
            self.label_status.configure(text="标签未识别；支持中文、字母和数字。")
            return
        payload = rec.get("label_ocr") or {}
        if rec.get("ocr_pending"):
            text = "正在本机识别标签…"
        elif payload.get("status") == "ok":
            text = "标签已人工确认。" if rec.get("label_reviewed") else "标签为未确认候选，请核对后采用。"
            if rec.get("metadata_manual"):
                text += " 已保留手动填写的名称。"
        elif payload.get("status") == "no_text":
            text = "未读到标签。可框选更清晰的标签，或手动填写候选。"
        elif payload.get("status") in {"error", "unavailable"}:
            text = "；".join(payload.get("warnings", [])) or "标签识别暂不可用，可手动填写候选后编号。"
        elif rec.get("label_text"):
            text = "标签已人工确认。" if rec.get("label_reviewed") else "当前标签尚未人工确认。"
        else:
            text = "标签未识别；支持中文、字母和数字。"
        if payload.get("warnings") and payload.get("status") == "ok":
            text += " " + "；".join(payload["warnings"][:1])
        if rec.get("label_reviewed") and rec.get("label_candidate_text", rec.get("label_text")) != rec.get("label_text"):
            text += " 候选已修改，点击采用后才会替换当前处理名。"
        self.label_status.configure(text=text)

    def submit_ocr(self, rec):
        if rec.get("ocr_pending"):
            return
        rec["ocr_revision"] = rec.get("ocr_revision", 0) + 1
        version = rec["ocr_revision"]
        metadata_revision = rec.get("metadata_revision", 0)
        rec["_ocr_candidate_revision"] = rec.get("_candidate_revision", 0)
        rec["ocr_pending"] = True
        region = copy.deepcopy(rec.get("label_region"))
        rgb, path = rec.get("rgb"), rec["path"]
        self.active_jobs += 1
        self.progress.start(12)
        self._update_row(rec)
        if rec is self.current:
            self._update_label_status()
        self._update_batch()
        self.status.set("正在本机识别照片标签；不修改原始照片文件名…")

        def worker():
            try:
                image = load_rgb(path) if rgb is None else rgb
                payload = recognize_label(image, region=region)
            except Exception as exc:
                payload = {"text": "", "lines": [], "engine": "Windows.Media.Ocr", "status": "error",
                           "warnings": [f"{type(exc).__name__}: {exc}"], "region": region}
                _write_error_log(traceback.format_exc())
            self.events.put(("ocr", rec, version, metadata_revision, payload))
        self.executor.submit(worker)

    def _complete_ocr(self, rec, version, metadata_revision, payload):
        if not any(item is rec for item in self.records) or rec.get("ocr_revision") != version:
            return
        rec["ocr_pending"] = False
        rec["label_ocr"] = payload
        text = payload.get("text", "").strip()
        unchanged = rec.get("metadata_revision", 0) == metadata_revision
        candidate_unchanged = rec.get("_candidate_revision", 0) == rec.get("_ocr_candidate_revision", 0)
        if candidate_unchanged and not rec.get("label_reviewed"):
            rec["label_candidate_text"] = text
        if payload.get("status") == "ok" and text and unchanged and candidate_unchanged and not rec.get("metadata_manual") and not rec.get("label_reviewed") and not rec.get("photo_name_confirmed"):
            try:
                apply_label(rec, text, self.records, confirmed=False, source="ocr", ledger=self.label_number_ledger)
            except ValueError as exc:
                payload.setdefault("warnings", []).append(str(exc))
        self._update_row(rec)
        self._sync_label_fields(rec)
        self.status.set("标签识别完成；请核对候选文字和 R 编号，采用后再确认。" if text else "未识别到可用标签，请框选标签或手动填写处理名。")

    def ocr_current(self):
        if self.current is not None:
            self.submit_ocr(self.current)

    def ocr_current_full(self):
        rec = self.current
        if rec is not None:
            if rec.get("ocr_pending"):
                self.status.set("请等待当前标签识别完成后再重试。")
                return
            rec["label_region"] = None
            self.submit_ocr(rec)

    def ocr_all(self):
        for rec in self.records:
            self.submit_ocr(rec)

    def adopt_label(self):
        rec = self.current
        if rec is None:
            return
        text = self.label_candidate.get().strip()
        if not text:
            self.status.set("请先识别标签，或在“标签候选”中填写正确标签。")
            return
        try:
            apply_label(rec, text, self.records, confirmed=True, source="manual_label", ledger=self.label_number_ledger)
        except ValueError as exc:
            self.status.set(str(exc))
            return
        # A corrected candidate is itself a reviewed transcription, not a new OCR output.
        rec["metadata_manual"] = True
        rec["photo_name_confirmed"] = False
        rec["metadata_revision"] = rec.get("metadata_revision", 0) + 1
        rec["label_candidate_text"] = rec["label_text"]
        self._update_row(rec)
        self._sync_label_fields(rec)
        self.status.set(f"已采用标签：{rec['treatment']}；样本名：{rec['sample_id']}。请在“核对名称 / 导出叶片”中确认照片名后导出。")

    def number_from_treatment(self):
        if self.current is None:
            return
        self.label_candidate.set(self.treatment.get())
        self.adopt_label()

    def open_name_review(self):
        if not self.records:
            self.import_images()
        if not self.records:
            return
        dialog = self._name_review_dialog
        if dialog is not None and dialog.winfo_exists():
            dialog.lift()
            dialog.focus_set()
            return
        self._name_review_dialog = NameReviewDialog(self)

    def start_label_region(self):
        if self.current is None or self.current.get("rgb") is None:
            self.status.set("请先导入并加载照片。")
            return
        if self.current.get("ocr_pending"):
            self.status.set("请等待当前标签识别完成后再框选。")
            return
        self.tool.set("标签框选")
        self.view.set("原图")
        self._label_roi_drag = None
        self._midrib_drag = None
        self.edit_midrib = None
        self.draft_midrib = []
        self.canvas.configure(cursor="crosshair")
        self.status.set("按住鼠标框住图片中的纸质或手写标签，释放后识别；Esc取消。")
        self.request_render()

    @staticmethod
    def _number(value, suffix=""):
        return "无法计算" if value is None else f"{value:,.2f}{suffix}"

    def _update_metrics(self):
        rec = self.current
        result = rec.get("result") if rec else None
        enabled = result is not None and not rec.get("pending") and not rec.get("error")
        self.review_check.configure(state="normal" if enabled else "disabled")
        if result is None:
            self.efficacy.configure(text="—")
            self.metric_label.configure(text="导入照片后自动识别" if rec is None else "识别失败" if rec.get("error") else "正在识别…")
            self.warning_label.configure(text=(rec["error"] + "\n可用“补画叶片范围”画笔建立范围，再重新识别。") if rec and rec.get("error") else "自动识别是候选结果，需要人工核对。")
            self.reviewed.set(False)
            self.override_label.configure(text="")
            return
        m = result.metrics
        self.efficacy.configure(text=self._number(m.get("efficacy_percent"), "%"))
        metrics = [f"CK 病斑面积   {m.get('ck_lesion_px', 0):,} px²", f"处理病斑面积  {m.get('treatment_lesion_px', 0):,} px²",
                   f"CK 有效面积   {m.get('ck_leaf_px', 0):,} px²", f"处理有效面积  {m.get('treatment_leaf_px', 0):,} px²",
                   f"CK 病斑占比   {self._number(m.get('ck_lesion_percent'), '%')}", f"处理病斑占比  {self._number(m.get('treatment_lesion_percent'), '%')}"]
        metrics.append("比例校正参考  " + self._number(m.get("normalized_efficacy_percent"), "%") + "\n（辅助指标，不替代主公式）")
        metrics.extend([f"CK 疑似反光   {m.get('ck_glare_px', 0):,} px²",
                        f"处理疑似反光  {m.get('treatment_glare_px', 0):,} px²",
                        f"CK 误检已修正 {m.get('ck_reflection_corrected_px', 0):,} px²",
                        f"处理误检已修正 {m.get('treatment_reflection_corrected_px', 0):,} px²",
                        f"CK 已排除区   {m.get('ck_excluded_px', 0):,} px²",
                        f"处理已排除区  {m.get('treatment_excluded_px', 0):,} px²"])
        self.metric_label.configure(text="\n".join(metrics))
        warnings = list(result.warnings or [])
        if m.get("ck_glare_px", 0) + m.get("treatment_glare_px", 0) > 0:
            warnings.insert(0, "紫色为待去除候选，可用橡皮擦或本图一键去除；请核对真实白斑未被误删。")
        if m.get("ck_excluded_px", 0) + m.get("treatment_excluded_px", 0) > 0:
            warnings.insert(0, "已剔除不可判读区域，结果仅为候选估计；明显反光建议重拍，不可把被挡区域当健康。")
        if rec.get("pending"):
            warnings.insert(0, "正在更新；暂显示上一次结果。")
        if rec.get("error"):
            warnings.insert(0, "本次识别失败，当前显示上一次结果；请修正后重新识别。\n" + rec["error"])
        if m.get("efficacy_percent") is None:
            warnings.insert(0, "CK病斑面积为0，枯斑抑制率无法计算。")
        self.warning_label.configure(text="\n".join(dict.fromkeys(warnings)) or "请核对病斑候选范围后再勾选复核。")
        self.direction_label.configure(text="叶尖朝下时：" + ("右 CK / 左处理" if rec.get("ck_side", "right") == "right" else "左 CK / 右处理（已交换）"))
        overrides = []
        if rec.get("leaf_override") is not None:
            overrides.append("叶片范围")
        if rec.get("lesion_override") is not None:
            overrides.append("病斑范围")
        if rec.get("exclusion_override") is not None:
            overrides.append("反光排除区")
        if rec.get("false_positive_override") is not None:
            overrides.append("健康反光误检")
        self.override_label.configure(text=("已手工修正" + "、".join(overrides) + "；对应范围保留画笔结果，调参不覆盖它。") if overrides else "参数作用于自动识别范围。")

    def set_reviewed(self):
        if self.current is not None and self.current.get("result") is not None:
            self.current["reviewed"] = bool(self.reviewed.get())
            self._update_row(self.current)
            self._update_batch()
            self.status.set("当前照片已标记人工复核。" if self.reviewed.get() else "当前照片标记为待复核。")

    def _get_parameters(self):
        limits = {"sensitivity": (-30, 30), "min_spot_area": (0, 2000), "vein_exclusion_px": (0, 100), "edge_exclusion_px": (0, 100), "glare_sensitivity": (0, 100)}
        values = {}
        try:
            for key, var in self.param_vars.items():
                value = var.get()
                low, high = limits[key]
                if not low <= value <= high:
                    raise ValueError(f"{key} 必须在 {low} 到 {high} 之间。")
                values[key] = float(value) if key == "sensitivity" else int(value)
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("参数无效", str(exc), parent=self)
            return None
        if self.current is not None:
            values["max_image_size"] = getattr(self.current["settings"], "max_image_size", 1800)
        return AnalysisSettings(**values)

    def apply_parameters(self):
        settings = self._get_parameters()
        if self.current is not None and settings is not None:
            self.current["settings"] = settings
            self.submit_analysis(self.current)

    def apply_parameters_all(self):
        settings = self._get_parameters()
        if settings is not None:
            for rec in self.records:
                assigned = copy.deepcopy(settings)
                assigned.max_image_size = getattr(rec["settings"], "max_image_size", 1800)
                rec["settings"] = assigned
                self.submit_analysis(rec)

    def swap_sides(self):
        if self.current is not None:
            self.current["ck_side"] = "left" if self.current.get("ck_side", "right") == "right" else "right"
            self.submit_analysis(self.current)

    def start_midrib(self):
        if self.current is None or self.current.get("result") is None:
            return
        self.draft_midrib = []
        self.edit_midrib = None
        self._midrib_drag = None
        self.tool.set("主脉")
        self.status.set("按叶基→叶尖沿主脉点2–8个控制点；曲线经过各点。可拖点或整线，右键删点；完成后按 Enter。")
        self.request_render()

    def change_midrib_mode(self):
        if self.current is None:
            return
        mode = self.midrib_mode.get()
        if mode not in {"smooth", "polyline"}:
            return
        self.current["midrib_mode"] = mode
        if self.current.get("result") is not None:
            self.submit_analysis(self.current)
        self.request_render()

    def finish_midrib(self):
        if self.tool.get() != "主脉" or self.current is None:
            return
        if not valid_points(self.draft_midrib):
            self.status.set("至少点击叶基和叶尖两个不同点，顺序为叶基 → 叶尖；相邻点不能重合。")
            return
        self.current["midrib"] = copy.deepcopy(self.draft_midrib)
        self.draft_midrib = []
        self.tool.set("主脉微调")
        self.submit_analysis(self.current)
        self.status.set("主脉已更新。现在可拖动圆点拉伸、拖线整体移动；双击线段加转折点。")

    def start_midrib_edit(self):
        rec = self.current
        if rec is None or rec.get("result") is None or rec.get("pending"):
            self.status.set("请先等待当前照片识别完成。")
            return
        self.tool.set("主脉微调")
        self.edit_midrib = None
        self._midrib_drag = None
        self.draft_midrib = []
        self.canvas.configure(cursor="crosshair")
        self.status.set("拖黄色圆点微调或拉伸端点，拖黄线整体移动。双击线段加转折点；Esc取消当前拖动。")
        self.request_render()

    def _visible_midrib(self):
        if self.tool.get() == "主脉":
            return self.draft_midrib
        if self.edit_midrib is not None:
            return self.edit_midrib
        rec = self.current
        if rec is None:
            return []
        result = rec.get("result")
        return rec.get("midrib") or (getattr(result, "midrib_control_points", None) or result.midrib if result is not None else [])

    def _begin_midrib_drag(self, point, event):
        points = self._visible_midrib()
        hit = _midrib_hit(self, points, event)
        if hit is None:
            return False
        kind, index = hit
        self._midrib_drag = {"points": copy.deepcopy(points), "start": list(point), "kind": kind,
                             "index": index, "draft": self.tool.get() == "主脉", "changed": False}
        self.edit_midrib = copy.deepcopy(points)
        self.canvas.configure(cursor="sizing" if kind == "point" else "fleur")
        return True

    def _drag_midrib(self, point):
        drag = self._midrib_drag
        if drag is None or self.current is None:
            return
        h, w = self.current["rgb"].shape[:2]
        changed = drag_points(drag["points"], drag["start"], point, drag["kind"], drag["index"], w, h)
        self.edit_midrib = changed
        if drag["draft"]:
            self.draft_midrib = changed
        drag["changed"] = changed != drag["points"]
        self.request_render()

    def _finish_midrib_drag(self):
        drag = self._midrib_drag
        if drag is None:
            return
        self._midrib_drag = None
        self.canvas.configure(cursor="crosshair")
        points = self.edit_midrib
        self.edit_midrib = None
        if not drag["changed"]:
            return
        if drag["draft"]:
            self.status.set("已调整草稿控制点；完成后按 Enter 或点“完成主脉”。")
            return
        if not valid_points(points):
            self.status.set("相邻主脉点不能重合，本次拖动已撤销。")
            self.request_render()
            return
        self.current["midrib"] = copy.deepcopy(points)
        self.submit_analysis(self.current)

    def canvas_double_click(self, event):
        if self.tool.get() != "主脉微调" or self.current is None or self.current.get("pending"):
            return
        point = self.to_image(event)
        if point is None:
            return
        points = copy.deepcopy(self._visible_midrib())
        if len(points) >= 8:
            self.status.set("最多使用8个控制点；可先右键删除多余点。")
            return "break"
        hit = _midrib_hit(self, points, event)
        if hit is None or hit[0] != "line":
            return
        points.insert(hit[1] + 1, list(point))
        if valid_points(points):
            self._midrib_drag = None
            self.edit_midrib = None
            self.current["midrib"] = points
            self.submit_analysis(self.current)
            self.status.set("已增加主脉转折点，可继续拖动各圆点。")
        return "break"

    def canvas_delete_control(self, event):
        if self.tool.get() not in {"主脉", "主脉微调"} or self.current is None or self.current.get("pending"):
            return
        points = copy.deepcopy(self._visible_midrib())
        hit = hit_test([self.to_canvas(p) for p in points], (event.x, event.y))
        if hit is None or hit[0] != "point":
            return
        if len(points) <= 2:
            self.status.set("至少保留叶基和叶尖两个控制点。")
            return "break"
        points.pop(hit[1])
        self._midrib_drag = None
        self.edit_midrib = None
        if self.tool.get() == "主脉":
            self.draft_midrib = points
            self.request_render()
        else:
            self.current["midrib"] = points
            self.submit_analysis(self.current)
        return "break"

    def reset_midrib(self):
        if self.current is not None:
            self.current["midrib"] = None
            self.draft_midrib = []
            self.edit_midrib = None
            self._midrib_drag = None
            self.tool.set("浏览")
            self.submit_analysis(self.current)

    def reverse_midrib_direction(self):
        rec = self.current
        if rec is None or rec.get("result") is None or rec.get("pending"):
            self.status.set("请先等待当前照片识别完成。")
            return
        points = rec.get("midrib") or getattr(rec["result"], "midrib_control_points", None) or rec["result"].midrib
        rec["midrib"] = list(reversed(copy.deepcopy(points)))
        self.draft_midrib = []
        self.edit_midrib = None
        self._midrib_drag = None
        self.tool.set("浏览")
        self.zoom, self.pan = 1.0, [0.0, 0.0]
        self.submit_analysis(rec)
        self.status.set("已反转真实叶基→叶尖方向并重算 CK/处理；请按真实叶尖核对，不是仅旋转画面。")

    def clear_corrections(self):
        if self.current is not None:
            self.current["leaf_override"] = None
            self.current["lesion_override"] = None
            self.current["exclusion_override"] = None
            self.current["false_positive_override"] = None
            self.current["undo"] = []
            self.submit_analysis(self.current)

    def show_glare_check(self):
        self.set_glare_eraser()

    def on_view_changed(self):
        if self.view.get() == "反光检查":
            self.set_glare_eraser()
        else:
            self.request_render()

    def toggle_reflection_advanced(self):
        if self.show_reflection_advanced.get():
            self.reflection_advanced_bar.pack(fill="x", pady=(4, 0))
        else:
            self.reflection_advanced_bar.pack_forget()
            if self.tool.get() in REFLECTION_TOOLS:
                self.set_glare_eraser()

    def start_glare_brush(self):
        self.tool.set("反光排除增加")
        self.tool_changed()

    def apply_glare_exclusion(self):
        """Only this explicit user action adopts reflection suggestions."""
        rec = self.current
        if rec is None or rec.get("result") is None or rec.get("pending"):
            self.status.set("请先等待当前照片识别完成，再核对疑似反光。")
            return
        suggested = _optional_mask(rec["result"], "glare_mask")
        if not suggested.any():
            self.status.set("当前未标出疑似反光；可用“补画反光排除”圈出不可判读区域。")
            return
        previous = rec.get("exclusion_override")
        existing = _optional_mask(rec["result"], "excluded_mask") if previous is None else previous
        updated = np.asarray(existing, dtype=bool) | suggested
        if previous is not None and np.array_equal(updated, previous):
            self.status.set("当前疑似反光已经包含在排除区中。")
            return
        history = rec.setdefault("undo", [])
        history.append(("exclusion_override", None if previous is None else previous.copy()))
        del history[:-8]
        rec["exclusion_override"] = updated
        self.view.set("反光检查")
        self.submit_analysis(rec)
        self.status.set("已将疑似反光加入排除区并重算；区域不可判读，结果仅为候选估计，建议重拍核实。")

    def clear_glare_exclusion(self):
        rec = self.current
        if rec is None or rec.get("pending"):
            self.status.set("请等待当前识别完成后再清空排除区。")
            return
        previous = rec.get("exclusion_override")
        if previous is None and (rec.get("result") is None or not _optional_mask(rec["result"], "excluded_mask").any()):
            self.status.set("当前没有反光排除区。")
            return
        history = rec.setdefault("undo", [])
        history.append(("exclusion_override", None if previous is None else previous.copy()))
        del history[:-8]
        rec["exclusion_override"] = None
        self.submit_analysis(rec)
        self.status.set("已清空反光排除区；疑似反光仍以提示保留，没有自动当作健康区域。")

    def undo_paint(self):
        rec = self.current
        if rec is None:
            return
        if rec.get("pending"):
            self.status.set("请等待本次分析完成后再撤回。")
            return
        if undo_last_correction(rec):
            rec["reviewed"] = False
            self.reviewed.set(False)
            self.submit_analysis(rec)
            self.status.set("已撤销上一项反光修正，两个修正掩膜均已恢复；请重新复核。")
            return
        history = rec.get("undo", [])
        if not history:
            self.status.set("没有可撤回的画笔修正。")
            return
        target, previous = history.pop()
        rec[target] = previous
        self.submit_analysis(rec)

    def tool_changed(self):
        self.draft_midrib = []
        self.edit_midrib = None
        self._midrib_drag = None
        self._label_roi_drag = None
        self.canvas.configure(cursor="fleur" if self.tool.get() == "浏览" else "crosshair")
        if self.tool.get().startswith("反光排除"):
            self.view.set("反光检查")
            self.status.set("涂画灰色排除区或恢复测量区，释放后重算。排除区不可判读，明显反光建议重拍。")
        else:
            self.status.set("浏览模式：拖动平移、滚轮缩放。" if self.tool.get() == "浏览" else "在图上按住鼠标涂画，释放后更新分析；修改后需重新复核。")
        self.request_render()

    def _cancel_tool(self):
        if getattr(self, "_glare_erase_gesture", None) is not None:
            self._glare_erase_gesture = None
            self.request_render()
            self.status.set("已取消当前未松开的橡皮擦笔画，数值未变。")
            return
        selection = getattr(self, "reflection_selection", None)
        if getattr(self, "_reflection_gesture", None) is not None or selection is not None:
            self.cancel_reflection_selection()
            return
        drag = self._midrib_drag
        if drag is not None:
            if drag["draft"]:
                self.draft_midrib = copy.deepcopy(drag["points"])
            self._midrib_drag = None
            self.edit_midrib = None
            self.canvas.configure(cursor="crosshair")
            self.status.set("已取消当前拖动，主脉恢复拖动前的位置。")
            self.request_render()
            return
        self.tool.set("浏览")
        self.draft_midrib = []
        self._painting = False
        self.tool_changed()

    def fit_view(self):
        self.zoom, self.pan = 1.0, [0.0, 0.0]
        self.request_render()

    def request_render(self):
        if self._render_pending is None:
            self._render_pending = self.after(20, self.render)

    def _display_rgb(self, rec):
        rgb, result = rec.get("rgb"), rec.get("result")
        if rgb is None:
            return None
        if result is None or self.view.get() == "原图":
            return rgb
        if self.view.get() == "反光检查":
            display = rgb.copy()
            glare = erasable_glare_mask(rec)
            stroke = getattr(self, "_glare_erase_gesture", None)
            if stroke is not None and stroke["record"] is rec:
                glare = glare & ~stroke["mask"]
            excluded = _optional_mask(result, "excluded_mask")
            display[glare] = (display[glare] * .25 + np.array((205, 65, 235)) * .75).astype(np.uint8)
            display[excluded] = (170, 175, 180)
            return display
        if self.view.get() == "叠加图":
            if self.tool.get() in {"主脉", "主脉微调"}:
                # The editable line is drawn once on the canvas. Avoid showing
                # both the old measured divider and the new dragging preview.
                display = rgb.copy()
                for mask, color in ((result.lesion_mask & result.ck_mask, (255, 100, 50)),
                                    (result.lesion_mask & result.treatment_mask, (30, 222, 230))):
                    display[mask] = (display[mask] * .52 + np.array(color) * .48).astype(np.uint8)
                display[_optional_mask(result, "excluded_mask")] = (170, 175, 180)
                return display
            return make_overlay(result, alpha=0.48)
        display = np.zeros_like(rgb)
        display[:] = (16, 27, 33)
        if self.view.get() == "叶片分区":
            display[result.ck_mask] = (126, 63, 53)
            display[result.treatment_mask] = (27, 103, 103)
            display[result.leaf_mask & ~(result.ck_mask | result.treatment_mask)] = (128, 120, 58)
        else:
            display[result.leaf_mask] = (61, 71, 73)
            display[result.lesion_mask & result.ck_mask] = (255, 106, 77)
            display[result.lesion_mask & result.treatment_mask] = (58, 224, 196)
        display[_optional_mask(result, "excluded_mask")] = (170, 175, 180)
        return display

    def render(self):
        self._render_pending = None
        self.canvas.delete("all")
        rec = self.current
        array = self._display_rgb(rec) if rec else None
        if array is None:
            self.view_transform = None
            w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
            self.canvas.create_text(w / 2, h / 2, text="导入一张或一批叶片照片\n\n自动识别 → 核对方向与病斑 → 导出枯斑抑制率", font=("Microsoft YaHei UI", 14), fill="#b6ced4", justify="center")
            return
        selection = getattr(self, "reflection_selection", None)
        if selection is not None and selection.shape == array.shape[:2] and selection.any():
            array = np.array(array, copy=True)
            if self.view.get() != "原图":
                array[selection] = (array[selection] * .73 + np.array((255, 222, 45)) * .27).astype(np.uint8)
            contours, _ = cv2.findContours(selection.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(array, contours, -1, (255, 222, 45), max(2, round(max(array.shape[:2]) / 650)))
        result = rec.get("result")
        committed = rec.get("midrib") or (getattr(result, "midrib_control_points", None) or result.midrib if result is not None else [])
        # Display-only affine: masks, analysis RGB, edits and saved points stay
        # in the original image. A draft drag never changes its own transform.
        try:
            self.view_transform = tip_down_transform(array.shape[:2], committed) if len(committed) >= 2 else None
        except ValueError:
            # Keep an invalid/legacy photo editable so its direction can be
            # corrected; never invent a leaf direction from a closed divider.
            self.view_transform = None
        if self.view_transform is not None:
            array = warp_rgb(array, self.view_transform)
        h, w = array.shape[:2]
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        fit = min(cw / w, ch / h) * .96
        self.scale = fit * self.zoom
        width, height = max(1, round(w * self.scale)), max(1, round(h * self.scale))
        self.offset = [(cw - width) / 2 + self.pan[0], (ch - height) / 2 + self.pan[1]]
        # Crop to the visible image rectangle before resizing, so zooming never
        # allocates an enormous off-screen bitmap.
        x0 = max(0, int(-self.offset[0] / self.scale))
        y0 = max(0, int(-self.offset[1] / self.scale))
        x1 = min(w, int((cw - self.offset[0]) / self.scale) + 2)
        y1 = min(h, int((ch - self.offset[1]) / self.scale) + 2)
        if x1 > x0 and y1 > y0:
            crop = Image.fromarray(np.asarray(array[y0:y1, x0:x1], dtype=np.uint8))
            resized = crop.resize((max(1, round((x1 - x0) * self.scale)), max(1, round((y1 - y0) * self.scale))), Image.Resampling.BILINEAR)
            self.photo = ImageTk.PhotoImage(resized)
            self.canvas.create_image(self.offset[0] + x0 * self.scale, self.offset[1] + y0 * self.scale, image=self.photo, anchor="nw")
        result = rec.get("result")
        if result is not None and getattr(self, "_original_compare_view", None) is None:
            editing = self.tool.get() in {"主脉", "主脉微调"}
            controls = self._visible_midrib() if editing else (getattr(result, "midrib_control_points", None) or result.midrib)
            points = _sample_visible_curve(self, controls) if editing else result.midrib
            if points is not None and len(points):
                coords = [v for point in points for v in self.to_canvas(point)]
                if len(points) >= 2:
                    self.canvas.create_line(*coords, fill="#ffe566", width=3, arrow="last", arrowshape=(12, 15, 5))
                for i, point in enumerate(controls):
                    x, y = self.to_canvas(point)
                    radius = 7 if self.tool.get() in {"主脉", "主脉微调"} else 4
                    self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill="#ffe566", outline="#263534", width=2)
                    if i == 0 or i == len(controls) - 1:
                        text = "叶基" if i == 0 else "叶尖"
                        self._canvas_label(x + 12, y - 12, text, "#ffe566", anchor="w")
            if self.tool.get() not in {"主脉", "主脉微调"}:
                for mask, text, color in ((result.ck_mask, "CK", "#ff896e"), (result.treatment_mask, "处理", "#5af2d7")):
                    moments = cv2.moments(mask.astype(np.uint8), binaryImage=True)
                    if moments["m00"]:
                        point = [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]]
                        x, y = self.to_canvas(point)
                        self._canvas_label(x, y, text, color)
        if self.tool.get() == "标签框选":
            region = self._label_roi_drag or rec.get("label_region")
            if region:
                x0, y0, x1, y1 = region
                corners = [self.to_canvas(p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
                self.canvas.create_polygon(*[v for p in corners for v in p], fill="", outline="#f8cf58", width=2, dash=(6, 3))
                self._canvas_label(min(p[0] for p in corners) + 8, min(p[1] for p in corners) + 14, "标签识别区域", "#ffe566", anchor="w")

    def _canvas_label(self, x, y, text, color, anchor="center"):
        item = self.canvas.create_text(x, y, text=text, font=("Microsoft YaHei UI", 11, "bold"), fill=color, anchor=anchor)
        box = self.canvas.bbox(item)
        if box:
            bg = self.canvas.create_rectangle(box[0] - 5, box[1] - 3, box[2] + 5, box[3] + 3, fill="#10242b", outline=color)
            self.canvas.tag_lower(bg, item)

    def to_canvas(self, point):
        x, y = point
        transform = getattr(self, "view_transform", None)
        if transform is not None:
            matrix = transform["matrix"]
            x, y = matrix[0][0] * x + matrix[0][1] * y + matrix[0][2], matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]
        return x * self.scale + self.offset[0], y * self.scale + self.offset[1]

    def to_image(self, event, clip=False):
        if self.current is None or self.current.get("rgb") is None:
            return None
        x = (event.x - self.offset[0]) / self.scale
        y = (event.y - self.offset[1]) / self.scale
        transform = getattr(self, "view_transform", None)
        if transform is not None:
            inverse = transform["inverse"]
            x, y = inverse[0][0] * x + inverse[0][1] * y + inverse[0][2], inverse[1][0] * x + inverse[1][1] * y + inverse[1][2]
        h, w = self.current["rgb"].shape[:2]
        if clip:
            return (int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1)))
        return (int(round(x)), int(round(y))) if 0 <= x < w and 0 <= y < h else None

    def canvas_press(self, event):
        if self.tool.get() == "反光橡皮擦":
            self.eraser_press(event)
            return
        if self.tool.get() in REFLECTION_TOOLS:
            self.reflection_press(event)
            return
        if self.tool.get() == "浏览":
            self.pan_start(event)
            return
        point = self.to_image(event)
        rec = self.current
        if point is None or rec is None or rec.get("pending"):
            return
        if self.tool.get() == "标签框选":
            if rec.get("ocr_pending"):
                self.status.set("请等待当前标签识别完成后再框选。")
                return
            self._label_roi_drag = [point[0], point[1], point[0], point[1]]
            self.request_render()
            return
        if rec.get("result") is None and not self.tool.get().startswith("叶片"):
            return
        if self.tool.get() in {"主脉", "主脉微调"}:
            if self._begin_midrib_drag(point, event):
                return
            if self.tool.get() == "主脉":
                if len(self.draft_midrib) >= 8:
                    self.status.set("最多使用8个控制点；可拖点微调或右键删除。")
                    return
                self.draft_midrib.append(list(point))
                self.request_render()
                self.status.set(f"已标 {len(self.draft_midrib)} 个主脉点，可拖动修正；完成后点击“完成主脉”。")
            else:
                self.status.set("请拖动黄色圆点或线段；双击线段可增加转折点。")
            return
        target = _paint_target(self.tool.get())
        previous = rec.get(target)
        history = rec.setdefault("undo", [])
        history.append((target, None if previous is None else previous.copy()))
        del history[:-8]
        self._painting = True
        self._last_point = point
        self.paint(point, point)

    def canvas_drag(self, event):
        if getattr(self, "_glare_erase_gesture", None) is not None:
            self.eraser_drag(event)
            return
        if getattr(self, "_reflection_gesture", None) is not None:
            self.reflection_drag(event)
            return
        if self.tool.get() == "浏览":
            self.pan_move(event)
            return
        if self._midrib_drag is not None:
            point = self.to_image(event, clip=True)
            if point is not None:
                self._drag_midrib(point)
            return
        if self.tool.get() == "标签框选" and self._label_roi_drag is not None:
            point = self.to_image(event, clip=True)
            if point is not None:
                self._label_roi_drag[2:] = list(point)
                self.request_render()
            return
        if self._painting:
            point = self.to_image(event, clip=True)
            if point is not None:
                self.paint(self._last_point, point)
                self._last_point = point

    def canvas_release(self, event):
        self._pan_start = None
        if getattr(self, "_glare_erase_gesture", None) is not None:
            self.eraser_release(event)
            return
        if getattr(self, "_reflection_gesture", None) is not None:
            self.reflection_release(event)
            return
        if self._midrib_drag is not None:
            self._finish_midrib_drag()
            return
        if self.tool.get() == "标签框选" and self._label_roi_drag is not None and self.current is not None:
            x0, y0, x1, y1 = self._label_roi_drag
            self._label_roi_drag = None
            self.tool.set("浏览")
            if self.current.get("ocr_pending"):
                self.status.set("标签仍在识别，本次框选未应用；完成后可重新框选。")
                self.request_render()
                return
            if abs(x1 - x0) < 7 or abs(y1 - y0) < 7:
                self.status.set("框选区域太小，请重新框住完整标签。")
                self.request_render()
                return
            h, w = self.current["rgb"].shape[:2]
            self.current["label_region"] = [min(x0, x1), min(y0, y1), min(w, max(x0, x1) + 1), min(h, max(y0, y1) + 1)]
            self.current["label_reviewed"] = False
            self.submit_ocr(self.current)
            self.request_render()
            return
        if self._painting and self.current is not None:
            self._painting = False
            self._last_point = None
            self.submit_analysis(self.current)

    def paint(self, start, end):
        rec = self.current
        if rec is None or rec.get("rgb") is None:
            return
        tool = self.tool.get()
        target = _paint_target(tool)
        if rec.get(target) is None:
            if rec.get("result") is None:
                if target != "leaf_override":
                    return
                rec[target] = np.zeros(rec["rgb"].shape[:2], dtype=bool)
            else:
                if target == "exclusion_override":
                    rec[target] = _optional_mask(rec["result"], "excluded_mask").copy()
                elif target == "lesion_override":
                    raw_lesions = getattr(rec["result"], "raw_lesion_mask", None)
                    rec[target] = (rec["result"].lesion_mask if raw_lesions is None else raw_lesions).copy()
                else:
                    rec[target] = rec["result"].leaf_mask.copy()
        try:
            radius = int(np.clip(self.brush_size.get(), 2, 160))
        except (ValueError, tk.TclError):
            radius = 16
        mask = rec[target].astype(np.uint8)
        value = 1 if tool.endswith("增加") else 0
        cv2.line(mask, start, end, value, radius * 2, lineType=cv2.LINE_8)
        cv2.circle(mask, end, radius, value, -1)
        rec[target] = mask.astype(bool)
        rec["reviewed"] = False
        self.reviewed.set(False)
        x1, y1 = self.to_canvas(start)
        x2, y2 = self.to_canvas(end)
        color = "#ff8367" if value else "#263c45"
        if target == "leaf_override" and value:
            color = "#65c883"
        elif target == "exclusion_override":
            color = "#b6bbc1" if value else "#ab72ca"
        self.canvas.create_line(x1, y1, x2, y2, width=max(1, radius * 2 * self.scale), fill=color, capstyle="round", tags="paint-preview")
        r = radius * self.scale
        self.canvas.create_oval(x2 - r, y2 - r, x2 + r, y2 + r, fill=color, outline="", tags="paint-preview")
        self._update_row(rec)

    def canvas_motion(self, event):
        self.canvas.delete("brush-cursor")
        if self.tool.get() in {"主脉", "主脉微调"}:
            hit = _midrib_hit(self, self._visible_midrib(), event)
            self.canvas.configure(cursor="sizing" if hit and hit[0] == "point" else "fleur" if hit else "crosshair")
            return
        if self.tool.get().startswith(("病斑", "叶片", "反光排除", "反光橡皮擦")) and self.to_image(event) is not None:
            try:
                minimum = 1 if self.tool.get() == "反光橡皮擦" else 2
                radius = int(np.clip(self.brush_size.get(), minimum, 160)) * self.scale
            except (ValueError, tk.TclError):
                radius = 16 * self.scale
            self.canvas.create_oval(event.x - radius, event.y - radius, event.x + radius, event.y + radius, outline="#ffffff", width=1, tags="brush-cursor")

    def canvas_wheel(self, event):
        if self._midrib_drag is not None or self._label_roi_drag is not None or getattr(self, "_reflection_gesture", None) is not None or getattr(self, "_glare_erase_gesture", None) is not None:
            return "break"
        if self.current is None or self.current.get("rgb") is None:
            return
        old_zoom = self.zoom
        self.zoom = float(np.clip(self.zoom * (1.18 if event.delta > 0 else 1 / 1.18), .45, 12))
        ratio = self.zoom / old_zoom
        center_x, center_y = self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2
        self.pan[0] = (self.pan[0] + center_x - event.x) * ratio - center_x + event.x
        self.pan[1] = (self.pan[1] + center_y - event.y) * ratio - center_y + event.y
        self.request_render()

    def pan_start(self, event):
        self._pan_start = (event.x, event.y, self.pan[0], self.pan[1])

    def pan_move(self, event):
        if self._pan_start:
            x, y, px, py = self._pan_start
            self.pan = [px + event.x - x, py + event.y - y]
            self.request_render()

    def export(self):
        if not self.records or self.exporting:
            return
        if self._midrib_drag is not None or (self.tool.get() == "主脉" and self.draft_midrib):
            self.status.set("请先完成当前主脉绘制，或按 Esc 取消草稿，再导出。")
            return
        if any(r.get("pending") or r.get("ocr_pending") or r.get("result") is None or r.get("error") for r in self.records):
            self.status.set("请等待全部照片识别完成；失败照片可重新识别或移除后再导出。")
            return
        folder = filedialog.askdirectory(title="选择结果保存位置（会新建独立批次文件夹）")
        if not folder:
            return
        records = []
        for rec in self.records:
            saved = dict(rec)
            saved["label_number_ledger"] = dict(self.label_number_ledger)
            saved["settings"] = copy.deepcopy(rec["settings"])
            for key in ("leaf_override", "lesion_override", "exclusion_override", "false_positive_override"):
                if saved.get(key) is not None:
                    saved[key] = saved[key].copy()
            records.append(saved)
        self.exporting = True
        self.active_jobs += 1
        self.progress.start(12)
        self.status.set("正在导出结果、图像和复核工程…未复核结果会明确标记。")
        self._update_batch()

        def worker():
            try:
                output = export_batch(records, folder)
                self.events.put(("export", output, None))
            except Exception as exc:
                self.events.put(("export", None, f"{type(exc).__name__}: {exc}"))
                _write_error_log(traceback.format_exc())
        self.executor.submit(worker)

    def open_session(self):
        path = filedialog.askopenfilename(title="打开已导出的复核工程 session.json", filetypes=[("复核工程", "session.json *.json")])
        if not path:
            return
        self.active_jobs += 1
        self.progress.start(12)
        self.status.set("正在打开复核工程…")

        def worker():
            try:
                self.events.put(("session", load_session(path), None))
            except Exception as exc:
                self.events.put(("session", None, f"{type(exc).__name__}: {exc}"))
                _write_error_log(traceback.format_exc())
        self.executor.submit(worker)

    def _accept_session(self, records):
        added = []
        for incoming in records:
            rec = dict(incoming)
            rec.update(revision=0, pending=False, error=None)
            rec.setdefault("sample_id", Path(rec["path"]).stem)
            rec.setdefault("source_path", rec["path"])
            rec.setdefault("treatment", "")
            rec.setdefault("ck_side", "right")
            rec.setdefault("midrib", None)
            rec.setdefault("midrib_mode", "polyline")
            rec.setdefault("leaf_override", None)
            rec.setdefault("lesion_override", None)
            rec.setdefault("exclusion_override", None)
            rec.setdefault("false_positive_override", None)
            source_stem = Path(rec.get("source_path") or rec["path"]).stem
            rec.setdefault("metadata_manual", bool(not rec.get("name_source") and (
                rec.get("treatment") or rec.get("sample_id", source_stem) != source_stem)))
            rec.setdefault("metadata_revision", 0)
            rec.setdefault("label_reviewed", False)
            rec.setdefault("photo_name_confirmed", False)
            for key, value in rec.get("label_number_ledger", {}).items():
                self.label_number_ledger[key] = max(self.label_number_ledger.get(key, 0), int(value))
            key, number = rec.get("label_key"), rec.get("replicate_index")
            if key and number:
                self.label_number_ledger[key] = max(self.label_number_ledger.get(key, 0), int(number))
            rec["iid"] = self.tree.insert("", "end", text=rec["sample_id"], values=("待复核",))
            self.records.append(rec)
            self._update_row(rec)
            added.append(rec)
        if added:
            self.tree.selection_set(added[0]["iid"])
            self.select_record(added[0])
            for rec in added:
                if rec.get("result") is None:
                    self.submit_analysis(rec)
        self.status.set(f"已打开复核工程，载入 {len(added)} 张照片。")

    def show_help(self):
        text = (
            "1. 导入照片，等待自动识别。每张照片一片叶，建议黑背景、均匀照明。\n\n"
            "2. 黄线从叶基指向叶尖。可选择平滑曲线或折线；建议依次沿主脉点3–8个控制点，再点完成。"
            "平滑曲线穿过每个控制点，画面曲线和实际测量分界一致；两点时仍为直线。"
            "画好的圆点可拖动拉伸，拖线可整体移动；也可以点击“拖动微调”。"
            "双击线段加控制点，右键删除控制点，Esc取消当前拖动。释放鼠标后自动更新枯斑抑制率。\n\n"
            "3. 照片统一显示为叶尖向下，右侧CK、左侧处理；测量仍保留原图坐标。"
            "若叶基/叶尖建议判反，请点“反转叶基 / 叶尖并重算”，这会重算真实分区，不只是转动照片。\n\n"
            "4. 调节灵敏度，使用画笔补画或擦除病斑。已手工修正的范围不会被自动调参覆盖。"
            "核对方向、病斑和排除区，并知悉反光区域不可判读后勾选复核；修改分析后需要重新复核。\n\n"
            "反光修正：上方第一行选“橡皮擦紫色”，调好半径，直接在紫色上按住鼠标擦除，"
            "松开即更新，不需要再确认。点“本图一键去除紫色”立即去除当前照片剩余紫色。"
            "这两种操作只从病斑中删除紫色候选，原图与半叶面积保留，已有灰色不可判读区不改判。"
            "点“撤销”可恢复整笔或整次一键；按住“看原图”对照，图像获得焦点后也可按住空格。"
            "修正只属于当前照片，切图不会复制到别图；紫色也可能是真实白斑，请核对未被误删。\n\n"
            "可选高级选区工具支持点选、矩形、自由圈选及Shift追加、Ctrl减选。"
            "高级工具的黄色选区需明确执行操作；“设不可判读”同时扣除有效面积和病斑并保留质量警告，"
            "“清除所选修正”可局部恢复。Esc取消未提交的选区或橡皮擦笔画。\n\n"
            "5. 标签：点击当前/全部标签识别，或勾选导入后自动识别。OCR在本机运行。"
            "读不清或有多个标签时，框选本张叶片对应的标签；全图重试可清除框选。"
            "在候选框修正文字，再点击采用候选并编号。"
            "也可手动填写处理名后点击“按当前处理名编R号”。\n\n"
            "同标签批量识别按导入顺序、逐张采用按操作顺序编标签_R1、标签_R2…；"
            "R号只是文件编号，不判定生物学重复。"
            "自动OCR保留手动填写的名称；原始照片文件名不变。\n\n"
            "6. 点击上方“核对名称 / 导出叶片”打开批次核名窗口，对照原图和标签预览，"
            "可采用多个方向的OCR候选，也可直接手填。选多张可统一处理并编号。"
            "核对最终样本名后点击“确认当前名称”或确认选中行，才会导出命名叶片照片副本；"
            "未确认照片会跳过。名称确认与病斑复核相互独立，编辑名称后要重新确认，原图不改。\n\n"
            "7. 原有导出按钮保存CSV、叠加图、掩膜及可重开的复核工程；保留整个导出文件夹。\n\n"
            "枯斑抑制率=(CK病斑面积−处理病斑面积)/CK病斑面积×100%。CK为0不计算，负值保留。"
            "无标尺时面积为px²。自动病斑和标签都是候选，需人工核对；反光、叶脉和伤口可造成误检。"
        )
        messagebox.showinfo("使用说明", text, parent=self)

    def _close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.destroy()

    def report_callback_exception(self, exc_type, exc, tb):
        details = "".join(traceback.format_exception(exc_type, exc, tb))
        path = _write_error_log(details)
        suffix = f"\n\n错误日志：{path}" if path else ""
        messagebox.showerror("操作未完成", f"{exc_type.__name__}: {exc}{suffix}", parent=self)


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--ocr-probe":
        from ocr_bundle import probe
        raise SystemExit(probe(sys.argv[2], sys.argv[3], require_rapid="--require-rapid" in sys.argv[4:]))
    if len(sys.argv) >= 3 and sys.argv[1] == "--self-test":
        from runtime_check import run
        raise SystemExit(run(sys.argv[2], sys.argv[3:]))
    app = LeafApp()
    app.mainloop()


if __name__ == "__main__":
    main()
