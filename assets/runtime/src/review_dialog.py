"""Explicit, photo-by-photo naming review and leaf-photo export workspace."""
from __future__ import annotations

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import re
import unicodedata
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

from PIL import Image, ImageTk

from label_naming import apply_label
from leaf_analysis import load_rgb
from orientation import tip_down_transform, warp_rgb


def edit_photo_metadata(record, *, treatment=None, sample_id=None):
    changed = False
    for key, value in (("treatment", treatment), ("sample_id", sample_id)):
        if value is not None and str(record.get(key, "")) != str(value):
            record[key] = str(value)
            changed = True
    if changed:
        record.update(photo_name_confirmed=False, label_reviewed=False, metadata_manual=True,
                      name_source="manual", metadata_revision=record.get("metadata_revision", 0) + 1)
    return record


def confirm_photo_name(record, records):
    from leaf_photo_export import validate_photo_name
    name = validate_photo_name(record.get("sample_id", ""))
    if not name:
        raise ValueError("请先填写最终样本名，再确认名称。")
    if re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or name.endswith((".", " ")):
        raise ValueError("样本名不能包含文件名禁用字符或以句点结尾，请修改最终样本名。")
    if name.split(".", 1)[0].rstrip(" .").upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
        raise ValueError("该样本名是 Windows 保留名称，请增加处理前缀。")
    if any(other is not record and other.get("photo_name_confirmed") and
           unicodedata.normalize("NFKC", str(other.get("sample_id", "")).strip()).casefold() == unicodedata.normalize("NFKC", name).casefold() for other in records):
        raise ValueError(f"已有确认样本使用“{name}”，请使用不同的最终样本名。")
    record.update(sample_id=name, photo_name_confirmed=True, label_reviewed=True,
                  metadata_manual=True, metadata_revision=record.get("metadata_revision", 0) + 1)
    return record


def apply_group_name(records, selected, label, ledger=None):
    selected = list(selected)
    if not str(label).strip():
        raise ValueError("请先填写统一处理名。")
    for record in records:
        if any(item is record for item in selected):
            apply_label(record, label, records, confirmed=False, source="manual_label", ledger=ledger)
            record.update(photo_name_confirmed=False, metadata_manual=True,
                          metadata_revision=record.get("metadata_revision", 0) + 1)
    return selected


def candidate_choices(record):
    payload = record.get("label_ocr") or {}
    choices = []
    drafted = str(record.get("label_candidate_text", "")).strip()
    if drafted:
        choices.append(drafted)
    for item in payload.get("candidates", []):
        value = str(item.get("text", "")).strip()
        if value and value not in choices:
            choices.append(value)
    for value in (record.get("label_candidate_text", ""), payload.get("text", "")):
        value = str(value).strip()
        if value and value not in choices:
            choices.append(value)
    return choices


class NameReviewDialog(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.records = app.records
        self.current = None
        self._loading = False
        self._export_future = None
        self._photo_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="leaf-photo-export")
        self._preview_key = None
        self._row_values = {}
        self.title("核对名称 / 导出叶片")
        self.geometry(f"{min(1480, self.winfo_screenwidth()-90)}x{min(940, self.winfo_screenheight()-100)}")
        self.minsize(1020, 700)
        self.transient(app)
        self.configure(background="#f1f4f6")
        self.treatment = tk.StringVar()
        self.sample = tk.StringVar()
        self.candidate = tk.StringVar()
        self.group = tk.StringVar()
        self.notice = tk.StringVar(value="先对照照片和标签核对名称；只有明确确认的名称可以导出。病斑复核状态独立保留。")
        self._build()
        self.treatment.trace_add("write", self._fields_changed)
        self.sample.trace_add("write", self._fields_changed)
        self.candidate.trace_add("write", self._candidate_changed)
        self.refresh_rows()
        if self.records:
            index = next((i for i, r in enumerate(self.records) if r is app.current), 0)
            self.table.selection_set(str(index))
            self.table.focus(str(index))
            self.load_record(self.records[index])
        self.grab_set()
        self._poll_job = self.after(400, self._poll)

    def _build(self):
        ttk.Label(self, text="核对名称 / 导出叶片", style="Title.TLabel").pack(anchor="w", padx=15, pady=(12, 4))
        ttk.Label(self, text="多选行可统一处理名并自动编 R 号。OCR失败时直接手填；确认名称后仅导出照片副本，原图不改。", wraplength=1250).pack(anchor="w", padx=15, pady=(0, 10))
        body = ttk.Frame(self, padding=(15, 0))
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        previews = ttk.Frame(body, style="Card.TFrame", padding=8)
        previews.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        ttk.Label(previews, text="原照片", style="Card.TLabel").pack(anchor="w")
        self.photo_canvas = tk.Canvas(previews, width=365, height=360, background="#10212a", highlightthickness=0)
        self.photo_canvas.pack(fill="both", expand=True)
        ttk.Label(previews, text="标签区域 / OCR候选", style="Card.TLabel").pack(anchor="w", pady=(9, 3))
        self.label_canvas = tk.Canvas(previews, width=365, height=135, background="#10212a", highlightthickness=0)
        self.label_canvas.pack(fill="x")
        self.ocr_note = ttk.Label(previews, text="", style="Muted.TLabel", wraplength=350)
        self.ocr_note.pack(anchor="w", pady=(6, 0))
        self.photo_canvas.bind("<Configure>", lambda event: self.preview())
        self.label_canvas.bind("<Configure>", lambda event: self.preview())
        details = ttk.Frame(body)
        details.grid(row=0, column=1, sticky="nsew")
        details.rowconfigure(0, weight=1)
        details.columnconfigure(0, weight=1)
        table_frame = ttk.Frame(details)
        table_frame.grid(row=0, column=0, sticky="nsew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        self.table = ttk.Treeview(table_frame, columns=("original", "ocr", "treatment", "name", "confirmed"), show="headings", selectmode="extended", height=11)
        for key, label, width in (("original", "原文件", 140), ("ocr", "OCR候选", 160), ("treatment", "处理名", 145), ("name", "最终样本名", 180), ("confirmed", "已确认", 70)):
            self.table.heading(key, text=label)
            self.table.column(key, width=width, minwidth=60, stretch=key != "confirmed")
        self.table.grid(row=0, column=0, sticky="nsew")
        self.table.bind("<<TreeviewSelect>>", self._select)
        yscroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll = ttk.Scrollbar(table_frame, orient="horizontal", command=self.table.xview)
        xscroll.grid(row=1, column=0, sticky="ew")
        self.table.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        fields = ttk.LabelFrame(details, text="当前照片名称（可直接手填）", padding=10)
        fields.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        fields.columnconfigure(1, weight=1)
        ttk.Label(fields, text="OCR候选").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.choices = ttk.Combobox(fields, textvariable=self.candidate)
        self.choices.grid(row=0, column=1, sticky="ew")
        ttk.Button(fields, text="采用候选并编号", command=self.adopt_candidate).grid(row=0, column=2, padx=(7, 0))
        ttk.Label(fields, text="处理名").grid(row=1, column=0, sticky="w", pady=(7, 0))
        self.treatment_entry = ttk.Entry(fields, textvariable=self.treatment)
        self.treatment_entry.grid(row=1, column=1, sticky="ew", pady=(7, 0))
        ttk.Button(fields, text="按处理名编 R 号", command=self.number_current).grid(row=1, column=2, padx=(7, 0), pady=(7, 0))
        ttk.Label(fields, text="最终样本名").grid(row=2, column=0, sticky="w", pady=(7, 0))
        self.sample_entry = ttk.Entry(fields, textvariable=self.sample)
        self.sample_entry.grid(row=2, column=1, sticky="ew", pady=(7, 0))
        ttk.Button(fields, text="确认当前名称", style="Accent.TButton", command=self.confirm_current).grid(row=2, column=2, padx=(7, 0), pady=(7, 0))
        navigation = ttk.Frame(details)
        navigation.grid(row=2, column=0, sticky="ew", pady=7)
        ttk.Button(navigation, text="上一张", command=lambda: self.step(-1)).pack(side="left")
        ttk.Button(navigation, text="下一张", command=lambda: self.step(1)).pack(side="left", padx=6)
        ttk.Button(navigation, text="重试当前 OCR", command=self.retry_ocr).pack(side="right")
        group = ttk.LabelFrame(details, text="多张叶片统一处理", padding=10)
        group.grid(row=3, column=0, sticky="ew")
        group.columnconfigure(0, weight=1)
        ttk.Entry(group, textvariable=self.group).grid(row=0, column=0, sticky="ew")
        ttk.Button(group, text="给选中行统一处理并编号", command=self.group_selected).grid(row=0, column=1, padx=(7, 0))
        ttk.Button(group, text="确认选中行名称", command=self.confirm_selected).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        footer = ttk.Frame(self, padding=15)
        footer.pack(fill="x")
        self.selected_export = ttk.Button(footer, text="导出选中已确认叶片", command=lambda: self.export_photos(True))
        self.selected_export.pack(side="left")
        self.all_export = ttk.Button(footer, text="导出全部已确认叶片", style="Accent.TButton", command=lambda: self.export_photos(False))
        self.all_export.pack(side="left", padx=7)
        ttk.Button(footer, text="关闭", command=self.close).pack(side="right")
        ttk.Label(self, textvariable=self.notice, wraplength=1350).pack(anchor="w", padx=15, pady=(0, 12))
        self.protocol("WM_DELETE_WINDOW", self.close)

    def selected(self):
        return [self.records[int(i)] for i in self.table.selection() if int(i) < len(self.records)]

    def refresh_rows(self):
        for i, rec in enumerate(self.records):
            payload = rec.get("label_ocr") or {}
            values = (Path(rec.get("source_path") or rec["path"]).name, payload.get("text", ""),
                      rec.get("treatment", ""), rec.get("sample_id", ""), "是" if rec.get("photo_name_confirmed") else "待确认")
            if not self.table.exists(str(i)):
                self.table.insert("", "end", iid=str(i), values=values)
            elif self._row_values.get(i) != values:
                self.table.item(str(i), values=values)
            self._row_values[i] = values

    def _select(self, event=None):
        selected = self.selected()
        focus = self.table.focus()
        target = self.records[int(focus)] if focus and focus in self.table.selection() else (selected[0] if selected else None)
        if target is not None and target is not self.current:
            self.load_record(target)

    def load_record(self, rec):
        self.current = rec
        self._loading = True
        self.treatment.set(rec.get("treatment", ""))
        self.sample.set(rec.get("sample_id", ""))
        choices = candidate_choices(rec)
        self.choices.configure(values=choices)
        self.candidate.set(choices[0] if choices else "")
        self._loading = False
        self.preview()

    def _fields_changed(self, *args):
        if self._loading or self.current is None:
            return
        edit_photo_metadata(self.current, treatment=self.treatment.get(), sample_id=self.sample.get())
        self.app._update_row(self.current)
        self.refresh_rows()
        self.notice.set("名称已修改，照片名称确认已取消；检查后点击“确认当前名称”。")

    def _candidate_changed(self, *args):
        if not self._loading and self.current is not None:
            self.current["label_candidate_text"] = self.candidate.get()
            self.current["_candidate_revision"] = self.current.get("_candidate_revision", 0) + 1
            self.preview()

    def preview(self):
        rec = self.current
        if rec is None:
            return
        try:
            rgb = rec.get("rgb")
            if rgb is None:
                rgb = load_rgb(rec["path"])
                rec["rgb"] = rgb
            image = Image.fromarray(rgb)
            payload = rec.get("label_ocr") or {}
            candidates = payload.get("candidates", [])
            region = rec.get("label_region") or payload.get("region")
            matched = next((c for c in candidates if c.get("text") == self.candidate.get()), None)
            if matched and matched.get("region"):
                region = matched["region"]
            if not region:
                region = next((c.get("region") for c in candidates if c.get("region")), None)
            rotation = int((matched or {}).get("rotation", payload.get("orientation", 0)) or 0)
            result = rec.get("result")
            midrib = rec.get("midrib") or (getattr(result, "midrib_control_points", None) or result.midrib if result is not None else [])
            preview_key = (id(rec), id(rgb), tuple(region or []), rotation, rec.get("ocr_pending"), rec.get("photo_name_confirmed"),
                           tuple(tuple(p) for p in midrib),
                           self.photo_canvas.winfo_width(), self.photo_canvas.winfo_height(),
                           self.label_canvas.winfo_width(), self.label_canvas.winfo_height())
            if preview_key == self._preview_key:
                return
            self._preview_key = preview_key
            try:
                upright = Image.fromarray(warp_rgb(rgb, tip_down_transform(rgb.shape[:2], midrib))) if len(midrib) >= 2 else image
            except ValueError:
                upright = image
            self._photo = self._draw(self.photo_canvas, upright)
            label_image = image.crop(tuple(map(int, region))) if region else image
            if rotation % 360:
                label_image = label_image.rotate(rotation, expand=True)
            self._label_photo = self._draw(self.label_canvas, label_image)
            self.ocr_note.configure(text=("识别中…可先手动填写名称。" if rec.get("ocr_pending") else
                                        "OCR未识别出标签，可直接手动填写处理名和最终样本名。" if not payload.get("text") else
                                        "可从多个方向的候选中选择，或直接更正文字。") + ("\n当前名称已确认。" if rec.get("photo_name_confirmed") else "\n当前名称尚未确认。"))
        except Exception as exc:
            self.ocr_note.configure(text=f"预览失败，可继续手动填写名称：{exc}")

    @staticmethod
    def _draw(canvas, image):
        canvas.delete("all")
        width, height = max(canvas.winfo_width(), 350), max(canvas.winfo_height(), 120)
        image = image.copy()
        image.thumbnail((width - 12, height - 12), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        canvas.create_image(width / 2, height / 2, image=photo)
        return photo

    def _changed_rows(self):
        for rec in self.records:
            self.app._update_row(rec)
        self.refresh_rows()
        if self.current is not None:
            self.load_record(self.current)

    def adopt_candidate(self):
        if self.current is None:
            return
        try:
            apply_group_name(self.records, [self.current], self.candidate.get(), self.app.label_number_ledger)
        except ValueError as exc:
            self.notice.set(str(exc))
            return
        self._changed_rows()
        self.notice.set("已采用候选并编号，请核对最终样本名后确认。")

    def number_current(self):
        if self.current is None:
            return
        try:
            apply_group_name(self.records, [self.current], self.treatment.get(), self.app.label_number_ledger)
        except ValueError as exc:
            self.notice.set(str(exc))
            return
        self._changed_rows()

    def group_selected(self):
        selected = self.selected()
        if not selected:
            self.notice.set("请先在表格中选择一张或多张叶片。")
            return
        try:
            apply_group_name(self.records, selected, self.group.get(), self.app.label_number_ledger)
        except ValueError as exc:
            self.notice.set(str(exc))
            return
        self._changed_rows()
        self.notice.set(f"已给 {len(selected)} 张统一处理并编号；检查表格后再确认名称。")

    def confirm_current(self):
        if self.current is None:
            return
        try:
            confirm_photo_name(self.current, self.records)
        except ValueError as exc:
            self.notice.set(str(exc))
            return
        self._changed_rows()
        self.notice.set("当前照片名称已确认；这不会改变病斑复核状态。")

    def confirm_selected(self):
        selected = self.selected()
        if not selected:
            self.notice.set("请先选择需要确认的行。")
            return
        # Validate the entire selection before committing any confirmation.
        staged = [dict(rec) for rec in self.records]
        try:
            for i, rec in enumerate(self.records):
                if any(item is rec for item in selected):
                    confirm_photo_name(staged[i], staged)
        except ValueError as exc:
            self.notice.set(str(exc))
            return
        for rec in selected:
            confirm_photo_name(rec, self.records)
        self._changed_rows()
        self.notice.set(f"已明确确认 {len(selected)} 张照片名称。")

    def step(self, delta):
        if not self.records:
            return
        index = next((i for i, r in enumerate(self.records) if r is self.current), 0)
        index = min(len(self.records) - 1, max(0, index + delta))
        self.table.selection_set(str(index))
        self.table.focus(str(index))
        self.table.see(str(index))
        self.load_record(self.records[index])

    def retry_ocr(self):
        if self.current is not None:
            self.app.submit_ocr(self.current)
            self.notice.set("正在识别多个标签候选；您仍可直接手动填写，不必等待。")

    def export_photos(self, selected_only):
        if self._export_future is not None:
            return
        source = self.selected() if selected_only else self.records
        confirmed = [rec for rec in source if rec.get("photo_name_confirmed") and str(rec.get("sample_id", "")).strip() and rec.get("result") is not None]
        skipped = len(source) - len(confirmed)
        if not confirmed:
            self.notice.set(f"没有可导出的已确认且已识别叶片；跳过 {skipped} 张未确认或未识别照片。")
            return
        if any(rec.get("pending") for rec in confirmed):
            self.notice.set("已确认照片的叶片分割仍在更新；请稍候再导出。名称仍可继续核对。")
            return
        folder = filedialog.askdirectory(title="选择命名叶片照片副本的保存位置", parent=self)
        if not folder:
            return
        from leaf_photo_export import export_leaf_photos
        records = [dict(rec) for rec in source]
        self._export_future = self._photo_executor.submit(export_leaf_photos, records, folder, margin_px=12)
        self.selected_export.configure(state="disabled")
        self.all_export.configure(state="disabled")
        self.notice.set(f"正在导出 {len(confirmed)} 张已确认叶片副本；跳过 {skipped} 张未确认或未识别，原图不改。")

    def _poll(self):
        if not self.winfo_exists():
            return
        self.refresh_rows()
        if self.current is not None:
            choices = candidate_choices(self.current)
            self.choices.configure(values=choices)
            if choices and not self.candidate.get() and self.focus_get() is not self.choices:
                self._loading = True
                self.candidate.set(choices[0])
                self._loading = False
            if self.focus_get() not in (self.treatment_entry, self.sample_entry, self.choices):
                if self.treatment.get() != self.current.get("treatment", "") or self.sample.get() != self.current.get("sample_id", ""):
                    self.load_record(self.current)
            self.preview()
        if self._export_future is not None and self._export_future.done():
            future, self._export_future = self._export_future, None
            self.selected_export.configure(state="normal")
            self.all_export.configure(state="normal")
            try:
                output = future.result()
                self.notice.set(f"已导出命名叶片照片副本：{output}")
                messagebox.showinfo("叶片照片已导出", str(output), parent=self)
            except Exception as exc:
                self.notice.set(f"导出未完成：{exc}；原图未改动。")
        self._poll_job = self.after(400, self._poll)

    def close(self):
        if self._export_future is not None:
            self.notice.set("叶片照片正在导出，请完成后关闭此窗口。")
            return
        if self.app.current is not None:
            self.app._sync_label_fields(self.app.current)
        self.app._update_batch()
        self._photo_executor.shutdown(wait=False, cancel_futures=True)
        if self._poll_job is not None:
            self.after_cancel(self._poll_job)
        self.grab_release()
        self.destroy()
