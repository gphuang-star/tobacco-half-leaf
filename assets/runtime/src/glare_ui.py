"""Uncommitted reflection selections; corrections require an explicit action."""
from __future__ import annotations

import math
import tkinter as tk
import numpy as np

from reflection_tools import (select_component, polygon_mask, display_polygon_to_source,
                              combine_selection, apply_selection, erasable_glare_mask,
                              erase_glare, brush_stroke_mask)


REFLECTION_TOOLS = {"反光点选": "point", "反光矩形": "rectangle", "反光圈选": "lasso"}


class ReflectionSelectionMixin:
    def set_glare_eraser(self):
        self.cancel_reflection_selection(quiet=True)
        self._original_compare_view = None
        self.tool.set("反光橡皮擦")
        self.view.set("反光检查")
        self.draft_midrib = []
        self.edit_midrib = None
        self._midrib_drag = None
        self._label_roi_drag = None
        self.canvas.configure(cursor="crosshair")
        self.status.set("直接在紫色上按住鼠标擦除，松开即更新；也可点“本图一键去除紫色”。撤销可恢复上一笔，原图和半叶面积保留。")
        self.request_render()

    def eraser_press(self, event):
        rec = self.current
        if rec is None or rec.get("result") is None or rec.get("pending"):
            self.status.set("请先等待当前照片计算完成。")
            return True
        if hasattr(self.canvas, "focus_set"):
            self.canvas.focus_set()
        transform = getattr(self, "view_transform", None)
        try:
            radius = max(1, min(160, int(self.brush_size.get())))
        except (TypeError, ValueError, tk.TclError):
            radius = 16
        gesture = dict(record=rec, mask=np.zeros_like(rec["result"].leaf_mask, dtype=bool),
                       allowed=erasable_glare_mask(rec), radius=radius, scale=float(self.scale), offset=tuple(self.offset),
                       inverse=None if transform is None else np.asarray(transform["inverse"]).copy(), last=None)
        self._glare_erase_gesture = gesture
        self.eraser_drag(event)
        return True

    def eraser_drag(self, event):
        gesture = getattr(self, "_glare_erase_gesture", None)
        if gesture is None:
            return False
        if gesture["record"] is not self.current or self.current.get("pending"):
            self._glare_erase_gesture = None
            self.request_render()
            return True
        point = display_polygon_to_source([(float(event.x), float(event.y))], scale=gesture["scale"],
                                          offset=gesture["offset"], inverse=gesture["inverse"])[0]
        start = point if gesture["last"] is None else gesture["last"]
        stroke = brush_stroke_mask(gesture["mask"].shape, start, point, gesture["radius"])
        gesture["mask"] |= stroke & gesture["allowed"]
        gesture["last"] = point
        self.request_render()
        return True

    def eraser_release(self, event):
        gesture = getattr(self, "_glare_erase_gesture", None)
        if gesture is None:
            return False
        self.eraser_drag(event)
        if getattr(self, "_glare_erase_gesture", None) is None:
            return True
        self._glare_erase_gesture = None
        rec = self.current
        if gesture["record"] is not rec or rec.get("pending"):
            self.request_render()
            return True
        if erase_glare(rec, region=gesture["mask"], history_limit=20):
            rec["reviewed"] = False
            self.reviewed.set(False)
            self.submit_analysis(rec)
            self.status.set("本笔紫色已直接去除；原图、半叶面积及不可判读区保留。点撤销可恢复整笔。")
        else:
            self.status.set("本笔没有碰到仍需去除的紫色，数值未变。")
        self.request_render()
        return True

    def erase_all_glare(self):
        rec = self.current
        if rec is None or rec.get("result") is None or rec.get("pending"):
            self.status.set("请先等待当前照片计算完成。")
            return
        self.cancel_reflection_selection(quiet=True)
        if not erase_glare(rec, region=None, history_limit=20):
            self.status.set("本图已没有仍需去除的紫色，数值未变。")
            return
        rec["reviewed"] = False
        self.reviewed.set(False)
        self.view.set("反光检查")
        self.submit_analysis(rec)
        self.status.set("已一键去除本图剩余紫色；只作用当前照片，原图和半叶面积保留，撤销可恢复。")

    def set_reflection_tool(self, mode="point"):
        self._glare_erase_gesture = None
        names = {value: key for key, value in REFLECTION_TOOLS.items()}
        self.tool.set(names.get(mode, "反光点选"))
        self._original_compare_view = None
        self._reflection_gesture = None
        self.draft_midrib = []
        self.edit_midrib = None
        self._midrib_drag = None
        self._label_roi_drag = None
        self.view.set("反光检查")
        self.canvas.configure(cursor="crosshair")
        self.status.set("先选黄区、对照原图，再确认误检或设不可判读。Shift追加、Ctrl减选；Esc取消，尚未确认不会改变数值。")
        self.request_render()

    @staticmethod
    def _selection_operation(event):
        state = int(getattr(event, "state", 0))
        return "subtract" if state & 0x0004 else "add" if state & 0x0001 else "replace"

    def _selection_notice(self):
        mask = getattr(self, "reflection_selection", None)
        pixels = int(mask.sum()) if mask is not None else 0
        label = getattr(self, "selection_status", None)
        if label is not None:
            label.set(f"待选 {pixels:,} px² · 未确认不改数值" if pixels else "未选择区域 · 只修正当前照片")

    def cancel_reflection_selection(self, quiet=False):
        self.reflection_selection = None
        self._reflection_gesture = None
        self._glare_erase_gesture = None
        self._selection_notice()
        self.request_render()
        if not quiet:
            self.status.set("已取消待选区域；病斑数值与已确认修正均未改变。")

    def reflection_press(self, event):
        mode = REFLECTION_TOOLS.get(self.tool.get())
        if mode is None:
            return False
        rec = self.current
        if rec is None or rec.get("result") is None or rec.get("pending"):
            self.status.set("请先等待当前照片识别完成，再选择反光区域。")
            return True
        canvas = self.canvas
        if hasattr(canvas, "focus_set"):
            canvas.focus_set()
        operation = self._selection_operation(event)
        if mode == "point":
            point = self.to_image(event)
            if point is None:
                return True
            result = rec["result"]
            glare = erasable_glare_mask(rec)
            fallback = getattr(result, "raw_lesion_mask", None)
            incoming = select_component(glare, point, fallback_mask=fallback)
            self.reflection_selection = combine_selection(getattr(self, "reflection_selection", None), incoming, operation=operation)
            self._selection_notice()
            self.request_render()
            if not incoming.any():
                self.status.set("此处没有独立候选；可用矩形或自由圈选手工选择。未修改病斑数值。")
            return True
        transform = getattr(self, "view_transform", None)
        self._reflection_gesture = dict(
            mode=mode, points=[(float(event.x), float(event.y))], operation=operation, record=rec,
            original=None if getattr(self, "reflection_selection", None) is None else self.reflection_selection.copy(),
            scale=float(self.scale), offset=tuple(self.offset),
            inverse=None if transform is None else np.asarray(transform["inverse"]).copy(),
        )
        return True

    def _preview_reflection_gesture(self):
        gesture = getattr(self, "_reflection_gesture", None)
        if gesture is None or gesture["record"] is not self.current:
            return
        points = gesture["points"]
        if gesture["mode"] == "rectangle":
            ax, ay = points[0]
            bx, by = points[-1]
            # All FOUR display corners are mapped back. A rotated rectangle
            # becomes a source polygon, never an oversized source-axis bbox.
            vertices = [(ax, ay), (bx, ay), (bx, by), (ax, by)]
        else:
            vertices = points
        if len(vertices) < 3:
            return
        original_points = display_polygon_to_source(vertices, scale=gesture["scale"], offset=gesture["offset"], inverse=gesture["inverse"])
        result = self.current["result"]
        incoming = polygon_mask(result.leaf_mask.shape, original_points, leaf_mask=result.leaf_mask)
        self.reflection_selection = combine_selection(gesture["original"], incoming, operation=gesture["operation"])
        self._selection_notice()
        self.request_render()

    def reflection_drag(self, event):
        gesture = getattr(self, "_reflection_gesture", None)
        if gesture is None:
            return False
        if gesture["record"] is not self.current:
            self.cancel_reflection_selection(quiet=True)
            return True
        point = (float(event.x), float(event.y))
        if gesture["mode"] == "rectangle":
            gesture["points"] = [gesture["points"][0], point]
        elif math.dist(gesture["points"][-1], point) >= 2:
            gesture["points"].append(point)
        self._preview_reflection_gesture()
        return True

    def reflection_release(self, event):
        gesture = getattr(self, "_reflection_gesture", None)
        if gesture is None:
            return False
        if gesture["record"] is not self.current:
            self.cancel_reflection_selection(quiet=True)
            return True
        self.reflection_drag(event)
        self._reflection_gesture = None
        self._selection_notice()
        self.status.set("黄色为待选区域，尚未改数值。请对照原图，选择“确认误检”或“设不可判读”；Esc取消。")
        self.request_render()
        return True

    def confirm_reflection(self, action="false_positive"):
        rec = self.current
        selection = getattr(self, "reflection_selection", None)
        if rec is None or rec.get("result") is None or rec.get("pending"):
            self.status.set("请等待当前照片识别完成后再确认修正。")
            return
        if selection is None or not selection.any():
            self.status.set("请先点选一个候选、矩形选择或自由圈选区域，再确认。")
            return
        changed = apply_selection(rec, selection, action=action, history_limit=20)
        if not changed:
            self.status.set("所选区域无需更改；现有修正与数值保持不变。")
            return
        rec["reviewed"] = False
        self.reviewed.set(False)
        self.cancel_reflection_selection(quiet=True)
        self.submit_analysis(rec)
        messages = {
            "false_positive": "已确认健康组织上的反光误检：仅从病斑中删除，半叶面积保留；请重新复核。",
            "unreadable": "已设为不可判读：同时扣除有效面积和病斑；质量警告保留，明显反光建议重拍。",
            "restore": "已清除所选区域的误检/不可判读修正并恢复候选；请重新复核。",
        }
        self.status.set(messages.get(action, "当前照片修正已更新。"))

    def undo_reflection_or_paint(self):
        self.undo_paint()

    def show_overlay_view(self):
        self.end_original_compare()
        self.view.set("叠加图")
        self.request_render()

    def begin_original_compare(self, event=None):
        if event is not None and getattr(event, "keysym", None) == "space":
            focus = self.focus_get()
            if focus is not self.canvas:
                return None
        if getattr(self, "_original_compare_view", None) is None:
            self._original_compare_view = self.view.get()
            self.view.set("原图")
            self.request_render()
        return "break"

    def end_original_compare(self, event=None):
        original = getattr(self, "_original_compare_view", None)
        if original is not None:
            self._original_compare_view = None
            self.view.set(original)
            self.request_render()
            return "break"
        return None
