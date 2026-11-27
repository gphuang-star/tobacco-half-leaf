/* Separate proposals and reviewed two-channel human annotation. */
(function (global) {
  'use strict';
  const MAX_SIZE = 2048, HISTORY_LIMIT = 12;
  const AUX_TABLE = [['proposalRejected', 'proposal_rejected_png'], ['proposalAdopted', 'proposal_adopted_png'], ['glareRejected', 'glare_rejected_png'], ['glareAdopted', 'glare_adopted_png'], ['normalAdopted', 'normal_adopted_png']];
  const TOOL_HINTS = {
    lesion: '病斑：涂出真实病斑区域，反光标记会保留。',
    glare: '反光：只标反光，不把这里自动当成正常或无病斑。',
    normal: '正常：只涂您看清是正常的组织，反光标记会保留。',
    erase: '橡皮擦：把两种标注恢复为未知。',
    unclear: '看不清：病斑恢复未知，同时标记反光。',
    proposal_keep: '点保留整块：点击病斑或反光候选，整块采用；已有手工标注保留。',
    proposal_remove_lesion: '点删病斑：整块拒绝候选；只撤回候选采用的病斑，不碰原有手画或反光。',
    proposal_remove_glare: '点删反光：整块拒绝紫色候选；保留重叠的病斑标注。'
  };

  function ensureAux(record) { const size = record.width * record.height; for (const [key] of AUX_TABLE) if (!record[key] || record[key].length !== size) record[key] = new Uint8Array(size); }
  function auxValue(record, i) { return AUX_TABLE.reduce((value, [key], bit) => value | (record[key]?.[i] ? 1 << bit : 0), 0); }
  function setAuxValue(record, i, value) { for (let bit = 0; bit < AUX_TABLE.length; bit++) record[AUX_TABLE[bit][0]][i] = value & (1 << bit) ? 2 : 0; }
  function noteBefore(map, i, before, after) { if (before !== after && !map.has(i)) map.set(i, before); }

  function componentIndices(mask, width, height, point) {
    const x = Math.floor(point[0]), y = Math.floor(point[1]);
    if (x < 0 || y < 0 || x >= width || y >= height || !mask[y * width + x]) return new Uint32Array();
    const queue = new Uint32Array(width * height), seen = new Uint8Array(width * height); let head = 0, tail = 1; queue[0] = y * width + x; seen[queue[0]] = 1;
    while (head < tail) { const i = queue[head++], px = i % width, py = Math.floor(i / width); for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { if ((!dx && !dy) || px + dx < 0 || px + dx >= width || py + dy < 0 || py + dy >= height) continue; const n = i + dy * width + dx; if (mask[n] && !seen[n]) { seen[n] = 1; queue[tail++] = n; } } }
    return queue.slice(0, tail);
  }

  function adoptProposal(record, indices = null, head = 'all') {
    ensureAux(record); const changes = new Map(), auxChanges = new Map(), p = record.proposal;
    if (!p) return { changes, auxChanges };
    const size = indices ? indices.length : record.width * record.height;
    for (let j = 0; j < size; j++) {
      const i = indices ? indices[j] : j, before = record.lesion[i] | (record.glare[i] << 2), oldAux = auxValue(record, i);
      if ((head === 'all' || head === 'lesion') && p.lesion[i] === 2) {
        if (head === 'lesion') record.proposalRejected[i] = 0;
        if (!record.proposalRejected[i] && record.lesion[i] === 0) { record.lesion[i] = 2; record.proposalAdopted[i] = 2; }
      }
      if ((head === 'all' || head === 'glare') && p.glare[i] === 2) {
        if (head === 'glare') record.glareRejected[i] = 0;
        if (!record.glareRejected[i] && record.glare[i] === 0) { record.glare[i] = 2; record.glareAdopted[i] = 2; }
      }
      // Only explicit, displayed normal patches provide negative samples.
      // Neither a lesion nor glare proposal infers the other head's absence.
      if (head === 'all' && p.normal?.[i] === 2 && !p.lesion[i] && !p.glare[i] && record.lesion[i] !== 2 && record.glare[i] !== 2) { let filled = false; if (!record.lesion[i]) { record.lesion[i] = 1; filled = true; } if (!record.glare[i]) { record.glare[i] = 1; filled = true; } if (filled) record.normalAdopted[i] = 2; }
      noteBefore(changes, i, before, record.lesion[i] | (record.glare[i] << 2)); noteBefore(auxChanges, i, oldAux, auxValue(record, i));
    }
    return { changes, auxChanges };
  }

  function rejectProposalComponent(record, indices, head = 'lesion') {
    ensureAux(record); const changes = new Map(), auxChanges = new Map();
    for (const i of indices) {
      const before = record.lesion[i] | (record.glare[i] << 2), oldAux = auxValue(record, i);
      if (head === 'glare') { record.glareRejected[i] = 2; if (record.glareAdopted[i] && record.glare[i] === 2) record.glare[i] = 0; record.glareAdopted[i] = 0; }
      else { record.proposalRejected[i] = 2; if (record.proposalAdopted[i] && record.lesion[i] === 2) record.lesion[i] = 0; record.proposalAdopted[i] = 0; }
      noteBefore(changes, i, before, record.lesion[i] | (record.glare[i] << 2)); noteBefore(auxChanges, i, oldAux, auxValue(record, i));
    }
    return { changes, auxChanges };
  }

  function applyPixel(lesion, glare, index, tool) {
    const before = lesion[index] | (glare[index] << 2);
    if (tool === 'lesion') { lesion[index] = 2; if (!glare[index]) glare[index] = 1; }
    else if (tool === 'glare') glare[index] = 2;
    else if (tool === 'normal') { lesion[index] = 1; if (!glare[index]) glare[index] = 1; }
    else if (tool === 'unclear') { lesion[index] = 0; glare[index] = 2; }
    else if (tool === 'erase') { lesion[index] = 0; glare[index] = 0; }
    else throw new Error('未知标注工具');
    return before !== (lesion[index] | (glare[index] << 2));
  }

  function paintSegment(record, start, end, radius, tool, changes = new Map(), auxChanges = new Map()) {
    ensureAux(record);
    const { width: w, height: h, lesion, glare } = record;
    const ax = +start[0], ay = +start[1], bx = +end[0], by = +end[1];
    radius = Math.max(1, Math.min(300, +radius || 1));
    const x0 = Math.max(0, Math.floor(Math.min(ax, bx) - radius));
    const y0 = Math.max(0, Math.floor(Math.min(ay, by) - radius));
    const x1 = Math.min(w, Math.ceil(Math.max(ax, bx) + radius) + 1);
    const y1 = Math.min(h, Math.ceil(Math.max(ay, by) + radius) + 1);
    const vx = bx - ax, vy = by - ay, length2 = vx * vx + vy * vy, radius2 = radius * radius;
    let changed = 0;
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const px = x + .5, py = y + .5;
      const t = length2 ? Math.max(0, Math.min(1, ((px - ax) * vx + (py - ay) * vy) / length2)) : 0;
      if ((px - ax - t * vx) ** 2 + (py - ay - t * vy) ** 2 > radius2) continue;
      const i = y * w + x, before = lesion[i] | (glare[i] << 2), oldAux = auxValue(record, i);
      const labelChanged = applyPixel(lesion, glare, i, tool);
      if (['lesion', 'normal', 'unclear', 'erase'].includes(tool)) record.proposalAdopted[i] = 0;
      if (['glare', 'unclear', 'erase'].includes(tool)) record.glareAdopted[i] = 0;
      record.normalAdopted[i] = 0;
      const newAux = auxValue(record, i); noteBefore(auxChanges, i, oldAux, newAux);
      if (labelChanged) { if (!changes.has(i)) changes.set(i, before); }
      if (labelChanged || oldAux !== newAux) changed++;
    }
    return { changed, bounds: [x0, y0, x1, y1], changes };
  }

  function strokeDiff(record, changes, auxChanges = new Map()) {
    const rows = [];
    changes.forEach((before, index) => {
      const after = record.lesion[index] | (record.glare[index] << 2);
      if (before !== after) rows.push([index, before, after]);
    });
    const auxiliary = []; auxChanges.forEach((before, index) => { const after = auxValue(record, index); if (before !== after) auxiliary.push([index, before, after]); });
    return { indices: Uint32Array.from(rows.map(r => r[0])), before: Uint8Array.from(rows.map(r => r[1])), after: Uint8Array.from(rows.map(r => r[2])), auxIndices: Uint32Array.from(auxiliary.map(r => r[0])), auxBefore: Uint8Array.from(auxiliary.map(r => r[1])), auxAfter: Uint8Array.from(auxiliary.map(r => r[2])) };
  }

  function applyDiff(record, diff, direction) {
    const values = direction === 'before' ? diff.before : diff.after;
    for (let j = 0; j < diff.indices.length; j++) { const i = diff.indices[j], v = values[j]; record.lesion[i] = v & 3; record.glare[i] = (v >> 2) & 3; }
    if (diff.auxIndices?.length) { ensureAux(record); const auxiliary = direction === 'before' ? diff.auxBefore : diff.auxAfter; for (let j = 0; j < diff.auxIndices.length; j++) setAuxValue(record, diff.auxIndices[j], auxiliary[j]); }
  }

  function countLabels(record) {
    let annotated = 0, lesion = 0, glare = 0, normal = 0;
    if (record.lesion) for (let i = 0; i < record.lesion.length; i++) {
      if (record.lesion[i] || record.glare[i]) annotated++;
      if (record.lesion[i] === 2) lesion++;
      if (record.glare[i] === 2) glare++;
      if (record.lesion[i] === 1) normal++;
    }
    return { annotated_pixels: annotated, lesion_positive_pixels: lesion, glare_positive_pixels: glare, normal_pixels: normal };
  }

  function canvasOf(w, h) { const canvas = document.createElement('canvas'); canvas.width = w; canvas.height = h; return canvas; }
  function loadImage(url) { return new Promise((resolve, reject) => { const image = new Image(); image.onload = () => resolve(image); image.onerror = () => reject(new Error('无法读取照片或标注图片')); image.src = url; }); }
  function blobDataURL(blob) { return new Promise((resolve, reject) => { const reader = new FileReader(); reader.onload = () => resolve(reader.result); reader.onerror = reject; reader.readAsDataURL(blob); }); }
  function canvasDataURL(canvas, type = 'image/png', quality) { return new Promise((resolve, reject) => { try { canvas.toBlob(blob => blob ? blobDataURL(blob).then(resolve, reject) : resolve(canvas.toDataURL(type, quality)), type, quality); } catch (error) { reject(error); } }); }

  async function maskToPNG(mask, width, height) {
    if (mask.length !== width * height) throw new Error('标注尺寸不一致');
    const canvas = canvasOf(width, height), ctx = canvas.getContext('2d'), pixels = ctx.createImageData(width, height);
    for (let i = 0; i < mask.length; i++) { const v = mask[i]; if (v > 2) throw new Error('标注值只能是0、1、2'); const j = i * 4; pixels.data[j] = pixels.data[j + 1] = pixels.data[j + 2] = v; pixels.data[j + 3] = 255; }
    ctx.putImageData(pixels, 0, 0);
    return canvasDataURL(canvas);
  }

  async function decodeMask(dataURL, width, height) {
    if (!dataURL) return new Uint8Array(width * height);
    if (!dataURL.startsWith('data:')) dataURL = 'data:image/png;base64,' + dataURL;
    const image = await loadImage(dataURL);
    if (image.naturalWidth !== width || image.naturalHeight !== height) throw new Error('标注PNG尺寸与工作图不一致，未自动缩放');
    const canvas = canvasOf(width, height), ctx = canvas.getContext('2d', { willReadFrequently: true }); ctx.drawImage(image, 0, 0);
    const rgba = ctx.getImageData(0, 0, width, height).data, mask = new Uint8Array(width * height);
    for (let i = 0; i < mask.length; i++) { const j = i * 4; if (rgba[j] > 2 || rgba[j] !== rgba[j + 1] || rgba[j] !== rgba[j + 2] || rgba[j + 3] !== 255) throw new Error('标注PNG必须为不透明的0/1/2灰度像素'); mask[i] = rgba[j]; }
    return mask;
  }

  global.annotationCore = { applyPixel, paintSegment, strokeDiff, applyDiff, countLabels, maskToPNG, decodeMask, ensureAux, componentIndices, adoptProposal, rejectProposalComponent, AUX_TABLE, MAX_SIZE, HISTORY_LIMIT };
  if (typeof document === 'undefined') return;

  const $ = id => document.getElementById(id), canvas = $('mainCanvas'), stage = $('canvasStage'), context = canvas.getContext('2d');
  const state = { records: [], currentIndex: -1, online: false, dataset_id: 'offline', dataset_name: '本机照片', tool: 'proposal_remove_lesion', showProposals: true, radius: 18, opacity: .46, view: { zoom: 1, panX: 0, panY: 0 }, space: false, peekOriginal: false, pointer: null, stroke: null, pan: null, image: null, loading: false, training: null, revision: 0 };
  let saveQueue = Promise.resolve(), saveTimer = null, renderFrame = 0, selectionToken = 0, dbPromise = null;
  let overlayCanvas = null, overlayContext = null, overlayPixels = null, dirtyBounds = null;
  const imageCache = new Map();
  const current = () => state.records[state.currentIndex] || null;
  function status(message, error = false) { $('statusMessage').textContent = message; $('statusMessage').style.color = error ? '#ac6048' : ''; }
  function editableFocus() { const t = document.activeElement; return t && /INPUT|TEXTAREA|SELECT/.test(t.tagName); }
  function markDirtyBounds(bounds) { const r = current(); if (!r) return; if (!bounds) dirtyBounds = [0, 0, r.width, r.height]; else if (!dirtyBounds) dirtyBounds = bounds.slice(); else dirtyBounds = [Math.min(dirtyBounds[0], bounds[0]), Math.min(dirtyBounds[1], bounds[1]), Math.max(dirtyBounds[2], bounds[2]), Math.max(dirtyBounds[3], bounds[3])]; }
  function requestRender() { if (!renderFrame) renderFrame = requestAnimationFrame(render); }

  function geometry() {
    const r = current(), width = stage.clientWidth, height = stage.clientHeight;
    if (!r) return { scale: 1, x: 0, y: 0, width, height };
    const fit = Math.min(width / r.width, height / r.height) * .95, scale = fit * state.view.zoom;
    return { scale, x: (width - r.width * scale) / 2 + state.view.panX, y: (height - r.height * scale) / 2 + state.view.panY, width, height };
  }
  function sourcePoint(x, y) { const g = geometry(); return [(x - g.x) / g.scale, (y - g.y) / g.scale]; }
  function eventPoint(event) { const rect = canvas.getBoundingClientRect(); return [event.clientX - rect.left, event.clientY - rect.top]; }

  function rebuildOverlay() {
    const r = current(); if (!r || !r.loaded || !dirtyBounds) return;
    const [x0, y0, x1, y1] = dirtyBounds; dirtyBounds = null;
    for (let y = Math.max(0, y0); y < Math.min(r.height, y1); y++) for (let x = Math.max(0, x0); x < Math.min(r.width, x1); x++) {
      const i = y * r.width + x, j = i * 4, l = r.lesion[i], g = r.glare[i], p = state.showProposals && +r.proposal?.sensitivity === +r.proposalSensitivity ? r.proposal : null;
      const pl = p && !l && p.lesion[i] === 2 && !r.proposalRejected[i], pg = p && !g && p.glare[i] === 2 && !r.glareRejected[i], pn = p && l !== 2 && g !== 2 && (!l || !g) && p.normal?.[i] === 2 && !p.lesion[i] && !p.glare[i];
      let color = null, alpha = state.opacity;
      const visibleLesion = l === 2 || pl, visibleGlare = g === 2 || pg;
      if (visibleLesion && visibleGlare) color = ((x >> 2) + (y >> 2)) % 2 ? (l === 2 ? [240, 120, 98] : [246, 151, 65]) : [187, 120, 226];
      else if (visibleGlare) color = [187, 120, 226];
      else if (visibleLesion) color = l === 2 ? [240, 120, 98] : [246, 151, 65];
      else if (l === 1) { color = [110, 187, 136]; alpha *= .6; }
      else if (pn) { color = [123, 199, 102]; alpha *= .7; }
      if (!l && !g && (pl || pg)) alpha *= .85;
      overlayPixels.data[j] = color ? color[0] : 0; overlayPixels.data[j + 1] = color ? color[1] : 0; overlayPixels.data[j + 2] = color ? color[2] : 0; overlayPixels.data[j + 3] = color ? Math.round(alpha * 255) : 0;
    }
    overlayContext.putImageData(overlayPixels, 0, 0, Math.max(0, x0), Math.max(0, y0), Math.max(0, x1 - x0), Math.max(0, y1 - y0));
  }

  function render() {
    renderFrame = 0;
    const dpr = Math.min(devicePixelRatio || 1, 2), width = stage.clientWidth, height = stage.clientHeight;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) { canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr); }
    context.setTransform(dpr, 0, 0, dpr, 0, 0); context.clearRect(0, 0, width, height);
    const r = current(); if (!r || !state.image) return;
    const g = geometry(); rebuildOverlay(); context.imageSmoothingEnabled = true;
    context.drawImage(state.image, g.x, g.y, r.width * g.scale, r.height * g.scale);
    if (!state.peekOriginal && overlayCanvas) context.drawImage(overlayCanvas, g.x, g.y, r.width * g.scale, r.height * g.scale);
    if (state.pointer && !state.space && !state.pan) { context.beginPath(); context.arc(state.pointer[0], state.pointer[1], state.tool.startsWith('proposal_') ? 7 : Math.max(1.5, state.radius * g.scale), 0, Math.PI * 2); context.strokeStyle = '#ffffffdc'; context.lineWidth = 1.2; context.stroke(); context.beginPath(); context.arc(state.pointer[0], state.pointer[1], 1, 0, Math.PI * 2); context.fillStyle = '#fff'; context.fill(); }
    $('zoomValue').textContent = Math.round(state.view.zoom * 100) + '%';
  }

  function recordKey(r) { return state.dataset_id + ':' + r.image_id + ':' + r.source_sha256; }
  function openDB() {
    if (!dbPromise) dbPromise = new Promise((resolve, reject) => { try { const request = indexedDB.open('leaf-human-annotations-v1', 1); request.onupgradeneeded = () => request.result.createObjectStore('annotations'); request.onsuccess = () => resolve(request.result); request.onerror = () => reject(request.error); } catch (e) { reject(e); } });
    return dbPromise;
  }
  async function localRead(r) { try { const db = await openDB(); return await new Promise(resolve => { const request = db.transaction('annotations').objectStore('annotations').get(recordKey(r)); request.onsuccess = () => resolve(request.result || null); request.onerror = () => resolve(null); }); } catch (_) { return null; } }
  async function localWrite(r, snapshot) {
    try { const db = await openDB(); await new Promise((resolve, reject) => { const tx = db.transaction('annotations', 'readwrite'); tx.objectStore('annotations').put(snapshot, recordKey(r)); tx.oncomplete = resolve; tx.onerror = () => reject(tx.error); }); r.localStoredRevision = Math.max(r.localStoredRevision || 0, snapshot.revision); return true; }
    catch (_) { return false; }
  }

  function makeRecord(info) {
    return { ...info, width: +info.width || 0, height: +info.height || 0, leaf_group_id: info.leaf_group_id || info.image_id,
      reviewed: !!(info.metadata?.reviewed ?? info.annotation?.reviewed ?? info.reviewed), revision: +(info.revision ?? info.annotation?.revision ?? 0),
      savedRevision: +(info.annotation?.revision ?? (state.online ? 0 : -1)), localStoredRevision: -1, loaded: false,
      lesion: null, glare: null, proposal: null, proposalLoading: false, proposalSensitivity: +(info.metadata?.preannotation?.sensitivity ?? 50), proposalAcceptedAt: null,
      history: [], redo: [], counts: info.metadata?.counts || { annotated_pixels: +info.annotated_pixels || 0 }, saveError: '', row: null };
  }

  async function workingImage(r) {
    if (imageCache.has(r.image_id)) { const image = imageCache.get(r.image_id); imageCache.delete(r.image_id); imageCache.set(r.image_id, image); return image; }
    let image = await loadImage(r.image_data_url || r.url);
    const factor = Math.min(1, MAX_SIZE / Math.max(image.naturalWidth, image.naturalHeight));
    const width = Math.max(1, Math.round(image.naturalWidth * factor)), height = Math.max(1, Math.round(image.naturalHeight * factor));
    if (r.loaded && (r.width !== width || r.height !== height)) throw new Error('照片尺寸与标注不一致，未覆盖旧标注');
    r.width = width; r.height = height;
    if (factor < 1 || r.file) { const work = canvasOf(width, height); work.getContext('2d').drawImage(image, 0, 0, width, height); r.image_data_url = await canvasDataURL(work, 'image/jpeg', .94); image = await loadImage(r.image_data_url); }
    imageCache.set(r.image_id, image);
    while (imageCache.size > 3) imageCache.delete(imageCache.keys().next().value);
    return image;
  }

  async function ensureAnnotation(r) {
    if (r.loaded) return;
    let saved = r.importedAnnotation || null;
    if (state.online && !saved) {
      const response = await fetch('/api/annotations/' + encodeURIComponent(r.image_id), { cache: 'no-store' });
      if (response.ok) saved = await response.json(); else if (response.status !== 404) throw new Error('读取已有标注失败：' + response.status);
    }
    const serverRevision = +(saved?.revision || 0), backup = await localRead(r);
    if (backup && backup.metadata?.source_sha256 === r.source_sha256 && backup.metadata?.width === r.width && backup.metadata?.height === r.height && +backup.revision > serverRevision) { saved = backup; r.saveError = state.online ? '已恢复本机较新的标注，等待保存到服务' : ''; }
    if (saved) {
      const m = saved.metadata || {};
      if ((m.source_sha256 && m.source_sha256 !== r.source_sha256) || (m.width && m.width !== r.width) || (m.height && m.height !== r.height)) throw new Error('已有标注来源或尺寸不匹配，未加载');
      [r.lesion, r.glare] = await Promise.all([decodeMask(saved.lesion_png, r.width, r.height), decodeMask(saved.glare_png, r.width, r.height)]);
      r.revision = +saved.revision || 0; r.leaf_group_id = m.leaf_group_id || r.leaf_group_id; r.reviewed = !!m.reviewed;
      r.savedRevision = state.online ? serverRevision : -1; r.localStoredRevision = backup ? +backup.revision : -1;
      ensureAux(r);
      for (const [key, field] of AUX_TABLE) { if (m[field]) { r[key] = await decodeMask(m[field], r.width, r.height); if (r[key].some(v => v !== 0 && v !== 2)) throw new Error('候选来源/拒绝掩膜只能包含0或2'); } }
      r.preannotationMeta = m.preannotation || null; r.proposalSensitivity = +(m.preannotation?.sensitivity ?? r.proposalSensitivity ?? 50); r.proposalAcceptedAt = m.preannotation?.accepted_at || null;
      r.annotationSource = m.annotation_source || m.label_source || 'human';
    } else { r.lesion = new Uint8Array(r.width * r.height); r.glare = new Uint8Array(r.width * r.height); }
    ensureAux(r);
    r.loaded = true; r.counts = countLabels(r); r.importedAnnotation = null;
  }

  function updateProposalControls() {
    const r = current(), ready = !!(r?.loaded && r.proposal && !r.proposalLoading && +r.proposal.sensitivity === +r.proposalSensitivity);
    const bundled = !!(r && global.BUNDLED_PREANNOTATIONS?.[r.source_sha256]);
    $('acceptProposalButton').disabled = !ready;
    $('refreshProposalButton').disabled = !r?.loaded || (!state.online && !bundled) || !!r?.proposalLoading;
    $('proposalSensitivity').disabled = !r?.loaded || (!state.online && !bundled);
    $('proposalSensitivity').value = String(r?.proposalSensitivity ?? 50);
    $('proposalSensitivityValue').textContent = String(r?.proposalSensitivity ?? 50);
    document.querySelector('.proposal-toolbar').classList.toggle('is-loading', !!r?.proposalLoading);
    let text = '打开照片后自动识别，您只改错补漏。';
    if (r?.proposalLoading) text = '正在自动识别病斑、反光和正常样本，不会覆盖已有手工标注…';
    else if (r?.proposalError) text = r.proposalError;
    else if (r?.proposal) text = '橙色病斑、紫色反光、绿色小块为建议正常样本。可先采用，再点删错块；核对后才训练。';
    else if (r && !state.online) text = '自动识别请从“启动标注工具.bat”进入本地服务；双击版仍可打开工程或手工补画。';
    $('proposalMessage').textContent = text;
  }

  async function loadPreannotation(r = current(), force = false) {
    if (!r || !r.loaded) return false;
    if (r.proposal && !force && +r.proposal.sensitivity === +r.proposalSensitivity) { if (r === current()) updateProposalControls(); return true; }
    const bundled = !state.online ? global.BUNDLED_PREANNOTATIONS?.[r.source_sha256] : null;
    if (!state.online && !bundled) { r.proposalError = ''; if (r === current()) updateProposalControls(); return false; }
    const token = (r.proposalToken || 0) + 1; r.proposalToken = token; r.proposalLoading = true; r.proposalError = '';
    const sensitivity = Math.max(0, Math.min(100, Number.isFinite(+r.proposalSensitivity) ? +r.proposalSensitivity : 50));
    if (r === current()) updateProposalControls();
    try {
      let data;
      if (state.online) {
        const response = await fetch('/api/preannotation/' + encodeURIComponent(r.image_id) + '?sensitivity=' + sensitivity, { cache: 'no-store' });
        data = await response.json();
        if (!response.ok) throw new Error(data.message || data.error || '自动识别失败');
      } else {
        data = bundled;
        const cachedSensitivity = +(data.sensitivity ?? data.metadata?.sensitivity);
        if (!Number.isFinite(cachedSensitivity) || cachedSensitivity !== sensitivity) throw new Error(`此离线缓存仅支持灵敏度${Number.isFinite(cachedSensitivity) ? cachedSensitivity : 50}；请调回该值或启动本地服务重新识别`);
      }
      // Offline file IDs are hash-based rather than server sequence IDs. The
      // original SHA-256 and exact working dimensions bind both to one photo.
      if ((state.online && data.image_id !== r.image_id) || data.source_sha256 !== r.source_sha256 || data.width !== r.width || data.height !== r.height) throw new Error('候选与原图身份或尺寸不一致，未加载');
      const responseSensitivity = +(data.sensitivity ?? data.metadata?.sensitivity);
      if (Number.isFinite(responseSensitivity) && responseSensitivity !== sensitivity) throw new Error('返回候选的灵敏度与当前设置不一致，未加载');
      const [lesion, glare, leaf, normal] = await Promise.all(['lesion', 'glare', 'leaf', 'normal'].map(key => decodeMask(data[key + '_png'], r.width, r.height)));
      if ([lesion, glare, leaf, normal].some(mask => mask.some(value => value !== 0 && value !== 2))) throw new Error('自动候选只能包含0或2');
      if (r.proposalToken !== token) return false;
      r.proposal = { lesion, glare, leaf, normal, algorithm_version: data.algorithm_version, metadata: data.metadata || {}, working_sha256: data.working_sha256 || data.metadata?.working_sha256, sensitivity };
      r.proposalLoading = false;
      if (r === current()) { markDirtyBounds(); updateProposalControls(); requestRender(); status('软件已先识别候选；可一键采用，再点删病斑或反光错块，无需逐个描画。'); }
      return true;
    } catch (error) {
      if (r.proposalToken !== token) return false;
      r.proposalLoading = false; r.proposalError = '自动识别暂未完成：' + error.message + '；原有人工作业保持不变。';
      if (r === current()) updateProposalControls();
      return false;
    }
  }

  function commitChanges(r, changes, auxChanges = new Map()) {
    const diff = strokeDiff(r, changes, auxChanges);
    if (!diff.indices.length && !diff.auxIndices.length) return false;
    r.history.push(diff); if (r.history.length > HISTORY_LIMIT) r.history.shift(); r.redo = [];
    editDone(r); markDirtyBounds(); requestRender(); return true;
  }

  function proposalProvenance(r, accepted) {
    r.annotationSource = 'human_assisted';
    const p = r.proposal;
    const accepted_at = accepted || !r.proposalAcceptedAt ? new Date().toISOString() : r.proposalAcceptedAt;
    r.proposalAcceptedAt = accepted_at;
    r.preannotationMeta = { ...(r.preannotationMeta || {}), algorithm_version: p.algorithm_version, sensitivity: +p.sensitivity,
      source_sha256: r.source_sha256, working_sha256: p.working_sha256 || r.preannotationMeta?.working_sha256,
      accepted_at };
  }

  function adoptCurrentProposal() {
    endStroke(); const r = current();
    if (!r?.proposal || r.proposalLoading || !r.loaded || +r.proposal.sensitivity !== +r.proposalSensitivity) return status('请先等待当前灵敏度的自动识别完成；离线缓存请使用对应灵敏度。');
    const result = adoptProposal(r);
    if (result.changes.size || result.auxChanges.size) proposalProvenance(r, true);
    if (!commitChanges(r, result.changes, result.auxChanges)) return status('可采用的未知区域已处理；现有手工标注未覆盖。');
    status('本图预标注已采用。请点删病斑/反光错块、核对绿色正常小块，再勾选已核对；反光与病斑可重叠。');
  }

  function proposalClick(point) {
    endStroke(); const r = current();
    if (!r?.proposal || r.proposalLoading || +r.proposal.sensitivity !== +r.proposalSensitivity) return status('请先等待当前灵敏度的自动识别；漏检处可展开手工补画。');
    const x = Math.floor(point[0]), y = Math.floor(point[1]); if (x < 0 || y < 0 || x >= r.width || y >= r.height) return;
    const i = y * r.width + x, p = r.proposal;
    let head = state.tool === 'proposal_remove_glare' ? 'glare' : 'lesion';
    if (state.tool === 'proposal_keep') head = p.lesion[i] && (!r.lesion[i] || r.proposalRejected[i]) ? 'lesion' : p.glare[i] && (!r.glare[i] || r.glareRejected[i]) ? 'glare' : p.lesion[i] ? 'lesion' : 'glare';
    const indices = componentIndices(p[head], r.width, r.height, point);
    if (!indices.length) return status('此处没有该类候选；漏检处可展开“手工补画”，或调整灵敏度重新识别。');
    const keep = state.tool === 'proposal_keep';
    const result = keep ? adoptProposal(r, indices, head) : rejectProposalComponent(r, indices, head);
    if (result.changes.size || result.auxChanges.size) proposalProvenance(r, keep);
    if (!commitChanges(r, result.changes, result.auxChanges)) return status('这块已处理；原有手工1/2标注保留。');
    status(keep ? '整块已采用，现有手工标注保留；仍需核对后再训练。' : `已拒绝整块${head === 'glare' ? '反光' : '病斑'}候选，撤回其候选采用来源到未知；不把它当正常，也不改另一类。`);
  }

  async function selectImage(index) {
    if (index < 0 || index >= state.records.length) return false;
    endStroke();
    const previous = current(); if (previous && previous.loaded && previous.revision > previous.savedRevision) queueSave(previous);
    const token = ++selectionToken;
    state.currentIndex = index; state.loading = true; state.image = null; state.view = { zoom: 1, panX: 0, panY: 0 }; state.pointer = null;
    updateList(); updateControls(); $('emptyState').hidden = true; status('正在打开照片…'); requestRender();
    const r = current();
    try {
      const image = await workingImage(r); await ensureAnnotation(r);
      if (token !== selectionToken) return false;
      state.image = image; state.loading = false;
      overlayCanvas = canvasOf(r.width, r.height); overlayContext = overlayCanvas.getContext('2d'); overlayPixels = overlayContext.createImageData(r.width, r.height); markDirtyBounds();
      updateControls(); updateList(); requestRender(); status(r.saveError || '软件先识别，您只改错补漏；自动候选不会直接进入人工标注。');
      loadPreannotation(r);
      if (r.revision > 0 && r.revision > (state.online ? r.savedRevision : r.localStoredRevision)) scheduleSave(r);
      return true;
    } catch (error) { if (token === selectionToken) { state.loading = false; status(error.message, true); updateControls(); } return false; }
  }

  function editDone(r) { r.reviewed = false; r.revision++; r.edited_at = new Date().toISOString(); r.counts = countLabels(r); r.saveError = ''; updateControls(); updateList(); scheduleSave(r); }
  function beginStroke(point) {
    const r = current(); if (!r || !r.loaded || state.loading) return false;
    clearTimeout(saveTimer); state.stroke = { record: r, tool: state.tool, radius: state.radius, last: point.slice(), changes: new Map(), auxChanges: new Map() };
    paintTo(point); return true;
  }
  function paintTo(point) {
    const s = state.stroke; if (!s || s.record !== current()) return false;
    const result = paintSegment(s.record, s.last, point, s.radius, s.tool, s.changes, s.auxChanges); s.last = point.slice();
    if (result.changed) { s.record.reviewed = false; $('reviewed').checked = false; markDirtyBounds(result.bounds); requestRender(); }
    return result.changed > 0;
  }
  function endStroke() {
    const s = state.stroke; if (!s) return false; state.stroke = null;
    return commitChanges(s.record, s.changes, s.auxChanges);
  }
  function undo() { endStroke(); const r = current(); if (!r || !r.history.length) return false; const diff = r.history.pop(); applyDiff(r, diff, 'before'); r.redo.push(diff); markDirtyBounds(); editDone(r); requestRender(); return true; }
  function redo() { endStroke(); const r = current(); if (!r || !r.redo.length) return false; const diff = r.redo.pop(); applyDiff(r, diff, 'after'); r.history.push(diff); if (r.history.length > HISTORY_LIMIT) r.history.shift(); markDirtyBounds(); editDone(r); requestRender(); return true; }
  function setTool(tool) { if (!TOOL_HINTS[tool]) return; endStroke(); state.tool = tool; document.querySelectorAll('[data-tool]').forEach(button => { const active = button.dataset.tool === tool; button.classList.toggle('selected', active); button.setAttribute('aria-pressed', String(active)); }); if (!tool.startsWith('proposal_')) $('manualDetails').open = true; $('toolHint').textContent = TOOL_HINTS[tool]; requestRender(); }

  function updateControls() {
    const r = current(), enabled = !!(r && r.loaded && !state.loading);
    $('imageTitle').textContent = r ? r.name : '导入一张叶片照片'; $('imagePosition').textContent = r ? `${state.currentIndex + 1} / ${state.records.length} · ${r.width || '—'} × ${r.height || '—'}` : '准备开始';
    $('leafGroup').disabled = !enabled; $('reviewed').disabled = !enabled; $('leafGroup').value = r?.leaf_group_id || ''; $('reviewed').checked = !!r?.reviewed;
    $('undoButton').disabled = !enabled || !r.history.length; $('redoButton').disabled = !enabled || !r.redo.length;
    $('previousButton').disabled = state.currentIndex <= 0; $('nextButton').disabled = state.currentIndex < 0 || state.currentIndex >= state.records.length - 1;
    $('saveButton').disabled = !enabled; $('annotatedPixels').textContent = (r?.counts?.annotated_pixels || 0).toLocaleString();
    let text = '未开始', dirty = false;
    if (r) { if (state.loading) text = '正在读取'; else if (r.saveError) { text = '本机保留 · 服务待保存'; dirty = true; } else if (!r.revision && !r.counts?.annotated_pixels && !r.reviewed) text = '空白保持未知'; else if (state.online && r.savedRevision >= r.revision) text = '已保存'; else if (r.localStoredRevision >= r.revision) text = '已在本机暂存'; else { text = '等待保存'; dirty = true; } }
    $('saveState').textContent = text; $('saveState').classList.toggle('dirty', dirty);
    updateProposalControls();
  }

  function updateList() {
    const list = $('imageList');
    state.records.forEach((r, index) => {
      if (!r.row) {
        const row = document.createElement('button'); row.type = 'button'; row.className = 'image-item'; row.setAttribute('role', 'option');
        let thumb; if (r.thumbnail_url) { thumb = document.createElement('img'); thumb.src = r.thumbnail_url; thumb.loading = 'lazy'; thumb.alt = ''; thumb.className = 'image-thumb'; } else { thumb = document.createElement('span'); thumb.className = 'image-thumb thumb-placeholder'; thumb.textContent = '◒'; }
        const info = document.createElement('span'); info.className = 'image-item-info'; const title = document.createElement('span'); title.className = 'image-item-title'; title.textContent = r.name; title.title = r.name; const badge = document.createElement('span'); badge.className = 'image-item-state'; info.append(title, badge); const number = document.createElement('span'); number.className = 'image-item-number'; number.textContent = String(index + 1).padStart(2, '0'); row.append(thumb, info, number); row.addEventListener('click', () => selectImage(index)); list.append(row); r.row = row; r.badge = badge;
      }
      r.row.classList.toggle('active', index === state.currentIndex); r.row.setAttribute('aria-selected', String(index === state.currentIndex));
      const annotated = r.counts?.annotated_pixels > 0; r.badge.textContent = r.reviewed ? '✓ 已核对' : annotated ? '已标注 · 待核对' : '尚未标注'; r.badge.className = 'image-item-state' + (r.reviewed ? ' checked' : annotated ? ' dirty' : '');
    });
    const checked = state.records.filter(r => r.reviewed).length; $('imageCount').textContent = String(state.records.length); $('batchProgress').textContent = `${checked} / ${state.records.length} 张已核对`; $('batchProgressFill').style.width = state.records.length ? checked / state.records.length * 100 + '%' : '0%'; $('datasetName').textContent = state.dataset_name;
  }

  async function snapshot(r, includeImage = false) {
    ensureAux(r);
    const revision = r.revision, lesion = r.lesion.slice(), glare = r.glare.slice();
    const auxiliary = AUX_TABLE.map(([key]) => r[key].slice());
    const annotation_source = r.annotationSource === 'human_assisted' ? 'human_assisted' : 'human_brush';
    const metadata = { image_id: r.image_id, source_sha256: r.source_sha256, width: r.width, height: r.height, leaf_group_id: r.leaf_group_id || r.image_id, reviewed: !!r.reviewed, edited_at: r.edited_at || new Date().toISOString(), counts: { ...r.counts }, annotation_source, label_source: annotation_source, schema: 'independent-binary-012-v1' };
    if (r.preannotationMeta) metadata.preannotation = { ...r.preannotationMeta };
    const [lesion_png, glare_png, ...auxiliaryPNG] = await Promise.all([maskToPNG(lesion, r.width, r.height), maskToPNG(glare, r.width, r.height), ...auxiliary.map(mask => maskToPNG(mask, r.width, r.height))]);
    AUX_TABLE.forEach(([, field], i) => { metadata[field] = auxiliaryPNG[i]; });
    const result = { revision, lesion_png, glare_png, metadata };
    if (includeImage) { const image = await workingImage(r); if (!r.image_data_url) { const work = canvasOf(r.width, r.height); work.getContext('2d').drawImage(image, 0, 0); r.image_data_url = await canvasDataURL(work, 'image/jpeg', .94); } result.image_data_url = r.image_data_url; }
    return result;
  }

  function scheduleSave(r) { clearTimeout(saveTimer); saveTimer = setTimeout(() => queueSave(r), 700); }
  function queueSave(r, force = false) {
    if (!r.loaded || (!force && r.queuedRevision >= r.revision)) return saveQueue;
    r.queuedRevision = r.revision;
    // Capture at enqueue time. Later revisions cannot be relabelled as this one.
    const dataPromise = snapshot(r);
    saveQueue = saveQueue.then(async () => {
      const data = await dataPromise, localOK = await localWrite(r, data);
      if (state.online && data.revision > r.savedRevision) {
        try {
          const response = await fetch('/api/annotations/' + encodeURIComponent(r.image_id), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
          const result = await response.json().catch(() => ({}));
          if (!response.ok) throw new Error(response.status === 409 ? '服务器已有更新版本；本机标注已保留，请导出工程后重新打开核对。' : result.message || result.error || '保存失败：' + response.status);
          if (+result.revision !== data.revision) throw new Error('保存回执版本不一致，本机标注仍保留');
          r.savedRevision = Math.max(r.savedRevision, data.revision); r.saveError = '';
        } catch (error) { r.saveError = error.message; status(error.message, true); }
      } else if (!state.online && !localOK) { r.saveError = '浏览器暂存不可用，请及时导出工程'; status(r.saveError, true); }
      if (r === current()) updateControls();
      return data;
    }).catch(error => { r.saveError = error.message; status(error.message, true); if (r === current()) updateControls(); });
    return saveQueue;
  }
  async function saveCurrent() { endStroke(); commitGroup(); const r = current(); if (!r || !r.loaded) return false; clearTimeout(saveTimer); if (state.online && !r.revision && r.savedRevision >= 0) { status('本张还没有新增标注；未涂区域保持未知。'); return true; } await queueSave(r, true); if (!r.saveError) status(state.online ? '本张标注已保存。' : '本张标注已在浏览器本机暂存；导出工程可独立备份。'); return !r.saveError; }
  function commitGroup() { const r = current(); if (!r || !r.loaded) return; const value = $('leafGroup').value.trim() || r.image_id; if (value !== r.leaf_group_id) { r.leaf_group_id = value; editDone(r); } else $('leafGroup').value = value; }

  async function digest(buffer) {
    if (global.crypto?.subtle) { const hash = await crypto.subtle.digest('SHA-256', buffer); return Array.from(new Uint8Array(hash), v => v.toString(16).padStart(2, '0')).join(''); }
    throw new Error('此浏览器不支持本机SHA-256，请使用较新的 Edge 或 Chrome');
  }
  async function loadFiles(files) {
    endStroke(); const source = Array.from(files).filter(file => /\.(jpe?g|png|webp|bmp|tiff?)$/i.test(file.name));
    if (!source.length) return status('没有找到可读取的照片。', true);
    if (state.online) { status('本地服务模式请将照片加入数据目录；正在将所选文件作为独立离线工程打开。'); await flushSaves(); state.records = []; $('imageList').replaceChildren(); state.currentIndex = -1; state.online = false; state.dataset_id = 'offline'; imageCache.clear(); }
    const firstNew = state.records.length, existing = new Set(state.records.map(r => r.source_sha256)); let skipped = 0;
    for (let i = 0; i < source.length; i++) {
      const file = source[i]; status(`正在导入 ${i + 1} / ${source.length}：${file.name}`);
      const hash = await digest(await file.arrayBuffer()); if (existing.has(hash)) { skipped++; continue; } existing.add(hash);
      const r = makeRecord({ image_id: hash.slice(0, 24), name: file.webkitRelativePath || file.name, source_sha256: hash, url: URL.createObjectURL(file), file, leaf_group_id: hash.slice(0, 24) }); state.records.push(r);
    }
    state.dataset_name = source[0].webkitRelativePath?.split('/')[0] || '本机照片'; updateConnection(); updateList();
    if (state.records.length > firstNew) await selectImage(firstNew);
    status(`已导入 ${state.records.length - firstNew} 张照片${skipped ? `，跳过 ${skipped} 张相同内容` : ''}。未画区域保持未知。`);
  }

  function downloadBlob(blob, name) { const url = URL.createObjectURL(blob), a = document.createElement('a'); a.href = url; a.download = name; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 30000); }
  async function flushSaves() { endStroke(); commitGroup(); clearTimeout(saveTimer); for (const r of state.records) if (r.loaded && r.revision > r.savedRevision) queueSave(r, true); await saveQueue; }
  async function exportOfflineProject() {
    const project = { schema: 'leaf-annotation-project-v1', dataset_id: state.dataset_id, dataset_name: state.dataset_name, exported_at: new Date().toISOString(), images: [] };
    for (let i = 0; i < state.records.length; i++) { const r = state.records[i]; status(`正在整理工程 ${i + 1} / ${state.records.length}…`); await workingImage(r); await ensureAnnotation(r); const data = await snapshot(r, true); project.images.push({ image_id: r.image_id, name: r.name, source_sha256: r.source_sha256, width: r.width, height: r.height, ...data }); }
    downloadBlob(new Blob([JSON.stringify(project)], { type: 'application/json' }), '叶片标注工程_' + new Date().toISOString().slice(0, 10) + '.json'); status('工程已导出，包含工作照片、两种标注和核对状态。'); return project;
  }
  async function exportProject() {
    if (!state.records.length) return status('请先导入照片。', true);
    try {
      await flushSaves();
      if (state.online && !state.records.some(r => r.saveError)) { status('正在生成完整工程…'); const response = await fetch('/api/export.zip'); if (!response.ok) throw new Error('工程下载失败：' + response.status); downloadBlob(await response.blob(), '叶片标注工程_' + new Date().toISOString().slice(0, 10) + '.zip'); status('完整工程已导出。'); return; }
      return await exportOfflineProject();
    } catch (error) { status(error.message, true); }
  }
  async function importProject(source) {
    endStroke(); await flushSaves();
    const data = typeof source === 'string' ? JSON.parse(source) : source instanceof Blob ? JSON.parse(await source.text()) : source;
    if (data?.schema !== 'leaf-annotation-project-v1' || !Array.isArray(data.images)) throw new Error('请选择本工具导出的离线JSON工程。在线ZIP工程请从本地服务恢复。');
    const records = [], ids = new Set();
    for (const item of data.images) { const m = item.metadata || {}; if (!item.image_id || ids.has(item.image_id) || !/^data:image\/(png|jpe?g|webp);base64,/i.test(item.image_data_url || '') || !/^[0-9a-f]{64}$/i.test(item.source_sha256 || '') || !Number.isInteger(item.width) || !Number.isInteger(item.height) || Math.max(item.width, item.height) > MAX_SIZE || Math.min(item.width, item.height) < 1 || (m.image_id && m.image_id !== item.image_id) || (m.source_sha256 && m.source_sha256 !== item.source_sha256) || (m.width && m.width !== item.width) || (m.height && m.height !== item.height)) throw new Error('工程照片信息不完整、重复或尺寸不匹配'); ids.add(item.image_id); records.push(makeRecord({ ...item, ...m, name: item.name || item.image_id, image_data_url: item.image_data_url, importedAnnotation: { revision: item.revision, lesion_png: item.lesion_png, glare_png: item.glare_png, metadata: m } })); }
    state.online = false; state.dataset_id = data.dataset_id || 'offline'; state.dataset_name = data.dataset_name || '已恢复工程'; state.records = records; state.currentIndex = -1; $('imageList').replaceChildren(); imageCache.clear(); state.image = null; updateConnection(); updateList(); if (records.length) await selectImage(0); status('工程已打开，可继续标注；照片原文件不需要改动。'); return records.length;
  }

  function updateConnection() { $('connectionBadge').textContent = state.online ? '本地服务已连接' : '本机离线标注'; $('connectionBadge').classList.toggle('online', state.online); $('trainButton').disabled = !state.online; if (!state.online) { $('trainingTitle').textContent = '先标注并导出工程'; $('trainingMessage').textContent = '双击版可独立标注和导出；训练请使用本地服务入口。'; $('trainingReportButton').hidden = true; $('validationMessage').hidden = true; } }
  async function train() {
    endStroke(); await flushSaves();
    if (!state.online) return status('请使用本地服务入口启动训练；双击版可先导出标注工程。', true);
    for (const r of state.records) if (r.reviewed && !r.loaded) { await workingImage(r); await ensureAnnotation(r); }
    const anyReviewed = state.records.some(r => r.reviewed && r.counts?.annotated_pixels > 0);
    if (!anyReviewed) return status('尚无已核对的人工标注：先涂画区域，并勾选“已核对本张标注”。', true);
    if (state.records.some(r => r.saveError)) return status('仍有标注尚未保存到本地服务，请先点击保存再训练。', true);
    try { $('trainButton').disabled = true; const response = await fetch('/api/train', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' }); const result = await response.json(); if (!response.ok) throw new Error(result.message || result.error || '当前标注尚不足以训练'); state.training = result; status(result.message || '训练已启动；可继续标注。'); await pollTraining(); }
    catch (error) { status(error.message, true); $('trainingMessage').textContent = error.message; $('trainButton').disabled = false; }
  }
  async function pollTraining() {
    if (!state.online) return;
    try { const response = await fetch('/api/training/status', { cache: 'no-store' }); if (!response.ok) return; const info = await response.json(); state.training = info; const running = info.status === 'running'; $('trainButton').disabled = running; $('trainingProgress').hidden = !running; $('trainingProgress').firstElementChild.style.width = Math.max(0, Math.min(1, +info.progress || 0)) * 100 + '%'; $('trainingTitle').textContent = running ? '正在训练，可继续标注' : info.status === 'complete' ? '训练完成' : info.status === 'error' ? '训练未完成' : '标好并核对后，开始训练'; $('trainingMessage').textContent = info.message || (running ? '正在使用人工核对的标注训练。' : '病斑与反光分别学习，未画区域保持未知。'); const report = info.report; $('trainingReportButton').hidden = !report || info.status !== 'complete'; $('validationMessage').hidden = !report; if (report) { const heads = Object.entries(report.heads || {}).map(([name, head]) => `${name === 'lesion' ? '病斑' : name === 'glare' ? '反光' : name}：${head.status === 'trained' || head.model_file ? '已训练' : '未训练'}`); const independent = report.independent_validation || report.validation_status === 'independent_leaf_groups'; $('validationMessage').textContent = (independent ? '已按独立叶片组验证。' : '暂无独立叶片验证，当前只是试训结果，不代表识别准确率。') + (heads.length ? ' ' + heads.join(' · ') : ''); } }
    catch (_) { /* A closed local service must not destroy unsaved annotation. */ }
  }

  canvas.addEventListener('pointerdown', event => {
    if (!current() || state.loading) return;
    canvas.focus(); const point = eventPoint(event); canvas.setPointerCapture(event.pointerId); state.pointer = point;
    if (state.space || event.button === 1 || event.button === 2) state.pan = { start: point, x: state.view.panX, y: state.view.panY };
    else if (event.button === 0 && state.tool.startsWith('proposal_')) proposalClick(sourcePoint(...point));
    else if (event.button === 0) beginStroke(sourcePoint(...point));
    event.preventDefault();
  });
  canvas.addEventListener('pointermove', event => { const point = eventPoint(event); state.pointer = point; if (state.pan) { state.view.panX = state.pan.x + point[0] - state.pan.start[0]; state.view.panY = state.pan.y + point[1] - state.pan.start[1]; } else if (state.stroke) paintTo(sourcePoint(...point)); requestRender(); });
  const releasePointer = event => { if (state.stroke) { paintTo(sourcePoint(...eventPoint(event))); endStroke(); } state.pan = null; try { if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId); } catch (_) {} requestRender(); };
  canvas.addEventListener('pointerup', releasePointer); canvas.addEventListener('pointercancel', event => { endStroke(); state.pan = null; requestRender(); });
  canvas.addEventListener('pointerleave', () => { if (!state.stroke && !state.pan) { state.pointer = null; requestRender(); } }); canvas.addEventListener('contextmenu', event => event.preventDefault());
  canvas.addEventListener('wheel', event => { if (!current() || state.stroke || state.pan) return; event.preventDefault(); const p = eventPoint(event), g = geometry(), before = state.view.zoom; state.view.zoom = Math.max(.2, Math.min(15, before * (event.deltaY < 0 ? 1.16 : 1 / 1.16))); const ratio = state.view.zoom / before; state.view.panX = (state.view.panX + g.width / 2 - p[0]) * ratio - g.width / 2 + p[0]; state.view.panY = (state.view.panY + g.height / 2 - p[1]) * ratio - g.height / 2 + p[1]; requestRender(); }, { passive: false });
  new ResizeObserver(requestRender).observe(stage);

  document.querySelectorAll('[data-tool]').forEach(button => button.addEventListener('click', () => setTool(button.dataset.tool)));
  $('radius').addEventListener('input', () => { state.radius = +$('radius').value; $('radiusValue').textContent = state.radius + ' px'; requestRender(); });
  $('acceptProposalButton').addEventListener('click', adoptCurrentProposal);
  $('refreshProposalButton').addEventListener('click', () => loadPreannotation(current(), true));
  $('proposalSensitivity').addEventListener('input', () => { $('proposalSensitivityValue').textContent = $('proposalSensitivity').value; });
  $('proposalSensitivity').addEventListener('change', () => { const r = current(); if (r) { r.proposalSensitivity = +$('proposalSensitivity').value; loadPreannotation(r, true); } });
  $('showProposals').addEventListener('change', () => { state.showProposals = $('showProposals').checked; markDirtyBounds(); requestRender(); });
  $('opacity').addEventListener('input', () => { state.opacity = +$('opacity').value / 100; markDirtyBounds(); requestRender(); });
  $('undoButton').addEventListener('click', undo); $('redoButton').addEventListener('click', redo); $('fitButton').addEventListener('click', () => { state.view = { zoom: 1, panX: 0, panY: 0 }; requestRender(); });
  $('previousButton').addEventListener('click', () => selectImage(state.currentIndex - 1)); $('nextButton').addEventListener('click', () => selectImage(state.currentIndex + 1));
  $('reviewed').addEventListener('change', () => { const r = current(); if (!r || !r.loaded) return; endStroke(); r.reviewed = $('reviewed').checked; r.revision++; r.edited_at = new Date().toISOString(); updateList(); updateControls(); scheduleSave(r); });
  $('leafGroup').addEventListener('change', commitGroup);
  const original = $('originalButton'); original.addEventListener('pointerdown', event => { state.peekOriginal = true; original.setPointerCapture(event.pointerId); requestRender(); event.preventDefault(); }); const endOriginal = () => { state.peekOriginal = false; requestRender(); }; original.addEventListener('pointerup', endOriginal); original.addEventListener('pointercancel', endOriginal); global.addEventListener('blur', () => { state.space = false; state.pan = null; endOriginal(); endStroke(); });
  $('folderButton').addEventListener('click', () => $('folderInput').click()); $('filesButton').addEventListener('click', () => $('filesInput').click()); $('emptyImportButton').addEventListener('click', () => $('filesInput').click());
  for (const id of ['folderInput', 'filesInput']) $(id).addEventListener('change', event => loadFiles(event.target.files).catch(error => status(error.message, true)));
  $('importProjectButton').addEventListener('click', () => $('projectInput').click()); $('projectInput').addEventListener('change', event => { if (event.target.files[0]) importProject(event.target.files[0]).catch(error => status(error.message, true)); });
  $('saveButton').addEventListener('click', () => saveCurrent().catch(error => status(error.message, true))); $('exportButton').addEventListener('click', exportProject); $('trainButton').addEventListener('click', () => train().catch(error => status(error.message, true)));
  global.addEventListener('keydown', event => {
    if (editableFocus()) return;
    if (event.code === 'Space') { state.space = true; canvas.style.cursor = 'grab'; event.preventDefault(); }
    if (event.ctrlKey || event.metaKey) { if (event.key.toLowerCase() === 's') { event.preventDefault(); saveCurrent(); } else if (event.key.toLowerCase() === 'z') { event.preventDefault(); event.shiftKey ? redo() : undo(); } else if (event.key.toLowerCase() === 'y') { event.preventDefault(); redo(); } return; }
    if (['1', '2', '3', '4', '5'].includes(event.key)) setTool(['lesion', 'glare', 'normal', 'erase', 'unclear'][+event.key - 1]);
    if (event.key === 'ArrowRight') selectImage(state.currentIndex + 1); if (event.key === 'ArrowLeft') selectImage(state.currentIndex - 1);
  });
  global.addEventListener('keyup', event => { if (event.code === 'Space') { state.space = false; if (!state.pan) canvas.style.cursor = 'crosshair'; requestRender(); } });
  global.addEventListener('beforeunload', event => { const activeStroke = state.stroke && (state.stroke.changes.size > 0 || state.stroke.auxChanges?.size > 0); const unsaved = state.records.some(r => r.loaded && r.revision > 0 && r.revision > (state.online ? r.savedRevision : r.localStoredRevision)); if (activeStroke || unsaved) { event.preventDefault(); event.returnValue = ''; } });

  async function init() {
    updateConnection(); updateControls(); setTool(state.tool); requestRender();
    if (/^https?:$/.test(location.protocol)) {
      try { const response = await fetch('/api/images', { cache: 'no-store' }); if (!response.ok) throw new Error('本地服务尚未准备好'); const data = await response.json(); if (!Array.isArray(data.images)) throw new Error('照片列表格式不正确'); state.online = true; state.dataset_id = data.dataset_id || 'local'; state.dataset_name = data.dataset_name || '本地数据集'; state.records = data.images.map(makeRecord); updateConnection(); updateList(); if (state.records.length) await selectImage(0); else status('数据目录暂无照片，可先导入本机照片离线标注。'); await pollTraining(); }
      catch (error) { status('未连接标注服务，仍可导入照片离线标注：' + error.message); }
    }
    setInterval(() => { if (state.online) pollTraining(); }, 2500);
  }
  global.annotationApp = { state, core: global.annotationCore, setTool, selectImage, loadFiles, beginStroke, paintTo, endStroke, undo, redo, saveCurrent, flushSaves, exportProject, exportOfflineProject, importProject, snapshot, sourcePoint, geometry, train, pollTraining, loadPreannotation, adoptCurrentProposal, proposalClick, getCurrentRecord: current, getSnapshot: () => ({ online: state.online, currentIndex: state.currentIndex, tool: state.tool, images: state.records.map(r => ({ image_id: r.image_id, name: r.name, revision: r.revision, savedRevision: r.savedRevision, reviewed: r.reviewed, leaf_group_id: r.leaf_group_id, counts: r.counts })) }) };
  init();
})(typeof window !== 'undefined' ? window : globalThis);
