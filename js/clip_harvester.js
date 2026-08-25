import { app } from "../../scripts/app.js";


const EXTENSION_NAME = "comfyui.fixed.duration.clip.harvester";
const NODE_NAME = "FixedDurationClipHarvester";


function installStyles() {
  if (document.getElementById("clip-harvester-styles")) return;
  const style = document.createElement("style");
  style.id = "clip-harvester-styles";
  style.textContent = `
    .ch-backdrop{position:fixed;inset:0;z-index:11000;background:#080b12;color:#e8edf7;font:13px/1.35 Inter,ui-sans-serif,system-ui,sans-serif;display:flex;flex-direction:column}
    .ch-backdrop *{box-sizing:border-box}.ch-header{min-height:58px;display:flex;align-items:center;gap:10px;padding:9px 14px;border-bottom:1px solid #283244;background:#101622;flex:0 0 auto}
    .ch-title{font-size:17px;font-weight:750;white-space:nowrap}.ch-source-field{flex:1 1 440px;min-width:260px}.ch-main{min-height:0;display:grid;grid-template-columns:minmax(390px,41vw) minmax(560px,1fr);flex:1}
    .ch-preview{min-height:0;padding:14px;display:flex;flex-direction:column;gap:10px;border-right:1px solid #283244;background:#0c111b;overflow:auto}.ch-browser{min-width:0;min-height:0;display:flex;flex-direction:column}
    .ch-field{display:flex;align-items:center;gap:7px;min-width:0}.ch-field.grow{flex:1 1 auto}.ch-field label{color:#9eabc0;font-size:11px;white-space:nowrap}.ch-input{height:34px;border:1px solid #354158;border-radius:7px;background:#151d2b;color:#edf2fb;padding:5px 9px;outline:none}.ch-input:focus{border-color:#5b8cff;box-shadow:0 0 0 2px #5b8cff30}.ch-path{min-width:0;width:100%;flex:1}
    .ch-btn{height:34px;border:1px solid #3a4760;border-radius:7px;background:#202a3b;color:#e8edf7;padding:5px 12px;cursor:pointer;font-weight:650;white-space:nowrap}.ch-btn:hover{background:#29364b}.ch-btn:disabled{opacity:.45;cursor:not-allowed}.ch-btn.primary{background:#315fe8;border-color:#4774f4;color:#fff}.ch-btn.primary:hover{background:#3d6bf0}.ch-btn.danger{border-color:#7d3441;color:#ffb2bd;background:#351922}
    .ch-video-shell{position:relative;min-height:260px;background:#000;border:1px solid #2d374a;border-radius:10px;overflow:hidden;display:grid;place-items:center}.ch-video{display:block;width:100%;max-height:57vh;background:#000}.ch-video-wait{position:absolute;inset:0;display:grid;place-items:center;padding:20px;text-align:center;color:#cbd5e5;background:#05070bb8;pointer-events:none}.ch-video-wait.hidden{display:none}
    .ch-preview-now{font-size:14px;font-weight:700;color:#f5f8ff;min-height:20px}.ch-meta{color:#9eabc0;font-size:12px;min-height:18px}.ch-hint{padding:12px;border:1px solid #31527c;background:#101c2d;border-radius:9px;color:#c9d6ea;font-size:13px;line-height:1.55}.ch-hint strong{color:#fff}.ch-hint kbd{padding:1px 5px;border:1px solid #4a5870;border-radius:4px;background:#202a3a;color:#fff}
    .ch-toolbar{padding:9px 11px;display:flex;align-items:center;gap:7px;flex-wrap:wrap;border-bottom:1px solid #283244;background:#111824}.ch-toolbar .ch-count{margin-left:auto;color:#b8c3d4;white-space:nowrap}
    .ch-grid-wrap{min-height:0;overflow:auto;flex:1;padding:12px}.ch-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(174px,1fr));gap:10px;align-content:start}.ch-empty{grid-column:1/-1;padding:40px;text-align:center;color:#8896ac}.ch-loading{padding:46px;text-align:center;color:#a9b6c8}
    .ch-card{position:relative;min-width:0;border:2px solid #303b4e;border-radius:9px;background:#151c28;overflow:hidden;user-select:none}.ch-card:hover{border-color:#71809a}.ch-card.playing{border-color:#f7bd45;box-shadow:0 0 0 2px #f7bd4530}.ch-card.keep{border-color:#42a5ff;box-shadow:0 0 0 2px #42a5ff25}.ch-card.reject{border-color:#ff536b;opacity:.58}.ch-card.reject:after{content:'REJECT';position:absolute;inset:0 0 54px;display:grid;place-items:center;background:#4f071b70;color:#fff;font-weight:850;letter-spacing:.12em;pointer-events:none}
    .ch-thumb{position:relative;height:90px;overflow:hidden;background:#05070b;cursor:pointer}.ch-thumb:after{content:'▶  PLAY CLIP';position:absolute;inset:auto 7px 7px auto;padding:4px 7px;border-radius:5px;background:#05070bd9;color:#fff;font-size:10px;font-weight:800;opacity:0;transition:opacity .12s}.ch-thumb:hover:after{opacity:1}.ch-thumb img{position:absolute;max-width:none;pointer-events:none}
    .ch-card-info{height:24px;display:flex;align-items:center;justify-content:space-between;padding:3px 7px;color:#c3cede;font-size:11px}.ch-card-info b{color:#fff}.ch-card-actions{height:30px;display:grid;grid-template-columns:1fr 1fr;border-top:1px solid #303b4e}.ch-card-action{border:0;background:#1b2534;color:#b9c5d7;cursor:pointer;font-size:11px;font-weight:750}.ch-card-action+button{border-left:1px solid #303b4e}.ch-card-action:hover{background:#28364a;color:#fff}.ch-card-action.keep-on{background:#174a72;color:#c9ecff}.ch-card-action.reject-on{background:#5a1d2a;color:#ffd1d7}
    .ch-footer{padding:9px 12px;border-top:1px solid #283244;background:#111824;display:flex;flex-direction:column;gap:8px;flex:0 0 auto}.ch-footer-line{display:flex;align-items:center;gap:9px;min-width:0}.ch-page{display:flex;align-items:center;gap:7px}.ch-page-label{min-width:120px;text-align:center;color:#b5c1d3}.ch-page-summary{margin-left:auto;color:#9facbf}.ch-output-field{flex:1;min-width:280px}.ch-progress{height:8px;min-width:160px;flex:1;border-radius:99px;background:#263146;overflow:hidden}.ch-progress>div{height:100%;width:0;background:#4779ff;transition:width .2s}.ch-status{min-width:260px;max-width:55%;color:#b4c0d2;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
    .ch-audio{height:38px;display:flex;align-items:center;gap:8px;padding:0 12px;border:1px solid #3c4d67;border-radius:8px;background:#182231;color:#dce6f5;font-weight:750;white-space:nowrap;cursor:pointer}.ch-audio:has(input:checked){border-color:#32bd75;background:#123d2a;color:#caffdf}.ch-audio input{width:18px;height:18px;accent-color:#28b66b}.ch-save-state{color:#9eabc0;font-size:11px;white-space:nowrap}
    .ch-dialog-backdrop{position:absolute;inset:0;z-index:5;background:#05070bc7;display:grid;place-items:center;padding:24px}.ch-dialog{width:min(480px,100%);padding:20px;border:1px solid #425270;border-radius:12px;background:#131b28;box-shadow:0 18px 60px #000b}.ch-dialog h3{margin:0 0 8px;font-size:17px}.ch-dialog p{margin:0 0 18px;color:#bdc8d9;line-height:1.5}.ch-dialog-actions{display:flex;justify-content:flex-end;gap:9px;flex-wrap:wrap}
    @media(max-width:1050px){.ch-main{display:flex;flex-direction:column;overflow:auto}.ch-preview{border-right:0;border-bottom:1px solid #283244;overflow:visible}.ch-browser{min-height:650px}.ch-video{max-height:45vh}.ch-title{display:none}.ch-header{flex-wrap:wrap}.ch-source-field{order:2;flex-basis:70%}}
  `;
  document.head.appendChild(style);
}


function widget(node, name) {
  return node.widgets?.find((item) => item.name === name);
}


function widgetValue(node, name, fallback) {
  const value = widget(node, name)?.value;
  return value === undefined || value === null ? fallback : value;
}


function setWidgetValue(node, name, value) {
  const target = widget(node, name);
  if (!target) return;
  target.value = value;
  if (target.inputEl) target.inputEl.value = value;
  target.callback?.(value);
  node.setDirtyCanvas?.(true, true);
}


async function jsonRequest(url, options = {}) {
  const response = await fetch(url, options);
  let payload;
  try {
    payload = await response.json();
  } catch (_) {
    payload = { ok: false, error: `${response.status} ${response.statusText}` };
  }
  if (!response.ok || payload.ok === false) throw new Error(payload.error || `${response.status} ${response.statusText}`);
  return payload;
}


function postJson(url, body) {
  return jsonRequest(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}


function formatTime(seconds, decimals = 1) {
  const value = Math.max(0, Number(seconds) || 0);
  const hours = Math.floor(value / 3600);
  const minutes = Math.floor((value % 3600) / 60);
  const secs = (value % 60).toFixed(decimals).padStart(decimals ? 3 + decimals : 2, "0");
  return hours ? `${hours}:${String(minutes).padStart(2, "0")}:${secs}` : `${minutes}:${secs}`;
}


function openHarvester(node) {
  installStyles();
  const controller = new AbortController();
  const { signal } = controller;
  const root = document.createElement("div");
  root.className = "ch-backdrop";
  root.innerHTML = `
    <div class="ch-header">
      <div class="ch-title">Fixed-Duration Clip Harvester</div>
      <div class="ch-field ch-source-field"><label>Video</label><input class="ch-input ch-path" data-ch="source"></div>
      <button class="ch-btn" data-ch="browseSource">Browse…</button>
      <div class="ch-field"><label>Clip length</label><input class="ch-input" data-ch="duration" type="number" min="0.25" max="600" step="0.25" style="width:76px"><span>s</span></div>
      <button class="ch-btn primary" data-ch="load">Load / Rescan</button>
      <button class="ch-btn" data-ch="save">Save selection</button>
      <button class="ch-btn" data-ch="close">Close</button>
    </div>
    <div class="ch-main">
      <section class="ch-preview">
        <div class="ch-video-shell">
          <video class="ch-video" data-ch="video" controls preload="auto"></video>
          <div class="ch-video-wait" data-ch="videoWait">Click a thumbnail on the right to play that exact clip.</div>
        </div>
        <div class="ch-preview-now" data-ch="previewNow">No clip selected</div>
        <div class="ch-meta" data-ch="meta">Choose a local video to begin.</div>
        <div class="ch-hint">
          <strong>1.</strong> Click a thumbnail picture to play that exact ${Number(widgetValue(node, "clip_duration", 5))}-second clip.<br>
          <strong>2.</strong> Click <strong>Keep</strong> under clips you want to export. Click <strong>Reject</strong> to mark junk red.<br>
          <strong>3.</strong> Shift-click Keep or Reject to mark a whole range. You can also drag across matching buttons.<br>
          <strong>4.</strong> Choose the export folder below the thumbnails, then press <strong>Export kept clips</strong>.
        </div>
      </section>
      <section class="ch-browser">
        <div class="ch-toolbar">
          <button class="ch-btn" data-ch="keepPage">Keep whole page</button><button class="ch-btn" data-ch="rejectPage">Reject whole page</button><button class="ch-btn" data-ch="invertPage">Invert page keeps</button><button class="ch-btn" data-ch="clearPage">Clear page marks</button><button class="ch-btn" data-ch="hideRejected">Hide rejected</button><button class="ch-btn" data-ch="recover">Recover from exported clips…</button>
          <span class="ch-count" data-ch="count">0 kept · 0 rejected</span>
        </div>
        <div class="ch-grid-wrap"><div class="ch-grid" data-ch="grid"><div class="ch-empty">Load a video to generate fixed-duration clips.</div></div></div>
        <div class="ch-footer">
          <div class="ch-footer-line">
            <div class="ch-page"><button class="ch-btn" data-ch="prev">← Previous page</button><span class="ch-page-label" data-ch="pageLabel">Page —</span><button class="ch-btn" data-ch="next">Next page →</button></div>
            <span class="ch-page-summary" data-ch="pageSummary"></span>
          </div>
          <div class="ch-footer-line">
            <div class="ch-field ch-output-field"><label>Export folder</label><input class="ch-input ch-path" data-ch="output"></div>
            <button class="ch-btn" data-ch="browseOutput">Browse…</button>
            <label class="ch-audio" title="When enabled, exported clips include AAC audio"><input type="checkbox" data-ch="keepAudio"> Include audio in exports</label>
            <button class="ch-btn primary" data-ch="export">Export kept clips</button>
          </div>
          <div class="ch-footer-line">
            <div class="ch-progress"><div data-ch="progress"></div></div><span class="ch-status" data-ch="status">Ready</span><span class="ch-save-state" data-ch="saveState">Selection not saved</span><button class="ch-btn danger" data-ch="cancel" style="display:none">Cancel export</button>
          </div>
        </div>
      </section>
    </div>`;
  document.body.appendChild(root);

  const ref = {};
  root.querySelectorAll("[data-ch]").forEach((element) => { ref[element.dataset.ch] = element; });
  ref.source.value = String(widgetValue(node, "source_video", ""));
  ref.output.value = String(widgetValue(node, "output_directory", ""));
  ref.duration.value = Number(widgetValue(node, "clip_duration", 5));
  ref.keepAudio.checked = Boolean(widgetValue(node, "keep_audio", false));

  const state = {
    session: null,
    page: 0,
    kept: new Set(),
    rejected: new Set(),
    anchor: null,
    painting: null,
    playingIndex: null,
    hideRejected: false,
    jobId: null,
    dirty: false,
    saving: false,
    closed: false,
  };

  const setStatus = (message, error = false) => {
    ref.status.textContent = message;
    ref.status.style.color = error ? "#ff9eae" : "#b4c0d2";
  };
  const clipDuration = () => Math.min(600, Math.max(0.25, Number(ref.duration.value) || 5));
  const markDirty = () => {
    if (!state.session) return;
    state.dirty = true;
    ref.saveState.textContent = "Unsaved selection changes";
    ref.saveState.style.color = "#f2c66d";
  };
  const markSaved = (savedAt = "now") => {
    state.dirty = false;
    ref.saveState.textContent = `Selection saved ${savedAt}`;
    ref.saveState.style.color = "#75dda6";
  };
  const pageBounds = () => {
    if (!state.session) return [0, 0];
    const start = state.page * state.session.page_size;
    return [start, Math.min(state.session.segment_count, start + state.session.page_size)];
  };

  function updateCounts() {
    ref.count.textContent = `${state.kept.size} kept · ${state.rejected.size} rejected`;
  }

  function showDialog(title, message, actions) {
    return new Promise((resolve) => {
      const backdrop = document.createElement("div");
      backdrop.className = "ch-dialog-backdrop";
      const dialog = document.createElement("div");
      dialog.className = "ch-dialog";
      const heading = document.createElement("h3");
      heading.textContent = title;
      const text = document.createElement("p");
      text.textContent = message;
      const buttons = document.createElement("div");
      buttons.className = "ch-dialog-actions";
      for (const action of actions) {
        const button = document.createElement("button");
        button.className = `ch-btn${action.primary ? " primary" : ""}${action.danger ? " danger" : ""}`;
        button.textContent = action.label;
        button.addEventListener("click", () => {
          backdrop.remove();
          resolve(action.value);
        }, { once: true });
        buttons.appendChild(button);
      }
      dialog.append(heading, text, buttons);
      backdrop.appendChild(dialog);
      root.appendChild(backdrop);
    });
  }

  async function saveSelection(askToClose = true) {
    if (!state.session) {
      setStatus("Load a video before saving a selection.", true);
      return false;
    }
    if (state.saving) return false;
    state.saving = true;
    ref.save.disabled = true;
    setStatus(`Saving ${state.kept.size} kept and ${state.rejected.size} rejected clips…`);
    try {
      const result = await postJson(`/clip_harvester/selection/${state.session.session_id}`, {
        kept: [...state.kept],
        rejected: [...state.rejected],
        page: state.page,
        keep_audio: ref.keepAudio.checked,
        output_directory: ref.output.value.trim(),
      });
      setWidgetValue(node, "keep_audio", ref.keepAudio.checked);
      setWidgetValue(node, "output_directory", ref.output.value.trim());
      markSaved(result.selection.saved_at || "now");
      setStatus(`Selection saved: ${state.kept.size} kept clips. It will restore automatically.`);
      if (askToClose) {
        const choice = await showDialog(
          "Selection saved",
          `Saved ${state.kept.size} kept clips, ${state.rejected.size} rejected clips, and the audio setting. Close the harvester now?`,
          [
            { label: "Stay Open", value: "stay" },
            { label: "Close Harvester", value: "close", primary: true },
          ],
        );
        if (choice === "close") forceClose();
      }
      return true;
    } catch (error) {
      setStatus(`Could not save selection: ${error.message}`, true);
      return false;
    } finally {
      state.saving = false;
      ref.save.disabled = false;
    }
  }

  function updateCard(card, index) {
    card.classList.toggle("keep", state.kept.has(index));
    card.classList.toggle("reject", state.rejected.has(index));
    card.classList.toggle("playing", state.playingIndex === index);
    card.querySelector('[data-action="keep"]')?.classList.toggle("keep-on", state.kept.has(index));
    card.querySelector('[data-action="reject"]')?.classList.toggle("reject-on", state.rejected.has(index));
  }

  function applyIndex(index, mode, value, card = null) {
    const active = mode === "keep" ? state.kept : state.rejected;
    const other = mode === "keep" ? state.rejected : state.kept;
    if (value) {
      active.add(index);
      other.delete(index);
    } else {
      active.delete(index);
    }
    const target = card || ref.grid.querySelector(`[data-index="${index}"]`);
    if (target) updateCard(target, index);
    markDirty();
  }

  function applyRange(from, to, mode, value) {
    const first = Math.max(0, Math.min(from, to));
    const last = Math.min(state.session.segment_count - 1, Math.max(from, to));
    for (let index = first; index <= last; index += 1) applyIndex(index, mode, value);
    updateCounts();
  }

  function previewClip(index, card) {
    if (!state.session) return;
    state.playingIndex = index;
    ref.grid.querySelectorAll(".ch-card.playing").forEach((item) => item.classList.remove("playing"));
    updateCard(card, index);
    const start = index * state.session.clip_duration;
    const end = Math.min(start + state.session.clip_duration, state.session.metadata.duration);
    ref.previewNow.textContent = `Clip #${index + 1} — movie time ${formatTime(start, 1)} to ${formatTime(end, 1)}`;
    ref.videoWait.textContent = `Preparing clip #${index + 1}…`;
    ref.videoWait.classList.remove("hidden");
    setStatus(`Preparing exact preview for clip #${index + 1}…`);
    ref.video.pause();
    ref.video.src = `/clip_harvester/preview/${state.session.session_id}/${index}`;
    ref.video.load();
    const attempt = ref.video.play();
    attempt?.catch((error) => {
      if (error.name !== "AbortError") setStatus(`Press Play to start clip #${index + 1}.`, false);
    });
  }

  function installMarkButton(button, mode, index, card) {
    button.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      event.preventDefault();
      event.stopPropagation();
      const active = mode === "keep" ? state.kept : state.rejected;
      const desired = !active.has(index);
      if (event.shiftKey && state.anchor !== null) applyRange(state.anchor, index, mode, true);
      else {
        applyIndex(index, mode, desired, card);
        updateCounts();
      }
      state.anchor = index;
      state.painting = { mode, desired };
    }, { signal });
    button.addEventListener("pointerenter", () => {
      if (!state.painting || state.painting.mode !== mode) return;
      applyIndex(index, mode, state.painting.desired, card);
      updateCounts();
    }, { signal });
  }

  function buildCards(spriteUrl, start, end) {
    ref.grid.replaceChildren();
    const columns = state.session.sprite_columns;
    const rows = Math.ceil((end - start) / columns);
    for (let index = start; index < end; index += 1) {
      if (state.hideRejected && state.rejected.has(index)) continue;
      const local = index - start;
      const card = document.createElement("div");
      card.className = "ch-card";
      card.dataset.index = String(index);
      const thumb = document.createElement("div");
      thumb.className = "ch-thumb";
      thumb.title = `Play clip #${index + 1}`;
      const image = document.createElement("img");
      image.src = spriteUrl;
      image.draggable = false;
      image.style.width = `${columns * 160}px`;
      image.style.height = `${rows * 90}px`;
      image.style.left = `${-(local % columns) * 160}px`;
      image.style.top = `${-Math.floor(local / columns) * 90}px`;
      thumb.appendChild(image);
      const info = document.createElement("div");
      info.className = "ch-card-info";
      const startTime = index * state.session.clip_duration;
      info.innerHTML = `<b>#${index + 1}</b><span>${formatTime(startTime)}</span>`;
      const actions = document.createElement("div");
      actions.className = "ch-card-actions";
      const keep = document.createElement("button");
      keep.className = "ch-card-action";
      keep.dataset.action = "keep";
      keep.textContent = "✓ Keep";
      const reject = document.createElement("button");
      reject.className = "ch-card-action";
      reject.dataset.action = "reject";
      reject.textContent = "× Reject";
      actions.append(keep, reject);
      card.append(thumb, info, actions);
      updateCard(card, index);
      thumb.addEventListener("click", () => previewClip(index, card), { signal });
      installMarkButton(keep, "keep", index, card);
      installMarkButton(reject, "reject", index, card);
      ref.grid.appendChild(card);
    }
    if (!ref.grid.childElementCount) {
      ref.grid.innerHTML = `<div class="ch-empty">Every clip on this page is rejected. Use “Show rejected” to restore them.</div>`;
    }
    ref.pageSummary.textContent = `Showing clips ${start + 1}–${end} of ${state.session.segment_count}`;
    setStatus("Click a thumbnail to play it; click Keep underneath to select it.");
  }

  function renderPage() {
    if (!state.session) return;
    const pageCount = Math.ceil(state.session.segment_count / state.session.page_size);
    state.page = Math.min(pageCount - 1, Math.max(0, state.page));
    const [start, end] = pageBounds();
    ref.pageLabel.textContent = `Page ${state.page + 1} / ${pageCount}`;
    ref.prev.disabled = state.page <= 0;
    ref.next.disabled = state.page >= pageCount - 1;
    ref.grid.innerHTML = `<div class="ch-loading">Generating thumbnails for clips ${start + 1}–${end}…</div>`;
    setStatus("Building this thumbnail page…");
    const spriteUrl = `/clip_harvester/sprite/${state.session.session_id}/${state.page}`;
    const preload = new Image();
    preload.onload = () => { if (!state.closed) buildCards(spriteUrl, start, end); };
    preload.onerror = () => {
      ref.grid.innerHTML = `<div class="ch-empty">Thumbnail generation failed. Check the ComfyUI console for the FFmpeg error.</div>`;
      setStatus("Could not generate thumbnails.", true);
    };
    preload.src = `${spriteUrl}?v=${encodeURIComponent(state.session.session_id)}`;
  }

  async function pick(kind) {
    const target = kind === "video" ? ref.source : ref.output;
    try {
      const result = await postJson("/clip_harvester/pick", { kind, initial_path: target.value });
      if (!result.cancelled && result.path) {
        target.value = result.path;
        setWidgetValue(node, kind === "video" ? "source_video" : "output_directory", result.path);
        if (kind === "folder") markDirty();
      }
    } catch (error) {
      setStatus(`Picker failed: ${error.message}. You can paste the path instead.`, true);
    }
  }

  async function loadVideo() {
    ref.load.disabled = true;
    setStatus("Inspecting video…");
    try {
      const duration = clipDuration();
      setWidgetValue(node, "source_video", ref.source.value.trim());
      setWidgetValue(node, "clip_duration", duration);
      const result = await postJson("/clip_harvester/open", {
        source_path: ref.source.value,
        clip_duration: duration,
        include_partial_tail: Boolean(widgetValue(node, "include_partial_tail", false)),
      });
      state.session = result;
      state.page = 0;
      state.kept.clear();
      state.rejected.clear();
      state.anchor = null;
      state.playingIndex = null;
      const saved = result.saved_selection;
      if (saved) {
        saved.kept.forEach((index) => state.kept.add(index));
        saved.rejected.forEach((index) => state.rejected.add(index));
        state.page = saved.page;
        ref.keepAudio.checked = saved.keep_audio;
        if (saved.output_directory) ref.output.value = saved.output_directory;
        setWidgetValue(node, "keep_audio", saved.keep_audio);
        if (saved.output_directory) setWidgetValue(node, "output_directory", saved.output_directory);
        markSaved(saved.saved_at || "previously");
      } else {
        state.dirty = false;
        ref.saveState.textContent = "Selection not saved";
        ref.saveState.style.color = "#9eabc0";
      }
      ref.video.pause();
      ref.video.removeAttribute("src");
      ref.video.load();
      ref.videoWait.textContent = "Click a thumbnail on the right to play that exact clip.";
      ref.videoWait.classList.remove("hidden");
      ref.previewNow.textContent = "No clip selected";
      const data = result.metadata;
      ref.meta.textContent = `${data.name} · ${formatTime(data.duration, 2)} · ${data.width}×${data.height} · ${data.fps.toFixed(3)} fps · ${data.codec} · ${result.segment_count} clips`;
      updateCounts();
      renderPage();
      if (saved) {
        setStatus(`Restored ${saved.kept.length} kept and ${saved.rejected.length} rejected clips from ${saved.saved_at || "the saved selection"}.`);
      }
    } catch (error) {
      setStatus(error.message, true);
    } finally {
      ref.load.disabled = false;
    }
  }

  function pageAction(action) {
    if (!state.session) return;
    const [start, end] = pageBounds();
    for (let index = start; index < end; index += 1) {
      if (action === "keep") applyIndex(index, "keep", true);
      else if (action === "reject") applyIndex(index, "reject", true);
      else if (action === "invert") applyIndex(index, "keep", !state.kept.has(index));
      else {
        state.kept.delete(index);
        state.rejected.delete(index);
        const card = ref.grid.querySelector(`[data-index="${index}"]`);
        if (card) updateCard(card, index);
      }
    }
    markDirty();
    updateCounts();
  }

  function exportRanges() {
    if (!state.session) return [];
    return [...state.kept].sort((a, b) => a - b).map((index) => {
      const start = index * state.session.clip_duration;
      return { start, duration: Math.min(state.session.clip_duration, state.session.metadata.duration - start) };
    });
  }

  async function pollJob() {
    while (!state.closed && state.jobId) {
      const job = await jsonRequest(`/clip_harvester/job/${state.jobId}`);
      const percent = job.total ? Math.min(100, job.current / job.total * 100) : 0;
      ref.progress.style.width = `${percent}%`;
      setStatus(job.message || job.status, job.status === "error");
      if (["complete", "error", "cancelled"].includes(job.status)) {
        ref.export.disabled = false;
        ref.cancel.style.display = "none";
        if (job.status === "complete") ref.progress.style.width = "100%";
        state.jobId = null;
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 700));
    }
  }

  async function startExport() {
    const ranges = exportRanges();
    if (!ranges.length) {
      setStatus("Click Keep under at least one clip before exporting.", true);
      return;
    }
    setWidgetValue(node, "output_directory", ref.output.value.trim());
    setWidgetValue(node, "keep_audio", ref.keepAudio.checked);
    if (!await saveSelection(false)) {
      setStatus("Export stopped because the selection could not be saved safely.", true);
      return;
    }
    ref.export.disabled = true;
    setStatus(`Starting export of ${ranges.length} kept clip(s)…`);
    try {
      const result = await postJson("/clip_harvester/export", {
        session_id: state.session.session_id,
        output_directory: ref.output.value,
        ranges,
        crf: Number(widgetValue(node, "crf", 18)),
        preset: String(widgetValue(node, "encoder_preset", "fast")),
        keep_audio: ref.keepAudio.checked,
      });
      state.jobId = result.job_id;
      ref.cancel.style.display = "inline-block";
      await pollJob();
    } catch (error) {
      ref.export.disabled = false;
      ref.cancel.style.display = "none";
      setStatus(error.message, true);
    }
  }

  async function recoverSelection() {
    if (!state.session) {
      setStatus("Load the original movie before recovering a selection.", true);
      return;
    }
    const choice = await showDialog(
      "Recover the old selection?",
      "This scans the Export folder for clips previously made from this movie and rebuilds the matching Keep marks from their encoded timestamps.",
      [
        { label: "Cancel", value: "cancel" },
        { label: "Scan Export Folder", value: "recover", primary: true },
      ],
    );
    if (choice !== "recover") return;
    try {
      const result = await postJson(`/clip_harvester/recover/${state.session.session_id}`, {
        output_directory: ref.output.value.trim(),
      });
      if (!result.matched) {
        setStatus("No matching exported clips were found in that folder.", true);
        return;
      }
      result.kept.forEach((index) => {
        state.kept.add(index);
        state.rejected.delete(index);
      });
      markDirty();
      updateCounts();
      renderPage();
      setStatus(`Recovered ${result.matched} Keep marks. Turn on audio, then save or export.`);
    } catch (error) {
      setStatus(`Could not recover selection: ${error.message}`, true);
    }
  }

  function forceClose() {
    state.closed = true;
    controller.abort();
    ref.video.pause();
    ref.video.removeAttribute("src");
    root.remove();
  }

  async function requestClose() {
    if (state.jobId) {
      const choice = await showDialog(
        "Export is still running",
        "Closing only hides the harvester; the current export continues. Close it?",
        [
          { label: "Cancel", value: "cancel" },
          { label: "Close Harvester", value: "close", danger: true },
        ],
      );
      if (choice === "close") forceClose();
      return;
    }
    if (!state.dirty) {
      forceClose();
      return;
    }
    const choice = await showDialog(
      "Save before closing?",
      `You have ${state.kept.size} kept and ${state.rejected.size} rejected clips with unsaved changes.`,
      [
        { label: "Cancel", value: "cancel" },
        { label: "Close Without Saving", value: "discard", danger: true },
        { label: "Save & Close", value: "save", primary: true },
      ],
    );
    if (choice === "discard") forceClose();
    if (choice === "save" && await saveSelection(false)) forceClose();
  }

  ref.browseSource.addEventListener("click", () => pick("video"), { signal });
  ref.browseOutput.addEventListener("click", () => pick("folder"), { signal });
  ref.load.addEventListener("click", loadVideo, { signal });
  ref.save.addEventListener("click", () => saveSelection(true), { signal });
  ref.close.addEventListener("click", requestClose, { signal });
  ref.keepAudio.addEventListener("change", () => {
    setWidgetValue(node, "keep_audio", ref.keepAudio.checked);
    markDirty();
    setStatus(ref.keepAudio.checked ? "Audio will be included in exported clips." : "Exported clips will be silent.");
  }, { signal });
  ref.output.addEventListener("change", () => {
    setWidgetValue(node, "output_directory", ref.output.value.trim());
    markDirty();
  }, { signal });
  ref.video.addEventListener("canplay", () => ref.videoWait.classList.add("hidden"), { signal });
  ref.video.addEventListener("playing", () => {
    ref.videoWait.classList.add("hidden");
    if (state.playingIndex !== null) setStatus(`Playing clip #${state.playingIndex + 1}.`);
  }, { signal });
  ref.video.addEventListener("waiting", () => {
    if (state.playingIndex !== null) {
      ref.videoWait.textContent = `Preparing clip #${state.playingIndex + 1}…`;
      ref.videoWait.classList.remove("hidden");
    }
  }, { signal });
  ref.video.addEventListener("error", () => {
    ref.videoWait.textContent = "This clip preview failed. Check the status below.";
    ref.videoWait.classList.remove("hidden");
    setStatus("Clip preview failed. Restart ComfyUI once after installing this update.", true);
  }, { signal });
  ref.keepPage.addEventListener("click", () => pageAction("keep"), { signal });
  ref.rejectPage.addEventListener("click", () => pageAction("reject"), { signal });
  ref.invertPage.addEventListener("click", () => pageAction("invert"), { signal });
  ref.clearPage.addEventListener("click", () => pageAction("clear"), { signal });
  ref.hideRejected.addEventListener("click", () => {
    state.hideRejected = !state.hideRejected;
    ref.hideRejected.textContent = state.hideRejected ? "Show rejected" : "Hide rejected";
    if (state.session) renderPage();
  }, { signal });
  ref.recover.addEventListener("click", recoverSelection, { signal });
  ref.prev.addEventListener("click", () => { state.page -= 1; renderPage(); }, { signal });
  ref.next.addEventListener("click", () => { state.page += 1; renderPage(); }, { signal });
  ref.export.addEventListener("click", startExport, { signal });
  ref.cancel.addEventListener("click", async () => {
    if (state.jobId) await postJson(`/clip_harvester/job/${state.jobId}/cancel`, {});
    setStatus("Cancellation requested; the current clip will finish first.");
  }, { signal });
  document.addEventListener("pointerup", () => { state.painting = null; }, { signal });
  document.addEventListener("keydown", (event) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (event.key === " ") {
      event.preventDefault();
      ref.video.paused ? ref.video.play().catch(() => {}) : ref.video.pause();
    } else if (event.key === "Escape") requestClose();
  }, { signal });
  window.addEventListener("beforeunload", (event) => {
    if (!state.dirty) return;
    event.preventDefault();
    event.returnValue = "";
  }, { signal });

  if (ref.source.value.trim()) loadVideo();
}


app.registerExtension({
  name: EXTENSION_NAME,
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_NAME) return;
    const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = originalOnNodeCreated?.apply(this, arguments);
      const button = document.createElement("button");
      button.textContent = "Open Clip Harvester";
      button.style.cssText = "width:100%;height:38px;border:1px solid #4774f4;border-radius:7px;background:#315fe8;color:white;font-weight:700;cursor:pointer";
      button.addEventListener("click", () => openHarvester(this));
      const domWidget = this.addDOMWidget("open_clip_harvester", "button", button, {
        serialize: false,
        hideOnZoom: false,
        getValue: () => null,
        setValue: () => {},
      });
      if (domWidget) domWidget.computeSize = () => [380, 48];
      this.size = [Math.max(this.size?.[0] || 0, 410), Math.max(this.size?.[1] || 0, 330)];
      return result;
    };
  },
});
