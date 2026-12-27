// Coordinates are fractions of the camera ROI, independent of CSS and JPEG sizes.
const clamp = (value, max) => Math.min(max, Math.max(0, value));
const inside = p => p.x >= 0 && p.x < 1 && p.y >= 0 && p.y < 1;

async function decode(source) {
  const image = new Image();
  image.src = source;
  await image.decode();
  return image;
}

export default {
  props: { frame: Object, limit: Number, placeholders: Object },
  emits: ["mouse"],
  template: `
    <div :style="size" :data-reference="shown?.reference" :data-capture="shown?.capture"
         :data-x="x" :data-y="y" :data-zoom="zoom">
      <template v-if="targetsReady">
        <teleport v-for="(text, id) in shown?.readouts || placeholders" :key="id" :to="'#' + id">{{ text }}</teleport>
      </template>
      <canvas ref="surface" :width="width" :height="height"
        aria-label="Live beam. Wheel to zoom, drag to pan, double-click to fit."
        @wheel="wheel" @dblclick="fit"
        @pointerdown="grab" @pointerenter="move" @pointermove="move" @pointerleave="leave"
        @pointerup="release" @pointercancel="release" @lostpointercapture="release"></canvas>
      <svg :viewBox="'0 0 ' + width + ' ' + height" preserveAspectRatio="none"
           :style="projection" v-html="shown?.svg || ''"></svg>
      <svg v-if="pointer" class="beam-cross">
        <g v-for="ink in ['black', 'white']" :key="ink" :stroke="ink" :stroke-width="ink === 'black' ? 3.25 : 1.25">
          <line :x1="pointer.x * 100 + '%'" :x2="pointer.x * 100 + '%'" y1="0" y2="100%"/>
          <line :y1="pointer.y * 100 + '%'" :y2="pointer.y * 100 + '%'" x1="0" x2="100%"/>
        </g>
      </svg>
      <div v-if="shown && zoom > 1" class="beam-nav">
        <header>
          <span>{{ Number(zoom.toFixed(2)) }}×</span>
          <button type="button" @click="fit" title="Fit the entire camera ROI">Fit</button>
          <button type="button" :aria-expanded="expanded" @click="expanded = !expanded"
                  :title="expanded ? 'Hide overview' : 'Show overview'">{{ expanded ? '▾' : '▴' }}</button>
        </header>
        <div v-show="expanded" class="beam-map" :style="mapSize"
             title="View within the camera ROI. Click or drag to pan."
             @pointerdown="navigate" @pointermove="navigate" @lostpointercapture="grip = null">
          <img :src="shown.overview || shown.source" draggable="false" alt="Entire camera ROI">
          <span :style="box"></span>
        </div>
      </div>
    </div>
  `,
  data() {
    return {
      shown: null, tile: null, overview: null, decoding: false, targetsReady: false,
      x: 0, y: 0, zoom: 1, revision: 0, pointer: null, drag: null, grip: null, expanded: true,
    };
  },
  computed: {
    width() { return this.shown?.geometry[0] || 1; },
    height() { return this.shown?.geometry[1] || 1; },
    size() {
      const ratio = this.width / this.height;
      return { aspectRatio: ratio, width: `min(100%, ${ratio * 100}cqh, ${this.width}px)` };
    },
    mapSize() {
      const ratio = this.shown.geometry[2] / this.shown.geometry[3];
      return { aspectRatio: ratio, width: `min(180px, 18cqw, ${ratio * 14}cqh, ${this.width * .35}px)` };
    },
    box() {
      const span = 100 / this.zoom + "%";
      return { left: this.x * 100 + "%", top: this.y * 100 + "%", width: span, height: span };
    },
    projection() {
      const z = this.zoom, dx = -this.x * z * this.width, dy = -this.y * z * this.height;
      return { "--beam-transform": `matrix(${z},0,0,${z},${dx},${dy})`, "--beam-radius": 3 / z + "px" };
    },
  },
  mounted() {
    // The sidebar is mounted after the canvas. Its labels and the overlay
    // must always use the decoded frame, even when a newer JPEG is in flight.
    this.targetsReady = true;
    // The centered canvas can move even if its own size is capped.
    this.resizeObserver = new ResizeObserver(this.repositionPointer);
    this.resizeObserver.observe(this.$el.parentElement);
    this.load();
  },
  beforeUnmount() { this.resizeObserver.disconnect(); },
  watch: { frame() { this.load(); } },
  methods: {
    async load() {
      const frame = this.frame;
      if (!frame || frame.scene !== this.shown?.scene) {
        this.shown = this.tile = this.overview = this.drag = this.pointer = null;
      }
      if (!frame || this.decoding || (this.shown && frame.revision < this.revision)) return;
      this.decoding = true;
      try {
        // One decode in flight, plus the newest pending frame. Never let an
        // old crop overwrite the local preview or a new camera's image.
        const [tile, overview] = await Promise.all([
          decode(frame.source), frame.overview ? decode(frame.overview) : null,
        ]);
        if (!this.$refs.surface || this.frame?.scene !== frame.scene ||
            this.frame.revision !== frame.revision || (this.shown && frame.revision < this.revision)) return;
        if (!this.shown) {
          this.x = frame.x;
          this.y = frame.y;
          this.zoom = frame.zoom;
          this.revision = frame.revision;
        }
        const resized = this.width !== frame.geometry[0] || this.height !== frame.geometry[1];
        this.shown = frame;
        this.tile = tile;
        this.overview = overview;
        await this.$nextTick();
        this.draw();
        if (resized) this.repositionPointer();
      } finally {
        this.decoding = false;
        if (this.$refs.surface && this.frame !== frame) this.load();
      }
    },
    draw() {
      if (!this.shown || !this.$refs.surface) return;
      const ctx = this.$refs.surface.getContext("2d");
      const [w, h, fw, fh] = this.shown.geometry;
      const [x, y, bw, bh] = this.shown.bounds;
      const sw = w * this.zoom, sh = h * this.zoom;
      // Fill newly exposed areas immediately when dragging beyond the old tile.
      if (this.overview && this.revision !== this.shown.revision) {
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(this.overview, -this.x * sw, -this.y * sh, sw, sh);
      }
      ctx.imageSmoothingEnabled = sw < fw && sh < fh;
      ctx.drawImage(this.tile, (x / fw - this.x) * sw, (y / fh - this.y) * sh,
                    bw / fw * sw, bh / fh * sh);
    },
    position({ clientX, clientY, currentTarget = this.$refs.surface }) {
      const rect = currentTarget.getBoundingClientRect();
      return { clientX, clientY, x: (clientX - rect.left) / rect.width, y: (clientY - rect.top) / rect.height };
    },
    repositionPointer() {
      // A resize need not send a pointermove. Reuse the last client coordinates
      // for both the crosshair and the raw pixel sent to the Cursor panel.
      if (!this.shown || !this.pointer || !this.$refs.surface) return;
      const p = this.position(this.pointer);
      this.pointer = inside(p) ? p : null;
      if (this.drag) this.drag = this.pointer;
      this.report();
    },
    report() {
      // One throttled message carries both the desired crop and the cursor.
      // A final mouseleave cannot overtake the last drag or wheel update.
      const p = this.pointer;
      this.$emit("mouse", {
        scene: this.shown.scene, revision: this.revision,
        x: this.x, y: this.y, zoom: this.zoom,
        mouse_event_type: p ? "mousemove" : "mouseleave",
        width: this.width, height: this.height,
        image_x: p && (this.x + p.x / this.zoom) * this.width,
        image_y: p && (this.y + p.y / this.zoom) * this.height,
      });
    },
    view(x, y, zoom) {
      const max = 1 - 1 / zoom;
      x = clamp(x, max);
      y = clamp(y, max);
      if (x !== this.x || y !== this.y || zoom !== this.zoom) {
        this.x = x;
        this.y = y;
        this.zoom = zoom;
        this.revision++;
        this.draw();
      }
      this.report();
    },
    fit() { if (this.shown) this.view(0, 0, 1); },
    wheel(event) {
      if (!this.shown || event.ctrlKey || event.metaKey || !event.deltaY) return;
      event.preventDefault();
      const p = this.pointer = this.position(event);
      const unit = event.deltaMode === 1 ? 40 : event.deltaMode === 2 ? 360 : 1;
      const next = this.zoom * 2 ** (-event.deltaY * unit / 360);
      const zoom = next < 1.000001 ? 1 : Math.min(this.limit, next);
      const shift = 1 / this.zoom - 1 / zoom;
      this.view(this.x + p.x * shift, this.y + p.y * shift, zoom);
    },
    grab(event) {
      if (!this.shown || event.button !== 0 || this.zoom === 1) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      this.drag = this.position(event);
    },
    move(event) {
      if (!this.shown) return;
      const p = this.position(event);
      this.pointer = inside(p) ? p : null;
      if (this.drag) {
        this.view(this.x + (this.drag.x - p.x) / this.zoom,
                  this.y + (this.drag.y - p.y) / this.zoom, this.zoom);
        this.drag = p;
      } else this.report();
    },
    release() { this.drag = null; },
    leave() {
      this.pointer = null;
      if (this.shown) this.report();
    },
    navigate(event) {
      const p = this.position(event);
      if (event.type === "pointerdown" && event.button === 0) {
        event.currentTarget.setPointerCapture(event.pointerId);
        // Drag the box from the point grabbed. Elsewhere, jump to center.
        const dx = p.x - this.x, dy = p.y - this.y, span = 1 / this.zoom;
        this.grip = dx >= 0 && dx <= span && dy >= 0 && dy <= span
          ? { x: dx, y: dy } : { x: span / 2, y: span / 2 };
      } else if (!this.grip || !event.currentTarget.hasPointerCapture(event.pointerId)) return;
      this.view(p.x - this.grip.x, p.y - this.grip.y, this.zoom);
    },
  },
};
