// QSlider emits model updates throughout a drag, then one change on release.
export default {
  props: { scale: Object, logarithmic: Boolean, disable: Boolean },
  emits: ["commit"],
  template: `
    <q-btn v-if="scale" round flat dense size="13px" color="primary"
      :disable="disable" :title="title" :aria-label="title" aria-haspopup="true"
      :aria-expanded="open" @click.stop>
      <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true" fill="currentColor">
        <rect x="1" y="10" width="20" height="2" rx="1" />
        <circle cx="14" cy="11" r="4" />
      </svg>
      <q-menu v-model="open" :anchor="logarithmic ? 'top middle' : 'bottom middle'"
        :self="logarithmic ? 'bottom middle' : 'top middle'" :offset="[0, 8]"
        class="beam-slider-popup" :transition-duration="100" @before-hide="draft = null">
        <header>
          <span>{{ logarithmic ? "Exposure" : scale.label }}</span>
          <output>{{ preview }}</output>
        </header>
        <q-slider :key="scale.token" snap color="primary" :disable="disable"
          :min="0" :max="ticks" :step="1" :model-value="draft ?? position"
          :aria-label="scale.label" :aria-valuetext="preview"
          @update:model-value="draft = $event" @change="commit" />
        <footer>
          <span>{{ format(scale.low) }}</span>
          <span v-if="logarithmic">Log scale</span>
          <span>{{ format(scale.high) }}</span>
        </footer>
      </q-menu>
    </q-btn>
  `,
  data() { return { draft: null, open: false }; },
  computed: {
    title() { return this.logarithmic ? "Exposure slider" : "Gain slider"; },
    ticks() {
      const { low, high, step } = this.scale;
      return this.logarithmic ? 1000 : Math.ceil((high - low) / step);
    },
    position() {
      const { low, high, step, value } = this.scale;
      if (value === high) return this.ticks;
      const tick = Math.round(this.logarithmic
        ? this.ticks * Math.log(value / low) / Math.log(high / low)
        : (value - low) / step);
      // Reserve the endpoints even when a manually entered value is very close.
      return value === low ? 0 : Math.min(this.ticks - 1, Math.max(1, tick));
    },
    preview() {
      const value = this.draft === null ? this.scale.value : this.valueAt(this.draft);
      return this.format(value);
    },
  },
  watch: {
    scale(next, previous) {
      this.draft = null;
      if (next?.camera !== previous?.camera) this.open = false;
    },
  },
  methods: {
    format(value) { return (Number(value.toFixed(2)) + " " + this.scale.unit).trim(); },
    valueAt(tick) {
      const { low, high, step, value } = this.scale;
      if (tick === 0) return low;
      // A fractional SDK maximum need not be a multiple of the gain step.
      if (tick === this.ticks) return high;
      if (tick === this.position) return value;
      const next = this.logarithmic
        ? Math.round(low * (high / low) ** (tick / this.ticks))
        : Number((low + tick * step).toFixed(2));
      return Math.min(high, Math.max(low, next));
    },
    commit(tick) {
      if (!this.open || this.draft === null || this.disable) return;
      const value = this.valueAt(tick);
      if (value === this.scale.value) this.draft = null;
      else this.$emit("commit", { token: this.scale.token, value });
    },
  },
};
