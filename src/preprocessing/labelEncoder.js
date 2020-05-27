/** Maps class labels (strings / numbers) <-> integers 0..k-1. */
export class LabelEncoder {
  constructor() {
    this.classes = [];
  }

  fit(labels) {
    const unique = [...new Set(labels)];
    unique.sort((a, b) => (typeof a === 'number' && typeof b === 'number' ? a - b : String(a).localeCompare(String(b))));
    this.classes = unique;
    return this;
  }

  encode(labels) {
    return labels.map((l) => {
      const i = this.classes.indexOf(l);
      if (i < 0) throw new Error(`Unknown label "${l}". Known: ${this.classes.join(', ')}`);
      return i;
    });
  }

  decode(indices) {
    return indices.map((i) => this.classes[i]);
  }

  toJSON() {
    return { classes: this.classes };
  }

  static fromJSON(json) {
    const e = new LabelEncoder();
    e.classes = json.classes;
    return e;
  }
}
