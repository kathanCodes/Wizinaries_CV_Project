// One Euro filter (Casiez et al., CHI 2012): a port of air_canvas/tracking.py OneEuro1D with
// the defaults of air_canvas/config.py (min_cutoff 1.2 Hz, beta 0.015, d_cutoff 1.0 Hz).

class LowPass {
  constructor() {
    this.y = null;
  }
  filter(x, a) {
    this.y = this.y === null ? x : a * x + (1 - a) * this.y;
    return this.y;
  }
}

export class OneEuro1D {
  constructor(minCutoff = 1.2, beta = 0.015, dCutoff = 1.0) {
    Object.assign(this, { minCutoff, beta, dCutoff });
    this.x = new LowPass();
    this.dx = new LowPass();
    this.tPrev = null;
    this.xPrev = null;
  }

  static alpha(cutoff, te) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / te);
  }

  filter(x, t) {
    if (this.tPrev === null) {
      this.tPrev = t;
      this.xPrev = x;
      this.dx.y = 0;
      return this.x.filter(x, 1);
    }
    const te = Math.max(t - this.tPrev, 1e-6);
    const edx = this.dx.filter((x - this.xPrev) / te, OneEuro1D.alpha(this.dCutoff, te));
    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    const y = this.x.filter(x, OneEuro1D.alpha(cutoff, te));
    this.tPrev = t;
    this.xPrev = y;
    return y;
  }
}

export class OneEuro2D {
  constructor(...args) {
    this.args = args;
    this.reset();
  }
  reset() {
    this.fx = new OneEuro1D(...this.args);
    this.fy = new OneEuro1D(...this.args);
  }
  filter([x, y], t) {
    return [this.fx.filter(x, t), this.fy.filter(y, t)];
  }
}
