/**
 * Draws filmed fire. The footage was shot on black, so its light is added to the page.
 *
 * The bed is a strip of flames that repeats across the width. The pointer stokes it: the whole bed
 * surges, and under the pointer a blaze climbs from the ground to the pointer's height. Nothing
 * burns in mid-air.
 */

const VERTEX = `#version 300 es
in vec2 corner; out vec2 uv;
void main() { uv = corner * 0.5 + 0.5; gl_Position = vec4(corner, 0.0, 1.0); }`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 uv; out vec4 result;
uniform sampler2D film;
uniform vec2 size;      // of the canvas, in layout pixels
uniform float hand;     // where the blaze stands, in layout pixels from the left
uniform float reach;    // how high the blaze climbs, in layout pixels
uniform float lean;     // how far the tips trail behind
uniform float fuel;     // 0 to 1.7: how hard the fire is being stoked
uniform float catching; // 0 to 1: the fire catching as the page opens
uniform vec2 words;     // right and bottom edge of the headline
uniform float time;

const float BED = 1596.0 / 1920.0;

vec3 light(vec2 at) {
  vec3 c = texture(film, at).rgb;
  // The film's black is not quite black, and its brightest parts are pinkish.
  c = max(c - 0.035, 0.0) * 1.036;
  float heat = max(c.r, max(c.g, c.b));
  return c * mix(vec3(1.0), vec3(1.06, 0.93, 0.66), smoothstep(0.35, 1.0, heat));
}

vec3 strip(float x, float up, float scale) {
  float across = fract(x / (scale * 0.86 * 1596.0 / 576.0));
  return light(vec2(clamp(across, 0.0008, 0.9992) * BED, 1.0 - up * 0.985 - 0.008)) * smoothstep(1.0, 0.8, up);
}

vec3 bed(vec2 place, float base, float shift) {
  // Lower behind the words, higher on the free side. Only the height changes, never the width.
  float tall = base * mix(0.6, 1.0, smoothstep(0.15, 0.7, uv.x)) * mix(0.3, 1.0, catching) * (1.0 + 0.2 * fuel);
  float up = place.y / tall;
  if (up > 1.0) return vec3(0.0);
  return strip(place.x - lean * 0.25 * up * up + shift, up, base) * (1.0 + 0.2 * fuel);
}

/** The blaze. Its outline is a hill, so its edges are real flame tips and never a faded-out box. */
vec3 blaze(vec2 place, float height, float spread, float scale, float shift) {
  if (fuel < 0.02) return vec3(0.0);
  float rise = clamp(place.y / max(height, 1.0), 0.0, 1.0);
  float from = (place.x - hand - lean * rise * rise) / spread;
  float tall = height * exp(-from * from);
  float up = place.y / max(tall, 1.0);
  if (up > 1.0) return vec3(0.0);
  return strip(place.x - lean * up * up + shift, up, scale) * smoothstep(0.0, 70.0, tall);
}

void main() {
  vec2 place = uv * size;
  float tall = clamp(size.y * 0.47, 250.0, 480.0);
  // Two layers of the same film at different sizes, so the eye finds no pattern.
  vec3 fire = bed(place, tall, 130.0) + bed(place, tall * 0.6, size.x * 0.41) * 0.7;
  float spread = clamp(size.x * 0.13, 95.0, 190.0);
  fire += blaze(place, reach, spread, size.y * 0.78, size.x * 0.23) * 1.25;
  fire += blaze(place, reach * 0.74, spread * 1.45, size.y * 0.56, size.x * 0.67);

  // Where layers pile up, hold the brightness back without changing the colour, so the hottest part
  // keeps its flames and does not turn into a flat yellow patch.
  float peak = max(fire.r, max(fire.g, fire.b));
  if (peak > 1.1) fire *= (1.1 + 0.45 * (1.0 - exp((1.1 - peak) / 0.9))) / peak;

  // Fire lights the dark around it.
  float pulse = 0.92 + 0.08 * sin(time * 9.0) * sin(time * 5.3 + 1.0);
  float foot = exp(-place.y / (size.y * 0.24)) * catching * mix(0.45, 1.0, uv.x);
  float around = exp(-length((place - vec2(hand, reach * 0.45)) / vec2(1.0, 1.5)) / 230.0) * min(fuel, 1.2);
  vec3 ground = vec3(0.051, 0.043, 0.039) + vec3(0.3, 0.085, 0.018) * (foot * (0.62 + 0.25 * fuel) + around * 0.75) * pulse;

  // Keep the headline readable.
  float reading = smoothstep(words.x + 90.0, words.x - 40.0, place.x) * smoothstep(words.y - 50.0, words.y + 30.0, place.y);
  fire *= 1.0 - 0.8 * reading;
  result = vec4(ground + fire * pulse * mix(0.5, 1.0, catching), 1.0);
}`;

export type Fire = {
  film: HTMLVideoElement;
  point: (x: number, y: number) => void;
  leave: () => void;
  burst: () => void;
  /** Fully alight at once, for a still picture. */
  light: () => void;
  step: (seconds: number) => void;
  resize: () => void;
  keepClear: (right: number, bottom: number) => void;
  /** The tip of the blaze, which lags a little behind the pointer. */
  at: () => { x: number; y: number };
  stop: () => void;
};

export function startFire(canvas: HTMLCanvasElement, source: string): Fire | null {
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false });
  if (!gl) return null;

  const program = gl.createProgram();
  for (const [kind, code] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]] as const) {
    const shader = gl.createShader(kind);
    if (!shader) return null;
    gl.shaderSource(shader, code);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
  gl.useProgram(program);

  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const corner = gl.getAttribLocation(program, "corner");
  gl.enableVertexAttribArray(corner);
  gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);

  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, 1, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0]));
  for (const [name, value] of [
    [gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
  ] as const) gl.texParameteri(gl.TEXTURE_2D, name, value);

  const film = document.createElement("video");
  Object.assign(film, { src: source, muted: true, loop: true, playsInline: true, preload: "auto", crossOrigin: "anonymous" });

  const where = (name: string) => gl.getUniformLocation(program, name);
  const spots = { size: where("size"), hand: where("hand"), reach: where("reach"), lean: where("lean"), fuel: where("fuel"), catching: where("catching"), words: where("words"), time: where("time") };
  const size = { width: 1, height: 1 };
  const words = { right: 0, bottom: 1e4 };
  const goal = { x: 0, y: 0, here: false, speed: 0 };
  const flame = { x: 0, y: 0, lean: 0, swing: 0, fuel: 0, reach: 0 };
  let [time, catching, shownFrame] = [0, 0, -1];

  const resize = () => {
    const box = canvas.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio || 1, 1.5);
    [size.width, size.height] = [box.width, box.height];
    canvas.width = Math.max(Math.round(box.width * ratio), 1);
    canvas.height = Math.max(Math.round(box.height * ratio), 1);
  };

  return {
    film,
    resize,
    keepClear: (right, bottom) => void Object.assign(words, { right, bottom }),
    at: () => ({ x: flame.x + flame.lean * 0.5, y: size.height - flame.reach }),
    point: (x, y) => {
      if (!goal.here && flame.fuel < 0.05) Object.assign(flame, { x, y, lean: 0, swing: 0 });
      goal.speed += goal.here ? Math.hypot(x - goal.x, y - goal.y) : 0;
      Object.assign(goal, { x, y, here: true });
    },
    leave: () => (goal.here = false),
    burst: () => (flame.fuel = 1.7),
    light: () => (catching = 1),
    step: (seconds) => {
      const dt = Math.min(seconds, 0.05);
      time += dt;
      if (film.readyState >= 2) {
        catching += (1 - catching) * (1 - Math.exp(-dt * 1.1));
        if (film.currentTime !== shownFrame) {
          shownFrame = film.currentTime;
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, film);
        }
      }
      const before = flame.x;
      const follow = 1 - Math.exp(-dt * 17);
      flame.x += (goal.x - flame.x) * follow;
      flame.y += (goal.y - flame.y) * follow;
      // The tip is tied to the base by a loose spring, so it trails, swings past and settles.
      const pull = -(flame.x - before) / Math.max(dt, 0.004) * 0.2;
      flame.swing += ((Math.max(-230, Math.min(230, pull)) - flame.lean) * 42 - flame.swing * 7.5) * dt;
      flame.lean += flame.swing * dt;
      // Moving air feeds a fire: it burns higher while the hand moves.
      goal.speed *= Math.exp(-dt * 3.2);
      const wanted = goal.here ? 0.9 + Math.min(goal.speed / 520, 0.45) : 0;
      flame.fuel += (wanted - flame.fuel) * (1 - Math.exp(-dt * (wanted > flame.fuel ? 4.5 : 1.9)));

      // The blaze climbs a little past the pointer. Beside the headline it has the whole height, and
      // under the words it stops below them, so it never has to be dimmed to keep them readable.
      const open = Math.min(Math.max((flame.x - words.right - 40) / 180, 0), 1);
      const roof = Math.max(size.height - words.bottom + 10, size.height * 0.3);
      const most = roof + (size.height * 1.05 - roof) * open;
      const climb = Math.max(size.height - flame.y + size.height * 0.14, size.height * 0.5);
      flame.reach = Math.min(climb * Math.min(flame.fuel, 1.35), most);

      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.uniform2f(spots.size, size.width, size.height);
      gl.uniform1f(spots.hand, flame.x);
      gl.uniform1f(spots.reach, flame.reach);
      gl.uniform1f(spots.lean, flame.lean);
      gl.uniform1f(spots.fuel, flame.fuel);
      gl.uniform1f(spots.catching, catching);
      gl.uniform2f(spots.words, words.right, size.height - words.bottom);
      gl.uniform1f(spots.time, time);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    stop: () => {
      film.pause();
      film.removeAttribute("src");
      film.load();
    },
  };
}
