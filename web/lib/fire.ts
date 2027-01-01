/**
 * A small fluid simulation of fire, run on the graphics card.
 *
 * Heat rises and drags the air with it, the air swirls, and heat cools into nothing. A bed of
 * embers burns along the bottom. The pointer is fuel: it feeds the bed below it and burns by
 * itself, more strongly the longer it stays and the faster it moves.
 */

const VERTEX = `#version 300 es
in vec2 corner; out vec2 uv;
void main() { uv = corner * 0.5 + 0.5; gl_Position = vec4(corner, 0.0, 1.0); }`;

const HEAD = `#version 300 es
precision highp float; precision highp sampler2D;
in vec2 uv; out vec4 result; uniform vec2 texel; uniform float aspect;`;

const NOISE = `
float hash(vec2 p) { p = fract(p * vec2(234.34, 435.345)); p += dot(p, p + 34.23); return fract(p.x * p.y); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float layers(vec2 p) { return noise(p) * 0.55 + noise(p * 2.1 + 7.3) * 0.3 + noise(p * 4.3 + 1.7) * 0.15; }`;

const SHADERS = {
  advect: `${HEAD} uniform sampler2D velocity, source; uniform float dt, keep, loss; uniform vec4 words;
void main() {
  vec2 from = uv - dt * texture(velocity, uv).xy * vec2(1.0 / aspect, 1.0);
  // Losing a fixed amount, not only a share, is what gives flames their points.
  vec4 moved = texture(source, from) * keep;
  // Flames die quickly where the words are, so the words stay readable.
  float reading = smoothstep(words.x + 0.12, words.x - 0.08, uv.x) * smoothstep(words.y - 0.06, words.y + 0.08, uv.y);
  result = sign(moved) * max(abs(moved) - loss * dt * (1.0 + 7.0 * reading), 0.0);
}`,
  feed: `${HEAD} uniform sampler2D source; uniform float time, dt; uniform vec4 pointer; uniform float fuel;${NOISE}
void main() {
  vec4 now = texture(source, uv);
  float x = uv.x * aspect;
  float embers = layers(vec2(x * 4.5, time * 0.5)) * layers(vec2(x * 15.0 + 4.0, time * 1.6));
  // Low behind the words on the left, higher on the right.
  embers *= mix(0.62, 1.0, smoothstep(0.25, 0.7, uv.x));
  float near = exp(-pow((x - pointer.x * aspect) * 4.5, 2.0)) * fuel * smoothstep(0.8, 0.0, pointer.y);
  float bed = smoothstep(0.03, 0.0, uv.y) * smoothstep(0.17, 0.42, embers + near * 0.22) * (0.95 + near * 0.75);
  vec2 away = vec2((uv.x - pointer.x) * aspect, uv.y - pointer.y);
  float flicker = 0.6 + 0.7 * layers(vec2(x * 14.0, uv.y * 14.0 - time * 5.0));
  float log = exp(-dot(away, away) / 0.0006) * fuel * flicker;
  now.r = max(now.r, bed);
  now.r = min(now.r + log * dt * 13.0, 1.35);
  result = now;
}`,
  force: `${HEAD} uniform sampler2D velocity, heat; uniform float dt, time; uniform vec4 pointer; uniform float fuel;${NOISE}
float curl(vec2 at) {
  return texture(velocity, at + vec2(texel.x, 0)).y - texture(velocity, at - vec2(texel.x, 0)).y
       - texture(velocity, at + vec2(0, texel.y)).x + texture(velocity, at - vec2(0, texel.y)).x;
}
void main() {
  vec2 v = texture(velocity, uv).xy;
  float t = texture(heat, uv).r;
  float here = curl(uv);
  vec2 slope = vec2(abs(curl(uv + vec2(0, texel.y))) - abs(curl(uv - vec2(0, texel.y))),
                    abs(curl(uv - vec2(texel.x, 0))) - abs(curl(uv + vec2(texel.x, 0))));
  v += slope / (length(slope) + 1e-4) * here * dt * 16.0;
  v.y += t * dt * 2.1;
  v.x += (layers(vec2(uv.x * aspect * 9.0, uv.y * 7.0 - time * 1.5)) - 0.5) * t * dt * 9.0;
  vec2 away = vec2((uv.x - pointer.x) * aspect, uv.y - pointer.y);
  v += pointer.zw * exp(-dot(away, away) / 0.009) * dt * 13.0;
  result = vec4(clamp(v, -2.5, 2.5) * (1.0 - 0.9 * dt), 0.0, 1.0);
}`,
  divergence: `${HEAD} uniform sampler2D velocity;
void main() {
  float l = texture(velocity, uv - vec2(texel.x, 0)).x, r = texture(velocity, uv + vec2(texel.x, 0)).x;
  float b = texture(velocity, uv - vec2(0, texel.y)).y, t = texture(velocity, uv + vec2(0, texel.y)).y;
  result = vec4(0.5 * (r - l + t - b), 0.0, 0.0, 1.0);
}`,
  pressure: `${HEAD} uniform sampler2D pressure, divergence;
void main() {
  float l = texture(pressure, uv - vec2(texel.x, 0)).x, r = texture(pressure, uv + vec2(texel.x, 0)).x;
  float b = texture(pressure, uv - vec2(0, texel.y)).x, t = texture(pressure, uv + vec2(0, texel.y)).x;
  result = vec4((l + r + b + t - texture(divergence, uv).x) * 0.25, 0.0, 0.0, 1.0);
}`,
  subtract: `${HEAD} uniform sampler2D pressure, velocity;
void main() {
  float l = texture(pressure, uv - vec2(texel.x, 0)).x, r = texture(pressure, uv + vec2(texel.x, 0)).x;
  float b = texture(pressure, uv - vec2(0, texel.y)).x, t = texture(pressure, uv + vec2(0, texel.y)).x;
  result = vec4(texture(velocity, uv).xy - 0.5 * vec2(r - l, t - b), 0.0, 1.0);
}`,
  // The fire is drawn only with letters. Each one sits in a cell, and the air in that cell
  // pushes, leans and swells it.
  show: `${HEAD} uniform sampler2D heat, velocity, glyphs; uniform float time; uniform vec4 grid;${NOISE}
vec3 flame(float t) {
  vec3 c = mix(vec3(0.12, 0.02, 0.008), vec3(0.5, 0.06, 0.012), smoothstep(0.03, 0.2, t));
  c = mix(c, vec3(0.95, 0.24, 0.025), smoothstep(0.16, 0.42, t));
  c = mix(c, vec3(1.0, 0.57, 0.1), smoothstep(0.4, 0.78, t));
  return mix(c, vec3(1.0, 0.91, 0.64), smoothstep(0.78, 1.2, t));
}
float letter(vec2 cellId, vec2 inside, out float t) {
  vec2 middle = (cellId + 0.5) * grid.xy;
  vec2 air = texture(velocity, middle).xy;
  float own = hash(cellId + 3.7);
  t = textureLod(heat, middle, 1.0).r;
  t *= 0.72 + 0.6 * layers(vec2(cellId.x * 0.31, cellId.y * 0.2 - time * 1.6));
  inside -= clamp(air * vec2(0.55, 0.3), -0.42, 0.42);
  float lean = clamp(air.x * 1.5, -0.9, 0.9) + (own - 0.5) * 0.35;
  inside = mat2(cos(lean), -sin(lean), sin(lean), cos(lean)) * inside;
  inside /= 0.74 + min(t, 1.1) * 0.5;
  if (t < 0.05 || abs(inside.x) > 0.5 || abs(inside.y) > 0.5) return 0.0;
  float turn = floor(time * (1.5 + own * 3.0) + own * 31.0);
  float index = clamp(floor(min(t, 1.05) / 1.05 * grid.z + (hash(cellId + turn) - 0.5) * 5.0), 0.0, grid.z - 1.0);
  return textureLod(glyphs, vec2((index + inside.x + 0.5) / grid.z, 0.5 - inside.y), 0.0).r;
}
void main() {
  vec2 cellId = floor(uv / grid.xy), inside = fract(uv / grid.xy) - 0.5;
  vec3 light = vec3(0.0);
  // A pushed letter can reach into the cells beside it.
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec2 next = vec2(x, y); float t;
    float shape = letter(cellId + next, inside - next, t);
    light = max(light, flame(t) * shape * smoothstep(0.05, 0.2, t));
  }
  float glow = textureLod(heat, uv, 3.0).r * 0.16 + textureLod(heat, uv, 5.0).r * 0.3 + textureLod(heat, uv, 6.5).r * 0.45;
  result = vec4(vec3(0.051, 0.043, 0.039) + vec3(0.42, 0.095, 0.02) * glow + light, 1.0);
}`,
} as const;

type Pass = { program: WebGLProgram; at: (name: string) => WebGLUniformLocation | null };
type Target = { texture: WebGLTexture; buffer: WebGLFramebuffer; width: number; height: number };
type Pair = { read: Target; write: Target; swap: () => void };

// From thin to dense, so brighter parts of the flame are fuller letters.
const LETTERS = "iltrjcfvszxyeoaunkbdpqghwmRSEKAXNHBQMW";

/** Every letter in one strip, drawn in the site's own typeface. */
function drawLetters(width: number, height: number, family: string): HTMLCanvasElement {
  const strip = document.createElement("canvas");
  strip.width = width * LETTERS.length;
  strip.height = height;
  const pen = strip.getContext("2d");
  if (pen) {
    pen.fillStyle = "#fff";
    pen.textAlign = "center";
    pen.textBaseline = "middle";
    pen.font = `600 ${Math.round(height * 0.92)}px ${family}`;
    [...LETTERS].forEach((letter, index) => pen.fillText(letter, (index + 0.5) * width, height * 0.5));
  }
  return strip;
}

export type Fire = {
  point: (x: number, y: number) => void;
  leave: () => void;
  burst: (x: number, y: number) => void;
  step: (seconds: number) => void;
  resize: () => void;
  /** Right and bottom edge of the text, 0 to 1 from the bottom left. */
  keepClear: (right: number, bottom: number) => void;
  stop: () => void;
};

export function startFire(canvas: HTMLCanvasElement): Fire | null {
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, powerPreference: "low-power" });
  if (!gl || !gl.getExtension("EXT_color_buffer_float")) return null;

  const compile = (kind: number, source: string) => {
    const shader = gl.createShader(kind);
    if (!shader) throw new Error("no shader");
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader) ?? "shader");
    return shader;
  };
  const makePass = (fragment: string): Pass => {
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragment));
    gl.bindAttribLocation(program, 0, "corner");
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error("link");
    const found = new Map<string, WebGLUniformLocation | null>();
    return {
      program,
      at: (name) => {
        if (!found.has(name)) found.set(name, gl.getUniformLocation(program, name));
        return found.get(name) ?? null;
      },
    };
  };

  let passes: Record<keyof typeof SHADERS, Pass>;
  try {
    passes = Object.fromEntries(Object.entries(SHADERS).map(([name, source]) => [name, makePass(source)])) as typeof passes;
  } catch {
    return null;
  }

  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  const target = (width: number, height: number, mips: boolean): Target => {
    const texture = gl.createTexture();
    const buffer = gl.createFramebuffer();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, mips ? Math.floor(Math.log2(Math.max(width, height))) + 1 : 1, gl.RGBA16F, width, height);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mips ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, buffer);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    return { texture, buffer, width, height };
  };
  const pair = (width: number, height: number, mips = false): Pair => {
    const made: Pair = { read: target(width, height, mips), write: target(width, height, mips), swap: () => undefined };
    made.swap = () => ([made.read, made.write] = [made.write, made.read]);
    return made;
  };
  const drop = (...targets: Target[]) => {
    for (const { texture, buffer } of targets) {
      gl.deleteTexture(texture);
      gl.deleteFramebuffer(buffer);
    }
  };

  let velocity: Pair, heat: Pair, pressure: Pair, divergence: Target;
  const glyphs: Target = { texture: gl.createTexture(), buffer: gl.createFramebuffer(), width: 1, height: 1 };
  const cell = { width: 1, height: 1 };
  let aspect = 1;
  let time = 20;
  const words = { right: 0, bottom: 1 };
  const pointer = { x: 0.68, y: 0.3, vx: 0, vy: 0, fuel: 0, wanted: 0 };

  function resize() {
    const box = canvas.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio || 1, 1.5);
    const width = Math.max(Math.round(box.width * ratio), 1);
    const height = Math.max(Math.round(box.height * ratio), 1);
    if (canvas.width === width && canvas.height === height && velocity) return;
    canvas.width = width;
    canvas.height = height;
    aspect = width / height;
    if (velocity) drop(velocity.read, velocity.write, heat.read, heat.write, pressure.read, pressure.write, divergence);
    const size = (rows: number): [number, number] => [Math.max(Math.round(rows * aspect), 2), rows];
    velocity = pair(...size(128));
    pressure = pair(...size(128));
    divergence = target(...size(128), false);
    heat = pair(...size(288), true);
    // Cells in screen pixels, a little larger on large screens.
    const tall = Math.max(13, Math.min(17, box.height / 54)) * ratio;
    [cell.width, cell.height] = [(tall * 0.66) / width, tall / height];
    gl!.bindTexture(gl!.TEXTURE_2D, glyphs.texture);
    gl!.pixelStorei(gl!.UNPACK_ALIGNMENT, 1);
    gl!.texImage2D(gl!.TEXTURE_2D, 0, gl!.R8, gl!.RED, gl!.UNSIGNED_BYTE, drawLetters(Math.round(tall), Math.round(tall * 1.5), getComputedStyle(canvas).fontFamily));
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MIN_FILTER, gl!.LINEAR);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MAG_FILTER, gl!.LINEAR);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_WRAP_S, gl!.CLAMP_TO_EDGE);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_WRAP_T, gl!.CLAMP_TO_EDGE);
  }

  function run(pass: Pass, out: Target | null, textures: Record<string, Target>, numbers: Record<string, number | number[]> = {}) {
    if (!gl) return;
    gl.useProgram(pass.program);
    const width = out?.width ?? canvas.width;
    const height = out?.height ?? canvas.height;
    gl.viewport(0, 0, width, height);
    gl.bindFramebuffer(gl.FRAMEBUFFER, out?.buffer ?? null);
    gl.uniform2f(pass.at("texel"), 1 / width, 1 / height);
    gl.uniform1f(pass.at("aspect"), aspect);
    Object.entries(textures).forEach(([name, { texture }], unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.uniform1i(pass.at(name), unit);
    });
    for (const [name, value] of Object.entries(numbers)) {
      if (typeof value === "number") gl.uniform1f(pass.at(name), value);
      else gl.uniform4f(pass.at(name), value[0] ?? 0, value[1] ?? 0, value[2] ?? 0, value[3] ?? 0);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  function step(seconds: number) {
    const dt = Math.min(seconds, 1 / 30);
    time += dt;
    // Wood takes a moment to catch, and keeps glowing after it is taken away.
    pointer.fuel += (pointer.wanted - pointer.fuel) * (1 - Math.exp(-dt * (pointer.wanted > pointer.fuel ? 5 : 2)));
    const at = [pointer.x, pointer.y, pointer.vx, pointer.vy];
    const both = { pointer: at, fuel: pointer.fuel, time, dt };

    run(passes.force, velocity.write, { velocity: velocity.read, heat: heat.read }, both);
    velocity.swap();
    run(passes.advect, velocity.write, { velocity: velocity.read, source: velocity.read }, { dt, keep: 1, loss: 0 });
    velocity.swap();
    run(passes.divergence, divergence, { velocity: velocity.read });
    for (let round = 0; round < 16; round++) {
      run(passes.pressure, pressure.write, { pressure: pressure.read, divergence });
      pressure.swap();
    }
    run(passes.subtract, velocity.write, { pressure: pressure.read, velocity: velocity.read });
    velocity.swap();
    run(passes.advect, heat.write, { velocity: velocity.read, source: heat.read }, { dt, keep: Math.exp(-dt * 0.55), loss: 0.62, words: [words.right, words.bottom] });
    heat.swap();
    run(passes.feed, heat.write, { source: heat.read }, both);
    heat.swap();

    gl!.activeTexture(gl!.TEXTURE0);
    gl!.bindTexture(gl!.TEXTURE_2D, heat.read.texture);
    gl!.generateMipmap(gl!.TEXTURE_2D);
    run(passes.show, null, { heat: heat.read, velocity: velocity.read, glyphs }, { time, grid: [cell.width, cell.height, LETTERS.length] });

    const slow = Math.exp(-dt * 7);
    pointer.vx *= slow;
    pointer.vy *= slow;
  }

  resize();
  // Burn in before the first picture, so the fire is already there.
  for (let frame = 0; frame < 70; frame++) step(1 / 30);

  return {
    point: (x, y) => {
      pointer.vx = Math.max(-2, Math.min(2, pointer.vx + (x - pointer.x) * aspect * 9));
      pointer.vy = Math.max(-2, Math.min(2, pointer.vy + (y - pointer.y) * 9));
      pointer.x = x;
      pointer.y = y;
      pointer.wanted = Math.min(0.75 + Math.hypot(pointer.vx, pointer.vy) * 0.4, 1.25);
    },
    leave: () => (pointer.wanted = 0),
    burst: (x, y) => {
      Object.assign(pointer, { x, y, fuel: 2.2, vy: 1.4 });
    },
    step,
    resize,
    keepClear: (right, bottom) => void Object.assign(words, { right, bottom }),
    stop: () => gl.getExtension("WEBGL_lose_context")?.loseContext(),
  };
}
