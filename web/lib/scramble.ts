const NOISE = "abcdefghklmnoprstuvwxyz&%#?/=+*0123456789";

/** The text part-way from noise to its true letters. Settles from left to right. */
export function scramble(text: string, progress: number, seed: number): string {
  if (progress >= 1) return text;
  let out = "";
  for (let index = 0; index < text.length; index++) {
    const letter = text[index]!;
    const settles = (index / Math.max(text.length, 1)) * 0.72 + ((index * 7919) % 97) / 97 * 0.28;
    if (letter === " " || progress >= settles) out += letter;
    else if (progress > settles - 0.42) out += NOISE[(index * 31 + seed * 17) % NOISE.length];
    else out += "\u2007";
  }
  return out;
}
