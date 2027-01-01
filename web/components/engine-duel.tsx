"use client";

import { Fragment, useMemo, useState } from "react";
import styles from "./engine-duel.module.css";

type Side = { id: string; name: string; seconds: number; text: string };
type Token = { text: string; pair: number; same: boolean };

/** Lines two readings up word by word, so a difference in one can be found in the other. */
function pairUp(left: string[], right: string[]): [Token[], Token[]] {
  const clean = (word = "") => word.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
  const grid = Array.from({ length: left.length + 1 }, () => new Array<number>(right.length + 1).fill(0));
  for (let i = left.length - 1; i >= 0; i--)
    for (let j = right.length - 1; j >= 0; j--)
      grid[i]![j] = clean(left[i]) === clean(right[j]) ? grid[i + 1]![j + 1]! + 1 : Math.max(grid[i + 1]![j]!, grid[i]![j + 1]!);
  const [a, b]: [Token[], Token[]] = [[], []];
  let [i, j, pair] = [0, 0, 0];
  while (i < left.length || j < right.length) {
    if (i < left.length && j < right.length && clean(left[i]) === clean(right[j])) {
      const same = left[i] === right[j];
      a.push({ text: left[i++]!, pair, same });
      b.push({ text: right[j++]!, pair: pair++, same });
      continue;
    }
    while (i < left.length && (j >= right.length || grid[i + 1]![j]! >= grid[i]![j]!)) a.push({ text: left[i++]!, pair, same: false });
    while (j < right.length && (i >= left.length || grid[i]![j + 1]! >= grid[i]![j]!)) b.push({ text: right[j++]!, pair, same: false });
    pair++;
  }
  return [a, b];
}

export function EngineDuel({ sides }: { sides: [Side, Side] }) {
  const [at, setAt] = useState<number | null>(null);
  const tokens = useMemo(() => pairUp(sides[0].text.split(/\s+/), sides[1].text.split(/\s+/)), [sides]);
  const different = new Set(tokens.flat().filter((token) => !token.same).map((token) => token.pair)).size;
  return (
    <>
      <p className={styles.count}>{different} places where they differ. Point at a word to see what the other engine wrote.</p>
      <div className={`grid ${styles.sides}`} onPointerLeave={() => setAt(null)}>
        {sides.map((side, index) => (
          <article key={side.id} className="span-6">
            <header><h3>{side.name}</h3><span>{side.seconds} seconds</span></header>
            <p>
              {tokens[index]!.map((token, place) => (
                <Fragment key={place}><span data-differs={!token.same || undefined} data-on={token.pair === at || undefined} onPointerEnter={() => setAt(token.pair)}>{token.text}</span>{" "}</Fragment>
              ))}
            </p>
            {/* eslint-disable-next-line @next/next/no-html-link-for-pages -- public pages load in full */}
            <a className="link" href={`/engines/${side.id}`}>See the full {side.name} run</a>
          </article>
        ))}
      </div>
    </>
  );
}
