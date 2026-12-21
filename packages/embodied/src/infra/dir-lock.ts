/**
 * A directory as a lock, for writers in several processes that change one file or one folder of files: the memory
 * library's merges from parallel cells (../capabilities/memory/corpus.ts) and the appends to a user's preference
 * file (./preferences.ts). Creating a directory either succeeds or fails with EEXIST, whoever else tries at the same
 * moment, so exactly one writer holds the lock; the others look again every 200 ms.
 *
 * A lock older than 5 minutes is stale (its holder died) and is taken over. What sits at the lock's path and is no
 * directory, a link there included (one that leads nowhere too), is no lock and goes.
 */

import { lstatSync, mkdirSync, rmSync } from "node:fs";

const STALE_MS = 300_000;
const RETRY_MS = 200;

/** Run `fn` while holding the lock directory `lock` (its parent must exist), and release it whatever `fn` did. */
export async function locked<T>(lock: string, fn: () => T): Promise<T> {
	for (;;) {
		try {
			mkdirSync(lock);
			break;
		} catch (e) {
			if ((e as NodeJS.ErrnoException).code !== "EEXIST") throw e;
			try {
				// The entry itself: a link there (one that leads nowhere too) is no lock and goes.
				const held = lstatSync(lock);
				if (!held.isDirectory() || Date.now() - held.mtimeMs > STALE_MS)
					rmSync(lock, { recursive: true, force: true });
			} catch {
				// another process removed it first
			}
			await new Promise((r) => setTimeout(r, RETRY_MS));
		}
	}
	try {
		return fn();
	} finally {
		rmSync(lock, { recursive: true, force: true });
	}
}
