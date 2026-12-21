#!/usr/bin/env node
/**
 * archive.mjs [<archive record>] [--store <dir>] [--loop <loop dir or loop.json>] [--text]
 *
 * `mem/archive` (src/infra/archive.ts): the elites a search kept, round by round. Given the archive record of a round
 * it prints the chain that ends there, round 0 first; given none, every chain of the store (from each archive no
 * other has as its parent), or with --loop the chain the loop's account ends in. Per round: the record, and the
 * elites best first with their score, the candidate (round and index), the program's SHA-256 and its own record. The
 * store is --store, else $PI_EMBODIED_DIRS_RECORDS.
 *
 *   node src/scripts/reward-loop.mjs <dir> ... --keep 3 --store <dir>      (writes the records)
 *   node src/scripts/archive.mjs --store <dir> --text
 *   node src/scripts/archive.mjs --store <dir> --loop <dir> --text         (checked against the loop's account)
 *
 * What is checked from the store alone, in every round's archive: the body (elites in order, none twice, no more
 * than k, each with a score and a program), the parent links, each round against the one before it (an elite of an
 * earlier round is the same elite there, and an elite is gone only when it was outranked), and for the reward loop
 * that every elite names a `reward` record of the store with the elite's program. The reward loop stores that record
 * for a trained candidate only; but whether the candidate at that round and index was the one trained, and scored
 * what the archive says, is in no record.
 *
 * --loop adds the loop's account (its loop.json, or the directory that holds it): every archive of the chain must be
 * the record the account names for its round, every elite a trained candidate of the account with that program and
 * score (one the account has as refused or failed is refused here whatever the archive says of its score), and
 * each round's elites the best k of the account's candidates up to that round.
 *
 * JSON is printed (--text: a few lines per chain). Exit 1 when one of these checks fails. Nothing is written.
 */
import { existsSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { accountError, archiveHeads, chainText, readArchiveChain } from "../infra/archive.ts";
import { storeDir } from "../infra/records.ts";

const USAGE = "usage: archive.mjs [<archive record>] [--store <dir>] [--loop <loop dir or loop.json>] [--text]";

/** The account --loop names: a loop.json, or the loop's directory. */
function readAccount(given) {
	const path = resolve(given);
	const file = existsSync(path) && statSync(path).isDirectory() ? join(path, "loop.json") : path;
	if (!existsSync(file)) throw new Error(`--loop: ${file} does not exist`);
	let account;
	try {
		account = JSON.parse(readFileSync(file, "utf8"));
	} catch (e) {
		throw new Error(`--loop: ${file} is not JSON: ${e.message}`);
	}
	if (!account || typeof account !== "object" || !Array.isArray(account.candidates))
		throw new Error(`--loop: ${file} is not a loop's account (it lists no candidates)`);
	if (account.archive !== undefined && !Array.isArray(account.archive))
		throw new Error(`--loop: ${file}: archive is not a list`);
	return { file, account };
}

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: { store: { type: "string" }, loop: { type: "string" }, text: { type: "boolean" } },
	});
	if (positionals.length > 1) throw new Error(USAGE);
	const store = storeDir(values.store);
	const loop = values.loop === undefined ? null : readAccount(values.loop);
	let heads;
	if (positionals.length) heads = [positionals[0].trim()];
	else if (loop) {
		// The account's own chain, not every chain of the store: another loop's archives are not this account's.
		const last = loop.account.archive?.at(-1)?.record;
		if (!last)
			throw new Error(
				`${loop.file} names no archive record: the loop kept one program (--keep 1) or ran without a record store`,
			);
		heads = [last];
	} else heads = archiveHeads(store);
	const chains = heads.map((id) => readArchiveChain(store, id));
	if (loop)
		for (const chain of chains) {
			const wrong = accountError(chain, loop.account);
			if (wrong) throw new Error(`${wrong} (the account is ${loop.file})`);
		}
	if (values.text) console.log(chains.map(chainText).join("\n\n") || `no archive record in ${store}`);
	else
		console.log(
			JSON.stringify(
				chains.map((chain) => chain.map((a) => ({ record: a.id, parent: a.parents[0] ?? null, ...a.body }))),
				null,
				2,
			),
		);
} catch (e) {
	console.error(`archive: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
