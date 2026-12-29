// MotorMind's geometry (src/modes/motormind/geometry.ts) and the env servers' Python geometry
// (services/pi_embodied_services/utils/back_projection.py) answer the same cases alike: the fixture is
// written by services/tests/back_projection_golden.py and checked there by test_back_projection.py.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { type Cam, onPlane, project, ray, triangulate } from "../src/modes/motormind/geometry.ts";
import type { Vec3 } from "../src/modes/motormind/types.ts";

type Golden = {
	cameras: Cam[];
	project: { camera: number; point: Vec3; uv: [number, number] | null }[];
	ray: { camera: number; uv: [number, number]; origin: Vec3; dir: Vec3 }[];
	plane: { camera: number; uv: [number, number]; z: number; point: Vec3 | null; error: string | null }[];
	views: {
		a: number;
		pa: [number, number];
		b: number;
		pb: [number, number];
		point: Vec3 | null;
		skew_m: number | null;
		error: string | null;
	}[];
};

const golden = JSON.parse(
	readFileSync(new URL("./fixtures/back-projection-golden.json", import.meta.url), "utf8"),
) as Golden;

/** The fixture keeps nine decimals. */
const close = (got: readonly number[] | undefined, want: readonly number[], tol: number, what: string) => {
	assert.ok(got, `${what}: an answer`);
	assert.equal(got.length, want.length, what);
	for (let i = 0; i < want.length; i++)
		assert.ok(Math.abs(got[i] - want[i]) <= tol, `${what}: ${got[i]} is not ${want[i]}`);
};

test("a point's pixel and a pixel's ray", () => {
	assert.ok(golden.project.some((c) => c.uv === null) && golden.project.some((c) => c.uv !== null));
	for (const [i, c] of golden.project.entries()) {
		const got = project(golden.cameras[c.camera], c.point);
		if (c.uv === null) assert.equal(got, undefined, `project ${i}: behind the camera`);
		else close(got, c.uv, 1e-8, `project ${i}`);
	}
	for (const [i, c] of golden.ray.entries()) {
		const got = ray(golden.cameras[c.camera], c.uv[0], c.uv[1]);
		close(got.origin, c.origin, 1e-8, `ray ${i} origin`);
		close(got.dir, c.dir, 1e-8, `ray ${i} direction`);
	}
});

test("a pixel's ray on a level plane", () => {
	for (const error of [null, "level", "behind"]) assert.ok(golden.plane.some((c) => c.error === error));
	for (const [i, c] of golden.plane.entries()) {
		const got = onPlane(golden.cameras[c.camera], c.uv[0], c.uv[1], c.z);
		if (c.point === null) assert.equal(got, undefined, `plane ${i}: ${c.error}`);
		else close(got, c.point, 1e-8, `plane ${i}`);
	}
});

test("two views' closest point and how far the rays miss", () => {
	for (const error of [null, "parallel", "behind"]) assert.ok(golden.views.some((c) => c.error === error));
	assert.ok(
		golden.views.some((c) => (c.skew_m ?? 0) > 0.005),
		"rays that miss by millimetres are among the cases",
	);
	for (const [i, c] of golden.views.entries()) {
		const got = triangulate(golden.cameras[c.a], c.pa, golden.cameras[c.b], c.pb);
		if (c.point === null) {
			assert.equal(got, undefined, `views ${i}: ${c.error}`);
			continue;
		}
		close(got?.point, c.point, 1e-8, `views ${i}`);
		close(got ? [got.skew_m] : undefined, [c.skew_m as number], 1e-8, `views ${i} skew`);
	}
});
