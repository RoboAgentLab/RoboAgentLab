/**
 * `load` (defineRobot) reading a toy robot's manifest from ../fixtures/manifests/, in a test file that also loads the
 * real robots: the directory points there only while `load` runs, which is when defineRobot reads the manifest, so
 * the robots loaded before or after read their own.
 */
export function withFixtureManifests<A extends unknown[], T>(load: (...args: A) => T): (...args: A) => T {
	return (...args) => {
		const saved = process.env.PI_EMBODIED_MANIFESTS;
		process.env.PI_EMBODIED_MANIFESTS = new URL("../fixtures/manifests/", import.meta.url).pathname;
		try {
			return load(...args);
		} finally {
			if (saved === undefined) delete process.env.PI_EMBODIED_MANIFESTS;
			else process.env.PI_EMBODIED_MANIFESTS = saved;
		}
	};
}
