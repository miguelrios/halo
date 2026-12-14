// Render the cases on stdin with Pi codemode's own declaration functions and print the results as JSON.
//
//   PI_CODEMODE_SRC=<pi checkout>/packages/codemode/src node scripts/codemode_goldens.mjs < cases.json
//
// Needs Node 22.18 or later (TypeScript type stripping). Driven by scripts/codemode_goldens.py.

import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { join } from "node:path";

const src = process.env.PI_CODEMODE_SRC;
if (!src) throw new Error("set PI_CODEMODE_SRC to pi's packages/codemode/src");
const pi = await import(pathToFileURL(join(src, "declarations.ts")).href);

const cases = JSON.parse(readFileSync(0, "utf8"));
const out = {
	identifiers: cases.identifiers.map((name) => pi.toCodemodeIdentifier(name)),
	schemas: cases.schemas.map((schema) => ({
		type: pi.schemaToType(schema),
		small: pi.schemaToType(schema, { maxChars: cases.small_max_chars }),
	})),
	tools: cases.tools.map((tool) => ({
		signature: pi.renderToolSignature(tool),
		signature_small: pi.renderToolSignature(tool, { inputMaxChars: cases.small_max_chars }),
		sample: pi.renderToolSample(tool),
	})),
	declarations: cases.declarations.map((set) => pi.renderDeclarations({ tools: set.tools, globals: set.globals })),
};
process.stdout.write(JSON.stringify(out));
