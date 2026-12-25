import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync, copyFileSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const cwd = mkdtempSync(join(tmpdir(), "torch-consumer-"));
try {
  const pack = execFileSync("npm", ["pack", "--json", "--pack-destination", cwd], {
    cwd: root,
    encoding: "utf8",
  });
  const [{ filename, size, files }] = JSON.parse(pack);
  const paths = new Set(files.map((file) => file.path));
  const readme = readFileSync(join(root, "README.md"), "utf8");
  for (const [, target] of readme.matchAll(/\]\(([^)]+)\)/g)) {
    if (!/^(https?:|#)/.test(target) && !paths.has(target.split("#")[0])) {
      throw new Error("Missing README target in archive: " + target);
    }
  }
  writeFileSync(join(cwd, "package.json"), JSON.stringify({ private: true, type: "module" }));
  execFileSync(
    "npm",
    ["install", "--offline", "--ignore-scripts", "--no-audit", "--no-fund", "./" + filename],
    { cwd, stdio: "inherit" },
  );
  const examples = ["classifier", "streaming"];
  for (const name of examples) copyFileSync(join(root, "examples", name + ".ts"), join(cwd, name + ".ts"));
  execFileSync(
    join(root, "node_modules/.bin/tsc"),
    ["--strict", "--target", "ES2022", "--module", "NodeNext", ...examples.map((name) => name + ".ts")],
    { cwd, stdio: "inherit" },
  );
  for (const name of examples) execFileSync(process.execPath, [name + ".js"], { cwd, stdio: "inherit" });
  for (const name of ["train", "sequence"])
    execFileSync(process.execPath, ["node_modules/pytorch-typescript/examples/" + name + ".mjs"], {
      cwd,
      stdio: "inherit",
    });
  console.log("Package smoke test passed,", size, "bytes compressed");
} finally {
  rmSync(cwd, { recursive: true, force: true });
}
