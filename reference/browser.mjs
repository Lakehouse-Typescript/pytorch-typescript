import { createServer } from "node:http";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { once } from "node:events";
import { execFile } from "node:child_process";
import { promisify } from "node:util";

const server = createServer(async (req, res) => {
  if (req.url === "/") {
    res.setHeader("Content-Type", "text/html");
    res.end(`<!doctype html><body>
      <script type="importmap">{"imports":{"pytorch-typescript":"/dist/index.js"}}</script>
      <script type="module">
        import "/examples/train.mjs";
        import "/examples/sequence.mjs";
        document.body.dataset.result = "passed";
      </script>`);
    return;
  }
  if (
    /^\/dist\/[a-z]+\.js$/.test(req.url) ||
    ["/examples/train.mjs", "/examples/sequence.mjs"].includes(req.url)
  ) {
    try {
      const bytes = await readFile(new URL(".." + req.url, import.meta.url));
      res.setHeader("Content-Type", "text/javascript");
      res.end(bytes);
      return;
    } catch {
      /* Return a missing module as a 404. */
    }
  }
  res.writeHead(404).end();
});
const profile = await mkdtemp(join(tmpdir(), "torch-browser-"));
try {
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const { stdout } = await promisify(execFile)(
    process.env.CHROME ?? "google-chrome",
    [
      "--headless",
      "--disable-gpu",
      "--no-first-run",
      "--disable-background-networking",
      "--user-data-dir=" + profile,
      "--dump-dom",
      "http://127.0.0.1:" + server.address().port + "/",
    ],
    { timeout: 30000 },
  );
  if (!stdout.includes('data-result="passed"')) throw new Error("Browser training failed: " + stdout);
  console.log("Browser XOR, GRU training and model reload passed");
} finally {
  server.close();
  await rm(profile, { recursive: true, force: true, maxRetries: 3 });
}
