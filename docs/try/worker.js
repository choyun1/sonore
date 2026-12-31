// Runs Python for the landing page's code cell, off the page's main thread.
// Pyodide (CPython compiled to WebAssembly) comes from its CDN; its own builds of
// numpy, scipy, matplotlib and soundfile load from there too, and sonore, a pure
// Python wheel, installs from PyPI. Pyodide 314 runs only in a module worker.
// The Colab tutorial's setup cell then runs, so its cells can be pasted in as they are.

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
// pyodide-http lets urllib download in the browser, for the tutorial's download().
const PACKAGES = ["numpy", "scipy", "matplotlib", "soundfile", "micropip", "pyodide-http"];

const say = (text) => self.postMessage({ type: "status", text });

const ready = (async () => {
  const started = performance.now();
  // These two small files are fetched while Python downloads, rather than after it.
  const text = (path) => fetch(new URL(path, import.meta.url)).then((response) => response.text());
  const runnerSource = text("runner.py"), notebook = text("../notebooks/start.ipynb");
  say("Downloading Python and its scientific packages (about 35 MB, once)…");
  const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
  const pyodide = await loadPyodide({ indexURL: PYODIDE });
  await pyodide.loadPackage(PACKAGES, { messageCallback: () => {} });
  say("Installing sonore from PyPI…");
  await pyodide.pyimport("micropip").install("sonore");
  say("Importing sonore…");
  pyodide.FS.writeFile("/home/pyodide/runner.py", await runnerSource);
  pyodide.runPython("import pyodide_http; pyodide_http.patch_all()");
  const runner = pyodide.pyimport("runner");
  runner.prepare(await notebook).destroy();
  const run = runner.run;
  const version = pyodide.runPython("import sonore; sonore.__version__");
  self.postMessage({ type: "ready", version, seconds: (performance.now() - started) / 1000 });
  return run;
})();
ready.catch((error) => self.postMessage({ type: "failed", text: String(error) }));

self.onmessage = async ({ data }) => {
  const run = await ready;
  const started = performance.now();
  const result = run(data.code);
  const items = result.toJs({ create_proxies: false });
  result.destroy();
  self.postMessage({ type: "result", items, seconds: (performance.now() - started) / 1000 });
};
