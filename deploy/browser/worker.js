/* Run the same Plotter service in a browser worker using Pyodide. */
const runtime = 'https://cdn.jsdelivr.net/pyodide/v0.28.3/full/';
const asset = (name) => new URL(name, self.location.href);

async function bytes(name) {
  const response = await fetch(asset(name));
  if (!response.ok) throw new Error(`資産を読み込めません (${name}, ${response.status})`);
  return new Uint8Array(await response.arrayBuffer());
}

async function start() {
  importScripts(runtime + 'pyodide.js');
  const engine = await loadPyodide({ indexURL: runtime });
  const [bundle, reference] = await Promise.all([
    bytes('engine.zip'),
    bytes('kanjivg.zip'),
    engine.loadPackage(['numpy', 'scipy', 'Pillow', 'matplotlib', 'fonttools', 'scikit-image', 'svgwrite']),
  ]);
  engine.unpackArchive(bundle, 'zip', { extractDir: '/plotter' });
  engine.FS.writeFile('/plotter/data/kanjivg.zip', reference);
  engine.runPython(`
import json, os, sys
os.environ["MPLBACKEND"] = "Agg"
os.chdir("/plotter")
sys.path[:0] = ["/plotter", "/plotter/vendor"]
from plotter.phase22.service import Studio
studio = Studio("phase21.toml", "runs/phase2.2")

def plotter_request(path, arguments):
    payload = json.loads(arguments)
    if path == "/api/info":
        data = studio.manifest()
    elif path == "/api/few":
        data = studio.few_information()
    elif path == "/api/reference":
        data = studio.evaluation_reference(payload["char"])
    elif path == "/api/hierarchy":
        data = studio.hierarchy(payload)
    elif path in ("/api/generate", "/api/motion"):
        modes = ("gesture", "a1") if path == "/api/motion" else ()
        data = studio.generate(payload, modes)
    else:
        raise ValueError("未対応の操作です")
    return json.dumps(data, ensure_ascii=False, allow_nan=False)
`);
  return engine.globals.get('plotter_request');
}

let engine;
self.onmessage = async ({ data: { id, path, payload } }) => {
  try {
    engine ??= start().catch((error) => {
      engine = null;
      throw new Error(`筆跡エンジンの初期化に失敗しました。ページを再読み込みしてください。 ${error.message}`);
    });
    const request = await engine;
    const url = new URL(path, self.location.origin);
    const args = payload ?? Object.fromEntries(url.searchParams);
    self.postMessage({ id, result: JSON.parse(request(url.pathname, JSON.stringify(args))) });
  } catch (error) {
    self.postMessage({ id, error: error.message });
  }
};
