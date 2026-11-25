(() => {
  const worker = new Worker(new URL('worker.js', document.currentScript.src));
  const pending = new Map();
  let nextId = 0;
  let workerError;

  worker.addEventListener('message', ({ data: { id, result, error } }) => {
    const request = pending.get(id);
    if (!request) return;
    pending.delete(id);
    if (error) request.reject(new Error(error.trim().split('\n').pop()));
    else request.resolve(result);
  });
  worker.addEventListener('error', () => {
    workerError = new Error('筆跡エンジンを起動できません。ページを再読み込みしてください。');
    for (const request of pending.values()) request.reject(workerError);
    pending.clear();
  });
  window.plotterRequest = (path, payload) => new Promise((resolve, reject) => {
    if (workerError) {
      reject(workerError);
      return;
    }
    const id = ++nextId;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, path, payload });
  });
})();
