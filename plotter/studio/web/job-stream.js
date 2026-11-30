/* Read the request-scoped hosted response without relying on another invocation. */
export async function streamFile(response, onProgress) {
  const reader = response.body?.getReader();
  if (!reader) throw Error("応答を読み取れませんでした。");
  const decoder = new TextDecoder();
  const chunks = [];
  let metadata = null;
  let buffer = "";
  try {
    while (true) {
      const {done,value} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value,{stream:true});
      let end;
      while ((end = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0,end);
        buffer = buffer.slice(end+1);
        if (!line) continue;
        const item = JSON.parse(line);
        if (item.event === "error") throw Error(item.message);
        if (item.event === "progress") onProgress(item);
        if (item.event === "file") metadata = item;
        if (item.event === "chunk") {
          chunks.push(Uint8Array.from(atob(item.data), character=>character.charCodeAt(0)));
        }
        if (item.event === "done" && metadata) {
          const headers = {"Content-Type":metadata.mime};
          if (metadata.filename) headers["Content-Disposition"] = `attachment; filename="${metadata.filename}"`;
          return new Response(new Blob(chunks),{headers});
        }
      }
    }
    throw Error("生成結果を受け取る前に接続が切れました。もう一度お試しください。");
  } finally {
    await reader.cancel().catch(()=>{});
    reader.releaseLock();
  }
}
