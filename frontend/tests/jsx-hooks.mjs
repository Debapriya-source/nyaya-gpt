import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import * as babel from "@babel/core";

export async function resolve(specifier, context, nextResolve) {
  try {
    return await nextResolve(specifier, context);
  } catch (error) {
    if (specifier.startsWith(".") && !/\.[a-z]+$/.test(specifier)) {
      for (const ext of [".jsx", ".js", ".mjs"]) {
        try { return await nextResolve(specifier + ext, context); } catch {}
      }
    }
    throw error;
  }
}

export async function load(url, context, nextLoad) {
  if (url.endsWith(".jsx")) {
    const source = await readFile(fileURLToPath(url), "utf8");
    const out = babel.transformSync(source, {
      filename: fileURLToPath(url),
      presets: [["@babel/preset-react", { runtime: "automatic" }]],
      babelrc: false,
      configFile: false,
    });
    return { format: "module", shortCircuit: true, source: out.code };
  }
  return nextLoad(url, context);
}
