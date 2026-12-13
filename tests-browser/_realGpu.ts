// Real-WebGPU helper for browser-mode tests.

import { requestWebGL2Device } from "@aardworx/wombat.rendering/webgl2";

// VITE_BACKEND=webgl2  every test's device is wombat.rendering's WebGL2 backend (the whole suite on WebGL2).
const BACKEND = (import.meta as unknown as { env?: Record<string, string | undefined> }).env?.VITE_BACKEND;
export const isWebGL2Run = BACKEND === "webgl2";
if (isWebGL2Run) (globalThis as { WOMBAT_BACKEND?: string }).WOMBAT_BACKEND = "webgl2";

export async function requestRealDevice(): Promise<GPUDevice> {
  if (isWebGL2Run) return requestWebGL2Device();
  if (!("gpu" in navigator)) {
    throw new Error("navigator.gpu unavailable — WebGPU not enabled in this browser");
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("no GPUAdapter available");
  // Surface the picked adapter so CI logs show real-GPU vs SwiftShader.
  // eslint-disable-next-line no-console
  console.log("[webgpu] adapter:", JSON.stringify({
    vendor: adapter.info?.vendor,
    architecture: adapter.info?.architecture,
    device: adapter.info?.device,
    description: adapter.info?.description,
  }));
  return adapter.requestDevice();
}
