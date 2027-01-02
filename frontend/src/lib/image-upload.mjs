export const MAX_IMAGE_BYTES = 4 * 1024 * 1024; // 4 MB
export const MAX_IMAGE_DIM = 1600;
export const IMAGE_PRIVACY_ACK_KEY = "nyaya.imagePrivacyAck.v1";
export const ACCEPTED_IMAGE_TYPES = new Set([
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/webp",
  "image/heic",
  "image/heif",
]);

const DATA_URL_RE = /^data:(image\/(?:jpeg|png|webp));base64,([A-Za-z0-9+/=\s]+)$/;

export function validateImagePayload(image) {
  if (image == null) return { ok: true, image: null };
  if (typeof image !== "string") {
    return { ok: false, error: "Invalid image attachment." };
  }
  const trimmed = image.trim();
  const m = trimmed.match(DATA_URL_RE);
  if (!m) {
    return { ok: false, error: "Unsupported image format. Please attach a JPEG, PNG, or WebP photo." };
  }
  const mimeType = m[1];
  const b64 = m[2].replace(/\s+/g, "");
  const approxBytes = Math.floor((b64.length * 3) / 4);
  if (approxBytes < 32 || approxBytes > MAX_IMAGE_BYTES) {
    return { ok: false, error: "Photo is too large. Please attach a photo under 4 MB." };
  }
  return {
    ok: true,
    image: {
      dataUrl: "data:" + mimeType + ";base64," + b64,
      mimeType,
      bytes: approxBytes,
    },
  };
}

/**
 * Browser-side helper: validates, resizes to <= 1600px on the longest edge,
 * and converts to JPEG data URL (<= 4 MB). Not stored on server.
 */
export async function prepareImageForChat(file) {
  if (!file) throw new Error("No file selected.");
  const type = String(file.type || "").toLowerCase();
  const name = String(file.name || "photo.jpg");
  const extOk = /\.(jpe?g|png|webp|heic|heif)$/i.test(name);
  if (type && !ACCEPTED_IMAGE_TYPES.has(type) && !extOk) {
    throw new Error("Please select a JPG, PNG, WebP, or HEIC photo.");
  }
  if (file.size > 20 * 1024 * 1024) {
    throw new Error("That file is too large (over 20 MB). Please choose a smaller photo.");
  }

  let bitmap = null;
  try {
    if (typeof createImageBitmap === "function") {
      bitmap = await createImageBitmap(file);
    }
  } catch {
    bitmap = null;
  }

  let source = bitmap;
  let width = bitmap?.width || 0;
  let height = bitmap?.height || 0;
  let objectUrl = null;

  if (!source) {
    objectUrl = URL.createObjectURL(file);
    try {
      const img = await new Promise((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error("decode"));
        el.src = objectUrl;
      });
      source = img;
      width = img.naturalWidth || img.width;
      height = img.naturalHeight || img.height;
    } catch {
      URL.revokeObjectURL(objectUrl);
      if (/heic|heif/i.test(type + " " + name)) {
        throw new Error("Your browser could not convert this HEIC photo. Please save or share it as JPG and try again.");
      }
      throw new Error("Could not read that image. Please try a JPG or PNG photo.");
    }
  }

  try {
    if (!width || !height) throw new Error("Could not read image dimensions.");
    const scale = Math.min(1, MAX_IMAGE_DIM / Math.max(width, height));
    const targetW = Math.max(1, Math.round(width * scale));
    const targetH = Math.max(1, Math.round(height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, targetW, targetH);
    ctx.drawImage(source, 0, 0, targetW, targetH);

    let dataUrl = canvas.toDataURL("image/jpeg", 0.84);
    let check = validateImagePayload(dataUrl);
    if (!check.ok || check.image.bytes > 2.5 * 1024 * 1024) {
      dataUrl = canvas.toDataURL("image/jpeg", 0.68);
      check = validateImagePayload(dataUrl);
    }
    if (!check.ok) throw new Error(check.error);
    return {
      dataUrl: check.image.dataUrl,
      bytes: check.image.bytes,
      width: targetW,
      height: targetH,
      name,
    };
  } finally {
    bitmap?.close?.();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
  }
}
