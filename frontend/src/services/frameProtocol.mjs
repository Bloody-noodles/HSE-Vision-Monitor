export const MAX_WIDTH = 1280;
export const MAX_HEIGHT = 720;
export const MAX_JPEG_BYTES = 1024 * 1024;

export function encodeFramePacket(header, jpeg) {
  if (!(jpeg instanceof Uint8Array) || jpeg.byteLength < 4 || jpeg.byteLength > MAX_JPEG_BYTES || jpeg[0] !== 255 || jpeg[1] !== 216 || jpeg.at(-2) !== 255 || jpeg.at(-1) !== 217) throw new Error('Invalid JPEG payload');
  if (!header.session_id || !Number.isSafeInteger(header.sequence) || header.sequence < 1) throw new Error('Invalid frame identity');
  if (!Number.isInteger(header.width) || !Number.isInteger(header.height) || header.width < 1 || header.width > MAX_WIDTH || header.height < 1 || header.height > MAX_HEIGHT) throw new Error('Invalid frame dimensions');
  const json = new TextEncoder().encode(JSON.stringify(header));
  if (json.length > 2048) throw new Error('Frame header too large');
  const packet = new Uint8Array(4 + json.length + jpeg.length);
  new DataView(packet.buffer).setUint32(0, json.length, false);
  packet.set(json, 4);
  packet.set(jpeg, 4 + json.length);
  return packet;
}

export function fitDimensions(width, height) {
  const scale = Math.min(1, MAX_WIDTH / width, MAX_HEIGHT / height);
  return { width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)) };
}
