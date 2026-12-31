import test from 'node:test';
import assert from 'node:assert/strict';
import { encodeFramePacket, fitDimensions } from '../src/services/frameProtocol.mjs';
import { discardFrameSnapshotsThrough, rememberPendingFrame } from '../src/services/latestFrame.mjs';

test('encodes a length-prefixed header and jpeg payload', () => {
  const jpeg = Uint8Array.from([255, 216, 1, 2, 255, 217]);
  const header = { session_id: 'abc', sequence: 1, captured_at: new Date().toISOString(), width: 2, height: 3 };
  const packet = encodeFramePacket(header, jpeg);
  const length = new DataView(packet.buffer).getUint32(0, false);
  assert.deepEqual(JSON.parse(new TextDecoder().decode(packet.slice(4, 4 + length))), header);
  assert.deepEqual(packet.slice(4 + length), jpeg);
});

test('rejects invalid jpeg, sequence and dimensions', () => {
  const base = { session_id: 'abc', sequence: 1, width: 2, height: 3 };
  assert.throws(() => encodeFramePacket(base, Uint8Array.from([1, 2, 3])));
  assert.throws(() => encodeFramePacket({ ...base, sequence: 0 }, Uint8Array.from([255, 216, 1, 255, 217])));
  assert.throws(() => encodeFramePacket({ ...base, width: 1920 }, Uint8Array.from([255, 216, 1, 255, 217])));
});

test('fits frames inside max dimensions while preserving aspect ratio', () => {
  assert.deepEqual(fitDimensions(1920, 1080), { width: 1280, height: 720 });
  assert.deepEqual(fitDimensions(640, 480), { width: 640, height: 480 });
});

test('releases obsolete snapshots without discarding a newer unresolved sequence', () => {
  const frames = new Map([[1, { url: 'frame-1' }], [2, { url: 'frame-2' }]]);
  const released = [];
  assert.equal(rememberPendingFrame(frames, 3, { url: 'frame-3' }), true);
  discardFrameSnapshotsThrough(frames, 1, frame => released.push(frame.url));
  assert.deepEqual([...frames.keys()], [2, 3]);
  assert.deepEqual(released, ['frame-1']);
});
