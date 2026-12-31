/** Maximum submitted JPEG snapshots retained while detection events are in transit. */
export const MAX_PENDING_FRAME_SNAPSHOTS = 3;

/** Retire a completed snapshot if its detections event never arrives. */
export const FRAME_SNAPSHOT_RESULT_TIMEOUT_MS = 5000;

/** Store one submitted frame without evicting another unresolved sequence. */
export function rememberPendingFrame(frames, sequence, frame) {
  if (frames.has(sequence) || frames.size >= MAX_PENDING_FRAME_SNAPSHOTS) return false;
  frames.set(sequence, frame);
  return true;
}

/** Mark that inference completed; the matching detections event may arrive later. */
export function markFrameResult(frames, sequence, completedAt) {
  const snapshot = frames.get(sequence);
  if (!snapshot) return false;
  snapshot.frameResultAt = completedAt;
  return true;
}

/** Take only the image captured for this exact detection sequence. */
export function takeMatchingFrame(frames, sequence) {
  const snapshot = frames.get(sequence);
  if (!snapshot) return null;
  frames.delete(sequence);
  return snapshot;
}

/** Accept only a newer detection and return its exact captured image, if retained. */
export function resolveDetectionFrame(frames, sequence, latestSequence, release) {
  const snapshot = takeMatchingFrame(frames, sequence);
  if (!Number.isSafeInteger(sequence) || sequence <= latestSequence) {
    if (snapshot) release(snapshot);
    discardFrameSnapshotsThrough(frames, sequence, release);
    return { accepted: false, sequence: latestSequence, snapshot: null };
  }
  discardFrameSnapshotsThrough(frames, sequence, release);
  return { accepted: true, sequence, snapshot };
}

/** Release snapshots that can no longer be displayed after a newer result. */
export function discardFrameSnapshotsThrough(frames, sequence, release) {
  for (const [oldSequence, snapshot] of frames) {
    if (oldSequence <= sequence) {
      frames.delete(oldSequence);
      release(snapshot);
    }
  }
}

/** Retire completed snapshots whose detections message did not arrive in time. */
export function expireCompletedFrameSnapshots(frames, now, timeoutMs, release) {
  for (const [sequence, snapshot] of frames) {
    if (snapshot.frameResultAt !== undefined && now - snapshot.frameResultAt >= timeoutMs) {
      frames.delete(sequence);
      release(snapshot);
    }
  }
}
