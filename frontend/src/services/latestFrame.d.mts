export type PendingFrame = {
  url: string;
  width: number;
  height: number;
  frameResultAt?: number;
};

export const MAX_PENDING_FRAME_SNAPSHOTS: number;
export const FRAME_SNAPSHOT_RESULT_TIMEOUT_MS: number;
export function rememberPendingFrame<T extends PendingFrame>(frames: Map<number, T>, sequence: number, frame: T): boolean;
export function markFrameResult(frames: Map<number, PendingFrame>, sequence: number, completedAt: number): boolean;
export function takeMatchingFrame<T extends PendingFrame>(frames: Map<number, T>, sequence: number): T | null;
export function resolveDetectionFrame<T extends PendingFrame>(frames: Map<number, T>, sequence: number, latestSequence: number, release: (frame: T) => void): { accepted: boolean; sequence: number; snapshot: T | null };
export function discardFrameSnapshotsThrough<T extends PendingFrame>(frames: Map<number, T>, sequence: number, release: (frame: T) => void): void;
export function expireCompletedFrameSnapshots<T extends PendingFrame>(frames: Map<number, T>, now: number, timeoutMs: number, release: (frame: T) => void): void;
