import { describe, expect, it, vi } from 'vitest';
import {
  discardFrameSnapshotsThrough,
  expireCompletedFrameSnapshots,
  FRAME_SNAPSHOT_RESULT_TIMEOUT_MS,
  markFrameResult,
  MAX_PENDING_FRAME_SNAPSHOTS,
  rememberPendingFrame,
  resolveDetectionFrame,
} from '../src/services/latestFrame.mjs';

const frame = (url: string, frameResultAt?: number) => ({ url, width: 640, height: 360, ...(frameResultAt === undefined ? {} : { frameResultAt }) });
const releaseUrls = (released: string[]) => (snapshot: { url: string }) => released.push(snapshot.url);

describe('analysed-frame correlation', () => {
  it('keeps a completed frame snapshot when the next submission starts before detections arrive', () => {
    const snapshots = new Map();
    const released: string[] = [];
    expect(rememberPendingFrame(snapshots, 1, frame('frame-1'))).toBe(true);

    // frame_result clears the submission lock but does not release its image.
    expect(markFrameResult(snapshots, 1, 100)).toBe(true);
    expect(rememberPendingFrame(snapshots, 2, frame('frame-2'))).toBe(true);
    expect([...snapshots.keys()]).toEqual([1, 2]);

    const result = resolveDetectionFrame(snapshots, 1, -1, releaseUrls(released));
    expect(result).toEqual({ accepted: true, sequence: 1, snapshot: frame('frame-1', 100) });
    expect([...snapshots.keys()]).toEqual([2]);
    expect(released).toEqual([]);
  });

  it('pairs a delayed detections event to its exact retained sequence', () => {
    const snapshots = new Map();
    const released: string[] = [];
    rememberPendingFrame(snapshots, 7, frame('frame-7'));
    markFrameResult(snapshots, 7, 250);
    expect(resolveDetectionFrame(snapshots, 7, 6, releaseUrls(released)).snapshot?.url).toBe('frame-7');
    expect(snapshots.size).toBe(0);
    expect(released).toEqual([]);
  });

  it('rejects out-of-order results and releases snapshots that can no longer be shown', () => {
    const snapshots = new Map();
    const released: string[] = [];
    rememberPendingFrame(snapshots, 10, frame('frame-10'));
    rememberPendingFrame(snapshots, 11, frame('frame-11'));

    const newest = resolveDetectionFrame(snapshots, 11, 9, releaseUrls(released));
    expect(newest.accepted).toBe(true);
    expect(newest.snapshot?.url).toBe('frame-11');
    expect(released).toEqual(['frame-10']);

    const late = resolveDetectionFrame(snapshots, 10, newest.sequence, releaseUrls(released));
    expect(late.accepted).toBe(false);
    expect(late.snapshot).toBeNull();
    expect(released).toEqual(['frame-10']);
  });

  it('bounds retained snapshots and expires completed frames whose detection event is missing', () => {
    const snapshots = new Map();
    const released: string[] = [];
    for (let sequence = 1; sequence <= MAX_PENDING_FRAME_SNAPSHOTS; sequence += 1) {
      expect(rememberPendingFrame(snapshots, sequence, frame(`frame-${sequence}`))).toBe(true);
      markFrameResult(snapshots, sequence, 100);
    }
    expect(rememberPendingFrame(snapshots, MAX_PENDING_FRAME_SNAPSHOTS + 1, frame('overflow'))).toBe(false);

    expireCompletedFrameSnapshots(snapshots, 100 + FRAME_SNAPSHOT_RESULT_TIMEOUT_MS - 1, FRAME_SNAPSHOT_RESULT_TIMEOUT_MS, releaseUrls(released));
    expect(snapshots.size).toBe(MAX_PENDING_FRAME_SNAPSHOTS);
    expireCompletedFrameSnapshots(snapshots, 100 + FRAME_SNAPSHOT_RESULT_TIMEOUT_MS, FRAME_SNAPSHOT_RESULT_TIMEOUT_MS, releaseUrls(released));
    expect(snapshots.size).toBe(0);
    expect(released).toEqual(Array.from({ length: MAX_PENDING_FRAME_SNAPSHOTS }, (_, index) => `frame-${index + 1}`));
  });

  it('releases every obsolete snapshot during session cleanup', () => {
    const snapshots = new Map([[1, frame('frame-1')], [2, frame('frame-2')], [3, frame('frame-3')]]);
    const release = vi.fn();
    discardFrameSnapshotsThrough(snapshots, 2, release);
    expect([...snapshots.keys()]).toEqual([3]);
    expect(release.mock.calls.map(([snapshot]) => snapshot.url)).toEqual(['frame-1', 'frame-2']);
  });
});
