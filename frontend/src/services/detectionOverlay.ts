export type LiveDetection = {
  class_id?: number;
  class_name: string;
  confidence: number;
  bbox_xyxy: [number, number, number, number] | number[];
  track_id?: number | null;
};

export type DetectionBox = {
  x: number;
  y: number;
  width: number;
  height: number;
  label: string;
  color: string;
};

export function formatConfidence(confidence: number): string {
  return `${(confidence * 100).toFixed(1)}%`;
}

const CLASS_COLORS: Record<string, string> = {
  person: '#75d99a',
  helmet: '#59c8d7',
  safety_vest: '#f2c15d',
  goggles: '#73b9f4',
  gloves: '#bd9aff',
  boots: '#f19a69',
  mask: '#7dd3c7',
};

export function detectionBox(detection: LiveDetection, frameWidth: number, frameHeight: number): DetectionBox | null {
  if (!Number.isFinite(frameWidth) || !Number.isFinite(frameHeight) || frameWidth <= 0 || frameHeight <= 0) return null;
  if (!Number.isFinite(detection.confidence) || !Array.isArray(detection.bbox_xyxy) || detection.bbox_xyxy.length !== 4) return null;
  const [rawX1, rawY1, rawX2, rawY2] = detection.bbox_xyxy;
  if (![rawX1, rawY1, rawX2, rawY2].every(Number.isFinite)) return null;
  const x1 = Math.max(0, Math.min(frameWidth, rawX1));
  const y1 = Math.max(0, Math.min(frameHeight, rawY1));
  const x2 = Math.max(0, Math.min(frameWidth, rawX2));
  const y2 = Math.max(0, Math.min(frameHeight, rawY2));
  if (x2 <= x1 || y2 <= y1) return null;
  const className = detection.class_name.replaceAll('_', ' ');
  const track = detection.track_id == null ? '' : ` · #${detection.track_id}`;
  return {
    x: x1,
    y: y1,
    width: x2 - x1,
    height: y2 - y1,
    label: `${className} ${formatConfidence(detection.confidence)}${track}`,
    color: CLASS_COLORS[detection.class_name] || '#b7d6cc',
  };
}

export function isNewerSequence(sequence: unknown, previous: number): sequence is number {
  return Number.isSafeInteger(sequence) && (sequence as number) > previous;
}
