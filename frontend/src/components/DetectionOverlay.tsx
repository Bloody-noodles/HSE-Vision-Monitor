import { detectionBox, type LiveDetection } from '../services/detectionOverlay';

type Props = {
  detections: LiveDetection[];
  frameWidth: number;
  frameHeight: number;
};

export default function DetectionOverlay({ detections, frameWidth, frameHeight }: Props) {
  if (frameWidth <= 0 || frameHeight <= 0 || detections.length === 0) return null;
  const boxes = detections.map(detection => detectionBox(detection, frameWidth, frameHeight)).filter(box => box !== null);
  if (!boxes.length) return null;
  return <svg className="detection-overlay" data-testid="detection-overlay" viewBox={`0 0 ${frameWidth} ${frameHeight}`} preserveAspectRatio="xMidYMid meet" aria-label="Latest YOLO detections" role="img">
    {boxes.map((box, index) => {
      const fontSize = Math.max(18, Math.min(32, frameWidth / 30));
      const labelWidth = Math.max(fontSize * 4, box.label.length * fontSize * 0.56 + 18);
      const labelY = Math.max(0, box.y - fontSize - 16);
      return <g key={`${index}-${box.label}`} data-testid="detection-box" style={{ color: box.color }}>
        <rect x={box.x} y={box.y} width={box.width} height={box.height} fill="none" stroke={box.color} strokeWidth="3" vectorEffect="non-scaling-stroke" />
        <rect x={box.x} y={labelY} width={labelWidth} height={fontSize + 12} rx="3" fill="#10201de8" />
        <text x={box.x + 8} y={labelY + fontSize} fill="#f4faf6" fontSize={fontSize} fontFamily="Arial, sans-serif" fontWeight="600">{box.label}</text>
      </g>;
    })}
  </svg>;
}
